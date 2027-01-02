"""Chunk-Streamed O(1)-VRAM Fused WY Triton H-DeltaScan v2.6 (SM_86 / SM_120 / CPU Fallback).

Audit of O(N) fp32 buffer allocations in `src/kernels/triton_h_deltascan.py` (v2.3) and
`experiments/babylm_v2/models/triton_h_deltascan_v24.py` (v2.4) at N=262,144, B=1, H=8, dh=64, C=64:
  1. High-level `triton_h_deltascan` cast full `q, k, v` to fp32 (1.61 GB) + transposed contiguous
     copies `qc, kc, vc` in fp32 (another 1.61 GB), plus full-length right-padding of entire sequence.
  2. `_triton_wy_forward` unconditionally cast inputs via `.float().contiguous()` (1.61 GB) and
     allocated ALL full-sequence fp32 intermediates across ALL `nc = N/C = 4,096` chunks at once:
       - `L_buf` [nc, BH, C, C] fp32: 536.9 MB
       - `A`     [nc, BH, C, C] fp32: 536.9 MB (allocated & stored even in `no_grad` inference!)
       - `U`     [nc, BH, C, dv] fp32: 536.9 MB
       - `P`     [nc, BH, C, dk] fp32: 536.9 MB
       - `S_all` [nc, BH, dk, dv] fp32: 536.9 MB (2.15 GB at dh=128!)
       - `W_all` [nc, BH, C, dv] fp32: 536.9 MB
       - `O_all` [nc, BH, C, dv] fp32: 536.9 MB (later copied back to bf16)
     Peak single-layer VRAM in v2.3/v2.4 at N=256K: ~6.5-8.0 GB (dh=64) or >14 GB (dh=128).
  3. Backward saved `qc, kc, vc, A, P, S_all, W_all` all in fp32 (~3.76 GB/layer at N=256K) and
     unconditionally computed/stored `w_norm` and `delta_norm` even when surprise norm was unused.

How `triton_h_deltascan_v26` eliminates every O(N) fp32 bottleneck:
  1. **Chunk-Streamed O(1)-VRAM Inference Fast Path (`not torch.is_grad_enabled()`)**:
     Processes `[B, H, N, d]` in bounded macro-blocks (`stream_chunk_tokens=1024`, multiple of `C`),
     carrying ONLY the O(1) fp32 recurrent state `S` (`[B, H, dk, dv]`, 128 KB at B=1,H=8,dh=64).
     Sets `STORE_A=False` (never allocates or writes `A`), skips `delta_norm`/`w_norm` completely
     when `return_delta_norm=False` (`COMPUTE_DELTA_NORM=False`), keeps `q, k, v, out` in native
     `bf16`, and caps kernel scratch to ~10-20 MB flat from N=1K to N=256K+ (<2 GiB total VRAM!).
  2. **Memory-Efficient bf16 Chunked Prefill for Training**:
     Reads `qc, kc, vc` directly in native `bf16` (upcasting in registers, zero fp32 input copies),
     stores `O_all` and (when `save_bf16=True` on bf16 inputs) backward saved matrices `A, P, S_all,
     W_all` in `bf16` while keeping `Gamma`, `log_a`, `beta`, `w_norm`, Block-Schur inversion, and
     the inter-chunk state accumulator `S` strictly in `fp32`. Also supports gradient-checkpointed
     macro-block scanning (`checkpoint_macro_tokens`) for long-context training.
  3. **Exact Pure-PyTorch Fallback & Step Kernel**:
     Matches Triton stage-for-stage on CPU/GPU (works cleanly with `CUDA_VISIBLE_DEVICES=-1`),
     handles arbitrary `beta_max` (both Vanilla GDN `beta in (0, 1)` and Householder `beta in (0, 2)`),
     optional `return_delta_norm` with exact analytical `dDelta` gradient for `delta_veto`, and
     exact `O(1)` 1-token autoregressive decode via `triton_h_deltascan_step`.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


# Machine-inspectable audit of v2.3/v2.4 O(N) fp32 allocations vs v2.6 fixes
V26_MEMORY_AUDIT: Dict[str, Any] = {
    "reference_shape": {"B": 1, "H": 8, "N": 262144, "dh": 64, "C": 64, "nc": 4096},
    "v23_v24_o_n_fp32_allocations_mb": {
        "qkv_fp32_cast_and_transpose": 3221.2,
        "L_buf_fp32": 536.9,
        "A_fp32_allocated_even_in_no_grad": 536.9,
        "U_fp32": 536.9,
        "P_fp32": 536.9,
        "S_all_fp32": 536.9,
        "W_all_fp32": 536.9,
        "O_all_fp32": 536.9,
        "estimated_single_layer_peak_mb": 6980.0,
    },
    "v26_fixes": {
        "no_grad_macro_stream_scratch_mb": 12.6,
        "persistent_state_S_fp32_mb": 0.13,
        "store_A_skipped_in_no_grad": True,
        "native_bf16_io_zero_fp32_input_copy": True,
        "optional_delta_norm_zero_overhead_when_disabled": True,
        "save_bf16_intermediates_in_bf16_training": True,
        "gradient_checkpointed_macro_chunks_for_long_train": True,
    },
}


def is_triton_scan_enabled() -> bool:
    """Return True iff `LRT_TRITON_SCAN=1` is set in environment and Triton is importable."""
    return TRITON_AVAILABLE and os.environ.get("LRT_TRITON_SCAN", "0").strip() == "1"


def _next_pow2_min16(n: int) -> int:
    p = 16
    while p < n:
        p *= 2
    return p


def _resolve_eff_chunk_size(n_tokens: int, chunk_size: int, for_triton: bool) -> int:
    """Pick an efficient chunk size C_eff <= chunk_size (in {16, 32, 64} when Triton is active)."""
    C = int(chunk_size)
    if for_triton:
        if n_tokens <= 16:
            return min(16, C) if C in (16, 32, 64) else 16
        if n_tokens <= 32 and C >= 32:
            return 32
        return C if C in (16, 32, 64) else 64
    return max(1, min(C, int(n_tokens)))


# =============================================================================
# 1. Exact Pure-PyTorch Chunk-WY Forward + Analytical Backward Reference
# =============================================================================


def exact_tril_inv_block_schur(L: torch.Tensor) -> torch.Tensor:
    """Exact unit lower-triangular inverse `A = L^{-1}` via `16 -> 32 -> 64` Block-Schur merging.

    Algebraically exact for ALL `beta in (0, 2)` (including negative Householder eigenvalues where
    Neumann power squaring diverges).
    """
    *lead, C, _ = L.shape
    work = L.reshape(-1, C, C)
    B = work.shape[0]
    device, dtype = L.device, L.dtype

    def _inv_small(L_blk: torch.Tensor) -> torch.Tensor:
        s = L_blk.shape[-1]
        M = torch.tril(L_blk, diagonal=-1)
        A = torch.eye(s, device=device, dtype=dtype).unsqueeze(0).expand(B, s, s).clone()
        for i in range(1, s):
            l_row = M[:, i, :i].unsqueeze(1)
            A[:, i, :i] = -torch.bmm(l_row, A[:, :i, :i]).squeeze(1)
        return A

    if C <= 16 or (C not in (32, 64)):
        return _inv_small(work).reshape(*lead, C, C)

    if C == 32:
        A00 = _inv_small(work[:, :16, :16])
        A11 = _inv_small(work[:, 16:32, 16:32])
        A10 = -torch.bmm(torch.bmm(A11, work[:, 16:32, :16]), A00)
        A = torch.zeros_like(work)
        A[:, :16, :16] = A00
        A[:, 16:32, :16] = A10
        A[:, 16:32, 16:32] = A11
        return A.reshape(*lead, C, C)

    # C == 64: 4 diagonal 16x16 blocks + exact Schur complements
    A00 = _inv_small(work[:, 0:16, 0:16])
    A11 = _inv_small(work[:, 16:32, 16:32])
    A22 = _inv_small(work[:, 32:48, 32:48])
    A33 = _inv_small(work[:, 48:64, 48:64])

    A10 = -torch.bmm(torch.bmm(A11, work[:, 16:32, 0:16]), A00)
    A32 = -torch.bmm(torch.bmm(A33, work[:, 48:64, 32:48]), A22)

    L20 = work[:, 32:48, 0:16]
    L21 = work[:, 32:48, 16:32]
    L30 = work[:, 48:64, 0:16]
    L31 = work[:, 48:64, 16:32]

    M20 = torch.bmm(A22, L20)
    M21 = torch.bmm(A22, L21)
    M30 = torch.bmm(A32, L20) + torch.bmm(A33, L30)
    M31 = torch.bmm(A32, L21) + torch.bmm(A33, L31)

    A20 = -(torch.bmm(M20, A00) + torch.bmm(M21, A10))
    A21 = -torch.bmm(M21, A11)
    A30 = -(torch.bmm(M30, A00) + torch.bmm(M31, A10))
    A31 = -torch.bmm(M31, A11)

    A = torch.zeros_like(work)
    A[:, 0:16, 0:16] = A00
    A[:, 16:32, 0:16] = A10
    A[:, 16:32, 16:32] = A11
    A[:, 32:48, 0:16] = A20
    A[:, 32:48, 16:32] = A21
    A[:, 32:48, 32:48] = A22
    A[:, 48:64, 0:16] = A30
    A[:, 48:64, 16:32] = A31
    A[:, 48:64, 32:48] = A32
    A[:, 48:64, 48:64] = A33
    return A.reshape(*lead, C, C)


def _wy_forward_ref(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    log_a: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
    compute_delta_norm: bool = True,
    keep_saved: bool = True,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
]:
    """Pure-PyTorch 3-stage Chunk-WY forward matching Triton v2.6 kernels stage-for-stage."""
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    device = qc.device
    orig_dtype = qc.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    qf = qc.to(work_dtype)
    kf = kc.to(work_dtype)
    vf = vc.to(work_dtype)
    laf = log_a.to(work_dtype)
    bf = bc.to(work_dtype)

    tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
    eye = torch.eye(C, device=device, dtype=work_dtype)

    # Stage 1: Intra-chunk WY prep
    Gamma = torch.cumsum(laf, dim=-1)
    gamma = torch.exp(Gamma)
    Gamma_end = Gamma[..., -1:]
    gamma_end = gamma[..., -1]
    eta = torch.exp((Gamma_end - Gamma).clamp(max=0.0))

    diff = (Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)).clamp(max=0.0)
    G_strict = torch.exp(diff).masked_fill(~tril_s, 0.0)
    G_incl = G_strict + eye

    KK = torch.matmul(kf, kf.transpose(-1, -2))
    L = eye + bf.unsqueeze(-1) * (G_strict * KK)
    A = exact_tril_inv_block_schur(L)

    U = torch.matmul(A, bf.unsqueeze(-1) * vf)
    P = torch.matmul(A, (bf * gamma).unsqueeze(-1) * kf)

    # Stage 2: Inter-chunk state scan (fp32/fp64 state carry)
    K_tilde = eta.unsqueeze(-1) * kf
    S_cur = (
        torch.zeros((BH, dk, dv), device=device, dtype=work_dtype)
        if init_state is None
        else init_state.to(work_dtype).clone()
    )
    S_all = torch.empty((nc, BH, dk, dv), device=device, dtype=work_dtype)
    W_all = torch.empty((nc, BH, C, dv), device=device, dtype=work_dtype)

    for c in range(nc):
        S_all[c] = S_cur
        W_c = U[c] - torch.bmm(P[c], S_cur)
        W_all[c] = W_c
        S_cur = S_cur * gamma_end[c, :, None, None] + torch.bmm(K_tilde[c].transpose(-1, -2), W_c)
    S_final = S_cur

    # Stage 3: Output & optional surprise norm
    QK = torch.matmul(qf, kf.transpose(-1, -2))
    D = G_incl * QK
    O_all = (gamma.unsqueeze(-1) * torch.matmul(qf, S_all) + torch.matmul(D, W_all)).to(orig_dtype)

    delta_norm: Optional[torch.Tensor] = None
    w_norm: Optional[torch.Tensor] = None
    if compute_delta_norm:
        eps_sq = 1e-24 if work_dtype == torch.float64 else 1e-12
        w_norm = torch.sqrt(W_all.pow(2).sum(dim=-1) + eps_sq)
        delta_norm = w_norm / bf.clamp_min(1e-6)
        valid_bool = vmc if vmc is not None else (bf > 0.0)
        delta_norm = torch.where(valid_bool, delta_norm, torch.zeros_like(delta_norm))

    if not keep_saved:
        return O_all, S_final, delta_norm, None

    saved = (Gamma, A, P, S_all, W_all, w_norm)
    return O_all, S_final, delta_norm, saved


def _wy_backward_ref(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor],
    Gamma: torch.Tensor,
    A: torch.Tensor,
    P: torch.Tensor,
    S_all: torch.Tensor,
    W_all: torch.Tensor,
    w_norm: Optional[torch.Tensor],
    dO: Optional[torch.Tensor],
    dS_final: Optional[torch.Tensor],
    dDelta: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 3-stage analytical reverse-mode backward with collapsed `R_bar = A^T dW`."""
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    device = qc.device
    work_dtype = Gamma.dtype

    qf = qc.to(work_dtype)
    kf = kc.to(work_dtype)
    vf = vc.to(work_dtype)
    bf = bc.to(work_dtype)
    Af = A.to(work_dtype)
    Pf = P.to(work_dtype)
    Sf_all = S_all.to(work_dtype)
    Wf_all = W_all.to(work_dtype)

    tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
    eye = torch.eye(C, device=device, dtype=work_dtype)

    gamma = torch.exp(Gamma)
    Gamma_end = Gamma[..., -1:]
    gamma_end = gamma[..., -1]
    eta = torch.exp((Gamma_end - Gamma).clamp(max=0.0))

    diff = (Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)).clamp(max=0.0)
    G_strict = torch.exp(diff).masked_fill(~tril_s, 0.0)
    G_incl = G_strict + eye

    dO_f = torch.zeros((nc, BH, C, dv), device=device, dtype=work_dtype) if dO is None else dO.to(work_dtype)

    if dDelta is not None:
        if w_norm is None:
            eps_sq = 1e-24 if work_dtype == torch.float64 else 1e-12
            w_norm_f = torch.sqrt(Wf_all.pow(2).sum(dim=-1) + eps_sq)
        else:
            w_norm_f = w_norm.to(work_dtype)
        valid_bool = vmc if vmc is not None else (bf > 0.0)
        d_act = torch.where(valid_bool, dDelta.to(work_dtype), torch.zeros_like(bf))
        b_clamped = bf.clamp_min(1e-6)
        dW_delta = (d_act / (b_clamped * w_norm_f)).unsqueeze(-1) * Wf_all
        dbeta_delta = torch.where(
            bf > 1e-6, -d_act * w_norm_f / (b_clamped * b_clamped), torch.zeros_like(bf)
        )
    else:
        dW_delta = torch.zeros_like(Wf_all)
        dbeta_delta = torch.zeros_like(bf)

    QK = torch.matmul(qf, kf.transpose(-1, -2))
    D = G_incl * QK
    dW_3 = torch.matmul(D.transpose(-1, -2), dO_f) + dW_delta
    dS_O = torch.matmul(qf.transpose(-1, -2), gamma.unsqueeze(-1) * dO_f)

    dO_S_t = torch.matmul(dO_f, Sf_all.transpose(-1, -2))
    dD = torch.matmul(dO_f, Wf_all.transpose(-1, -2))
    dD_G = G_incl * dD

    dQ = gamma.unsqueeze(-1) * dO_S_t + torch.matmul(dD_G, kf)
    dK_O = torch.matmul(dD_G.transpose(-1, -2), qf)

    dg_O_state = gamma * (qf * dO_S_t).sum(dim=-1)
    E_O = G_strict * QK * dD
    dg_O = dg_O_state + E_O.sum(dim=-1) - E_O.sum(dim=-2)

    dS_next = (
        torch.zeros((BH, dk, dv), device=device, dtype=work_dtype)
        if dS_final is None
        else dS_final.to(work_dtype).clone()
    )
    dS_next_all = torch.empty((nc, BH, dk, dv), device=device, dtype=work_dtype)
    dW_all = torch.empty((nc, BH, C, dv), device=device, dtype=work_dtype)
    K_tilde = eta.unsqueeze(-1) * kf

    for c in range(nc - 1, -1, -1):
        dS_next_all[c] = dS_next
        dW_c = dW_3[c] + torch.bmm(K_tilde[c], dS_next)
        dW_all[c] = dW_c
        dS_next = dS_next * gamma_end[c, :, None, None] + dS_O[c] - torch.bmm(Pf[c].transpose(-1, -2), dW_c)
    dS_init = dS_next

    W_dS_t = torch.matmul(Wf_all, dS_next_all.transpose(-1, -2))
    dK_S = eta.unsqueeze(-1) * W_dS_t
    rho = eta * (kf * W_dS_t).sum(dim=-1)
    dg_S = -rho
    dg_S = dg_S.clone()
    dg_S[..., -1] = dg_S[..., -1] + rho.sum(dim=-1) + gamma_end * (Sf_all * dS_next_all).sum(dim=(-1, -2))

    R_bar = torch.matmul(Af.transpose(-1, -2), dW_all)
    dV = bf.unsqueeze(-1) * R_bar

    R_S_t = torch.matmul(R_bar, Sf_all.transpose(-1, -2))
    dK_RP = -(bf * gamma).unsqueeze(-1) * R_S_t
    rk_dot = (R_S_t * kf).sum(dim=-1)
    db_R = (R_bar * vf).sum(dim=-1) - gamma * rk_dot
    dg_RP = -(bf * gamma) * rk_dot

    M_bar = (-torch.matmul(R_bar, Wf_all.transpose(-1, -2))).masked_fill(~tril_s, 0.0)
    KK = torch.matmul(kf, kf.transpose(-1, -2))
    G_M = G_strict * M_bar
    db_L = (G_M * KK).sum(dim=-1)

    F_mat = bf.unsqueeze(-1) * G_M
    E_L = F_mat * KK
    dg_L = E_L.sum(dim=-1) - E_L.sum(dim=-2)
    dK_L = torch.matmul(F_mat + F_mat.transpose(-1, -2), kf)

    dK = dK_O + dK_S + dK_RP + dK_L
    dbeta = dbeta_delta + db_R + db_L
    dg = dg_O + dg_S + dg_RP + dg_L
    dlog_a = torch.flip(torch.cumsum(torch.flip(dg, dims=[-1]), dim=-1), dims=[-1])

    return (
        dQ.to(qc.dtype),
        dK.to(kc.dtype),
        dV.to(vc.dtype),
        dlog_a.to(Gamma.dtype),
        dbeta.to(bc.dtype),
        dS_init,
    )


class ChunkwiseWYHDeltaScanV26RefFn(torch.autograd.Function):
    """Exact pure-PyTorch `autograd.Function` with optional bf16 saved tensors and optional delta_norm."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        qc: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
        log_a: torch.Tensor,
        bc: torch.Tensor,
        vmc: Optional[torch.Tensor],
        init_state: Optional[torch.Tensor],
        return_final_state: bool,
        compute_delta_norm: bool,
        save_bf16: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        O_all, S_final, delta_norm, saved = _wy_forward_ref(
            qc,
            kc,
            vc,
            log_a,
            bc,
            vmc=vmc,
            init_state=init_state,
            compute_delta_norm=bool(compute_delta_norm),
            keep_saved=True,
        )
        assert saved is not None
        Gamma, A, P, S_all, W_all, w_norm = saved
        if save_bf16 and qc.dtype in (torch.bfloat16, torch.float32):
            A_save = A.to(torch.bfloat16)
            P_save = P
            S_save = S_all.to(torch.bfloat16)
            W_save = W_all.to(torch.bfloat16)
        else:
            A_save, P_save, S_save, W_save = A, P, S_all, W_all

        ctx.has_vmc = vmc is not None
        ctx.has_wnorm = w_norm is not None
        ctx.has_init_state = init_state is not None
        ctx.return_final_state = bool(return_final_state)
        ctx.compute_delta_norm = bool(compute_delta_norm)
        ctx.la_dtype = log_a.dtype
        ctx.init_dtype = init_state.dtype if init_state is not None else qc.dtype

        to_save = [qc, kc, vc, bc, Gamma, A_save, P_save, S_save, W_save]
        if w_norm is not None:
            to_save.append(w_norm)
        if vmc is not None:
            to_save.append(vmc)
        ctx.save_for_backward(*to_save)

        return (
            O_all,
            (S_final if return_final_state else None),
            (delta_norm if compute_delta_norm else None),
        )

    @staticmethod
    def backward(  # type: ignore[override]
        ctx,
        dO: Optional[torch.Tensor],
        dS_final: Optional[torch.Tensor],
        dDelta: Optional[torch.Tensor],
    ):
        saved = list(ctx.saved_tensors)
        qc, kc, vc, bc, Gamma, A, P, S_all, W_all = saved[:9]
        idx = 9
        w_norm = saved[idx] if ctx.has_wnorm else None
        if ctx.has_wnorm:
            idx += 1
        vmc = saved[idx] if ctx.has_vmc else None

        dQ, dK, dV, dlog_a, dbeta, dS_init = _wy_backward_ref(
            qc,
            kc,
            vc,
            bc,
            vmc,
            Gamma,
            A,
            P,
            S_all,
            W_all,
            w_norm,
            dO=dO,
            dS_final=dS_final if ctx.return_final_state else None,
            dDelta=dDelta if ctx.compute_delta_norm else None,
        )
        return (
            dQ,
            dK,
            dV,
            dlog_a.to(ctx.la_dtype),
            dbeta,
            None,
            dS_init.to(ctx.init_dtype) if ctx.has_init_state else None,
            None,
            None,
            None,
        )


# =============================================================================
# 2. Memory-Efficient SM_86 / SM_120 Triton v2.6 Kernels (bf16-native I/O)
# =============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _dot_fp32(a, b, USE_BF16_DOT: tl.constexpr):
        if USE_BF16_DOT:
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            return tl.dot(a, b, input_precision="ieee")

    @triton.jit
    def _inv_unit_lower_16(M16):
        """Exact 16x16 unit lower-triangular inverse (I + M16)^{-1} purely in fp32 registers."""
        offs = tl.arange(0, 16)
        M = tl.where(offs[:, None] > offs[None, :], M16, 0.0).to(tl.float32)
        A = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)
        for i in tl.static_range(1, 16):
            m_i = tl.sum(tl.where(offs[:, None] == i, M, 0.0), axis=0)
            row_i = -tl.sum(m_i[:, None] * A, axis=0)
            A = tl.where(offs[:, None] == i, A + row_i[None, :], A)
        return A

    @triton.jit
    def _fwd_stage1a_prep_L_v26_kernel(
        K_ptr,
        LogA_ptr,
        Beta_ptr,
        Gamma_ptr,
        L_ptr,
        DK: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_l_c,
        stride_l_bh,
        stride_l_r,
        stride_l_k,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        od = tl.arange(0, BLOCK_DK)
        d_mask = (oc[:, None] < BLOCK_C) & (od[None, :] < DK)

        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh
        log_a = tl.load(LogA_ptr + s_base + oc * stride_s_t).to(tl.float32)
        beta = tl.load(Beta_ptr + s_base + oc * stride_s_t).to(tl.float32)

        g = tl.cumsum(log_a, axis=0)
        tl.store(Gamma_ptr + s_base + oc * stride_s_t, g)

        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        K = tl.load(
            K_ptr + k_base + oc[:, None] * stride_k_t + od[None, :] * stride_k_d,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        KK = _dot_fp32(K, tl.trans(K), USE_BF16_DOT)
        mask_strict = oc[:, None] > oc[None, :]
        diff = tl.minimum(g[:, None] - g[None, :], 0.0)
        G_strict = tl.where(mask_strict, tl.exp(diff), 0.0)
        L_strict = beta[:, None] * (G_strict * KK)

        l_base = pid_c * stride_l_c + pid_bh * stride_l_bh
        tl.store(
            L_ptr + l_base + oc[:, None] * stride_l_r + oc[None, :] * stride_l_k,
            L_strict.to(L_ptr.dtype.element_ty),
        )

    @triton.jit
    def _fwd_stage1b_schur_inv_up_v26_kernel(
        L_ptr,
        K_ptr,
        V_ptr,
        Gamma_ptr,
        Beta_ptr,
        A_ptr,
        U_ptr,
        P_ptr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_DK_TILE: tl.constexpr,
        N_DK_TILES: tl.constexpr,
        BLOCK_DV_TILE: tl.constexpr,
        N_DV_TILES: tl.constexpr,
        STORE_A: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        stride_l_c,
        stride_l_bh,
        stride_l_r,
        stride_l_k,
        stride_a_c,
        stride_a_bh,
        stride_a_r,
        stride_a_k,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_v_c,
        stride_v_bh,
        stride_v_t,
        stride_v_d,
        stride_u_c,
        stride_u_bh,
        stride_u_t,
        stride_u_d,
        stride_p_c,
        stride_p_bh,
        stride_p_t,
        stride_p_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
    ):
        """Stage 1B v2.6: Exact 16->32->64 Block-Schur inverse + tiled U, P; skips A store when STORE_A=False."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        l_base = pid_c * stride_l_c + pid_bh * stride_l_bh
        a_base = pid_c * stride_a_c + pid_bh * stride_a_bh
        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        v_base = pid_c * stride_v_c + pid_bh * stride_v_bh
        u_base = pid_c * stride_u_c + pid_bh * stride_u_bh
        p_base = pid_c * stride_p_c + pid_bh * stride_p_bh
        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh

        o16 = tl.arange(0, 16)
        z16 = tl.zeros((16, 16), dtype=tl.float32)

        if BLOCK_C == 16:
            L00 = tl.load(L_ptr + l_base + o16[:, None] * stride_l_r + o16[None, :] * stride_l_k).to(tl.float32)
            A00 = _inv_unit_lower_16(L00)
            if STORE_A:
                tl.store(
                    A_ptr + a_base + o16[:, None] * stride_a_r + o16[None, :] * stride_a_k,
                    A00.to(A_ptr.dtype.element_ty),
                )

            b0 = tl.load(Beta_ptr + s_base + o16 * stride_s_t).to(tl.float32)
            bg0 = b0 * tl.exp(tl.load(Gamma_ptr + s_base + o16 * stride_s_t).to(tl.float32))

            for v_blk in tl.static_range(0, N_DV_TILES):
                odv = v_blk * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)
                dv_mask = (o16[:, None] < 16) & (odv[None, :] < DV)
                V0 = tl.load(
                    V_ptr + v_base + o16[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                U0 = _dot_fp32(A00, b0[:, None] * V0, USE_BF16_DOT)
                tl.store(
                    U_ptr + u_base + o16[:, None] * stride_u_t + odv[None, :] * stride_u_d,
                    U0.to(U_ptr.dtype.element_ty),
                    mask=dv_mask,
                )

            for k_blk in tl.static_range(0, N_DK_TILES):
                odk = k_blk * BLOCK_DK_TILE + tl.arange(0, BLOCK_DK_TILE)
                dk_mask = (o16[:, None] < 16) & (odk[None, :] < DK)
                K0 = tl.load(
                    K_ptr + k_base + o16[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                P0 = _dot_fp32(A00, bg0[:, None] * K0, USE_BF16_DOT)
                tl.store(
                    P_ptr + p_base + o16[:, None] * stride_p_t + odk[None, :] * stride_p_d,
                    P0.to(P_ptr.dtype.element_ty),
                    mask=dk_mask,
                )
        elif BLOCK_C == 32:
            r0 = o16
            r1 = o16 + 16
            L00 = tl.load(L_ptr + l_base + r0[:, None] * stride_l_r + r0[None, :] * stride_l_k).to(tl.float32)
            L11 = tl.load(L_ptr + l_base + r1[:, None] * stride_l_r + r1[None, :] * stride_l_k).to(tl.float32)
            L10 = tl.load(L_ptr + l_base + r1[:, None] * stride_l_r + r0[None, :] * stride_l_k).to(tl.float32)

            A00 = _inv_unit_lower_16(L00)
            A11 = _inv_unit_lower_16(L11)
            A10 = -tl.dot(tl.dot(A11, L10, input_precision="ieee"), A00, input_precision="ieee")

            if STORE_A:
                tl.store(A_ptr + a_base + r0[:, None] * stride_a_r + r0[None, :] * stride_a_k, A00.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r0[:, None] * stride_a_r + r1[None, :] * stride_a_k, z16.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r1[:, None] * stride_a_r + r0[None, :] * stride_a_k, A10.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r1[:, None] * stride_a_r + r1[None, :] * stride_a_k, A11.to(A_ptr.dtype.element_ty))

            b0 = tl.load(Beta_ptr + s_base + r0 * stride_s_t).to(tl.float32)
            b1 = tl.load(Beta_ptr + s_base + r1 * stride_s_t).to(tl.float32)
            for v_blk in tl.static_range(0, N_DV_TILES):
                odv = v_blk * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)
                dv_mask = (o16[:, None] < 16) & (odv[None, :] < DV)
                BV0 = b0[:, None] * tl.load(
                    V_ptr + v_base + r0[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                BV1 = b1[:, None] * tl.load(
                    V_ptr + v_base + r1[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                U0 = _dot_fp32(A00, BV0, USE_BF16_DOT)
                U1 = _dot_fp32(A10, BV0, USE_BF16_DOT) + _dot_fp32(A11, BV1, USE_BF16_DOT)
                tl.store(U_ptr + u_base + r0[:, None] * stride_u_t + odv[None, :] * stride_u_d, U0.to(U_ptr.dtype.element_ty), mask=dv_mask)
                tl.store(U_ptr + u_base + r1[:, None] * stride_u_t + odv[None, :] * stride_u_d, U1.to(U_ptr.dtype.element_ty), mask=dv_mask)

            bg0 = b0 * tl.exp(tl.load(Gamma_ptr + s_base + r0 * stride_s_t).to(tl.float32))
            bg1 = b1 * tl.exp(tl.load(Gamma_ptr + s_base + r1 * stride_s_t).to(tl.float32))
            for k_blk in tl.static_range(0, N_DK_TILES):
                odk = k_blk * BLOCK_DK_TILE + tl.arange(0, BLOCK_DK_TILE)
                dk_mask = (o16[:, None] < 16) & (odk[None, :] < DK)
                BK0 = bg0[:, None] * tl.load(
                    K_ptr + k_base + r0[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                BK1 = bg1[:, None] * tl.load(
                    K_ptr + k_base + r1[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                P0 = _dot_fp32(A00, BK0, USE_BF16_DOT)
                P1 = _dot_fp32(A10, BK0, USE_BF16_DOT) + _dot_fp32(A11, BK1, USE_BF16_DOT)
                tl.store(P_ptr + p_base + r0[:, None] * stride_p_t + odk[None, :] * stride_p_d, P0.to(P_ptr.dtype.element_ty), mask=dk_mask)
                tl.store(P_ptr + p_base + r1[:, None] * stride_p_t + odk[None, :] * stride_p_d, P1.to(P_ptr.dtype.element_ty), mask=dk_mask)
        else:
            r0 = o16
            r1 = o16 + 16
            r2 = o16 + 32
            r3 = o16 + 48

            L00 = tl.load(L_ptr + l_base + r0[:, None] * stride_l_r + r0[None, :] * stride_l_k).to(tl.float32)
            L11 = tl.load(L_ptr + l_base + r1[:, None] * stride_l_r + r1[None, :] * stride_l_k).to(tl.float32)
            L22 = tl.load(L_ptr + l_base + r2[:, None] * stride_l_r + r2[None, :] * stride_l_k).to(tl.float32)
            L33 = tl.load(L_ptr + l_base + r3[:, None] * stride_l_r + r3[None, :] * stride_l_k).to(tl.float32)

            A00 = _inv_unit_lower_16(L00)
            A11 = _inv_unit_lower_16(L11)
            A22 = _inv_unit_lower_16(L22)
            A33 = _inv_unit_lower_16(L33)

            L10 = tl.load(L_ptr + l_base + r1[:, None] * stride_l_r + r0[None, :] * stride_l_k).to(tl.float32)
            L32 = tl.load(L_ptr + l_base + r3[:, None] * stride_l_r + r2[None, :] * stride_l_k).to(tl.float32)
            A10 = -tl.dot(tl.dot(A11, L10, input_precision="ieee"), A00, input_precision="ieee")
            A32 = -tl.dot(tl.dot(A33, L32, input_precision="ieee"), A22, input_precision="ieee")

            L20 = tl.load(L_ptr + l_base + r2[:, None] * stride_l_r + r0[None, :] * stride_l_k).to(tl.float32)
            L21 = tl.load(L_ptr + l_base + r2[:, None] * stride_l_r + r1[None, :] * stride_l_k).to(tl.float32)
            L30 = tl.load(L_ptr + l_base + r3[:, None] * stride_l_r + r0[None, :] * stride_l_k).to(tl.float32)
            L31 = tl.load(L_ptr + l_base + r3[:, None] * stride_l_r + r1[None, :] * stride_l_k).to(tl.float32)

            M20 = tl.dot(A22, L20, input_precision="ieee")
            M21 = tl.dot(A22, L21, input_precision="ieee")
            M30 = tl.dot(A32, L20, input_precision="ieee") + tl.dot(A33, L30, input_precision="ieee")
            M31 = tl.dot(A32, L21, input_precision="ieee") + tl.dot(A33, L31, input_precision="ieee")

            A20 = -(tl.dot(M20, A00, input_precision="ieee") + tl.dot(M21, A10, input_precision="ieee"))
            A21 = -tl.dot(M21, A11, input_precision="ieee")
            A30 = -(tl.dot(M30, A00, input_precision="ieee") + tl.dot(M31, A10, input_precision="ieee"))
            A31 = -tl.dot(M31, A11, input_precision="ieee")

            if STORE_A:
                tl.store(A_ptr + a_base + r0[:, None] * stride_a_r + r0[None, :] * stride_a_k, A00.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r0[:, None] * stride_a_r + r1[None, :] * stride_a_k, z16.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r0[:, None] * stride_a_r + r2[None, :] * stride_a_k, z16.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r0[:, None] * stride_a_r + r3[None, :] * stride_a_k, z16.to(A_ptr.dtype.element_ty))

                tl.store(A_ptr + a_base + r1[:, None] * stride_a_r + r0[None, :] * stride_a_k, A10.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r1[:, None] * stride_a_r + r1[None, :] * stride_a_k, A11.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r1[:, None] * stride_a_r + r2[None, :] * stride_a_k, z16.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r1[:, None] * stride_a_r + r3[None, :] * stride_a_k, z16.to(A_ptr.dtype.element_ty))

                tl.store(A_ptr + a_base + r2[:, None] * stride_a_r + r0[None, :] * stride_a_k, A20.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r2[:, None] * stride_a_r + r1[None, :] * stride_a_k, A21.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r2[:, None] * stride_a_r + r2[None, :] * stride_a_k, A22.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r2[:, None] * stride_a_r + r3[None, :] * stride_a_k, z16.to(A_ptr.dtype.element_ty))

                tl.store(A_ptr + a_base + r3[:, None] * stride_a_r + r0[None, :] * stride_a_k, A30.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r3[:, None] * stride_a_r + r1[None, :] * stride_a_k, A31.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r3[:, None] * stride_a_r + r2[None, :] * stride_a_k, A32.to(A_ptr.dtype.element_ty))
                tl.store(A_ptr + a_base + r3[:, None] * stride_a_r + r3[None, :] * stride_a_k, A33.to(A_ptr.dtype.element_ty))

            b0 = tl.load(Beta_ptr + s_base + r0 * stride_s_t).to(tl.float32)
            b1 = tl.load(Beta_ptr + s_base + r1 * stride_s_t).to(tl.float32)
            b2 = tl.load(Beta_ptr + s_base + r2 * stride_s_t).to(tl.float32)
            b3 = tl.load(Beta_ptr + s_base + r3 * stride_s_t).to(tl.float32)

            for v_blk in tl.static_range(0, N_DV_TILES):
                odv = v_blk * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)
                dv_mask = (o16[:, None] < 16) & (odv[None, :] < DV)
                BV0 = b0[:, None] * tl.load(
                    V_ptr + v_base + r0[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                BV1 = b1[:, None] * tl.load(
                    V_ptr + v_base + r1[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                BV2 = b2[:, None] * tl.load(
                    V_ptr + v_base + r2[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                BV3 = b3[:, None] * tl.load(
                    V_ptr + v_base + r3[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)

                U0 = _dot_fp32(A00, BV0, USE_BF16_DOT)
                U1 = _dot_fp32(A10, BV0, USE_BF16_DOT) + _dot_fp32(A11, BV1, USE_BF16_DOT)
                U2 = (
                    _dot_fp32(A20, BV0, USE_BF16_DOT)
                    + _dot_fp32(A21, BV1, USE_BF16_DOT)
                    + _dot_fp32(A22, BV2, USE_BF16_DOT)
                )
                U3 = (
                    _dot_fp32(A30, BV0, USE_BF16_DOT)
                    + _dot_fp32(A31, BV1, USE_BF16_DOT)
                    + _dot_fp32(A32, BV2, USE_BF16_DOT)
                    + _dot_fp32(A33, BV3, USE_BF16_DOT)
                )
                tl.store(U_ptr + u_base + r0[:, None] * stride_u_t + odv[None, :] * stride_u_d, U0.to(U_ptr.dtype.element_ty), mask=dv_mask)
                tl.store(U_ptr + u_base + r1[:, None] * stride_u_t + odv[None, :] * stride_u_d, U1.to(U_ptr.dtype.element_ty), mask=dv_mask)
                tl.store(U_ptr + u_base + r2[:, None] * stride_u_t + odv[None, :] * stride_u_d, U2.to(U_ptr.dtype.element_ty), mask=dv_mask)
                tl.store(U_ptr + u_base + r3[:, None] * stride_u_t + odv[None, :] * stride_u_d, U3.to(U_ptr.dtype.element_ty), mask=dv_mask)

            bg0 = b0 * tl.exp(tl.load(Gamma_ptr + s_base + r0 * stride_s_t).to(tl.float32))
            bg1 = b1 * tl.exp(tl.load(Gamma_ptr + s_base + r1 * stride_s_t).to(tl.float32))
            bg2 = b2 * tl.exp(tl.load(Gamma_ptr + s_base + r2 * stride_s_t).to(tl.float32))
            bg3 = b3 * tl.exp(tl.load(Gamma_ptr + s_base + r3 * stride_s_t).to(tl.float32))

            for k_blk in tl.static_range(0, N_DK_TILES):
                odk = k_blk * BLOCK_DK_TILE + tl.arange(0, BLOCK_DK_TILE)
                dk_mask = (o16[:, None] < 16) & (odk[None, :] < DK)
                BK0 = bg0[:, None] * tl.load(
                    K_ptr + k_base + r0[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                BK1 = bg1[:, None] * tl.load(
                    K_ptr + k_base + r1[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                BK2 = bg2[:, None] * tl.load(
                    K_ptr + k_base + r2[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                BK3 = bg3[:, None] * tl.load(
                    K_ptr + k_base + r3[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)

                P0 = _dot_fp32(A00, BK0, USE_BF16_DOT)
                P1 = _dot_fp32(A10, BK0, USE_BF16_DOT) + _dot_fp32(A11, BK1, USE_BF16_DOT)
                P2 = (
                    _dot_fp32(A20, BK0, USE_BF16_DOT)
                    + _dot_fp32(A21, BK1, USE_BF16_DOT)
                    + _dot_fp32(A22, BK2, USE_BF16_DOT)
                )
                P3 = (
                    _dot_fp32(A30, BK0, USE_BF16_DOT)
                    + _dot_fp32(A31, BK1, USE_BF16_DOT)
                    + _dot_fp32(A32, BK2, USE_BF16_DOT)
                    + _dot_fp32(A33, BK3, USE_BF16_DOT)
                )
                tl.store(P_ptr + p_base + r0[:, None] * stride_p_t + odk[None, :] * stride_p_d, P0.to(P_ptr.dtype.element_ty), mask=dk_mask)
                tl.store(P_ptr + p_base + r1[:, None] * stride_p_t + odk[None, :] * stride_p_d, P1.to(P_ptr.dtype.element_ty), mask=dk_mask)
                tl.store(P_ptr + p_base + r2[:, None] * stride_p_t + odk[None, :] * stride_p_d, P2.to(P_ptr.dtype.element_ty), mask=dk_mask)
                tl.store(P_ptr + p_base + r3[:, None] * stride_p_t + odk[None, :] * stride_p_d, P3.to(P_ptr.dtype.element_ty), mask=dk_mask)

    @triton.jit
    def _fwd_stage2_state_scan_v26_kernel(
        K_ptr,
        U_ptr,
        P_ptr,
        Gamma_ptr,
        S_init_ptr,
        S_all_ptr,
        W_all_ptr,
        S_final_ptr,
        NC,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        HAS_INIT_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_u_c,
        stride_u_bh,
        stride_u_t,
        stride_u_d,
        stride_p_c,
        stride_p_bh,
        stride_p_t,
        stride_p_d,
        stride_w_c,
        stride_w_bh,
        stride_w_t,
        stride_w_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_st_c,
        stride_st_bh,
        stride_st_dk,
        stride_st_dv,
        stride_sf_bh,
        stride_sf_dk,
        stride_sf_dv,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_dv = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        odk = tl.arange(0, BLOCK_DK)
        odv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)
        dk_mask = odk < DK
        dv_mask = odv < DV
        dk_mask_c = (oc[:, None] < BLOCK_C) & dk_mask[None, :]
        dv_mask_c = (oc[:, None] < BLOCK_C) & dv_mask[None, :]
        st_mask = dk_mask[:, None] & dv_mask[None, :]

        if HAS_INIT_STATE:
            S = tl.load(
                S_init_ptr + pid_bh * stride_sf_bh + odk[:, None] * stride_sf_dk + odv[None, :] * stride_sf_dv,
                mask=st_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            S = tl.zeros((BLOCK_DK, BLOCK_DV), dtype=tl.float32)

        zero64 = pid_bh - pid_bh
        for c in range(0, NC):
            c64 = c + zero64
            st_base = c64 * stride_st_c + pid_bh * stride_st_bh
            tl.store(
                S_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                S.to(S_all_ptr.dtype.element_ty),
                mask=st_mask,
            )

            k_base = c64 * stride_k_c + pid_bh * stride_k_bh
            u_base = c64 * stride_u_c + pid_bh * stride_u_bh
            p_base = c64 * stride_p_c + pid_bh * stride_p_bh
            w_base = c64 * stride_w_c + pid_bh * stride_w_bh
            s_base = c64 * stride_s_c + pid_bh * stride_s_bh

            U_c = tl.load(
                U_ptr + u_base + oc[:, None] * stride_u_t + odv[None, :] * stride_u_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            P_c = tl.load(
                P_ptr + p_base + oc[:, None] * stride_p_t + odk[None, :] * stride_p_d,
                mask=dk_mask_c,
                other=0.0,
            ).to(tl.float32)

            W_c = U_c - tl.dot(P_c, S, input_precision="ieee")
            tl.store(
                W_all_ptr + w_base + oc[:, None] * stride_w_t + odv[None, :] * stride_w_d,
                W_c.to(W_all_ptr.dtype.element_ty),
                mask=dv_mask_c,
            )

            K_c = tl.load(
                K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                mask=dk_mask_c,
                other=0.0,
            ).to(tl.float32)
            g_c = tl.load(Gamma_ptr + s_base + oc * stride_s_t).to(tl.float32)
            g_end = tl.sum(tl.where(oc == (BLOCK_C - 1), g_c, 0.0), axis=0)
            gamma_end = tl.exp(g_end)
            eta = tl.exp(tl.minimum(g_end - g_c, 0.0))
            K_tilde = K_c * eta[:, None]

            # Strict IEEE fp32 state carry (D1 fix: NEVER downcast S or K_tilde^T @ W_c to 7-bit bf16!)
            S = S * gamma_end + tl.dot(tl.trans(K_tilde), W_c, input_precision="ieee")

        if STORE_FINAL_STATE:
            tl.store(
                S_final_ptr + pid_bh * stride_sf_bh + odk[:, None] * stride_sf_dk + odv[None, :] * stride_sf_dv,
                S.to(S_final_ptr.dtype.element_ty),
                mask=st_mask,
            )

    @triton.jit
    def _fwd_stage3_out_surprise_v26_kernel(
        Q_ptr,
        K_ptr,
        Gamma_ptr,
        Beta_ptr,
        VM_ptr,
        S_all_ptr,
        W_all_ptr,
        O_ptr,
        DeltaNorm_ptr,
        WNorm_ptr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV_TILE: tl.constexpr,
        N_DV_TILES: tl.constexpr,
        HAS_VM: tl.constexpr,
        COMPUTE_DELTA_NORM: tl.constexpr,
        STORE_WNORM: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        stride_q_c,
        stride_q_bh,
        stride_q_t,
        stride_q_d,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_w_c,
        stride_w_bh,
        stride_w_t,
        stride_w_d,
        stride_o_c,
        stride_o_bh,
        stride_o_t,
        stride_o_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_st_c,
        stride_st_bh,
        stride_st_dk,
        stride_st_dv,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        odk = tl.arange(0, BLOCK_DK)
        dk_mask = odk < DK
        dk_mask_c = (oc[:, None] < BLOCK_C) & dk_mask[None, :]

        q_base = pid_c * stride_q_c + pid_bh * stride_q_bh
        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        w_base = pid_c * stride_w_c + pid_bh * stride_w_bh
        o_base = pid_c * stride_o_c + pid_bh * stride_o_bh
        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh
        st_base = pid_c * stride_st_c + pid_bh * stride_st_bh

        Q_c = tl.load(
            Q_ptr + q_base + oc[:, None] * stride_q_t + odk[None, :] * stride_q_d,
            mask=dk_mask_c,
            other=0.0,
        ).to(tl.float32)
        K_c = tl.load(
            K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            mask=dk_mask_c,
            other=0.0,
        ).to(tl.float32)

        g = tl.load(Gamma_ptr + s_base + oc * stride_s_t).to(tl.float32)
        gamma = tl.exp(g)

        mask_strict = oc[:, None] > oc[None, :]
        mask_diag = oc[:, None] == oc[None, :]
        diff = tl.minimum(g[:, None] - g[None, :], 0.0)
        G_incl = tl.where(mask_strict, tl.exp(diff), 0.0) + tl.where(mask_diag, 1.0, 0.0)

        QK = _dot_fp32(Q_c, tl.trans(K_c), USE_BF16_DOT)
        D_mat = G_incl * QK

        w_sq_sum = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for v_blk in tl.static_range(0, N_DV_TILES):
            odv = v_blk * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)
            dv_mask = odv < DV
            dv_mask_c = (oc[:, None] < BLOCK_C) & dv_mask[None, :]

            W_v = tl.load(
                W_all_ptr + w_base + oc[:, None] * stride_w_t + odv[None, :] * stride_w_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            S_v = tl.load(
                S_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                mask=dk_mask[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            # Strict IEEE fp32 state readout (D1 fix: never downcast fp32 state S to bf16!)
            O_v = gamma[:, None] * tl.dot(Q_c, S_v, input_precision="ieee") + _dot_fp32(D_mat, W_v, USE_BF16_DOT)
            tl.store(
                O_ptr + o_base + oc[:, None] * stride_o_t + odv[None, :] * stride_o_d,
                O_v.to(O_ptr.dtype.element_ty),
                mask=dv_mask_c,
            )
            if COMPUTE_DELTA_NORM:
                w_sq_sum = w_sq_sum + tl.sum(W_v * W_v, axis=1)

        if COMPUTE_DELTA_NORM:
            beta = tl.load(Beta_ptr + s_base + oc * stride_s_t).to(tl.float32)
            w_norm = tl.sqrt(w_sq_sum + 1e-12)
            if STORE_WNORM:
                tl.store(WNorm_ptr + s_base + oc * stride_s_t, w_norm)
            b_clamped = tl.maximum(beta, 1e-6)
            dn = w_norm / b_clamped
            if HAS_VM:
                vm = tl.load(VM_ptr + s_base + oc * stride_s_t)
                act = vm != 0
            else:
                act = beta > 0.0
            dn = tl.where(act, dn, 0.0)
            tl.store(DeltaNorm_ptr + s_base + oc * stride_s_t, dn.to(DeltaNorm_ptr.dtype.element_ty))

    @triton.jit
    def _bwd_stage1_local_v26_kernel(
        Q_ptr,
        K_ptr,
        Gamma_ptr,
        Beta_ptr,
        VM_ptr,
        S_all_ptr,
        W_all_ptr,
        WNorm_ptr,
        dO_ptr,
        dDelta_ptr,
        dQ_ptr,
        dW3_ptr,
        dSO_ptr,
        dKO_ptr,
        dgO_ptr,
        dbDelta_ptr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV_TILE: tl.constexpr,
        N_DV_TILES: tl.constexpr,
        HAS_VM: tl.constexpr,
        HAS_DDELTA: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        stride_q_c,
        stride_q_bh,
        stride_q_t,
        stride_q_d,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_w_c,
        stride_w_bh,
        stride_w_t,
        stride_w_d,
        stride_do_c,
        stride_do_bh,
        stride_do_t,
        stride_do_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_st_c,
        stride_st_bh,
        stride_st_dk,
        stride_st_dv,
        stride_dso_c,
        stride_dso_bh,
        stride_dso_dk,
        stride_dso_dv,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        odk = tl.arange(0, BLOCK_DK)
        dk_mask = odk < DK
        dk_mask_c = (oc[:, None] < BLOCK_C) & dk_mask[None, :]

        q_base = pid_c * stride_q_c + pid_bh * stride_q_bh
        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        w_base = pid_c * stride_w_c + pid_bh * stride_w_bh
        do_base = pid_c * stride_do_c + pid_bh * stride_do_bh
        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh
        st_base = pid_c * stride_st_c + pid_bh * stride_st_bh
        dso_base = pid_c * stride_dso_c + pid_bh * stride_dso_bh

        Q_c = tl.load(Q_ptr + q_base + oc[:, None] * stride_q_t + odk[None, :] * stride_q_d, mask=dk_mask_c, other=0.0).to(tl.float32)
        K_c = tl.load(K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d, mask=dk_mask_c, other=0.0).to(tl.float32)

        g = tl.load(Gamma_ptr + s_base + oc * stride_s_t).to(tl.float32)
        beta = tl.load(Beta_ptr + s_base + oc * stride_s_t).to(tl.float32)
        gamma = tl.exp(g)

        mask_strict = oc[:, None] > oc[None, :]
        mask_diag = oc[:, None] == oc[None, :]
        diff = tl.minimum(g[:, None] - g[None, :], 0.0)
        G_strict = tl.where(mask_strict, tl.exp(diff), 0.0)
        G_incl = G_strict + tl.where(mask_diag, 1.0, 0.0)

        QK = _dot_fp32(Q_c, tl.trans(K_c), USE_BF16_DOT)
        D_mat = G_incl * QK

        if HAS_DDELTA:
            dD_in = tl.load(dDelta_ptr + s_base + oc * stride_s_t).to(tl.float32)
            w_norm = tl.load(WNorm_ptr + s_base + oc * stride_s_t).to(tl.float32)
            if HAS_VM:
                vm = tl.load(VM_ptr + s_base + oc * stride_s_t)
                act = vm != 0
            else:
                act = beta > 0.0
            d_act = tl.where(act, dD_in, 0.0)
            b_clamped = tl.maximum(beta, 1e-6)
            w_delta_scale = d_act / (b_clamped * w_norm)
            db_delta = tl.where(beta > 1e-6, -d_act * w_norm / (b_clamped * b_clamped), 0.0)
        else:
            w_delta_scale = tl.zeros((BLOCK_C,), dtype=tl.float32)
            db_delta = tl.zeros((BLOCK_C,), dtype=tl.float32)

        tl.store(dbDelta_ptr + s_base + oc * stride_s_t, db_delta)

        dO_St = tl.zeros((BLOCK_C, BLOCK_DK), dtype=tl.float32)
        dD = tl.zeros((BLOCK_C, BLOCK_C), dtype=tl.float32)

        for v_blk in tl.static_range(0, N_DV_TILES):
            odv = v_blk * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)
            dv_mask = odv < DV
            dv_mask_c = (oc[:, None] < BLOCK_C) & dv_mask[None, :]

            W_v = tl.load(W_all_ptr + w_base + oc[:, None] * stride_w_t + odv[None, :] * stride_w_d, mask=dv_mask_c, other=0.0).to(tl.float32)
            dO_v = tl.load(dO_ptr + do_base + oc[:, None] * stride_do_t + odv[None, :] * stride_do_d, mask=dv_mask_c, other=0.0).to(tl.float32)
            S_v = tl.load(S_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv, mask=dk_mask[:, None] & dv_mask[None, :], other=0.0).to(tl.float32)

            dW_3_v = _dot_fp32(tl.trans(D_mat), dO_v, USE_BF16_DOT)
            if HAS_DDELTA:
                dW_3_v = dW_3_v + w_delta_scale[:, None] * W_v
            tl.store(dW3_ptr + do_base + oc[:, None] * stride_do_t + odv[None, :] * stride_do_d, dW_3_v, mask=dv_mask_c)

            dS_O_v = _dot_fp32(tl.trans(Q_c), gamma[:, None] * dO_v, USE_BF16_DOT)
            tl.store(dSO_ptr + dso_base + odk[:, None] * stride_dso_dk + odv[None, :] * stride_dso_dv, dS_O_v, mask=dk_mask[:, None] & dv_mask[None, :])

            dO_St = dO_St + _dot_fp32(dO_v, tl.trans(S_v), USE_BF16_DOT)
            dD = dD + _dot_fp32(dO_v, tl.trans(W_v), USE_BF16_DOT)

        dD_G = G_incl * dD
        dQ_c = gamma[:, None] * dO_St + _dot_fp32(dD_G, K_c, USE_BF16_DOT)
        tl.store(dQ_ptr + q_base + oc[:, None] * stride_q_t + odk[None, :] * stride_q_d, dQ_c.to(dQ_ptr.dtype.element_ty), mask=dk_mask_c)

        dK_O = _dot_fp32(tl.trans(dD_G), Q_c, USE_BF16_DOT)
        tl.store(dKO_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d, dK_O, mask=dk_mask_c)

        dg_state = gamma * tl.sum(Q_c * dO_St, axis=1)
        E_O = G_strict * QK * dD
        dg_O = dg_state + tl.sum(E_O, axis=1) - tl.sum(E_O, axis=0)
        tl.store(dgO_ptr + s_base + oc * stride_s_t, dg_O)

    @triton.jit
    def _bwd_stage2_rev_state_scan_v26_kernel(
        K_ptr,
        P_ptr,
        Gamma_ptr,
        dW3_ptr,
        dSO_ptr,
        dS_final_ptr,
        dS_next_all_ptr,
        dW_all_ptr,
        dS_init_ptr,
        NC,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        HAS_DS_FINAL: tl.constexpr,
        STORE_DS_INIT: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_p_c,
        stride_p_bh,
        stride_p_t,
        stride_p_d,
        stride_dw_c,
        stride_dw_bh,
        stride_dw_t,
        stride_dw_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_dso_c,
        stride_dso_bh,
        stride_dso_dk,
        stride_dso_dv,
        stride_sf_bh,
        stride_sf_dk,
        stride_sf_dv,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_dv = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        odk = tl.arange(0, BLOCK_DK)
        odv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)
        dk_mask = odk < DK
        dv_mask = odv < DV
        dk_mask_c = (oc[:, None] < BLOCK_C) & dk_mask[None, :]
        dv_mask_c = (oc[:, None] < BLOCK_C) & dv_mask[None, :]
        st_mask = dk_mask[:, None] & dv_mask[None, :]

        if HAS_DS_FINAL:
            dS = tl.load(
                dS_final_ptr + pid_bh * stride_sf_bh + odk[:, None] * stride_sf_dk + odv[None, :] * stride_sf_dv,
                mask=st_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            dS = tl.zeros((BLOCK_DK, BLOCK_DV), dtype=tl.float32)

        zero64 = pid_bh - pid_bh
        for c_rev in range(0, NC):
            c = NC - 1 - c_rev
            c64 = c + zero64

            dso_base = c64 * stride_dso_c + pid_bh * stride_dso_bh
            tl.store(
                dS_next_all_ptr + dso_base + odk[:, None] * stride_dso_dk + odv[None, :] * stride_dso_dv,
                dS,
                mask=st_mask,
            )

            k_base = c64 * stride_k_c + pid_bh * stride_k_bh
            p_base = c64 * stride_p_c + pid_bh * stride_p_bh
            dw_base = c64 * stride_dw_c + pid_bh * stride_dw_bh
            s_base = c64 * stride_s_c + pid_bh * stride_s_bh

            K_c = tl.load(K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d, mask=dk_mask_c, other=0.0).to(tl.float32)
            dW3_c = tl.load(dW3_ptr + dw_base + oc[:, None] * stride_dw_t + odv[None, :] * stride_dw_d, mask=dv_mask_c, other=0.0).to(tl.float32)
            g_c = tl.load(Gamma_ptr + s_base + oc * stride_s_t).to(tl.float32)

            g_end = tl.sum(tl.where(oc == (BLOCK_C - 1), g_c, 0.0), axis=0)
            gamma_end = tl.exp(g_end)
            eta = tl.exp(tl.minimum(g_end - g_c, 0.0))
            K_tilde = K_c * eta[:, None]

            dW_c = dW3_c + tl.dot(K_tilde, dS, input_precision="ieee")
            tl.store(dW_all_ptr + dw_base + oc[:, None] * stride_dw_t + odv[None, :] * stride_dw_d, dW_c, mask=dv_mask_c)

            P_c = tl.load(P_ptr + p_base + oc[:, None] * stride_p_t + odk[None, :] * stride_p_d, mask=dk_mask_c, other=0.0).to(tl.float32)
            dSO_c = tl.load(dSO_ptr + dso_base + odk[:, None] * stride_dso_dk + odv[None, :] * stride_dso_dv, mask=st_mask, other=0.0).to(tl.float32)
            dS = dS * gamma_end + dSO_c - tl.dot(tl.trans(P_c), dW_c, input_precision="ieee")

        if STORE_DS_INIT:
            tl.store(
                dS_init_ptr + pid_bh * stride_sf_bh + odk[:, None] * stride_sf_dk + odv[None, :] * stride_sf_dv,
                dS.to(dS_init_ptr.dtype.element_ty),
                mask=st_mask,
            )

    @triton.jit
    def _bwd_stage3_wy_final_v26_kernel(
        K_ptr,
        V_ptr,
        Gamma_ptr,
        Beta_ptr,
        A_ptr,
        S_all_ptr,
        W_all_ptr,
        dW_all_ptr,
        dS_next_all_ptr,
        dKO_ptr,
        dgO_ptr,
        dbDelta_ptr,
        dK_ptr,
        dV_ptr,
        dLogA_ptr,
        dBeta_ptr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV_TILE: tl.constexpr,
        N_DV_TILES: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_v_c,
        stride_v_bh,
        stride_v_t,
        stride_v_d,
        stride_w_c,
        stride_w_bh,
        stride_w_t,
        stride_w_d,
        stride_dw_c,
        stride_dw_bh,
        stride_dw_t,
        stride_dw_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_a_c,
        stride_a_bh,
        stride_a_r,
        stride_a_k,
        stride_st_c,
        stride_st_bh,
        stride_st_dk,
        stride_st_dv,
        stride_dso_c,
        stride_dso_bh,
        stride_dso_dk,
        stride_dso_dv,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        odk = tl.arange(0, BLOCK_DK)
        dk_mask = odk < DK
        dk_mask_c = (oc[:, None] < BLOCK_C) & dk_mask[None, :]

        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        v_base = pid_c * stride_v_c + pid_bh * stride_v_bh
        w_base = pid_c * stride_w_c + pid_bh * stride_w_bh
        dw_base = pid_c * stride_dw_c + pid_bh * stride_dw_bh
        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh
        a_base = pid_c * stride_a_c + pid_bh * stride_a_bh
        st_base = pid_c * stride_st_c + pid_bh * stride_st_bh
        dso_base = pid_c * stride_dso_c + pid_bh * stride_dso_bh

        A_c = tl.load(A_ptr + a_base + oc[:, None] * stride_a_r + oc[None, :] * stride_a_k).to(tl.float32)
        A_t = tl.trans(A_c)

        g = tl.load(Gamma_ptr + s_base + oc * stride_s_t).to(tl.float32)
        beta = tl.load(Beta_ptr + s_base + oc * stride_s_t).to(tl.float32)
        gamma = tl.exp(g)
        g_end = tl.sum(tl.where(oc == (BLOCK_C - 1), g, 0.0), axis=0)
        gamma_end = tl.exp(g_end)
        eta = tl.exp(tl.minimum(g_end - g, 0.0))

        W_dSt = tl.zeros((BLOCK_C, BLOCK_DK), dtype=tl.float32)
        R_St = tl.zeros((BLOCK_C, BLOCK_DK), dtype=tl.float32)
        R_Wt = tl.zeros((BLOCK_C, BLOCK_C), dtype=tl.float32)
        rv_dot = tl.zeros((BLOCK_C,), dtype=tl.float32)
        s_ds_dot = tl.sum(tl.zeros((16,), dtype=tl.float32), axis=0)

        for v_blk in tl.static_range(0, N_DV_TILES):
            odv = v_blk * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)
            dv_mask = odv < DV
            dv_mask_c = (oc[:, None] < BLOCK_C) & dv_mask[None, :]
            st_mask = dk_mask[:, None] & dv_mask[None, :]

            W_v = tl.load(W_all_ptr + w_base + oc[:, None] * stride_w_t + odv[None, :] * stride_w_d, mask=dv_mask_c, other=0.0).to(tl.float32)
            S_v = tl.load(S_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv, mask=st_mask, other=0.0).to(tl.float32)
            dS_v = tl.load(dS_next_all_ptr + dso_base + odk[:, None] * stride_dso_dk + odv[None, :] * stride_dso_dv, mask=st_mask, other=0.0).to(tl.float32)

            W_dSt = W_dSt + _dot_fp32(W_v, tl.trans(dS_v), USE_BF16_DOT)
            s_ds_dot = s_ds_dot + tl.sum(tl.sum(S_v * dS_v, axis=1), axis=0)

            dW_v = tl.load(dW_all_ptr + dw_base + oc[:, None] * stride_dw_t + odv[None, :] * stride_dw_d, mask=dv_mask_c, other=0.0).to(tl.float32)
            R_v = _dot_fp32(A_t, dW_v, USE_BF16_DOT)
            dV_v = beta[:, None] * R_v
            tl.store(dV_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d, dV_v.to(dV_ptr.dtype.element_ty), mask=dv_mask_c)

            R_St = R_St + _dot_fp32(R_v, tl.trans(S_v), USE_BF16_DOT)
            R_Wt = R_Wt + _dot_fp32(R_v, tl.trans(W_v), USE_BF16_DOT)

            V_v = tl.load(V_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d, mask=dv_mask_c, other=0.0).to(tl.float32)
            rv_dot = rv_dot + tl.sum(R_v * V_v, axis=1)

        K_c = tl.load(K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d, mask=dk_mask_c, other=0.0).to(tl.float32)

        dK_S = eta[:, None] * W_dSt
        rho = eta * tl.sum(K_c * W_dSt, axis=1)
        rho_sum = tl.sum(rho, axis=0)
        dg_S = -rho + tl.where(oc == (BLOCK_C - 1), rho_sum + gamma_end * s_ds_dot, 0.0)

        dK_RP = -(beta * gamma)[:, None] * R_St
        rk_dot = tl.sum(R_St * K_c, axis=1)
        db_R = rv_dot - gamma * rk_dot
        dg_RP = -(beta * gamma) * rk_dot

        mask_strict = oc[:, None] > oc[None, :]
        diff = tl.minimum(g[:, None] - g[None, :], 0.0)
        G_strict = tl.where(mask_strict, tl.exp(diff), 0.0)
        M_bar = tl.where(mask_strict, -R_Wt, 0.0)
        KK = _dot_fp32(K_c, tl.trans(K_c), USE_BF16_DOT)
        G_M = G_strict * M_bar
        db_L = tl.sum(G_M * KK, axis=1)

        F_mat = beta[:, None] * G_M
        E_L = F_mat * KK
        dg_L = tl.sum(E_L, axis=1) - tl.sum(E_L, axis=0)
        dK_L = _dot_fp32(F_mat + tl.trans(F_mat), K_c, USE_BF16_DOT)

        dK_O = tl.load(dKO_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d, mask=dk_mask_c, other=0.0).to(tl.float32)
        dg_O = tl.load(dgO_ptr + s_base + oc * stride_s_t).to(tl.float32)
        db_delta = tl.load(dbDelta_ptr + s_base + oc * stride_s_t).to(tl.float32)

        dK_tot = dK_O + dK_S + dK_RP + dK_L
        tl.store(dK_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d, dK_tot.to(dK_ptr.dtype.element_ty), mask=dk_mask_c)
        tl.store(dBeta_ptr + s_base + oc * stride_s_t, db_delta + db_R + db_L)

        dg_tot = dg_O + dg_S + dg_RP + dg_L
        dlog_a = tl.sum(tl.where(oc[:, None] <= oc[None, :], dg_tot[None, :], 0.0), axis=1)
        tl.store(dLogA_ptr + s_base + oc * stride_s_t, dlog_a)


def _triton_wy_forward_v26(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    log_a: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor],
    init_state: Optional[torch.Tensor],
    return_final_state: bool,
    compute_delta_norm: bool,
    store_for_backward: bool,
    use_bf16_dot: bool,
    save_bf16: bool,
) -> Tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
]:
    """Launch v2.6 Triton forward kernels with bf16-native I/O and optional A/delta_norm skipping."""
    assert TRITON_AVAILABLE
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    device = qc.device
    io_dtype = qc.dtype  # bf16 or fp32 (never forces an O(N) fp32 copy of bf16 inputs!)

    q_in = qc.contiguous()
    k_in = kc.contiguous()
    v_in = vc.contiguous()
    laf = log_a.float().contiguous()
    bf = bc.float().contiguous()
    vm_u8 = vmc.to(torch.uint8).contiguous() if vmc is not None else None
    S0_f = init_state.float().contiguous() if init_state is not None else None

    inter_dtype = torch.bfloat16 if (save_bf16 and io_dtype in (torch.bfloat16, torch.float32)) else torch.float32

    BLOCK_DK = _next_pow2_min16(dk)
    BLOCK_DV = _next_pow2_min16(dv)
    large_d = max(BLOCK_DK, BLOCK_DV) >= 128

    BLOCK_DK_1B = 32 if BLOCK_DK >= 128 else BLOCK_DK
    BLOCK_DV_1B = 32 if BLOCK_DV >= 128 else BLOCK_DV
    N_DK_1B = (dk + BLOCK_DK_1B - 1) // BLOCK_DK_1B
    N_DV_1B = (dv + BLOCK_DV_1B - 1) // BLOCK_DV_1B

    BLOCK_DV_SCAN = 16 if large_d else (32 if max(BLOCK_DK, BLOCK_DV) >= 64 else BLOCK_DV)
    BLOCK_DV_TILE = 16 if large_d else BLOCK_DV
    N_DV_TILES = (dv + BLOCK_DV_TILE - 1) // BLOCK_DV_TILE
    nw = 4
    ns = 1

    Gamma = torch.empty((nc, BH, C), device=device, dtype=torch.float32)
    L_buf = torch.empty((nc, BH, C, C), device=device, dtype=torch.float32)
    A: Optional[torch.Tensor] = (
        torch.empty((nc, BH, C, C), device=device, dtype=inter_dtype) if store_for_backward else None
    )
    # Keep U (freed right after Stage 2) and P strictly fp32 so Stage 2 fp32 state carry S
    # never suffers bf16 truncation even during bf16 training (addresses D1 + #22 training note!).
    U = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    P = torch.empty((nc, BH, C, dk), device=device, dtype=torch.float32)

    _fwd_stage1a_prep_L_v26_kernel[(nc, BH)](
        k_in,
        laf,
        bf,
        Gamma,
        L_buf,
        DK=dk,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        USE_BF16_DOT=use_bf16_dot,
        stride_k_c=k_in.stride(0),
        stride_k_bh=k_in.stride(1),
        stride_k_t=k_in.stride(2),
        stride_k_d=k_in.stride(3),
        stride_s_c=laf.stride(0),
        stride_s_bh=laf.stride(1),
        stride_s_t=laf.stride(2),
        stride_l_c=L_buf.stride(0),
        stride_l_bh=L_buf.stride(1),
        stride_l_r=L_buf.stride(2),
        stride_l_k=L_buf.stride(3),
        num_warps=nw,
        num_stages=ns,
    )

    a_ptr = A if A is not None else L_buf
    _fwd_stage1b_schur_inv_up_v26_kernel[(nc, BH)](
        L_buf,
        k_in,
        v_in,
        Gamma,
        bf,
        a_ptr,
        U,
        P,
        DK=dk,
        DV=dv,
        BLOCK_C=C,
        BLOCK_DK_TILE=BLOCK_DK_1B,
        N_DK_TILES=N_DK_1B,
        BLOCK_DV_TILE=BLOCK_DV_1B,
        N_DV_TILES=N_DV_1B,
        STORE_A=store_for_backward,
        USE_BF16_DOT=use_bf16_dot,
        stride_l_c=L_buf.stride(0),
        stride_l_bh=L_buf.stride(1),
        stride_l_r=L_buf.stride(2),
        stride_l_k=L_buf.stride(3),
        stride_a_c=a_ptr.stride(0),
        stride_a_bh=a_ptr.stride(1),
        stride_a_r=a_ptr.stride(2),
        stride_a_k=a_ptr.stride(3),
        stride_k_c=k_in.stride(0),
        stride_k_bh=k_in.stride(1),
        stride_k_t=k_in.stride(2),
        stride_k_d=k_in.stride(3),
        stride_v_c=v_in.stride(0),
        stride_v_bh=v_in.stride(1),
        stride_v_t=v_in.stride(2),
        stride_v_d=v_in.stride(3),
        stride_u_c=U.stride(0),
        stride_u_bh=U.stride(1),
        stride_u_t=U.stride(2),
        stride_u_d=U.stride(3),
        stride_p_c=P.stride(0),
        stride_p_bh=P.stride(1),
        stride_p_t=P.stride(2),
        stride_p_d=P.stride(3),
        stride_s_c=laf.stride(0),
        stride_s_bh=laf.stride(1),
        stride_s_t=laf.stride(2),
        num_warps=nw,
        num_stages=ns,
    )

    del L_buf

    S_all = torch.empty((nc, BH, dk, dv), device=device, dtype=inter_dtype)
    W_all = torch.empty((nc, BH, C, dv), device=device, dtype=inter_dtype)
    S_final = torch.empty((BH, dk, dv), device=device, dtype=torch.float32) if return_final_state else None

    dummy_sf = S_all[0]
    sf_ptr = S_final if S_final is not None else dummy_sf
    si_ptr = S0_f if S0_f is not None else dummy_sf
    n_dv_tiles = (dv + BLOCK_DV_SCAN - 1) // BLOCK_DV_SCAN

    _fwd_stage2_state_scan_v26_kernel[(BH, n_dv_tiles)](
        k_in,
        U,
        P,
        Gamma,
        si_ptr,
        S_all,
        W_all,
        sf_ptr,
        NC=nc,
        DK=dk,
        DV=dv,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        BLOCK_DV=BLOCK_DV_SCAN,
        HAS_INIT_STATE=(S0_f is not None),
        STORE_FINAL_STATE=return_final_state,
        USE_BF16_DOT=use_bf16_dot,
        stride_k_c=k_in.stride(0),
        stride_k_bh=k_in.stride(1),
        stride_k_t=k_in.stride(2),
        stride_k_d=k_in.stride(3),
        stride_u_c=U.stride(0),
        stride_u_bh=U.stride(1),
        stride_u_t=U.stride(2),
        stride_u_d=U.stride(3),
        stride_p_c=P.stride(0),
        stride_p_bh=P.stride(1),
        stride_p_t=P.stride(2),
        stride_p_d=P.stride(3),
        stride_w_c=W_all.stride(0),
        stride_w_bh=W_all.stride(1),
        stride_w_t=W_all.stride(2),
        stride_w_d=W_all.stride(3),
        stride_s_c=laf.stride(0),
        stride_s_bh=laf.stride(1),
        stride_s_t=laf.stride(2),
        stride_st_c=S_all.stride(0),
        stride_st_bh=S_all.stride(1),
        stride_st_dk=S_all.stride(2),
        stride_st_dv=S_all.stride(3),
        stride_sf_bh=sf_ptr.stride(0),
        stride_sf_dk=sf_ptr.stride(1),
        stride_sf_dv=sf_ptr.stride(2),
        num_warps=nw,
        num_stages=ns,
    )

    del U
    if not store_for_backward:
        del P

    O_all = torch.empty((nc, BH, C, dv), device=device, dtype=io_dtype)
    delta_norm: Optional[torch.Tensor] = (
        torch.empty((nc, BH, C), device=device, dtype=torch.float32) if compute_delta_norm else None
    )
    w_norm: Optional[torch.Tensor] = (
        torch.empty((nc, BH, C), device=device, dtype=torch.float32)
        if (compute_delta_norm and store_for_backward)
        else None
    )

    vm_ptr = vm_u8 if vm_u8 is not None else Gamma
    dn_ptr = delta_norm if delta_norm is not None else Gamma
    wn_ptr = w_norm if w_norm is not None else Gamma

    _fwd_stage3_out_surprise_v26_kernel[(nc, BH)](
        q_in,
        k_in,
        Gamma,
        bf,
        vm_ptr,
        S_all,
        W_all,
        O_all,
        dn_ptr,
        wn_ptr,
        DK=dk,
        DV=dv,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        BLOCK_DV_TILE=BLOCK_DV_TILE,
        N_DV_TILES=N_DV_TILES,
        HAS_VM=(vm_u8 is not None),
        COMPUTE_DELTA_NORM=compute_delta_norm,
        STORE_WNORM=(w_norm is not None),
        USE_BF16_DOT=use_bf16_dot,
        stride_q_c=q_in.stride(0),
        stride_q_bh=q_in.stride(1),
        stride_q_t=q_in.stride(2),
        stride_q_d=q_in.stride(3),
        stride_k_c=k_in.stride(0),
        stride_k_bh=k_in.stride(1),
        stride_k_t=k_in.stride(2),
        stride_k_d=k_in.stride(3),
        stride_w_c=W_all.stride(0),
        stride_w_bh=W_all.stride(1),
        stride_w_t=W_all.stride(2),
        stride_w_d=W_all.stride(3),
        stride_o_c=O_all.stride(0),
        stride_o_bh=O_all.stride(1),
        stride_o_t=O_all.stride(2),
        stride_o_d=O_all.stride(3),
        stride_s_c=Gamma.stride(0),
        stride_s_bh=Gamma.stride(1),
        stride_s_t=Gamma.stride(2),
        stride_st_c=S_all.stride(0),
        stride_st_bh=S_all.stride(1),
        stride_st_dk=S_all.stride(2),
        stride_st_dv=S_all.stride(3),
        num_warps=nw,
        num_stages=ns,
    )

    if not store_for_backward:
        del S_all, W_all, Gamma
        return O_all, S_final, delta_norm, None

    assert A is not None
    return O_all, S_final, delta_norm, (Gamma, A, P, S_all, W_all, w_norm)


def _triton_wy_backward_v26(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor],
    Gamma: torch.Tensor,
    A: torch.Tensor,
    P: torch.Tensor,
    S_all: torch.Tensor,
    W_all: torch.Tensor,
    w_norm: Optional[torch.Tensor],
    dO: Optional[torch.Tensor],
    dS_final: Optional[torch.Tensor],
    dDelta: Optional[torch.Tensor],
    need_dS_init: bool,
    use_bf16_dot: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Launch v2.6 analytical backward kernels with native bf16/fp32 reads & outputs."""
    assert TRITON_AVAILABLE
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    device = qc.device

    q_in = qc.contiguous()
    k_in = kc.contiguous()
    v_in = vc.contiguous()
    bf = bc.float().contiguous()
    vm_u8 = vmc.to(torch.uint8).contiguous() if vmc is not None else None
    dO_in = (
        dO.contiguous()
        if dO is not None
        else torch.zeros((nc, BH, C, dv), device=device, dtype=q_in.dtype)
    )
    dSf_f = dS_final.float().contiguous() if dS_final is not None else None
    dD_f = dDelta.float().contiguous() if dDelta is not None else None

    if dD_f is not None and w_norm is None:
        w_norm = torch.sqrt(W_all.float().pow(2).sum(dim=-1) + 1e-12)

    BLOCK_DK = _next_pow2_min16(dk)
    BLOCK_DV = _next_pow2_min16(dv)
    large_d = max(BLOCK_DK, BLOCK_DV) >= 128
    BLOCK_DV_SCAN = 16 if large_d else (32 if max(BLOCK_DK, BLOCK_DV) >= 64 else BLOCK_DV)
    BLOCK_DV_TILE = 16 if large_d else BLOCK_DV
    N_DV_TILES = (dv + BLOCK_DV_TILE - 1) // BLOCK_DV_TILE
    nw = 4
    ns = 1

    dQ = torch.empty((nc, BH, C, dk), device=device, dtype=q_in.dtype)
    dW_3 = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    dS_O = torch.empty((nc, BH, dk, dv), device=device, dtype=torch.float32)
    dK_O = torch.empty((nc, BH, C, dk), device=device, dtype=torch.float32)
    dg_O = torch.empty((nc, BH, C), device=device, dtype=torch.float32)
    db_delta = torch.empty((nc, BH, C), device=device, dtype=torch.float32)

    vm_ptr = vm_u8 if vm_u8 is not None else Gamma
    dd_ptr = dD_f if dD_f is not None else Gamma
    wn_ptr = w_norm if w_norm is not None else Gamma

    _bwd_stage1_local_v26_kernel[(nc, BH)](
        q_in,
        k_in,
        Gamma,
        bf,
        vm_ptr,
        S_all,
        W_all,
        wn_ptr,
        dO_in,
        dd_ptr,
        dQ,
        dW_3,
        dS_O,
        dK_O,
        dg_O,
        db_delta,
        DK=dk,
        DV=dv,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        BLOCK_DV_TILE=BLOCK_DV_TILE,
        N_DV_TILES=N_DV_TILES,
        HAS_VM=(vm_u8 is not None),
        HAS_DDELTA=(dD_f is not None),
        USE_BF16_DOT=use_bf16_dot,
        stride_q_c=q_in.stride(0),
        stride_q_bh=q_in.stride(1),
        stride_q_t=q_in.stride(2),
        stride_q_d=q_in.stride(3),
        stride_k_c=k_in.stride(0),
        stride_k_bh=k_in.stride(1),
        stride_k_t=k_in.stride(2),
        stride_k_d=k_in.stride(3),
        stride_w_c=W_all.stride(0),
        stride_w_bh=W_all.stride(1),
        stride_w_t=W_all.stride(2),
        stride_w_d=W_all.stride(3),
        stride_do_c=dO_in.stride(0),
        stride_do_bh=dO_in.stride(1),
        stride_do_t=dO_in.stride(2),
        stride_do_d=dO_in.stride(3),
        stride_s_c=Gamma.stride(0),
        stride_s_bh=Gamma.stride(1),
        stride_s_t=Gamma.stride(2),
        stride_st_c=S_all.stride(0),
        stride_st_bh=S_all.stride(1),
        stride_st_dk=S_all.stride(2),
        stride_st_dv=S_all.stride(3),
        stride_dso_c=dS_O.stride(0),
        stride_dso_bh=dS_O.stride(1),
        stride_dso_dk=dS_O.stride(2),
        stride_dso_dv=dS_O.stride(3),
        num_warps=nw,
        num_stages=ns,
    )

    dS_next_all = torch.empty((nc, BH, dk, dv), device=device, dtype=torch.float32)
    dW_all = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    dS_init = torch.empty((BH, dk, dv), device=device, dtype=torch.float32) if need_dS_init else None

    dummy_sf = dS_O[0]
    dsf_ptr = dSf_f if dSf_f is not None else dummy_sf
    dsi_ptr = dS_init if dS_init is not None else dummy_sf
    n_dv_tiles = (dv + BLOCK_DV_SCAN - 1) // BLOCK_DV_SCAN

    _bwd_stage2_rev_state_scan_v26_kernel[(BH, n_dv_tiles)](
        k_in,
        P,
        Gamma,
        dW_3,
        dS_O,
        dsf_ptr,
        dS_next_all,
        dW_all,
        dsi_ptr,
        NC=nc,
        DK=dk,
        DV=dv,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        BLOCK_DV=BLOCK_DV_SCAN,
        HAS_DS_FINAL=(dSf_f is not None),
        STORE_DS_INIT=need_dS_init,
        USE_BF16_DOT=use_bf16_dot,
        stride_k_c=k_in.stride(0),
        stride_k_bh=k_in.stride(1),
        stride_k_t=k_in.stride(2),
        stride_k_d=k_in.stride(3),
        stride_p_c=P.stride(0),
        stride_p_bh=P.stride(1),
        stride_p_t=P.stride(2),
        stride_p_d=P.stride(3),
        stride_dw_c=dW_3.stride(0),
        stride_dw_bh=dW_3.stride(1),
        stride_dw_t=dW_3.stride(2),
        stride_dw_d=dW_3.stride(3),
        stride_s_c=Gamma.stride(0),
        stride_s_bh=Gamma.stride(1),
        stride_s_t=Gamma.stride(2),
        stride_dso_c=dS_O.stride(0),
        stride_dso_bh=dS_O.stride(1),
        stride_dso_dk=dS_O.stride(2),
        stride_dso_dv=dS_O.stride(3),
        stride_sf_bh=dsf_ptr.stride(0),
        stride_sf_dk=dsf_ptr.stride(1),
        stride_sf_dv=dsf_ptr.stride(2),
        num_warps=nw,
        num_stages=ns,
    )

    del dW_3, dS_O

    dK = torch.empty((nc, BH, C, dk), device=device, dtype=k_in.dtype)
    dV = torch.empty((nc, BH, C, dv), device=device, dtype=v_in.dtype)
    dLogA = torch.empty((nc, BH, C), device=device, dtype=torch.float32)
    dBeta = torch.empty((nc, BH, C), device=device, dtype=torch.float32)

    _bwd_stage3_wy_final_v26_kernel[(nc, BH)](
        k_in,
        v_in,
        Gamma,
        bf,
        A,
        S_all,
        W_all,
        dW_all,
        dS_next_all,
        dK_O,
        dg_O,
        db_delta,
        dK,
        dV,
        dLogA,
        dBeta,
        DK=dk,
        DV=dv,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        BLOCK_DV_TILE=BLOCK_DV_TILE,
        N_DV_TILES=N_DV_TILES,
        USE_BF16_DOT=use_bf16_dot,
        stride_k_c=k_in.stride(0),
        stride_k_bh=k_in.stride(1),
        stride_k_t=k_in.stride(2),
        stride_k_d=k_in.stride(3),
        stride_v_c=v_in.stride(0),
        stride_v_bh=v_in.stride(1),
        stride_v_t=v_in.stride(2),
        stride_v_d=v_in.stride(3),
        stride_w_c=W_all.stride(0),
        stride_w_bh=W_all.stride(1),
        stride_w_t=W_all.stride(2),
        stride_w_d=W_all.stride(3),
        stride_dw_c=dW_all.stride(0),
        stride_dw_bh=dW_all.stride(1),
        stride_dw_t=dW_all.stride(2),
        stride_dw_d=dW_all.stride(3),
        stride_s_c=Gamma.stride(0),
        stride_s_bh=Gamma.stride(1),
        stride_s_t=Gamma.stride(2),
        stride_a_c=A.stride(0),
        stride_a_bh=A.stride(1),
        stride_a_r=A.stride(2),
        stride_a_k=A.stride(3),
        stride_st_c=S_all.stride(0),
        stride_st_bh=S_all.stride(1),
        stride_st_dk=S_all.stride(2),
        stride_st_dv=S_all.stride(3),
        stride_dso_c=dS_next_all.stride(0),
        stride_dso_bh=dS_next_all.stride(1),
        stride_dso_dk=dS_next_all.stride(2),
        stride_dso_dv=dS_next_all.stride(3),
        num_warps=nw,
        num_stages=ns,
    )

    return dQ, dK, dV, dLogA, dBeta, dS_init


class TritonHDeltaScanV26CoreFn(torch.autograd.Function):
    """Fused v2.6 Triton `autograd.Function` on pre-chunked `[nc, BH, C, d]` CUDA tensors."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        qc: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
        log_a: torch.Tensor,
        bc: torch.Tensor,
        vmc: Optional[torch.Tensor],
        init_state: Optional[torch.Tensor],
        return_final_state: bool,
        compute_delta_norm: bool,
        use_bf16_dot: bool,
        save_bf16: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        O_all, S_final, delta_norm, saved = _triton_wy_forward_v26(
            qc,
            kc,
            vc,
            log_a,
            bc,
            vmc=vmc,
            init_state=init_state,
            return_final_state=bool(return_final_state),
            compute_delta_norm=bool(compute_delta_norm),
            store_for_backward=True,
            use_bf16_dot=bool(use_bf16_dot),
            save_bf16=bool(save_bf16),
        )
        assert saved is not None
        Gamma, A, P, S_all, W_all, w_norm = saved
        ctx.has_vmc = vmc is not None
        ctx.has_wnorm = w_norm is not None
        ctx.has_init_state = init_state is not None
        ctx.return_final_state = bool(return_final_state)
        ctx.compute_delta_norm = bool(compute_delta_norm)
        ctx.use_bf16_dot = bool(use_bf16_dot)
        ctx.q_dtype = qc.dtype
        ctx.k_dtype = kc.dtype
        ctx.v_dtype = vc.dtype
        ctx.la_dtype = log_a.dtype
        ctx.b_dtype = bc.dtype
        ctx.init_dtype = init_state.dtype if init_state is not None else qc.dtype

        to_save = [qc, kc, vc, bc, Gamma, A, P, S_all, W_all]
        if w_norm is not None:
            to_save.append(w_norm)
        if vmc is not None:
            to_save.append(vmc)
        ctx.save_for_backward(*to_save)
        return O_all, S_final, delta_norm

    @staticmethod
    def backward(  # type: ignore[override]
        ctx,
        dO: Optional[torch.Tensor],
        dS_final: Optional[torch.Tensor],
        dDelta: Optional[torch.Tensor],
    ):
        saved = list(ctx.saved_tensors)
        qc, kc, vc, bc, Gamma, A, P, S_all, W_all = saved[:9]
        idx = 9
        w_norm = saved[idx] if ctx.has_wnorm else None
        if ctx.has_wnorm:
            idx += 1
        vmc = saved[idx] if ctx.has_vmc else None

        dQ, dK, dV, dLogA, dBeta, dS_init = _triton_wy_backward_v26(
            qc,
            kc,
            vc,
            bc,
            vmc,
            Gamma,
            A,
            P,
            S_all,
            W_all,
            w_norm,
            dO=dO,
            dS_final=dS_final if ctx.return_final_state else None,
            dDelta=dDelta if ctx.compute_delta_norm else None,
            need_dS_init=ctx.has_init_state,
            use_bf16_dot=ctx.use_bf16_dot,
        )
        return (
            dQ.to(ctx.q_dtype),
            dK.to(ctx.k_dtype),
            dV.to(ctx.v_dtype),
            dLogA.to(ctx.la_dtype),
            dBeta.to(ctx.b_dtype),
            None,
            dS_init.to(ctx.init_dtype) if (ctx.has_init_state and dS_init is not None) else None,
            None,
            None,
            None,
            None,
        )


# =============================================================================
# 3. Public Entry Points: Streamed O(1)-VRAM Eval, bf16 Chunked Train, & Step
# =============================================================================


def _can_use_triton_core(qc: torch.Tensor, vc: torch.Tensor) -> bool:
    if not TRITON_AVAILABLE or not qc.is_cuda:
        return False
    C = qc.shape[2]
    dk = qc.shape[3]
    dv = vc.shape[3]
    if C not in (16, 32, 64):
        return False
    if dk > 128 or dv > 128:
        return False
    if qc.dtype not in (torch.float32, torch.bfloat16):
        return False
    return True


def triton_h_deltascan_from_chunks_v26(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    log_a: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
    return_final_state: bool = False,
    compute_delta_norm: bool = True,
    use_triton: bool = True,
    use_bf16_dot: bool = False,
    save_bf16: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Pre-chunked `[nc, BH, C, d]` entry point (auto-skips backward saves when `no_grad`)."""
    can_tri = bool(use_triton and _can_use_triton_core(qc, vc))
    if not torch.is_grad_enabled():
        if can_tri:
            O_all, S_fin, dn, _ = _triton_wy_forward_v26(
                qc,
                kc,
                vc,
                log_a,
                bc,
                vmc=vmc,
                init_state=init_state,
                return_final_state=bool(return_final_state),
                compute_delta_norm=bool(compute_delta_norm),
                store_for_backward=False,
                use_bf16_dot=bool(use_bf16_dot),
                save_bf16=bool(save_bf16),
            )
            return O_all, S_fin, dn
        O_all, S_fin, dn, _ = _wy_forward_ref(
            qc,
            kc,
            vc,
            log_a,
            bc,
            vmc=vmc,
            init_state=init_state,
            compute_delta_norm=bool(compute_delta_norm),
            keep_saved=False,
        )
        return O_all, (S_fin if return_final_state else None), dn

    if can_tri:
        return TritonHDeltaScanV26CoreFn.apply(  # type: ignore[return-value]
            qc,
            kc,
            vc,
            log_a,
            bc,
            vmc,
            init_state,
            bool(return_final_state),
            bool(compute_delta_norm),
            bool(use_bf16_dot),
            bool(save_bf16),
        )
    return ChunkwiseWYHDeltaScanV26RefFn.apply(  # type: ignore[return-value]
        qc,
        kc,
        vc,
        log_a,
        bc,
        vmc,
        init_state,
        bool(return_final_state),
        bool(compute_delta_norm),
        bool(save_bf16),
    )


def triton_h_deltascan_step(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    log_a_t: torch.Tensor,
    beta_t: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    valid_t: Optional[torch.Tensor] = None,
    compute_delta_norm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Exact `O(1)` 1-token autoregressive streaming step for `H-DeltaScan` (`beta in (0, 2)` or `(0, 1)`).

    Args:
        q_t, k_t: `[B, H, dk]`
        v_t:      `[B, H, dv]`
        log_a_t:  `[B, H]` (`<= 0`)
        beta_t:   `[B, H]` (`in (0, beta_max)`)
        state:    Optional `[B, H, dk, dv]` previous state `S_{t-1}` (fp32/fp64)
        valid_t:  Optional `[B]` or `[B, H]` bool mask
        compute_delta_norm: If False, skips surprise norm and returns `None`.
    """
    B, H, dk = q_t.shape
    dv = v_t.shape[-1]
    orig_dtype = q_t.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    with torch.amp.autocast(device_type=q_t.device.type, enabled=False):
        qf = q_t.to(work_dtype)
        kf = k_t.to(work_dtype)
        vf = v_t.to(work_dtype)
        af = torch.exp(log_a_t.to(work_dtype))
        bf = beta_t.to(work_dtype)

        if valid_t is not None:
            vm = valid_t.to(device=q_t.device, dtype=torch.bool)
            if vm.ndim == 1:
                vm = vm.unsqueeze(1).expand(B, H)
            vm_f = vm.unsqueeze(-1).to(work_dtype)
            qf = qf * vm_f
            kf = kf * vm_f
            vf = vf * vm_f
            af = torch.where(vm, af, torch.ones_like(af))
            bf = torch.where(vm, bf, torch.zeros_like(bf))
        else:
            vm = None

        S = (
            torch.zeros((B, H, dk, dv), device=q_t.device, dtype=work_dtype)
            if state is None
            else state.to(work_dtype)
        )

        ks = torch.einsum("bhk,bhkv->bhv", kf, S)
        w_t = bf.unsqueeze(-1) * (vf - af.unsqueeze(-1) * ks)
        S_new = S * af.unsqueeze(-1).unsqueeze(-1) + kf.unsqueeze(-1) * w_t.unsqueeze(-2)
        o_t = torch.einsum("bhk,bhkv->bhv", qf, S_new).to(v_t.dtype)

        dn_t: Optional[torch.Tensor] = None
        if compute_delta_norm:
            eps_sq = 1e-24 if work_dtype == torch.float64 else 1e-12
            w_norm = torch.sqrt(w_t.pow(2).sum(dim=-1) + eps_sq)
            dn_t = w_norm / bf.clamp_min(1e-6)
            act = vm if vm is not None else (bf > 0.0)
            dn_t = torch.where(act, dn_t, torch.zeros_like(dn_t))

    return o_t, S_new, dn_t


def _run_single_macro_block(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
    vm: Optional[torch.Tensor],
    S_cur: Optional[torch.Tensor],
    *,
    chunk_size: int,
    return_final_state: bool,
    compute_delta_norm: bool,
    use_triton: bool,
    use_bf16_dot: bool,
    save_bf16: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run one macro-block `[B, H, n_blk, d]` with zero redundant full-sequence fp32 copies."""
    B, H, n_blk, dk = q.shape
    dv = v.shape[-1]
    BH = B * H
    device = q.device
    orig_dtype = q.dtype
    state_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    if n_blk == 1 and not torch.is_grad_enabled():
        o1, s1, dn1 = triton_h_deltascan_step(
            q[:, :, 0],
            k[:, :, 0],
            v[:, :, 0],
            log_a[:, :, 0],
            beta[:, :, 0],
            state=S_cur.view(B, H, dk, dv) if S_cur is not None else None,
            valid_t=vm[:, :, 0] if vm is not None else None,
            compute_delta_norm=compute_delta_norm,
        )
        return (
            o1.unsqueeze(2),
            (s1.reshape(BH, dk, dv) if return_final_state else None),
            (dn1.unsqueeze(2) if dn1 is not None else None),
        )

    use_tri = bool(use_triton and TRITON_AVAILABLE and q.is_cuda and orig_dtype in (torch.float32, torch.bfloat16))
    C = _resolve_eff_chunk_size(n_blk, chunk_size, for_triton=use_tri)
    pad_len = (-n_blk) % C
    N_pad = n_blk + pad_len
    nc = N_pad // C

    # Keep q, k, v in native bf16/fp32 (only cast fp16 -> fp32 since fp16 overflows WY;
    # if q/k were promoted to fp32 for exact unit-L2 key norm in streaming eval, match v_w within this tiny macro-block)
    io_dtype = torch.float32 if (orig_dtype == torch.float16 or q.dtype == torch.float32 or k.dtype == torch.float32) else orig_dtype
    q_w = q if q.dtype == io_dtype else q.to(io_dtype)
    k_w = k if k.dtype == io_dtype else k.to(io_dtype)
    v_w = v if v.dtype == io_dtype else v.to(io_dtype)
    la_w = log_a.to(state_dtype)
    b_w = beta.to(state_dtype)
    vm_w = vm

    if pad_len > 0:
        q_w = F.pad(q_w, (0, 0, 0, pad_len), value=0.0)
        k_w = F.pad(k_w, (0, 0, 0, pad_len), value=0.0)
        v_w = F.pad(v_w, (0, 0, 0, pad_len), value=0.0)
        la_w = F.pad(la_w, (0, pad_len), value=0.0)
        b_w = F.pad(b_w, (0, pad_len), value=0.0)
        if vm_w is not None:
            vm_w = F.pad(vm_w, (0, pad_len), value=False)
        else:
            vm_w = torch.ones((B, H, N_pad), device=device, dtype=torch.bool)
            vm_w[:, :, n_blk:] = False

    if vm_w is not None:
        vm_f = vm_w.unsqueeze(-1).to(io_dtype)
        q_w = q_w * vm_f
        k_w = k_w * vm_f
        v_w = v_w * vm_f
        la_w = torch.where(vm_w, la_w, torch.zeros_like(la_w))
        b_w = torch.where(vm_w, b_w, torch.zeros_like(b_w))

    qc = q_w.reshape(BH, nc, C, dk).transpose(0, 1).contiguous()
    kc = k_w.reshape(BH, nc, C, dk).transpose(0, 1).contiguous()
    vc = v_w.reshape(BH, nc, C, dv).transpose(0, 1).contiguous()
    la_c = la_w.reshape(BH, nc, C).transpose(0, 1).contiguous()
    bc = b_w.reshape(BH, nc, C).transpose(0, 1).contiguous()
    vmc = vm_w.reshape(BH, nc, C).transpose(0, 1).contiguous() if vm_w is not None else None

    o_all, S_fin_bh, dn_all = triton_h_deltascan_from_chunks_v26(
        qc,
        kc,
        vc,
        la_c,
        bc,
        vmc=vmc,
        init_state=S_cur,
        return_final_state=return_final_state,
        compute_delta_norm=compute_delta_norm,
        use_triton=use_tri,
        use_bf16_dot=use_bf16_dot,
        save_bf16=save_bf16,
    )

    out_blk = o_all.transpose(0, 1).reshape(B, H, N_pad, dv)[:, :, :n_blk, :]
    if out_blk.dtype != v.dtype:
        out_blk = out_blk.to(v.dtype)
    dn_blk: Optional[torch.Tensor] = None
    if compute_delta_norm and dn_all is not None:
        dn_blk = dn_all.transpose(0, 1).reshape(B, H, N_pad)[:, :, :n_blk]
    return out_blk, S_fin_bh, dn_blk


def triton_h_deltascan_streamed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
    return_final_state: bool = True,
    return_delta_norm: bool = False,
    chunk_size: int = 64,
    stream_chunk_tokens: int = 1024,
    use_triton: bool = True,
    use_bf16_dot: Optional[bool] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Chunk-streamed `O(1)`-scratch-VRAM `no_grad` H-DeltaScan for 64K-256K+ inference/eval.

    Processes the sequence in macro-blocks of `stream_chunk_tokens` (rounded to multiple of
    `chunk_size`), carrying ONLY the `O(1)` fp32 recurrent state `S` (`[B, H, dk, dv]`), never
    allocating `O(N)` `A`, `L_buf`, `U`, `P`, `S_all`, or `W_all` buffers!
    """
    B, H, N, dk = q.shape
    dv = v.shape[-1]
    BH = B * H
    device = q.device
    out_dtype = v.dtype
    state_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    # D1 fix: Strictly IEEE fp32 dots during `no_grad` eval/streaming (never 7-bit bf16 truncation!)
    _ = use_bf16_dot
    bf16_dot = False

    C = int(chunk_size)
    macro = max(C, ((int(stream_chunk_tokens) + C - 1) // C) * C)

    vm_full: Optional[torch.Tensor] = None
    if valid_mask is not None:
        vm_full = valid_mask.to(device=device, dtype=torch.bool)
        if vm_full.ndim == 2:
            vm_full = vm_full.unsqueeze(1).expand(B, H, N)

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
        S_cur: Optional[torch.Tensor] = (
            init_state.to(state_dtype).reshape(BH, dk, dv).contiguous()
            if init_state is not None
            else None
        )
        out = torch.empty((B, H, N, dv), device=device, dtype=out_dtype)
        dn_dtype = torch.bfloat16 if out_dtype == torch.bfloat16 else state_dtype
        delta_norm = (
            torch.empty((B, H, N), device=device, dtype=dn_dtype) if return_delta_norm else None
        )

        for s in range(0, N, macro):
            e = min(N, s + macro)
            vm_blk = vm_full[:, :, s:e] if vm_full is not None else None
            need_state = return_final_state or (e < N)
            out_blk, S_cur, dn_blk = _run_single_macro_block(
                q[:, :, s:e],
                k[:, :, s:e],
                v[:, :, s:e],
                log_a[:, :, s:e],
                beta[:, :, s:e],
                vm_blk,
                S_cur,
                chunk_size=C,
                return_final_state=need_state,
                compute_delta_norm=return_delta_norm,
                use_triton=use_triton,
                use_bf16_dot=bf16_dot,
                save_bf16=False,
            )
            out[:, :, s:e] = out_blk
            if delta_norm is not None and dn_blk is not None:
                delta_norm[:, :, s:e] = dn_blk.to(dn_dtype)

        S_final = S_cur.view(B, H, dk, dv) if (return_final_state and S_cur is not None) else None
    return out, S_final, delta_norm


def triton_h_deltascan_v26(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
    return_final_state: bool = False,
    return_delta_norm: bool = True,
    chunk_size: int = 64,
    stream_chunk_tokens: int = 1024,
    checkpoint_macro_tokens: Optional[int] = None,
    use_triton: bool = True,
    use_bf16_dot: Optional[bool] = None,
    save_bf16: Optional[bool] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Unified v2.6 H-DeltaScan on `[B, H, N, d]` tensors.

    Automatically routes:
    - Under `no_grad` (eval/inference): to `triton_h_deltascan_streamed` with bounded `O(1)` scratch
      VRAM (`stream_chunk_tokens`, `STORE_A=False`, native `bf16` I/O, optional `delta_norm`).
    - Under `grad` (training): to native `bf16` (or `fp32`) chunked WY forward + exact analytical
      backward (with optional `checkpoint_macro_tokens` for `O(1)`-scratch long-context training).
    """
    if not torch.is_grad_enabled():
        return triton_h_deltascan_streamed(
            q,
            k,
            v,
            log_a,
            beta,
            valid_mask=valid_mask,
            init_state=init_state,
            return_final_state=return_final_state,
            return_delta_norm=return_delta_norm,
            chunk_size=chunk_size,
            stream_chunk_tokens=stream_chunk_tokens,
            use_triton=use_triton,
            use_bf16_dot=False,
        )

    B, H, N, dk = q.shape
    dv = v.shape[-1]
    BH = B * H
    device = q.device
    orig_dtype = q.dtype
    state_dtype = torch.float64 if (orig_dtype == torch.float64 or v.dtype == torch.float64) else torch.float32
    # D1 fix: Strictly IEEE fp32 dots during `no_grad` eval/streaming (never 7-bit bf16 truncation!)
    _ = use_bf16_dot
    bf16_dot = False
    eff_save_bf16 = (v.dtype == torch.bfloat16) if save_bf16 is None else bool(save_bf16)

    vm_full: Optional[torch.Tensor] = None
    if valid_mask is not None:
        vm_full = valid_mask.to(device=device, dtype=torch.bool)
        if vm_full.ndim == 2:
            vm_full = vm_full.unsqueeze(1).expand(B, H, N)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        S0 = init_state.to(state_dtype).reshape(BH, dk, dv).contiguous() if init_state is not None else None
        C = int(chunk_size)

        if checkpoint_macro_tokens is not None and N > int(checkpoint_macro_tokens):
            macro = max(C, ((int(checkpoint_macro_tokens) + C - 1) // C) * C)
            S_cur = S0 if S0 is not None else torch.zeros((BH, dk, dv), device=device, dtype=state_dtype)
            out_chunks = []
            dn_chunks = []

            for s in range(0, N, macro):
                e = min(N, s + macro)
                q_s = q[:, :, s:e]
                k_s = k[:, :, s:e]
                v_s = v[:, :, s:e]
                la_s = log_a[:, :, s:e]
                b_s = beta[:, :, s:e]
                vm_s = vm_full[:, :, s:e] if vm_full is not None else None

                def _ckpt_fn(
                    q_i: torch.Tensor,
                    k_i: torch.Tensor,
                    v_i: torch.Tensor,
                    la_i: torch.Tensor,
                    b_i: torch.Tensor,
                    S_i: torch.Tensor,
                    _vm: Optional[torch.Tensor] = vm_s,
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    o_i, s_next, dn_i = _run_single_macro_block(
                        q_i,
                        k_i,
                        v_i,
                        la_i,
                        b_i,
                        _vm,
                        S_i,
                        chunk_size=C,
                        return_final_state=True,
                        compute_delta_norm=return_delta_norm,
                        use_triton=use_triton,
                        use_bf16_dot=bf16_dot,
                        save_bf16=eff_save_bf16,
                    )
                    assert s_next is not None
                    dn_ret = dn_i if dn_i is not None else torch.empty(0, device=device, dtype=state_dtype)
                    return o_i, s_next, dn_ret

                o_blk, S_cur, dn_blk = _torch_checkpoint(
                    _ckpt_fn, q_s, k_s, v_s, la_s, b_s, S_cur, use_reentrant=False
                )
                out_chunks.append(o_blk)
                if return_delta_norm:
                    dn_chunks.append(dn_blk)

            out = torch.cat(out_chunks, dim=2)
            delta_norm = torch.cat(dn_chunks, dim=2) if return_delta_norm else None
            S_final = S_cur.view(B, H, dk, dv) if return_final_state else None
            return out, S_final, delta_norm

        out, S_fin_bh, delta_norm = _run_single_macro_block(
            q,
            k,
            v,
            log_a,
            beta,
            vm_full,
            S0,
            chunk_size=C,
            return_final_state=return_final_state,
            compute_delta_norm=return_delta_norm,
            use_triton=use_triton,
            use_bf16_dot=bf16_dot,
            save_bf16=eff_save_bf16,
        )
        S_final = S_fin_bh.view(B, H, dk, dv) if (return_final_state and S_fin_bh is not None) else None
    return out, S_final, delta_norm


# Backward-compatible aliases matching v2.4 signatures
triton_h_deltascan_from_chunks = triton_h_deltascan_from_chunks_v26
triton_h_deltascan = triton_h_deltascan_v26


def verify_triton_v26_parity(
    dh_list: Sequence[int] = (64, 96, 128),
    seq_len: int = 137,
    chunk_size: int = 64,
    stream_chunk_tokens: int = 64,
    device: Optional[torch.device] = None,
    use_bf16_dot: bool = False,
) -> Dict[int, Dict[str, float]]:
    """Verify forward, streamed O(1) eval, checkpointed train, and backward parity (incl. dDelta)."""
    dev = device if device is not None else torch.device("cuda" if (TRITON_AVAILABLE and torch.cuda.is_available()) else "cpu")
    use_tri = bool(dev.type == "cuda" and TRITON_AVAILABLE)
    results: Dict[int, Dict[str, float]] = {}

    for dh in dh_list:
        torch.manual_seed(2600 + int(dh))
        B, H, N = 2, 3, int(seq_len)
        q0 = F.normalize(torch.randn(B, H, N, dh, device=dev, dtype=torch.float32), dim=-1)
        k0 = F.normalize(torch.randn(B, H, N, dh, device=dev, dtype=torch.float32), dim=-1)
        v0 = torch.randn(B, H, N, dh, device=dev, dtype=torch.float32) * 0.5
        la0 = F.logsigmoid(torch.randn(B, H, N, device=dev, dtype=torch.float32) + 1.5)
        b0 = 2.0 * torch.sigmoid(torch.randn(B, H, N, device=dev, dtype=torch.float32))
        s0 = torch.randn(B, H, dh, dh, device=dev, dtype=torch.float32) * 0.1
        vm = torch.ones((B, N), device=dev, dtype=torch.bool)
        vm[1, -9:] = False

        # 1. Exact sequential step reference
        qs, ks, vs, las, bs, ss = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, la0, b0, s0)]
        S = ss
        o_steps = []
        dn_steps = []
        for t in range(N):
            o_t, S, dn_t = triton_h_deltascan_step(
                qs[:, :, t], ks[:, :, t], vs[:, :, t], las[:, :, t], bs[:, :, t], state=S, valid_t=vm[:, t]
            )
            assert dn_t is not None
            o_steps.append(o_t)
            dn_steps.append(dn_t)
        os_ref = torch.stack(o_steps, dim=2)
        ss_ref = S
        dns_ref = torch.stack(dn_steps, dim=2)

        g_o = torch.randn_like(os_ref)
        g_s = torch.randn_like(ss_ref) * 0.1
        g_dn = torch.randn_like(dns_ref) * 0.1
        ((os_ref * g_o).sum() + (ss_ref * g_s).sum() + (dns_ref * g_dn).sum()).backward()

        # 2. v2.6 parallel train path (Triton on CUDA / exact ref on CPU)
        qt, kt, vt, lat, bt, st_in = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, la0, b0, s0)]
        ot, st, dnt = triton_h_deltascan_v26(
            qt,
            kt,
            vt,
            lat,
            bt,
            valid_mask=vm,
            init_state=st_in,
            return_final_state=True,
            return_delta_norm=True,
            chunk_size=chunk_size,
            use_triton=use_tri,
            use_bf16_dot=use_bf16_dot,
        )
        assert st is not None and dnt is not None
        ((ot * g_o).sum() + (st * g_s).sum() + (dnt * g_dn).sum()).backward()

        # 3. v2.6 chunk-streamed O(1) eval path (no_grad)
        o_str, s_str, dn_str = triton_h_deltascan_streamed(
            q0,
            k0,
            v0,
            la0,
            b0,
            valid_mask=vm,
            init_state=s0,
            return_final_state=True,
            return_delta_norm=True,
            chunk_size=chunk_size,
            stream_chunk_tokens=stream_chunk_tokens,
            use_triton=use_tri,
            use_bf16_dot=use_bf16_dot,
        )
        assert s_str is not None and dn_str is not None

        # 4. v2.6 gradient-checkpointed macro-block train path
        qc, kc, vc, lac, bc, sc_in = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, la0, b0, s0)]
        oc, sc, dnc = triton_h_deltascan_v26(
            qc,
            kc,
            vc,
            lac,
            bc,
            valid_mask=vm,
            init_state=sc_in,
            return_final_state=True,
            return_delta_norm=True,
            chunk_size=chunk_size,
            checkpoint_macro_tokens=stream_chunk_tokens,
            use_triton=use_tri,
            use_bf16_dot=use_bf16_dot,
        )
        assert sc is not None and dnc is not None
        ((oc * g_o).sum() + (sc * g_s).sum() + (dnc * g_dn).sum()).backward()

        results[int(dh)] = {
            "max_err_o": float((os_ref - ot).abs().max().item()),
            "max_err_s": float((ss_ref - st).abs().max().item()),
            "max_err_dn": float((dns_ref - dnt).abs().max().item()),
            "max_err_stream_o": float((os_ref - o_str).abs().max().item()),
            "max_err_stream_s": float((ss_ref - s_str).abs().max().item()),
            "max_err_stream_dn": float((dns_ref - dn_str).abs().max().item()),
            "max_err_dq": float((qs.grad - qt.grad).abs().max().item()),  # type: ignore[operator]
            "max_err_dk": float((ks.grad - kt.grad).abs().max().item()),  # type: ignore[operator]
            "max_err_dv": float((vs.grad - vt.grad).abs().max().item()),  # type: ignore[operator]
            "max_err_dla": float((las.grad - lat.grad).abs().max().item()),  # type: ignore[operator]
            "max_err_db": float((bs.grad - bt.grad).abs().max().item()),  # type: ignore[operator]
            "max_err_ds0": float((ss.grad - st_in.grad).abs().max().item()),  # type: ignore[operator]
            "max_err_ckpt_dq": float((qs.grad - qc.grad).abs().max().item()),  # type: ignore[operator]
            "used_triton": float(1.0 if use_tri else 0.0),
        }
    return results


def verify_long_horizon_fp32_state_carry(
    n_chunks: int = 1000,
    chunk_size: int = 64,
    dh: int = 64,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """D1 regression gate: verify 64K-token (`n_chunks=1000`, `C=64`) Householder `beta=2.0` bf16 streaming
    keeps persistent fp32 state `S` accurate (`rel_err < 1e-3`, zero 7-bit bf16 drift!).
    """
    dev = device if device is not None else torch.device("cuda" if (TRITON_AVAILABLE and torch.cuda.is_available()) else "cpu")
    use_tri = bool(dev.type == "cuda" and TRITON_AVAILABLE)
    N = int(n_chunks) * int(chunk_size)
    torch.manual_seed(2601)
    B, H = 1, 2
    # Pure orthogonal Householder reflections (alpha=1, beta=2, v=0) — maximally sensitive to state drift!
    # Normalize q, k in fp32 (matching streaming exact unit-L2 key norm so ||k_t||_2 == 1.0000000) while v is bf16
    q_raw = torch.randn(B, H, N, dh, device=dev, dtype=torch.bfloat16)
    k_raw = torch.randn(B, H, N, dh, device=dev, dtype=torch.bfloat16)
    q = F.normalize(q_raw.float(), dim=-1)
    k = F.normalize(k_raw.float(), dim=-1)
    v = torch.zeros((B, H, N, dh), device=dev, dtype=torch.bfloat16)
    log_a = torch.zeros((B, H, N), device=dev, dtype=torch.float32)
    beta = torch.full((B, H, N), 2.0, device=dev, dtype=torch.float32)
    S0 = torch.randn((B, H, dh, dh), device=dev, dtype=torch.float32)

    with torch.no_grad():
        _, S_stream, _ = triton_h_deltascan_streamed(
            q,
            k,
            v,
            log_a,
            beta,
            init_state=S0,
            return_final_state=True,
            return_delta_norm=False,
            chunk_size=chunk_size,
            stream_chunk_tokens=1024,
            use_triton=use_tri,
        )
        # Exact fp32 PyTorch reference on identical bf16-quantized inputs
        _, S_ref, _ = triton_h_deltascan_streamed(
            q.float(),
            k.float(),
            v.float(),
            log_a,
            beta,
            init_state=S0,
            return_final_state=True,
            return_delta_norm=False,
            chunk_size=chunk_size,
            stream_chunk_tokens=1024,
            use_triton=False,
        )
    assert S_stream is not None and S_ref is not None
    assert S_stream.dtype == torch.float32
    diff = (S_stream - S_ref).abs()
    rel_err = float((diff.norm() / S_ref.norm().clamp_min(1e-12)).item())
    # Exact norm preservation check: ||S_final||_F == ||S_0||_F for orthogonal Householder reflections!
    norm_drift = float((S_stream.norm() - S0.norm()).abs().item() / S0.norm().clamp_min(1e-12).item())
    return {
        "n_tokens": float(N),
        "rel_err": rel_err,
        "max_err": float(diff.max().item()),
        "norm_drift": norm_drift,
        "used_triton": float(1.0 if use_tri else 0.0),
    }


__all__ = [
    "TRITON_AVAILABLE",
    "V26_MEMORY_AUDIT",
    "is_triton_scan_enabled",
    "exact_tril_inv_block_schur",
    "ChunkwiseWYHDeltaScanV26RefFn",
    "triton_h_deltascan_from_chunks_v26",
    "triton_h_deltascan_from_chunks",
    "triton_h_deltascan_step",
    "triton_h_deltascan_streamed",
    "triton_h_deltascan_v26",
    "triton_h_deltascan",
    "verify_triton_v26_parity",
    "verify_long_horizon_fp32_state_carry",
]
