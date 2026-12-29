"""Fused Chunk-Parallel WY Triton Forward + Exact Analytical Backward for `HyperDeltaV23` `H-DeltaScan`.

Implements the EXACT causal Gated Householder-DeltaNet recurrence of `HyperDelta-RT v2.3`
(`src/models/delta_workspace_rt.py:HouseholderDeltaScan` and `HybridALiBiDeltaCodaV23` Branch B):

    delta_t = v_t - alpha_t * (k_t^T S_{t-1})
    w_t     = beta_t * delta_t
    S_t     = alpha_t * S_{t-1} + k_t w_t^T
            = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
    o_t     = q_t^T S_t
    delta_norm_t = valid_t ? sqrt(||w_t||_2^2 + eps^2) / max(beta_t, 1e-6) : 0

where:
- `log_a = log(alpha_t) <= 0` (`F.logsigmoid(a_logit)`), overflow-proof via non-positive differences,
- `beta_t in (0, 2)` (`beta_max * sigmoid(b_logit)`, negative Householder reflection eigenvalues!),
- `S_t in R^{dk x dv}` (`S_t = M_t^T`),
- Exact `16 -> 32 -> 64` Block-Schur unit lower-triangular inversion `A_c = L_c^{-1}` (NO Neumann
  truncation — exact and overflow-free even at `beta -> 1.999` where `||L_c - I|| > 1`),
- Exact collapsed `R_bar = A_c^T dW_c` analytical reverse-mode backward covering ALL three outputs
  `(O, S_final, delta_norm)` -> `(dQ, dK, dV, dlog_a, dbeta, dS_0)`,
- Supports `BLOCK_C in {16, 32, 64}` (default `64`), arbitrary `head_dim <= 128` (incl. `32, 48, 64, 128`),
  arbitrary sequence lengths `N` (incl. non-multiples of `64`), optional `valid_mask`, optional
  `init_state`, optional `return_final_state`, and exact `O(1)` 1-token streaming decode
  (`triton_h_deltascan_step`).

Environment toggle:
- `LRT_TRITON_SCAN=1`: activates fused Triton kernels on CUDA when Triton is installed.
- `LRT_TRITON_SCAN=0` (default): `HyperDeltaV23` uses its original PyTorch path (`0.000e+00` diff).
- Gracefully falls back to the exact pure-PyTorch chunk-WY reference (`ChunkwiseWYHDeltaScanRefFn`)
  on CPU or when Triton is unavailable (e.g. Windows).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def is_triton_scan_enabled() -> bool:
    """Return True iff `LRT_TRITON_SCAN=1` is set in environment and Triton is importable."""
    return TRITON_AVAILABLE and os.environ.get("LRT_TRITON_SCAN", "0").strip() == "1"


def _next_pow2_min16(n: int) -> int:
    p = 16
    while p < n:
        p *= 2
    return p


# =============================================================================
# 1. Exact Pure-PyTorch Chunk-WY Forward + Analytical Backward Reference
#    (Matches the Triton kernels stage-for-stage and equation-for-equation!)
# =============================================================================


def exact_tril_inv_block_schur(L: torch.Tensor) -> torch.Tensor:
    """Exact unit lower-triangular inverse `A = L^{-1}` via `16 -> 32 -> 64` Block-Schur merging.

    Algebraically exact for ALL `beta in (0, 2)` (even when `||L - I|| > 1`, where Neumann power
    squaring catastrophically overflows). Uses only zero-division 16x16 forward substitution +
    small block matmuls, matching `_fwd_stage1b_schur_inv_up_kernel` identically.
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
            l_row = M[:, i, :i].unsqueeze(1)  # [B, 1, i]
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

    # C == 64: 4 diagonal 16x16 blocks + exact 16x16 Schur products (identical to Triton!)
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
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Pure-PyTorch 3-stage Chunk-WY forward matching Triton kernels line-for-line.

    Inputs:
      qc:         [nc, BH, C, dk]
      kc:         [nc, BH, C, dk]
      vc:         [nc, BH, C, dv]
      log_a:      [nc, BH, C]  (<= 0)
      bc:         [nc, BH, C]  (in [0, 2])
      vmc:        Optional [nc, BH, C] bool
      init_state: Optional [BH, dk, dv]
    """
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    device = qc.device
    work_dtype = torch.float64 if qc.dtype == torch.float64 else torch.float32

    qf = qc.to(work_dtype)
    kf = kc.to(work_dtype)
    vf = vc.to(work_dtype)
    laf = log_a.to(work_dtype)
    bf = bc.to(work_dtype)

    tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
    eye = torch.eye(C, device=device, dtype=work_dtype)

    # Stage 1: Intra-chunk WY prep
    Gamma = torch.cumsum(laf, dim=-1)  # [nc, BH, C] <= 0
    gamma = torch.exp(Gamma)  # [nc, BH, C]
    Gamma_end = Gamma[..., -1:]  # [nc, BH, 1]
    gamma_end = gamma[..., -1]  # [nc, BH]
    eta = torch.exp((Gamma_end - Gamma).clamp(max=0.0))  # [nc, BH, C]

    diff = (Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)).clamp(max=0.0)
    G_strict = torch.exp(diff).masked_fill(~tril_s, 0.0)
    G_incl = G_strict + eye

    KK = torch.matmul(kf, kf.transpose(-1, -2))
    L = eye + bf.unsqueeze(-1) * (G_strict * KK)
    A = exact_tril_inv_block_schur(L)  # [nc, BH, C, C]

    U = torch.matmul(A, bf.unsqueeze(-1) * vf)  # [nc, BH, C, dv]
    P = torch.matmul(A, (bf * gamma).unsqueeze(-1) * kf)  # [nc, BH, C, dk]

    # Stage 2: Inter-chunk state scan
    K_tilde = eta.unsqueeze(-1) * kf  # [nc, BH, C, dk]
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

    # Stage 3: Output & Surprise norm
    QK = torch.matmul(qf, kf.transpose(-1, -2))
    D = G_incl * QK
    O_all = gamma.unsqueeze(-1) * torch.matmul(qf, S_all) + torch.matmul(D, W_all)

    eps_sq = 1e-24 if work_dtype == torch.float64 else 1e-12
    w_norm = torch.sqrt(W_all.pow(2).sum(dim=-1) + eps_sq)
    delta_norm = w_norm / bf.clamp_min(1e-6)
    valid_bool = vmc if vmc is not None else (bf > 0.0)
    delta_norm = torch.where(valid_bool, delta_norm, torch.zeros_like(delta_norm))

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
    w_norm: torch.Tensor,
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

    # Bwd Stage 1 (parallel over nc, BH)
    if dDelta is not None:
        valid_bool = vmc if vmc is not None else (bf > 0.0)
        d_act = torch.where(valid_bool, dDelta.to(work_dtype), torch.zeros_like(bf))
        b_clamped = bf.clamp_min(1e-6)
        dW_delta = (d_act / (b_clamped * w_norm)).unsqueeze(-1) * W_all
        dbeta_delta = torch.where(
            bf > 1e-6, -d_act * w_norm / (b_clamped * b_clamped), torch.zeros_like(bf)
        )
    else:
        dW_delta = torch.zeros_like(W_all)
        dbeta_delta = torch.zeros_like(bf)

    QK = torch.matmul(qf, kf.transpose(-1, -2))
    D = G_incl * QK
    dW_3 = torch.matmul(D.transpose(-1, -2), dO_f) + dW_delta
    dS_O = torch.matmul(qf.transpose(-1, -2), gamma.unsqueeze(-1) * dO_f)  # [nc, BH, dk, dv]

    dO_S_t = torch.matmul(dO_f, S_all.transpose(-1, -2))  # [nc, BH, C, dk]
    dD = torch.matmul(dO_f, W_all.transpose(-1, -2))  # [nc, BH, C, C]
    dD_G = G_incl * dD

    dQ = gamma.unsqueeze(-1) * dO_S_t + torch.matmul(dD_G, kf)
    dK_O = torch.matmul(dD_G.transpose(-1, -2), qf)

    dg_O_state = gamma * (qf * dO_S_t).sum(dim=-1)
    E_O = G_strict * QK * dD
    dg_O = dg_O_state + E_O.sum(dim=-1) - E_O.sum(dim=-2)

    # Bwd Stage 2 (reverse inter-chunk scan c = nc-1 .. 0)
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
        dS_next = dS_next * gamma_end[c, :, None, None] + dS_O[c] - torch.bmm(P[c].transpose(-1, -2), dW_c)
    dS_init = dS_next

    # Bwd Stage 3 (parallel over nc, BH): state-transition K/g grads + collapsed R_bar WY adjoint
    W_dS_t = torch.matmul(W_all, dS_next_all.transpose(-1, -2))  # [nc, BH, C, dk]
    dK_S = eta.unsqueeze(-1) * W_dS_t
    rho = eta * (kf * W_dS_t).sum(dim=-1)  # [nc, BH, C]
    dg_S = -rho
    dg_S = dg_S.clone()
    dg_S[..., -1] = dg_S[..., -1] + rho.sum(dim=-1) + gamma_end * (S_all * dS_next_all).sum(dim=(-1, -2))

    # Collapsed WY adjoint: R_bar = A^T @ dW -> dV, dK_RP, db_R, dg_RP, M_bar = -tril(R_bar @ W^T)
    R_bar = torch.matmul(A.transpose(-1, -2), dW_all)  # [nc, BH, C, dv]
    dV = bf.unsqueeze(-1) * R_bar

    R_S_t = torch.matmul(R_bar, S_all.transpose(-1, -2))  # [nc, BH, C, dk]
    dK_RP = -(bf * gamma).unsqueeze(-1) * R_S_t
    rk_dot = (R_S_t * kf).sum(dim=-1)
    db_R = (R_bar * vf).sum(dim=-1) - gamma * rk_dot
    dg_RP = -(bf * gamma) * rk_dot

    M_bar = (-torch.matmul(R_bar, W_all.transpose(-1, -2))).masked_fill(~tril_s, 0.0)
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


class ChunkwiseWYHDeltaScanRefFn(torch.autograd.Function):
    """Exact pure-PyTorch `autograd.Function` using our analytical forward + backward (CPU/GPU)."""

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
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        O_all, S_final, delta_norm, saved = _wy_forward_ref(
            qc, kc, vc, log_a, bc, vmc=vmc, init_state=init_state
        )
        Gamma, A, P, S_all, W_all, w_norm = saved
        ctx.has_vmc = vmc is not None
        ctx.has_init_state = init_state is not None
        ctx.return_final_state = bool(return_final_state)
        ctx.la_dtype = log_a.dtype
        ctx.init_dtype = init_state.dtype if init_state is not None else qc.dtype
        if vmc is not None:
            ctx.save_for_backward(qc, kc, vc, bc, Gamma, A, P, S_all, W_all, w_norm, vmc)
        else:
            ctx.save_for_backward(qc, kc, vc, bc, Gamma, A, P, S_all, W_all, w_norm)
        return O_all, (S_final if return_final_state else None), delta_norm

    @staticmethod
    def backward(  # type: ignore[override]
        ctx,
        dO: Optional[torch.Tensor],
        dS_final: Optional[torch.Tensor],
        dDelta: Optional[torch.Tensor],
    ):
        saved = ctx.saved_tensors
        if ctx.has_vmc:
            qc, kc, vc, bc, Gamma, A, P, S_all, W_all, w_norm, vmc = saved
        else:
            qc, kc, vc, bc, Gamma, A, P, S_all, W_all, w_norm = saved
            vmc = None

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
            dDelta=dDelta,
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
        )


# =============================================================================
# 2. Custom Fused Triton Forward + Exact Analytical Backward Kernels (Linux/CUDA)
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
    def _fwd_stage1a_prep_L_kernel(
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
        """Stage 1A (grid = nc x BH): compute cumulative Gamma and strict lower L_strict = beta*(G_s*KK)."""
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
        tl.store(L_ptr + l_base + oc[:, None] * stride_l_r + oc[None, :] * stride_l_k, L_strict)

    @triton.jit
    def _fwd_stage1b_schur_inv_up_kernel(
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
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        stride_l_c,
        stride_l_bh,
        stride_l_r,
        stride_l_k,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_v_c,
        stride_v_bh,
        stride_v_t,
        stride_v_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
    ):
        """Stage 1B (grid = nc x BH): Exact 16->32->64 Block-Schur inverse A = L^{-1} + U, P."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        l_base = pid_c * stride_l_c + pid_bh * stride_l_bh
        a_base = pid_c * stride_l_c + pid_bh * stride_l_bh
        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        v_base = pid_c * stride_v_c + pid_bh * stride_v_bh
        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh

        o16 = tl.arange(0, 16)
        odk = tl.arange(0, BLOCK_DK)
        odv = tl.arange(0, BLOCK_DV)
        dk_mask = (o16[:, None] < 16) & (odk[None, :] < DK)
        dv_mask = (o16[:, None] < 16) & (odv[None, :] < DV)
        z16 = tl.zeros((16, 16), dtype=tl.float32)

        if BLOCK_C == 16:
            L00 = tl.load(L_ptr + l_base + o16[:, None] * stride_l_r + o16[None, :] * stride_l_k).to(tl.float32)
            A00 = _inv_unit_lower_16(L00)
            tl.store(A_ptr + a_base + o16[:, None] * stride_l_r + o16[None, :] * stride_l_k, A00)

            b0 = tl.load(Beta_ptr + s_base + o16 * stride_s_t).to(tl.float32)
            g0 = tl.load(Gamma_ptr + s_base + o16 * stride_s_t).to(tl.float32)
            V0 = tl.load(
                V_ptr + v_base + o16[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask,
                other=0.0,
            ).to(tl.float32)
            U0 = _dot_fp32(A00, b0[:, None] * V0, USE_BF16_DOT)
            tl.store(
                U_ptr + v_base + o16[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                U0,
                mask=dv_mask,
            )
            K0 = tl.load(
                K_ptr + k_base + o16[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                mask=dk_mask,
                other=0.0,
            ).to(tl.float32)
            P0 = _dot_fp32(A00, (b0 * tl.exp(g0))[:, None] * K0, USE_BF16_DOT)
            tl.store(
                P_ptr + k_base + o16[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                P0,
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

            tl.store(A_ptr + a_base + r0[:, None] * stride_l_r + r0[None, :] * stride_l_k, A00)
            tl.store(A_ptr + a_base + r0[:, None] * stride_l_r + r1[None, :] * stride_l_k, z16)
            tl.store(A_ptr + a_base + r1[:, None] * stride_l_r + r0[None, :] * stride_l_k, A10)
            tl.store(A_ptr + a_base + r1[:, None] * stride_l_r + r1[None, :] * stride_l_k, A11)

            b0 = tl.load(Beta_ptr + s_base + r0 * stride_s_t).to(tl.float32)
            b1 = tl.load(Beta_ptr + s_base + r1 * stride_s_t).to(tl.float32)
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
            tl.store(
                U_ptr + v_base + r0[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                U0,
                mask=dv_mask,
            )
            tl.store(
                U_ptr + v_base + r1[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                U1,
                mask=dv_mask,
            )

            bg0 = b0 * tl.exp(tl.load(Gamma_ptr + s_base + r0 * stride_s_t).to(tl.float32))
            bg1 = b1 * tl.exp(tl.load(Gamma_ptr + s_base + r1 * stride_s_t).to(tl.float32))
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
            tl.store(
                P_ptr + k_base + r0[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                P0,
                mask=dk_mask,
            )
            tl.store(
                P_ptr + k_base + r1[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                P1,
                mask=dk_mask,
            )
        else:
            # BLOCK_C == 64: Exact 16 -> 32 -> 64 Block-Schur inversion purely in registers!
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

            # Store full 64x64 A (10 lower + 6 explicit upper zero blocks -> safe with torch.empty!)
            tl.store(A_ptr + a_base + r0[:, None] * stride_l_r + r0[None, :] * stride_l_k, A00)
            tl.store(A_ptr + a_base + r0[:, None] * stride_l_r + r1[None, :] * stride_l_k, z16)
            tl.store(A_ptr + a_base + r0[:, None] * stride_l_r + r2[None, :] * stride_l_k, z16)
            tl.store(A_ptr + a_base + r0[:, None] * stride_l_r + r3[None, :] * stride_l_k, z16)

            tl.store(A_ptr + a_base + r1[:, None] * stride_l_r + r0[None, :] * stride_l_k, A10)
            tl.store(A_ptr + a_base + r1[:, None] * stride_l_r + r1[None, :] * stride_l_k, A11)
            tl.store(A_ptr + a_base + r1[:, None] * stride_l_r + r2[None, :] * stride_l_k, z16)
            tl.store(A_ptr + a_base + r1[:, None] * stride_l_r + r3[None, :] * stride_l_k, z16)

            tl.store(A_ptr + a_base + r2[:, None] * stride_l_r + r0[None, :] * stride_l_k, A20)
            tl.store(A_ptr + a_base + r2[:, None] * stride_l_r + r1[None, :] * stride_l_k, A21)
            tl.store(A_ptr + a_base + r2[:, None] * stride_l_r + r2[None, :] * stride_l_k, A22)
            tl.store(A_ptr + a_base + r2[:, None] * stride_l_r + r3[None, :] * stride_l_k, z16)

            tl.store(A_ptr + a_base + r3[:, None] * stride_l_r + r0[None, :] * stride_l_k, A30)
            tl.store(A_ptr + a_base + r3[:, None] * stride_l_r + r1[None, :] * stride_l_k, A31)
            tl.store(A_ptr + a_base + r3[:, None] * stride_l_r + r2[None, :] * stride_l_k, A32)
            tl.store(A_ptr + a_base + r3[:, None] * stride_l_r + r3[None, :] * stride_l_k, A33)

            # Compute U = A @ (beta * V) directly from A00..A33 in registers
            b0 = tl.load(Beta_ptr + s_base + r0 * stride_s_t).to(tl.float32)
            b1 = tl.load(Beta_ptr + s_base + r1 * stride_s_t).to(tl.float32)
            b2 = tl.load(Beta_ptr + s_base + r2 * stride_s_t).to(tl.float32)
            b3 = tl.load(Beta_ptr + s_base + r3 * stride_s_t).to(tl.float32)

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

            tl.store(U_ptr + v_base + r0[:, None] * stride_v_t + odv[None, :] * stride_v_d, U0, mask=dv_mask)
            tl.store(U_ptr + v_base + r1[:, None] * stride_v_t + odv[None, :] * stride_v_d, U1, mask=dv_mask)
            tl.store(U_ptr + v_base + r2[:, None] * stride_v_t + odv[None, :] * stride_v_d, U2, mask=dv_mask)
            tl.store(U_ptr + v_base + r3[:, None] * stride_v_t + odv[None, :] * stride_v_d, U3, mask=dv_mask)

            # Compute P = A @ (beta * gamma * K) directly from A00..A33 in registers
            bg0 = b0 * tl.exp(tl.load(Gamma_ptr + s_base + r0 * stride_s_t).to(tl.float32))
            bg1 = b1 * tl.exp(tl.load(Gamma_ptr + s_base + r1 * stride_s_t).to(tl.float32))
            bg2 = b2 * tl.exp(tl.load(Gamma_ptr + s_base + r2 * stride_s_t).to(tl.float32))
            bg3 = b3 * tl.exp(tl.load(Gamma_ptr + s_base + r3 * stride_s_t).to(tl.float32))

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

            tl.store(P_ptr + k_base + r0[:, None] * stride_k_t + odk[None, :] * stride_k_d, P0, mask=dk_mask)
            tl.store(P_ptr + k_base + r1[:, None] * stride_k_t + odk[None, :] * stride_k_d, P1, mask=dk_mask)
            tl.store(P_ptr + k_base + r2[:, None] * stride_k_t + odk[None, :] * stride_k_d, P2, mask=dk_mask)
            tl.store(P_ptr + k_base + r3[:, None] * stride_k_t + odk[None, :] * stride_k_d, P3, mask=dk_mask)

    @triton.jit
    def _fwd_stage2_state_scan_kernel(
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
        stride_v_c,
        stride_v_bh,
        stride_v_t,
        stride_v_d,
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
        """Stage 2 (grid = BH x cdiv(DV, BLOCK_DV)): Fused SRAM inter-chunk recurrent state scan."""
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
            # Save incoming state S_c
            st_base = c64 * stride_st_c + pid_bh * stride_st_bh
            tl.store(
                S_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                S,
                mask=st_mask,
            )

            k_base = c64 * stride_k_c + pid_bh * stride_k_bh
            v_base = c64 * stride_v_c + pid_bh * stride_v_bh
            s_base = c64 * stride_s_c + pid_bh * stride_s_bh

            U_c = tl.load(
                U_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            P_c = tl.load(
                P_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                mask=dk_mask_c,
                other=0.0,
            ).to(tl.float32)

            W_c = U_c - _dot_fp32(P_c, S, USE_BF16_DOT)
            tl.store(
                W_all_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                W_c,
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

            S = S * gamma_end + _dot_fp32(tl.trans(K_tilde), W_c, USE_BF16_DOT)

        if STORE_FINAL_STATE:
            tl.store(
                S_final_ptr + pid_bh * stride_sf_bh + odk[:, None] * stride_sf_dk + odv[None, :] * stride_sf_dv,
                S,
                mask=st_mask,
            )

    @triton.jit
    def _fwd_stage3_out_surprise_kernel(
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
        USE_BF16_DOT: tl.constexpr,
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_v_c,
        stride_v_bh,
        stride_v_t,
        stride_v_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_st_c,
        stride_st_bh,
        stride_st_dk,
        stride_st_dv,
    ):
        """Stage 3 (grid = nc x BH): Fused intra-chunk output O_c and differentiable delta_norm."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        odk = tl.arange(0, BLOCK_DK)
        dk_mask = odk < DK
        dk_mask_c = (oc[:, None] < BLOCK_C) & dk_mask[None, :]

        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        v_base = pid_c * stride_v_c + pid_bh * stride_v_bh
        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh
        st_base = pid_c * stride_st_c + pid_bh * stride_st_bh

        Q_c = tl.load(
            Q_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            mask=dk_mask_c,
            other=0.0,
        ).to(tl.float32)
        K_c = tl.load(
            K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            mask=dk_mask_c,
            other=0.0,
        ).to(tl.float32)

        g = tl.load(Gamma_ptr + s_base + oc * stride_s_t).to(tl.float32)
        beta = tl.load(Beta_ptr + s_base + oc * stride_s_t).to(tl.float32)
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
                W_all_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            S_v = tl.load(
                S_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                mask=dk_mask[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            O_v = gamma[:, None] * _dot_fp32(Q_c, S_v, USE_BF16_DOT) + _dot_fp32(D_mat, W_v, USE_BF16_DOT)
            tl.store(
                O_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                O_v,
                mask=dv_mask_c,
            )
            w_sq_sum = w_sq_sum + tl.sum(W_v * W_v, axis=1)

        # Surprise / prediction-error norm: sqrt(||W_c||^2 + 1e-12) / max(beta, 1e-6)
        w_norm = tl.sqrt(w_sq_sum + 1e-12)
        tl.store(WNorm_ptr + s_base + oc * stride_s_t, w_norm)

        b_clamped = tl.maximum(beta, 1e-6)
        dn = w_norm / b_clamped
        if HAS_VM:
            vm = tl.load(VM_ptr + s_base + oc * stride_s_t)
            act = vm != 0
        else:
            act = beta > 0.0
        dn = tl.where(act, dn, 0.0)
        tl.store(DeltaNorm_ptr + s_base + oc * stride_s_t, dn)

    @triton.jit
    def _bwd_stage1_local_kernel(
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
        stride_k_c,
        stride_k_bh,
        stride_k_t,
        stride_k_d,
        stride_v_c,
        stride_v_bh,
        stride_v_t,
        stride_v_d,
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_st_c,
        stride_st_bh,
        stride_st_dk,
        stride_st_dv,
    ):
        """Bwd Stage 1 (grid = nc x BH): Exact Stage-3 reverse -> final dQ + dW_3, dS_O, dK_O, dg_O, db_delta."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        odk = tl.arange(0, BLOCK_DK)
        dk_mask = odk < DK
        dk_mask_c = (oc[:, None] < BLOCK_C) & dk_mask[None, :]

        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        v_base = pid_c * stride_v_c + pid_bh * stride_v_bh
        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh
        st_base = pid_c * stride_st_c + pid_bh * stride_st_bh

        Q_c = tl.load(
            Q_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            mask=dk_mask_c,
            other=0.0,
        ).to(tl.float32)
        K_c = tl.load(
            K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            mask=dk_mask_c,
            other=0.0,
        ).to(tl.float32)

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

            W_v = tl.load(
                W_all_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            dO_v = tl.load(
                dO_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            S_v = tl.load(
                S_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                mask=dk_mask[:, None] & dv_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            dW_3_v = _dot_fp32(tl.trans(D_mat), dO_v, USE_BF16_DOT)
            if HAS_DDELTA:
                dW_3_v = dW_3_v + w_delta_scale[:, None] * W_v
            tl.store(
                dW3_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                dW_3_v,
                mask=dv_mask_c,
            )

            dS_O_v = _dot_fp32(tl.trans(Q_c), gamma[:, None] * dO_v, USE_BF16_DOT)
            tl.store(
                dSO_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                dS_O_v,
                mask=dk_mask[:, None] & dv_mask[None, :],
            )

            dO_St = dO_St + _dot_fp32(dO_v, tl.trans(S_v), USE_BF16_DOT)
            dD = dD + _dot_fp32(dO_v, tl.trans(W_v), USE_BF16_DOT)

        dD_G = G_incl * dD

        dQ_c = gamma[:, None] * dO_St + _dot_fp32(
            dD_G,
            tl.load(
                K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                mask=dk_mask_c,
                other=0.0,
            ).to(tl.float32),
            USE_BF16_DOT,
        )
        tl.store(
            dQ_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            dQ_c,
            mask=dk_mask_c,
        )

        dK_O = _dot_fp32(tl.trans(dD_G), Q_c, USE_BF16_DOT)
        tl.store(
            dKO_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            dK_O,
            mask=dk_mask_c,
        )

        dg_state = gamma * tl.sum(Q_c * dO_St, axis=1)
        E_O = G_strict * QK * dD
        dg_O = dg_state + tl.sum(E_O, axis=1) - tl.sum(E_O, axis=0)
        tl.store(dgO_ptr + s_base + oc * stride_s_t, dg_O)

    @triton.jit
    def _bwd_stage2_rev_state_scan_kernel(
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
        stride_v_c,
        stride_v_bh,
        stride_v_t,
        stride_v_d,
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
        """Bwd Stage 2 (grid = BH x cdiv(DV, BLOCK_DV)): Fused SRAM reverse inter-chunk state scan."""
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

            st_base = c64 * stride_st_c + pid_bh * stride_st_bh
            tl.store(
                dS_next_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                dS,
                mask=st_mask,
            )

            k_base = c64 * stride_k_c + pid_bh * stride_k_bh
            v_base = c64 * stride_v_c + pid_bh * stride_v_bh
            s_base = c64 * stride_s_c + pid_bh * stride_s_bh

            K_c = tl.load(
                K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                mask=dk_mask_c,
                other=0.0,
            ).to(tl.float32)
            dW3_c = tl.load(
                dW3_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            g_c = tl.load(Gamma_ptr + s_base + oc * stride_s_t).to(tl.float32)

            g_end = tl.sum(tl.where(oc == (BLOCK_C - 1), g_c, 0.0), axis=0)
            gamma_end = tl.exp(g_end)
            eta = tl.exp(tl.minimum(g_end - g_c, 0.0))
            K_tilde = K_c * eta[:, None]

            dW_c = dW3_c + _dot_fp32(K_tilde, dS, USE_BF16_DOT)
            tl.store(
                dW_all_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                dW_c,
                mask=dv_mask_c,
            )

            # Load P_c & dSO_c AFTER K_c/K_tilde are dead to minimize SMEM on SM_120!
            P_c = tl.load(
                P_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
                mask=dk_mask_c,
                other=0.0,
            ).to(tl.float32)
            dSO_c = tl.load(
                dSO_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                mask=st_mask,
                other=0.0,
            ).to(tl.float32)
            dS = dS * gamma_end + dSO_c - _dot_fp32(tl.trans(P_c), dW_c, USE_BF16_DOT)

        if STORE_DS_INIT:
            tl.store(
                dS_init_ptr + pid_bh * stride_sf_bh + odk[:, None] * stride_sf_dk + odv[None, :] * stride_sf_dv,
                dS,
                mask=st_mask,
            )

    @triton.jit
    def _bwd_stage3_wy_final_kernel(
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
        stride_s_c,
        stride_s_bh,
        stride_s_t,
        stride_l_c,
        stride_l_bh,
        stride_l_r,
        stride_l_k,
        stride_st_c,
        stride_st_bh,
        stride_st_dk,
        stride_st_dv,
    ):
        """Bwd Stage 3 (grid = nc x BH): State-transition K/g + collapsed R_bar WY adjoint + rev cumsum."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)

        oc = tl.arange(0, BLOCK_C)
        odk = tl.arange(0, BLOCK_DK)
        dk_mask = odk < DK
        dk_mask_c = (oc[:, None] < BLOCK_C) & dk_mask[None, :]

        k_base = pid_c * stride_k_c + pid_bh * stride_k_bh
        v_base = pid_c * stride_v_c + pid_bh * stride_v_bh
        s_base = pid_c * stride_s_c + pid_bh * stride_s_bh
        l_base = pid_c * stride_l_c + pid_bh * stride_l_bh
        st_base = pid_c * stride_st_c + pid_bh * stride_st_bh

        A_c = tl.load(
            A_ptr + l_base + oc[:, None] * stride_l_r + oc[None, :] * stride_l_k
        ).to(tl.float32)
        A_t = tl.trans(A_c)

        g = tl.load(Gamma_ptr + s_base + oc * stride_s_t).to(tl.float32)
        beta = tl.load(Beta_ptr + s_base + oc * stride_s_t).to(tl.float32)
        gamma = tl.exp(g)
        g_end = tl.sum(tl.where(oc == (BLOCK_C - 1), g, 0.0), axis=0)
        gamma_end = tl.exp(g_end)
        eta = tl.exp(tl.minimum(g_end - g, 0.0))

        # Accumulate dv-tiled contractions strictly within SM_120 99KB SMEM budget (K_c loaded AFTER loop!)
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

            W_v = tl.load(
                W_all_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            S_v = tl.load(
                S_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                mask=st_mask,
                other=0.0,
            ).to(tl.float32)
            dS_v = tl.load(
                dS_next_all_ptr + st_base + odk[:, None] * stride_st_dk + odv[None, :] * stride_st_dv,
                mask=st_mask,
                other=0.0,
            ).to(tl.float32)

            W_dSt = W_dSt + _dot_fp32(W_v, tl.trans(dS_v), USE_BF16_DOT)
            s_ds_dot = s_ds_dot + tl.sum(tl.sum(S_v * dS_v, axis=1), axis=0)

            dW_v = tl.load(
                dW_all_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            R_v = _dot_fp32(A_t, dW_v, USE_BF16_DOT)
            dV_v = beta[:, None] * R_v
            tl.store(
                dV_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                dV_v,
                mask=dv_mask_c,
            )

            R_St = R_St + _dot_fp32(R_v, tl.trans(S_v), USE_BF16_DOT)
            R_Wt = R_Wt + _dot_fp32(R_v, tl.trans(W_v), USE_BF16_DOT)

            V_v = tl.load(
                V_ptr + v_base + oc[:, None] * stride_v_t + odv[None, :] * stride_v_d,
                mask=dv_mask_c,
                other=0.0,
            ).to(tl.float32)
            rv_dot = rv_dot + tl.sum(R_v * V_v, axis=1)

        # Load K_c AFTER dv loop so A_t/S_v/dS_v/W_v/dW_v are all dead!
        K_c = tl.load(
            K_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            mask=dk_mask_c,
            other=0.0,
        ).to(tl.float32)

        # 1. State-transition K & Gamma grads
        dK_S = eta[:, None] * W_dSt
        rho = eta * tl.sum(K_c * W_dSt, axis=1)
        rho_sum = tl.sum(rho, axis=0)
        dg_S = -rho + tl.where(oc == (BLOCK_C - 1), rho_sum + gamma_end * s_ds_dot, 0.0)

        # 2. Collapsed WY adjoint terms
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

        # 3. Assemble & store finals (exact reverse cumsum for dlog_a)
        dK_O = tl.load(
            dKO_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            mask=dk_mask_c,
            other=0.0,
        ).to(tl.float32)
        dg_O = tl.load(dgO_ptr + s_base + oc * stride_s_t).to(tl.float32)
        db_delta = tl.load(dbDelta_ptr + s_base + oc * stride_s_t).to(tl.float32)

        dK_tot = dK_O + dK_S + dK_RP + dK_L
        tl.store(
            dK_ptr + k_base + oc[:, None] * stride_k_t + odk[None, :] * stride_k_d,
            dK_tot,
            mask=dk_mask_c,
        )

        db_tot = db_delta + db_R + db_L
        tl.store(dBeta_ptr + s_base + oc * stride_s_t, db_tot)

        dg_tot = dg_O + dg_S + dg_RP + dg_L
        dlog_a = tl.sum(tl.where(oc[:, None] <= oc[None, :], dg_tot[None, :], 0.0), axis=1)
        tl.store(dLogA_ptr + s_base + oc * stride_s_t, dlog_a)


def _triton_wy_forward(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    log_a: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor],
    init_state: Optional[torch.Tensor],
    return_final_state: bool,
    use_bf16_dot: bool,
) -> Tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Launch the 4 fused Triton forward kernels on pre-chunked `[nc, BH, C, d]` CUDA tensors."""
    assert TRITON_AVAILABLE
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    device = qc.device

    qf = qc.float().contiguous()
    kf = kc.float().contiguous()
    vf = vc.float().contiguous()
    laf = log_a.float().contiguous()
    bf = bc.float().contiguous()
    vm_u8 = vmc.to(torch.uint8).contiguous() if vmc is not None else None
    S0_f = init_state.float().contiguous() if init_state is not None else None

    BLOCK_DK = _next_pow2_min16(dk)
    BLOCK_DV = _next_pow2_min16(dv)
    # Keep every kernel strictly < 96 KB SMEM on SM_120 (RTX PRO 6000 Blackwell 101,376 B limit!)
    BLOCK_DV_SCAN = 32 if max(BLOCK_DK, BLOCK_DV) >= 64 else BLOCK_DV
    BLOCK_DV_TILE = 32 if max(BLOCK_DK, BLOCK_DV) >= 128 else BLOCK_DV
    N_DV_TILES = (BLOCK_DV + BLOCK_DV_TILE - 1) // BLOCK_DV_TILE
    nw = 4
    ns = 1

    Gamma = torch.empty((nc, BH, C), device=device, dtype=torch.float32)
    L_buf = torch.empty((nc, BH, C, C), device=device, dtype=torch.float32)
    A = torch.empty((nc, BH, C, C), device=device, dtype=torch.float32)
    U = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    P = torch.empty((nc, BH, C, dk), device=device, dtype=torch.float32)
    S_all = torch.empty((nc, BH, dk, dv), device=device, dtype=torch.float32)
    W_all = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    O_all = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    delta_norm = torch.empty((nc, BH, C), device=device, dtype=torch.float32)
    w_norm = torch.empty((nc, BH, C), device=device, dtype=torch.float32)
    S_final = torch.empty((BH, dk, dv), device=device, dtype=torch.float32) if return_final_state else None

    _fwd_stage1a_prep_L_kernel[(nc, BH)](
        kf,
        laf,
        bf,
        Gamma,
        L_buf,
        DK=dk,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        USE_BF16_DOT=use_bf16_dot,
        stride_k_c=kf.stride(0),
        stride_k_bh=kf.stride(1),
        stride_k_t=kf.stride(2),
        stride_k_d=kf.stride(3),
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

    _fwd_stage1b_schur_inv_up_kernel[(nc, BH)](
        L_buf,
        kf,
        vf,
        Gamma,
        bf,
        A,
        U,
        P,
        DK=dk,
        DV=dv,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        BLOCK_DV=BLOCK_DV,
        USE_BF16_DOT=use_bf16_dot,
        stride_l_c=A.stride(0),
        stride_l_bh=A.stride(1),
        stride_l_r=A.stride(2),
        stride_l_k=A.stride(3),
        stride_k_c=kf.stride(0),
        stride_k_bh=kf.stride(1),
        stride_k_t=kf.stride(2),
        stride_k_d=kf.stride(3),
        stride_v_c=vf.stride(0),
        stride_v_bh=vf.stride(1),
        stride_v_t=vf.stride(2),
        stride_v_d=vf.stride(3),
        stride_s_c=laf.stride(0),
        stride_s_bh=laf.stride(1),
        stride_s_t=laf.stride(2),
        num_warps=nw,
        num_stages=ns,
    )

    # Free L_buf immediately before Stage 2
    del L_buf

    dummy_sf = S_all[0]
    sf_ptr = S_final if S_final is not None else dummy_sf
    si_ptr = S0_f if S0_f is not None else dummy_sf
    n_dv_tiles = (dv + BLOCK_DV_SCAN - 1) // BLOCK_DV_SCAN

    _fwd_stage2_state_scan_kernel[(BH, n_dv_tiles)](
        kf,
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
        stride_k_c=kf.stride(0),
        stride_k_bh=kf.stride(1),
        stride_k_t=kf.stride(2),
        stride_k_d=kf.stride(3),
        stride_v_c=vf.stride(0),
        stride_v_bh=vf.stride(1),
        stride_v_t=vf.stride(2),
        stride_v_d=vf.stride(3),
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

    vm_ptr = vm_u8 if vm_u8 is not None else Gamma
    _fwd_stage3_out_surprise_kernel[(nc, BH)](
        qf,
        kf,
        Gamma,
        bf,
        vm_ptr,
        S_all,
        W_all,
        O_all,
        delta_norm,
        w_norm,
        DK=dk,
        DV=dv,
        BLOCK_C=C,
        BLOCK_DK=BLOCK_DK,
        BLOCK_DV_TILE=BLOCK_DV_TILE,
        N_DV_TILES=N_DV_TILES,
        HAS_VM=(vm_u8 is not None),
        USE_BF16_DOT=use_bf16_dot,
        stride_k_c=qf.stride(0),
        stride_k_bh=qf.stride(1),
        stride_k_t=qf.stride(2),
        stride_k_d=qf.stride(3),
        stride_v_c=vf.stride(0),
        stride_v_bh=vf.stride(1),
        stride_v_t=vf.stride(2),
        stride_v_d=vf.stride(3),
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

    return O_all, S_final, delta_norm, (Gamma, A, P, S_all, W_all, w_norm)


def _triton_wy_backward(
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
    w_norm: torch.Tensor,
    dO: Optional[torch.Tensor],
    dS_final: Optional[torch.Tensor],
    dDelta: Optional[torch.Tensor],
    need_dS_init: bool,
    use_bf16_dot: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Launch the 3 fused Triton analytical backward kernels."""
    assert TRITON_AVAILABLE
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    device = qc.device

    qf = qc.float().contiguous()
    kf = kc.float().contiguous()
    vf = vc.float().contiguous()
    bf = bc.float().contiguous()
    vm_u8 = vmc.to(torch.uint8).contiguous() if vmc is not None else None
    dO_f = (
        dO.float().contiguous()
        if dO is not None
        else torch.zeros((nc, BH, C, dv), device=device, dtype=torch.float32)
    )
    dSf_f = dS_final.float().contiguous() if dS_final is not None else None
    dD_f = dDelta.float().contiguous() if dDelta is not None else None

    BLOCK_DK = _next_pow2_min16(dk)
    BLOCK_DV = _next_pow2_min16(dv)
    # Keep every backward kernel strictly <= 64 KB SMEM on SM_120 (101,376 B cap) even at dh=128!
    BLOCK_DV_SCAN = 16 if max(BLOCK_DK, BLOCK_DV) >= 128 else (32 if max(BLOCK_DK, BLOCK_DV) >= 64 else BLOCK_DV)
    BLOCK_DV_TILE = 16 if max(BLOCK_DK, BLOCK_DV) >= 128 else BLOCK_DV
    N_DV_TILES = (BLOCK_DV + BLOCK_DV_TILE - 1) // BLOCK_DV_TILE
    nw = 4
    ns = 1

    dQ = torch.empty((nc, BH, C, dk), device=device, dtype=torch.float32)
    dW_3 = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    dS_O = torch.empty((nc, BH, dk, dv), device=device, dtype=torch.float32)
    dK_O = torch.empty((nc, BH, C, dk), device=device, dtype=torch.float32)
    dg_O = torch.empty((nc, BH, C), device=device, dtype=torch.float32)
    db_delta = torch.empty((nc, BH, C), device=device, dtype=torch.float32)

    vm_ptr = vm_u8 if vm_u8 is not None else Gamma
    dd_ptr = dD_f if dD_f is not None else Gamma

    _bwd_stage1_local_kernel[(nc, BH)](
        qf,
        kf,
        Gamma,
        bf,
        vm_ptr,
        S_all,
        W_all,
        w_norm,
        dO_f,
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
        stride_k_c=qf.stride(0),
        stride_k_bh=qf.stride(1),
        stride_k_t=qf.stride(2),
        stride_k_d=qf.stride(3),
        stride_v_c=vf.stride(0),
        stride_v_bh=vf.stride(1),
        stride_v_t=vf.stride(2),
        stride_v_d=vf.stride(3),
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

    dS_next_all = torch.empty((nc, BH, dk, dv), device=device, dtype=torch.float32)
    dW_all = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    dS_init = torch.empty((BH, dk, dv), device=device, dtype=torch.float32) if need_dS_init else None

    dummy_sf = dS_O[0]
    dsf_ptr = dSf_f if dSf_f is not None else dummy_sf
    dsi_ptr = dS_init if dS_init is not None else dummy_sf
    n_dv_tiles = (dv + BLOCK_DV_SCAN - 1) // BLOCK_DV_SCAN

    _bwd_stage2_rev_state_scan_kernel[(BH, n_dv_tiles)](
        kf,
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
        stride_k_c=kf.stride(0),
        stride_k_bh=kf.stride(1),
        stride_k_t=kf.stride(2),
        stride_k_d=kf.stride(3),
        stride_v_c=vf.stride(0),
        stride_v_bh=vf.stride(1),
        stride_v_t=vf.stride(2),
        stride_v_d=vf.stride(3),
        stride_s_c=Gamma.stride(0),
        stride_s_bh=Gamma.stride(1),
        stride_s_t=Gamma.stride(2),
        stride_st_c=S_all.stride(0),
        stride_st_bh=S_all.stride(1),
        stride_st_dk=S_all.stride(2),
        stride_st_dv=S_all.stride(3),
        stride_sf_bh=dsf_ptr.stride(0),
        stride_sf_dk=dsf_ptr.stride(1),
        stride_sf_dv=dsf_ptr.stride(2),
        num_warps=nw,
        num_stages=ns,
    )

    del dW_3, dS_O

    dK = torch.empty((nc, BH, C, dk), device=device, dtype=torch.float32)
    dV = torch.empty((nc, BH, C, dv), device=device, dtype=torch.float32)
    dLogA = torch.empty((nc, BH, C), device=device, dtype=torch.float32)
    dBeta = torch.empty((nc, BH, C), device=device, dtype=torch.float32)

    _bwd_stage3_wy_final_kernel[(nc, BH)](
        kf,
        vf,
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
        stride_k_c=kf.stride(0),
        stride_k_bh=kf.stride(1),
        stride_k_t=kf.stride(2),
        stride_k_d=kf.stride(3),
        stride_v_c=vf.stride(0),
        stride_v_bh=vf.stride(1),
        stride_v_t=vf.stride(2),
        stride_v_d=vf.stride(3),
        stride_s_c=Gamma.stride(0),
        stride_s_bh=Gamma.stride(1),
        stride_s_t=Gamma.stride(2),
        stride_l_c=A.stride(0),
        stride_l_bh=A.stride(1),
        stride_l_r=A.stride(2),
        stride_l_k=A.stride(3),
        stride_st_c=S_all.stride(0),
        stride_st_bh=S_all.stride(1),
        stride_st_dk=S_all.stride(2),
        stride_st_dv=S_all.stride(3),
        num_warps=nw,
        num_stages=ns,
    )

    return dQ, dK, dV, dLogA, dBeta, dS_init


class TritonHDeltaScanCoreFn(torch.autograd.Function):
    """Fused Triton `autograd.Function` on pre-chunked `[nc, BH, C, d]` CUDA tensors."""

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
        use_bf16_dot: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        O_all, S_final, delta_norm, saved = _triton_wy_forward(
            qc,
            kc,
            vc,
            log_a,
            bc,
            vmc=vmc,
            init_state=init_state,
            return_final_state=return_final_state,
            use_bf16_dot=use_bf16_dot,
        )
        Gamma, A, P, S_all, W_all, w_norm = saved
        ctx.has_vmc = vmc is not None
        ctx.has_init_state = init_state is not None
        ctx.return_final_state = bool(return_final_state)
        ctx.use_bf16_dot = bool(use_bf16_dot)
        ctx.q_dtype = qc.dtype
        ctx.k_dtype = kc.dtype
        ctx.v_dtype = vc.dtype
        ctx.la_dtype = log_a.dtype
        ctx.b_dtype = bc.dtype
        ctx.init_dtype = init_state.dtype if init_state is not None else qc.dtype
        if vmc is not None:
            ctx.save_for_backward(qc, kc, vc, bc, Gamma, A, P, S_all, W_all, w_norm, vmc)
        else:
            ctx.save_for_backward(qc, kc, vc, bc, Gamma, A, P, S_all, W_all, w_norm)
        return O_all, S_final, delta_norm

    @staticmethod
    def backward(  # type: ignore[override]
        ctx,
        dO: Optional[torch.Tensor],
        dS_final: Optional[torch.Tensor],
        dDelta: Optional[torch.Tensor],
    ):
        saved = ctx.saved_tensors
        if ctx.has_vmc:
            qc, kc, vc, bc, Gamma, A, P, S_all, W_all, w_norm, vmc = saved
        else:
            qc, kc, vc, bc, Gamma, A, P, S_all, W_all, w_norm = saved
            vmc = None

        dQ, dK, dV, dLogA, dBeta, dS_init = _triton_wy_backward(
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
            dDelta=dDelta,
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
        )


# =============================================================================
# 3. Public Unified Entry Points & Exact O(1) 1-Token Streaming Decode Step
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
    if qc.dtype == torch.float64:
        return False
    return True


def triton_h_deltascan_from_chunks(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    log_a: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
    return_final_state: bool = False,
    use_triton: bool = True,
    use_bf16_dot: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Drop-in replacement for `_chunkwise_wy_core_from_chunks` on pre-chunked `[nc, BH, C, d]` tensors.

    Dispatches to `TritonHDeltaScanCoreFn` on CUDA when `use_triton=True` and Triton is available,
    otherwise falls back cleanly to `ChunkwiseWYHDeltaScanRefFn` (exact analytical PyTorch ref).
    """
    if use_triton and _can_use_triton_core(qc, vc):
        return TritonHDeltaScanCoreFn.apply(  # type: ignore[return-value]
            qc, kc, vc, log_a, bc, vmc, init_state, bool(return_final_state), bool(use_bf16_dot)
        )
    return ChunkwiseWYHDeltaScanRefFn.apply(  # type: ignore[return-value]
        qc, kc, vc, log_a, bc, vmc, init_state, bool(return_final_state)
    )


def chunkwise_wy_h_deltascan_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
    return_final_state: bool = False,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Pure-PyTorch exact analytical Chunk-WY reference for `[B, H, N, d]` tensors."""
    return triton_h_deltascan(
        q,
        k,
        v,
        log_a,
        beta,
        valid_mask=valid_mask,
        init_state=init_state,
        return_final_state=return_final_state,
        chunk_size=chunk_size,
        use_triton=False,
    )


def triton_h_deltascan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
    return_final_state: bool = False,
    chunk_size: int = 64,
    use_triton: bool = True,
    use_bf16_dot: Optional[bool] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """High-level Fused Chunk-Parallel WY `H-DeltaScan` on `[B, H, N, d]` tensors.

    Args:
        q:          `[B, H, N, dk]` (L2-normalized queries)
        k:          `[B, H, N, dk]` (L2-normalized keys)
        v:          `[B, H, N, dv]`
        log_a:      `[B, H, N]` (`<= 0`, i.e., `F.logsigmoid(a_logit)`)
        beta:       `[B, H, N]` (in `(0, 2)`, i.e., `2.0 * torch.sigmoid(b_logit)`)
        valid_mask: Optional `[B, N]` or `[B, H, N]` bool mask (`True` = valid, `False` = pad)
        init_state: Optional `[B, H, dk, dv]` initial state `S_0` (`S = M^T`)
        return_final_state: If True, returns `[B, H, dk, dv]` final state `S_final`
        chunk_size: Chunk size (`64` default, or `32` / `16`)
        use_triton: Use Triton CUDA kernels when available (graceful fallback on CPU / no Triton)
        use_bf16_dot: Use BF16 TensorCore `tl.dot` with fp32 state/exp/Schur (defaults to True iff
                      `q.dtype == torch.bfloat16`)

    Returns:
        `(out, S_final, delta_norm)` with shapes:
        - `out`:        `[B, H, N, dv]` (in `q.dtype`)
        - `S_final`:    `[B, H, dk, dv]` (fp32/fp64) or `None`
        - `delta_norm`: `[B, H, N]` (fp32/fp64)
    """
    B, H, N, dk = q.shape
    dv = v.shape[-1]
    C = int(chunk_size)
    BH = B * H
    device = q.device
    orig_dtype = q.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    bf16_dot = (orig_dtype == torch.bfloat16) if use_bf16_dot is None else bool(use_bf16_dot)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        qf = q.to(work_dtype)
        kf = k.to(work_dtype)
        vf = v.to(work_dtype)
        laf = log_a.to(work_dtype)
        bf = beta.to(work_dtype)

        pad_len = (-N) % C
        N_pad = N + pad_len
        nc = N_pad // C

        if valid_mask is not None:
            vm = valid_mask.to(device=device, dtype=torch.bool)
            if vm.ndim == 2:
                vm = vm.unsqueeze(1).expand(B, H, N)
        else:
            vm = None

        if pad_len > 0:
            qf = F.pad(qf, (0, 0, 0, pad_len), value=0.0)
            kf = F.pad(kf, (0, 0, 0, pad_len), value=0.0)
            vf = F.pad(vf, (0, 0, 0, pad_len), value=0.0)
            laf = F.pad(laf, (0, pad_len), value=0.0)
            bf = F.pad(bf, (0, pad_len), value=0.0)
            if vm is not None:
                vm = F.pad(vm, (0, pad_len), value=False)
            else:
                vm = torch.ones((B, H, N_pad), device=device, dtype=torch.bool)
                vm[:, :, N:] = False

        if vm is not None:
            vm_f = vm.unsqueeze(-1).to(work_dtype)
            qf = qf * vm_f
            kf = kf * vm_f
            vf = vf * vm_f
            laf = torch.where(vm, laf, torch.zeros_like(laf))
            bf = torch.where(vm, bf, torch.zeros_like(bf))

        qc = qf.reshape(BH, nc, C, dk).transpose(0, 1).contiguous()
        kc = kf.reshape(BH, nc, C, dk).transpose(0, 1).contiguous()
        vc = vf.reshape(BH, nc, C, dv).transpose(0, 1).contiguous()
        la_c = laf.reshape(BH, nc, C).transpose(0, 1).contiguous()
        bc = bf.reshape(BH, nc, C).transpose(0, 1).contiguous()
        vmc = vm.reshape(BH, nc, C).transpose(0, 1).contiguous() if vm is not None else None
        S0 = init_state.to(work_dtype).reshape(BH, dk, dv).contiguous() if init_state is not None else None

        o_all, S_fin_bh, dn_all = triton_h_deltascan_from_chunks(
            qc,
            kc,
            vc,
            la_c,
            bc,
            vmc=vmc,
            init_state=S0,
            return_final_state=return_final_state,
            use_triton=use_triton,
            use_bf16_dot=bf16_dot,
        )

        out = o_all.transpose(0, 1).reshape(B, H, N_pad, dv)[:, :, :N, :].to(orig_dtype)
        delta_norm = dn_all.transpose(0, 1).reshape(B, H, N_pad)[:, :, :N]
        S_final = S_fin_bh.view(B, H, dk, dv) if (return_final_state and S_fin_bh is not None) else None

    return out, S_final, delta_norm


def triton_h_deltascan_step(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    log_a_t: torch.Tensor,
    beta_t: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    valid_t: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `O(1)` 1-token autoregressive streaming step for `H-DeltaScan`.

    Args:
        q_t, k_t: `[B, H, dk]` (L2-normalized)
        v_t:      `[B, H, dv]`
        log_a_t:  `[B, H]` (`<= 0`)
        beta_t:   `[B, H]` (in `(0, 2)`)
        state:    Optional `[B, H, dk, dv]` previous state `S_{t-1}` (zeros if None)
        valid_t:  Optional `[B]` or `[B, H]` bool mask

    Returns:
        `(o_t [B, H, dv], new_state [B, H, dk, dv], delta_norm_t [B, H])`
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

        # k_t^T S_{t-1} -> [B, H, dv]
        ks = torch.einsum("bhk,bhkv->bhv", kf, S)
        w_t = bf.unsqueeze(-1) * (vf - af.unsqueeze(-1) * ks)
        S_new = S * af.unsqueeze(-1).unsqueeze(-1) + kf.unsqueeze(-1) * w_t.unsqueeze(-2)
        o_t = torch.einsum("bhk,bhkv->bhv", qf, S_new).to(orig_dtype)

        eps_sq = 1e-24 if work_dtype == torch.float64 else 1e-12
        w_norm = torch.sqrt(w_t.pow(2).sum(dim=-1) + eps_sq)
        dn_t = w_norm / bf.clamp_min(1e-6)
        act = vm if vm is not None else (bf > 0.0)
        dn_t = torch.where(act, dn_t, torch.zeros_like(dn_t))

    return o_t, S_new, dn_t
