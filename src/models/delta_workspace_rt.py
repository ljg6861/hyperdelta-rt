"""Track C (Gen-2 v2.1): DeltaWorkspace-RT v2.1 (Surprise-Routed Fast-Weight Workspace Recurrent Transformer).

Upgraded faithfully from Round 1 mechanistic autopsies (`#64`, `#79`, `#80`) + v2.1 systems optimization (`#134`, `#135`):
1. Eliminates `L_surprise_decay` self-lobotomy (`surprise_loss_weight=0.0` default, configurable for ablation).
2. Spherical-Geodesic Norm Lock on BOTH `h` and `W` (parameter-free unit-RMS projection locking
   `||h^(t)|| == sqrt(d)` and `||W^(t)|| == sqrt(d_w)` identically through `T=64+` -> zero `8,750x`
   step-1 blowup, zero `45x` workspace drift, constant O(1) angular step authority!) plus unchoked direct
   residual flow of `u_mem + u_ws` into `u_prop`.
3. Dual-Mode Linear-Cost RoPE Local Peer Attention (`O(N * C)`): BOTH causal (`ws_block_size`, default 32
   or 8 on short causal tasks) AND bidirectional (`bidir_local_window=64`, zero extra trainable params)
   modes include local RoPE token-to-token peer attention alongside the Global Latent Workspace, fixing
   2D CSP/Graph peer elimination while staying strictly O(T * N) linear in N with O(1) KV-cache!
4. Optional `n_householder` (`default=1`, `2` for DeltaProduct rank-2 Householder product per token,
   Siems et al. NeurIPS 2025) executing cleanly through the exact same overflow-proof Chunkwise Parallel WY
   Gated Householder-DeltaNet kernel (`beta in (0, 2)`).
5. v2.1 Zero-Math-Change Systems Speedups (100% checkpoint-compatible with Gen-2 v2, `<1e-5` fp32 exact):
   - Single-permute zero-copy `[nc, BH, C, dh]` WY layout, `F.logsigmoid`, `G_incl = G_strict + I`, and fused
     `F.rms_norm` L2-normalization inside `HouseholderDeltaScan`.
   - Default WY chunk size `C=64` (with `C_eff=32` for `N_eff <= 32`, decoupled from `ws_block_size=32/8`).
   - Lazy `rel_vel` / `halt_probs` (only computed when halting or `return_latents=True`), zero synchronous
     `.item()` GPU->CPU stalls on the fast path, and CUDA-Graph-safe `torch.full` `steps_used`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.common import (
    BaseModel,
    ModelConfig,
    ModelOutput,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    TransformerBlock,
    apply_rotary_pos_emb,
    init_transformer_weights,
)


class _FusedRMSNorm(nn.Module):
    """Fused PyTorch F.rms_norm wrapper (1 CUDA kernel vs 6, fp32 internal variance)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, (self.dim,), w, self.eps)


def _unit_sphere_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit-RMS sphere projection locking ||x||_2 == sqrt(D) identically."""
    return F.rms_norm(x, (x.shape[-1],), None, eps)


def _get_wy_masks(
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype,
    tril_strict: Optional[torch.Tensor] = None,
    tril_incl: Optional[torch.Tensor] = None,
    eye_c: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if tril_strict is None or tril_strict.shape[0] != chunk_size or tril_strict.device != device:
        tril_strict = torch.tril(
            torch.ones((chunk_size, chunk_size), device=device, dtype=torch.bool), diagonal=-1
        )
    if tril_incl is None or tril_incl.shape[0] != chunk_size or tril_incl.device != device:
        tril_incl = torch.tril(
            torch.ones((chunk_size, chunk_size), device=device, dtype=torch.bool), diagonal=0
        )
    if eye_c is None or eye_c.shape[0] != chunk_size or eye_c.device != device or eye_c.dtype != dtype:
        eye_c = torch.eye(chunk_size, device=device, dtype=dtype)
    return tril_strict, tril_incl, eye_c


def _chunkwise_wy_core_from_chunks(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    log_a: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor],
    tril_s: torch.Tensor,
    eye: torch.Tensor,
    return_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Core vectorized Chunkwise Parallel WY kernel on pre-chunked `[nc, BH, C, d]` tensors.

    Assumes `qc, kc, vc, log_a, bc` are already in `work_dtype` (`fp32` or `fp64`), right-padded to
    `N_pad = nc * C`, and cleanly masked at invalid/pad positions (`q=k=v=0, log_a=0, bc=0`).
    """
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    work_dtype = qc.dtype
    device = qc.device

    # Overflow-proof cumulative log-decay inside each chunk: log_gamma <= 0 always!
    log_gamma = torch.cumsum(log_a, dim=-1)  # [nc, BH, C]
    gamma = torch.exp(log_gamma)  # [nc, BH, C] in (0, 1]

    diff = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)  # [nc, BH, C, C]
    G_strict = torch.exp(diff.clamp(max=0.0)).masked_fill(~tril_s, 0.0)
    G_incl = G_strict + eye

    # Unit lower-triangular WY matrix L = I + diag(beta) * (G_strict * K K^T)
    KK = torch.matmul(kc, kc.transpose(-1, -2))  # [nc, BH, C, C]
    L = eye + bc.unsqueeze(-1) * (G_strict * KK)

    # Fused batched triangular solve across ALL (nc, BH) chunks simultaneously!
    rhs = torch.cat([bc.unsqueeze(-1) * vc, (bc * gamma).unsqueeze(-1) * kc], dim=-1)
    UP = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    U_chunk, P_chunk = UP.split([dv, dk], dim=-1)

    QK_G = G_incl * torch.matmul(qc, kc.transpose(-1, -2))  # [nc, BH, C, C]

    if nc == 1 and not return_final_state:
        W_eff_all = U_chunk
        o_all = torch.matmul(QK_G, W_eff_all)
        S_final: Optional[torch.Tensor] = None
    else:
        U_chunk = U_chunk.contiguous()
        P_chunk = P_chunk.contiguous()
        gamma_end_unsq = gamma[..., -1].unsqueeze(-1).unsqueeze(-1).contiguous()  # [nc, BH, 1, 1]
        end_ratio = torch.exp((log_gamma[..., -1:] - log_gamma).clamp(max=0.0))  # [nc, BH, C]
        k_weighted_t = (end_ratio.unsqueeze(-1) * kc).transpose(-1, -2).contiguous()  # [nc, BH, dk, C]

        W_0 = U_chunk[0]
        S = torch.bmm(k_weighted_t[0], W_0)
        if nc == 1:
            W_eff_all = U_chunk
            o_all = torch.matmul(QK_G, W_eff_all)
        else:
            S_hist: List[torch.Tensor] = []
            W_list: List[torch.Tensor] = [W_0]
            for c in range(1, nc):
                S_hist.append(S)
                W_c = torch.baddbmm(U_chunk[c], P_chunk[c], S, beta=1.0, alpha=-1.0)
                W_list.append(W_c)
                if c < nc - 1 or return_final_state:
                    S = torch.baddbmm(S * gamma_end_unsq[c], k_weighted_t[c], W_c)

            W_eff_all = torch.stack(W_list, dim=0)  # [nc, BH, C, dv]
            S_prev = torch.stack(S_hist, dim=0)  # [nc-1, BH, dk, dv]
            o_local = torch.matmul(QK_G, W_eff_all)  # [nc, BH, C, dv]
            qS_tail = torch.matmul(qc[1:], S_prev)  # [nc-1, BH, C, dv]
            o_all = torch.cat(
                [o_local[:1], gamma[1:].unsqueeze(-1) * qS_tail + o_local[1:]],
                dim=0,
            )
        S_final = S if return_final_state else None

    eps_sq = 1e-24 if work_dtype == torch.float64 else 1e-12
    w_norm = torch.sqrt(W_eff_all.pow(2).sum(dim=-1) + eps_sq)
    delta_norm = w_norm / bc.clamp_min(1e-6)
    if vmc is not None:
        delta_norm = torch.where(vmc, delta_norm, torch.zeros_like(delta_norm))
    else:
        delta_norm = torch.where(bc > 0.0, delta_norm, torch.zeros_like(delta_norm))

    return o_all, S_final, delta_norm


def chunkwise_wy_householder_delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    tril_strict: Optional[torch.Tensor] = None,
    tril_incl: Optional[torch.Tensor] = None,
    eye_c: Optional[torch.Tensor] = None,
    already_masked: bool = False,
    return_final_state: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Overflow-proof Chunkwise Parallel WY Gated Householder-DeltaNet (pure vectorized PyTorch).

    Exact recurrence per head h:
        delta_t = v_t - alpha_t * (M_{t-1} @ k_t)
        M_t     = alpha_t * M_{t-1} + beta_t * outer(delta_t, k_t)
        o_t     = M_t @ q_t

    Handles arbitrary sequence length N cleanly via right-padding to a multiple of `chunk_size`
    and setting padded gates to alpha=1.0, beta=0.0 (exact state identity pass-through).
    Uses fused 3D `torch.baddbmm` for the minimal chunk recurrence and executes output & surprise
    norm evaluation fully vectorized outside the chunk loop for maximum CUDA throughput.
    """
    B, H, N, dk = q.shape
    dv = v.shape[-1]
    C = int(chunk_size)
    device = q.device
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    BH = B * H

    with torch.amp.autocast(device_type=device.type, enabled=False):
        qf = q.to(work_dtype)
        kf = k.to(work_dtype)
        vf = v.to(work_dtype)
        af = alpha.to(work_dtype)
        bf = beta.to(work_dtype)

        pad_len = (-N) % C
        N_pad = N + pad_len
        nc = N_pad // C

        if valid_mask is not None:
            vm = valid_mask.to(device=device, dtype=torch.bool)
            if vm.ndim == 2:
                vm = vm.unsqueeze(1).expand(B, H, N)  # [B, H, N]
        else:
            vm = None

        if pad_len > 0:
            qf = F.pad(qf, (0, 0, 0, pad_len), value=0.0)
            kf = F.pad(kf, (0, 0, 0, pad_len), value=0.0)
            vf = F.pad(vf, (0, 0, 0, pad_len), value=0.0)
            af = F.pad(af, (0, pad_len), value=1.0)
            bf = F.pad(bf, (0, pad_len), value=0.0)
            if vm is not None:
                vm = F.pad(vm, (0, pad_len), value=False)
            elif not already_masked:
                vm = torch.ones((B, H, N_pad), device=device, dtype=torch.bool)
                vm[:, :, N:] = False

        if vm is not None and not already_masked:
            vm_f = vm.unsqueeze(-1).to(work_dtype)
            qf = qf * vm_f
            kf = kf * vm_f
            vf = vf * vm_f
            af = torch.where(vm, af, torch.ones_like(af))
            bf = torch.where(vm, bf, torch.zeros_like(bf))

        # Flatten (B, H) -> BH and place num_chunks as dim 0 so chunk slices [c] are 3D contiguous
        qc = qf.reshape(BH, nc, C, dk).transpose(0, 1).contiguous()  # [nc, BH, C, dk]
        kc = kf.reshape(BH, nc, C, dk).transpose(0, 1).contiguous()  # [nc, BH, C, dk]
        vc = vf.reshape(BH, nc, C, dv).transpose(0, 1).contiguous()  # [nc, BH, C, dv]
        log_a = torch.log(af.reshape(BH, nc, C).transpose(0, 1).contiguous().clamp_min(1e-6))
        bc = bf.reshape(BH, nc, C).transpose(0, 1).contiguous()  # [nc, BH, C]
        vmc = vm.reshape(BH, nc, C).transpose(0, 1).contiguous() if vm is not None else None

        tril_s, _, eye = _get_wy_masks(C, device, work_dtype, tril_strict, tril_incl, eye_c)
        o_all, S_final, delta_norm = _chunkwise_wy_core_from_chunks(
            qc, kc, vc, log_a, bc, vmc, tril_s, eye, return_final_state=return_final_state
        )

        o = o_all.transpose(0, 1).reshape(B, H, N_pad, dv)[:, :, :N, :]
        surprise_norm = delta_norm.transpose(0, 1).reshape(B, H, N_pad)[:, :, :N]
        M_final = (
            S_final.view(B, H, dk, dv).transpose(-1, -2).contiguous()
            if (return_final_state and S_final is not None)
            else None
        )

    return o, M_final, surprise_norm


class HouseholderDeltaScan(nn.Module):
    """Channel 1: Overflow-Proof Chunkwise Parallel WY Gated Householder-DeltaNet.

    Supports both standard `n_householder=1` and DeltaProduct `n_householder >= 2`
    (applying `n_householder` sequential Householder reflections per token via sequence interleaving).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        is_causal: bool = True,
        chunk_size: int = 64,
        beta_max: float = 2.0,
        use_qk_norm: bool = True,
        n_householder: int = 1,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if not is_causal and (n_heads < 2 or n_heads % 2 != 0):
            raise ValueError(
                f"Bidirectional HouseholderDeltaScan requires even n_heads >= 2, got {n_heads}"
            )
        if n_householder < 1:
            raise ValueError(f"n_householder must be >= 1, got {n_householder}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.is_causal = bool(is_causal)
        self.chunk_size = int(chunk_size)
        self.beta_max = float(beta_max)
        self.use_qk_norm = bool(use_qk_norm)
        self.n_householder = int(n_householder)

        self.anchor_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.anchor_proj = nn.Linear(d_model, d_model, bias=False)
        self.pre_norm = _FusedRMSNorm(d_model, eps=norm_eps)

        # For n_householder=r: 1 query + r keys + r values => (1 + 2*r)*d_model
        self.qkv_proj = nn.Linear(d_model, (1 + 2 * self.n_householder) * d_model, bias=False)
        # 1 alpha decay + r beta Householder step sizes per head => (1 + r)*n_heads
        self.gate_proj = nn.Linear(d_model, (1 + self.n_householder) * n_heads, bias=True)
        self.o_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        C = self.chunk_size
        self.register_buffer(
            "_tril_strict", torch.tril(torch.ones((C, C), dtype=torch.bool), diagonal=-1), persistent=False
        )
        self.register_buffer(
            "_tril_incl", torch.tril(torch.ones((C, C), dtype=torch.bool), diagonal=0), persistent=False
        )
        self.register_buffer("_eye_c", torch.eye(C, dtype=torch.float32), persistent=False)

    def reset_gate_biases(self) -> None:
        """Initialize alpha bias to +2.0 (retention ~0.88) and beta biases to 0.0 (beta ~beta_max/2)."""
        with torch.no_grad():
            self.gate_proj.bias[: self.n_heads].fill_(2.0)
            self.gate_proj.bias[self.n_heads :].zero_()

    def effective_chunk_size(self, seq_len_eff: int) -> int:
        """Select algebraically invariant WY chunk size avoiding unnecessary right-padding on short N."""
        if seq_len_eff <= 32 and self.chunk_size > 32:
            return 32
        return self.chunk_size

    def compute_anchor(self, x_anc: torch.Tensor) -> torch.Tensor:
        """Precompute immutable anchor projection once outside the recurrent depth loop."""
        return self.anchor_proj(self.anchor_norm(x_anc))

    def forward(
        self,
        h: torch.Tensor,
        x_anc: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        precomputed_anc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        B, N, D = h.shape
        H = self.n_heads
        dh = self.head_dim
        r = self.n_householder
        orig_dtype = h.dtype
        BH = B * H
        N_eff = N * r
        C = self.effective_chunk_size(N_eff)
        tril_s = self._tril_strict[:C, :C]
        tril_i = self._tril_incl[:C, :C]
        eye_c = self._eye_c[:C, :C]
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        anc_term = precomputed_anc if precomputed_anc is not None else self.compute_anchor(x_anc)
        h_in = self.pre_norm(h + anc_term)

        # Projections execute in active autocast dtype (bf16 Tensor Cores)
        qkv = self.qkv_proj(h_in)
        gates = self.gate_proj(h_in)  # [B, N, (1+r)*H]

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            pad_len = (-N_eff) % C
            N_pad = N_eff + pad_len
            nc = N_pad // C

            if r == 1 and self.is_causal:
                # Zero-copy single-permute direct path for causal r=1
                if pad_len > 0:
                    qkv_p = F.pad(qkv, (0, 0, 0, pad_len), value=0.0)
                    gates_p = F.pad(gates, (0, 0, 0, pad_len), value=0.0)
                else:
                    qkv_p = qkv
                    gates_p = gates

                qkv_c = (
                    qkv_p.view(B, nc, C, 3, H, dh)
                    .permute(3, 1, 0, 4, 2, 5)
                    .reshape(3, nc, BH, C, dh)
                    .float()
                )
                qc, kc, vc = qkv_c.unbind(0)
                gates_c = (
                    gates_p.view(B, nc, C, 2, H)
                    .permute(3, 1, 0, 4, 2)
                    .reshape(2, nc, BH, C)
                    .float()
                )
                a_logit, b_logit = gates_c.unbind(0)

                if self.use_qk_norm:
                    qc = F.rms_norm(qc, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                    kc = F.rms_norm(kc, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                log_a = F.logsigmoid(a_logit)
                bc = self.beta_max * torch.sigmoid(b_logit)

                vmc: Optional[torch.Tensor] = None
                if attention_mask is not None:
                    vm = attention_mask.to(device=h.device, dtype=torch.bool)
                    if pad_len > 0:
                        vm = F.pad(vm, (0, pad_len), value=False)
                    vmc = (
                        vm.view(B, nc, C)
                        .unsqueeze(2)
                        .expand(B, nc, H, C)
                        .permute(1, 0, 2, 3)
                        .reshape(nc, BH, C)
                    )
                elif pad_len > 0:
                    vm = torch.ones((B, N_pad), device=h.device, dtype=torch.bool)
                    vm[:, N:] = False
                    vmc = (
                        vm.view(B, nc, C)
                        .unsqueeze(2)
                        .expand(B, nc, H, C)
                        .permute(1, 0, 2, 3)
                        .reshape(nc, BH, C)
                    )

                if vmc is not None:
                    vmc_f = vmc.unsqueeze(-1).to(qc.dtype)
                    qc = qc * vmc_f
                    kc = kc * vmc_f
                    vc = vc * vmc_f
                    log_a = torch.where(vmc, log_a, torch.zeros_like(log_a))
                    bc = torch.where(vmc, bc, torch.zeros_like(bc))

                o_all, _, delta_norm = _chunkwise_wy_core_from_chunks(
                    qc, kc, vc, log_a, bc, vmc, tril_s, eye_c, return_final_state=False
                )
                o_merged = (
                    o_all.view(nc, B, H, C, dh)
                    .permute(1, 0, 3, 2, 4)
                    .reshape(B, N_pad, D)[:, :N, :]
                    .to(orig_dtype)
                )
                s_mean = (
                    delta_norm.view(nc, B, H, C)
                    .mean(dim=2)
                    .permute(1, 0, 2)
                    .reshape(B, N_pad)[:, :N]
                )
                surprise = torch.log1p(s_mean)
            elif r == 1:
                # Zero-copy fused path for bidirectional r=1 (H/2 fwd + H/2 bwd heads)
                half = H // 2
                if pad_len > 0:
                    qkv_p = F.pad(qkv, (0, 0, 0, pad_len), value=0.0)
                    gates_p = F.pad(gates, (0, 0, 0, pad_len), value=0.0)
                else:
                    qkv_p = qkv
                    gates_p = gates

                q_f, k_f, v_f = qkv_p.float().view(B, N_pad, 3, H, dh).unbind(2)
                a_logit, b_logit = gates_p.float().view(B, N_pad, 2, H).unbind(2)
                if self.use_qk_norm:
                    q_f = F.rms_norm(q_f, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                    k_f = F.rms_norm(k_f, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                log_a = F.logsigmoid(a_logit)
                bc = self.beta_max * torch.sigmoid(b_logit)

                vm_tok: Optional[torch.Tensor] = None
                if attention_mask is not None:
                    vm_tok = attention_mask.to(device=h.device, dtype=torch.bool)
                    if pad_len > 0:
                        vm_tok = F.pad(vm_tok, (0, pad_len), value=False)
                elif pad_len > 0:
                    vm_tok = torch.ones((B, N_pad), device=h.device, dtype=torch.bool)
                    vm_tok[:, N:] = False

                if vm_tok is not None:
                    vm_h = vm_tok.unsqueeze(-1).expand(B, N_pad, H)  # [B, N_pad, H]
                    vm_f = vm_h.unsqueeze(-1).to(q_f.dtype)
                    q_f = q_f * vm_f
                    k_f = k_f * vm_f
                    v_f = v_f * vm_f
                    log_a = torch.where(vm_h, log_a, torch.zeros_like(log_a))
                    bc = torch.where(vm_h, bc, torch.zeros_like(bc))
                    vm_bi = torch.cat([vm_h[:, :, :half], torch.flip(vm_h[:, :, half:], dims=[1])], dim=2)
                    vmc = (
                        vm_bi.view(B, nc, C, H)
                        .permute(1, 0, 3, 2)
                        .reshape(nc, BH, C)
                    )
                else:
                    vmc = None

                q_bi = torch.cat([q_f[:, :, :half], torch.flip(q_f[:, :, half:], dims=[1])], dim=2)
                k_bi = torch.cat([k_f[:, :, :half], torch.flip(k_f[:, :, half:], dims=[1])], dim=2)
                v_bi = torch.cat([v_f[:, :, :half], torch.flip(v_f[:, :, half:], dims=[1])], dim=2)
                la_bi = torch.cat([log_a[:, :, :half], torch.flip(log_a[:, :, half:], dims=[1])], dim=2)
                bc_bi = torch.cat([bc[:, :, :half], torch.flip(bc[:, :, half:], dims=[1])], dim=2)

                qc = q_bi.view(B, nc, C, H, dh).permute(1, 0, 3, 2, 4).reshape(nc, BH, C, dh)
                kc = k_bi.view(B, nc, C, H, dh).permute(1, 0, 3, 2, 4).reshape(nc, BH, C, dh)
                vc = v_bi.view(B, nc, C, H, dh).permute(1, 0, 3, 2, 4).reshape(nc, BH, C, dh)
                la_c = la_bi.view(B, nc, C, H).permute(1, 0, 3, 2).reshape(nc, BH, C)
                bc_c = bc_bi.view(B, nc, C, H).permute(1, 0, 3, 2).reshape(nc, BH, C)

                o_all, _, delta_norm = _chunkwise_wy_core_from_chunks(
                    qc, kc, vc, la_c, bc_c, vmc, tril_s, eye_c, return_final_state=False
                )

                o_bi_tok = o_all.view(nc, B, H, C, dh).permute(1, 0, 3, 2, 4).reshape(B, N_pad, H, dh)
                s_bi_tok = delta_norm.view(nc, B, H, C).permute(1, 0, 3, 2).reshape(B, N_pad, H)
                o_unflip = torch.cat(
                    [o_bi_tok[:, :, :half], torch.flip(o_bi_tok[:, :, half:], dims=[1])], dim=2
                )[:, :N, :, :]
                s_unflip = torch.cat(
                    [s_bi_tok[:, :, :half], torch.flip(s_bi_tok[:, :, half:], dims=[1])], dim=2
                )[:, :N, :]

                o_merged = o_unflip.reshape(B, N, D).to(orig_dtype)
                surprise = torch.log1p(s_unflip.mean(dim=-1))
            else:
                # DeltaProduct rank-r interleaving: [B, N, ...] -> [B, H, N, r, ...]
                gates_f = gates.float()
                q_raw, k_raw, v_raw = qkv.split([D, r * D, r * D], dim=-1)
                q_tok = q_raw.float().view(B, N, H, dh).transpose(1, 2)  # [B, H, N, dh]
                k_tok = k_raw.float().view(B, N, r, H, dh).permute(0, 3, 1, 2, 4)  # [B, H, N, r, dh]
                v_tok = v_raw.float().view(B, N, r, H, dh).permute(0, 3, 1, 2, 4)
                if self.use_qk_norm:
                    q_tok = F.rms_norm(q_tok, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                    k_tok = F.rms_norm(k_tok, (dh,), None, 1e-12 / dh) * inv_sqrt_dh

                alpha_logit = gates_f[..., :H]  # [B, N, H]
                beta_logit = gates_f[..., H:].view(B, N, r, H)  # [B, N, r, H]
                alpha_0 = torch.sigmoid(alpha_logit).transpose(1, 2).unsqueeze(-1)  # [B, H, N, 1]
                alpha_ones = torch.ones((B, H, N, r - 1), device=h.device, dtype=torch.float32)
                alpha_tok = torch.cat([alpha_0, alpha_ones], dim=-1)  # [B, H, N, r]
                beta_tok = (self.beta_max * torch.sigmoid(beta_logit)).permute(0, 3, 1, 2)  # [B, H, N, r]

                # Query only on final sub-step r-1 (zeros on 0..r-2)
                q_pad_sub = torch.zeros((B, H, N, r - 1, dh), device=h.device, dtype=torch.float32)
                q_sub = torch.cat([q_pad_sub, q_tok.unsqueeze(3)], dim=3)  # [B, H, N, r, dh]

                if not self.is_causal:
                    half = H // 2
                    if attention_mask is not None:
                        vm_t = attention_mask.to(device=h.device, dtype=torch.bool).unsqueeze(1).expand(B, H, N)
                    else:
                        vm_t = torch.ones((B, H, N), device=h.device, dtype=torch.bool)
                    q_sub = torch.cat([q_sub[:, :half], torch.flip(q_sub[:, half:], dims=[2])], dim=1)
                    k_tok = torch.cat([k_tok[:, :half], torch.flip(k_tok[:, half:], dims=[2])], dim=1)
                    v_tok = torch.cat([v_tok[:, :half], torch.flip(v_tok[:, half:], dims=[2])], dim=1)
                    alpha_tok = torch.cat([alpha_tok[:, :half], torch.flip(alpha_tok[:, half:], dims=[2])], dim=1)
                    beta_tok = torch.cat([beta_tok[:, :half], torch.flip(beta_tok[:, half:], dims=[2])], dim=1)
                    vm_t = torch.cat([vm_t[:, :half], torch.flip(vm_t[:, half:], dims=[2])], dim=1)
                    vm_eff = vm_t.unsqueeze(-1).expand(B, H, N, r).reshape(B, H, N_eff)
                else:
                    if attention_mask is not None:
                        vm_eff = (
                            attention_mask.to(device=h.device, dtype=torch.bool)
                            .unsqueeze(-1)
                            .expand(B, N, r)
                            .reshape(B, N_eff)
                        )
                    else:
                        vm_eff = None

                qf = q_sub.reshape(B, H, N_eff, dh)
                kf = k_tok.reshape(B, H, N_eff, dh)
                vf = v_tok.reshape(B, H, N_eff, dh)
                alpha = alpha_tok.reshape(B, H, N_eff)
                beta = beta_tok.reshape(B, H, N_eff)

                o_raw, _, s_raw = chunkwise_wy_householder_delta(
                    qf,
                    kf,
                    vf,
                    alpha,
                    beta,
                    valid_mask=vm_eff,
                    chunk_size=C,
                    tril_strict=tril_s,
                    tril_incl=tril_i,
                    eye_c=eye_c,
                    return_final_state=False,
                )
                o_tok = o_raw.view(B, H, N, r, dh)[:, :, :, r - 1, :]  # [B, H, N, dh]
                s_tok = s_raw.view(B, H, N, r).mean(dim=-1)  # [B, H, N]
                if not self.is_causal:
                    half = H // 2
                    o_f = torch.cat([o_tok[:, :half], torch.flip(o_tok[:, half:], dims=[2])], dim=1)
                    s_norm = torch.cat([s_tok[:, :half], torch.flip(s_tok[:, half:], dims=[2])], dim=1)
                else:
                    o_f, s_norm = o_tok, s_tok

                o_merged = o_f.transpose(1, 2).contiguous().view(B, N, D).to(orig_dtype)
                surprise = torch.log1p(s_norm.mean(dim=1))

            if attention_mask is not None:
                surprise = torch.where(
                    attention_mask.to(device=h.device, dtype=torch.bool),
                    surprise,
                    torch.zeros_like(surprise),
                )

        u_mem = self.resid_drop(self.o_proj(self.o_norm(o_merged)))

        N_pad_f = float(nc * C)
        extra_flops_b1 = 6.0 * N_pad_f * float(C * D) + 6.0 * float(max(0, nc - 1) * C * D * dh)
        return u_mem, surprise, extra_flops_b1


class WorkspaceBlock(nn.Module):
    """Self-attention + SwiGLU deliberation block over the M_slot global workspace registers."""

    def __init__(
        self,
        d_w: int,
        n_ws_heads: int,
        d_ff_w: int,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_w % n_ws_heads != 0:
            raise ValueError(f"d_w={d_w} must be divisible by n_ws_heads={n_ws_heads}")
        self.d_w = int(d_w)
        self.n_ws_heads = int(n_ws_heads)
        self.head_dim = self.d_w // self.n_ws_heads
        self.dropout_p = float(dropout)

        self.norm1 = _FusedRMSNorm(d_w, eps=norm_eps)
        self.qkv_proj = nn.Linear(d_w, 3 * d_w, bias=False)
        self.o_proj = nn.Linear(d_w, d_w, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = _FusedRMSNorm(d_w, eps=norm_eps)
        self.ffn = SwiGLU(d_w, d_ff_w, dropout=dropout)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        B, M, Dw = w.shape
        x = self.norm1(w)
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, M, self.n_ws_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, M, self.n_ws_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, M, self.n_ws_heads, self.head_dim).transpose(1, 2)

        drop_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, M, Dw)
        w = w + self.resid_drop(self.o_proj(out))
        w = w + self.ffn(self.norm2(w))
        return w


class GlobalLatentWorkspace(nn.Module):
    """Channel 2 (Gen-2): Dual-Mode Surprise-Routed Global Latent Workspace + Linear Local RoPE Attention.

    - Bidirectional (`is_causal=False`):
      1. Surprise-routed Read CrossAttn -> WorkspaceBlock -> Unit-RMS Spherical Lock (`||W|| == sqrt(d_w)`).
      2. Broadcast Write CrossAttn + Linear-Cost Local RoPE Peer Attention (`O(N * bidir_local_window)`,
         default `bidir_local_window=64`, zero extra params, full 2D peer visibility on 6x6 Sudoku & Graphs!).
    - Causal (`is_causal=True`):
      Zero-loop Parallel Strictly Causal Block-Prefix Workspace with Unit-RMS Spherical Lock on `W_pre` +
      strictly causal local RoPE attention within each block (exact O(1) streaming KV-cache!).
    """

    def __init__(
        self,
        d_model: int,
        d_w: int,
        m_slots: int,
        n_ws_heads: int,
        d_ff_w: int,
        is_causal: bool = True,
        ws_block_size: int = 32,
        bidir_local_window: int = 64,
        use_surprise_routing: bool = True,
        use_bidir_local_attn: bool = True,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_w % n_ws_heads != 0:
            raise ValueError(f"d_w={d_w} must be divisible by n_ws_heads={n_ws_heads}")
        self.d_model = int(d_model)
        self.d_w = int(d_w)
        self.m_slots = int(m_slots)
        self.n_ws_heads = int(n_ws_heads)
        self.head_dim = self.d_w // self.n_ws_heads
        self.is_causal = bool(is_causal)
        self.ws_block_size = int(ws_block_size)
        self.bidir_local_window = int(bidir_local_window)
        self.use_surprise_routing = bool(use_surprise_routing)
        self.use_bidir_local_attn = bool(use_bidir_local_attn)
        self.dropout_p = float(dropout)
        self.norm_eps = float(norm_eps)

        self.norm_tok = _FusedRMSNorm(d_model, eps=norm_eps)
        self.norm_ws_read = _FusedRMSNorm(d_w, eps=norm_eps)
        self.read_q = nn.Linear(d_w, d_w, bias=False)
        self.read_kv = nn.Linear(d_model, 2 * d_w, bias=False)
        self.read_o = nn.Linear(d_w, d_w, bias=False)

        if self.use_surprise_routing:
            self.surprise_gamma = nn.Parameter(torch.full((self.m_slots,), 0.5))
        else:
            self.surprise_gamma = None

        self.ws_block = WorkspaceBlock(
            d_w=d_w,
            n_ws_heads=n_ws_heads,
            d_ff_w=d_ff_w,
            dropout=dropout,
            norm_eps=norm_eps,
        )

        self.norm_ws_write = _FusedRMSNorm(d_w, eps=norm_eps)
        self.write_q = nn.Linear(d_model, d_w, bias=False)
        self.write_kv = nn.Linear(d_w, 2 * d_w, bias=False)
        self.write_o = nn.Linear(d_w, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        max_loc = max(self.ws_block_size, self.bidir_local_window)
        self.local_rope = RotaryEmbedding(self.head_dim, max_seq_len=max_loc, base=rope_base)
        self.register_buffer("_local_eye", torch.eye(max_loc, dtype=torch.bool), persistent=False)

        if self.is_causal:
            self.ws_depth_logit = nn.Parameter(torch.zeros(d_w))
            self.ws_prefix_decay = nn.Parameter(torch.tensor(2.0))
            self.register_buffer(
                "_local_causal_tril",
                torch.tril(torch.ones((self.ws_block_size, self.ws_block_size), dtype=torch.bool)),
                persistent=False,
            )
        else:
            self.ws_depth_logit = None
            self.ws_prefix_decay = None

    def _build_read_bias(
        self,
        surprise: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int,
        seq_len: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Build additive SDPA mask `[B, 1, M_slot, L]` combining surprise salience + key padding."""
        bias: Optional[torch.Tensor] = None
        if self.use_surprise_routing and surprise is not None and self.surprise_gamma is not None:
            raw_gamma = self.surprise_gamma if torch.is_grad_enabled() else self.surprise_gamma.detach()
            gamma = raw_gamma.view(1, 1, self.m_slots, 1).to(dtype=dtype)
            s = surprise.to(dtype=dtype).view(batch_size, 1, 1, seq_len)
            bias = gamma * s

        row_has_valid: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=device, dtype=torch.bool)  # [B, L]
            if not vm.all():
                row_has_valid = vm.any(dim=-1)  # [B]
                safe_vm = vm.clone()
                if not row_has_valid.all():
                    safe_vm[~row_has_valid, 0] = True
                pad_mask = (~safe_vm).view(batch_size, 1, 1, seq_len)
                if bias is None:
                    bias = torch.zeros(
                        (batch_size, 1, self.m_slots, seq_len), device=device, dtype=dtype
                    )
                bias = bias.masked_fill(pad_mask, float("-inf"))
        return bias, row_has_valid

    def _forward_bidirectional(
        self,
        h_mid: torch.Tensor,
        W_state: torch.Tensor,
        surprise: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        B, N, _ = h_mid.shape
        M = self.m_slots
        Hw = self.n_ws_heads
        dhw = self.head_dim
        Dw = self.d_w
        drop_p = self.dropout_p if self.training else 0.0
        device = h_mid.device

        h_norm = self.norm_tok(h_mid)
        k_tok_flat, v_tok_flat = self.read_kv(h_norm).chunk(2, dim=-1)
        k_tok = k_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)  # [B, Hw, N, dhw]
        v_tok = v_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)

        # 1. Surprise-routed workspace read
        q_ws = self.read_q(self.norm_ws_read(W_state)).view(B, M, Hw, dhw).transpose(1, 2)
        attn_bias, row_has_valid = self._build_read_bias(
            surprise, attention_mask, q_ws.dtype, device, B, N
        )
        read_out = F.scaled_dot_product_attention(
            q_ws, k_tok, v_tok, attn_mask=attn_bias, dropout_p=drop_p, is_causal=False
        )
        read_out = read_out.transpose(1, 2).contiguous().view(B, M, Dw)
        W_tilde = W_state + self.resid_drop(self.read_o(read_out))

        # 2. Global M_slot x M_slot workspace deliberation + Unit-RMS Spherical Lock (||W|| == sqrt(d_w)!)
        W_next = _unit_sphere_rms(self.ws_block(W_tilde), eps=self.norm_eps)
        if row_has_valid is not None and not row_has_valid.all():
            W_next = torch.where(row_has_valid[:, None, None], W_next, W_state)

        # 3. Broadcast back to tokens
        q_tok_flat = self.write_q(h_norm)
        q_tok = q_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)
        k_ws, v_ws = self.write_kv(self.norm_ws_write(W_next)).chunk(2, dim=-1)
        k_ws = k_ws.view(B, M, Hw, dhw).transpose(1, 2)
        v_ws = v_ws.view(B, M, Hw, dhw).transpose(1, 2)
        ws_out = F.scaled_dot_product_attention(
            q_tok, k_ws, v_ws, dropout_p=drop_p, is_causal=False
        )
        ws_out = ws_out.transpose(1, 2).contiguous().view(B, N, Dw)

        # 4. Gen-2 Linear-Cost Bidirectional Local RoPE Peer Attention (O(N * bidir_local_window), 0 extra params!)
        loc_flops_b1 = 0.0
        if self.use_bidir_local_attn:
            C_loc = min(N, self.bidir_local_window)
            pad_len = (-N) % C_loc
            N_pad = N + pad_len
            nb = N_pad // C_loc

            if pad_len > 0:
                ql = F.pad(q_tok_flat, (0, 0, 0, pad_len), value=0.0)
                kl = F.pad(k_tok_flat, (0, 0, 0, pad_len), value=0.0)
                vl = F.pad(v_tok_flat, (0, 0, 0, pad_len), value=0.0)
            else:
                ql, kl, vl = q_tok_flat, k_tok_flat, v_tok_flat

            ql = ql.view(B, nb, C_loc, Hw, dhw).permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C_loc, dhw)
            kl = kl.view(B, nb, C_loc, Hw, dhw).permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C_loc, dhw)
            vl = vl.view(B, nb, C_loc, Hw, dhw).permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C_loc, dhw)

            cos, sin = self.local_rope(C_loc, device=device, dtype=ql.dtype)
            ql_r, kl_r = apply_rotary_pos_emb(ql, kl, cos, sin)

            has_pad = False
            vm_pad: Optional[torch.Tensor] = None
            if attention_mask is not None:
                vm = attention_mask.to(device=device, dtype=torch.bool)
                if not vm.all() or pad_len > 0:
                    has_pad = True
                    vm_pad = F.pad(vm, (0, pad_len), value=False) if pad_len > 0 else vm
            elif pad_len > 0:
                has_pad = True
                vm_pad = torch.ones((B, N_pad), device=device, dtype=torch.bool)
                vm_pad[:, N:] = False

            if has_pad and vm_pad is not None:
                vm_blk = vm_pad.view(B * nb, 1, 1, C_loc).expand(-1, 1, C_loc, -1)
                local_allow = vm_blk | self._local_eye[:C_loc, :C_loc][None, None, :, :]
                loc_out = F.scaled_dot_product_attention(
                    ql_r, kl_r, vl, attn_mask=local_allow, dropout_p=drop_p, is_causal=False
                )
            else:
                loc_out = F.scaled_dot_product_attention(
                    ql_r, kl_r, vl, dropout_p=drop_p, is_causal=False
                )
            loc_out = loc_out.view(B, nb, Hw, C_loc, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Dw)[
                :, :N, :
            ]
            combined = ws_out + loc_out
            loc_flops_b1 = float(4 * nb * C_loc * C_loc * Dw)
        else:
            combined = ws_out

        u_ws = self.resid_drop(self.write_o(combined))
        extra_flops_b1 = float(8 * N * M * Dw + 4 * M * M * Dw) + loc_flops_b1
        return u_ws, W_next, extra_flops_b1

    def effective_block_size(self, seq_len: int) -> int:
        """Return effective causal block size so nb >= 2 holds for any seq_len >= 2."""
        if seq_len >= 2 and seq_len <= self.ws_block_size:
            return max(1, seq_len // 2)
        return self.ws_block_size

    def precompute_causal_constants(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]]:
        """Precompute step-invariant RoPE, causal EMA Toeplitz matrix P_causal, and g_depth once per forward."""
        if not self.is_causal:
            return None
        C = self.effective_block_size(seq_len)
        nb = (seq_len + C - 1) // C
        cos, sin = self.local_rope(C, device=device, dtype=dtype)
        depth_logit = self.ws_depth_logit if torch.is_grad_enabled() else self.ws_depth_logit.detach()
        g_depth = torch.sigmoid(depth_logit).to(dtype=dtype).view(1, 1, 1, self.d_w)
        if nb > 1:
            m = nb - 1
            decay_logit = (
                self.ws_prefix_decay if torch.is_grad_enabled() else self.ws_prefix_decay.detach()
            )
            log_rho = F.logsigmoid(decay_logit.float())
            idx = torch.arange(m, device=device)
            dist = idx.unsqueeze(1) - idx.unsqueeze(0)
            tril = dist >= 0
            P_causal = torch.where(
                tril,
                torch.exp(log_rho * dist.clamp(min=0).float()),
                torch.zeros((), device=device, dtype=torch.float32),
            ).to(dtype=dtype)
            init_decay = torch.exp(log_rho * (idx + 1).float()).to(dtype=dtype).view(1, m, 1, 1)
        else:
            P_causal = None
            init_decay = None
        return (cos, sin, P_causal, init_decay, g_depth)

    def _forward_causal_block_prefix(
        self,
        h_mid: torch.Tensor,
        W0: torch.Tensor,
        W_pre_prev: torch.Tensor,
        surprise: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        causal_consts: Optional[
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Zero-loop Parallel Strictly Causal Block-Prefix Workspace with Unit-RMS Spherical Lock."""
        B, N, _ = h_mid.shape
        C = self.effective_block_size(N)
        M = self.m_slots
        Hw = self.n_ws_heads
        dhw = self.head_dim
        Dw = self.d_w
        drop_p = self.dropout_p if self.training else 0.0
        device = h_mid.device

        pad_len = (-N) % C
        N_pad = N + pad_len
        nb = N_pad // C

        if pad_len > 0:
            h_pad = F.pad(h_mid, (0, 0, 0, pad_len), value=0.0)
            s_pad = F.pad(surprise, (0, pad_len), value=0.0) if surprise is not None else None
        else:
            h_pad = h_mid
            s_pad = surprise

        has_pad_mask = False
        vm_pad: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=device, dtype=torch.bool)
            if not vm.all() or pad_len > 0:
                has_pad_mask = True
                vm_pad = F.pad(vm, (0, pad_len), value=False) if pad_len > 0 else vm

        # Vectorized token projections ONCE across all N_pad tokens!
        h_norm = self.norm_tok(h_pad)
        q_tok_all = self.write_q(h_norm).view(B, nb, C, Hw, dhw)
        k_tok_all, v_tok_all = self.read_kv(h_norm).chunk(2, dim=-1)
        k_tok_all = k_tok_all.view(B, nb, C, Hw, dhw)
        v_tok_all = v_tok_all.view(B, nb, C, Hw, dhw)

        # 1. Strictly causal local window attention across ALL blocks in ONE batched SDPA call!
        q_loc = q_tok_all.permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C, dhw)
        k_loc = k_tok_all.permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C, dhw)
        v_loc = v_tok_all.permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C, dhw)

        if causal_consts is None:
            causal_consts = self.precompute_causal_constants(N, device, q_loc.dtype)
        assert causal_consts is not None
        cos, sin, P_causal, init_decay, g_depth = causal_consts
        q_loc_r, k_loc_r = apply_rotary_pos_emb(q_loc, k_loc, cos, sin)

        if has_pad_mask and vm_pad is not None:
            vm_blk = vm_pad.view(B * nb, 1, 1, C)
            local_allow = (vm_blk & self._local_causal_tril[:C, :C][None, None, :, :]) | self._local_eye[
                :C, :C
            ][None, None, :, :]
            loc_out = F.scaled_dot_product_attention(
                q_loc_r, k_loc_r, v_loc, attn_mask=local_allow, dropout_p=drop_p, is_causal=False
            )
        else:
            loc_out = F.scaled_dot_product_attention(
                q_loc_r, k_loc_r, v_loc, dropout_p=drop_p, is_causal=True
            )
        loc_out = loc_out.view(B, nb, Hw, C, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Dw)

        # 2. Zero-loop Parallel Causal Block-Prefix Workspace Folding + Unit-RMS Spherical Lock
        w0_safe = W0 if torch.is_grad_enabled() else W0.detach()
        W_init = _unit_sphere_rms(w0_safe.to(dtype=h_mid.dtype), eps=self.norm_eps).view(1, 1, M, Dw).expand(
            B, 1, M, Dw
        )

        if nb > 1:
            m = nb - 1
            W_q_in = W_pre_prev[:, :m].reshape(B * m, M, Dw)
            q_ws = self.read_q(self.norm_ws_read(W_q_in)).view(B * m, M, Hw, dhw).transpose(1, 2)
            k_fold = k_tok_all[:, :m].permute(0, 1, 3, 2, 4).reshape(B * m, Hw, C, dhw)
            v_fold = v_tok_all[:, :m].permute(0, 1, 3, 2, 4).reshape(B * m, Hw, C, dhw)

            s_fold = s_pad.view(B, nb, C)[:, :m].reshape(B * m, C) if s_pad is not None else None
            vm_fold = vm_pad.view(B, nb, C)[:, :m].reshape(B * m, C) if vm_pad is not None else None
            attn_bias_fold, blk_has_valid = self._build_read_bias(
                s_fold, vm_fold, q_ws.dtype, device, B * m, C
            )
            read_out = F.scaled_dot_product_attention(
                q_ws, k_fold, v_fold, attn_mask=attn_bias_fold, dropout_p=drop_p, is_causal=False
            )
            read_out = read_out.transpose(1, 2).contiguous().view(B * m, M, Dw)
            delta_w = self.resid_drop(self.read_o(read_out))
            if blk_has_valid is not None and not blk_has_valid.all():
                delta_w = torch.where(blk_has_valid[:, None, None], delta_w, torch.zeros_like(delta_w))
            delta_w = delta_w.view(B, m, M * Dw)

            assert P_causal is not None and init_decay is not None
            w_acc = (init_decay * W_init) + torch.matmul(P_causal, delta_w).view(B, m, M, Dw)
            W_tilde_tail = (1.0 - g_depth) * w_acc + g_depth * W_pre_prev[:, 1:]

            # Batched WorkspaceBlock + Unit-RMS Spherical Lock (||W_pre|| == sqrt(d_w) forever!)
            W_tail = _unit_sphere_rms(
                self.ws_block(W_tilde_tail.reshape(B * m, M, Dw)), eps=self.norm_eps
            ).view(B, m, M, Dw)
            W_pre_next = torch.cat([W_init, W_tail], dim=1)  # [B, nb, M, Dw]
        else:
            W_pre_next = W_init

        # 3. Emit block c workspace broadcast across ALL nb blocks in ONE batched GEMM + SDPA!
        k_ws, v_ws = self.write_kv(self.norm_ws_write(W_pre_next)).chunk(2, dim=-1)
        k_ws = k_ws.view(B * nb, M, Hw, dhw).transpose(1, 2)
        v_ws = v_ws.view(B * nb, M, Hw, dhw).transpose(1, 2)
        ws_out = F.scaled_dot_product_attention(
            q_loc, k_ws, v_ws, dropout_p=drop_p, is_causal=False
        )
        ws_out = ws_out.view(B, nb, Hw, C, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Dw)

        u_ws = self.resid_drop(self.write_o(ws_out + loc_out))[:, :N, :]

        local_mult = 4 if (has_pad_mask and vm_pad is not None) else 2
        m = max(0, nb - 1)
        extra_flops_b1 = float(
            local_mult * nb * C * C * Dw
            + 4 * nb * C * M * Dw
            + 4 * m * M * C * Dw
            + 2 * m * m * M * Dw
            + 4 * m * M * M * Dw
        )
        return u_ws, W_pre_next, extra_flops_b1

    def forward(
        self,
        h_mid: torch.Tensor,
        W_state: torch.Tensor,
        W0: torch.Tensor,
        surprise: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        causal_consts: Optional[
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        if self.is_causal:
            return self._forward_causal_block_prefix(
                h_mid, W0, W_state, surprise, attention_mask, causal_consts=causal_consts
            )
        return self._forward_bidirectional(h_mid, W_state, surprise, attention_mask)


class DeltaWorkspaceRT(BaseModel):
    """Track C (Gen-2): Surprise-Routed Fast-Weight Workspace Recurrent Transformer."""

    def __init__(
        self,
        config: ModelConfig,
        m_slots: Optional[int] = None,
        d_w: Optional[int] = None,
        n_ws_heads: Optional[int] = None,
        d_ff_w: Optional[int] = None,
        chunk_size: Optional[int] = None,
        ws_block_size: Optional[int] = None,
        bidir_local_window: Optional[int] = None,
        n_householder: Optional[int] = None,
        beta_max: Optional[float] = None,
        use_workspace: Optional[bool] = None,
        use_surprise_routing: Optional[bool] = None,
        use_delta_scan: Optional[bool] = None,
        use_qk_norm: Optional[bool] = None,
        use_bidir_local_attn: Optional[bool] = None,
        adaptive_halt_tau: Optional[float] = None,
        min_halt_steps: int = 1,
        randomize_depth: Optional[bool] = None,
        depth_sigma: float = 0.35,
        min_train_steps: int = 2,
        max_train_steps: Optional[int] = None,
        surprise_loss_weight: Optional[float] = None,
        gradient_checkpointing: Optional[bool] = None,
        qk_norm_prelude_coda: bool = True,
        compensate_ablation_params: Optional[bool] = None,
    ) -> None:
        super().__init__(config)
        extra = config.extra or {}

        def _resolve(val: Any, key: str, default: Any) -> Any:
            if val is not None:
                return val
            return extra.get(key, default)

        d = int(config.d_model)
        H = int(config.n_heads)
        d_ff = int(config.resolved_d_ff())
        n_kv = int(config.resolved_n_kv_heads())

        default_ws_heads = H
        default_d_w = int(round((0.75 * d) / default_ws_heads)) * default_ws_heads
        default_m_slots = 16 if d <= 384 else 24

        self.m_slots = int(_resolve(m_slots, "m_slots", default_m_slots))
        self.n_ws_heads = int(_resolve(n_ws_heads, "n_ws_heads", default_ws_heads))
        self.d_w = int(_resolve(d_w, "d_w", default_d_w))
        self.d_ff_w = int(_resolve(d_ff_w, "d_ff_w", 2 * self.d_w))
        self.chunk_size = int(_resolve(chunk_size, "chunk_size", 64))

        # Decoupled from WY chunk_size so causal workspace granularity stays strictly identical to Gen-2 v2!
        default_ws_blk = 32 if config.max_seq_len > 64 else 8
        self.ws_block_size = int(_resolve(ws_block_size, "ws_block_size", default_ws_blk))
        self.bidir_local_window = int(_resolve(bidir_local_window, "bidir_local_window", 64))
        self.n_householder = int(_resolve(n_householder, "n_householder", 1))

        # Ablation flags
        self.beta_max = float(_resolve(beta_max, "beta_max", 2.0))
        self.use_workspace = bool(_resolve(use_workspace, "use_workspace", True))
        self.use_surprise_routing = bool(_resolve(use_surprise_routing, "use_surprise_routing", True))
        self.use_delta_scan = bool(_resolve(use_delta_scan, "use_delta_scan", True))
        self.use_qk_norm = bool(_resolve(use_qk_norm, "use_qk_norm", True))
        self.use_bidir_local_attn = bool(_resolve(use_bidir_local_attn, "use_bidir_local_attn", True))
        self.adaptive_halt_tau = _resolve(adaptive_halt_tau, "adaptive_halt_tau", None)
        if self.adaptive_halt_tau is not None:
            self.adaptive_halt_tau = float(self.adaptive_halt_tau)
        self.min_halt_steps = int(min_halt_steps)

        # Gen-2 default: surprise_loss_weight = 0.0 (eliminates flat-plateau rank-1 self-lobotomy!)
        self.randomize_depth = bool(_resolve(randomize_depth, "randomize_depth", True))
        self.depth_sigma = float(_resolve(depth_sigma, "depth_sigma", 0.35))
        self.min_train_steps = int(_resolve(min_train_steps, "min_train_steps", 2))
        self.max_train_steps = int(
            _resolve(max_train_steps, "max_train_steps", max(4, 2 * int(config.num_steps)))
        )
        self.surprise_loss_weight = float(_resolve(surprise_loss_weight, "surprise_loss_weight", 0.0))
        self.gradient_checkpointing = bool(
            _resolve(gradient_checkpointing, "gradient_checkpointing", True)
        )
        self.compensate_ablation_params = bool(
            _resolve(compensate_ablation_params, "compensate_ablation_params", True)
        )
        self.bptt_steps = None
        self.norm_eps = float(config.norm_eps)

        # Embeddings
        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

        # 1. Prelude (1 TransformerBlock)
        self.prelude = TransformerBlock(
            d_model=d,
            n_heads=H,
            d_ff=d_ff,
            n_kv_heads=n_kv,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            rope_base=config.rope_base,
            norm_eps=config.norm_eps,
            qk_norm=qk_norm_prelude_coda,
        )
        self.prelude_norm = RMSNorm(d, eps=config.norm_eps)

        # Persistent learnable Global Latent Workspace W^(0)
        if self.use_workspace:
            self.W0 = nn.Parameter(torch.empty(self.m_slots, self.d_w))
        else:
            self.register_parameter("W0", None)

        # 2. Channel 1 — H-DeltaScan (with optional DeltaProduct n_householder >= 2)
        if self.use_delta_scan:
            self.h_delta_scan = HouseholderDeltaScan(
                d_model=d,
                n_heads=H,
                is_causal=config.is_causal,
                chunk_size=self.chunk_size,
                beta_max=self.beta_max,
                use_qk_norm=self.use_qk_norm,
                n_householder=self.n_householder,
                dropout=config.dropout,
                norm_eps=config.norm_eps,
            )
            self.fallback_anchor_norm = None
            self.fallback_anchor_proj = None
        else:
            self.h_delta_scan = None
            self.fallback_anchor_norm = _FusedRMSNorm(d, eps=config.norm_eps)
            self.fallback_anchor_proj = nn.Linear(d, d, bias=False)

        # 3. Channel 2 — Dual-Mode Surprise-Routed Global Latent Workspace + Linear Local RoPE Attention
        if self.use_workspace:
            self.workspace = GlobalLatentWorkspace(
                d_model=d,
                d_w=self.d_w,
                m_slots=self.m_slots,
                n_ws_heads=self.n_ws_heads,
                d_ff_w=self.d_ff_w,
                is_causal=config.is_causal,
                ws_block_size=self.ws_block_size,
                bidir_local_window=self.bidir_local_window,
                use_surprise_routing=self.use_surprise_routing and self.use_delta_scan,
                use_bidir_local_attn=self.use_bidir_local_attn,
                rope_base=config.rope_base,
                dropout=config.dropout,
                norm_eps=config.norm_eps,
            )
        else:
            self.workspace = None

        # 4. Surprise-Gated Spherical Token Fusion (automatic iso-param ablation & DeltaProduct compensation)
        core_d_ff = d_ff
        if self.compensate_ablation_params:
            delta_params = 0
            if not self.use_workspace:
                delta_params += (
                    self.m_slots * self.d_w
                    + 2 * self.d_w * self.d_w
                    + 2 * d * self.d_w
                    + 4 * self.d_w * self.d_w
                    + 3 * self.d_w * self.d_ff_w
                    + 2 * d * self.d_w
                    + 2 * self.d_w * self.d_w
                )
            if not self.use_delta_scan:
                delta_params += 4 * d * d
            elif self.n_householder > 1:
                # Extra 2*(r-1)*d^2 in qkv_proj -> trim core_d_ff to stay strictly iso-param!
                delta_params -= 2 * (self.n_householder - 1) * d * d
            if delta_params != 0:
                adjust_ff = int(round(delta_params / float(3 * d) / 64.0)) * 64
                core_d_ff = max(128, d_ff + adjust_ff)
        self.core_d_ff = int(core_d_ff)

        self.fusion_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        self.token_ffn = SwiGLU(d, self.core_d_ff, dropout=config.dropout)
        self.gate_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        gate_in_dim = d + (1 if self.use_delta_scan else 0)
        self.surprise_gate = nn.Linear(gate_in_dim, d, bias=True)

        # 5. Coda (1 TransformerBlock) + LM Head
        self.coda = TransformerBlock(
            d_model=d,
            n_heads=H,
            d_ff=d_ff,
            n_kv_heads=n_kv,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            rope_base=config.rope_base,
            norm_eps=config.norm_eps,
            qk_norm=qk_norm_prelude_coda,
        )
        self.final_norm = RMSNorm(d, eps=config.norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        init_transformer_weights(self, std=0.02, residual_scale=4)
        res_std = 0.02 / math.sqrt(2.0 * 4.0)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear) and (
                name.endswith("read_o") or name.endswith("write_o") or name.endswith("o_proj")
            ):
                nn.init.normal_(mod.weight, mean=0.0, std=res_std)
        if self.W0 is not None:
            nn.init.normal_(self.W0, mean=0.0, std=0.5)
        if self.h_delta_scan is not None:
            self.h_delta_scan.reset_gate_biases()
        if self.surprise_gate.bias is not None:
            # Gen-2: initialize gate bias to +0.5 (g ~ 0.62) for strong initial angular step authority
            nn.init.constant_(self.surprise_gate.bias, 0.5)
        if self.config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @property
    def supports_variable_steps(self) -> bool:
        return True

    def _sample_train_depth(self) -> int:
        """LogNormal-Poisson randomized recurrence depth sampler (seeded via PyTorch RNG)."""
        mean_r = max(1.0, float(self.config.num_steps))
        sigma = self.depth_sigma
        mu = math.log(mean_r) - 0.5 * (sigma ** 2)
        z = torch.randn((), device="cpu").item()
        rate = math.exp(mu + sigma * z)
        k = int(torch.poisson(torch.tensor(max(0.1, rate), dtype=torch.float32)).item()) + 1
        return max(self.min_train_steps, min(self.max_train_steps, k))

    def _core_step_tensors(
        self,
        h: torch.Tensor,
        W_state: Optional[torch.Tensor],
        x_anc_proj: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        causal_consts: Optional[
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
        ] = None,
        compute_vel: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """Single autonomous recurrent core step with Spherical-Geodesic Norm Lock."""
        B, N, _ = h.shape
        if self.h_delta_scan is not None:
            u_mem, surprise, _ = self.h_delta_scan(
                h, x_anc_proj, attention_mask=attention_mask, precomputed_anc=x_anc_proj
            )
            h_mid = h + u_mem
        else:
            h_mid = h + x_anc_proj
            surprise = torch.zeros((B, N), device=h.device, dtype=torch.float32)

        if self.workspace is not None and W_state is not None and self.W0 is not None:
            u_ws, W_next, _ = self.workspace(
                h_mid,
                W_state,
                self.W0,
                surprise=surprise,
                attention_mask=attention_mask,
                causal_consts=causal_consts,
            )
            fused_in = h_mid + u_ws
        else:
            W_next = W_state
            fused_in = h_mid

        # Gen-2: Unchoked full-bandwidth proposal + Surprise-Gated Spherical-Geodesic Update
        # Locks ||h^(t+1)||_2 == sqrt(d) identically forever -> constant O(1) angular authority!
        u_prop = _unit_sphere_rms(fused_in + self.token_ffn(self.fusion_norm(fused_in)), eps=self.norm_eps)
        h_gn = self.gate_norm(h)
        if self.use_delta_scan:
            gate_in = torch.cat([h_gn, surprise.to(h_gn.dtype).unsqueeze(-1)], dim=-1)
        else:
            gate_in = h_gn
        g = torch.sigmoid(self.surprise_gate(gate_in))
        h_next = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=self.norm_eps)

        # Keep padded positions strictly zeroed if attention_mask is active
        if attention_mask is not None:
            vm = attention_mask.to(device=h.device, dtype=torch.bool)
            if not vm.all():
                h_next = h_next * vm.unsqueeze(-1).to(h_next.dtype)

        # Lazy chordal/angular relative velocity (only computed when halting or return_latents=True!)
        rel_vel: Optional[torch.Tensor] = None
        if compute_vel:
            diff_norm = torch.sqrt((h_next.float() - h.float()).pow(2).sum(dim=-1) + 1e-12)
            h_norm = torch.sqrt(h.float().pow(2).sum(dim=-1) + 1e-12)
            rel_vel = diff_norm / (h_norm + 1e-6)
            if attention_mask is not None:
                vm = attention_mask.to(device=h.device, dtype=torch.bool)
                if not vm.all():
                    rel_vel = torch.where(vm, rel_vel, torch.zeros_like(rel_vel))

        return h_next, W_next, surprise, rel_vel

    def _estimate_core_step_extra_flops_b1(
        self, seq_len: int, attention_mask: Optional[torch.Tensor]
    ) -> float:
        """Exact non-Linear matmul + SDPA FLOPs for one recurrent core step at B=1."""
        flops = 0.0
        if self.h_delta_scan is not None:
            N_eff = seq_len * self.n_householder
            C = self.h_delta_scan.effective_chunk_size(N_eff)
            nc = (N_eff + C - 1) // C
            N_pad = float(nc * C)
            D = float(self.config.d_model)
            dh = float(self.config.d_model // self.config.n_heads)
            flops += 6.0 * N_pad * float(C) * D + 6.0 * float(max(0, nc - 1) * C) * D * dh

        if self.workspace is not None:
            M = self.m_slots
            Dw = self.d_w
            if self.config.is_causal:
                Cw = self.workspace.effective_block_size(seq_len)
                nb = (seq_len + Cw - 1) // Cw
                m = max(0, nb - 1)
                has_pad = attention_mask is not None and not bool(attention_mask.all().item())
                local_mult = 4 if has_pad else 2
                flops += float(
                    local_mult * nb * Cw * Cw * Dw
                    + 4 * nb * Cw * M * Dw
                    + 4 * m * M * Cw * Dw
                    + 2 * m * m * M * Dw
                    + 4 * m * M * M * Dw
                )
            else:
                flops += float(8 * seq_len * M * Dw + 4 * M * M * Dw)
                if self.workspace.use_bidir_local_attn:
                    C_loc = min(seq_len, self.workspace.bidir_local_window)
                    nb_loc = (seq_len + C_loc - 1) // C_loc
                    flops += float(4 * nb_loc * C_loc * C_loc * Dw)
        return flops

    def readout_from_latent(
        self, h: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply Coda + final_norm + lm_head to any intermediate latent state `h` (logit-lens)."""
        x = self.coda(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.lm_head(self.final_norm(x))

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ModelOutput:
        if num_steps is not None:
            T = int(num_steps)
        elif self.training and self.randomize_depth:
            T = self._sample_train_depth()
        else:
            T = int(self.config.num_steps)
        if T < 1:
            raise ValueError(f"num_steps must be >= 1, got {T}")

        B, N = input_ids.shape
        device = input_ids.device

        # 1. Prelude (immutable input anchor x, initialized on the unit-RMS sphere)
        emb = self.emb_drop(self.tok_emb(input_ids))
        x = self.prelude(emb, is_causal=self.config.is_causal, attention_mask=attention_mask)
        x = self.prelude_norm(x)

        valid_bool: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=device, dtype=torch.bool)
            if not vm.all():
                valid_bool = vm
                x = x * valid_bool.unsqueeze(-1).to(x.dtype)

        h = _unit_sphere_rms(x, eps=self.norm_eps)
        if valid_bool is not None:
            h = h * valid_bool.unsqueeze(-1).to(h.dtype)

        # 2. Initialize Persistent Global Latent Workspace state on the unit-RMS sphere
        W_state: Optional[torch.Tensor] = None
        if self.use_workspace and self.W0 is not None and self.workspace is not None:
            w0_live = self.W0 if torch.is_grad_enabled() else self.W0.detach()
            w0_unit = _unit_sphere_rms(w0_live.to(x.dtype), eps=self.norm_eps)
            if self.config.is_causal:
                c_eff = self.workspace.effective_block_size(N)
                nb = (N + c_eff - 1) // c_eff
                W_state = w0_unit.view(1, 1, self.m_slots, self.d_w).expand(
                    B, nb, self.m_slots, self.d_w
                ).contiguous()
            else:
                W_state = w0_unit.unsqueeze(0).expand(B, self.m_slots, self.d_w).contiguous()

        latents: Optional[List[torch.Tensor]] = [h] if return_latents else None
        surprise_traj: List[torch.Tensor] = []
        zeta_traj: List[torch.Tensor] = []
        ws_norms: List[float] = []
        halt_probs_list: List[torch.Tensor] = []

        # Adaptive halting state (eval-only intrinsic surprise-convergence halting)
        use_halt = (not self.training) and (self.adaptive_halt_tau is not None)
        halted = torch.zeros((B, N), device=device, dtype=torch.bool) if use_halt else None
        tok_steps = torch.zeros((B, N), device=device, dtype=torch.float32) if use_halt else None
        tau_ref = float(self.adaptive_halt_tau) if self.adaptive_halt_tau is not None else 0.1

        # Precompute step-invariant anchor projection and causal workspace constants ONCE before T loop
        if self.h_delta_scan is not None:
            x_anc_proj = self.h_delta_scan.compute_anchor(x)
        else:
            x_anc_proj = self.fallback_anchor_proj(self.fallback_anchor_norm(x))

        use_ckpt = bool(self.training and self.gradient_checkpointing and torch.is_grad_enabled() and T > 1)
        compute_dtype = (
            torch.get_autocast_dtype(device.type)
            if torch.is_autocast_enabled(device.type)
            else x.dtype
        )
        causal_consts = (
            self.workspace.precompute_causal_constants(N, device, compute_dtype)
            if (self.workspace is not None and self.config.is_causal and not use_ckpt)
            else None
        )
        last_surprise: Optional[torch.Tensor] = None
        last_zeta: Optional[torch.Tensor] = None
        need_vel = bool(use_halt or return_latents)
        steps_executed = 0

        # 3. Autonomous Recurrent Core Loop
        for t in range(T):
            if use_ckpt:
                h_cand, W_next, surprise_t, rel_vel_t = checkpoint(
                    self._core_step_tensors,
                    h,
                    W_state,
                    x_anc_proj,
                    valid_bool,
                    None,
                    need_vel,
                    use_reentrant=False,
                )
            else:
                h_cand, W_next, surprise_t, rel_vel_t = self._core_step_tensors(
                    h, W_state, x_anc_proj, valid_bool, causal_consts, need_vel
                )

            steps_executed += 1

            if need_vel:
                assert rel_vel_t is not None
                zeta_t = surprise_t + rel_vel_t  # [B, N] strictly per-token!
                if use_halt and halted is not None and tok_steps is not None:
                    active = ~halted
                    h = torch.where(active.unsqueeze(-1), h_cand, h)
                    tok_steps = tok_steps + active.float()
                    if (t + 1) >= self.min_halt_steps:
                        newly_halted = zeta_t < self.adaptive_halt_tau
                        halted = halted | newly_halted
                        if valid_bool is not None:
                            halted = halted | (~valid_bool)
                    W_state = W_next
                else:
                    h = h_cand
                    W_state = W_next

                last_zeta = zeta_t
                halt_probs_list.append(torch.sigmoid((tau_ref - zeta_t.detach()) / 0.25))

                if return_latents:
                    assert latents is not None
                    latents.append(h)
                    surprise_traj.append(surprise_t.detach())
                    zeta_traj.append(zeta_t.detach())
                    if W_state is not None:
                        ws_norms.append(float(W_state.detach().float().norm(dim=-1).mean().item()))

                if use_halt and halted is not None and bool(halted.all().item()):
                    last_surprise = surprise_t
                    break
            else:
                h = h_cand
                W_state = W_next

            last_surprise = surprise_t

        # 4. Coda + Readout
        logits = self.readout_from_latent(h, attention_mask=attention_mask)

        # 5. Optional Auxiliary Loss (default surprise_loss_weight=0.0 in Gen-2 to prevent flat-plateau collapse)
        aux_loss: Optional[torch.Tensor] = None
        if (
            self.training
            and self.use_delta_scan
            and last_surprise is not None
            and self.surprise_loss_weight > 0.0
        ):
            s_sq = last_surprise.float().pow(2)
            if valid_bool is not None:
                denom = valid_bool.float().sum().clamp_min(1.0)
                l_surprise_decay = (s_sq * valid_bool.float()).sum() / denom
            else:
                l_surprise_decay = s_sq.mean()
            aux_loss = self.surprise_loss_weight * l_surprise_decay

        # 6. Steps used & exact extra_flops_b1 accounting (zero H2D copy / CUDA-Graph-safe!)
        if use_halt and tok_steps is not None:
            if valid_bool is not None:
                steps_per_ex = (tok_steps * valid_bool.float()).sum(dim=-1) / valid_bool.float().sum(
                    dim=-1
                ).clamp_min(1.0)
                steps_used = steps_per_ex
            else:
                steps_used = tok_steps.mean(dim=-1)
        else:
            steps_used = torch.full((), float(steps_executed), device=device, dtype=torch.float32)

        halt_probs = torch.stack(halt_probs_list, dim=-1) if halt_probs_list else None
        per_step_extra = self._estimate_core_step_extra_flops_b1(N, valid_bool)
        extra_flops_b1 = float(steps_executed) * per_step_extra

        metrics: Dict[str, Any] = {
            "effective_depth": float(1 + steps_executed + 1),
            "steps_executed": float(steps_executed),
            "extra_flops_b1": extra_flops_b1,
            "kv_cache_o1": True,
            "n_householder": self.n_householder,
        }
        if return_latents:
            metrics["mean_surprise_final"] = (
                float(last_surprise.detach().float().mean().item()) if last_surprise is not None else 0.0
            )
            metrics["mean_zeta_final"] = (
                float(last_zeta.detach().float().mean().item()) if last_zeta is not None else 0.0
            )
            metrics["surprise_trajectory"] = surprise_traj
            metrics["zeta_trajectory"] = zeta_traj
            metrics["mean_surprise_by_step"] = [float(s.float().mean().item()) for s in surprise_traj]
            metrics["mean_zeta_by_step"] = [float(z.float().mean().item()) for z in zeta_traj]
            metrics["workspace_norms"] = ws_norms

        return ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=steps_used,
            halt_probs=halt_probs,
            latents=latents,
            metrics=metrics,
        )
