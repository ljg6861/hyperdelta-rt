"""Track B Gen-2: PDE-ET v2 (Unchoked Primal-Dual Energy-Equilibrium Transformer).

Constrained-Optimization / Saddle-Point Paradigm for Pure Latent-Space Reasoning
(ZERO Chain-of-Thought; implementing Section 4 + Gen-2 Section 8.3 of docs/THEORY_AND_DESIGN.md):

Key Gen-2 Breakthrough Upgrades over v1 (eliminating the Round 1 self-choking bottleneck
while preserving v1's 5x-8x label-free OOD/ID energy separation & exact T=64 stability):
1. Unchoked Full-Width Anchored Relational Propagation (`MHA` at full `d = d_model`):
     c^(t) = MHA_RoPE,d(Q = W_Q norm(z_bar^(t)), K = W_K norm(z_bar^(t)) + K_x, V = W_V norm(z_bar^(t)) + V_x)
   `c^(t)` flows directly and unchoked into the primal proposal `u^(t)` — never throttled
   through the verifier residual `r^(t)` and never penalized toward zero.
2. Detached-Calibrated Signed Verifier Field (`d_r = 0.375 * d`, e.g., `d_r=96` at `d=256`,
   `d_r=192` at `d=512`):
     r^(t) = W_r2 SiLU(W_r1 [norm(z_bar^(t)); norm(c^(t)); norm(x)]) in R^{N x d_r}
     e_i^(t) = (1 / (2 * d_r)) * ||r_i^(t)||_2^2
   Self-supervised contrastive calibration `L_contrast` (margin m=2.0, training-only, zero
   inference cost, strictly causal-safe in LM mode) is evaluated STRICTLY on detached
   backbone states `(z.detach(), c.detach(), x.detach())` with early `L_lyap` disabled
   (`lyap_weight=0.0` default) — provably zero gradient choke into `z` or `c`.
3. Scale-Matched Signed Dual Injection + Floor-Protected Spherical Convex Update:
     lambda_i^(t+1) = gamma_i * lambda_i^(t) + sigma_i * r_i^(t)          (fp32 leaky integrator)
     r_hat = RMSNorm(r),  lam_hat = RMSNorm(lambda^(t+1))                 (eliminates scale mismatch)
     u_i^(t) = RMSNorm(z_i + c_i + SwiGLU(RMSNorm(z_i + c_i + W_inj x_i + W_dual [r_hat; lam_hat])))
     alpha_i^(t) = sigmoid(W_alpha [norm(z); norm(c); lam_hat; log(1+e_i)]) * (r_rms / (r_rms + tau_0))
     z_i^(t+1) = (1 - alpha_i^(t)) * z_i^(t) + alpha_i^(t) * u_i^(t)      (norm_ratio ~ 1.0 forever!)
     z_bar_i^(t+1) = z_i^(t+1) + mu_i^(t) * (z_i^(t+1) - z_i^(t))         (Chambolle-Pock)
   With `tau_0 = 0.005`, active unsolved tokens keep ~99.5% unchoked angular authority through
   `T=64+`, while exact equilibrium (`r == 0`) still locks identically (`|z^T - z^0| == 0.0`).
4. Segmented Gradient Checkpointing every `K_c = 4` steps (`use_reentrant=False`) for exact
   full-horizon BPTT across `T in [1..24]` within <= 1 GB VRAM (plus optional phantom tail
   for `T > 24`), exact active-set skipping with post-halt KV refresh at eval, and full
   support for all 5 iso-parameter leave-one-out ablation flags.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.common import (
    BaseModel,
    ModelConfig,
    ModelOutput,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    TransformerBlock,
    apply_rotary_pos_emb,
    build_sdpa_mask,
    init_transformer_weights,
)

_UNSET = object()


def _round_multiple(val: float, multiple_of: int = 32) -> int:
    return max(multiple_of, multiple_of * int(round(val / multiple_of)))


def _resolve_default_d_r(d_model: int) -> int:
    """Resolve default compact signed-verifier width `d_r = 0.375 * d_model` (96 @ 256, 192 @ 512)."""
    return _round_multiple(0.375 * d_model, multiple_of=16)


def _smooth_rms_and_energy(r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute scale-invariant energy `e = 0.5 * mean(r^2)` and smooth zero-exact RMS in fp32.

    Avoids NaN gradients at exact `r == 0` while guaranteeing `r_rms == 0.0` identically
    when `r == 0.0` (exact equilibrium zero-drift lock).
    """
    r_f = r.float()
    r_mean_sq = (r_f * r_f).mean(dim=-1, keepdim=True)  # [..., 1]
    energy = 0.5 * r_mean_sq.squeeze(-1)  # [...] == (1 / (2 * d_r)) * ||r||_2^2
    eps = 1e-12
    r_rms = (torch.sqrt(r_mean_sq + eps) - math.sqrt(eps)).clamp_min(0.0)
    return r_rms, energy


class AnchoredRelationalAttention(nn.Module):
    """Full-width Multi-Head Attention with RoPE and frozen Prelude anchor `(K_x, V_x)`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"Attention head_dim={self.head_dim} must be even for RoPE")
        self.dropout_p = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.qk_norm = bool(qk_norm)
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)

    def _project_qkv(
        self,
        z_norm: torch.Tensor,
        k_anchor: torch.Tensor,
        v_anchor: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = z_norm.shape
        q = self.q_proj(z_norm).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = (self.k_proj(z_norm) + k_anchor).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = (self.v_proj(z_norm) + v_anchor).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm and self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    def forward(
        self,
        z_norm: torch.Tensor,
        k_anchor: torch.Tensor,
        v_anchor: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        return_kv: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        bsz, seq_len, _ = z_norm.shape
        cos, sin = self.rope(seq_len, device=z_norm.device, dtype=z_norm.dtype)
        q, k, v = self._project_qkv(z_norm, k_anchor, v_anchor, cos, sin)

        sdpa_mask, causal_flag = build_sdpa_mask(seq_len, is_causal, attention_mask, z_norm.device)
        drop_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=drop_p,
            is_causal=causal_flag,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.resid_drop(self.o_proj(out))
        if return_kv:
            return out, k, v
        return out, None, None

    def forward_active(
        self,
        z_norm_act: torch.Tensor,    # [N_act, d]
        k_anchor_act: torch.Tensor,  # [N_act, d]
        v_anchor_act: torch.Tensor,  # [N_act, d]
        active_mask: torch.Tensor,   # [B, L] bool (non-empty)
        k_cache: torch.Tensor,       # [B, H, L, dh]
        v_cache: torch.Tensor,       # [B, H, L, dh]
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Active-set attention: projects & queries strictly active tokens while
        reading refreshed frozen `(k_cache, v_cache)` for halted tokens."""
        bsz, seq_len = active_mask.shape
        device = z_norm_act.device
        dtype = z_norm_act.dtype
        n_act = z_norm_act.shape[0]

        cos_full, sin_full = self.rope(seq_len, device=device, dtype=dtype)
        b_idx, pos_idx = active_mask.nonzero(as_tuple=True)

        q_act = self.q_proj(z_norm_act).view(n_act, self.n_heads, self.head_dim)
        k_act = (self.k_proj(z_norm_act) + k_anchor_act).view(n_act, self.n_heads, self.head_dim)
        v_act = (self.v_proj(z_norm_act) + v_anchor_act).view(n_act, self.n_heads, self.head_dim)

        if self.qk_norm and self.q_norm is not None and self.k_norm is not None:
            q_act = self.q_norm(q_act)
            k_act = self.k_norm(k_act)

        cos_act = cos_full[0, 0, pos_idx, :].unsqueeze(1)
        sin_act = sin_full[0, 0, pos_idx, :].unsqueeze(1)
        q_act, k_act = apply_rotary_pos_emb(q_act, k_act, cos_act, sin_act)

        k_new = k_cache.clone()
        v_new = v_cache.clone()
        k_new[b_idx, :, pos_idx, :] = k_act
        v_new[b_idx, :, pos_idx, :] = v_act

        counts = active_mask.sum(dim=1)
        l_q_max = int(counts.max().item())

        q_packed = torch.zeros((bsz, self.n_heads, l_q_max, self.head_dim), device=device, dtype=dtype)
        q_pos = torch.zeros((bsz, l_q_max), device=device, dtype=torch.long)

        slot_idx_full = active_mask.long().cumsum(dim=1) - 1
        slot_act = slot_idx_full[b_idx, pos_idx]
        q_packed[b_idx, :, slot_act, :] = q_act
        q_pos[b_idx, slot_act] = pos_idx

        if attention_mask is not None:
            key_valid = attention_mask.to(device=device, dtype=torch.bool)
        else:
            key_valid = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)

        allow = key_valid[:, None, None, :].expand(bsz, 1, l_q_max, seq_len)
        if is_causal:
            key_positions = torch.arange(seq_len, device=device, dtype=torch.long)[None, None, None, :]
            allow = allow & (key_positions <= q_pos[:, None, :, None])

        row_has_any = allow.any(dim=-1, keepdim=True)
        if not row_has_any.all():
            fallback = torch.zeros_like(allow)
            fallback.scatter_(-1, q_pos[:, None, :, None], True)
            allow = torch.where(row_has_any, allow, fallback)

        out_packed = F.scaled_dot_product_attention(
            q_packed,
            k_new,
            v_new,
            attn_mask=allow,
            dropout_p=0.0,
            is_causal=False,
        )

        out_act = out_packed[b_idx, :, slot_act, :].contiguous().view(n_act, self.d_model)
        out_act = self.resid_drop(self.o_proj(out_act))
        sdpa_flops_b1 = 4.0 * float(l_q_max) * float(seq_len) * float(self.d_model)
        return out_act, k_new, v_new, sdpa_flops_b1

    def refresh_kv_subset(
        self,
        z_norm_sub: torch.Tensor,    # [N_sub, d]
        k_anchor_sub: torch.Tensor,  # [N_sub, d]
        v_anchor_sub: torch.Tensor,  # [N_sub, d]
        sub_mask: torch.Tensor,      # [B, L] bool (non-empty)
        k_cache: torch.Tensor,       # [B, H, L, dh]
        v_cache: torch.Tensor,       # [B, H, L, dh]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Refresh cached `(k, v)` strictly at `sub_mask` indices from their final
        post-update frozen `z_bar` (eliminates stale pre-update KV for halted tokens)."""
        _, seq_len = sub_mask.shape
        n_sub = z_norm_sub.shape[0]
        b_idx, pos_idx = sub_mask.nonzero(as_tuple=True)
        cos_full, sin_full = self.rope(seq_len, device=z_norm_sub.device, dtype=z_norm_sub.dtype)

        k_sub = (self.k_proj(z_norm_sub) + k_anchor_sub).view(n_sub, self.n_heads, self.head_dim)
        v_sub = (self.v_proj(z_norm_sub) + v_anchor_sub).view(n_sub, self.n_heads, self.head_dim)
        if self.qk_norm and self.k_norm is not None:
            k_sub = self.k_norm(k_sub)

        cos_sub = cos_full[0, 0, pos_idx, :].unsqueeze(1)
        sin_sub = sin_full[0, 0, pos_idx, :].unsqueeze(1)
        half = self.head_dim // 2
        k_rot_half = torch.cat([-k_sub[..., half:], k_sub[..., :half]], dim=-1)
        k_sub = (k_sub * cos_sub) + (k_rot_half * sin_sub)

        k_new = k_cache.clone()
        v_new = v_cache.clone()
        k_new[b_idx, :, pos_idx, :] = k_sub
        v_new[b_idx, :, pos_idx, :] = v_sub
        return k_new, v_new


class ConstraintVerifier(nn.Module):
    """Unchoked full-width anchored MHA + decoupled signed verifier field `V_theta`.

    - Produces full-bandwidth relational context `c^(t) in R^{N x d}` directly for primal updates.
    - Computes signed violation vector `r^(t) = W_r2 SiLU(W_r1 [norm(z_bar); norm(c); norm(x)]) in R^{N x d_r}`
      whose contrastive calibration runs strictly on detached `(z, c, x)` (provably zero backbone choke!).
    """

    def __init__(
        self,
        d_model: int,
        d_r: int,
        n_heads: int,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
        signed_residual: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_r = d_r
        self.signed_residual = bool(signed_residual)

        self.norm_z = RMSNorm(d_model, eps=norm_eps)
        self.attn = AnchoredRelationalAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
        )
        self.norm_c = RMSNorm(d_model, eps=norm_eps)
        self.r_in = nn.Linear(3 * d_model, d_r, bias=False)
        self.r_head = nn.Linear(d_r, d_r, bias=False)

    def compute_residual(
        self,
        z_norm: torch.Tensor,
        c_norm: torch.Tensor,
        x_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate signed verifier MLP strictly on normalized `(z_bar, c, x)`."""
        r = self.r_head(F.silu(self.r_in(torch.cat([z_norm, c_norm, x_norm], dim=-1))))
        if not self.signed_residual:
            r = F.relu(r)
        return r

    def compute_residual_from_raw(
        self,
        z: torch.Tensor,
        c: torch.Tensor,
        x_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Detached-safe residual evaluation (used for contrastive verifier calibration)."""
        dtype = x_norm.dtype
        z_n = self.norm_z(z.to(dtype))
        c_n = self.norm_c(c.to(dtype))
        return self.compute_residual(z_n, c_n, x_norm)

    def forward_full(
        self,
        z_bar: torch.Tensor,
        k_anchor: torch.Tensor,
        v_anchor: torch.Tensor,
        x_norm: Optional[torch.Tensor] = None,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        return_kv: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        z_norm = self.norm_z(z_bar)
        c, k_kv, v_kv = self.attn(
            z_norm,
            k_anchor,
            v_anchor,
            is_causal=is_causal,
            attention_mask=attention_mask,
            return_kv=return_kv,
        )
        c_norm = self.norm_c(c)
        xn = x_norm if x_norm is not None else torch.zeros_like(z_norm)
        r = self.compute_residual(z_norm, c_norm, xn)
        return r, c, z_norm, c_norm, k_kv, v_kv

    def forward(
        self,
        z_bar: torch.Tensor,
        k_anchor: torch.Tensor,
        v_anchor: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        return_kv: bool = False,
        x_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Standard 4-tuple verifier forward `(r, c, k_kv, v_kv)` (audit-compatible)."""
        r, c, _, _, k_kv, v_kv = self.forward_full(
            z_bar,
            k_anchor,
            v_anchor,
            x_norm=x_norm,
            is_causal=is_causal,
            attention_mask=attention_mask,
            return_kv=return_kv,
        )
        return r, c, k_kv, v_kv

    def forward_active(
        self,
        z_bar_act: torch.Tensor,
        k_anchor_act: torch.Tensor,
        v_anchor_act: torch.Tensor,
        x_norm_act: torch.Tensor,
        active_mask: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        z_norm_act = self.norm_z(z_bar_act)
        c_act, k_new, v_new, sdpa_flops_b1 = self.attn.forward_active(
            z_norm_act,
            k_anchor_act,
            v_anchor_act,
            active_mask=active_mask,
            k_cache=k_cache,
            v_cache=v_cache,
            is_causal=is_causal,
            attention_mask=attention_mask,
        )
        c_norm_act = self.norm_c(c_act)
        r_act = self.compute_residual(z_norm_act, c_norm_act, x_norm_act)
        return r_act, c_act, z_norm_act, c_norm_act, k_new, v_new, sdpa_flops_b1

    def refresh_kv_subset(
        self,
        z_bar_sub: torch.Tensor,
        k_anchor_sub: torch.Tensor,
        v_anchor_sub: torch.Tensor,
        sub_mask: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_norm_sub = self.norm_z(z_bar_sub)
        return self.attn.refresh_kv_subset(
            z_norm_sub, k_anchor_sub, v_anchor_sub, sub_mask, k_cache, v_cache
        )


class PrimalDualUpdater(nn.Module):
    """Unchoked Primal-Dual Augmented-Lagrangian / Chambolle-Pock updater `P_theta`."""

    def __init__(
        self,
        d_model: int,
        d_r: int,
        d_ff_p: int,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        gamma_min: float = 0.85,
        gamma_max: float = 0.99,
        tau_0: float = 0.005,
        mu_max: float = 0.4,
        use_dual: bool = True,
        use_residual_gate: bool = True,
        use_extrapolation: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_r = d_r
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.tau_0 = float(tau_0)
        self.mu_max = float(mu_max)
        self.use_dual = bool(use_dual)
        self.use_residual_gate = bool(use_residual_gate)
        self.use_extrapolation = bool(use_extrapolation)

        self.norm_r = RMSNorm(d_r, eps=norm_eps)
        if self.use_dual:
            self.dual_gates = nn.Linear(d_model + d_r, 2 * d_r, bias=True)
            self.norm_lam = RMSNorm(d_r, eps=norm_eps)
            self.dual_proj = nn.Linear(2 * d_r, d_model, bias=False)
            alpha_in_dim = 2 * d_model + d_r + 1
        else:
            self.dual_gates = None
            self.norm_lam = None
            self.dual_proj = nn.Linear(d_r, d_model, bias=False)
            alpha_in_dim = 2 * d_model + 1

        self.x_inj = nn.Linear(d_model, d_model, bias=False)
        self.norm_ffn_in = RMSNorm(d_model, eps=norm_eps)
        self.primal_ffn = SwiGLU(d_model, d_ff_p, dropout=dropout)
        self.norm_u = RMSNorm(d_model, eps=norm_eps)

        self.norm_z = RMSNorm(d_model, eps=norm_eps)
        self.alpha_gate = nn.Linear(alpha_in_dim, d_model, bias=True)

        if self.use_extrapolation:
            self.mu_gate = nn.Linear(d_r, 1, bias=True)
        else:
            self.mu_gate = None

    def forward(
        self,
        z: torch.Tensor,           # [..., d] (fp32 state)
        lam: torch.Tensor,         # [..., d_r] (fp32 state)
        r: torch.Tensor,           # [..., d_r] (compute dtype)
        c: torch.Tensor,           # [..., d] (compute dtype — unchoked MHA output!)
        z_bar_norm: torch.Tensor,  # [..., d] (compute dtype)
        c_norm: torch.Tensor,      # [..., d] (compute dtype)
        x_norm: torch.Tensor,      # [..., d] (compute dtype)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one Unchoked Primal-Dual Augmented-Lagrangian step.

        Returns `(z_next [fp32], z_bar_next [fp32], lam_next [fp32], energy [fp32])`.
        """
        compute_dtype = x_norm.dtype
        r_rms, energy = _smooth_rms_and_energy(r)  # [..., 1], [...] in fp32
        r_hat = self.norm_r(r)

        # 1. Signed dual ascent (persistent Lagrange multiplier in fp32) + scale-matched norm
        if self.use_dual and self.dual_gates is not None and self.norm_lam is not None:
            raw_gamma, raw_sigma = self.dual_gates(torch.cat([z_bar_norm, r], dim=-1)).chunk(2, dim=-1)
            gamma = self.gamma_min + (self.gamma_max - self.gamma_min) * torch.sigmoid(raw_gamma.float())
            sigma = F.softplus(raw_sigma.float())
            lam_next = gamma * lam.float() + sigma * r.float()
            lam_hat = self.norm_lam(lam_next.to(compute_dtype))
            dual_drive = self.dual_proj(torch.cat([r_hat, lam_hat], dim=-1))
        else:
            lam_next = lam.float()
            lam_hat = None
            dual_drive = self.dual_proj(r_hat)

        # 2. Unchoked primal proposal: direct residual attention `z + c` + SwiGLU with anchor & dual
        z_c = z.to(compute_dtype)
        z_plus_c = z_c + c
        ffn_in = self.norm_ffn_in(z_plus_c + self.x_inj(x_norm) + dual_drive)
        u = self.norm_u(z_plus_c + self.primal_ffn(ffn_in))

        # 3. Energy-aware spherical convex update (constant radius + exact zero-drift lock at r==0)
        if self.use_residual_gate:
            gate_factor = r_rms / (r_rms + self.tau_0)
        else:
            gate_factor = torch.ones_like(r_rms)

        z_norm = self.norm_z(z_c)
        log_e_feat = torch.log1p(energy).unsqueeze(-1).to(compute_dtype)
        if lam_hat is not None:
            alpha_in = torch.cat([z_norm, c_norm, lam_hat, log_e_feat], dim=-1)
        else:
            alpha_in = torch.cat([z_norm, c_norm, log_e_feat], dim=-1)

        alpha = torch.sigmoid(self.alpha_gate(alpha_in).float()) * gate_factor
        z_f = z.float()
        z_next = (1.0 - alpha) * z_f + alpha * u.float()

        # 4. Chambolle-Pock extrapolation (vanishes cleanly at exact equilibrium)
        if self.use_extrapolation and self.mu_gate is not None:
            mu = self.mu_max * torch.sigmoid(self.mu_gate(r).float()) * gate_factor
            z_bar_next = z_next + mu * (z_next - z_f)
        else:
            z_bar_next = z_next

        return z_next, z_bar_next, lam_next, energy


class PDEET(BaseModel):
    """Track B Gen-2: Unchoked Primal-Dual Energy-Equilibrium Transformer (PDE-ET v2)."""

    def __init__(
        self,
        config: ModelConfig,
        d_r: Any = _UNSET,
        d_ff_p: Any = _UNSET,
        n_prelude_layers: Any = _UNSET,
        n_coda_layers: Any = _UNSET,
        gamma_min: Any = _UNSET,
        gamma_max: Any = _UNSET,
        tau_0: Any = _UNSET,
        mu_max: Any = _UNSET,
        checkpoint_every: Any = _UNSET,
        use_checkpoint: Any = _UNSET,
        max_bptt_steps: Any = _UNSET,
        phantom_tail_steps: Any = _UNSET,
        randomize_depth: Any = _UNSET,
        depth_sigma: Any = _UNSET,
        min_train_steps: Any = _UNSET,
        max_train_steps: Any = _UNSET,
        lyap_rho: Any = _UNSET,
        lyap_weight: Any = _UNSET,
        contrast_margin: Any = _UNSET,
        contrast_weight: Any = _UNSET,
        dual_reg_weight: Any = _UNSET,
        use_dual: Any = _UNSET,
        use_residual_gate: Any = _UNSET,
        use_contrast_lyap: Any = _UNSET,
        use_extrapolation: Any = _UNSET,
        signed_residual: Any = _UNSET,
        adaptive_halt_eps: Any = _UNSET,
        min_halt_steps: Any = _UNSET,
        halt_eps_ref: Any = _UNSET,
        active_set_skip: Any = _UNSET,
        qk_norm: Any = _UNSET,
    ) -> None:
        super().__init__(config)
        ex = config.extra or {}

        def _get(val: Any, key: str, default: Any) -> Any:
            if val is not _UNSET:
                return val
            return ex.get(key, default)

        # Core architectural & ablation flags
        self.use_dual = bool(_get(use_dual, "use_dual", True))
        self.use_residual_gate = bool(_get(use_residual_gate, "use_residual_gate", True))
        self.use_contrast_lyap = bool(_get(use_contrast_lyap, "use_contrast_lyap", True))
        self.use_extrapolation = bool(_get(use_extrapolation, "use_extrapolation", True))
        self.signed_residual = bool(_get(signed_residual, "signed_residual", True))
        self.adaptive_halt_eps = _get(adaptive_halt_eps, "adaptive_halt_eps", None)
        if self.adaptive_halt_eps is not None:
            self.adaptive_halt_eps = float(self.adaptive_halt_eps)

        self.min_halt_steps = max(1, int(_get(min_halt_steps, "min_halt_steps", 2)))
        self.halt_eps_ref = float(_get(halt_eps_ref, "halt_eps_ref", 0.05))
        self.active_set_skip = bool(_get(active_set_skip, "active_set_skip", True))
        self.qk_norm = bool(_get(qk_norm, "qk_norm", True))

        self.n_prelude_layers = int(_get(n_prelude_layers, "n_prelude_layers", 1))
        self.n_coda_layers = int(_get(n_coda_layers, "n_coda_layers", 1))

        # Dimensions (matched to ~3.20M non-embed at d=256 and ~12.80M at d=512)
        d = int(config.d_model)
        d_ff = config.resolved_d_ff()
        n_kv = config.resolved_n_kv_heads()

        d_r_val = _get(d_r, "d_r", None)
        self.d_r = int(d_r_val) if d_r_val is not None else _resolve_default_d_r(d)
        # Kept for informational parity with run_track_b.py metadata
        self.d_ff_r = self.d_r

        d_ff_p_val = _get(d_ff_p, "d_ff_p", None)
        if d_ff_p_val is not None:
            self.d_ff_p = int(d_ff_p_val)
        elif self.use_dual:
            # Exact Section 8.3 width: 928 at d=256, 1856 at d=512 (~3.625 * d)
            self.d_ff_p = _round_multiple(3.625 * d, 32)
        else:
            # Protocol Sec 4.3 iso-parameter compensation when `use_dual=False`
            removed = (d + self.d_r) * (2 * self.d_r) + 2 * self.d_r * d
            extra_ff = removed / max(1.0, 3.0 * d)
            self.d_ff_p = _round_multiple(3.625 * d + extra_ff, 32)

        # Dynamics hyperparameters (Gen-2: tau_0=0.005 avoids premature freeze while locking at r==0)
        self.gamma_min = float(_get(gamma_min, "gamma_min", 0.85))
        self.gamma_max = float(_get(gamma_max, "gamma_max", 0.99))
        self.tau_0 = float(_get(tau_0, "tau_0", 0.005))
        self.mu_max = float(_get(mu_max, "mu_max", 0.4))

        # BPTT & checkpointing configuration
        self.checkpoint_every = max(1, int(_get(checkpoint_every, "checkpoint_every", 4)))
        self.use_checkpoint = bool(_get(use_checkpoint, "use_checkpoint", True))
        self.max_bptt_steps = int(_get(max_bptt_steps, "max_bptt_steps", 24))
        self.phantom_tail_steps = int(_get(phantom_tail_steps, "phantom_tail_steps", 16))
        self.bptt_steps = self.max_bptt_steps

        # Randomized training horizon
        self.randomize_depth = bool(_get(randomize_depth, "randomize_depth", True))
        self.depth_sigma = float(_get(depth_sigma, "depth_sigma", 0.35))
        self.min_train_steps = max(1, int(_get(min_train_steps, "min_train_steps", 2)))
        max_ts = _get(max_train_steps, "max_train_steps", None)
        self.max_train_steps = (
            int(max_ts)
            if max_ts is not None
            else max(4, min(self.max_bptt_steps, 2 * int(config.num_steps)))
        )

        # Gen-2 Detached Self-Supervised Verifier Calibration (early L_lyap disabled by default!)
        self.lyap_rho = float(_get(lyap_rho, "lyap_rho", 0.95))
        self.lyap_weight = float(_get(lyap_weight, "lyap_weight", 0.0))
        self.contrast_margin = float(_get(contrast_margin, "contrast_margin", 2.0))
        self.contrast_weight = float(_get(contrast_weight, "contrast_weight", 0.05))
        self.dual_reg_weight = float(_get(dual_reg_weight, "dual_reg_weight", 1e-4))

        # 1. Embeddings & Prelude
        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.prelude = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d,
                    n_heads=config.n_heads,
                    d_ff=d_ff,
                    n_kv_heads=n_kv,
                    dropout=config.dropout,
                    max_seq_len=config.max_seq_len,
                    rope_base=config.rope_base,
                    norm_eps=config.norm_eps,
                    qk_norm=self.qk_norm,
                )
                for _ in range(self.n_prelude_layers)
            ]
        )
        self.prelude_norm = RMSNorm(d, eps=config.norm_eps)

        # Initial primal state z^(0) = RMSNorm(W_{z0} x) & full-width frozen anchor (K_x, V_x)
        self.init_z = nn.Linear(d, d, bias=False)
        self.init_z_norm = RMSNorm(d, eps=config.norm_eps)
        self.anchor_kv = nn.Linear(d, 2 * d, bias=False)

        # 2. Unchoked Full-Width Anchored MHA + Detached-Calibrated Signed Verifier V_theta
        self.verifier = ConstraintVerifier(
            d_model=d,
            d_r=self.d_r,
            n_heads=config.n_heads,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            rope_base=config.rope_base,
            qk_norm=self.qk_norm,
            norm_eps=config.norm_eps,
            signed_residual=self.signed_residual,
        )

        # 3. Primal-Dual Updater P_theta
        self.primal_dual = PrimalDualUpdater(
            d_model=d,
            d_r=self.d_r,
            d_ff_p=self.d_ff_p,
            dropout=config.dropout,
            norm_eps=config.norm_eps,
            gamma_min=self.gamma_min,
            gamma_max=self.gamma_max,
            tau_0=self.tau_0,
            mu_max=self.mu_max,
            use_dual=self.use_dual,
            use_residual_gate=self.use_residual_gate,
            use_extrapolation=self.use_extrapolation,
        )

        # 4. Coda & LM Readout
        self.coda = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d,
                    n_heads=config.n_heads,
                    d_ff=d_ff,
                    n_kv_heads=n_kv,
                    dropout=config.dropout,
                    max_seq_len=config.max_seq_len,
                    rope_base=config.rope_base,
                    norm_eps=config.norm_eps,
                    qk_norm=self.qk_norm,
                )
                for _ in range(self.n_coda_layers)
            ]
        )
        self.final_norm = RMSNorm(d, eps=config.norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        self._init_weights()
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        total_blocks = max(1, self.n_prelude_layers + self.n_coda_layers + 2)
        init_transformer_weights(self, std=0.02, residual_scale=total_blocks)

        # Calibrate signed verifier MLP so initial r_rms ~ 1.0 (e_i ~ 0.5) across all widths
        d = int(self.config.d_model)
        nn.init.normal_(self.verifier.r_in.weight, mean=0.0, std=1.0 / math.sqrt(3.0 * d))
        nn.init.normal_(self.verifier.r_head.weight, mean=0.0, std=1.7 / math.sqrt(float(self.d_r)))

        # Gentle initial dual projection into primal FFN highway
        nn.init.normal_(
            self.primal_dual.dual_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * total_blocks)
        )

        # Calibrate dual gates: gamma ~ 0.92 (mid [0.85, 0.99]), sigma ~ 0.31 (softplus(-1.0))
        if self.primal_dual.dual_gates is not None and self.primal_dual.dual_gates.bias is not None:
            with torch.no_grad():
                self.primal_dual.dual_gates.bias[: self.d_r].zero_()
                self.primal_dual.dual_gates.bias[self.d_r :].fill_(-1.0)

        # Strong initial relational propagation authority (sigmoid(+0.85) ~ 0.70)
        if self.primal_dual.alpha_gate.bias is not None:
            nn.init.constant_(self.primal_dual.alpha_gate.bias, 0.85)

        # Gentle initial Chambolle-Pock extrapolation (0.4 * sigmoid(-0.5) ~ 0.15)
        if self.primal_dual.mu_gate is not None and self.primal_dual.mu_gate.bias is not None:
            nn.init.constant_(self.primal_dual.mu_gate.bias, -0.5)

    @property
    def supports_variable_steps(self) -> bool:
        return True

    def _sample_train_depth(self) -> int:
        """LogNormal-Poisson randomized training horizon (respects torch.manual_seed)."""
        mean_r = max(1.0, float(self.config.num_steps))
        sigma = self.depth_sigma
        mu = math.log(mean_r) - 0.5 * (sigma ** 2)
        z = torch.randn((), device="cpu").item()
        rate = math.exp(mu + sigma * z)
        k = int(torch.poisson(torch.tensor(max(0.1, rate), dtype=torch.float32)).item()) + 1
        return max(self.min_train_steps, min(self.max_train_steps, k))

    def readout_from_latent(
        self,
        z: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply Coda + final_norm + lm_head to an intermediate primal state `z`."""
        h = z.to(self.tok_emb.weight.dtype)
        for blk in self.coda:
            h = blk(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.lm_head(self.final_norm(h))

    def _dense_step_with_context(
        self,
        z: torch.Tensor,
        z_bar: torch.Tensor,
        lam: torch.Tensor,
        x_norm: torch.Tensor,
        k_anchor: torch.Tensor,
        v_anchor: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        return_kv: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        r, c, z_bar_norm, c_norm, k_kv, v_kv = self.verifier.forward_full(
            z_bar.to(x_norm.dtype),
            k_anchor,
            v_anchor,
            x_norm=x_norm,
            is_causal=self.config.is_causal,
            attention_mask=attention_mask,
            return_kv=return_kv,
        )
        z_next, z_bar_next, lam_next, energy = self.primal_dual(
            z=z,
            lam=lam,
            r=r,
            c=c,
            z_bar_norm=z_bar_norm,
            c_norm=c_norm,
            x_norm=x_norm,
        )
        return z_next, z_bar_next, lam_next, c, energy, k_kv, v_kv

    def _dense_step(
        self,
        z: torch.Tensor,
        z_bar: torch.Tensor,
        lam: torch.Tensor,
        x_norm: torch.Tensor,
        k_anchor: torch.Tensor,
        v_anchor: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        return_kv: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Standard 6-tuple step wrapper `(z, z_bar, lam, energy, k_kv, v_kv)` (audit-compatible)."""
        z_n, zb_n, l_n, _, e, k_kv, v_kv = self._dense_step_with_context(
            z, z_bar, lam, x_norm, k_anchor, v_anchor, attention_mask, return_kv=return_kv
        )
        return z_n, zb_n, l_n, e, k_kv, v_kv

    def _run_segment(
        self,
        z: torch.Tensor,
        z_bar: torch.Tensor,
        lam: torch.Tensor,
        x_norm: torch.Tensor,
        k_anchor: torch.Tensor,
        v_anchor: torch.Tensor,
        seg_len: int,
        attention_mask: Optional[torch.Tensor],
        collect_z: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        energies: List[torch.Tensor] = []
        z_trace: List[torch.Tensor] = []
        c_last: Optional[torch.Tensor] = None
        for _ in range(seg_len):
            z, z_bar, lam, c_last, energy, _, _ = self._dense_step_with_context(
                z, z_bar, lam, x_norm, k_anchor, v_anchor, attention_mask, return_kv=False
            )
            energies.append(energy)
            if collect_z:
                z_trace.append(z)
        assert c_last is not None
        seg_e = torch.stack(energies, dim=0)  # [seg_len, B, L]
        seg_z = torch.stack(z_trace, dim=0) if collect_z else None
        return z, z_bar, lam, c_last, seg_e, seg_z

    def _build_negative_state(
        self,
        z_final: torch.Tensor,       # [B, L, d] fp32
        valid_mask: torch.Tensor,    # [B, L] bool
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Construct strictly causal-safe & padding-invariant corrupted negative states."""
        bsz, seq_len, d = z_final.shape
        device = z_final.device
        z_base = z_final.detach()

        # 1. Gaussian off-manifold corruption (scaled to per-token RMS, sigma ~ U[0.4, 1.0])
        tok_rms = z_base.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=0.2, max=4.0)
        sigma = 0.4 + 0.6 * torch.rand((bsz, 1, 1), device=device, dtype=torch.float32)
        z_gauss = z_base + sigma * tok_rms * torch.randn_like(z_base)

        # 2. Structural constraint corruption
        if self.config.is_causal:
            # STRICTLY CAUSAL-SAFE: NEVER permute along sequence dim L!
            if bsz > 1:
                z_roll = torch.roll(z_base, shifts=1, dims=0)
                v_roll = torch.roll(valid_mask, shifts=1, dims=0)
                z_struct = torch.where(v_roll.unsqueeze(-1), z_roll, z_gauss)
            else:
                signs = torch.where(
                    torch.rand((bsz, seq_len, d), device=device) < 0.5,
                    torch.ones(1, device=device, dtype=torch.float32),
                    -torch.ones(1, device=device, dtype=torch.float32),
                )
                z_struct = torch.roll(z_base, shifts=max(1, d // 2), dims=-1) * signs
        else:
            # Bidirectional (e.g., Sudoku/Graph): permute strictly among valid positions per example
            if valid_mask.all() and seq_len > 1:
                perm = torch.rand((bsz, seq_len), device=device).argsort(dim=-1)
                z_struct = torch.gather(z_base, dim=1, index=perm.unsqueeze(-1).expand(-1, -1, d))
            elif seq_len > 1:
                z_struct = z_base.clone()
                for b in range(bsz):
                    valid_idx = valid_mask[b].nonzero(as_tuple=False).squeeze(-1)
                    if valid_idx.numel() > 1:
                        perm = valid_idx[torch.randperm(valid_idx.numel(), device=device)]
                        z_struct[b, valid_idx] = z_base[b, perm]
                    else:
                        z_struct[b] = z_gauss[b]
            else:
                z_struct = z_gauss

        mix_gauss = torch.rand((bsz, seq_len, 1), device=device) < 0.5
        z_neg = torch.where(mix_gauss, z_gauss, z_struct)
        return z_neg.to(compute_dtype)

    def _compute_aux_loss(
        self,
        energies: torch.Tensor,       # [T, B, L] fp32
        z_final: torch.Tensor,        # [B, L, d] fp32
        c_final: torch.Tensor,        # [B, L, d] compute dtype
        x_norm: torch.Tensor,         # [B, L, d] compute dtype
        lam_final: torch.Tensor,      # [B, L, d_r] fp32
        valid_mask: torch.Tensor,     # [B, L] bool
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """100% target-free, detached-calibrated verifier shaping (training-only).

        CRITICAL ANTI-CHOKE GUARANTEE (Section 8.3):
        `L_contrast` evaluates strictly on `(z_final.detach(), c_final.detach(), x_norm.detach())`,
        so gradients flow ONLY into verifier parameters (`r_in`, `r_head`) and NEVER choke the
        backbone relational attention or primal dynamics!
        """
        valid_f = valid_mask.float()
        n_valid = valid_f.sum().clamp_min(1.0)
        log_e = torch.log1p(energies)  # [T, B, L]

        # 1. Optional Lyapunov monotonicity margin (disabled by default in Gen-2: lyap_weight=0.0)
        if self.lyap_weight > 0.0 and energies.shape[0] >= 2:
            e_bar = (log_e * valid_f.unsqueeze(0)).sum(dim=(1, 2)) / n_valid
            l_lyap = F.relu(e_bar[1:] - self.lyap_rho * e_bar[:-1]).mean()
        else:
            l_lyap = energies.new_zeros(())

        # 2. Detached-calibrated contrastive negative-state verifier loss (provably zero backbone choke!)
        z_det = z_final.detach()
        c_det = c_final.detach()
        x_det = x_norm.detach()
        z_neg = self._build_negative_state(z_det, valid_mask, compute_dtype=x_det.dtype)

        r_pos = self.verifier.compute_residual_from_raw(z_det, c_det, x_det)
        r_neg = self.verifier.compute_residual_from_raw(z_neg, c_det, x_det)
        _, e_pos = _smooth_rms_and_energy(r_pos)
        _, e_neg = _smooth_rms_and_energy(r_neg)

        log_e_pos = torch.log1p(e_pos)
        log_e_neg = torch.log1p(e_neg)
        hinge = F.relu(self.contrast_margin - (log_e_neg - log_e_pos))
        l_contrast = ((log_e_pos + hinge) * valid_f).sum() / n_valid

        # 3. Scale-invariant dual stability regularizer
        if self.use_dual and self.dual_reg_weight > 0.0:
            l_dual = ((lam_final.float().pow(2).mean(dim=-1)) * valid_f).sum() / n_valid
        else:
            l_dual = energies.new_zeros(())

        aux_loss = (
            self.lyap_weight * l_lyap
            + self.contrast_weight * l_contrast
            + self.dual_reg_weight * l_dual
        )
        aux_metrics = {
            "loss_lyap": float(l_lyap.detach().item()),
            "loss_contrast": float(l_contrast.detach().item()),
            "loss_dual": float(l_dual.detach().item()),
            "mean_pos_energy_cal": float(((e_pos.detach() * valid_f).sum() / n_valid).item()),
            "mean_neg_energy": float(((e_neg.detach() * valid_f).sum() / n_valid).item()),
        }
        return aux_loss, aux_metrics

    def _build_halt_probs(
        self,
        energies: torch.Tensor,
        halted_at_step: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Strictly token-local halting probability distribution `[B, L, T_exec]`."""
        t_exec, bsz, seq_len = energies.shape
        device = energies.device
        eps_thr = self.adaptive_halt_eps if self.adaptive_halt_eps is not None else self.halt_eps_ref
        log_thr = math.log1p(max(eps_thr, 1e-8))

        rem = torch.ones((bsz, seq_len), device=device, dtype=torch.float32)
        probs: List[torch.Tensor] = []
        for t in range(t_exec):
            if t == t_exec - 1:
                p_t = rem
            else:
                h_t = torch.sigmoid((log_thr - torch.log1p(energies[t].detach())) / 0.25)
                if halted_at_step is not None:
                    if t + 1 < self.min_halt_steps:
                        h_t = torch.zeros_like(h_t)
                    else:
                        h_t = torch.where(halted_at_step == t, torch.ones_like(h_t), h_t)
                p_t = rem * h_t
                rem = (rem - p_t).clamp_min(0.0)
            probs.append(p_t)
        return torch.stack(probs, dim=-1)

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

        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if attention_mask is not None:
            valid_mask = attention_mask.to(device=device, dtype=torch.bool)
        else:
            valid_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
        valid_f = valid_mask.float()
        n_valid = valid_f.sum().clamp_min(1.0)

        # 1. Prelude & Full-Width Frozen Anchor (K_x, V_x)
        x = self.emb_drop(self.tok_emb(input_ids))
        for blk in self.prelude:
            x = blk(x, is_causal=self.config.is_causal, attention_mask=attention_mask)
        x_norm = self.prelude_norm(x)

        k_anchor, v_anchor = self.anchor_kv(x_norm).chunk(2, dim=-1)  # each [B, L, d]

        # 2. Primal-Dual State Initialization (fp32 state accumulation for bf16 stability)
        z = self.init_z_norm(self.init_z(x_norm)).float()
        z_bar = z
        lam = torch.zeros((bsz, seq_len, self.d_r), device=device, dtype=torch.float32)

        latents: Optional[List[torch.Tensor]] = [z.to(x_norm.dtype)] if return_latents else None
        extra_flops_b1 = 0.0
        dense_step_sdpa_flops_b1 = 4.0 * float(seq_len) * float(seq_len) * float(self.config.d_model)

        no_grad_steps = 0
        halted_at_step: Optional[torch.Tensor] = None
        c_final: Optional[torch.Tensor] = None

        # 3. Primal-Dual Recurrence
        use_adaptive_eval = (not self.training) and (self.adaptive_halt_eps is not None)

        if use_adaptive_eval:
            active = valid_mask.clone()
            steps_tok = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
            halted_at_step = torch.full((bsz, seq_len), T - 1, device=device, dtype=torch.long)
            last_energy = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
            energy_list: List[torch.Tensor] = []

            k_cache: Optional[torch.Tensor] = None
            v_cache: Optional[torch.Tensor] = None
            need_kv_cache = self.active_set_skip

            for t in range(T):
                if t > 0 and not (active & valid_mask).any():
                    break

                active_frac = float(active.float().mean().item())
                use_sparse_now = (
                    self.active_set_skip
                    and (k_cache is not None)
                    and (v_cache is not None)
                    and (active_frac < 0.85)
                    and bool(active.any().item())
                )

                if not use_sparse_now:
                    z_upd, z_bar_upd, lam_upd, c_upd, e_upd, k_kv, v_kv = self._dense_step_with_context(
                        z,
                        z_bar,
                        lam,
                        x_norm,
                        k_anchor,
                        v_anchor,
                        attention_mask,
                        return_kv=need_kv_cache,
                    )
                    if need_kv_cache and k_kv is not None and v_kv is not None:
                        k_cache, v_cache = k_kv, v_kv

                    act_u = active.unsqueeze(-1)
                    z = torch.where(act_u, z_upd, z)
                    z_bar = torch.where(act_u, z_bar_upd, z_bar)
                    lam = torch.where(act_u, lam_upd, lam)
                    e_cur = torch.where(active, e_upd, last_energy)
                    c_final = c_upd
                    extra_flops_b1 += dense_step_sdpa_flops_b1
                else:
                    assert k_cache is not None and v_cache is not None
                    b_idx, pos_idx = active.nonzero(as_tuple=True)
                    z_act = z[b_idx, pos_idx]
                    z_bar_act = z_bar[b_idx, pos_idx].to(x_norm.dtype)
                    lam_act = lam[b_idx, pos_idx]
                    x_act = x_norm[b_idx, pos_idx]
                    ka_act = k_anchor[b_idx, pos_idx]
                    va_act = v_anchor[b_idx, pos_idx]

                    (
                        r_act,
                        c_act,
                        z_bar_norm_act,
                        c_norm_act,
                        k_cache,
                        v_cache,
                        sdpa_fl,
                    ) = self.verifier.forward_active(
                        z_bar_act,
                        ka_act,
                        va_act,
                        x_act,
                        active_mask=active,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        is_causal=self.config.is_causal,
                        attention_mask=attention_mask,
                    )
                    z_upd_act, z_bar_upd_act, lam_upd_act, e_upd_act = self.primal_dual(
                        z=z_act,
                        lam=lam_act,
                        r=r_act,
                        c=c_act,
                        z_bar_norm=z_bar_norm_act,
                        c_norm=c_norm_act,
                        x_norm=x_act,
                    )
                    z = z.clone()
                    z_bar = z_bar.clone()
                    lam = lam.clone()
                    e_cur = last_energy.clone()
                    z[b_idx, pos_idx] = z_upd_act
                    z_bar[b_idx, pos_idx] = z_bar_upd_act
                    lam[b_idx, pos_idx] = lam_upd_act
                    e_cur[b_idx, pos_idx] = e_upd_act
                    extra_flops_b1 += sdpa_fl

                last_energy = e_cur
                energy_list.append(e_cur)
                if latents is not None:
                    latents.append(z.to(x_norm.dtype))

                steps_tok = steps_tok + active.float()
                if (t + 1) >= self.min_halt_steps:
                    newly_halted = active & (e_cur < self.adaptive_halt_eps)
                    halted_at_step = torch.where(
                        newly_halted,
                        torch.full_like(halted_at_step, t),
                        halted_at_step,
                    )
                    active = active & (~newly_halted)
                    # Immediately refresh cached KV strictly at newly halted tokens from
                    # their final post-update frozen z_bar (eliminates stale KV & causal leak!)
                    if (
                        need_kv_cache
                        and (k_cache is not None)
                        and (v_cache is not None)
                        and (t + 1 < T)
                        and bool(newly_halted.any().item())
                        and bool((active & valid_mask).any().item())
                    ):
                        b_nh, pos_nh = newly_halted.nonzero(as_tuple=True)
                        k_cache, v_cache = self.verifier.refresh_kv_subset(
                            z_bar[b_nh, pos_nh].to(x_norm.dtype),
                            k_anchor[b_nh, pos_nh],
                            v_anchor[b_nh, pos_nh],
                            sub_mask=newly_halted,
                            k_cache=k_cache,
                            v_cache=v_cache,
                        )

            energies = torch.stack(energy_list, dim=0)
            t_exec = energies.shape[0]
            halted_at_step = halted_at_step.clamp(max=t_exec - 1)
        else:
            is_grad_train = self.training and torch.is_grad_enabled()
            if is_grad_train and self.max_bptt_steps > 0 and T > self.max_bptt_steps:
                no_grad_steps = max(0, T - self.phantom_tail_steps)

            energy_chunks: List[torch.Tensor] = []

            if no_grad_steps > 0:
                x_det = x_norm.detach()
                ka_det = k_anchor.detach()
                va_det = v_anchor.detach()
                with torch.no_grad():
                    for _ in range(no_grad_steps):
                        z, z_bar, lam, c_final, energy, _, _ = self._dense_step_with_context(
                            z, z_bar, lam, x_det, ka_det, va_det, attention_mask, return_kv=False
                        )
                        energy_chunks.append(energy.unsqueeze(0))
                        if latents is not None:
                            latents.append(z.to(x_norm.dtype))
                z = z.detach()
                z_bar = z_bar.detach()
                lam = lam.detach()

            rem_steps = T - no_grad_steps
            do_ckpt = is_grad_train and self.use_checkpoint and (rem_steps > 1)

            if do_ckpt:
                step_idx = 0
                while step_idx < rem_steps:
                    seg_len = min(self.checkpoint_every, rem_steps - step_idx)
                    if return_latents:
                        def _seg_fn_lat(
                            z_in: torch.Tensor,
                            zb_in: torch.Tensor,
                            lam_in: torch.Tensor,
                            xn_in: torch.Tensor,
                            ka_in: torch.Tensor,
                            va_in: torch.Tensor,
                            _sl: int = seg_len,
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                            z_o, zb_o, l_o, c_o, e_o, zt_o = self._run_segment(
                                z_in, zb_in, lam_in, xn_in, ka_in, va_in, _sl, attention_mask, True
                            )
                            assert zt_o is not None
                            return z_o, zb_o, l_o, c_o, e_o, zt_o

                        z, z_bar, lam, c_final, seg_e, seg_z = grad_checkpoint(
                            _seg_fn_lat,
                            z,
                            z_bar,
                            lam,
                            x_norm,
                            k_anchor,
                            v_anchor,
                            use_reentrant=False,
                        )
                        assert latents is not None
                        for k_i in range(seg_len):
                            latents.append(seg_z[k_i].to(x_norm.dtype))
                    else:
                        def _seg_fn(
                            z_in: torch.Tensor,
                            zb_in: torch.Tensor,
                            lam_in: torch.Tensor,
                            xn_in: torch.Tensor,
                            ka_in: torch.Tensor,
                            va_in: torch.Tensor,
                            _sl: int = seg_len,
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                            z_o, zb_o, l_o, c_o, e_o, _ = self._run_segment(
                                z_in, zb_in, lam_in, xn_in, ka_in, va_in, _sl, attention_mask, False
                            )
                            return z_o, zb_o, l_o, c_o, e_o

                        z, z_bar, lam, c_final, seg_e = grad_checkpoint(
                            _seg_fn,
                            z,
                            z_bar,
                            lam,
                            x_norm,
                            k_anchor,
                            v_anchor,
                            use_reentrant=False,
                        )
                    energy_chunks.append(seg_e)
                    step_idx += seg_len
            else:
                for _ in range(rem_steps):
                    z, z_bar, lam, c_final, energy, _, _ = self._dense_step_with_context(
                        z, z_bar, lam, x_norm, k_anchor, v_anchor, attention_mask, return_kv=False
                    )
                    energy_chunks.append(energy.unsqueeze(0))
                    if latents is not None:
                        latents.append(z.to(x_norm.dtype))

            energies = torch.cat(energy_chunks, dim=0)
            t_exec = T
            steps_tok = torch.full((bsz, seq_len), float(T), device=device, dtype=torch.float32)
            extra_flops_b1 = float(T) * dense_step_sdpa_flops_b1

        # 4. Coda & Logit Readout
        logits = self.readout_from_latent(z, attention_mask=attention_mask)

        # 5. Detached-Calibrated Self-Supervised Verifier Shaping (training-only, zero backbone choke!)
        aux_loss: Optional[torch.Tensor] = None
        aux_metrics: Dict[str, float] = {}
        if self.training and self.use_contrast_lyap and c_final is not None:
            aux_loss, aux_metrics = self._compute_aux_loss(
                energies=energies,
                z_final=z,
                c_final=c_final,
                x_norm=x_norm,
                lam_final=lam,
                valid_mask=valid_mask,
            )

        # 6. Halting distribution, padding-invariant steps_used, and energy trajectory metrics
        halt_probs = self._build_halt_probs(energies, halted_at_step)
        if attention_mask is not None and not valid_mask.all():
            ex_mean = (steps_tok * valid_f).sum(dim=-1, keepdim=True) / valid_f.sum(
                dim=-1, keepdim=True
            ).clamp_min(1.0)
            steps_used = torch.where(valid_mask, steps_tok, ex_mean)
        else:
            steps_used = steps_tok

        avg_steps = float(((steps_tok * valid_f).sum() / n_valid).item())
        energy_trace = [
            float(((energies[i].detach() * valid_f).sum() / n_valid).item())
            for i in range(t_exec)
        ]
        e0 = energy_trace[0] if energy_trace else 0.0
        ef = energy_trace[-1] if energy_trace else 0.0

        metrics: Dict[str, Any] = {
            "effective_depth": float(self.n_prelude_layers + avg_steps + self.n_coda_layers),
            "steps_executed": float(t_exec),
            "avg_steps": avg_steps,
            "extra_flops_b1": float(extra_flops_b1),
            "energy_trace": energy_trace,
            "initial_energy": e0,
            "final_energy": ef,
            "energy_ratio": float(ef / max(e0, 1e-8)),
            "no_grad_steps": float(no_grad_steps),
            "bptt_steps": float(t_exec - no_grad_steps),
        }
        metrics.update(aux_metrics)

        return ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=steps_used,
            halt_probs=halt_probs,
            latents=latents,
            metrics=metrics,
        )
