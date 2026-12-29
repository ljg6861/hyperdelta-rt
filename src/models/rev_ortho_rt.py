"""Track A Gen-2: RevOrtho-RT v2 (Spherical-Gated Orthogonal Multi-Stream Recurrent Transformer).

Faithful implementation of Section 8.2 of `docs/THEORY_AND_DESIGN.md` (solving Round 1's
19x radial norm inflation / 1/t angular freeze AND cutting Gram-Schmidt kernel overhead):
- Prelude (1 TransformerBlock) + unit-RMS symplectic stream init `(U^(0), V^(0))`
  + precomputed frozen anchor `(K_x, V_x)` and `x_inj`.
- Fused O(d) full-rank Block-SO(2) orthogonal rotations (`BlockSO2Rotation`, acting across
  all `d/2` 2D planes simultaneously with eigenvalues `e^{±i theta_k}` spanning `-1` for S_5,
  `kappa_2(Q) = 1.0`, exact inverse `BlockRot(u, -theta)`, ZERO Gram-Schmidt overhead).
- Default `coupling_mode="spherical_gated"` (Section 8.2):
      U^(t+1) = gamma_1 * BlockRot(U^(t), theta_1) + sqrt(1 - gamma_1^2 + eps) * RMSNorm(F_attn(V^(t), x))
      V^(t+1) = gamma_2 * BlockRot(V^(t), theta_2) + sqrt(1 - gamma_2^2 + eps) * RMSNorm(G_mlp(U^(t+1), x))
  with `gamma in [gamma_min=0.70, 1.0]` keeping `||U^(t)|| ~ sqrt(d)` bounded (~1.1-1.3x at T=64)
  and preserving constant O(1) angular step authority through T=64+, trained with exact `K_c=4`
  segment gradient checkpointing (`0.0` bf16 grad err, <= 400 MB VRAM at T=24).
- Clean ablation `coupling_mode="pure_lie"`:
      U^(t+1) = BlockRot(P_orth @ BlockRot(U^(t), theta_a), theta_b)
  exact norm-preserving Lie-group flow (`||U^(t)|| == ||U^(0)||` identically for all T)
  with exact O(1)-memory algebraic reversible autograd (`ReversibleLieLoopFn`).
- Time-homogeneous (ZERO step embeddings), projective scale-invariant Coda readout,
  decoupled intrinsic kinetic-velocity halting (`kappa_i^(t)` strictly token-local, 100% causal)
  with multi-wave active-token skipping + frozen KV refresh, LogNormal-Poisson randomized
  training horizon, and Protocol Sec 4.3 iso-parameter ablation flags (`~3.21M` / `~12.85M`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.common import (
    BaseModel,
    ModelConfig,
    ModelOutput,
    MultiHeadAttention,
    SwiGLU,
    TransformerBlock,
    apply_rotary_pos_emb,
    build_sdpa_mask,
    init_transformer_weights,
)


def _get_autocast_state(device_type: str) -> Tuple[bool, torch.dtype]:
    """Query active AMP autocast state safely for both CUDA and CPU."""
    try:
        enabled = bool(torch.is_autocast_enabled(device_type))
    except TypeError:
        enabled = bool(torch.is_autocast_enabled()) if device_type == "cuda" else False
    if not enabled:
        return False, torch.float32
    return True, torch.get_autocast_dtype(device_type)


class FastRMSNorm(nn.Module):
    """Fused RMSNorm via PyTorch 2.x native `F.rms_norm` (exact fp32 variance & weight scale)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        target_dtype = x.dtype if out_dtype is None else out_dtype
        y = F.rms_norm(x.float(), (self.dim,), self.weight.float(), self.eps)
        return y if target_dtype == torch.float32 else y.to(target_dtype)


def _rotate_half_single(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to a single [B, H, L, head_dim] tensor."""
    return (x * cos) + (_rotate_half_single(x) * sin)


def block_rot_fp32(u: torch.Tensor, theta: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Fused O(d) full-rank Block-SO(2) rotation across all d/2 2D coordinate pairs in fp32.

    Args:
        u: [..., d] tensor (even d).
        theta: [..., d//2] fp32 angles in (-pi, pi).
        inverse: If True, applies exact orthogonal inverse `block_rot_fp32(u, -theta)`.
    """
    u_pairs = u.float().unflatten(-1, (-1, 2))
    u_even = u_pairs[..., 0]
    u_odd = u_pairs[..., 1]
    c = torch.cos(theta)
    s = torch.sin(theta)
    if inverse:
        s = -s
    out_even = c * u_even - s * u_odd
    out_odd = s * u_even + c * u_odd
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def _apply_2d_plane_rotation(
    u_h: torch.Tensor,
    e1: torch.Tensor,
    e2: torch.Tensor,
    phi: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact 2D plane rotation helper (retained for audit/diagnostic compatibility)."""
    a = (e1 * u_h).sum(dim=-1, keepdim=True)
    b = (e2 * u_h).sum(dim=-1, keepdim=True)
    cos_m1 = (torch.cos(phi) - 1.0).unsqueeze(-1)
    sin_p = torch.sin(phi).unsqueeze(-1)
    if inverse:
        sin_p = -sin_p
    c1 = cos_m1 * a - sin_p * b
    c2 = cos_m1 * b + sin_p * a
    return torch.addcmul(torch.addcmul(u_h, c1, e1), c2, e2)


class BlockSO2Rotation(nn.Module):
    """Data-dependent full-rank Block-SO(2) orthogonal operator Q(c; theta) in SO(d) subset O(d).

    Rotates every adjacent pair (2k, 2k+1) simultaneously by data-dependent angles
    `theta_k = pi * tanh(W_theta RMSNorm(c))_k in (-pi, pi)`.
    - Condition number `kappa_2(Q) = 1.000000` identically.
    - Full-rank negative/complex spectrum `e^{±i theta_k}` reaching `-1` across all d dims (S_5).
    - Exact O(d) algebraic inverse `Q(c; -theta)`, zero Gram-Schmidt overhead.
    """

    def __init__(self, d_model: int, n_heads: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"BlockSO2Rotation requires even d_model, got {d_model}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_pairs = d_model // 2

        self.norm = FastRMSNorm(d_model, eps=norm_eps)
        self.theta_proj = nn.Linear(d_model, self.n_pairs, bias=True)
        # Compatibility alias for tests/diagnostics inspecting angle projection weights
        self.phi_proj = self.theta_proj
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Near-zero initial angles so Q ≈ I at init while maintaining non-zero step-1 grads
        nn.init.normal_(self.theta_proj.weight, mean=0.0, std=0.01 / math.sqrt(self.d_model))
        nn.init.zeros_(self.theta_proj.bias)

    def compute_theta(self, c: torch.Tensor) -> torch.Tensor:
        """Compute full-rank per-pair rotation angles theta [..., d//2] in fp32."""
        cn = self.norm(c)
        raw = self.theta_proj(cn).float()
        with torch.amp.autocast(device_type=c.device.type, enabled=False):
            return math.pi * torch.tanh(raw)

    def compute_plane(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return first coordinate-plane basis (e_0, e_1, theta_0) per head (audit helper)."""
        theta = self.compute_theta(c)
        lead = c.shape[:-1]
        e1 = torch.zeros((*lead, self.n_heads, self.head_dim), device=c.device, dtype=torch.float32)
        e2 = torch.zeros((*lead, self.n_heads, self.head_dim), device=c.device, dtype=torch.float32)
        e1[..., 0] = 1.0
        e2[..., 1] = 1.0
        phi_h = theta.view(*lead, self.n_heads, self.head_dim // 2)[..., 0]
        return e1, e2, phi_h

    def forward(
        self, c: torch.Tensor, u: torch.Tensor, inverse: bool = False
    ) -> torch.Tensor:
        """Apply exact fp32 Block-SO(2) rotation Q(c; ±theta) to u [..., d]."""
        theta = self.compute_theta(c)
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            return block_rot_fp32(u, theta, inverse=inverse)


class PureLieFlow(nn.Module):
    """Exact norm-preserving Lie-group orthogonal flow: BlockRot(theta_b) @ P_orth @ BlockRot(theta_a).

    Guarantees `||U^(t)||_2 == ||U^(0)||_2` identically for all T = 1..inf, full-sphere S^{d-1}
    1-step steering expressivity, exact O(d * d_h) inverse `BlockRot(-theta_a) @ P_orth^T @ BlockRot(-theta_b)`,
    and exact O(1)-memory algebraic reversible backpropagation (`coupling_mode="pure_lie"`).
    """

    def __init__(
        self, d_model: int, n_heads: int, norm_eps: float = 1e-6, seed_offset: int = 0
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError(f"PureLieFlow requires even head_dim, got d={d_model}, H={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_pairs = d_model // 2

        self.norm = FastRMSNorm(d_model, eps=norm_eps)
        self.theta_ab_proj = nn.Linear(d_model, d_model, bias=True)
        self.phi_proj = self.theta_ab_proj

        # Fixed deterministic per-head orthogonal mixer P_orth in SO(d_h) via QR
        gen = torch.Generator(device="cpu")
        gen.manual_seed(202601 + seed_offset)
        mats = []
        for _ in range(n_heads):
            q, r = torch.linalg.qr(torch.randn(self.head_dim, self.head_dim, generator=gen))
            d_sign = torch.sign(torch.diag(r))
            d_sign[d_sign == 0] = 1.0
            q = q * d_sign.unsqueeze(0)
            if torch.linalg.det(q) < 0:
                q[:, 0] = -q[:, 0]
            mats.append(q)
        self.register_buffer("p_orth", torch.stack(mats, dim=0).contiguous(), persistent=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.theta_ab_proj.weight, mean=0.0, std=0.02 / math.sqrt(self.d_model))
        nn.init.zeros_(self.theta_ab_proj.bias)

    def compute_angles(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cn = self.norm(c)
        raw = self.theta_ab_proj(cn).float()
        with torch.amp.autocast(device_type=c.device.type, enabled=False):
            th_a, th_b = (math.pi * torch.tanh(raw)).chunk(2, dim=-1)
            return th_a, th_b

    def apply_with_angles(
        self, u: torch.Tensor, th_a: torch.Tensor, th_b: torch.Tensor, inverse: bool = False
    ) -> torch.Tensor:
        lead = u.shape[:-1]
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            p = self.p_orth.float()
            if not inverse:
                z = block_rot_fp32(u.float(), th_a, inverse=False)
                z_h = z.view(*lead, self.n_heads, self.head_dim)
                z_mix = torch.einsum("...hi,hij->...hj", z_h, p).reshape(*lead, self.d_model)
                return block_rot_fp32(z_mix, th_b, inverse=False)
            else:
                z = block_rot_fp32(u.float(), th_b, inverse=True)
                z_h = z.view(*lead, self.n_heads, self.head_dim)
                z_unmix = torch.einsum("...hj,hij->...hi", z_h, p).reshape(*lead, self.d_model)
                return block_rot_fp32(z_unmix, th_a, inverse=True)

    def compute_plane(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        th_a, _ = self.compute_angles(c)
        lead = c.shape[:-1]
        e1 = torch.zeros((*lead, self.n_heads, self.head_dim), device=c.device, dtype=torch.float32)
        e2 = torch.zeros((*lead, self.n_heads, self.head_dim), device=c.device, dtype=torch.float32)
        e1[..., 0] = 1.0
        e2[..., 1] = 1.0
        phi_h = th_a.view(*lead, self.n_heads, self.head_dim // 2)[..., 0]
        return e1, e2, phi_h

    def forward(
        self, c: torch.Tensor, u: torch.Tensor, inverse: bool = False
    ) -> torch.Tensor:
        th_a, th_b = self.compute_angles(c)
        return self.apply_with_angles(u, th_a, th_b, inverse=inverse)


# Backward-compatible export name
OrthoPlaneRotation = BlockSO2Rotation


class AnchorMultiHeadAttention(MultiHeadAttention):
    """MultiHeadAttention subclass supporting frozen Prelude anchor (K_x, V_x) injection.

    Subclasses `src.common.MultiHeadAttention` so `src/metrics.py:estimate_flops`
    automatically hooks SDPA FLOPs identically to standard Transformer baselines.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
        use_anchor_kv: bool = True,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
        )
        if self.qk_norm:
            self.q_norm = FastRMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = FastRMSNorm(self.head_dim, eps=norm_eps)
        self.use_anchor_kv = bool(use_anchor_kv)
        if self.use_anchor_kv:
            self.lambda_k = nn.Parameter(torch.ones(1, self.n_kv_heads, 1, 1))
            self.lambda_v = nn.Parameter(torch.ones(1, self.n_kv_heads, 1, 1))
        else:
            self.register_parameter("lambda_k", None)
            self.register_parameter("lambda_v", None)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        k_anchor: Optional[torch.Tensor] = None,
        v_anchor: Optional[torch.Tensor] = None,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sdpa_mask_and_causal: Optional[Tuple[Optional[torch.Tensor], bool]] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm and self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope_cos_sin is not None and rope_cos_sin[0].dtype == q.dtype:
            cos, sin = rope_cos_sin
        else:
            cos, sin = self.rope(seq_len, device=x.device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.use_anchor_kv and k_anchor is not None and v_anchor is not None:
            ka = k_anchor if k_anchor.dtype == k.dtype else k_anchor.to(k.dtype)
            va = v_anchor if v_anchor.dtype == v.dtype else v_anchor.to(v.dtype)
            k = k + self.lambda_k.to(k.dtype) * ka
            v = v + self.lambda_v.to(v.dtype) * va

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if sdpa_mask_and_causal is not None:
            sdpa_mask, causal_flag = sdpa_mask_and_causal
        else:
            sdpa_mask, causal_flag = build_sdpa_mask(seq_len, is_causal, attention_mask, x.device)
        drop_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p, is_causal=causal_flag
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.resid_drop(self.o_proj(out))

    def compute_kv_cache(
        self,
        x: torch.Tensor,
        k_anchor: Optional[torch.Tensor] = None,
        v_anchor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm and self.k_norm is not None:
            k = self.k_norm(k)
        cos, sin = self.rope(seq_len, device=x.device, dtype=k.dtype)
        k = _apply_rope_single(k, cos, sin)
        if self.use_anchor_kv and k_anchor is not None and v_anchor is not None:
            k = k + self.lambda_k.to(k.dtype) * k_anchor.to(k.dtype)
            v = v + self.lambda_v.to(v.dtype) * v_anchor.to(v.dtype)
        return k, v

    def forward_active_subset_b1(
        self,
        x_act: torch.Tensor,
        active_idx: torch.Tensor,
        seq_len: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        k_anchor: Optional[torch.Tensor] = None,
        v_anchor: Optional[torch.Tensor] = None,
        kv_already_fresh: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_act = int(active_idx.numel())
        q_act = self.q_proj(x_act).view(1, l_act, self.n_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm and self.q_norm is not None:
            q_act = self.q_norm(q_act)

        cos_full, sin_full = self.rope(seq_len, device=x_act.device, dtype=q_act.dtype)
        cos_act = cos_full[:, :, active_idx, :]
        sin_act = sin_full[:, :, active_idx, :]
        q_act = _apply_rope_single(q_act, cos_act, sin_act)

        if kv_already_fresh:
            k_new, v_new = k_cache, v_cache
        else:
            k_act = self.k_proj(x_act).view(1, l_act, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_act = self.v_proj(x_act).view(1, l_act, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.qk_norm and self.k_norm is not None:
                k_act = self.k_norm(k_act)
            k_act = _apply_rope_single(k_act, cos_act, sin_act)
            if self.use_anchor_kv and k_anchor is not None and v_anchor is not None:
                k_act = k_act + self.lambda_k.to(k_act.dtype) * k_anchor[:, :, active_idx, :].to(k_act.dtype)
                v_act = v_act + self.lambda_v.to(v_act.dtype) * v_anchor[:, :, active_idx, :].to(v_act.dtype)
            k_new = k_cache.clone()
            v_new = v_cache.clone()
            k_new[:, :, active_idx, :] = k_act.to(k_new.dtype)
            v_new[:, :, active_idx, :] = v_act.to(v_new.dtype)

        k_full = k_new.to(q_act.dtype)
        v_full = v_new.to(q_act.dtype)
        if self.n_rep > 1:
            k_full = k_full.repeat_interleave(self.n_rep, dim=1)
            v_full = v_full.repeat_interleave(self.n_rep, dim=1)

        key_pos = torch.arange(seq_len, device=x_act.device)
        if is_causal:
            allow = key_pos[None, :] <= active_idx[:, None]
        else:
            allow = torch.ones((l_act, seq_len), device=x_act.device, dtype=torch.bool)
        if attention_mask is not None:
            key_valid = attention_mask[0].to(device=x_act.device, dtype=torch.bool)
            allow = allow & key_valid[None, :]
            self_diag = key_pos[None, :] == active_idx[:, None]
            allow = allow | self_diag
        sdpa_mask = allow[None, None, :, :]

        out_act = F.scaled_dot_product_attention(
            q_act, k_full, v_full, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False
        )
        out_act = out_act.transpose(1, 2).contiguous().view(1, l_act, self.d_model)
        return self.resid_drop(self.o_proj(out_act)), k_new, v_new

    def refresh_kv_cache_subset_b1(
        self,
        x_sub: torch.Tensor,
        sub_idx: torch.Tensor,
        seq_len: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_anchor: Optional[torch.Tensor] = None,
        v_anchor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        l_sub = int(sub_idx.numel())
        k_sub = self.k_proj(x_sub).view(1, l_sub, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_sub = self.v_proj(x_sub).view(1, l_sub, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm and self.k_norm is not None:
            k_sub = self.k_norm(k_sub)
        cos_full, sin_full = self.rope(seq_len, device=x_sub.device, dtype=k_sub.dtype)
        k_sub = _apply_rope_single(k_sub, cos_full[:, :, sub_idx, :], sin_full[:, :, sub_idx, :])
        if self.use_anchor_kv and k_anchor is not None and v_anchor is not None:
            k_sub = k_sub + self.lambda_k.to(k_sub.dtype) * k_anchor[:, :, sub_idx, :].to(k_sub.dtype)
            v_sub = v_sub + self.lambda_v.to(v_sub.dtype) * v_anchor[:, :, sub_idx, :].to(v_sub.dtype)
        k_new = k_cache.clone()
        v_new = v_cache.clone()
        k_new[:, :, sub_idx, :] = k_sub.to(k_new.dtype)
        v_new[:, :, sub_idx, :] = v_sub.to(v_new.dtype)
        return k_new, v_new


class RevOrthoCore(nn.Module):
    """Time-homogeneous coupled orthogonal recurrent core (ZERO step embeddings).

    Supports:
    - `coupling_mode="spherical_gated"` (Gen-2 default, Section 8.2):
        `U' = gamma_1 * BlockRot(U, theta_1) + sqrt(1 - gamma_1^2 + eps) * RMSNorm(F_attn(V, x))`
        `V' = gamma_2 * BlockRot(V, theta_2) + sqrt(1 - gamma_2^2 + eps) * RMSNorm(G_mlp(U', x))`
    - `coupling_mode="pure_lie"` (Norm-preserving Lie-group ablation, Section 8.2):
        `U' = PureLieFlow(RMSNorm(F_attn(V, x)))(U)`  (`||U'|| == ||U||` identically!)
        `V' = PureLieFlow(RMSNorm(G_mlp(U', x)))(V)`  (`||V'|| == ||V||` identically!)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
        qk_norm: bool = True,
        use_ortho: bool = True,
        use_anchor_kv: bool = True,
        coupling_mode: str = "spherical_gated",
        gamma_min: float = 0.70,
    ) -> None:
        super().__init__()
        if coupling_mode not in ("spherical_gated", "pure_lie"):
            raise ValueError(f"Unknown coupling_mode='{coupling_mode}'; expected 'spherical_gated' or 'pure_lie'")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.dropout_p = float(dropout)
        self.use_ortho = bool(use_ortho)
        self.use_anchor_kv = bool(use_anchor_kv)
        self.coupling_mode = coupling_mode
        self.gamma_min = float(gamma_min)

        # Half-step 1 (F_attn: updates U conditioned on V and frozen anchor K_x, V_x)
        self.norm_v = FastRMSNorm(d_model, eps=norm_eps)
        self.attn_F = AnchorMultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
            use_anchor_kv=use_anchor_kv,
        )
        self.norm_f_out = FastRMSNorm(d_model, eps=norm_eps)

        # Half-step 2 (G_mlp: updates V conditioned on U^(t+1) and precomputed x_inj)
        self.norm_u = FastRMSNorm(d_model, eps=norm_eps)
        self.inj_x = nn.Linear(d_model, d_model, bias=False)
        self.ffn_G = SwiGLU(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.norm_g_out = FastRMSNorm(d_model, eps=norm_eps)

        if self.coupling_mode == "spherical_gated":
            self.gate1 = nn.Linear(d_model, d_model, bias=True)
            self.gate2 = nn.Linear(d_model, d_model, bias=True)
            self.ortho_Q1: Optional[nn.Module] = (
                BlockSO2Rotation(d_model, n_heads, norm_eps=norm_eps) if self.use_ortho else None
            )
            self.ortho_Q2: Optional[nn.Module] = (
                BlockSO2Rotation(d_model, n_heads, norm_eps=norm_eps) if self.use_ortho else None
            )
        else:
            # Pure Lie-group flow: multiplicative orthogonal update driven by F_attn / G_mlp
            self.gate1 = None
            self.gate2 = None
            self.ortho_Q1 = PureLieFlow(d_model, n_heads, norm_eps=norm_eps, seed_offset=1)
            self.ortho_Q2 = PureLieFlow(d_model, n_heads, norm_eps=norm_eps, seed_offset=2)

    @property
    def has_stochastic_ops(self) -> bool:
        return self.training and self.dropout_p > 0.0

    def f_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for m in (self.norm_v, self.attn_F, self.norm_f_out, self.gate1, self.ortho_Q1):
            if m is not None:
                params.extend(m.parameters())
        return params

    def g_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for m in (self.norm_u, self.ffn_G, self.norm_g_out, self.gate2, self.ortho_Q2):
            if m is not None:
                params.extend(m.parameters())
        return params

    def _spherical_mix(
        self,
        stream: torch.Tensor,
        update_hat: torch.Tensor,
        gamma: torch.Tensor,
        theta: Optional[torch.Tensor],
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=stream.device.type, enabled=False):
            s_rot = block_rot_fp32(stream, theta, inverse=False) if theta is not None else stream.float()
            s_coeff = torch.sqrt((1.0 - gamma * gamma) + 1e-6)
            mixed = gamma * s_rot + s_coeff * update_hat
            # Exact projection onto sphere of radius sqrt(d): eliminates correlated fixed-point
            # radial inflation sqrt((1+gamma)/(1-gamma)) while preserving exact norm=sqrt(d) forever!
            return F.rms_norm(mixed, (self.d_model,), eps=1e-6)

    def compute_f_lie_angles(
        self,
        v: torch.Tensor,
        k_anchor: Optional[torch.Tensor],
        v_anchor: Optional[torch.Tensor],
        is_causal: bool,
        attention_mask: Optional[torch.Tensor],
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sdpa_mask_and_causal: Optional[Tuple[Optional[torch.Tensor], bool]] = None,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(self.ortho_Q1, PureLieFlow)
        v_hat = self.norm_v(v, out_dtype=amp_dtype)
        f_attn = self.attn_F(
            v_hat,
            is_causal=is_causal,
            attention_mask=attention_mask,
            k_anchor=k_anchor,
            v_anchor=v_anchor,
            rope_cos_sin=rope_cos_sin,
            sdpa_mask_and_causal=sdpa_mask_and_causal,
        )
        f_norm = self.norm_f_out(f_attn, out_dtype=amp_dtype)
        return self.ortho_Q1.compute_angles(f_norm)

    def compute_g_lie_angles(
        self,
        u_next: torch.Tensor,
        x_inj: torch.Tensor,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(self.ortho_Q2, PureLieFlow)
        u_hat = self.norm_u(u_next, out_dtype=torch.float32)
        z_in = u_hat + x_inj
        z_in_amp = z_in if (amp_dtype is None or amp_dtype == torch.float32) else z_in.to(amp_dtype)
        g_raw = self.ffn_G(z_in_amp)
        g_norm = self.norm_g_out(g_raw, out_dtype=amp_dtype)
        return self.ortho_Q2.compute_angles(g_norm)

    def forward_half_F_from_attn(
        self,
        u: torch.Tensor,
        v_hat: torch.Tensor,
        f_attn: torch.Tensor,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Complete Half-step 1 (F) given precomputed `v_hat` and `f_attn` (reused in active skipping)."""
        if self.coupling_mode == "spherical_gated":
            assert self.gate1 is not None
            f_hat = self.norm_f_out(f_attn, out_dtype=torch.float32)
            g1_sig = torch.sigmoid(self.gate1(v_hat).float())
            gamma1 = self.gamma_min + (1.0 - self.gamma_min) * g1_sig
            theta1 = self.ortho_Q1.compute_theta(v_hat) if isinstance(self.ortho_Q1, BlockSO2Rotation) else None
            return self._spherical_mix(u, f_hat, gamma1, theta1)
        else:
            assert isinstance(self.ortho_Q1, PureLieFlow)
            f_norm = self.norm_f_out(f_attn, out_dtype=amp_dtype)
            th_a, th_b = self.ortho_Q1.compute_angles(f_norm)
            return self.ortho_Q1.apply_with_angles(u, th_a, th_b, inverse=False)

    def forward_half_G(
        self,
        u_next: torch.Tensor,
        v: torch.Tensor,
        x_inj: torch.Tensor,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Execute Half-step 2 (G_mlp) on arbitrary leading shape [..., d]."""
        u_hat = self.norm_u(u_next, out_dtype=torch.float32)
        z_in = u_hat + x_inj
        z_in_amp = z_in if (amp_dtype is None or amp_dtype == torch.float32) else z_in.to(amp_dtype)
        g_raw = self.ffn_G(z_in_amp)
        if self.coupling_mode == "spherical_gated":
            assert self.gate2 is not None
            g_hat = self.norm_g_out(g_raw, out_dtype=torch.float32)
            g2_sig = torch.sigmoid(self.gate2(z_in_amp).float())
            gamma2 = self.gamma_min + (1.0 - self.gamma_min) * g2_sig
            theta2 = self.ortho_Q2.compute_theta(z_in_amp) if isinstance(self.ortho_Q2, BlockSO2Rotation) else None
            return self._spherical_mix(v, g_hat, gamma2, theta2)
        else:
            assert isinstance(self.ortho_Q2, PureLieFlow)
            g_norm = self.norm_g_out(g_raw, out_dtype=amp_dtype)
            th_a, th_b = self.ortho_Q2.compute_angles(g_norm)
            return self.ortho_Q2.apply_with_angles(v, th_a, th_b, inverse=False)

    def forward_step(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        x_inj: torch.Tensor,
        k_anchor: Optional[torch.Tensor],
        v_anchor: Optional[torch.Tensor],
        is_causal: bool,
        attention_mask: Optional[torch.Tensor],
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sdpa_mask_and_causal: Optional[Tuple[Optional[torch.Tensor], bool]] = None,
        amp_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single coupled orthogonal step (U^(t), V^(t)) -> (U^(t+1), V^(t+1)) in fp32 state."""
        v_hat = self.norm_v(v, out_dtype=amp_dtype)
        f_attn = self.attn_F(
            v_hat,
            is_causal=is_causal,
            attention_mask=attention_mask,
            k_anchor=k_anchor,
            v_anchor=v_anchor,
            rope_cos_sin=rope_cos_sin,
            sdpa_mask_and_causal=sdpa_mask_and_causal,
        )
        u_next = self.forward_half_F_from_attn(u, v_hat, f_attn, amp_dtype=amp_dtype)
        v_next = self.forward_half_G(u_next, v, x_inj, amp_dtype=amp_dtype)
        return u_next, v_next


def _compute_kinetic_velocity(
    u_next: torch.Tensor,
    u_prev: torch.Tensor,
    v_next: torch.Tensor,
    v_prev: torch.Tensor,
    eps: float = 1e-6,
    u_prev_norm: Optional[torch.Tensor] = None,
    v_prev_norm: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly token-local normalized symplectic velocity kappa_i^(t) [..., ]."""
    du = torch.linalg.vector_norm(u_next - u_prev, dim=-1)
    un = (torch.linalg.vector_norm(u_prev, dim=-1) if u_prev_norm is None else u_prev_norm) + eps
    dv = torch.linalg.vector_norm(v_next - v_prev, dim=-1)
    vn = (torch.linalg.vector_norm(v_prev, dim=-1) if v_prev_norm is None else v_prev_norm) + eps
    return (du / un) + (dv / vn)


def _capture_rng(device: torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return cpu_state, cuda_state


def _restore_rng(device: torch.device, state: Tuple[torch.Tensor, Optional[torch.Tensor]]) -> None:
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if cuda_state is not None and device.type == "cuda":
        torch.cuda.set_rng_state(cuda_state, device)


class ReversibleLieLoopFn(torch.autograd.Function):
    """Exact O(1)-memory micro-checkpointed algebraic reversible autograd for `pure_lie` mode.

    Because `PureLieFlow` is strictly norm-preserving (`cond(Q) = 1.0`, `||U^(t)|| == ||U^(0)||`),
    its algebraic inverse incurs zero exponential noise amplification across `K_c = 8..16` steps,
    and triangular coupling independence requires only ONE forward recomputation per backward step.
    """

    @staticmethod
    def forward(
        ctx: Any,
        u0: torch.Tensor,
        v0: torch.Tensor,
        x_inj: torch.Tensor,
        k_anchor: Optional[torch.Tensor],
        v_anchor: Optional[torch.Tensor],
        core: RevOrthoCore,
        num_steps: int,
        checkpoint_every: int,
        is_causal: bool,
        attention_mask: Optional[torch.Tensor],
        n_f_params: int,
        diag_sink: Dict[str, Any],
        *loop_params: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert isinstance(core.ortho_Q1, PureLieFlow) and isinstance(core.ortho_Q2, PureLieFlow)
        device = u0.device
        device_type = device.type
        amp_enabled, amp_dtype = _get_autocast_state(device_type)
        step_amp_dtype = amp_dtype if amp_enabled else torch.float32

        u = u0.detach().float()
        v = v0.detach().float()
        x_inj_d = x_inj.detach().float()
        ka_d = k_anchor.detach() if k_anchor is not None else None
        va_d = v_anchor.detach() if v_anchor is not None else None

        seq_len = u.shape[1]
        rope_cos_sin = core.attn_F.rope(seq_len, device=device, dtype=step_amp_dtype)
        sdpa_mask_and_causal = build_sdpa_mask(seq_len, is_causal, attention_mask, device)

        anchors: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        save_rng = core.has_stochastic_ops
        f_rng_states: List[Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = []
        g_rng_states: List[Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = []
        kappas: List[torch.Tensor] = []
        collect_uv_pairs = bool(diag_sink.get("collect_uv_pairs", False))
        uv_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        u_prev, v_prev = u, v
        u_prev_norm = torch.linalg.vector_norm(u, dim=-1)
        v_prev_norm = torch.linalg.vector_norm(v, dim=-1)
        u_norm_max_t = u_prev_norm.mean() if collect_uv_pairs else None
        v_norm_max_t = v_prev_norm.mean() if collect_uv_pairs else None

        with torch.no_grad():
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                for t in range(num_steps):
                    if checkpoint_every > 0 and (t % checkpoint_every == 0):
                        anchors[t] = (u.clone(), v.clone())
                    u_prev, v_prev = u, v

                    f_rng_states.append(_capture_rng(device) if save_rng else None)
                    th1_a, th1_b = core.compute_f_lie_angles(
                        v, ka_d, va_d, is_causal, attention_mask, rope_cos_sin, sdpa_mask_and_causal, step_amp_dtype
                    )
                    u_next = core.ortho_Q1.apply_with_angles(u, th1_a, th1_b, inverse=False)

                    g_rng_states.append(_capture_rng(device) if save_rng else None)
                    th2_a, th2_b = core.compute_g_lie_angles(u_next, x_inj_d, step_amp_dtype)
                    v_next = core.ortho_Q2.apply_with_angles(v, th2_a, th2_b, inverse=False)

                    kappas.append(
                        _compute_kinetic_velocity(
                            u_next, u, v_next, v, u_prev_norm=u_prev_norm, v_prev_norm=v_prev_norm
                        )
                    )
                    u, v = u_next, v_next
                    if collect_uv_pairs:
                        u_prev_norm = torch.linalg.vector_norm(u, dim=-1)
                        v_prev_norm = torch.linalg.vector_norm(v, dim=-1)
                        u_norm_max_t = torch.maximum(u_norm_max_t, u_prev_norm.mean())
                        v_norm_max_t = torch.maximum(v_norm_max_t, v_prev_norm.mean())
                        uv_pairs.append((u.detach().clone(), v.detach().clone()))

        diag_sink["kappas"] = kappas
        if collect_uv_pairs:
            diag_sink["u_norm_max_t"] = u_norm_max_t
            diag_sink["v_norm_max_t"] = v_norm_max_t
            diag_sink["uv_pairs"] = uv_pairs

        ctx.core = core
        ctx.num_steps = num_steps
        ctx.is_causal = is_causal
        ctx.attention_mask = attention_mask
        ctx.rope_cos_sin = rope_cos_sin
        ctx.sdpa_mask_and_causal = sdpa_mask_and_causal
        ctx.n_f_params = n_f_params
        ctx.amp_enabled = amp_enabled
        ctx.amp_dtype = amp_dtype
        ctx.step_amp_dtype = step_amp_dtype
        ctx.device_type = device_type
        ctx.anchors = anchors
        ctx.save_rng = save_rng
        ctx.f_rng_states = f_rng_states
        ctx.g_rng_states = g_rng_states
        ctx.has_anchor = k_anchor is not None
        ctx.u0_dtype, ctx.v0_dtype, ctx.x_inj_dtype = u0.dtype, v0.dtype, x_inj.dtype
        ctx.ka_dtype = k_anchor.dtype if k_anchor is not None else None
        ctx.va_dtype = v_anchor.dtype if v_anchor is not None else None

        ctx.save_for_backward(
            x_inj_d,
            ka_d if ka_d is not None else torch.empty(0, device=device),
            va_d if va_d is not None else torch.empty(0, device=device),
            u.clone(),
            v.clone(),
            *loop_params,
        )
        return u, v, u_prev, v_prev

    @staticmethod
    def backward(
        ctx: Any,
        grad_u_T: torch.Tensor,
        grad_v_T: torch.Tensor,
        grad_u_prev: Optional[torch.Tensor],
        grad_v_prev: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], ...]:
        saved = ctx.saved_tensors
        x_inj_d, ka_saved, va_saved, u_cur, v_cur = saved[:5]
        loop_params = saved[5:]

        core: RevOrthoCore = ctx.core
        assert isinstance(core.ortho_Q1, PureLieFlow) and isinstance(core.ortho_Q2, PureLieFlow)
        num_steps: int = ctx.num_steps
        is_causal: bool = ctx.is_causal
        attention_mask: Optional[torch.Tensor] = ctx.attention_mask
        rope_cos_sin = ctx.rope_cos_sin
        sdpa_mask_and_causal = ctx.sdpa_mask_and_causal
        n_f: int = ctx.n_f_params
        f_params = list(loop_params[:n_f])
        g_params = list(loop_params[n_f:])
        has_anchor: bool = ctx.has_anchor
        ka_d = ka_saved if has_anchor else None
        va_d = va_saved if has_anchor else None

        device = u_cur.device
        device_type: str = ctx.device_type
        amp_enabled: bool = ctx.amp_enabled
        amp_dtype: torch.dtype = ctx.amp_dtype
        step_amp_dtype: torch.dtype = ctx.step_amp_dtype

        du = grad_u_T.float() if grad_u_T is not None else torch.zeros_like(u_cur)
        dv = grad_v_T.float() if grad_v_T is not None else torch.zeros_like(v_cur)
        du_prev_ext = grad_u_prev.float() if grad_u_prev is not None else None
        dv_prev_ext = grad_v_prev.float() if grad_v_prev is not None else None

        grad_x_inj = torch.zeros_like(x_inj_d, dtype=torch.float32)
        grad_ka = torch.zeros_like(ka_d, dtype=torch.float32) if has_anchor else None
        grad_va = torch.zeros_like(va_d, dtype=torch.float32) if has_anchor else None

        grad_f = [torch.zeros_like(p, dtype=torch.float32) if p.requires_grad else None for p in f_params]
        grad_g = [torch.zeros_like(p, dtype=torch.float32) if p.requires_grad else None for p in g_params]
        f_req_idx = [i for i, p in enumerate(f_params) if p.requires_grad]
        g_req_idx = [i for i, p in enumerate(g_params) if p.requires_grad]
        f_req_params = [f_params[i] for i in f_req_idx]
        g_req_params = [g_params[i] for i in g_req_idx]
        saved_rng_end = _capture_rng(device) if ctx.save_rng else None

        try:
            for t in range(num_steps - 1, -1, -1):
                u_next, v_next = u_cur, v_cur
                anchor_t = ctx.anchors.get(t, None)

                with torch.enable_grad():
                    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                        if ctx.save_rng and ctx.g_rng_states[t] is not None:
                            _restore_rng(device, ctx.g_rng_states[t])
                        u_leaf = u_next.detach().requires_grad_(True)
                        x_leaf = x_inj_d.detach().requires_grad_(True)
                        th2_a, th2_b = core.compute_g_lie_angles(u_leaf, x_leaf, step_amp_dtype)
                        if anchor_t is not None:
                            v_t = anchor_t[1]
                        else:
                            with torch.no_grad():
                                v_t = core.ortho_Q2.apply_with_angles(
                                    v_next, th2_a.detach(), th2_b.detach(), inverse=True
                                )
                        v_leaf = v_t.detach().requires_grad_(True)
                        v_next_re = core.ortho_Q2.apply_with_angles(v_leaf, th2_a, th2_b, inverse=False)
                        g_grads = torch.autograd.grad(
                            v_next_re, [u_leaf, v_leaf, x_leaf] + g_req_params, grad_outputs=dv, allow_unused=True
                        )

                du_mid = du + (g_grads[0].float() if g_grads[0] is not None else 0.0)
                dv_cur = g_grads[1].float() if g_grads[1] is not None else torch.zeros_like(v_t)
                if g_grads[2] is not None:
                    grad_x_inj.add_(g_grads[2].float())
                for idx_pos, p_idx in enumerate(g_req_idx):
                    if g_grads[3 + idx_pos] is not None:
                        grad_g[p_idx].add_(g_grads[3 + idx_pos].float())

                with torch.enable_grad():
                    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                        if ctx.save_rng and ctx.f_rng_states[t] is not None:
                            _restore_rng(device, ctx.f_rng_states[t])
                        v_leaf1 = v_t.detach().requires_grad_(True)
                        ka_leaf = ka_d.detach().requires_grad_(True) if has_anchor else None
                        va_leaf = va_d.detach().requires_grad_(True) if has_anchor else None
                        th1_a, th1_b = core.compute_f_lie_angles(
                            v_leaf1, ka_leaf, va_leaf, is_causal, attention_mask, rope_cos_sin, sdpa_mask_and_causal, step_amp_dtype
                        )
                        if anchor_t is not None:
                            u_t = anchor_t[0]
                        else:
                            with torch.no_grad():
                                u_t = core.ortho_Q1.apply_with_angles(
                                    u_next, th1_a.detach(), th1_b.detach(), inverse=True
                                )
                        u_leaf1 = u_t.detach().requires_grad_(True)
                        u_next_re = core.ortho_Q1.apply_with_angles(u_leaf1, th1_a, th1_b, inverse=False)
                        if has_anchor:
                            f_inputs = [u_leaf1, v_leaf1, ka_leaf, va_leaf] + f_req_params
                            offset = 4
                        else:
                            f_inputs = [u_leaf1, v_leaf1] + f_req_params
                            offset = 2
                        f_grads = torch.autograd.grad(
                            u_next_re, f_inputs, grad_outputs=du_mid, allow_unused=True
                        )

                du = f_grads[0].float() if f_grads[0] is not None else torch.zeros_like(u_t)
                dv = dv_cur + (f_grads[1].float() if f_grads[1] is not None else 0.0)
                if has_anchor:
                    if f_grads[2] is not None:
                        grad_ka.add_(f_grads[2].float())
                    if f_grads[3] is not None:
                        grad_va.add_(f_grads[3].float())
                for idx_pos, p_idx in enumerate(f_req_idx):
                    if f_grads[offset + idx_pos] is not None:
                        grad_f[p_idx].add_(f_grads[offset + idx_pos].float())

                if t == num_steps - 1:
                    if du_prev_ext is not None:
                        du = du + du_prev_ext
                    if dv_prev_ext is not None:
                        dv = dv + dv_prev_ext

                u_cur, v_cur = anchor_t if anchor_t is not None else (u_t, v_t)
        finally:
            if saved_rng_end is not None:
                _restore_rng(device, saved_rng_end)
            ctx.anchors.clear()
            ctx.f_rng_states.clear()
            ctx.g_rng_states.clear()

        out_param_grads = [
            g.to(p.dtype) if g is not None else None for p, g in zip(f_params + g_params, grad_f + grad_g)
        ]
        return (
            du.to(ctx.u0_dtype),
            dv.to(ctx.v0_dtype),
            grad_x_inj.to(ctx.x_inj_dtype),
            grad_ka.to(ctx.ka_dtype) if has_anchor else None,
            grad_va.to(ctx.va_dtype) if has_anchor else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *out_param_grads,
        )


# Backward-compatible export alias
ReversibleOrthoLoopFn = ReversibleLieLoopFn


class RevOrthoRT(BaseModel):
    """Track A Gen-2: Spherical-Gated Orthogonal Multi-Stream Recurrent Transformer (`RevOrtho-RT v2`)."""

    def __init__(
        self,
        config: ModelConfig,
        use_ortho: Optional[bool] = None,
        use_reversible: Optional[bool] = None,
        truncated_bptt_k: Optional[int] = None,
        use_anchor_kv: Optional[bool] = None,
        use_vel_loss: Optional[bool] = None,
        adaptive_halt_tau: Optional[float] = None,
        coupling_mode: Optional[str] = None,
        gamma_min: float = 0.70,
        checkpoint_every: int = 4,
        randomize_depth: bool = True,
        depth_sigma: float = 0.35,
        min_train_steps: int = 2,
        max_train_steps: Optional[int] = None,
        lambda_vel: float = 1e-3,
        min_halt_steps: int = 2,
        default_halt_tau: float = 0.05,
        halt_temp: float = 0.05,
        qk_norm: bool = True,
        iso_param_ablation: bool = True,
    ) -> None:
        super().__init__(config)
        extra = config.extra or {}

        self.coupling_mode = str(
            extra.get("coupling_mode", "spherical_gated") if coupling_mode is None else coupling_mode
        )
        self.gamma_min = float(extra.get("gamma_min", gamma_min))
        self.use_ortho = bool(extra.get("use_ortho", True) if use_ortho is None else use_ortho)
        self.use_reversible = bool(
            extra.get("use_reversible", True) if use_reversible is None else use_reversible
        )
        tbptt = extra.get("truncated_bptt_k", None) if truncated_bptt_k is None else truncated_bptt_k
        self.truncated_bptt_k: Optional[int] = int(tbptt) if tbptt is not None else None
        self.bptt_steps: Optional[int] = self.truncated_bptt_k
        self.use_anchor_kv = bool(
            extra.get("use_anchor_kv", True) if use_anchor_kv is None else use_anchor_kv
        )
        self.use_vel_loss = bool(
            extra.get("use_vel_loss", True) if use_vel_loss is None else use_vel_loss
        )
        halt_tau = (
            extra.get("adaptive_halt_tau", None)
            if adaptive_halt_tau is None
            else adaptive_halt_tau
        )
        self.adaptive_halt_tau: Optional[float] = float(halt_tau) if halt_tau is not None else None

        self.checkpoint_every = int(extra.get("checkpoint_every", checkpoint_every))
        self.randomize_depth = bool(extra.get("randomize_depth", randomize_depth))
        self.depth_sigma = float(extra.get("depth_sigma", depth_sigma))
        self.min_train_steps = int(
            extra.get("min_train_steps", min(min_train_steps, max(1, int(config.num_steps))))
        )
        default_max_t = max(4, 2 * int(config.num_steps))
        self.max_train_steps = int(
            extra.get(
                "max_train_steps",
                max_train_steps if max_train_steps is not None else default_max_t,
            )
        )
        self.lambda_vel = float(extra.get("lambda_vel", lambda_vel))
        self.min_halt_steps = int(extra.get("min_halt_steps", min_halt_steps))
        self.default_halt_tau = float(extra.get("default_halt_tau", default_halt_tau))
        self.halt_temp = float(extra.get("halt_temp", halt_temp))
        self.qk_norm = bool(extra.get("qk_norm", qk_norm))
        self.iso_param_ablation = bool(extra.get("iso_param_ablation", iso_param_ablation))

        d = config.d_model
        d_ff = config.resolved_d_ff()
        n_kv = config.resolved_n_kv_heads()
        head_dim = d // config.n_heads
        self.n_kv_heads = n_kv
        self.head_dim = head_dim

        # Section 8.2 iso-param budget: base core SwiGLU width 896 at d=256 (1792 at d=512) -> ~3.217M (+0.09%)
        base_core_d_ff = int(round((d_ff * (896.0 / 704.0)) / 32.0)) * 32
        core_d_ff = base_core_d_ff
        if self.iso_param_ablation:
            missing_params = 0
            if self.coupling_mode == "spherical_gated" and not self.use_ortho:
                # 2 * BlockSO2Rotation: 2 * (d * (d//2) + d//2 + d)
                missing_params += 2 * (d * (d // 2) + (d // 2) + d)
            if self.coupling_mode == "pure_lie":
                # Removes 2 * gate(d->d), adds 2 * extra d*(d//2)+d//2 in theta_ab_proj -> net -d^2
                missing_params += d * d + d
            if not self.use_anchor_kv:
                missing_params += 2 * d * n_kv * head_dim
            if missing_params > 0:
                extra_ff = int(round(missing_params / (3.0 * d) / 32.0)) * 32
                core_d_ff = base_core_d_ff + max(0, extra_ff)
        self.core_d_ff = core_d_ff

        # Token Embeddings
        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

        # 1. Prelude (1 TransformerBlock) + Unit-RMS Symplectic Stream Init + Frozen Anchor KV
        self.prelude = TransformerBlock(
            d_model=d,
            n_heads=config.n_heads,
            d_ff=d_ff,
            n_kv_heads=n_kv,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            rope_base=config.rope_base,
            norm_eps=config.norm_eps,
            qk_norm=self.qk_norm,
            sandwich_norm=False,
        )
        self.prelude_norm = FastRMSNorm(d, eps=config.norm_eps)
        self.init_uv = nn.Linear(d, 2 * d, bias=False)
        self.init_u_norm = FastRMSNorm(d, eps=config.norm_eps)
        self.init_v_norm = FastRMSNorm(d, eps=config.norm_eps)
        if self.use_anchor_kv:
            self.anchor_kv = nn.Linear(d, 2 * n_kv * head_dim, bias=False)
            self.anchor_k_norm = FastRMSNorm(head_dim, eps=config.norm_eps) if self.qk_norm else None
        else:
            self.anchor_kv = None
            self.anchor_k_norm = None

        # 2. Time-Homogeneous Spherical-Gated / Lie-Group Orthogonal Core
        self.core = RevOrthoCore(
            d_model=d,
            n_heads=config.n_heads,
            d_ff=core_d_ff,
            n_kv_heads=n_kv,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            rope_base=config.rope_base,
            norm_eps=config.norm_eps,
            qk_norm=self.qk_norm,
            use_ortho=self.use_ortho,
            use_anchor_kv=self.use_anchor_kv,
            coupling_mode=self.coupling_mode,
            gamma_min=self.gamma_min,
        )

        # 3. Scale-Invariant Projective Merge & Coda Readout
        self.norm_u_out = FastRMSNorm(d, eps=config.norm_eps)
        self.norm_v_out = FastRMSNorm(d, eps=config.norm_eps)
        self.merge = nn.Linear(2 * d, d, bias=False)
        self.coda = TransformerBlock(
            d_model=d,
            n_heads=config.n_heads,
            d_ff=d_ff,
            n_kv_heads=n_kv,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            rope_base=config.rope_base,
            norm_eps=config.norm_eps,
            qk_norm=self.qk_norm,
            sandwich_norm=False,
        )
        self.final_norm = FastRMSNorm(d, eps=config.norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        self._init_weights()
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        init_transformer_weights(self, std=0.02, residual_scale=4.0)
        nn.init.normal_(self.init_uv.weight, mean=0.0, std=1.0 / math.sqrt(self.config.d_model))
        # Section 8.2: b_gamma = +1.0 -> gamma ≈ 0.92, s ≈ 0.39 (~23 deg initial rotation per step)
        if self.core.gate1 is not None:
            nn.init.constant_(self.core.gate1.bias, 1.0)
        if self.core.gate2 is not None:
            nn.init.constant_(self.core.gate2.bias, 1.0)
        with torch.no_grad():
            if self.core.attn_F.lambda_k is not None:
                self.core.attn_F.lambda_k.fill_(1.0)
            if self.core.attn_F.lambda_v is not None:
                self.core.attn_F.lambda_v.fill_(1.0)
        if self.core.ortho_Q1 is not None:
            self.core.ortho_Q1.reset_parameters()
        if self.core.ortho_Q2 is not None:
            self.core.ortho_Q2.reset_parameters()

    @property
    def supports_variable_steps(self) -> bool:
        return True

    def _sample_train_depth(self) -> int:
        mean_r = max(1.0, float(self.config.num_steps))
        sigma = self.depth_sigma
        mu = math.log(mean_r) - 0.5 * (sigma ** 2)
        z = torch.randn((), device="cpu").item()
        rate = math.exp(mu + sigma * z)
        k = int(torch.poisson(torch.tensor(max(0.1, rate), dtype=torch.float32)).item()) + 1
        return max(self.min_train_steps, min(self.max_train_steps, k))

    def _compute_anchor_kv(
        self, x_norm: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_anchor_kv or self.anchor_kv is None:
            return None, None
        bsz, seq_len, _ = x_norm.shape
        kv_dim = self.n_kv_heads * self.head_dim
        k_raw, v_raw = self.anchor_kv(x_norm).split(kv_dim, dim=-1)
        k = k_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.anchor_k_norm is not None:
            k = self.anchor_k_norm(k)
        cos, sin = self.core.attn_F.rope(seq_len, device=x_norm.device, dtype=k.dtype)
        k = _apply_rope_single(k, cos, sin)
        return k, v

    def merge_streams(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        amp_enabled, amp_dtype = _get_autocast_state(u.device.type)
        out_dt = amp_dtype if amp_enabled else self.merge.weight.dtype
        u_n = self.norm_u_out(u, out_dtype=out_dt)
        v_n = self.norm_v_out(v, out_dtype=out_dt)
        return self.merge(torch.cat([u_n, v_n], dim=-1))

    def readout_from_latent(
        self,
        latent: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(latent, tuple):
            h = self.merge_streams(latent[0], latent[1])
        elif latent.shape[-1] == 2 * self.config.d_model:
            u, v = latent.chunk(2, dim=-1)
            h = self.merge_streams(u, v)
        else:
            h = latent
        h = self.coda(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.lm_head(self.final_norm(h))

    def _per_step_extra_flops(self, n_tokens: float) -> float:
        d = float(self.config.d_model)
        if self.coupling_mode == "pure_lie":
            # Two P_orth per-head matmuls (2 * 2 * N * d * d_h) + 4 BlockRot (24 * N * d)
            return n_tokens * (4.0 * d * float(self.head_dim) + 24.0 * d)
        return (12.0 * n_tokens * d) if self.use_ortho else 0.0

    def _run_checkpointed_spherical_loop(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        x_inj: torch.Tensor,
        k_anchor: Optional[torch.Tensor],
        v_anchor: Optional[torch.Tensor],
        grad_steps: int,
        is_causal: bool,
        attention_mask: Optional[torch.Tensor],
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        sdpa_mask_and_causal: Tuple[Optional[torch.Tensor], bool],
        step_amp_dtype: torch.dtype,
        return_latents: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        List[torch.Tensor],
        List[Tuple[torch.Tensor, torch.Tensor]],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Exact K_c<=4 segment gradient checkpointing for `spherical_gated` (0.0 bf16 grad err)."""
        seg_k = max(1, min(self.checkpoint_every, 4))
        kappas: List[torch.Tensor] = []
        uv_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        u_norm_max_t: Optional[torch.Tensor] = None
        v_norm_max_t: Optional[torch.Tensor] = None
        u_prev = u
        v_prev = v

        def _make_seg_fn(n_seg: int):
            def _seg_fn(
                u_in: torch.Tensor,
                v_in: torch.Tensor,
                x_in: torch.Tensor,
                ka_in: Optional[torch.Tensor],
                va_in: Optional[torch.Tensor],
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                uc, vc = u_in, v_in
                up, vp = uc, vc
                ks: List[torch.Tensor] = []
                for _ in range(n_seg):
                    up, vp = uc, vc
                    un, vn = self.core.forward_step(
                        uc,
                        vc,
                        x_in,
                        ka_in,
                        va_in,
                        is_causal,
                        attention_mask,
                        rope_cos_sin=rope_cos_sin,
                        sdpa_mask_and_causal=sdpa_mask_and_causal,
                        amp_dtype=step_amp_dtype,
                    )
                    with torch.no_grad():
                        ks.append(_compute_kinetic_velocity(un.detach(), uc.detach(), vn.detach(), vc.detach()))
                    uc, vc = un, vn
                return uc, vc, up, vp, torch.stack(ks, dim=-1)

            return _seg_fn

        done = 0
        while done < grad_steps:
            n_seg = min(seg_k, grad_steps - done)
            if return_latents:
                # Step-by-step checkpointing when latents are requested during training
                n_seg = 1
            seg_fn = _make_seg_fn(n_seg)
            u, v, u_prev, v_prev, k_seg = grad_checkpoint(
                seg_fn, u, v, x_inj, k_anchor, v_anchor, use_reentrant=False
            )
            for j in range(n_seg):
                kappas.append(k_seg[..., j].detach())
            if return_latents:
                un_m = torch.linalg.vector_norm(u.detach(), dim=-1).mean()
                vn_m = torch.linalg.vector_norm(v.detach(), dim=-1).mean()
                u_norm_max_t = un_m if u_norm_max_t is None else torch.maximum(u_norm_max_t, un_m)
                v_norm_max_t = vn_m if v_norm_max_t is None else torch.maximum(v_norm_max_t, vn_m)
                uv_pairs.append((u.detach().clone(), v.detach().clone()))
            done += n_seg

        return u, v, u_prev, v_prev, kappas, uv_pairs, u_norm_max_t, v_norm_max_t

    def _run_adaptive_eval_loop(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        x_inj: torch.Tensor,
        k_anchor: Optional[torch.Tensor],
        v_anchor: Optional[torch.Tensor],
        T: int,
        tau: float,
        attention_mask: Optional[torch.Tensor],
        return_latents: bool,
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        sdpa_mask_and_causal: Tuple[Optional[torch.Tensor], bool],
        step_amp_dtype: torch.dtype,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        List[torch.Tensor],
        torch.Tensor,
        Optional[List[torch.Tensor]],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        float,
    ]:
        """Eval loop with strictly token-local kinetic-velocity halting and active-token skipping."""
        bsz, seq_len, d = u.shape
        device = u.device
        is_causal = self.config.is_causal

        if attention_mask is not None:
            valid_mask = attention_mask.to(device=device, dtype=torch.bool)
            active = valid_mask.clone()
        else:
            valid_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
            active = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)

        tok_steps = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
        kappas: List[torch.Tensor] = []
        latents: Optional[List[torch.Tensor]] = [self.merge_streams(u, v)] if return_latents else None
        u_norm_max_t = torch.linalg.vector_norm(u, dim=-1).mean() if return_latents else None
        v_norm_max_t = torch.linalg.vector_norm(v, dim=-1).mean() if return_latents else None
        extra_flops_b1 = 0.0

        k_cache: Optional[torch.Tensor] = None
        v_cache: Optional[torch.Tensor] = None

        for t in range(T):
            n_act = int(active.sum().item())
            if n_act == 0:
                break

            tok_steps = tok_steps + active.float()
            all_active = n_act == (bsz * seq_len)

            if all_active:
                u_next, v_next = self.core.forward_step(
                    u,
                    v,
                    x_inj,
                    k_anchor,
                    v_anchor,
                    is_causal,
                    attention_mask,
                    rope_cos_sin=rope_cos_sin,
                    sdpa_mask_and_causal=sdpa_mask_and_causal,
                    amp_dtype=step_amp_dtype,
                )
                kappa_t = _compute_kinetic_velocity(u_next, u, v_next, v)
                u, v = u_next, v_next
                k_cache, v_cache = None, None
                extra_flops_b1 += self._per_step_extra_flops(float(seq_len))
            else:
                v_hat_full = self.core.norm_v(v, out_dtype=step_amp_dtype)

                if bsz == 1:
                    kv_fresh = k_cache is None or v_cache is None
                    if kv_fresh:
                        k_cache, v_cache = self.core.attn_F.compute_kv_cache(
                            v_hat_full, k_anchor=k_anchor, v_anchor=v_anchor
                        )
                    act_idx = active[0].nonzero(as_tuple=False).squeeze(-1)
                    l_act = int(act_idx.numel())
                    v_hat_act = v_hat_full[:, act_idx, :]
                    f_act, k_cache, v_cache = self.core.attn_F.forward_active_subset_b1(
                        v_hat_act,
                        act_idx,
                        seq_len,
                        k_cache,
                        v_cache,
                        is_causal=is_causal,
                        attention_mask=attention_mask,
                        k_anchor=k_anchor,
                        v_anchor=v_anchor,
                        kv_already_fresh=kv_fresh,
                    )
                    extra_flops_b1 += (
                        4.0 * float(self.config.n_heads) * float(l_act) * float(seq_len) * float(self.head_dim)
                    )
                    u_act_prev = u[:, act_idx, :]
                    v_act_prev = v[:, act_idx, :]
                    u_act_next = self.core.forward_half_F_from_attn(
                        u_act_prev, v_hat_act, f_act, amp_dtype=step_amp_dtype
                    )
                    v_act_next = self.core.forward_half_G(
                        u_act_next, v_act_prev, x_inj[:, act_idx, :], amp_dtype=step_amp_dtype
                    )

                    kappa_t = torch.zeros((1, seq_len), device=device, dtype=torch.float32)
                    kappa_t[:, act_idx] = _compute_kinetic_velocity(
                        u_act_next, u_act_prev, v_act_next, v_act_prev
                    )

                    u_new = u.clone()
                    v_new = v.clone()
                    u_new[:, act_idx, :] = u_act_next
                    v_new[:, act_idx, :] = v_act_next
                    u, v = u_new, v_new
                    extra_flops_b1 += self._per_step_extra_flops(float(l_act))
                else:
                    f_attn = self.core.attn_F(
                        v_hat_full,
                        is_causal=is_causal,
                        attention_mask=attention_mask,
                        k_anchor=k_anchor,
                        v_anchor=v_anchor,
                        rope_cos_sin=rope_cos_sin,
                        sdpa_mask_and_causal=sdpa_mask_and_causal,
                    )
                    flat_act = active.reshape(-1)
                    v_hat_act = v_hat_full.reshape(-1, d)[flat_act]
                    f_act = f_attn.reshape(-1, d)[flat_act]
                    u_act_prev = u.reshape(-1, d)[flat_act]
                    v_act_prev = v.reshape(-1, d)[flat_act]
                    x_inj_act = x_inj.reshape(-1, d)[flat_act]

                    u_act_next = self.core.forward_half_F_from_attn(
                        u_act_prev, v_hat_act, f_act, amp_dtype=step_amp_dtype
                    )
                    v_act_next = self.core.forward_half_G(
                        u_act_next, v_act_prev, x_inj_act, amp_dtype=step_amp_dtype
                    )

                    kappa_flat = torch.zeros(bsz * seq_len, device=device, dtype=torch.float32)
                    kappa_flat[flat_act] = _compute_kinetic_velocity(
                        u_act_next, u_act_prev, v_act_next, v_act_prev
                    )
                    kappa_t = kappa_flat.view(bsz, seq_len)

                    u_flat = u.reshape(-1, d).clone()
                    v_flat = v.reshape(-1, d).clone()
                    u_flat[flat_act] = u_act_next
                    v_flat[flat_act] = v_act_next
                    u = u_flat.view(bsz, seq_len, d)
                    v = v_flat.view(bsz, seq_len, d)
                    extra_flops_b1 += self._per_step_extra_flops(float(n_act) / float(bsz))

            kappas.append(kappa_t)
            if return_latents:
                u_norm_max_t = torch.maximum(u_norm_max_t, torch.linalg.vector_norm(u, dim=-1).mean())
                v_norm_max_t = torch.maximum(v_norm_max_t, torch.linalg.vector_norm(v, dim=-1).mean())
                if latents is not None:
                    latents.append(self.merge_streams(u, v))

            if (t + 1) >= self.min_halt_steps:
                new_active = active & (kappa_t >= tau)
                if bsz == 1 and k_cache is not None and v_cache is not None and (t + 1) < T and new_active.any():
                    newly_halted = active & (~new_active)
                    if newly_halted.any():
                        nh_idx = newly_halted[0].nonzero(as_tuple=False).squeeze(-1)
                        v_hat_nh = self.core.norm_v(v[:, nh_idx, :], out_dtype=step_amp_dtype)
                        k_cache, v_cache = self.core.attn_F.refresh_kv_cache_subset_b1(
                            v_hat_nh,
                            nh_idx,
                            seq_len,
                            k_cache,
                            v_cache,
                            k_anchor=k_anchor,
                            v_anchor=v_anchor,
                        )
                active = new_active

        valid_f = valid_mask.float()
        steps_per_ex = (tok_steps * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
        return u, v, kappas, steps_per_ex, latents, u_norm_max_t, v_norm_max_t, extra_flops_b1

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
        is_causal = self.config.is_causal
        amp_enabled, amp_dtype = _get_autocast_state(device.type)
        step_amp_dtype = amp_dtype if amp_enabled else torch.float32

        # 1. Prelude + Unit-RMS Symplectic Init (U_0, V_0 on sphere radius sqrt(d)) + Frozen Anchors
        h0 = self.emb_drop(self.tok_emb(input_ids))
        x = self.prelude(h0, is_causal=is_causal, attention_mask=attention_mask)
        x_norm = self.prelude_norm(x, out_dtype=step_amp_dtype)

        u0_raw, v0_raw = self.init_uv(x_norm).float().chunk(2, dim=-1)
        u0 = self.init_u_norm(u0_raw, out_dtype=torch.float32).contiguous()
        v0 = self.init_v_norm(v0_raw, out_dtype=torch.float32).contiguous()
        x_inj = self.core.inj_x(x_norm).float()
        k_anchor, v_anchor = self._compute_anchor_kv(x_norm)

        # Hoist RoPE (cos, sin) and SDPA mask once across all T thinking steps
        rope_cos_sin = self.core.attn_F.rope(seq_len, device=device, dtype=step_amp_dtype)
        sdpa_mask_and_causal = build_sdpa_mask(seq_len, is_causal, attention_mask, device)

        use_adaptive_eval = (not self.training) and (self.adaptive_halt_tau is not None)
        no_grad_steps = 0
        if self.training and self.truncated_bptt_k is not None and self.truncated_bptt_k > 0:
            no_grad_steps = max(0, T - self.truncated_bptt_k)
        grad_steps = T - no_grad_steps

        latents: Optional[List[torch.Tensor]] = None
        kappas: List[torch.Tensor] = []
        extra_flops_b1 = 0.0
        u_prev_grad: Optional[torch.Tensor] = None
        v_prev_grad: Optional[torch.Tensor] = None
        u_norm_max_t: Optional[torch.Tensor] = None
        v_norm_max_t: Optional[torch.Tensor] = None

        if use_adaptive_eval:
            (
                u,
                v,
                kappas,
                steps_used,
                latents,
                u_norm_max_t,
                v_norm_max_t,
                extra_flops_b1,
            ) = self._run_adaptive_eval_loop(
                u0,
                v0,
                x_inj,
                k_anchor,
                v_anchor,
                T=T,
                tau=float(self.adaptive_halt_tau),
                attention_mask=attention_mask,
                return_latents=return_latents,
                rope_cos_sin=rope_cos_sin,
                sdpa_mask_and_causal=sdpa_mask_and_causal,
                step_amp_dtype=step_amp_dtype,
            )
            T_exec = len(kappas)
            eff_depth = float(2.0 + float(steps_used.detach().mean().item()))
        else:
            u, v = u0, v0
            if return_latents:
                latents = [self.merge_streams(u, v)]
                u_norm_max_t = torch.linalg.vector_norm(u, dim=-1).mean()
                v_norm_max_t = torch.linalg.vector_norm(v, dim=-1).mean()

            if no_grad_steps > 0:
                x_inj_det = x_inj.detach()
                ka_det = k_anchor.detach() if k_anchor is not None else None
                va_det = v_anchor.detach() if v_anchor is not None else None
                with torch.no_grad():
                    u_prev_n = torch.linalg.vector_norm(u, dim=-1)
                    v_prev_n = torch.linalg.vector_norm(v, dim=-1)
                    for step_j in range(no_grad_steps):
                        u_next, v_next = self.core.forward_step(
                            u,
                            v,
                            x_inj_det,
                            ka_det,
                            va_det,
                            is_causal,
                            attention_mask,
                            rope_cos_sin=rope_cos_sin,
                            sdpa_mask_and_causal=sdpa_mask_and_causal,
                            amp_dtype=step_amp_dtype,
                        )
                        kappas.append(
                            _compute_kinetic_velocity(
                                u_next, u, v_next, v, u_prev_norm=u_prev_n, v_prev_norm=v_prev_n
                            )
                        )
                        u, v = u_next, v_next
                        if (step_j + 1) < no_grad_steps or return_latents:
                            u_prev_n = torch.linalg.vector_norm(u, dim=-1)
                            v_prev_n = torch.linalg.vector_norm(v, dim=-1)
                        if return_latents:
                            u_norm_max_t = torch.maximum(u_norm_max_t, u_prev_n.mean())
                            v_norm_max_t = torch.maximum(v_norm_max_t, v_prev_n.mean())
                            if latents is not None:
                                latents.append(self.merge_streams(u, v))
                u = u.detach()
                v = v.detach()

            use_mem_efficient = (
                self.use_reversible
                and self.training
                and torch.is_grad_enabled()
                and grad_steps > 0
            )
            if use_mem_efficient and self.coupling_mode == "pure_lie":
                f_params = self.core.f_parameters()
                g_params = self.core.g_parameters()
                diag_sink: Dict[str, Any] = {"collect_uv_pairs": return_latents}
                u, v, u_prev_grad, v_prev_grad = ReversibleLieLoopFn.apply(
                    u,
                    v,
                    x_inj,
                    k_anchor,
                    v_anchor,
                    self.core,
                    grad_steps,
                    self.checkpoint_every,
                    is_causal,
                    attention_mask,
                    len(f_params),
                    diag_sink,
                    *(f_params + g_params),
                )
                kappas.extend(diag_sink["kappas"])
                if return_latents:
                    if diag_sink.get("u_norm_max_t") is not None:
                        u_norm_max_t = torch.maximum(u_norm_max_t, diag_sink["u_norm_max_t"])
                        v_norm_max_t = torch.maximum(v_norm_max_t, diag_sink["v_norm_max_t"])
                    if latents is not None:
                        with torch.no_grad():
                            for u_s, v_s in diag_sink.get("uv_pairs", []):
                                latents.append(self.merge_streams(u_s, v_s))
            elif use_mem_efficient and self.coupling_mode == "spherical_gated":
                (
                    u,
                    v,
                    u_prev_grad,
                    v_prev_grad,
                    seg_kappas,
                    uv_pairs,
                    seg_u_max,
                    seg_v_max,
                ) = self._run_checkpointed_spherical_loop(
                    u,
                    v,
                    x_inj,
                    k_anchor,
                    v_anchor,
                    grad_steps=grad_steps,
                    is_causal=is_causal,
                    attention_mask=attention_mask,
                    rope_cos_sin=rope_cos_sin,
                    sdpa_mask_and_causal=sdpa_mask_and_causal,
                    step_amp_dtype=step_amp_dtype,
                    return_latents=return_latents,
                )
                kappas.extend(seg_kappas)
                if return_latents:
                    if seg_u_max is not None:
                        u_norm_max_t = torch.maximum(u_norm_max_t, seg_u_max)
                    if seg_v_max is not None:
                        v_norm_max_t = torch.maximum(v_norm_max_t, seg_v_max)
                    if latents is not None:
                        with torch.no_grad():
                            for u_s, v_s in uv_pairs:
                                latents.append(self.merge_streams(u_s, v_s))
            else:
                u_prev_n = torch.linalg.vector_norm(u.detach(), dim=-1)
                v_prev_n = torch.linalg.vector_norm(v.detach(), dim=-1)
                for step_i in range(grad_steps):
                    u_prev_grad = u
                    v_prev_grad = v
                    u_next, v_next = self.core.forward_step(
                        u,
                        v,
                        x_inj,
                        k_anchor,
                        v_anchor,
                        is_causal,
                        attention_mask,
                        rope_cos_sin=rope_cos_sin,
                        sdpa_mask_and_causal=sdpa_mask_and_causal,
                        amp_dtype=step_amp_dtype,
                    )
                    kappas.append(
                        _compute_kinetic_velocity(
                            u_next.detach(),
                            u.detach(),
                            v_next.detach(),
                            v.detach(),
                            u_prev_norm=u_prev_n,
                            v_prev_norm=v_prev_n,
                        )
                    )
                    u, v = u_next, v_next
                    if (step_i + 1) < grad_steps or return_latents:
                        u_prev_n = torch.linalg.vector_norm(u.detach(), dim=-1)
                        v_prev_n = torch.linalg.vector_norm(v.detach(), dim=-1)
                    if return_latents:
                        u_norm_max_t = torch.maximum(u_norm_max_t, u_prev_n.mean())
                        v_norm_max_t = torch.maximum(v_norm_max_t, v_prev_n.mean())
                        if latents is not None:
                            latents.append(self.merge_streams(u, v))

            T_exec = T
            steps_used = torch.full((bsz,), float(T_exec), device=device, dtype=torch.float32)
            eff_depth = float(2.0 + T_exec)
            extra_flops_b1 = float(T_exec) * self._per_step_extra_flops(float(seq_len))

        # 4. Scale-Invariant Projective Readout + Coda
        h_merged = self.merge_streams(u, v)
        h_coda = self.coda(h_merged, is_causal=is_causal, attention_mask=attention_mask)
        logits = self.lm_head(self.final_norm(h_coda))

        # 5. Final-step velocity auxiliary loss (training only, padding-safe!)
        aux_loss: Optional[torch.Tensor] = None
        if self.training and self.use_vel_loss and u_prev_grad is not None and v_prev_grad is not None:
            kappa_last = _compute_kinetic_velocity(u, u_prev_grad, v, v_prev_grad)
            if attention_mask is not None:
                valid_f = attention_mask.to(device=device, dtype=torch.float32)
                vel_sq = ((kappa_last ** 2) * valid_f).sum() / valid_f.sum().clamp_min(1.0)
            else:
                vel_sq = (kappa_last ** 2).mean()
            aux_loss = self.lambda_vel * vel_sq

        # 6. Decoupled intrinsic kinetic-velocity halting probabilities [B, L, T_exec]
        tau_ref = self.adaptive_halt_tau if self.adaptive_halt_tau is not None else self.default_halt_tau
        if kappas:
            kappa_stack = torch.stack(kappas, dim=-1)  # [B, L, T_exec]
            halt_probs = torch.sigmoid((tau_ref - kappa_stack) / max(self.halt_temp, 1e-6))
        else:
            halt_probs = None

        metrics_dict: Dict[str, Any] = {
            "effective_depth": eff_depth,
            "extra_flops_b1": float(extra_flops_b1),
            "no_grad_steps": float(no_grad_steps),
            "bptt_steps": float(grad_steps),
            "steps_executed_max": float(T_exec),
            "coupling_mode": self.coupling_mode,
        }
        if return_latents:
            metrics_dict["u_norm_init"] = float(torch.linalg.vector_norm(u0.detach(), dim=-1).mean().item())
            metrics_dict["v_norm_init"] = float(torch.linalg.vector_norm(v0.detach(), dim=-1).mean().item())
            metrics_dict["u_norm_final"] = float(torch.linalg.vector_norm(u.detach(), dim=-1).mean().item())
            metrics_dict["v_norm_final"] = float(torch.linalg.vector_norm(v.detach(), dim=-1).mean().item())
            metrics_dict["u_norm_max"] = float(u_norm_max_t.item()) if u_norm_max_t is not None else metrics_dict["u_norm_final"]
            metrics_dict["v_norm_max"] = float(v_norm_max_t.item()) if v_norm_max_t is not None else metrics_dict["v_norm_final"]
            metrics_dict["mean_kappa_final"] = float(kappas[-1].detach().mean().item()) if kappas else 0.0

        return ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=steps_used,
            halt_probs=halt_probs,
            latents=latents,
            metrics=metrics_dict,
        )
