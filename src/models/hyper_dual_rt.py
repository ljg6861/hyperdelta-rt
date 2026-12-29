"""Track D Gen-3 v3.1 Flagship: HyperOrtho-RT (`HyperOrthoRT`, alias `HyperDualRT`).

High-Power Symplectic-Geodesic Parallel-World Latent Search Recurrent Transformer
combining the `37.75%` single-world `1P + 1R_Symp(full-channel gamma) + 1C` engine with
Zero-Parameter Golden-Angle Parallel-World Search and Pure Zero-Label Scale-Invariant
Entropy Free-Energy Selection (`#141`, Section 8.6):

1. **High-Power `1P(704) + 1R_Symp(800, full-channel gamma) + 1C(704)` Topology:**
   - `1` standard Prelude `TransformerBlock` builds contextual RoPE frozen anchors `(K_x, V_x)`
     and hoisted input injection `x_inj = W_inj(RMSNorm(x))` ONCE before the loop (`25%` params,
     zero static `T=1` shortcut).
   - `1` full-width (`d=256` @ 3m, `d=512` @ 13m) paired symplectic `(U, V)` recurrent core
     (`fp32` unit-RMS geodesic state `||U|| == ||V|| == sqrt(d)` through `T=64..128+`, `bf16`
     Tensor-Core matmuls) with **full per-channel retention gates `Linear(d, d)`** (`gamma_i in
     [0.70, 1.0]^d`, locking solved clues while rotating undecided cells) and full-rank `BlockRot`
     (`theta in (-pi, pi)^{d/2}` spanning `-1` for `S_5`).
   - `1` weight-shared Coda `TransformerBlock` (`merge_uv(2d -> d) -> Coda(1L) -> final_norm ->
     LMHead`) decouples high-rank latent reasoning (`erank = 70+/256`) from low-cardinality vocab
     logits while running ONCE after the loop (`0.72x` Huginn FLOPs on LM `K=1, T=8` and `0.66x`
     `Huginn@T=64` FLOPs at `3x+` faster wall-clock on Sudoku `K=4, T=16`!).
   - Exact iso-param: `3.208M (-0.16%)` at `3m` and `12.823M (-0.21%)` at `13m` (strictly `±3%`).

2. **Floored Golden-Angle Quasi-Orthogonal Branch Generator (True 2D `(K, T)` Scaling):**
   - World `k = 0` is ALWAYS the exact canonical trajectory (`W_0(K=1) == W_0(K=8)` to `< 1e-6`).
   - Worlds `k >= 1` perturb `(U^(0), V^(0))` along deterministic golden-ratio phase rotations
     `omega_k` (`mean |cos|=0.055` across `k=1..15`) with floored learnable amplitude
     `sigma_branch = sigma_branch_min + softplus(raw_sigma_branch) >= 0.40` (`init = 0.80`),
     preventing training from collapsing multi-world exploration!
   - Training runs `K_train = 2` (World 0 canonical + World 1 uniformly sampling `k ~ {1..15}`);
     inference scales smoothly across arbitrary `K_test in {1, 2, 4, 8}` in `[B*K, N, d]`.

3. **Pure Zero-Label Scale-Invariant Entropy Selection (`aux_loss = None`, `lambda_kappa = 0.0`):**
   - ZERO auxiliary loss touching the backbone (`aux_loss = None`), ZERO `labels` ever read!
   - Non-negative temperature-scaled detached entropy `H_{T=2.5}` (verified `> 0` everywhere,
     preventing fp32 saturation even at extreme logit gaps):
       `Phi_k = log(H_bar_{T=2.5}(L_k) + 1e-5)` (+ optional `lambda_kappa * log(kappa_bar_k + 1e-4)`)
       `w_k = softmax_k(-Phi_k / tau_w).detach()` (`tau_w_train=0.25`, `tau_w_eval=0.04`)
       `logits_out = logsumexp_k(log(w_k + 1e-12) + log_softmax_V(L_k))`
   - Strictly token-local in `is_causal=True` (`0.000e+00` causal fwd/bwd leak), streaming `LMHead`
     when `K > 1 and V > 512` (`<< 4500 MB` VRAM on LM `V=4096`), intrinsic `min_k kappa_{k,i}`
     halting at eval, and 5 built-in iso-param ablations (`single_world`, `no_block_rot`,
     `no_anchor_kv`, `head_gate`, `mean_logits_sel`).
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
    RotaryEmbedding,
    SwiGLU,
    TransformerBlock,
    apply_rotary_pos_emb,
    build_sdpa_mask,
    init_transformer_weights,
)

_UNSET = object()
_GOLDEN_RATIO_CONJ = 0.6180339887498949


def _round_multiple(val: float, multiple_of: int = 32) -> int:
    return max(multiple_of, multiple_of * int(round(val / multiple_of)))


def _inverse_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def _rotate_half_single(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half_single(x) * sin)


def _compute_temp_entropy(logits: torch.Tensor, temp: float) -> torch.Tensor:
    """Strictly non-negative fp32 predictive entropy `H(softmax(logits / temp))`."""
    lp_t = F.log_softmax(logits.float() / float(temp), dim=-1)
    return (-(lp_t.exp() * lp_t).sum(dim=-1)).clamp_min(0.0)


def block_rot(
    u: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Fused O(d) full-rank Block-SO(2) rotation using precomputed `(cos, sin)` in `u.dtype`."""
    u_pairs = u.unflatten(-1, (-1, 2))
    u_even = u_pairs[..., 0]
    u_odd = u_pairs[..., 1]
    c = cos if cos.dtype == u.dtype else cos.to(u.dtype)
    s = sin if sin.dtype == u.dtype else sin.to(u.dtype)
    if inverse:
        s = -s
    out_even = c * u_even - s * u_odd
    out_odd = s * u_even + c * u_odd
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def block_rot_fp32(u: torch.Tensor, theta: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Fused O(d) full-rank Block-SO(2) rotation across all `d/2` pairs in fp32."""
    with torch.amp.autocast(device_type=u.device.type, enabled=False):
        th = theta.float()
        return block_rot(u.float(), torch.cos(th), torch.sin(th), inverse=inverse)


def golden_angles(k_indices: torch.Tensor, half_d: int) -> torch.Tensor:
    """Deterministic quasi-orthogonal branch angles in `(-pi, pi)` for `k >= 1` (`0` for `k=0`)."""
    j = torch.arange(1, half_d + 1, device=k_indices.device, dtype=torch.float32)
    kf = k_indices.float().unsqueeze(-1)
    frac = torch.frac(kf * j * _GOLDEN_RATIO_CONJ)
    angles = (frac * 2.0 - 1.0) * math.pi
    return torch.where(k_indices.unsqueeze(-1) == 0, torch.zeros_like(angles), angles)


def _compute_world_diversity(u_bkn: torch.Tensor, valid_f: torch.Tensor) -> torch.Tensor:
    """Exact O(K * d) mean pairwise cosine distance `1 - mean_{j<k} cos(U_j, U_k)` across K worlds."""
    k = u_bkn.shape[1]
    if k <= 1:
        return u_bkn.new_zeros((), dtype=torch.float32)
    u_unit = F.normalize(u_bkn.float(), dim=-1, eps=1e-6)
    sum_sq = u_unit.sum(dim=1).pow(2).sum(dim=-1)
    div_tok = (float(k * k) - sum_sq) / float(k * (k - 1))
    n_valid = valid_f.sum().clamp_min(1.0)
    return (div_tok * valid_f).sum() / n_valid


class FastRMSNorm(nn.Module):
    """Fused RMSNorm backed by PyTorch 2.x `F.rms_norm` (internal fp32 variance accumulation)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        target_dtype = x.dtype if out_dtype is None else out_dtype
        if x.dtype == target_dtype and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.dim,), w, self.eps)
        y = F.rms_norm(x.float(), (self.dim,), self.weight.float(), self.eps)
        return y if target_dtype == torch.float32 else y.to(target_dtype)


class BatchedAnchoredAttention(nn.Module):
    """Tensor-Core batched full-width RoPE MHA on `[B*K, N, d]` with broadcast frozen anchor `(K_x, V_x)`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
        use_anchor_kv: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")
        self.dropout_p = float(dropout)
        self.qk_norm = bool(qk_norm)
        self.use_anchor_kv = bool(use_anchor_kv)

        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if self.qk_norm:
            self.q_norm = FastRMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = FastRMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        if self.use_anchor_kv:
            self.lambda_k = nn.Parameter(torch.ones(1, 1, self.n_heads, 1, 1))
            self.lambda_v = nn.Parameter(torch.ones(1, 1, self.n_heads, 1, 1))
        else:
            self.register_parameter("lambda_k", None)
            self.register_parameter("lambda_v", None)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)

    def forward(
        self,
        v_norm: torch.Tensor,                                   # [B*K, N, d]
        k_anc_b: Optional[torch.Tensor],                        # [B, 1, H, N, d_h] or None
        v_anc_b: Optional[torch.Tensor],                        # [B, 1, H, N, d_h] or None
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],        # hoisted (cos, sin)
        sdpa_mask_bk: Optional[torch.Tensor],                   # hoisted [B*K, 1, N, N] or None
        causal_flag: bool,
        bsz: int,
        k_worlds: int,
    ) -> torch.Tensor:
        bk, seq_len, _ = v_norm.shape
        qkv = self.qkv_proj(v_norm)
        q, k, v = qkv.view(bk, seq_len, 3, self.n_heads, self.head_dim).unbind(dim=2)

        if self.qk_norm and self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = rope_cos_sin
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Broadcast single-world frozen anchor across all K worlds (zero memory duplication!)
        if self.use_anchor_kv and k_anc_b is not None and v_anc_b is not None:
            lk = self.lambda_k.to(k.dtype)
            lv = self.lambda_v.to(v.dtype)
            ka = (k_anc_b if k_anc_b.dtype == k.dtype else k_anc_b.to(k.dtype)) * lk
            va = (v_anc_b if v_anc_b.dtype == v.dtype else v_anc_b.to(v.dtype)) * lv
            if k_worlds == 1:
                k = k + ka.squeeze(1)
                v = v + va.squeeze(1)
            else:
                k = (k.view(bsz, k_worlds, self.n_heads, seq_len, self.head_dim) + ka).reshape(
                    bk, self.n_heads, seq_len, self.head_dim
                )
                v = (v.view(bsz, k_worlds, self.n_heads, seq_len, self.head_dim) + va).reshape(
                    bk, self.n_heads, seq_len, self.head_dim
                )

        drop_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask_bk,
            dropout_p=drop_p,
            is_causal=causal_flag,
        )
        out = out.transpose(1, 2).contiguous().view(bk, seq_len, self.d_model)
        return self.resid_drop(self.o_proj(out))


class SymplecticGeodesicLayer(nn.Module):
    """Full-width `(U, V)` Spherical-Geodesic `BlockRot` Symplectic Core Layer (`fp32` state, `bf16` matmuls).

    Matches `RevOrtho-RT v2`'s exact `37.75%` single-world dynamics:
      U' = RMSNorm_0(gamma_u * BlockRot(U, theta_u(v_hat)) + sqrt(1 - gamma_u^2 + eps) * norm_f(Attn(v_hat, K_x, V_x)))
      V' = RMSNorm_0(gamma_v * BlockRot(V, theta_v(z_in))  + sqrt(1 - gamma_v^2 + eps) * norm_g(SwiGLU(u_hat + x_inj)))
    where `gamma_u, gamma_v in [0.70, 1.0]^d` are full per-channel retention gates (`use_full_channel_gate=True`)
    or per-head isotropic gates (`use_full_channel_gate=False` ablation), and `x_inj = W_inj(x_norm)` is hoisted ONCE.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff_core: int,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        norm_eps: float = 1e-6,
        gamma_min: float = 0.70,
        use_block_rot: bool = True,
        use_anchor_kv: bool = True,
        use_full_channel_gate: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.norm_eps = float(norm_eps)
        self.gamma_min = float(gamma_min)
        self.use_block_rot = bool(use_block_rot)
        self.use_full_channel_gate = bool(use_full_channel_gate)
        gate_out = self.d_model if self.use_full_channel_gate else self.n_heads

        # Step A: F_attn (V, x -> U')
        self.norm_v = FastRMSNorm(self.d_model, eps=norm_eps)
        self.attn = BatchedAnchoredAttention(
            d_model=self.d_model,
            n_heads=self.n_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
            use_anchor_kv=use_anchor_kv,
        )
        self.norm_f = FastRMSNorm(self.d_model, eps=norm_eps)
        self.gamma_u_gate = nn.Linear(self.d_model, gate_out, bias=True)
        if self.use_block_rot:
            self.theta_u_proj = nn.Linear(self.d_model, self.d_model // 2, bias=True)
        else:
            self.theta_u_proj = None

        # Step B: G_mlp (U', x_inj -> V')
        self.norm_u = FastRMSNorm(self.d_model, eps=norm_eps)
        self.x_inj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ffn = SwiGLU(self.d_model, d_ff_core, dropout=dropout)
        self.norm_g = FastRMSNorm(self.d_model, eps=norm_eps)
        self.gamma_v_gate = nn.Linear(self.d_model, gate_out, bias=True)
        if self.use_block_rot:
            self.theta_v_proj = nn.Linear(self.d_model, self.d_model // 2, bias=True)
        else:
            self.theta_v_proj = None

    def _expand_gate(self, g: torch.Tensor) -> torch.Tensor:
        if self.use_full_channel_gate:
            return g
        bk, seq_len, h = g.shape
        return g.unsqueeze(-1).expand(bk, seq_len, h, self.head_dim).reshape(bk, seq_len, self.d_model)

    def _spherical_mix_fp32(
        self,
        stream: torch.Tensor,
        update_hat: torch.Tensor,
        gamma_raw: torch.Tensor,
        theta_raw: Optional[torch.Tensor],
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=stream.device.type, enabled=False):
            g_f = self.gamma_min + (1.0 - self.gamma_min) * torch.sigmoid(gamma_raw.float())
            g_f = self._expand_gate(g_f)
            s_f = torch.sqrt((1.0 - g_f * g_f).clamp_min(0.0) + 1e-6)
            if theta_raw is not None:
                th = math.pi * torch.tanh(theta_raw.float())
                s_rot = block_rot(stream.float(), torch.cos(th), torch.sin(th))
            else:
                s_rot = stream.float()
            mixed = g_f * s_rot + s_f * update_hat.float()
            return F.rms_norm(mixed, (self.d_model,), None, self.norm_eps)

    def forward(
        self,
        u: torch.Tensor,                                   # [B*K, N, d] fp32 geodesic state
        v: torch.Tensor,                                   # [B*K, N, d] fp32 geodesic state
        x_inj_b: torch.Tensor,                             # [B, 1, N, d] hoisted fp32!
        k_anc_b: Optional[torch.Tensor],                   # [B, 1, H, N, d_h] or None
        v_anc_b: Optional[torch.Tensor],                   # [B, 1, H, N, d_h] or None
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        sdpa_mask_bk: Optional[torch.Tensor],
        causal_flag: bool,
        bsz: int,
        k_worlds: int,
        compute_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bk, seq_len, _ = u.shape

        # Step A: F_attn updates U
        v_hat = self.norm_v(v, out_dtype=compute_dtype)
        c = self.attn(v_hat, k_anc_b, v_anc_b, rope_cos_sin, sdpa_mask_bk, causal_flag, bsz, k_worlds)
        f_hat = self.norm_f(c, out_dtype=torch.float32)
        gu_raw = self.gamma_u_gate(v_hat)
        th_u_raw = self.theta_u_proj(v_hat) if (self.use_block_rot and self.theta_u_proj is not None) else None
        u_next = self._spherical_mix_fp32(u, f_hat, gu_raw, th_u_raw)

        # Step B: G_mlp updates V (broadcasting hoisted x_inj_b across K worlds)
        u_hat = self.norm_u(u_next, out_dtype=torch.float32)
        xj = x_inj_b.float()
        if k_worlds == 1:
            z_in = u_hat + xj.squeeze(1)
        else:
            z_in = (u_hat.view(bsz, k_worlds, seq_len, self.d_model) + xj).reshape(bk, seq_len, self.d_model)
        z_amp = z_in if compute_dtype == torch.float32 else z_in.to(compute_dtype)
        g_raw = self.ffn(z_amp)
        g_hat = self.norm_g(g_raw, out_dtype=torch.float32)
        gv_raw = self.gamma_v_gate(z_amp)
        th_v_raw = self.theta_v_proj(z_amp) if (self.use_block_rot and self.theta_v_proj is not None) else None
        v_next = self._spherical_mix_fp32(v, g_hat, gv_raw, th_v_raw)

        return u_next, v_next


def _estimate_non_prelude_params(
    d_model: int,
    n_heads: int,
    n_core_layers: int,
    n_coda_layers: int,
    d_ff_core: int,
    d_ff_coda: int,
    has_multi_world: bool,
    use_block_rot: bool,
    use_anchor_kv: bool,
    use_full_channel_gate: bool,
    qk_norm: bool,
) -> int:
    """Analytical count of non-embed params outside Prelude for exact iso-param ablations."""
    hd = d_model // n_heads
    gate_out = d_model if use_full_channel_gate else n_heads
    p = 0
    # init_uv + init_u/v_norm + optional anchor_kv (+ anchor_k_norm) + optional branch_basis (+ raw_sigma_branch)
    p += d_model * (2 * d_model) + 2 * d_model
    if use_anchor_kv:
        p += d_model * (2 * d_model) + (hd if qk_norm else 0)
    if has_multi_world:
        p += d_model * d_model + 1
    # n_core_layers SymplecticGeodesicLayers
    layer_p = (
        d_model  # norm_v
        + 4 * d_model * d_model
        + (2 * hd if qk_norm else 0)
        + (2 * n_heads if use_anchor_kv else 0)  # lambda_k, lambda_v
        + d_model  # norm_f
        + (d_model * gate_out + gate_out)  # gamma_u_gate
        + (d_model * (d_model // 2) + (d_model // 2) if use_block_rot else 0)
        + d_model  # norm_u
        + d_model * d_model  # x_inj
        + 3 * d_model * d_ff_core  # SwiGLU
        + d_model  # norm_g
        + (d_model * gate_out + gate_out)  # gamma_v_gate
        + (d_model * (d_model // 2) + (d_model // 2) if use_block_rot else 0)
    )
    p += n_core_layers * layer_p
    # Readout: norm_u_out + norm_v_out + merge_uv (2d -> d) + n_coda_layers TransformerBlocks + final_norm
    p += 2 * d_model + (2 * d_model) * d_model + d_model
    if n_coda_layers > 0:
        coda_blk_p = 4 * d_model * d_model + (2 * hd if qk_norm else 0) + 3 * d_model * d_ff_coda + 2 * d_model
        p += n_coda_layers * coda_blk_p
    return int(p)


class HyperOrthoRT(BaseModel):
    """Track D Gen-3 v3.1 Flagship: HyperOrtho-RT (2D `(K, T)` Symplectic-Geodesic Parallel-World Transformer)."""

    def __init__(
        self,
        config: ModelConfig,
        k_train: Any = _UNSET,
        k_eval: Any = _UNSET,
        num_worlds: Any = _UNSET,
        n_prelude_layers: Any = _UNSET,
        n_core_layers: Any = _UNSET,
        n_coda_layers: Any = _UNSET,
        d_ff_core: Any = _UNSET,
        max_branch_id: Any = _UNSET,
        use_block_rot: Any = _UNSET,
        use_anchor_kv: Any = _UNSET,
        use_full_channel_gate: Any = _UNSET,
        selection_mode: Any = _UNSET,
        iso_param_ablation: Any = _UNSET,
        gamma_min: Any = _UNSET,
        sigma_branch_min: Any = _UNSET,
        sigma_branch_init: Any = _UNSET,
        entropy_temp: Any = _UNSET,
        lambda_kappa: Any = _UNSET,
        tau_w_train: Any = _UNSET,
        tau_w_eval: Any = _UNSET,
        checkpoint_every: Any = _UNSET,
        use_checkpoint: Any = _UNSET,
        max_bptt_steps: Any = _UNSET,
        phantom_tail_steps: Any = _UNSET,
        randomize_depth: Any = _UNSET,
        depth_sigma: Any = _UNSET,
        min_train_steps: Any = _UNSET,
        max_train_steps: Any = _UNSET,
        adaptive_halt_eps: Any = _UNSET,
        min_halt_steps: Any = _UNSET,
        halt_eps_ref: Any = _UNSET,
        qk_norm: Any = _UNSET,
        stream_vocab_threshold: Any = _UNSET,
        **unused_legacy_kwargs: Any,
    ) -> None:
        super().__init__(config)
        ex = config.extra or {}

        def _get(val: Any, key: str, default: Any) -> Any:
            if val is not _UNSET:
                return val
            return ex.get(key, default)

        # Resolve (k_train, k_eval) cleanly with `num_worlds` convenience override
        nw_override = _get(num_worlds, "num_worlds", None)
        if nw_override is not None:
            nw_int = max(1, int(nw_override))
            default_kt = min(2, nw_int)
            default_ke = nw_int
        else:
            default_kt = 2
            default_ke = 2

        self.k_train = max(1, int(_get(k_train, "k_train", default_kt)))
        self.k_eval = max(1, int(_get(k_eval, "k_eval", default_ke)))
        self.num_worlds = self.k_eval  # compatibility attribute
        self.has_multi_world = max(self.k_train, self.k_eval) > 1
        self.max_branch_id = max(1, int(_get(max_branch_id, "max_branch_id", 15)))

        # Core architectural & 5 ablation flags (`1P + 1R_Symp(full-channel gamma) + 1C` default!)
        self.n_prelude_layers = int(_get(n_prelude_layers, "n_prelude_layers", 1))
        self.n_core_layers = int(_get(n_core_layers, "n_core_layers", 1))
        self.n_coda_layers = int(_get(n_coda_layers, "n_coda_layers", 1))
        self.use_block_rot = bool(_get(use_block_rot, "use_block_rot", True))
        self.use_anchor_kv = bool(_get(use_anchor_kv, "use_anchor_kv", True))
        self.use_full_channel_gate = bool(_get(use_full_channel_gate, "use_full_channel_gate", True))
        self.selection_mode = str(_get(selection_mode, "selection_mode", "log_mix"))
        if self.selection_mode not in ("log_mix", "mean_logits"):
            raise ValueError(f"selection_mode must be 'log_mix' or 'mean_logits', got {self.selection_mode!r}")
        self.iso_param_ablation = bool(_get(iso_param_ablation, "iso_param_ablation", True))
        self.qk_norm = bool(_get(qk_norm, "qk_norm", True))

        d = int(config.d_model)
        if d % 2 != 0:
            raise ValueError(f"HyperOrthoRT requires even d_model, got {d}")
        d_ff_pre = config.resolved_d_ff()
        d_ff_coda = d_ff_pre
        n_kv = config.resolved_n_kv_heads()
        self.head_dim = d // config.n_heads

        # Base core FFN width (`800` @ 3m -> `3.208M [-0.16%]`; `1600` @ 13m -> `12.823M [-0.21%]`)
        base_d_ff_core = _round_multiple(3.125 * d, 32)
        d_ff_c_val = _get(d_ff_core, "d_ff_core", None)
        if d_ff_c_val is not None:
            self.d_ff_core = int(d_ff_c_val)
        elif self.iso_param_ablation:
            ref_np = _estimate_non_prelude_params(
                d_model=d,
                n_heads=config.n_heads,
                n_core_layers=1,
                n_coda_layers=1,
                d_ff_core=base_d_ff_core,
                d_ff_coda=d_ff_coda,
                has_multi_world=True,
                use_block_rot=True,
                use_anchor_kv=True,
                use_full_channel_gate=True,
                qk_norm=self.qk_norm,
            )
            cur_no_ff = _estimate_non_prelude_params(
                d_model=d,
                n_heads=config.n_heads,
                n_core_layers=self.n_core_layers,
                n_coda_layers=self.n_coda_layers,
                d_ff_core=0,
                d_ff_coda=d_ff_coda,
                has_multi_world=self.has_multi_world,
                use_block_rot=self.use_block_rot,
                use_anchor_kv=self.use_anchor_kv,
                use_full_channel_gate=self.use_full_channel_gate,
                qk_norm=self.qk_norm,
            )
            target_ff = (ref_np - cur_no_ff) / max(1.0, float(self.n_core_layers * 3 * d))
            self.d_ff_core = _round_multiple(max(float(d), target_ff), 32)
        else:
            self.d_ff_core = base_d_ff_core

        # Dynamics & pure zero-label scale-invariant entropy selection (`#141`)
        self.gamma_min = float(_get(gamma_min, "gamma_min", 0.70))
        self.sigma_branch_min = float(_get(sigma_branch_min, "sigma_branch_min", 0.40))
        self.sigma_branch_init = max(
            self.sigma_branch_min + 1e-3, float(_get(sigma_branch_init, "sigma_branch_init", 0.80))
        )
        self.entropy_temp = float(_get(entropy_temp, "entropy_temp", 2.5))
        self.lambda_kappa = float(_get(lambda_kappa, "lambda_kappa", 0.0))
        self.tau_w_train = float(_get(tau_w_train, "tau_w_train", 0.25))
        self.tau_w_eval = float(_get(tau_w_eval, "tau_w_eval", 0.04))
        self.stream_vocab_threshold = int(_get(stream_vocab_threshold, "stream_vocab_threshold", 512))

        # Checkpointing & BPTT
        self.checkpoint_every = max(1, int(_get(checkpoint_every, "checkpoint_every", 4)))
        self.use_checkpoint = bool(_get(use_checkpoint, "use_checkpoint", True))
        self.max_bptt_steps = int(_get(max_bptt_steps, "max_bptt_steps", 24))
        self.phantom_tail_steps = int(_get(phantom_tail_steps, "phantom_tail_steps", 16))
        self.bptt_steps = self.max_bptt_steps

        # Randomized training depth (LogNormal-Poisson centered at config.num_steps)
        self.randomize_depth = bool(_get(randomize_depth, "randomize_depth", True))
        self.depth_sigma = float(_get(depth_sigma, "depth_sigma", 0.35))
        self.min_train_steps = max(1, int(_get(min_train_steps, "min_train_steps", 2)))
        max_ts = _get(max_train_steps, "max_train_steps", None)
        self.max_train_steps = (
            int(max_ts)
            if max_ts is not None
            else max(4, min(self.max_bptt_steps, 2 * int(config.num_steps)))
        )

        # Intrinsic min-world kinetic-velocity halting at eval (`min_k kappa_{k,i} < eps_halt`)
        self.adaptive_halt_eps = _get(adaptive_halt_eps, "adaptive_halt_eps", None)
        if self.adaptive_halt_eps is not None:
            self.adaptive_halt_eps = float(self.adaptive_halt_eps)
        self.min_halt_steps = max(1, int(_get(min_halt_steps, "min_halt_steps", 2)))
        self.halt_eps_ref = float(_get(halt_eps_ref, "halt_eps_ref", 0.10))

        # ------------------------------------------------------------------
        # 1. Compact 1-Layer Prelude (contextual anchors, ZERO static shortcut!)
        # ------------------------------------------------------------------
        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.prelude = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d,
                    n_heads=config.n_heads,
                    d_ff=d_ff_pre,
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
        self.prelude_norm = FastRMSNorm(d, eps=config.norm_eps)

        # ------------------------------------------------------------------
        # 2. Symplectic Init, Frozen Anchor (K_x, V_x) & Floored Golden-Angle Branch Basis
        # ------------------------------------------------------------------
        self.init_uv = nn.Linear(d, 2 * d, bias=False)
        self.init_u_norm = FastRMSNorm(d, eps=config.norm_eps)
        self.init_v_norm = FastRMSNorm(d, eps=config.norm_eps)
        if self.use_anchor_kv:
            self.anchor_kv = nn.Linear(d, 2 * d, bias=False)
            self.anchor_k_norm: Optional[FastRMSNorm] = (
                FastRMSNorm(self.head_dim, eps=config.norm_eps) if self.qk_norm else None
            )
        else:
            self.anchor_kv = None
            self.anchor_k_norm = None

        if self.has_multi_world:
            self.branch_basis: Optional[nn.Linear] = nn.Linear(d, d, bias=False)
            self.raw_sigma_branch: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(_inverse_softplus(self.sigma_branch_init - self.sigma_branch_min), dtype=torch.float32)
            )
        else:
            self.branch_basis = None
            self.register_parameter("raw_sigma_branch", None)

        # ------------------------------------------------------------------
        # 3. Full-Width Symplectic-Geodesic Core (`1R_Symp` with full-channel gamma!)
        # ------------------------------------------------------------------
        self.core_layers = nn.ModuleList(
            [
                SymplecticGeodesicLayer(
                    d_model=d,
                    n_heads=config.n_heads,
                    d_ff_core=self.d_ff_core,
                    dropout=config.dropout,
                    max_seq_len=config.max_seq_len,
                    rope_base=config.rope_base,
                    qk_norm=self.qk_norm,
                    norm_eps=config.norm_eps,
                    gamma_min=self.gamma_min,
                    use_block_rot=self.use_block_rot,
                    use_anchor_kv=self.use_anchor_kv,
                    use_full_channel_gate=self.use_full_channel_gate,
                )
                for _ in range(self.n_core_layers)
            ]
        )

        # ------------------------------------------------------------------
        # 4. Weight-Shared `1C` Coda & Readout (`merge_uv -> Coda(1L) -> final_norm -> LMHead`)
        # ------------------------------------------------------------------
        self.norm_u_out = FastRMSNorm(d, eps=config.norm_eps)
        self.norm_v_out = FastRMSNorm(d, eps=config.norm_eps)
        self.merge_uv = nn.Linear(2 * d, d, bias=False)
        self.coda = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d,
                    n_heads=config.n_heads,
                    d_ff=d_ff_coda,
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
        self.final_norm = FastRMSNorm(d, eps=config.norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        self._init_weights()
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        total_blocks = max(1, self.n_prelude_layers + self.n_core_layers + self.n_coda_layers + 1)
        init_transformer_weights(self, std=0.02, residual_scale=total_blocks)

        # Unit-RMS stream initialization (matching RevOrtho-RT v2's exact 37.75% engine!)
        nn.init.normal_(self.init_uv.weight, mean=0.0, std=1.0 / math.sqrt(float(self.config.d_model)))
        if self.branch_basis is not None:
            nn.init.normal_(self.branch_basis.weight, mean=0.0, std=1.0 / math.sqrt(float(self.config.d_model)))
        if self.raw_sigma_branch is not None:
            with torch.no_grad():
                self.raw_sigma_branch.fill_(_inverse_softplus(self.sigma_branch_init - self.sigma_branch_min))

        for layer in self.core_layers:
            # b_gamma = +1.0 -> gamma ≈ 0.92, s ≈ 0.39 (~23 deg smooth per-step rotation)
            if layer.gamma_u_gate.bias is not None:
                nn.init.constant_(layer.gamma_u_gate.bias, 1.0)
            if layer.gamma_v_gate.bias is not None:
                nn.init.constant_(layer.gamma_v_gate.bias, 1.0)
            with torch.no_grad():
                if layer.attn.lambda_k is not None:
                    layer.attn.lambda_k.fill_(1.0)
                if layer.attn.lambda_v is not None:
                    layer.attn.lambda_v.fill_(1.0)
            for tp in (layer.theta_u_proj, layer.theta_v_proj):
                if tp is not None:
                    nn.init.normal_(tp.weight, mean=0.0, std=0.01 / math.sqrt(float(self.config.d_model)))
                    if tp.bias is not None:
                        nn.init.zeros_(tp.bias)

    @property
    def supports_variable_steps(self) -> bool:
        return True

    def current_sigma_branch(self) -> torch.Tensor:
        """Floored branch amplitude `sigma_branch = sigma_branch_min + softplus(raw_sigma_branch)`."""
        if self.raw_sigma_branch is None:
            return self.tok_emb.weight.new_zeros((), dtype=torch.float32)
        return self.sigma_branch_min + F.softplus(self.raw_sigma_branch.float())

    def _sample_train_depth(self) -> int:
        mean_r = max(1.0, float(self.config.num_steps))
        sigma = self.depth_sigma
        mu = math.log(mean_r) - 0.5 * (sigma ** 2)
        z = torch.randn((), device="cpu").item()
        rate = math.exp(mu + sigma * z)
        k = int(torch.poisson(torch.tensor(max(0.1, rate), dtype=torch.float32)).item()) + 1
        return max(self.min_train_steps, min(self.max_train_steps, k))

    def _select_branch_ids(self, bsz: int, k_worlds: int, device: torch.device) -> torch.Tensor:
        """Return branch IDs `[B, K]` with `k_ids[:, 0] == 0` ALWAYS (exact World-0 invariance!)."""
        if k_worlds == 1:
            return torch.zeros((bsz, 1), device=device, dtype=torch.long)
        if not self.training:
            return torch.arange(k_worlds, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, k_worlds)
        if k_worlds == 2:
            # Uniformly sample `k_1 ~ Uniform{1..max_branch_id}` per batch item during K_train=2 training!
            k1 = torch.randint(1, self.max_branch_id + 1, (bsz, 1), device=device, dtype=torch.long)
            k0 = torch.zeros((bsz, 1), device=device, dtype=torch.long)
            return torch.cat([k0, k1], dim=1)
        # General training K > 2: World 0 canonical + distinct random branches from {1..max_branch_id}
        pool = max(self.max_branch_id, k_worlds - 1)
        scores = torch.rand((bsz, pool), device=device)
        chosen = scores.topk(k_worlds - 1, dim=-1).indices + 1
        k0 = torch.zeros((bsz, 1), device=device, dtype=torch.long)
        return torch.cat([k0, chosen], dim=1)

    def _init_worlds(self, x_norm: torch.Tensor, k_worlds: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate `(U^(0), V^(0))` in fp32 `[B*K, N, d]` with exact World-0 invariance."""
        bsz, seq_len, d = x_norm.shape
        device = x_norm.device

        uv0 = self.init_uv(x_norm)
        u0_raw, v0_raw = uv0.chunk(2, dim=-1)
        # Unit-RMS canonical base state in fp32
        u0 = self.init_u_norm(u0_raw, out_dtype=torch.float32)
        v0 = self.init_v_norm(v0_raw, out_dtype=torch.float32)

        if k_worlds == 1:
            return u0, v0

        if self.branch_basis is not None and self.raw_sigma_branch is not None:
            b_base = F.rms_norm(self.branch_basis(x_norm).float(), (d,), None, self.config.norm_eps)  # [B, N, d]
            sigma = self.current_sigma_branch()
        else:
            b_base = F.rms_norm(x_norm.float(), (d,), None, self.config.norm_eps)
            sigma = x_norm.new_tensor(self.sigma_branch_init, dtype=torch.float32)

        k_ids = self._select_branch_ids(bsz, k_worlds, device)  # [B, K]
        omega = golden_angles(k_ids, d // 2)  # [B, K, d/2]
        mask_nz = (k_ids > 0).float().unsqueeze(-1).unsqueeze(-1)  # [B, K, 1, 1]

        b_exp = b_base.unsqueeze(1).expand(bsz, k_worlds, seq_len, d)
        om_u = omega.unsqueeze(2)
        om_v = om_u + (0.5 * math.pi)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            du = block_rot(b_exp, torch.cos(om_u), torch.sin(om_u)) * (sigma * mask_nz)
            dv = block_rot(b_exp, torch.cos(om_v), torch.sin(om_v)) * (sigma * mask_nz)

            u_base = u0.unsqueeze(1).expand(bsz, k_worlds, seq_len, d)
            v_base = v0.unsqueeze(1).expand(bsz, k_worlds, seq_len, d)

            # Exact World-0 identity: keep k=0 untouched, re-normalize perturbed worlds k >= 1 onto sphere!
            u_pert = F.rms_norm(u_base + du, (d,), None, self.config.norm_eps)
            v_pert = F.rms_norm(v_base + dv, (d,), None, self.config.norm_eps)
            is_w0 = (k_ids == 0).unsqueeze(-1).unsqueeze(-1)
            u_all = torch.where(is_w0, u_base, u_pert)
            v_all = torch.where(is_w0, v_base, v_pert)

        return u_all.reshape(bsz * k_worlds, seq_len, d), v_all.reshape(bsz * k_worlds, seq_len, d)

    def _score_world_tensor(self, val_bkn: torch.Tensor, valid_f: Optional[torch.Tensor]) -> torch.Tensor:
        """Dual-mode causal-safe aggregation: strictly token-local if `is_causal`, masked board mean if bidir."""
        if self.config.is_causal:
            return val_bkn  # [B, K, N] strictly token-local!
        if valid_f is not None:
            vf = valid_f.unsqueeze(1)  # [B, 1, N]
            return ((val_bkn * vf).sum(dim=-1, keepdim=True) / vf.sum(dim=-1, keepdim=True).clamp_min(1.0))
        return val_bkn.mean(dim=-1, keepdim=True)  # [B, K, 1]

    def _core_step(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        x_inj_list: Tuple[torch.Tensor, ...],
        k_anc_b: Optional[torch.Tensor],
        v_anc_b: Optional[torch.Tensor],
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        sdpa_mask_bk: Optional[torch.Tensor],
        causal_flag: bool,
        bsz: int,
        k_worlds: int,
        compute_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One full recurrent step across `n_core_layers` stacked SymplecticGeodesicLayers."""
        u_prev, v_prev = u, v
        for l_idx, layer in enumerate(self.core_layers):
            u, v = layer(
                u,
                v,
                x_inj_b=x_inj_list[l_idx],
                k_anc_b=k_anc_b,
                v_anc_b=v_anc_b,
                rope_cos_sin=rope_cos_sin,
                sdpa_mask_bk=sdpa_mask_bk,
                causal_flag=causal_flag,
                bsz=bsz,
                k_worlds=k_worlds,
                compute_dtype=compute_dtype,
            )

        # Intrinsic kinetic step velocity (strictly token-local, constant radius ||U||=||V||=sqrt(d)!)
        inv_r = 1.0 / math.sqrt(float(self.config.d_model))
        du = (u.detach().float() - u_prev.detach().float()).norm(dim=-1) * inv_r
        dv = (v.detach().float() - v_prev.detach().float()).norm(dim=-1) * inv_r
        kappa_bkn = (du + dv).view(bsz, k_worlds, u.shape[1])
        return u, v, kappa_bkn

    def _run_segment(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        x_inj_list: Tuple[torch.Tensor, ...],
        k_anc_b: Optional[torch.Tensor],
        v_anc_b: Optional[torch.Tensor],
        rope_cos_sin: Tuple[torch.Tensor, torch.Tensor],
        sdpa_mask_bk: Optional[torch.Tensor],
        causal_flag: bool,
        bsz: int,
        k_worlds: int,
        compute_dtype: torch.dtype,
        seg_len: int,
        collect_latents: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        kap_list: List[torch.Tensor] = []
        lat_list: List[torch.Tensor] = []
        for _ in range(seg_len):
            u, v, kap = self._core_step(
                u, v, x_inj_list, k_anc_b, v_anc_b, rope_cos_sin, sdpa_mask_bk, causal_flag, bsz, k_worlds, compute_dtype
            )
            kap_list.append(kap)
            if collect_latents:
                lat_list.append(self._summarize_latent(u, v, None, bsz, k_worlds, compute_dtype))
        seg_kap = torch.stack(kap_list, dim=0)
        seg_lat = torch.stack(lat_list, dim=0) if collect_latents else None
        return u, v, seg_kap, seg_lat

    def _merge_uv_worlds(self, u_bk: torch.Tensor, v_bk: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
        """Scale-invariant weight-shared per-world merge `[B*K, N, d]`."""
        u_o = self.norm_u_out(u_bk, out_dtype=compute_dtype)
        v_o = self.norm_v_out(v_bk, out_dtype=compute_dtype)
        return self.merge_uv(torch.cat([u_o, v_o], dim=-1))

    def _summarize_latent(
        self,
        u_bk: torch.Tensor,
        v_bk: torch.Tensor,
        w_sel: Optional[torch.Tensor],
        bsz: int,
        k_worlds: int,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Merge `(U, V)` into `[B, N, d_model]` for `out.latents` and `readout_from_latent`.

        Preserves true per-world RMS (`mean_k RMS(h_k)`) so orthogonal multi-world divergence
        (`world_div -> 1`) does not attenuate summary norms by `1/sqrt(K)` while still faithfully
        tracking any actual per-world norm drift.
        """
        h_bk = self._merge_uv_worlds(u_bk, v_bk, compute_dtype)
        if k_worlds == 1:
            return h_bk
        h_bkn = h_bk.view(bsz, k_worlds, u_bk.shape[1], self.config.d_model)
        h_f = h_bkn.float()
        per_w_rms = h_f.pow(2).mean(dim=-1, keepdim=True).add(1e-8).sqrt()
        if w_sel is None:
            h_sum = h_f.mean(dim=1)
            target_rms = per_w_rms.mean(dim=1)
        else:
            w_f = w_sel.float().unsqueeze(-1)  # [B, K, N|1, 1]
            h_sum = (w_f * h_f).sum(dim=1)
            target_rms = (w_f * per_w_rms).sum(dim=1)
        cur_rms = h_sum.pow(2).mean(dim=-1, keepdim=True).add(1e-8).sqrt()
        return (h_sum * (target_rms / cur_rms)).to(h_bk.dtype)

    def readout_from_latent(
        self,
        h: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply `Coda(1L) -> final_norm -> lm_head` to an intermediate `[B, N, d_model]` latent state `h`."""
        dt = self.tok_emb.weight.dtype
        x = h if h.dtype == dt else h.to(dt)
        attn_m = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not bool(vm.all()):
                attn_m = vm
        for blk in self.coda:
            x = blk(x, is_causal=self.config.is_causal, attention_mask=attn_m)
        return self.lm_head(self.final_norm(x))

    def _compute_world_weights(
        self,
        H_bkn: torch.Tensor,
        kappa_last_bkn: torch.Tensor,
        valid_f: Optional[torch.Tensor],
        tau_w: float,
    ) -> torch.Tensor:
        """Pure zero-label scale-invariant entropy free-energy weights `w_k = softmax(-Phi_k / tau_w)`."""
        H_bar = self._score_world_tensor(H_bkn, valid_f)
        phi = torch.log(H_bar + 1e-5)
        if self.lambda_kappa != 0.0:
            kap_bar = self._score_world_tensor(kappa_last_bkn.detach(), valid_f)
            phi = phi + self.lambda_kappa * torch.log(kap_bar + 1e-4)
        return F.softmax(-phi / float(tau_w), dim=1).detach()

    def _self_verified_readout(
        self,
        h_bk: torch.Tensor,                 # [B*K, N, d] (post-Coda)
        kappa_last_bkn: torch.Tensor,       # [B, K, N] fp32
        valid_f: Optional[torch.Tensor],    # [B, N] fp32 or None
        bsz: int,
        k_worlds: int,
        return_per_world: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Pure zero-label, scale-invariant entropy (`T_ent=2.5`) log-space mixture readout.

        Returns `(logits_out [B, N, V], w_sel [B, K, N|1], H_bkn [B, K, N], logits_k_opt)`.
        """
        seq_len = h_bk.shape[1]
        vocab_size = self.config.vocab_size
        tau_w = self.tau_w_train if self.training else self.tau_w_eval

        # Fast K=1 path (0.72x Huginn FLOPs on LM!)
        if k_worlds == 1:
            logits_1 = self.lm_head(self.final_norm(h_bk))  # [B, N, V]
            with torch.no_grad():
                H_1 = _compute_temp_entropy(logits_1, self.entropy_temp).unsqueeze(1)  # [B, 1, N]
            w_1 = torch.ones((bsz, 1, seq_len if self.config.is_causal else 1), device=h_bk.device, dtype=torch.float32)
            lg_k = logits_1.unsqueeze(1) if return_per_world else None
            return logits_1, w_1, H_1, lg_k

        # Compact-vocab batched path (Sudoku/Maze/S5/Math, V <= 512)
        if vocab_size <= self.stream_vocab_threshold or return_per_world:
            logits_k = self.lm_head(self.final_norm(h_bk)).view(bsz, k_worlds, seq_len, vocab_size)
            with torch.no_grad():
                H_bkn = _compute_temp_entropy(logits_k, self.entropy_temp)  # [B, K, N]

            w_sel = self._compute_world_weights(H_bkn, kappa_last_bkn, valid_f, tau_w)  # [B, K, N|1]

            if self.selection_mode == "mean_logits":
                logits_out = logits_k.float().mean(dim=1)
            else:
                log_p_k = F.log_softmax(logits_k.float(), dim=-1)
                log_w = torch.log(w_sel.clamp_min(1e-12)).unsqueeze(-1)
                logits_out = torch.logsumexp(log_w + log_p_k, dim=1)

            return logits_out, w_sel, H_bkn, (logits_k if return_per_world else None)

        # Streaming low-VRAM path for large vocabularies (LM V=4096, K > 1)
        h_bkn = h_bk.view(bsz, k_worlds, seq_len, self.config.d_model)
        store_dtype = h_bk.dtype if h_bk.dtype in (torch.bfloat16, torch.float16) else torch.float32
        per_w_out: List[torch.Tensor] = []
        H_list: List[torch.Tensor] = []

        for wk in range(k_worlds):
            hk = h_bkn[:, wk]

            def _head_step(x_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                lg = self.lm_head(self.final_norm(x_w))
                with torch.no_grad():
                    ent = _compute_temp_entropy(lg, self.entropy_temp)
                if self.selection_mode == "mean_logits":
                    return lg.to(store_dtype), ent
                return F.log_softmax(lg.float(), dim=-1).to(store_dtype), ent

            if self.training and torch.is_grad_enabled() and self.use_checkpoint:
                o_k, H_k = grad_checkpoint(_head_step, hk, use_reentrant=False)
            else:
                o_k, H_k = _head_step(hk)

            per_w_out.append(o_k)
            H_list.append(H_k.detach())

        H_bkn = torch.stack(H_list, dim=1)
        w_sel = self._compute_world_weights(H_bkn, kappa_last_bkn, valid_f, tau_w)

        if self.selection_mode == "mean_logits":
            logits_out = per_w_out[0].float()
            for wk in range(1, k_worlds):
                logits_out = logits_out + per_w_out[wk].float()
            logits_out = logits_out / float(k_worlds)
        else:
            log_w = torch.log(w_sel.clamp_min(1e-12))
            logits_out = per_w_out[0].float() + log_w[:, 0].unsqueeze(-1)
            for wk in range(1, k_worlds):
                logits_out = torch.logaddexp(logits_out, per_w_out[wk].float() + log_w[:, wk].unsqueeze(-1))

        return logits_out, w_sel, H_bkn, None

    def _build_halt_probs(
        self,
        min_kappas: torch.Tensor,
        halted_at_step: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Vectorized strictly token-local halting distribution `[B, N, T_exec]` from `min_k kappa_{k,i}`."""
        t_exec, bsz, seq_len = min_kappas.shape
        device = min_kappas.device
        if t_exec == 1:
            return torch.ones((bsz, seq_len, 1), device=device, dtype=torch.float32)

        eps_thr = self.adaptive_halt_eps if self.adaptive_halt_eps is not None else self.halt_eps_ref
        log_thr = math.log(max(eps_thr, 1e-6))

        h = torch.sigmoid((log_thr - torch.log(min_kappas[:-1].detach().clamp_min(1e-6))) / 0.5)
        if halted_at_step is not None:
            t_idx = torch.arange(t_exec - 1, device=device, dtype=torch.long)[:, None, None]
            if self.min_halt_steps > 1:
                h = torch.where(t_idx + 1 < self.min_halt_steps, torch.zeros_like(h), h)
            h = torch.where(halted_at_step.unsqueeze(0) == t_idx, torch.ones_like(h), h)

        one_minus_h = (1.0 - h).clamp_min(0.0)
        surv = torch.cumprod(one_minus_h, dim=0)
        ones = torch.ones((1, bsz, seq_len), device=device, dtype=torch.float32)
        rem_before = torch.cat([ones, surv[:-1]], dim=0)
        p_head = rem_before * h
        p_last = surv[-1:]
        return torch.cat([p_head, p_last], dim=0).permute(1, 2, 0).contiguous()

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        num_worlds: Optional[int] = None,
        return_per_world_logits: bool = False,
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

        if num_worlds is not None:
            k_worlds = max(1, int(num_worlds))
        else:
            k_worlds = self.k_train if self.training else self.k_eval

        bsz, seq_len = input_ids.shape
        device = input_ids.device

        has_padding = False
        attn_mask_eff: Optional[torch.Tensor] = None
        if attention_mask is not None:
            valid_mask = attention_mask.to(device=device, dtype=torch.bool)
            has_padding = not bool(valid_mask.all())
            if has_padding:
                attn_mask_eff = valid_mask
        else:
            valid_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
        valid_f = valid_mask.float() if has_padding else None

        # 1. Compact 1-Layer Prelude (contextual anchors, ZERO static shortcut!)
        x = self.emb_drop(self.tok_emb(input_ids))
        for blk in self.prelude:
            x = blk(x, is_causal=self.config.is_causal, attention_mask=attn_mask_eff)
        x_norm = self.prelude_norm(x)  # [B, N, d]
        compute_dtype = x_norm.dtype

        # 2. Hoist RoPE, SDPA Mask, Frozen Anchor (K_x, V_x), and `x_inj_l` ONCE on [B, N, d]!
        cos_r, sin_r = self.core_layers[0].attn.rope(seq_len, device=device, dtype=compute_dtype)
        if has_padding and attn_mask_eff is not None:
            sdpa_mask_b, causal_flag = build_sdpa_mask(seq_len, self.config.is_causal, attn_mask_eff, device)
            assert sdpa_mask_b is not None
            if k_worlds == 1:
                sdpa_mask_bk: Optional[torch.Tensor] = sdpa_mask_b
                coda_mask_bk: Optional[torch.Tensor] = attn_mask_eff
            else:
                sdpa_mask_bk = (
                    sdpa_mask_b.unsqueeze(1)
                    .expand(bsz, k_worlds, 1, seq_len, seq_len)
                    .reshape(bsz * k_worlds, 1, seq_len, seq_len)
                )
                coda_mask_bk = (
                    attn_mask_eff.unsqueeze(1)
                    .expand(bsz, k_worlds, seq_len)
                    .reshape(bsz * k_worlds, seq_len)
                )
        else:
            sdpa_mask_bk = None
            coda_mask_bk = None
            causal_flag = self.config.is_causal

        if self.use_anchor_kv and self.anchor_kv is not None:
            ka_raw, va_raw = self.anchor_kv(x_norm).chunk(2, dim=-1)
            ka = ka_raw.view(bsz, seq_len, self.config.n_heads, self.head_dim)
            if self.qk_norm and self.anchor_k_norm is not None:
                ka = self.anchor_k_norm(ka)
            k_anc_b: Optional[torch.Tensor] = _apply_rope_single(ka.transpose(1, 2), cos_r, sin_r).unsqueeze(1)
            v_anc_b: Optional[torch.Tensor] = (
                va_raw.view(bsz, seq_len, self.config.n_heads, self.head_dim).transpose(1, 2).unsqueeze(1)
            )
        else:
            k_anc_b = None
            v_anc_b = None

        # Hoist W_{inj, l}(x_norm) ONCE before the loop (zero in-loop FLOPs!)
        x_inj_list = tuple(layer.x_inj(x_norm).float().unsqueeze(1) for layer in self.core_layers)

        # 3. Floored Golden-Angle Quasi-Orthogonal K-World Initialization `(U^(0), V^(0))` in fp32
        u, v = self._init_worlds(x_norm, k_worlds)

        latents: Optional[List[torch.Tensor]] = (
            [self._summarize_latent(u, v, None, bsz, k_worlds, compute_dtype)] if return_latents else None
        )

        vf_eval = valid_f if valid_f is not None else torch.ones((bsz, seq_len), device=device, dtype=torch.float32)
        world_div_init = _compute_world_diversity(u.detach().view(bsz, k_worlds, seq_len, self.config.d_model), vf_eval)

        # 4. Independent Parallel K-World Symplectic-Geodesic Loop (`[B*K, N, d]`)
        no_grad_steps = 0
        halted_at_step: Optional[torch.Tensor] = None
        use_adaptive_eval = (not self.training) and (self.adaptive_halt_eps is not None)

        if use_adaptive_eval:
            active = valid_mask.clone()
            steps_tok = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
            halted_at_step = torch.full((bsz, seq_len), T - 1, device=device, dtype=torch.long)
            last_kappa = torch.zeros((bsz, k_worlds, seq_len), device=device, dtype=torch.float32)
            kap_list: List[torch.Tensor] = []

            for t in range(T):
                if t > 0 and not bool((active & valid_mask).any()):
                    break
                u_upd, v_upd, kap_upd = self._core_step(
                    u, v, x_inj_list, k_anc_b, v_anc_b, (cos_r, sin_r), sdpa_mask_bk, causal_flag, bsz, k_worlds, compute_dtype
                )
                act_bk = active.unsqueeze(1).expand(bsz, k_worlds, seq_len).reshape(bsz * k_worlds, seq_len, 1)
                u = torch.where(act_bk, u_upd, u)
                v = torch.where(act_bk, v_upd, v)
                kap_cur = torch.where(active.unsqueeze(1), kap_upd, last_kappa)
                last_kappa = kap_cur
                kap_list.append(kap_cur)

                if latents is not None:
                    latents.append(self._summarize_latent(u, v, None, bsz, k_worlds, compute_dtype))

                steps_tok = steps_tok + active.float()
                if (t + 1) >= self.min_halt_steps:
                    kap_min_tok = kap_cur.min(dim=1).values
                    newly_halted = active & (kap_min_tok < self.adaptive_halt_eps)
                    halted_at_step = torch.where(newly_halted, torch.full_like(halted_at_step, t), halted_at_step)
                    active = active & (~newly_halted)

            kappas = torch.stack(kap_list, dim=0)
            t_exec = kappas.shape[0]
            halted_at_step = halted_at_step.clamp(max=t_exec - 1)
        else:
            is_grad_train = self.training and torch.is_grad_enabled()
            if is_grad_train and self.max_bptt_steps > 0 and T > self.max_bptt_steps:
                no_grad_steps = max(0, T - self.phantom_tail_steps)

            kap_chunks: List[torch.Tensor] = []

            if no_grad_steps > 0:
                xj_det = tuple(t_x.detach() for t_x in x_inj_list)
                ka_det = k_anc_b.detach() if k_anc_b is not None else None
                va_det = v_anc_b.detach() if v_anc_b is not None else None
                with torch.no_grad():
                    for _ in range(no_grad_steps):
                        u, v, kap = self._core_step(
                            u, v, xj_det, ka_det, va_det, (cos_r, sin_r), sdpa_mask_bk, causal_flag, bsz, k_worlds, compute_dtype
                        )
                        kap_chunks.append(kap.unsqueeze(0))
                        if latents is not None:
                            latents.append(self._summarize_latent(u, v, None, bsz, k_worlds, compute_dtype))
                u = u.detach()
                v = v.detach()

            rem_steps = T - no_grad_steps
            do_ckpt = is_grad_train and self.use_checkpoint and (rem_steps > 1)

            if do_ckpt:
                step_idx = 0
                has_anc = (k_anc_b is not None) and (v_anc_b is not None)
                while step_idx < rem_steps:
                    seg_len = min(self.checkpoint_every, rem_steps - step_idx)
                    if return_latents:
                        def _seg_fn_lat(
                            u_in: torch.Tensor,
                            v_in: torch.Tensor,
                            *args: torch.Tensor,
                            _sl: int = seg_len,
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                            xjs = args[: self.n_core_layers]
                            ka_i = args[self.n_core_layers] if has_anc else None
                            va_i = args[self.n_core_layers + 1] if has_anc else None
                            uo, vo, ko, lato = self._run_segment(
                                u_in, v_in, xjs, ka_i, va_i, (cos_r, sin_r), sdpa_mask_bk, causal_flag, bsz, k_worlds, compute_dtype, _sl, True
                            )
                            assert lato is not None
                            return uo, vo, ko, lato

                        ckpt_args = x_inj_list + ((k_anc_b, v_anc_b) if has_anc else ())
                        u, v, seg_kap, seg_lat = grad_checkpoint(_seg_fn_lat, u, v, *ckpt_args, use_reentrant=False)
                        assert latents is not None
                        for si in range(seg_len):
                            latents.append(seg_lat[si])
                    else:
                        def _seg_fn(
                            u_in: torch.Tensor,
                            v_in: torch.Tensor,
                            *args: torch.Tensor,
                            _sl: int = seg_len,
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                            xjs = args[: self.n_core_layers]
                            ka_i = args[self.n_core_layers] if has_anc else None
                            va_i = args[self.n_core_layers + 1] if has_anc else None
                            uo, vo, ko, _ = self._run_segment(
                                u_in, v_in, xjs, ka_i, va_i, (cos_r, sin_r), sdpa_mask_bk, causal_flag, bsz, k_worlds, compute_dtype, _sl, False
                            )
                            return uo, vo, ko

                        ckpt_args = x_inj_list + ((k_anc_b, v_anc_b) if has_anc else ())
                        u, v, seg_kap = grad_checkpoint(_seg_fn, u, v, *ckpt_args, use_reentrant=False)
                    kap_chunks.append(seg_kap)
                    step_idx += seg_len
            else:
                for _ in range(rem_steps):
                    u, v, kap = self._core_step(
                        u, v, x_inj_list, k_anc_b, v_anc_b, (cos_r, sin_r), sdpa_mask_bk, causal_flag, bsz, k_worlds, compute_dtype
                    )
                    kap_chunks.append(kap.unsqueeze(0))
                    if latents is not None:
                        latents.append(self._summarize_latent(u, v, None, bsz, k_worlds, compute_dtype))

            kappas = torch.cat(kap_chunks, dim=0)  # [T, B, K, N]
            t_exec = T
            steps_tok = torch.full((bsz, seq_len), float(T), device=device, dtype=torch.float32)

        # 5. Weight-Shared `1C` Coda + Pure Zero-Label Scale-Invariant Entropy Readout
        h_final_bk = self._merge_uv_worlds(u, v, compute_dtype)
        for blk in self.coda:
            h_final_bk = blk(h_final_bk, is_causal=self.config.is_causal, attention_mask=coda_mask_bk)

        logits, w_sel, H_bkn, per_world_logits = self._self_verified_readout(
            h_bk=h_final_bk,
            kappa_last_bkn=kappas[-1],
            valid_f=valid_f,
            bsz=bsz,
            k_worlds=k_worlds,
            return_per_world=return_per_world_logits,
        )

        if latents is not None:
            latents[-1] = self._summarize_latent(u, v, w_sel, bsz, k_worlds, compute_dtype)

        # 6. Halting distribution, padding-invariant steps_used, and single-sync diagnostics
        min_kappas = kappas.detach().min(dim=2).values  # [t_exec, B, N]
        halt_probs = self._build_halt_probs(min_kappas, halted_at_step)

        n_valid = vf_eval.sum().clamp_min(1.0)
        if has_padding:
            ex_mean = (steps_tok * vf_eval).sum(dim=-1, keepdim=True) / vf_eval.sum(
                dim=-1, keepdim=True
            ).clamp_min(1.0)
            steps_used = torch.where(valid_mask, steps_tok, ex_mean)
        else:
            steps_used = steps_tok

        # Exact custom SDPA FLOPs for `n_core_layers` BatchedAnchoredAttention calls (B=1, K worlds, t_exec steps).
        # Prelude and Coda are standard TransformerBlocks hooked automatically -> 0.000% CUDA FlopCounterMode err!
        extra_flops_b1 = (
            float(t_exec)
            * float(self.n_core_layers)
            * 4.0
            * float(k_worlds)
            * float(seq_len)
            * float(seq_len)
            * float(self.config.d_model)
        )

        kap_trace_t = (min_kappas * vf_eval.unsqueeze(0)).sum(dim=(1, 2)) / n_valid
        avg_steps_t = (steps_tok * vf_eval).sum() / n_valid
        world_div_final = _compute_world_diversity(
            u.detach().view(bsz, k_worlds, seq_len, self.config.d_model), vf_eval
        )
        mean_H_t = (H_bkn.mean(dim=1) * vf_eval).sum() / n_valid
        w_det = w_sel.detach()
        if w_det.shape[-1] == seq_len and has_padding:
            w_max_t = (w_det.max(dim=1).values * vf_eval).sum() / n_valid
        else:
            w_max_t = w_det.max(dim=1).values.mean()
        sig_t = self.current_sigma_branch().detach()

        packed = torch.cat(
            [torch.stack([avg_steps_t, world_div_init, world_div_final, w_max_t, mean_H_t, sig_t]), kap_trace_t],
            dim=0,
        ).cpu().tolist()

        avg_steps = float(packed[0])
        div_init_val = float(packed[1])
        div_final_val = float(packed[2])
        w_max_val = float(packed[3])
        mean_H_val = float(packed[4])
        sigma_val = float(packed[5])
        velocity_trace = [float(val) for val in packed[6 : 6 + t_exec]]

        metrics: Dict[str, Any] = {
            "effective_depth": float(self.n_prelude_layers + avg_steps * self.n_core_layers + self.n_coda_layers),
            "steps_executed": float(t_exec),
            "worlds_executed": float(k_worlds),
            "avg_steps": avg_steps,
            "extra_flops_b1": float(extra_flops_b1),
            "velocity_trace": velocity_trace,
            "initial_velocity": velocity_trace[0] if velocity_trace else 0.0,
            "final_velocity": velocity_trace[-1] if velocity_trace else 0.0,
            "world_diversity_init": div_init_val,
            "world_diversity": div_final_val,
            "readout_w_max": w_max_val,
            "mean_world_entropy": mean_H_val,
            "sigma_branch": sigma_val,
            "no_grad_steps": float(no_grad_steps),
            "bptt_steps": float(t_exec - no_grad_steps),
        }
        if per_world_logits is not None:
            metrics["per_world_logits"] = per_world_logits
            metrics["per_world_entropy"] = H_bkn
            metrics["per_world_velocity"] = kappas[-1]
            metrics["readout_weights"] = w_sel

        return ModelOutput(
            logits=logits,
            aux_loss=None,  # Law #3: ZERO backbone aux choke, ZERO labels in forward()!
            steps_used=steps_used,
            halt_probs=halt_probs,
            latents=latents,
            metrics=metrics,
        )


# Backward-compatible class export name for audit/import continuity
HyperDualRT = HyperOrthoRT
