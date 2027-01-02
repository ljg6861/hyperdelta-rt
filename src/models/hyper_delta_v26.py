"""HyperDelta-RT v2.6: Stale-Copying-Free O(N) / O(1)-State Recurrent Transformer for StateBench.

Builds directly on `HyperDelta-RT v2.5.1` clean-room upgrades (`head_o_norm`, `emb_scale_sqrt_d`,
`split_muon_qkv` compatibility, `long_overwrite` gate init, FlashAttention2 monotone-right-pad
fast path, Householder `beta in (0, 2)`, Law #7 Lyapunov-stable silent latent thinking depth `T`,
and Golden-Angle parallel worlds `K`), while directly curing the BabyLM Wave 1-6 stale-copying
collapse (where long-window unweighted `RoPE (W=512)` lowered PPL `145->135` while collapsing
Entity Tracking `20.05->15.26` by pulling stale pre-update bindings and starving `H-DeltaScan` of
gradient).

Four clean architectural modes (`attn_mode`):
  1. `pure_delta`:    Pure `H-DeltaScan` (zero attention branch) — 100% `O(N)` compute, strictly
                      `O(1)` streaming state, zero stale-copying shortcut.
  2. `horizon_split`: Short-window local attention (`W <= 64`, default `W=32`) + Long-Overwrite
                      `H-DeltaScan` — preserves sharp local syntax while structurally blocking
                      long-range stale verbatim copying.
  3. `delta_veto`:    Surprise-Vetoed Cross-Branch Gating — dynamically attenuates the attention
                      branch (post-`attn_o_norm`, pre-`o_proj`) using `delta_norm` from
                      `H-DeltaScan` whenever a high-surprise state overwrite fires, with learnable
                      per-head threshold, scale, temperature, head-mixing, and logged veto stats.
  4. `rope_w512`:     Control matching `v2.5.1` long-window RoPE (`W=512`) stale-copying baseline.

Mechanistic ablation switches built directly into `HyperDeltaV26Config`:
  - `beta_max: float = 2.0` (`2.0` = Householder negative eigenvalues `beta in (0, 2)` vs `1.0` =
    positive-only Vanilla GDN `beta in (0, 1)`),
  - `thinking_steps: int = 1` (runtime-overrideable `T = 1, 2, 4, 8, 16+` at eval time),
  - `use_lyapunov_brake: bool = True` (Law #7 autonomous Lyapunov contraction brake toggle),
  - `num_worlds: int = 1` (Golden-Angle orthogonal parallel latent worlds `K`),
  - Full chunk-wise `forward_streaming(...)` and `prefill_streaming(...)` powered by
    `triton_h_deltascan_v26` for strictly `O(1)` persistent recurrent state `S` (and `O(W)` bounded
    local KV ring buffer if `W > 0`), supporting `64K-256K+` contexts with zero `O(N)` fp32
    buffers and `< 2 GiB` VRAM.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.common import BaseModel, ModelConfig, ModelOutput, SwiGLU, default_swiglu_hidden_dim, init_transformer_weights
from src.models.delta_workspace_rt import _FusedRMSNorm, _unit_sphere_rms
from src.models.hyper_delta_v2 import _inv_softplus_tensor
from src.models.hyper_delta_v21 import press_alibi_slopes
from src.models.hyper_delta_v23 import spectral_householder_gate_biases

from experiments.statebench.kernels.triton_h_deltascan_v26 import (
    is_triton_scan_enabled as _v26_triton_enabled,
    triton_h_deltascan_step,
    triton_h_deltascan_v26,
)

_PHI: float = 0.5 * (1.0 + math.sqrt(5.0))
VALID_ATTN_MODES = ("pure_delta", "horizon_split", "delta_veto", "rope_w512")


def _inv_softplus_scalar(y: float) -> float:
    y_c = max(1e-5, float(y))
    return float(math.log(math.expm1(y_c)))


def _logit_scalar(p: float) -> float:
    p_c = min(1.0 - 1e-5, max(1e-5, float(p)))
    return float(math.log(p_c / (1.0 - p_c)))


def _golden_angles(k_indices: torch.Tensor, half_dim: int, device: torch.device) -> torch.Tensor:
    j = torch.arange(1, half_dim + 1, device=device, dtype=torch.float64)
    k_dev = k_indices.to(device=device)
    k_f = k_dev.to(torch.float64).unsqueeze(-1)
    frac = torch.frac(k_f * j * _PHI)
    ang = (2.0 * frac - 1.0) * math.pi
    ang = torch.where(k_dev.unsqueeze(-1) == 0, torch.zeros_like(ang), ang)
    return ang.to(torch.float32)


def _apply_block_rot(u: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    u_even = u[..., 0::2]
    u_odd = u[..., 1::2]
    r_even = cos * u_even - sin * u_odd
    r_odd = sin * u_even + cos * u_odd
    return torch.stack((r_even, r_odd), dim=-1).flatten(-2)


def _compute_rope_cos_sin_offset(
    pos_offset: int,
    seq_len: int,
    head_dim: int,
    base: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact rotary `(cos, sin)` tables `[seq_len, dh // 2]` starting at `pos_offset`."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    inv_freq = 1.0 / (
        float(base) ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim))
    )
    t = torch.arange(int(pos_offset), int(pos_offset) + int(seq_len), device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs).to(dtype=dtype), torch.sin(freqs).to(dtype=dtype)


def _apply_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c = cos.view(1, 1, q.size(2), -1)
    s = sin.view(1, 1, q.size(2), -1)
    return _apply_block_rot(q, c, s), _apply_block_rot(k, c, s)


def long_overwrite_gate_biases(
    n_heads: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Long-horizon surgical-overwrite H-DeltaScan gate init (`alpha in [0.818, 0.996]`)."""
    H = int(n_heads)
    if H <= 1:
        return (
            torch.tensor([4.5], device=device, dtype=dtype),
            torch.tensor([0.05], device=device, dtype=dtype),
        )
    return (
        torch.linspace(1.5, 5.5, H, device=device, dtype=dtype),
        torch.linspace(-0.4, 0.5, H, device=device, dtype=dtype),
    )


def _gentle_alibi_init_raw(n_rec_heads: int) -> torch.Tensor:
    n = int(n_rec_heads)
    if n <= 0:
        return torch.empty((0,), dtype=torch.float32)
    targets = torch.tensor([0.03], dtype=torch.float32) if n == 1 else torch.linspace(0.015, 0.06, n, dtype=torch.float32)
    return torch.log(torch.expm1(targets.clamp_min(1e-6)))


def resolve_v26_head_split(attn_mode: str, n_heads: int, delta_head_ratio: float = 0.5) -> Tuple[int, int]:
    """Resolve `(h_attn, h_delta)` deterministically for any `attn_mode`."""
    mode = str(attn_mode).strip().lower()
    H = int(n_heads)
    if mode == "pure_delta":
        if H < 1:
            raise ValueError(f"pure_delta requires n_heads >= 1, got {H}")
        return 0, H
    if H < 2:
        raise ValueError(f"Hybrid attn_mode='{mode}' requires n_heads >= 2, got {H}")
    r = float(delta_head_ratio)
    if r <= 0.0 or r >= 1.0:
        raise ValueError(f"delta_head_ratio must be in (0, 1) for hybrid mode '{mode}', got {r}")
    h_delta = max(1, min(H - 1, int(math.floor(H * r + 1e-6))))
    h_attn = H - h_delta
    return h_attn, h_delta


def chunked_cross_entropy_loss(
    hidden: torch.Tensor,
    lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    loss_mask: Optional[torch.Tensor] = None,
    logit_softcap: float = 0.0,
    z_loss_weight: float = 0.0,
    chunk_tokens: int = 128,
    use_checkpoint: Optional[bool] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Memory-efficient token-chunked cross-entropy + optional softcap & z-loss for large vocabs (e.g. V=100,352).

    Never materializes the full `[B, N, V]` logits tensor: computes exact additive CE & z-loss in
    slices of `chunk_tokens`, matching full `F.cross_entropy` numerically in forward & backward.
    """
    orig_shape = hidden.shape[:-1]
    D = hidden.shape[-1]
    h_flat = hidden.reshape(-1, D)
    t_flat = targets.reshape(-1)
    if h_flat.size(0) != t_flat.size(0):
        raise ValueError(f"hidden token count {h_flat.size(0)} != targets token count {t_flat.size(0)}")
    m_flat = loss_mask.reshape(-1) if loss_mask is not None else None
    if m_flat is not None and m_flat.size(0) != t_flat.size(0):
        raise ValueError(f"loss_mask token count {m_flat.size(0)} != targets token count {t_flat.size(0)}")

    total_tok = h_flat.size(0)
    cs = max(1, int(chunk_tokens))
    do_ckpt = bool(torch.is_grad_enabled()) if use_checkpoint is None else bool(use_checkpoint and torch.is_grad_enabled())
    cap = float(logit_softcap)
    zw = float(z_loss_weight)

    ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
    z_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
    weight_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
    valid_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)

    for s in range(0, total_tok, cs):
        e = min(total_tok, s + cs)
        h_s = h_flat[s:e]
        t_s = t_flat[s:e]
        valid_s = t_s != int(ignore_index)
        w_s = (m_flat[s:e].to(dtype=torch.float32) * valid_s.float()) if m_flat is not None else valid_s.float()
        t_safe = torch.where(valid_s, t_s, torch.zeros_like(t_s))

        def _chunk_loss_fn(
            h_in: torch.Tensor,
            _t: torch.Tensor = t_safe,
            _w: torch.Tensor = w_s,
            _v: torch.Tensor = valid_s,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            raw = lm_head_fn(h_in).float()
            z_part = (
                (torch.logsumexp(raw, dim=-1).pow(2) * _v.float()).sum()
                if zw > 0.0
                else torch.zeros((), device=raw.device, dtype=torch.float32)
            )
            logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
            ce_part = (F.cross_entropy(logits, _t, reduction="none") * _w).sum()
            return ce_part, z_part

        if do_ckpt:
            ce_part, z_part = checkpoint(_chunk_loss_fn, h_s, use_reentrant=False)
        else:
            ce_part, z_part = _chunk_loss_fn(h_s)

        ce_sum = ce_sum + ce_part
        z_sum = z_sum + z_part
        weight_sum = weight_sum + w_s.sum()
        valid_sum = valid_sum + valid_s.float().sum()

    ce_loss = ce_sum / weight_sum.clamp_min(1.0)
    z_loss = (z_sum / valid_sum.clamp_min(1.0)) * zw if zw > 0.0 else None
    _ = orig_shape
    return ce_loss, z_loss


# =============================================================================
# 1. Configuration & Streaming State Dataclasses
# =============================================================================


@dataclass
class HyperDeltaV26Config:
    """Complete configuration for `HyperDeltaRTv26` including stale-copying cures & ablations."""

    vocab_size: int = 32768
    d_model: int = 512
    n_heads: int = 8
    d_ff: Optional[int] = None
    d_emb: Optional[int] = None  # Optional factorized tied embedding dim (e.g. 128 for V=100,352)
    n_prelude_layers: int = 1
    n_core_layers: int = 8
    n_coda_layers: int = 1
    max_seq_len: int = 4096
    pad_token_id: int = 0
    tie_embeddings: bool = True
    is_causal: bool = True
    norm_eps: float = 1e-6

    # Stale-copying architectural cures
    attn_mode: str = "horizon_split"  # "pure_delta" | "horizon_split" | "delta_veto" | "rope_w512"
    window_size: Optional[int] = None  # Defaults: 0 (pure_delta), 32 (horizon_split), 512 (delta_veto/rope_w512)
    delta_head_ratio: float = 0.5
    pos_encoding: str = "rope"  # "rope" | "alibi" | "rope_alibi"
    rope_base: float = 10000.0

    # Surprise-Vetoed Cross-Branch Gating (`attn_mode="delta_veto"`)
    veto_threshold_init: float = 0.75
    veto_temp_init: float = 0.50
    veto_scale_init: float = 0.80

    # Mechanistic ablation switches
    beta_max: float = 2.0  # 2.0 = Householder beta in (0, 2); 1.0 = positive-only GDN beta in (0, 1)
    n_householder: int = 1  # v2.7: Chained Householder reflections per token (1=standard, 2=rank-2 Cartan-Dieudonne SO(d)/3-cycles)
    b1_bias_init: Optional[float] = None  # v2.7.1: Sparse residual beta bias init for sub-steps j>=1 (e.g. -2.5 -> beta_1(0)~0.15)
    householder_layers: Optional[Tuple[int, ...]] = None  # v2.7.1: Global layer indices [0..L-1] using n_householder (others use k=1)
    thinking_steps: int = 1  # Default T (runtime-overrideable T=1, 2, 4, 8, 16+)
    input_inject_mode: bool = True  # v2.6.3: Non-collapsing input-injected latent recurrence (x_pre + inject(z))
    banach_contraction: bool = False  # v2.6.4: True convex Banach contraction e = delta_z - z; z_next = z + (g*brake)*e
    residual_core_mode: bool = True  # v2.6.2: Unbroken Pre-RMSNorm residual core + scale-invariant Lyapunov contraction
    use_lyapunov_brake: bool = True  # Law #7 autonomous Lyapunov stability brake
    lyapunov_r_max: float = 0.50  # v2.6.2/v2.6.3/v2.6.4: Relative step bound r_max in brake = 1 / sqrt(1 + (r / r_max)^2)
    lyapunov_eps: float = 0.10  # Legacy v2.6.0/v2.6.1 unit-sphere brake eps (used when residual_core_mode=False)
    lyapunov_power: int = 2
    recur_gate_bias_init: Optional[float] = None  # Defaults: 0.0 (input_inject/residual_core) | 1.5 (legacy False)
    clean_t0_core: bool = False
    num_worlds: int = 1  # Golden-Angle parallel worlds K
    k_train: Optional[int] = None
    k_eval: Optional[int] = None
    always_init_branch_gen: bool = False

    # v2.5.1 / v2.6.1 / v2.6.4 Clean-Room Upgrades
    head_o_norm: bool = True
    emb_scale_sqrt_d: bool = True
    delta_gate_init: str = "long_overwrite"  # "long_overwrite" | "spectral" | "default"
    use_dw_conv: bool = True
    prelude_dw_conv: bool = False  # v2.6.5: res_std-scaled k=3 dw_conv ONLY on prelude_blocks[0] (even when use_dw_conv=False)
    dw_conv_mode: str = "shared"  # "shared" | "delta_only"
    delta_qkv_conv_kernel: int = 4  # v2.6.1: Kaiming-init k=4 causal SiLU short conv directly on Branch B (Q,K,V); 0 disables
    use_delta_out_gate: bool = True  # v2.6.1: Branch B SiLU output gate `silu(delta_g_proj(x_in))` post-delta_o_norm
    use_qk_norm: bool = True
    qk_norm_attn: bool = True
    qk_norm_init: float = 1.0
    use_branch_norm: bool = True
    logit_softcap: float = 30.0
    dropout: float = 0.0
    emb_dropout: Optional[float] = None
    attn_dropout: Optional[float] = None
    z_loss_weight: float = 0.0

    # Scan, streaming, & training controls
    chunk_size: int = 64
    stream_chunk_tokens: int = 1024
    checkpoint_macro_tokens: Optional[int] = None
    triton_save_fp32: bool = False  # v2.6.4: Keep Triton backward saved A/S_all/W_all strictly fp32 in bf16 training
    t_train_min: int = 1
    t_train_max: Optional[int] = None
    depth_sigma: float = 0.35
    randomize_depth: bool = False
    gradient_checkpointing: bool = False
    branch_sigma_init: float = 0.20
    branch_sigma_min: float = 0.05
    max_branch_pool: int = 16
    tau_w_train: float = 0.5
    tau_w_eval: float = 0.5
    selection_mode: str = "entropy"
    stream_vocab_threshold: int = 4096
    stream_tok_chunk: int = 128

    # Optional extra metadata
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.attn_mode = str(self.attn_mode).strip().lower()
        if self.attn_mode not in VALID_ATTN_MODES:
            raise ValueError(f"attn_mode must be one of {VALID_ATTN_MODES}, got '{self.attn_mode}'")
        if not self.is_causal:
            raise ValueError("HyperDeltaRTv26 requires strictly causal modeling (is_causal=True)")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.d_emb is not None and int(self.d_emb) < 1:
            raise ValueError(f"d_emb must be None or >= 1, got {self.d_emb}")
        if self.n_prelude_layers < 0 or self.n_core_layers < 0 or self.n_coda_layers < 0:
            raise ValueError(
                f"Require n_prelude_layers>=0, n_core_layers>=0, n_coda_layers>=0, "
                f"got ({self.n_prelude_layers}, {self.n_core_layers}, {self.n_coda_layers})"
            )
        if (self.n_prelude_layers + self.n_core_layers + self.n_coda_layers) < 1:
            raise ValueError("Require at least 1 total block across prelude + core + coda")
        if self.beta_max <= 0.0 or self.beta_max > 2.0 + 1e-6:
            raise ValueError(f"beta_max must be in (0, 2], got {self.beta_max}")
        self.n_householder = int(self.n_householder)
        if self.n_householder < 1:
            raise ValueError(f"n_householder must be >= 1, got {self.n_householder}")
        self.b1_bias_init = float(self.b1_bias_init) if self.b1_bias_init is not None else None
        if self.householder_layers is not None:
            if isinstance(self.householder_layers, str):
                raw_hl = [int(x.strip()) for x in self.householder_layers.split(",") if x.strip()]
            else:
                raw_hl = [int(x) for x in self.householder_layers]
            total_L = int(self.n_prelude_layers) + int(self.n_core_layers) + int(self.n_coda_layers)
            for idx in raw_hl:
                if idx < 0 or idx >= total_L:
                    raise ValueError(
                        f"householder_layers index {idx} out of range [0, {total_L - 1}] "
                        f"(n_pre={self.n_prelude_layers}, n_core={self.n_core_layers}, n_coda={self.n_coda_layers})"
                    )
            self.householder_layers = tuple(sorted(set(raw_hl)))
        if self.thinking_steps < 1:
            raise ValueError(f"thinking_steps must be >= 1, got {self.thinking_steps}")
        if float(self.lyapunov_r_max) <= 0.0:
            raise ValueError(f"lyapunov_r_max must be > 0, got {self.lyapunov_r_max}")
        self.input_inject_mode = bool(self.input_inject_mode)
        self.banach_contraction = bool(self.banach_contraction)
        self.residual_core_mode = bool(self.residual_core_mode)
        self.triton_save_fp32 = bool(self.triton_save_fp32)
        self.prelude_dw_conv = bool(self.prelude_dw_conv)
        self.lyapunov_r_max = float(self.lyapunov_r_max)
        if self.num_worlds < 1:
            raise ValueError(f"num_worlds must be >= 1, got {self.num_worlds}")

        if self.attn_mode == "rope_w512":
            self.pos_encoding = "rope"
        self.pos_encoding = str(self.pos_encoding).strip().lower()
        if self.pos_encoding not in ("rope", "alibi", "rope_alibi"):
            raise ValueError(f"pos_encoding must be 'rope', 'alibi', or 'rope_alibi', got '{self.pos_encoding}'")
        if self.attn_mode != "pure_delta" and self.pos_encoding in ("rope", "rope_alibi"):
            if (self.d_model // self.n_heads) % 2 != 0:
                raise ValueError(f"RoPE requires even head_dim, got {self.d_model // self.n_heads}")

        self.delta_gate_init = str(self.delta_gate_init).strip().lower()
        if self.delta_gate_init not in ("long_overwrite", "spectral", "default"):
            raise ValueError(
                f"delta_gate_init must be 'long_overwrite', 'spectral', or 'default', got '{self.delta_gate_init}'"
            )
        self.dw_conv_mode = str(self.dw_conv_mode).strip().lower()
        if self.dw_conv_mode not in ("shared", "delta_only"):
            raise ValueError(f"dw_conv_mode must be 'shared' or 'delta_only', got '{self.dw_conv_mode}'")
        if int(self.delta_qkv_conv_kernel) < 0:
            raise ValueError(f"delta_qkv_conv_kernel must be >= 0, got {self.delta_qkv_conv_kernel}")
        self.delta_qkv_conv_kernel = int(self.delta_qkv_conv_kernel)
        self.use_delta_out_gate = bool(self.use_delta_out_gate)

        # Validate & resolve window_size per attn_mode
        w = self.resolved_window_size()
        if self.attn_mode == "pure_delta":
            if self.window_size is not None and int(self.window_size) != 0:
                raise ValueError(f"attn_mode='pure_delta' has no attention branch (window_size must be 0/None, got {self.window_size})")
        elif self.attn_mode == "horizon_split":
            if w <= 0 or w > 64:
                raise ValueError(f"attn_mode='horizon_split' requires short local window_size in [1, 64], got {w}")
        else:
            if w <= 0 or w > 512:
                raise ValueError(f"attn_mode='{self.attn_mode}' requires bounded window_size in [1, 512], got {w}")

        resolve_v26_head_split(self.attn_mode, self.n_heads, self.delta_head_ratio)

    def resolved_d_ff(self) -> int:
        return default_swiglu_hidden_dim(self.d_model) if self.d_ff is None else int(self.d_ff)

    def resolved_window_size(self) -> int:
        if self.attn_mode == "pure_delta":
            return 0
        if self.window_size is not None:
            return int(self.window_size)
        if self.attn_mode == "horizon_split":
            return 32
        return 512

    def resolved_k_train(self) -> int:
        return max(1, int(self.num_worlds if self.k_train is None else self.k_train))

    def resolved_k_eval(self) -> int:
        return max(1, int(self.num_worlds if self.k_eval is None else self.k_eval))

    def resolved_t_train_max(self) -> int:
        return max(int(self.t_train_min), int(self.thinking_steps if self.t_train_max is None else self.t_train_max))

    def resolved_recur_gate_bias_init(self) -> float:
        if self.recur_gate_bias_init is not None:
            return float(self.recur_gate_bias_init)
        return 0.0 if (self.input_inject_mode or self.residual_core_mode) else 1.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HyperDeltaV26Config":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        clean = {k: v for k, v in data.items() if k in valid_fields}
        # Backwards-compatible loading for pre-v2.6.1 / pre-v2.6.2 / pre-v2.6.3 / pre-v2.6.4 / pre-v2.6.5 serialized checkpoints
        is_full_legacy_dict = ("use_dw_conv" in data) and ("head_o_norm" in data)
        if is_full_legacy_dict:
            clean.setdefault("delta_qkv_conv_kernel", 0)
            clean.setdefault("use_delta_out_gate", False)
            clean.setdefault("residual_core_mode", False)
            clean.setdefault("input_inject_mode", False)
            clean.setdefault("banach_contraction", False)
            clean.setdefault("triton_save_fp32", False)
            clean.setdefault("prelude_dw_conv", False)
            clean.setdefault("n_householder", 1)
            clean.setdefault("b1_bias_init", None)
            clean.setdefault("householder_layers", None)
        if clean.get("householder_layers") is not None and not isinstance(clean["householder_layers"], (tuple, str)):
            clean["householder_layers"] = tuple(int(x) for x in clean["householder_layers"])
        return cls(**clean)

    def to_model_config(self) -> ModelConfig:
        ex = dict(self.extra)
        ex.update(self.to_dict())
        ex["arch_version"] = "v2.6"
        return ModelConfig(
            vocab_size=int(self.vocab_size),
            d_model=int(self.d_model),
            n_heads=int(self.n_heads),
            d_ff=self.resolved_d_ff(),
            max_seq_len=int(self.max_seq_len),
            dropout=float(self.dropout),
            is_causal=True,
            rope_base=float(self.rope_base),
            norm_eps=float(self.norm_eps),
            tie_embeddings=bool(self.tie_embeddings),
            pad_token_id=int(self.pad_token_id),
            num_steps=int(self.thinking_steps),
            extra=ex,
        )

    @classmethod
    def from_model_config(cls, cfg: ModelConfig) -> "HyperDeltaV26Config":
        ex = dict(cfg.extra or {})
        kwargs: Dict[str, Any] = {
            "vocab_size": int(cfg.vocab_size),
            "d_model": int(cfg.d_model),
            "n_heads": int(cfg.n_heads),
            "d_ff": cfg.resolved_d_ff(),
            "max_seq_len": int(cfg.max_seq_len),
            "dropout": float(cfg.dropout),
            "is_causal": bool(cfg.is_causal),
            "rope_base": float(cfg.rope_base),
            "norm_eps": float(cfg.norm_eps),
            "tie_embeddings": bool(cfg.tie_embeddings),
            "pad_token_id": int(cfg.pad_token_id),
            "thinking_steps": int(ex.get("thinking_steps", cfg.num_steps)),
        }
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        for k, v in ex.items():
            if k in valid_fields and k not in kwargs:
                kwargs[k] = v
        return cls(**kwargs)


V26_PRESETS: Dict[str, Dict[str, Any]] = {
    "v26_tiny": {
        "d_model": 128,
        "n_heads": 4,
        "d_ff": 320,
        "n_prelude_layers": 1,
        "n_core_layers": 2,
        "n_coda_layers": 1,
        "chunk_size": 32,
        "delta_head_ratio": 0.5,
    },
    "v26_20m_L10_d384": {
        "d_model": 384,
        "n_heads": 6,
        "d_ff": 1152,
        "n_prelude_layers": 1,
        "n_core_layers": 8,
        "n_coda_layers": 1,
        "chunk_size": 64,
        "delta_head_ratio": 0.5,
    },
    "v26_50m_L10_d512": {
        "d_model": 512,
        "n_heads": 8,
        "d_ff": 1408,
        "n_prelude_layers": 1,
        "n_core_layers": 8,
        "n_coda_layers": 1,
        "chunk_size": 64,
        "delta_head_ratio": 0.5,
    },
}


def build_v26_config(
    preset_name: str = "v26_50m_L10_d512",
    *,
    attn_mode: str = "horizon_split",
    vocab_size: int = 32768,
    **overrides: Any,
) -> HyperDeltaV26Config:
    if preset_name not in V26_PRESETS:
        raise ValueError(f"Unknown v2.6 preset '{preset_name}', choose from {sorted(V26_PRESETS.keys())}")
    params = dict(V26_PRESETS[preset_name])
    params["attn_mode"] = attn_mode
    params["vocab_size"] = int(vocab_size)
    params.update(overrides)
    return HyperDeltaV26Config(**params)


@dataclass
class BlockStreamState:
    """Strictly O(1)-in-N persistent streaming state for one `HyperDeltaBlockV26`."""

    conv_state: Optional[torch.Tensor] = None  # [B*K, D, k-1]
    delta_conv_state: Optional[torch.Tensor] = None  # [B*K, 3*d_delta, k_qkv-1] (v2.6.1 Branch B QKV short conv)
    delta_state: Optional[torch.Tensor] = None  # [B*K, h_delta, dh, dh] fp32
    k_ring: Optional[torch.Tensor] = None  # [B*K, h_attn, <=W-1, dh]
    v_ring: Optional[torch.Tensor] = None  # [B*K, h_attn, <=W-1, dh]
    vm_ring: Optional[torch.Tensor] = None  # [B*K, <=W-1] bool

    def memory_bytes(self) -> int:
        total = 0
        for t in (self.conv_state, self.delta_conv_state, self.delta_state, self.k_ring, self.v_ring, self.vm_ring):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def clone(self) -> "BlockStreamState":
        return BlockStreamState(
            conv_state=self.conv_state.clone() if self.conv_state is not None else None,
            delta_conv_state=self.delta_conv_state.clone() if self.delta_conv_state is not None else None,
            delta_state=self.delta_state.clone() if self.delta_state is not None else None,
            k_ring=self.k_ring.clone() if self.k_ring is not None else None,
            v_ring=self.v_ring.clone() if self.v_ring is not None else None,
            vm_ring=self.vm_ring.clone() if self.vm_ring is not None else None,
        )


@dataclass
class HyperDeltaV26StreamState:
    """Strictly O(1)-in-N persistent streaming state across the full `HyperDeltaRTv26` stack."""

    prelude_states: List[BlockStreamState]
    core_states: List[List[BlockStreamState]]  # [T][n_core_layers]
    coda_states: List[BlockStreamState]
    num_steps: int
    num_worlds: int
    tokens_seen: int = 0

    def clone(self) -> "HyperDeltaV26StreamState":
        """Deep-copy O(1) state so a single prefix prefill can fork across 5-way MC continuations."""
        return HyperDeltaV26StreamState(
            prelude_states=[s.clone() for s in self.prelude_states],
            core_states=[[s.clone() for s in pass_s] for pass_s in self.core_states],
            coda_states=[s.clone() for s in self.coda_states],
            num_steps=self.num_steps,
            num_worlds=self.num_worlds,
            tokens_seen=self.tokens_seen,
        )

    @property
    def delta_state_shape(self) -> Optional[Tuple[int, ...]]:
        for st_list in [self.prelude_states, *self.core_states, self.coda_states]:
            for st in st_list:
                if st.delta_state is not None:
                    return tuple(st.delta_state.shape)
        return None

    def memory_bytes(self) -> int:
        total = sum(s.memory_bytes() for s in self.prelude_states)
        for pass_states in self.core_states:
            total += sum(s.memory_bytes() for s in pass_states)
        total += sum(s.memory_bytes() for s in self.coda_states)
        return total

    def summary(self) -> Dict[str, Any]:
        kv_len = 0
        for st_list in [self.prelude_states, *self.core_states, self.coda_states]:
            for st in st_list:
                if st.k_ring is not None:
                    kv_len = max(kv_len, int(st.k_ring.size(2)))
        return {
            "tokens_seen": int(self.tokens_seen),
            "num_steps": int(self.num_steps),
            "num_worlds": int(self.num_worlds),
            "delta_state_shape": self.delta_state_shape,
            "max_kv_ring_len": kv_len,
            "total_state_bytes": self.memory_bytes(),
        }


# =============================================================================
# 2. Streaming-Exact Primitives & HyperDeltaBlockV26
# =============================================================================


class StreamingCausalDepthwiseConv1d(nn.Module):
    """Exact causal depthwise Conv1d for arbitrary `kernel_size >= 1` with optional SiLU & O(1) streaming state."""

    def __init__(self, d_model: int, kernel_size: int = 3, *, apply_silu: bool = False) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        self.apply_silu = bool(apply_silu)
        self.conv = nn.Conv1d(self.d_model, self.d_model, self.kernel_size, groups=self.d_model, bias=True)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        vm_f: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_f = vm.unsqueeze(-1).to(dtype=x.dtype)
                x = x * vm_f
        xt = x.transpose(1, 2)  # [B, D, N]
        if self.kernel_size > 1:
            xt = F.pad(xt, (self.kernel_size - 1, 0), value=0.0)
        y = self.conv(xt).transpose(1, 2)
        if self.apply_silu:
            y = F.silu(y)
        if vm_f is not None:
            y = y * vm_f
        return y

    def forward_streaming(
        self,
        x: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        vm_f: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_f = vm.unsqueeze(-1).to(dtype=x.dtype)
                x = x * vm_f
        xt = x.transpose(1, 2)  # [B, D, L]
        pad_k = self.kernel_size - 1
        if pad_k > 0:
            if conv_state is None:
                prefix = torch.zeros((x.size(0), self.d_model, pad_k), device=x.device, dtype=x.dtype)
            else:
                prefix = conv_state.to(device=x.device, dtype=x.dtype)
            xt_full = torch.cat([prefix, xt], dim=2)
            new_state = xt_full[:, :, -pad_k:].contiguous()
            if not torch.is_grad_enabled():
                new_state = new_state.detach()
        else:
            xt_full = xt
            new_state = None
        y = self.conv(xt_full).transpose(1, 2)
        if self.apply_silu:
            y = F.silu(y)
        if vm_f is not None:
            y = y * vm_f
        return y, new_state


class HyperDeltaBlockV26(nn.Module):
    """Unified O(N) / O(1)-State HyperDelta-RT v2.6 Block supporting all 4 `attn_mode` variants.

    Preserves exact `split_muon_qkv` attribute conventions (`attn_qkv_proj`, `delta_qkv_proj`,
    `o_proj`, `d_attn`, `d_delta`, `ffn.w_gate_up`).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        attn_mode: str = "horizon_split",
        delta_head_ratio: float = 0.5,
        window_size: int = 32,
        pos_encoding: str = "rope",
        rope_base: float = 10000.0,
        use_dw_conv: bool = True,
        dw_conv_mode: str = "shared",
        delta_qkv_conv_kernel: int = 4,
        use_delta_out_gate: bool = True,
        delta_gate_init: str = "long_overwrite",
        chunk_size: int = 64,
        stream_chunk_tokens: int = 1024,
        checkpoint_macro_tokens: Optional[int] = None,
        triton_save_fp32: bool = False,
        beta_max: float = 2.0,
        n_householder: int = 1,
        b1_bias_init: Optional[float] = None,
        use_qk_norm: bool = True,
        qk_norm_attn: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm_eps: float = 1e-6,
        use_branch_norm: bool = True,
        head_o_norm: bool = True,
        qk_norm_init: float = 1.0,
        veto_threshold_init: float = 0.75,
        veto_temp_init: float = 0.50,
        veto_scale_init: float = 0.80,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_mode = str(attn_mode).strip().lower()
        if self.attn_mode not in VALID_ATTN_MODES:
            raise ValueError(f"Unknown attn_mode '{self.attn_mode}'")

        self.h_attn, self.h_delta = resolve_v26_head_split(self.attn_mode, self.n_heads, delta_head_ratio)
        self.d_attn = self.h_attn * self.head_dim
        self.d_delta = self.h_delta * self.head_dim
        self.delta_head_ratio = float(delta_head_ratio)
        self.is_causal = True
        self.window_size = 0 if self.h_attn == 0 else int(window_size)
        self.pos_encoding = str(pos_encoding).strip().lower()
        self.rope_base = float(rope_base)
        self.use_rope = (self.h_attn > 0) and (self.pos_encoding in ("rope", "rope_alibi"))
        self.use_alibi = (self.h_attn > 0) and (self.pos_encoding == "alibi")
        self.use_learnable_alibi = (self.h_attn > 0) and (self.pos_encoding == "rope_alibi")
        self.h_pure_rope = (self.h_attn // 2) if self.use_learnable_alibi else 0
        self.h_rec_alibi = (self.h_attn - self.h_pure_rope) if self.use_learnable_alibi else 0

        self.use_dw_conv = bool(use_dw_conv)
        self.dw_conv_mode = str(dw_conv_mode).strip().lower()
        self.delta_qkv_conv_kernel = int(delta_qkv_conv_kernel)
        self.use_delta_out_gate = bool(use_delta_out_gate)
        self.delta_gate_init = str(delta_gate_init).strip().lower()
        self.chunk_size = int(chunk_size)
        self.stream_chunk_tokens = int(stream_chunk_tokens)
        self.checkpoint_macro_tokens = checkpoint_macro_tokens
        self.triton_save_fp32 = bool(triton_save_fp32)
        self.beta_max = float(beta_max)
        self.n_householder = int(n_householder)
        if self.n_householder < 1:
            raise ValueError(f"n_householder must be >= 1, got {self.n_householder}")
        self.b1_bias_init = float(b1_bias_init) if b1_bias_init is not None else None
        self.qkv_mult = 1 + 2 * self.n_householder
        self.use_qk_norm = bool(use_qk_norm)
        self.qk_norm_attn = bool(qk_norm_attn)
        self.dropout_p = float(dropout)
        self.attn_dropout = float(attn_dropout)
        self.use_branch_norm = bool(use_branch_norm)
        self.head_o_norm = bool(head_o_norm)
        self.qk_norm_init = float(qk_norm_init)
        self.use_delta_veto = (self.attn_mode == "delta_veto") and (self.h_attn > 0)
        self.veto_threshold_init = float(veto_threshold_init)
        self.veto_temp_init = float(veto_temp_init)
        self.veto_scale_init = float(veto_scale_init)

        # Optional causal depthwise conv (k=3)
        if self.use_dw_conv:
            self.conv_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.d_model, eps=norm_eps)
            self.dw_conv: Optional[StreamingCausalDepthwiseConv1d] = StreamingCausalDepthwiseConv1d(
                self.d_model, kernel_size=3
            )
        else:
            self.conv_norm = None
            self.dw_conv = None

        self.norm1 = _FusedRMSNorm(self.d_model, eps=norm_eps)

        # Branch A: Bounded Causal Window Attention (allocated ONLY when h_attn > 0)
        if self.h_attn > 0:
            self.attn_qkv_proj: Optional[nn.Linear] = nn.Linear(self.d_model, 3 * self.d_attn, bias=False)
            if self.qk_norm_attn:
                self.q_norm_a: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
                self.k_norm_a: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
            else:
                self.q_norm_a = None
                self.k_norm_a = None
            if self.use_alibi:
                self.register_buffer("alibi_slopes", press_alibi_slopes(self.h_attn), persistent=False)
            else:
                self.alibi_slopes = None
            if self.use_learnable_alibi:
                self.alibi_slope_raw: Optional[nn.Parameter] = nn.Parameter(_gentle_alibi_init_raw(self.h_rec_alibi))
            else:
                self.alibi_slope_raw = None
            self.attn_o_norm: Optional[_FusedRMSNorm] = (
                _FusedRMSNorm(self.d_attn, eps=norm_eps) if self.use_branch_norm else None
            )
        else:
            self.attn_qkv_proj = None
            self.q_norm_a = None
            self.k_norm_a = None
            self.alibi_slopes = None
            self.alibi_slope_raw = None
            self.attn_o_norm = None

        # Branch B: Causal H-DeltaScan (O(N) chunkwise WY + O(1) state; v2.7 supports rank-k Multi-Householder!)
        self.delta_qkv_proj = nn.Linear(self.d_model, self.qkv_mult * self.d_delta, bias=False)
        self.delta_qkv_conv: Optional[StreamingCausalDepthwiseConv1d] = (
            StreamingCausalDepthwiseConv1d(
                self.qkv_mult * self.d_delta, kernel_size=self.delta_qkv_conv_kernel, apply_silu=True
            )
            if self.delta_qkv_conv_kernel > 0
            else None
        )
        self.delta_gate_proj = nn.Linear(self.d_model, (1 + self.n_householder) * self.h_delta, bias=True)
        self.delta_g_proj: Optional[nn.Linear] = (
            nn.Linear(self.d_model, self.d_delta, bias=False) if self.use_delta_out_gate else None
        )
        self.delta_o_norm = _FusedRMSNorm(self.d_delta, eps=norm_eps)

        # Surprise-Vetoed Cross-Branch Gating (`attn_mode="delta_veto"`)
        if self.use_delta_veto:
            self.veto_threshold_raw: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.h_attn,), _inv_softplus_scalar(self.veto_threshold_init), dtype=torch.float32)
            )
            self.veto_temp_raw: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.h_attn,), _inv_softplus_scalar(self.veto_temp_init), dtype=torch.float32)
            )
            self.veto_scale_raw: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.h_attn,), _logit_scalar(self.veto_scale_init), dtype=torch.float32)
            )
            if self.h_delta > 1:
                self.veto_head_mix: Optional[nn.Parameter] = nn.Parameter(
                    torch.zeros((self.h_attn, self.h_delta), dtype=torch.float32)
                )
            else:
                self.veto_head_mix = None
        else:
            self.veto_threshold_raw = None
            self.veto_temp_raw = None
            self.veto_scale_raw = None
            self.veto_head_mix = None

        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.resid_drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        self.norm2 = _FusedRMSNorm(self.d_model, eps=norm_eps)
        self.ffn = SwiGLU(self.d_model, int(d_ff), dropout=self.dropout_p)

        # Per-device non-persistent mask & RoPE cache (bounded to 16 entries)
        self._mask_cache: Dict[Tuple[Any, ...], Any] = {}
        self._last_veto_stats: Optional[Dict[str, torch.Tensor]] = None

        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            dev = self.delta_gate_proj.bias.device
            dt = self.delta_gate_proj.bias.dtype
            if self.delta_gate_init == "long_overwrite":
                a_bias, b_bias = long_overwrite_gate_biases(self.h_delta, device=dev, dtype=dt)
            elif self.delta_gate_init == "spectral":
                a_bias, b_bias = spectral_householder_gate_biases(
                    self.h_delta, is_causal=True, device=dev, dtype=dt
                )
            else:
                # Neutral homogeneous gate init (`alpha_0 = sigmoid(2.0) = 0.881`, `beta_0 = 0.5 * beta_max`)
                a_bias = torch.full((self.h_delta,), 2.0, device=dev, dtype=dt)
                b_bias = torch.zeros((self.h_delta,), device=dev, dtype=dt)
            self.delta_gate_proj.bias[: self.h_delta].copy_(a_bias)
            for j_hh in range(self.n_householder):
                s_idx = (1 + j_hh) * self.h_delta
                e_idx = (2 + j_hh) * self.h_delta
                if j_hh >= 1 and self.b1_bias_init is not None:
                    self.delta_gate_proj.bias[s_idx:e_idx].fill_(self.b1_bias_init)
                else:
                    self.delta_gate_proj.bias[s_idx:e_idx].copy_(b_bias)

            if self.alibi_slope_raw is not None:
                self.alibi_slope_raw.copy_(
                    _gentle_alibi_init_raw(self.h_rec_alibi).to(
                        device=self.alibi_slope_raw.device, dtype=self.alibi_slope_raw.dtype
                    )
                )
            if self.q_norm_a is not None:
                self.q_norm_a.weight.fill_(self.qk_norm_init)
            if self.k_norm_a is not None:
                self.k_norm_a.weight.fill_(self.qk_norm_init)
            if self.use_delta_veto:
                assert (
                    self.veto_threshold_raw is not None
                    and self.veto_temp_raw is not None
                    and self.veto_scale_raw is not None
                )
                self.veto_threshold_raw.fill_(_inv_softplus_scalar(self.veto_threshold_init))
                self.veto_temp_raw.fill_(_inv_softplus_scalar(self.veto_temp_init))
                self.veto_scale_raw.fill_(_logit_scalar(self.veto_scale_init))
                if self.veto_head_mix is not None:
                    self.veto_head_mix.zero_()

    def _apply_branch_o_norm(self, out: torch.Tensor, norm: _FusedRMSNorm, n_heads: int) -> torch.Tensor:
        if self.head_o_norm:
            B_o, N_o, D_o = out.shape
            dh_o = self.head_dim
            w_o = norm.weight if norm.weight.dtype == out.dtype else norm.weight.to(out.dtype)
            return F.rms_norm(out.reshape(B_o, N_o, n_heads, dh_o), (dh_o,), None, norm.eps).reshape(B_o, N_o, D_o) * w_o
        return norm(out)

    def _get_effective_alibi_slopes(self, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.use_learnable_alibi and self.alibi_slope_raw is not None:
            m_rec = F.softplus(self.alibi_slope_raw.float())
            if self.h_pure_rope > 0:
                zeros = torch.zeros((self.h_pure_rope,), device=m_rec.device, dtype=torch.float32)
                m_all = torch.cat([zeros, m_rec], dim=0)
            else:
                m_all = m_rec
            return m_all.to(device=device, dtype=dtype)
        if self.use_alibi and self.alibi_slopes is not None:
            return self.alibi_slopes.to(device=device, dtype=dtype)
        return None

    def _compute_bias_a(self, rel: torch.Tensor, dtype: torch.dtype) -> Optional[torch.Tensor]:
        slopes = self._get_effective_alibi_slopes(rel.device, dtype)
        if slopes is None:
            return None
        dist = rel.clamp(min=0).to(dtype=dtype)
        return -slopes.view(1, self.h_attn, 1, 1) * dist.unsqueeze(0).unsqueeze(0)

    def _get_rope_cos_sin(
        self, N: int, device: torch.device, dtype: torch.dtype, pos_offset: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if pos_offset == 0:
            key = ("rope", device, dtype, int(N))
            cached = self._mask_cache.get(key)
            if cached is not None:
                return cached
            cs = _compute_rope_cos_sin_offset(0, N, self.head_dim, self.rope_base, device=device, dtype=dtype)
            if len(self._mask_cache) >= 16:
                self._mask_cache.clear()
            self._mask_cache[key] = cs
            return cs
        return _compute_rope_cos_sin_offset(pos_offset, N, self.head_dim, self.rope_base, device=device, dtype=dtype)

    def _get_cached_short_geom(self, N: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        key = ("short_geom", device, dtype, int(N))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        idx = torch.arange(N, device=device)
        rel = idx.unsqueeze(1) - idx.unsqueeze(0)
        dist = rel.clamp(min=0).to(dtype=dtype).view(1, 1, N, N).contiguous()
        causal_ok = (rel >= 0).view(1, 1, N, N).contiguous()
        if len(self._mask_cache) >= 16:
            self._mask_cache.clear()
        self._mask_cache[key] = (dist, causal_ok)
        return dist, causal_ok

    def _get_cached_win_geom(
        self, N: int, nb: int, pad_r: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        W = self.window_size
        key = ("win_geom", device, dtype, int(N), int(nb), int(pad_r))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        N_pad = N + pad_r
        vmp = torch.ones((1, N_pad), device=device, dtype=torch.bool)
        if pad_r > 0:
            vmp[:, N:] = False
        vm_win = F.pad(vmp, (W, 0), value=False).unfold(1, 2 * W, W).reshape(nb, 1, 1, 2 * W)
        rel = (torch.arange(W, device=device).unsqueeze(1) + W) - torch.arange(2 * W, device=device).unsqueeze(0)
        in_win = (rel >= 0) & (rel < W)
        eye = rel == 0
        allow = ((in_win.view(1, 1, W, 2 * W) & vm_win) | eye.view(1, 1, W, 2 * W)).contiguous()
        dist = rel.clamp(min=0).to(dtype=dtype).view(1, 1, W, 2 * W).contiguous()
        if len(self._mask_cache) >= 16:
            self._mask_cache.clear()
        self._mask_cache[key] = (dist, allow)
        return dist, allow

    def _get_cached_unmasked_bias(self, N: int, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if not self.use_alibi:
            return None
        key = ("short", device, dtype, N)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        idx = torch.arange(N, device=device)
        rel = idx.unsqueeze(1) - idx.unsqueeze(0)
        bias = self._compute_bias_a(rel, dtype)
        assert bias is not None
        bias = bias.masked_fill((rel < 0).view(1, 1, N, N), float("-inf")).contiguous()
        if len(self._mask_cache) >= 16:
            self._mask_cache.clear()
        self._mask_cache[key] = bias
        return bias

    def _get_cached_window_mask(
        self, N: int, nb: int, pad_r: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        W = self.window_size
        key = ("win", device, dtype if self.use_alibi else torch.bool, N, nb, pad_r, self.use_alibi)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        N_pad = N + pad_r
        vmp = torch.ones((1, N_pad), device=device, dtype=torch.bool)
        if pad_r > 0:
            vmp[:, N:] = False
        vm_win = F.pad(vmp, (W, 0), value=False).unfold(1, 2 * W, W).reshape(nb, 1, 1, 2 * W)
        rel = (torch.arange(W, device=device).unsqueeze(1) + W) - torch.arange(2 * W, device=device).unsqueeze(0)
        in_win = (rel >= 0) & (rel < W)
        eye = rel == 0
        allow = (in_win.view(1, 1, W, 2 * W) & vm_win) | eye.view(1, 1, W, 2 * W)
        if self.use_alibi:
            bias = self._compute_bias_a(rel, dtype)
            assert bias is not None
            mask = bias.expand(nb, self.h_attn, W, 2 * W).masked_fill(~allow, float("-inf")).contiguous()
        else:
            mask = allow.contiguous()
        if len(self._mask_cache) >= 16:
            self._mask_cache.clear()
        self._mask_cache[key] = mask
        return mask

    def _forward_branch_a(
        self,
        x_in: torch.Tensor,
        vm: Optional[torch.Tensor],
        vm_is_right_pad: Optional[bool] = None,
    ) -> torch.Tensor:
        assert self.attn_qkv_proj is not None
        B, N, _ = x_in.shape
        Ha, dh, Da = self.h_attn, self.head_dim, self.d_attn
        device, dtype = x_in.device, x_in.dtype
        drop_p = self.attn_dropout if self.training else 0.0

        qkv = self.attn_qkv_proj(x_in)
        q, k, v = qkv.view(B, N, 3, Ha, dh).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.q_norm_a is not None and self.k_norm_a is not None:
            q = self.q_norm_a(q)
            k = self.k_norm_a(k)

        if self.use_rope:
            cos, sin = self._get_rope_cos_sin(N, device=device, dtype=q.dtype, pos_offset=0)
            q, k = _apply_rope_qk(q, k, cos, sin)

        W = self.window_size
        if N <= W:
            if vm is None:
                if self.use_learnable_alibi:
                    dist_s, causal_ok = self._get_cached_short_geom(N, device=device, dtype=q.dtype)
                    slopes = self._get_effective_alibi_slopes(device, q.dtype)
                    assert slopes is not None
                    bias = (-slopes.view(1, Ha, 1, 1) * dist_s).masked_fill(~causal_ok, float("-inf"))
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=drop_p, is_causal=False)
                else:
                    bias = self._get_cached_unmasked_bias(N, device=device, dtype=q.dtype)
                    if bias is not None:
                        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=drop_p, is_causal=False)
                    else:
                        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
            else:
                use_fast_causal = (
                    (not self.use_alibi)
                    and (not self.use_learnable_alibi)
                    and (
                        vm_is_right_pad
                        if vm_is_right_pad is not None
                        else (N <= 1 or not bool((~vm[:, :-1] & vm[:, 1:]).any().item()))
                    )
                )
                if use_fast_causal:
                    # Exact mathematical equivalence for monotone right-padded causal SDPA (hits FlashAttention2!)
                    out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
                else:
                    idx = torch.arange(N, device=device)
                    rel = idx.unsqueeze(1) - idx.unsqueeze(0)
                    eye = (rel == 0).view(1, 1, N, N)
                    allow = (vm.view(B, 1, 1, N) & (rel >= 0).view(1, 1, N, N)) | eye
                    bias = self._compute_bias_a(rel, q.dtype)
                    attn_mask = (
                        bias.expand(B, Ha, N, N).masked_fill(~allow, float("-inf")) if bias is not None else allow
                    )
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)

            out = out.transpose(1, 2).contiguous().view(B, N, Da)
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(dtype)
        else:
            pad_r = (-N) % W
            N_pad = N + pad_r
            nb = N_pad // W

            if pad_r > 0:
                qp = F.pad(q, (0, 0, 0, pad_r), value=0.0)
                kp = F.pad(k, (0, 0, 0, pad_r), value=0.0)
                vp = F.pad(v, (0, 0, 0, pad_r), value=0.0)
            else:
                qp, kp, vp = q, k, v

            q_blk = qp.view(B, Ha, nb, W, dh).transpose(1, 2).reshape(B * nb, Ha, W, dh)
            k_win = (
                F.pad(kp, (0, 0, W, 0), value=0.0)
                .unfold(2, 2 * W, W)
                .permute(0, 2, 1, 4, 3)
                .reshape(B * nb, Ha, 2 * W, dh)
            )
            v_win = (
                F.pad(vp, (0, 0, W, 0), value=0.0)
                .unfold(2, 2 * W, W)
                .permute(0, 2, 1, 4, 3)
                .reshape(B * nb, Ha, 2 * W, dh)
            )

            if vm is None:
                if self.use_learnable_alibi:
                    dist_w, allow_nb = self._get_cached_win_geom(N, nb, pad_r, device=device, dtype=q.dtype)
                    slopes = self._get_effective_alibi_slopes(device, q.dtype)
                    assert slopes is not None
                    mask_nb = (-slopes.view(1, Ha, 1, 1) * dist_w).expand(nb, Ha, W, 2 * W).masked_fill(
                        ~allow_nb, float("-inf")
                    )
                    attn_mask = mask_nb.unsqueeze(0).expand(B, nb, Ha, W, 2 * W).reshape(B * nb, Ha, W, 2 * W)
                else:
                    mask_nb = self._get_cached_window_mask(N, nb, pad_r, device=device, dtype=q.dtype)
                    m_heads = mask_nb.size(1)
                    attn_mask = mask_nb.unsqueeze(0).expand(B, nb, m_heads, W, 2 * W).reshape(B * nb, m_heads, W, 2 * W)
            else:
                vmp = F.pad(vm, (0, pad_r), value=False) if pad_r > 0 else vm
                vm_win = F.pad(vmp, (W, 0), value=False).unfold(1, 2 * W, W).reshape(B * nb, 1, 1, 2 * W)
                rel = (torch.arange(W, device=device).unsqueeze(1) + W) - torch.arange(2 * W, device=device).unsqueeze(0)
                in_win = (rel >= 0) & (rel < W)
                eye = rel == 0
                allow = (in_win.view(1, 1, W, 2 * W) & vm_win) | eye.view(1, 1, W, 2 * W)
                bias = self._compute_bias_a(rel, q.dtype)
                attn_mask = (
                    bias.expand(B * nb, Ha, W, 2 * W).masked_fill(~allow, float("-inf"))
                    if bias is not None
                    else allow
                )

            out_blk = F.scaled_dot_product_attention(
                q_blk, k_win, v_win, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )
            out = out_blk.view(B, nb, Ha, W, dh).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Da)[:, :N, :]
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(dtype)

        if self.attn_o_norm is not None:
            out = self._apply_branch_o_norm(out, self.attn_o_norm, self.h_attn)
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(out.dtype)
        return out

    def _forward_branch_a_streaming(
        self,
        x_in: torch.Tensor,
        state: BlockStreamState,
        pos_offset: int,
        vm: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Exact streaming Branch A using bounded `O(W)` KV ring buffer (`<= W - 1` tokens)."""
        assert self.attn_qkv_proj is not None
        B, L, _ = x_in.shape
        Ha, dh, Da = self.h_attn, self.head_dim, self.d_attn
        device, dtype = x_in.device, x_in.dtype
        W = self.window_size
        drop_p = self.attn_dropout if self.training else 0.0

        qkv = self.attn_qkv_proj(x_in)
        q, k, v = qkv.view(B, L, 3, Ha, dh).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.q_norm_a is not None and self.k_norm_a is not None:
            q = self.q_norm_a(q)
            k = self.k_norm_a(k)

        if self.use_rope:
            cos, sin = self._get_rope_cos_sin(L, device=device, dtype=q.dtype, pos_offset=pos_offset)
            q, k = _apply_rope_qk(q, k, cos, sin)

        if state.k_ring is not None and state.v_ring is not None:
            R = int(state.k_ring.size(2))
            k_cat = torch.cat([state.k_ring.to(dtype=k.dtype), k], dim=2)
            v_cat = torch.cat([state.v_ring.to(dtype=v.dtype), v], dim=2)
        else:
            R = 0
            k_cat = k
            v_cat = v
        K_tot = R + L

        # Combine valid masks across ring + current chunk if either has padding
        if state.vm_ring is not None or vm is not None:
            vm_prev = (
                state.vm_ring
                if state.vm_ring is not None
                else torch.ones((B, R), device=device, dtype=torch.bool)
            )
            vm_cur = vm if vm is not None else torch.ones((B, L), device=device, dtype=torch.bool)
            vm_cat: Optional[torch.Tensor] = torch.cat([vm_prev, vm_cur], dim=1) if R > 0 else vm_cur
        else:
            vm_cat = None

        q_pos = torch.arange(R, R + L, device=device).unsqueeze(1)  # [L, 1]
        k_pos = torch.arange(K_tot, device=device).unsqueeze(0)  # [1, K_tot]
        rel = q_pos - k_pos  # [L, K_tot]
        in_win = (rel >= 0) & (rel < W)
        eye = rel == 0

        if vm_cat is not None:
            allow = (in_win.view(1, 1, L, K_tot) & vm_cat.view(B, 1, 1, K_tot)) | eye.view(1, 1, L, K_tot)
        else:
            allow = in_win.view(1, 1, L, K_tot)

        bias = self._compute_bias_a(rel, q.dtype)
        if bias is not None:
            b_exp = B if vm_cat is not None else 1
            attn_mask: torch.Tensor = bias.expand(b_exp, Ha, L, K_tot).masked_fill(~allow, float("-inf"))
        else:
            attn_mask = allow

        out = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, L, Da)
        if vm is not None:
            out = out * vm.unsqueeze(-1).to(dtype)

        if self.attn_o_norm is not None:
            out = self._apply_branch_o_norm(out, self.attn_o_norm, self.h_attn)
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(out.dtype)

        keep = min(max(0, W - 1), K_tot)
        if keep > 0:
            new_k = k_cat[:, :, -keep:, :].contiguous()
            new_v = v_cat[:, :, -keep:, :].contiguous()
            new_vm = vm_cat[:, -keep:].contiguous() if vm_cat is not None else None
            if not torch.is_grad_enabled():
                new_k = new_k.detach()
                new_v = new_v.detach()
        else:
            new_k, new_v, new_vm = None, None, None
        return out, new_k, new_v, new_vm

    def _forward_branch_b(
        self,
        x_in: torch.Tensor,
        vm: Optional[torch.Tensor],
        init_state: Optional[torch.Tensor] = None,
        delta_conv_state: Optional[torch.Tensor] = None,
        streaming: bool = False,
        return_final_state: bool = False,
        return_delta_norm: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, N, _ = x_in.shape
        Hb, dh, Db = self.h_delta, self.head_dim, self.d_delta
        orig_dtype = x_in.dtype
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        qkv = self.delta_qkv_proj(x_in)
        new_delta_conv_state: Optional[torch.Tensor] = None
        if self.delta_qkv_conv is not None:
            if streaming:
                qkv, new_delta_conv_state = self.delta_qkv_conv.forward_streaming(
                    qkv, conv_state=delta_conv_state, valid_mask=vm
                )
            else:
                qkv = self.delta_qkv_conv(qkv, valid_mask=vm)

        gates = self.delta_gate_proj(x_in)
        use_triton = bool(x_in.is_cuda and _v26_triton_enabled())
        # D1 fix: Never use bf16 dot truncation during no_grad eval/streaming!
        use_bf16_dot = bool(orig_dtype == torch.bfloat16 and torch.is_grad_enabled())
        k_hh = self.n_householder

        if k_hh == 1:
            # Legacy k=1 path (bit-identical to v2.6.0-v2.6.5)
            q, k, v = qkv.view(B, N, 3, Hb, dh).unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            if self.use_qk_norm:
                # v2.6.4 P1 fix: Always normalize q/k in fp32 (or fp64) during BOTH training and eval so
                # ||k_t||_2 == 1.0000000 strictly under Householder beta -> 2 (never 7-bit bf16 key-norm overshoot!).
                qk_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
                q = F.rms_norm(q.to(qk_dtype), (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                k = F.rms_norm(k.to(qk_dtype), (dh,), None, 1e-12 / dh) * inv_sqrt_dh

            a_logit, b_logit = gates.view(B, N, 2, Hb).unbind(dim=2)
            log_a = F.logsigmoid(a_logit.transpose(1, 2).float())
            beta = self.beta_max * torch.sigmoid(b_logit.transpose(1, 2).float())

            o_b, s_final, delta_norm = triton_h_deltascan_v26(
                q,
                k,
                v,
                log_a,
                beta,
                valid_mask=vm,
                init_state=init_state,
                return_final_state=return_final_state,
                return_delta_norm=return_delta_norm,
                chunk_size=self.chunk_size,
                stream_chunk_tokens=self.stream_chunk_tokens,
                checkpoint_macro_tokens=self.checkpoint_macro_tokens,
                use_triton=use_triton,
                use_bf16_dot=use_bf16_dot,
                save_bf16=(False if self.triton_save_fp32 else None),
            )
        else:
            # v2.7 Rank-k Multi-Householder (Cartan-Dieudonne DeltaProduct):
            # S_t = alpha_t * prod_{j=k-1..0}(I - beta_{t,j} k_{t,j} k_{t,j}^T) S_{t-1} + ... inside the SAME O(1) S!
            qkv_parts = qkv.view(B, N, 1 + 2 * k_hh, Hb, dh)
            q = qkv_parts[:, :, 0].transpose(1, 2)  # [B, Hb, N, dh]
            ks = qkv_parts[:, :, 1 : 1 + k_hh].permute(0, 3, 1, 2, 4)  # [B, Hb, N, k, dh]
            vs = qkv_parts[:, :, 1 + k_hh : 1 + 2 * k_hh].permute(0, 3, 1, 2, 4)  # [B, Hb, N, k, dh]

            if self.use_qk_norm:
                qk_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
                q = F.rms_norm(q.to(qk_dtype), (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                ks = F.rms_norm(ks.to(qk_dtype), (dh,), None, 1e-12 / dh) * inv_sqrt_dh

            gate_parts = gates.view(B, N, 1 + k_hh, Hb)
            log_a = F.logsigmoid(gate_parts[:, :, 0].transpose(1, 2).float())  # [B, Hb, N]
            betas = self.beta_max * torch.sigmoid(gate_parts[:, :, 1:].permute(0, 3, 1, 2).float())  # [B, Hb, N, k]

            if N == 1 and not torch.is_grad_enabled():
                # Fast exact 1-token streaming decode: loop k reflections on the exact same fp32 state S!
                S_cur = init_state
                zero_la = torch.zeros_like(log_a[:, :, 0])
                zero_q = torch.zeros_like(q[:, :, 0])
                valid_0 = vm[:, 0] if vm is not None else None
                dn_acc: Optional[torch.Tensor] = None
                o_last: Optional[torch.Tensor] = None
                for j_hh in range(k_hh):
                    o_j, S_cur, dn_j = triton_h_deltascan_step(
                        q[:, :, 0] if j_hh == (k_hh - 1) else zero_q,
                        ks[:, :, 0, j_hh],
                        vs[:, :, 0, j_hh],
                        log_a[:, :, 0] if j_hh == 0 else zero_la,
                        betas[:, :, 0, j_hh],
                        state=S_cur,
                        valid_t=valid_0,
                        compute_delta_norm=return_delta_norm,
                    )
                    if j_hh == (k_hh - 1):
                        o_last = o_j
                    if return_delta_norm and dn_j is not None:
                        dn_acc = dn_j if dn_acc is None else (dn_acc + dn_j)
                assert o_last is not None
                o_b = o_last.unsqueeze(2)
                s_final = S_cur if return_final_state else None
                delta_norm = (dn_acc / float(k_hh)).unsqueeze(2) if (return_delta_norm and dn_acc is not None) else None
            else:
                # Exact k*N interleaving inside existing fused `triton_h_deltascan_v26` (ZERO new kernel code!):
                # - sub-step 0 gets token decay `log_a`; sub-steps 1..k-1 get `log_a = 0.0` (alpha = 1.0 pure reflection)
                # - readout query `q` sits strictly on final sub-step `k-1` (0.0 on sub-steps 0..k-2)
                k_int = ks.reshape(B, Hb, k_hh * N, dh)
                v_int = vs.reshape(B, Hb, k_hh * N, dh)
                beta_int = betas.reshape(B, Hb, k_hh * N)
                q_zeros = torch.zeros((B, Hb, N, k_hh - 1, dh), device=q.device, dtype=q.dtype)
                q_int = torch.cat([q_zeros, q.unsqueeze(3)], dim=3).reshape(B, Hb, k_hh * N, dh)
                la_zeros = torch.zeros((B, Hb, N, k_hh - 1), device=log_a.device, dtype=log_a.dtype)
                log_a_int = torch.cat([log_a.unsqueeze(3), la_zeros], dim=3).reshape(B, Hb, k_hh * N)
                vm_int = vm.unsqueeze(-1).expand(B, N, k_hh).reshape(B, k_hh * N) if vm is not None else None

                o_int, s_final, dn_int = triton_h_deltascan_v26(
                    q_int,
                    k_int,
                    v_int,
                    log_a_int,
                    beta_int,
                    valid_mask=vm_int,
                    init_state=init_state,
                    return_final_state=return_final_state,
                    return_delta_norm=return_delta_norm,
                    chunk_size=self.chunk_size,
                    stream_chunk_tokens=self.stream_chunk_tokens,
                    checkpoint_macro_tokens=(
                        self.checkpoint_macro_tokens * k_hh if self.checkpoint_macro_tokens is not None else None
                    ),
                    use_triton=use_triton,
                    use_bf16_dot=use_bf16_dot,
                    save_bf16=(False if self.triton_save_fp32 else None),
                )
                o_b = o_int[:, :, (k_hh - 1) :: k_hh, :]
                delta_norm = (
                    dn_int.view(B, Hb, N, k_hh).mean(dim=-1)
                    if (return_delta_norm and dn_int is not None)
                    else None
                )
        out_b = o_b.transpose(1, 2).contiguous().view(B, N, Db)
        if out_b.dtype != orig_dtype:
            out_b = out_b.to(orig_dtype)

        out_b = self._apply_branch_o_norm(out_b, self.delta_o_norm, self.h_delta)
        if self.delta_g_proj is not None:
            out_b = out_b * F.silu(self.delta_g_proj(x_in))
        if vm is not None:
            out_b = out_b * vm.unsqueeze(-1).to(out_b.dtype)
        return out_b, s_final, delta_norm, new_delta_conv_state

    def _apply_delta_veto(
        self,
        out_a: torch.Tensor,
        delta_norm: torch.Tensor,
        vm: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Surprise-Vetoed Cross-Branch Gating: attenuate Branch A when `H-DeltaScan` fires a high-surprise overwrite."""
        assert (
            self.veto_threshold_raw is not None
            and self.veto_temp_raw is not None
            and self.veto_scale_raw is not None
        )
        B, N, Da = out_a.shape
        Ha, dh = self.h_attn, self.head_dim

        dn = delta_norm.transpose(1, 2).float()  # [B, N, h_delta]
        if self.veto_head_mix is not None:
            mix_w = F.softmax(self.veto_head_mix.float(), dim=-1)  # [h_attn, h_delta]
            surprise = torch.matmul(dn, mix_w.transpose(0, 1))  # [B, N, h_attn]
        else:
            surprise = dn.expand(B, N, Ha)

        threshold = F.softplus(self.veto_threshold_raw.float()).view(1, 1, Ha)
        temp = F.softplus(self.veto_temp_raw.float()).clamp_min(1e-3).view(1, 1, Ha)
        strength = torch.sigmoid(self.veto_scale_raw.float()).view(1, 1, Ha)

        veto_prob = torch.sigmoid((surprise - threshold) / temp)
        keep_gate = 1.0 - strength * veto_prob  # [B, N, Ha] in (1 - strength, 1)

        out_a_gated = (out_a.view(B, N, Ha, dh) * keep_gate.unsqueeze(-1).to(out_a.dtype)).reshape(B, N, Da)
        if vm is not None:
            out_a_gated = out_a_gated * vm.unsqueeze(-1).to(out_a_gated.dtype)

        # Record lightweight detached statistics (no GPU->CPU sync here!)
        with torch.no_grad():
            if vm is not None:
                vm_f = vm.unsqueeze(-1).float()
                denom = (vm_f.sum() * float(Ha)).clamp_min(1.0)
                gate_mean = (keep_gate * vm_f).sum() / denom
                veto_rate = ((veto_prob > 0.5).float() * vm_f).sum() / denom
                dn_denom = (vm_f.sum() * float(self.h_delta)).clamp_min(1.0)
                dn_mean = (dn * vm_f).sum() / dn_denom
                dn_max = (dn * vm_f).max()
            else:
                gate_mean = keep_gate.mean()
                veto_rate = (veto_prob > 0.5).float().mean()
                dn_mean = dn.mean()
                dn_max = dn.max()
            self._last_veto_stats = {
                "veto_gate_mean": gate_mean.detach(),
                "veto_rate": veto_rate.detach(),
                "delta_norm_mean": dn_mean.detach(),
                "delta_norm_max": dn_max.detach(),
            }
        return out_a_gated

    def estimate_flops_b1(self, N: int) -> float:
        N_eff = int(N) * self.n_householder
        C = min(self.chunk_size, max(1, N_eff))
        N_pad = N_eff + ((-N_eff) % C)
        nc = N_pad // C
        gate_flops = (2.0 * float(N) * float(self.d_model * self.d_delta)) if self.delta_g_proj is not None else 0.0
        qkv_out_dim = 3 * self.d_attn + self.qkv_mult * self.d_delta + self.d_model
        proj_ffn = (
            2.0 * float(N) * float(self.d_model * qkv_out_dim + 3 * self.d_model * self.ffn.w_down.in_features)
            + gate_flops
        )
        if self.h_attn > 0:
            W = self.window_size
            sdpa = float(4 * N * N * self.d_attn) if N <= W else float(8 * (N + ((-N) % W)) * W * self.d_attn)
        else:
            sdpa = 0.0
        wy = 6.0 * float(N_pad * C * self.d_delta) + 6.0 * float(max(0, nc - 1) * C * self.d_delta * self.head_dim)
        return proj_ffn + sdpa + wy

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        vm_is_right_pad: Optional[bool] = None,
    ) -> torch.Tensor:
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()

        if self.use_dw_conv and self.dw_conv is not None and self.conv_norm is not None:
            if self.dw_conv_mode == "delta_only":
                x_a = self.norm1(x)
                x_b = self.norm1(x + self.dw_conv(self.conv_norm(x), valid_mask=vm_clean))
            else:
                x = x + self.dw_conv(self.conv_norm(x), valid_mask=vm_clean)
                x_a = x_b = self.norm1(x)
        else:
            x_a = x_b = self.norm1(x)

        out_b, _, delta_norm, _ = self._forward_branch_b(
            x_b, vm=vm_clean, streaming=False, return_final_state=False, return_delta_norm=self.use_delta_veto
        )
        if self.h_attn > 0:
            out_a = self._forward_branch_a(x_a, vm=vm_clean, vm_is_right_pad=vm_is_right_pad)
            if self.use_delta_veto:
                assert delta_norm is not None
                out_a = self._apply_delta_veto(out_a, delta_norm, vm=vm_clean)
            merged = torch.cat([out_a, out_b], dim=-1)
        else:
            merged = out_b

        x = x + self.resid_drop(self.o_proj(merged))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)
        return x

    def forward_streaming(
        self,
        x: torch.Tensor,
        state: BlockStreamState,
        pos_offset: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, BlockStreamState]:
        """Strictly O(1)-in-N chunk-wise streaming forward matching `forward()` numerically."""
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()

        new_conv_state = state.conv_state
        if self.use_dw_conv and self.dw_conv is not None and self.conv_norm is not None:
            conv_out, new_conv_state = self.dw_conv.forward_streaming(
                self.conv_norm(x), conv_state=state.conv_state, valid_mask=vm_clean
            )
            if self.dw_conv_mode == "delta_only":
                x_a = self.norm1(x)
                x_b = self.norm1(x + conv_out)
            else:
                x = x + conv_out
                x_a = x_b = self.norm1(x)
        else:
            x_a = x_b = self.norm1(x)

        out_b, new_delta_state, delta_norm, new_delta_conv_state = self._forward_branch_b(
            x_b,
            vm=vm_clean,
            init_state=state.delta_state,
            delta_conv_state=state.delta_conv_state,
            streaming=True,
            return_final_state=True,
            return_delta_norm=self.use_delta_veto,
        )
        if not torch.is_grad_enabled() and new_delta_state is not None:
            new_delta_state = new_delta_state.detach()

        if self.h_attn > 0:
            out_a, new_k_ring, new_v_ring, new_vm_ring = self._forward_branch_a_streaming(
                x_a, state=state, pos_offset=pos_offset, vm=vm_clean
            )
            if self.use_delta_veto:
                assert delta_norm is not None
                out_a = self._apply_delta_veto(out_a, delta_norm, vm=vm_clean)
            merged = torch.cat([out_a, out_b], dim=-1)
        else:
            new_k_ring, new_v_ring, new_vm_ring = None, None, None
            merged = out_b

        x = x + self.resid_drop(self.o_proj(merged))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)

        new_state = BlockStreamState(
            conv_state=new_conv_state,
            delta_conv_state=new_delta_conv_state,
            delta_state=new_delta_state,
            k_ring=new_k_ring,
            v_ring=new_v_ring,
            vm_ring=new_vm_ring,
        )
        return x, new_state


# =============================================================================
# 3. HyperDeltaRTv26 Main Model
# =============================================================================


class HyperDeltaRTv26(BaseModel):
    """HyperDelta-RT v2.6: Stale-Copying-Free Multi-Stage O(N) / O(1)-State Recurrent Transformer."""

    def __init__(self, config: Union[HyperDeltaV26Config, ModelConfig]) -> None:
        if isinstance(config, ModelConfig):
            v26_cfg = HyperDeltaV26Config.from_model_config(config)
            base_cfg = config
        elif isinstance(config, HyperDeltaV26Config):
            v26_cfg = config
            base_cfg = config.to_model_config()
        else:
            raise TypeError(f"Expected HyperDeltaV26Config or ModelConfig, got {type(config)}")

        super().__init__(base_cfg)
        self.v26_config = v26_cfg

        d = int(v26_cfg.d_model)
        H = int(v26_cfg.n_heads)
        d_ff = v26_cfg.resolved_d_ff()
        self.norm_eps = float(v26_cfg.norm_eps)
        self.is_causal = True

        self.attn_mode = v26_cfg.attn_mode
        self.window_size = v26_cfg.resolved_window_size()
        self.n_prelude_layers = int(v26_cfg.n_prelude_layers)
        self.n_core_layers = int(v26_cfg.n_core_layers)
        self.n_coda_layers = int(v26_cfg.n_coda_layers)
        self.delta_head_ratio = float(v26_cfg.delta_head_ratio)
        self.pos_encoding = v26_cfg.pos_encoding
        self.rope_base = float(v26_cfg.rope_base)
        self.delta_gate_init = v26_cfg.delta_gate_init
        self.dw_conv_mode = v26_cfg.dw_conv_mode
        self.head_o_norm = bool(v26_cfg.head_o_norm)
        self.emb_scale_sqrt_d = bool(v26_cfg.emb_scale_sqrt_d)
        self._emb_scale = math.sqrt(float(d)) if self.emb_scale_sqrt_d else 1.0
        self.qk_norm_init = float(v26_cfg.qk_norm_init)
        self.clean_t0_core = bool(v26_cfg.clean_t0_core)
        self.chunk_size = int(v26_cfg.chunk_size)
        self.stream_chunk_tokens = int(v26_cfg.stream_chunk_tokens)
        self.checkpoint_macro_tokens = v26_cfg.checkpoint_macro_tokens
        self.triton_save_fp32 = bool(v26_cfg.triton_save_fp32)
        self.use_dw_conv = bool(v26_cfg.use_dw_conv)
        self.prelude_dw_conv = bool(v26_cfg.prelude_dw_conv)
        self.delta_qkv_conv_kernel = int(v26_cfg.delta_qkv_conv_kernel)
        self.use_delta_out_gate = bool(v26_cfg.use_delta_out_gate)
        self.use_branch_norm = bool(v26_cfg.use_branch_norm)
        self.input_inject_mode = bool(v26_cfg.input_inject_mode)
        self.banach_contraction = bool(v26_cfg.banach_contraction)
        self.residual_core_mode = bool(v26_cfg.residual_core_mode)
        self.lyapunov_r_max = float(v26_cfg.lyapunov_r_max)
        self.lyapunov_eps = float(v26_cfg.lyapunov_eps)
        self.use_lyapunov_brake = bool(v26_cfg.use_lyapunov_brake) and (
            (self.lyapunov_r_max > 0.0) if (self.input_inject_mode or self.residual_core_mode) else (self.lyapunov_eps > 0.0)
        )
        self.lyapunov_power = int(v26_cfg.lyapunov_power)
        self.recur_gate_bias_init = v26_cfg.resolved_recur_gate_bias_init()
        self.beta_max = float(v26_cfg.beta_max)
        self.n_householder = int(v26_cfg.n_householder)
        self.b1_bias_init: Optional[float] = v26_cfg.b1_bias_init
        self.householder_layers: Optional[Tuple[int, ...]] = v26_cfg.householder_layers
        self.use_qk_norm = bool(v26_cfg.use_qk_norm)
        self.qk_norm_attn = bool(v26_cfg.qk_norm_attn)
        self.logit_softcap = float(v26_cfg.logit_softcap)

        self.emb_dropout = float(v26_cfg.dropout if v26_cfg.emb_dropout is None else v26_cfg.emb_dropout)
        self.attn_dropout = float(v26_cfg.dropout if v26_cfg.attn_dropout is None else v26_cfg.attn_dropout)
        self.z_loss_weight = float(v26_cfg.z_loss_weight)

        self.thinking_steps = int(v26_cfg.thinking_steps)
        self.k_train = v26_cfg.resolved_k_train()
        self.k_eval = v26_cfg.resolved_k_eval()
        self.t_train_min = max(1, int(v26_cfg.t_train_min))
        self.t_train_max = v26_cfg.resolved_t_train_max()
        self.depth_sigma = float(v26_cfg.depth_sigma)
        self.randomize_depth = bool(v26_cfg.randomize_depth)
        self.gradient_checkpointing = bool(v26_cfg.gradient_checkpointing)

        self.sigma_init = float(v26_cfg.branch_sigma_init)
        self.sigma_min = float(v26_cfg.branch_sigma_min)
        self.max_branch_pool = int(v26_cfg.max_branch_pool)
        self.tau_w_train = float(v26_cfg.tau_w_train)
        self.tau_w_eval = float(v26_cfg.tau_w_eval)
        self.selection_mode = str(v26_cfg.selection_mode)
        self.stream_vocab_threshold = int(v26_cfg.stream_vocab_threshold)
        self.stream_tok_chunk = int(v26_cfg.stream_tok_chunk)

        self.d_emb: Optional[int] = (
            int(v26_cfg.d_emb) if (v26_cfg.d_emb is not None and int(v26_cfg.d_emb) != d) else None
        )
        self.emb_dim = self.d_emb if self.d_emb is not None else d

        # 1. Token embedding (`tok_emb` matches AdamW embed routing in `build_v2_optimizer`)
        self.tok_emb = nn.Embedding(v26_cfg.vocab_size, self.emb_dim)
        self.emb_in_proj: Optional[nn.Linear] = (
            nn.Linear(self.emb_dim, d, bias=False) if self.d_emb is not None else None
        )
        self.emb_drop = nn.Dropout(self.emb_dropout) if self.emb_dropout > 0.0 else nn.Identity()

        def _layer_n_householder(global_idx: int) -> int:
            if self.householder_layers is None:
                return self.n_householder
            return self.n_householder if (global_idx in self.householder_layers) else 1

        def _make_block(
            use_dw_conv_override: Optional[bool] = None,
            n_householder_override: Optional[int] = None,
        ) -> HyperDeltaBlockV26:
            return HyperDeltaBlockV26(
                d_model=d,
                n_heads=H,
                d_ff=d_ff,
                attn_mode=self.attn_mode,
                delta_head_ratio=self.delta_head_ratio,
                window_size=self.window_size,
                pos_encoding=self.pos_encoding,
                rope_base=self.rope_base,
                use_dw_conv=(self.use_dw_conv if use_dw_conv_override is None else bool(use_dw_conv_override)),
                dw_conv_mode=self.dw_conv_mode,
                delta_qkv_conv_kernel=self.delta_qkv_conv_kernel,
                use_delta_out_gate=self.use_delta_out_gate,
                delta_gate_init=self.delta_gate_init,
                chunk_size=self.chunk_size,
                stream_chunk_tokens=self.stream_chunk_tokens,
                checkpoint_macro_tokens=self.checkpoint_macro_tokens,
                triton_save_fp32=self.triton_save_fp32,
                beta_max=self.beta_max,
                n_householder=(self.n_householder if n_householder_override is None else int(n_householder_override)),
                b1_bias_init=self.b1_bias_init,
                use_qk_norm=self.use_qk_norm,
                qk_norm_attn=self.qk_norm_attn,
                dropout=v26_cfg.dropout,
                attn_dropout=self.attn_dropout,
                norm_eps=self.norm_eps,
                use_branch_norm=self.use_branch_norm,
                head_o_norm=self.head_o_norm,
                qk_norm_init=self.qk_norm_init,
                veto_threshold_init=v26_cfg.veto_threshold_init,
                veto_temp_init=v26_cfg.veto_temp_init,
                veto_scale_init=v26_cfg.veto_scale_init,
            )

        # 2. Prelude Stack (v2.6.2/v2.6.3 omits prelude_norm; v2.6.5 enables res_std-scaled dw_conv ONLY on pre0 if prelude_dw_conv=True!)
        self.prelude_blocks = nn.ModuleList(
            [
                _make_block(
                    use_dw_conv_override=(self.use_dw_conv or (self.prelude_dw_conv and i == 0)),
                    n_householder_override=_layer_n_householder(i),
                )
                for i in range(self.n_prelude_layers)
            ]
        )
        self.prelude_norm: Optional[_FusedRMSNorm] = (
            None if (self.input_inject_mode or self.residual_core_mode) else _FusedRMSNorm(d, eps=self.norm_eps)
        )

        # 3. Golden-Angle Parallel World Branch Generator (allocated only when K > 1 or requested)
        self.has_branch_gen = bool(self.k_train > 1 or self.k_eval > 1 or v26_cfg.always_init_branch_gen)
        if self.has_branch_gen:
            br_dim = max(64, d // 4)
            self.branch_h_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(d, eps=self.norm_eps)
            self.branch_h_1: Optional[nn.Linear] = nn.Linear(d, br_dim, bias=False)
            self.branch_h_2: Optional[nn.Linear] = nn.Linear(br_dim, d, bias=False)
            self.sigma_h_raw: Optional[nn.Parameter] = nn.Parameter(
                _inv_softplus_tensor(torch.tensor(max(1e-4, self.sigma_init - self.sigma_min), dtype=torch.float32))
            )
        else:
            self.branch_h_norm = None
            self.branch_h_1 = None
            self.branch_h_2 = None
            self.sigma_h_raw = None
        self._angle_pool_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}

        # 4. Multi-Stage Recurrent Core Stack + Input-Injection (v2.6.3) / Anchor (legacy) + Law #7 Lyapunov Gate
        # v2.7: When n_core_layers == 0 (pure untied T=1 stack), allocate ZERO recurrence parameters (100% DDP clean!).
        if self.n_core_layers == 0:
            self.inject_norm: Optional[_FusedRMSNorm] = None
            self.inject_proj: Optional[nn.Linear] = None
            self.anc_norm: Optional[_FusedRMSNorm] = None
            self.anc_proj: Optional[nn.Linear] = None
            self.anc_scale: Optional[nn.Parameter] = None
            self.core_blocks = nn.ModuleList([])
            self.core_out_norm: Optional[_FusedRMSNorm] = None
            self.gate_norm: Optional[_FusedRMSNorm] = None
            self.recur_gate: Optional[nn.Linear] = None
        else:
            if self.input_inject_mode:
                self.inject_norm = _FusedRMSNorm(d, eps=self.norm_eps)
                self.inject_proj = nn.Linear(d, d, bias=False)
                self.anc_norm = None
                self.anc_proj = None
                self.anc_scale = None
            else:
                self.inject_norm = None
                self.inject_proj = None
                self.anc_norm = _FusedRMSNorm(d, eps=self.norm_eps)
                self.anc_proj = nn.Linear(d, d, bias=False)
                self.anc_scale = (
                    nn.Parameter(torch.full((d,), 0.1, dtype=torch.float32)) if self.residual_core_mode else None
                )
            self.core_blocks = nn.ModuleList(
                [
                    _make_block(n_householder_override=_layer_n_householder(self.n_prelude_layers + i))
                    for i in range(self.n_core_layers)
                ]
            )
            self.core_out_norm = (
                None if (self.input_inject_mode or self.residual_core_mode) else _FusedRMSNorm(d, eps=self.norm_eps)
            )
            self.gate_norm = _FusedRMSNorm(d, eps=self.norm_eps)
            self.recur_gate = nn.Linear(d, d, bias=True)

        # 5. Coda Stack + Tied (optionally factorized) LM Head
        self.coda_blocks = nn.ModuleList(
            [
                _make_block(
                    n_householder_override=_layer_n_householder(self.n_prelude_layers + self.n_core_layers + i)
                )
                for i in range(self.n_coda_layers)
            ]
        )
        self.final_norm = _FusedRMSNorm(d, eps=self.norm_eps)
        self.emb_out_proj: Optional[nn.Linear] = (
            nn.Linear(d, self.emb_dim, bias=False) if self.d_emb is not None else None
        )
        self.lm_head = nn.Linear(self.emb_dim, v26_cfg.vocab_size, bias=False)
        if v26_cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.reset_parameters()

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        raw_emb = self.tok_emb(input_ids)
        if self.emb_in_proj is not None:
            raw_emb = self.emb_in_proj(raw_emb)
        if self.emb_scale_sqrt_d:
            raw_emb = raw_emb * self._emb_scale
        return self.emb_drop(raw_emb)

    def project_lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project hidden states `[..., d_model]` -> raw un-capped logits `[..., vocab_size]`."""
        if self.emb_out_proj is not None:
            return self.lm_head(self.emb_out_proj(hidden))
        return self.lm_head(hidden)

    def compute_chunked_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        loss_mask: Optional[torch.Tensor] = None,
        chunk_tokens: int = 128,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Memory-efficient token-chunked CE + z-loss directly from hidden states (for V=100,352!)."""
        return chunked_cross_entropy_loss(
            hidden,
            self.project_lm_head,
            targets,
            ignore_index=ignore_index,
            loss_mask=loss_mask,
            logit_softcap=self.logit_softcap,
            z_loss_weight=self.z_loss_weight if self.training else 0.0,
            chunk_tokens=chunk_tokens,
            use_checkpoint=use_checkpoint,
        )

    @property
    def supports_variable_steps(self) -> bool:
        return self.n_core_layers > 0

    def reset_parameters(self) -> None:
        if (not self.use_dw_conv) or self.banach_contraction:
            # v2.6.4: Scale residual init by single-pass depth `L_pre + L_core + L_coda`
            # (fixes 1.87x under-scaled o_proj/w_down when T=4 inflated n_eff_init to 42!).
            n_eff_init = max(1, self.n_prelude_layers + self.n_core_layers + self.n_coda_layers)
        else:
            n_eff_init = max(1, self.n_prelude_layers + self.n_core_layers * max(1, self.thinking_steps) + self.n_coda_layers)
        res_std = 0.02 / math.sqrt(2.0 * float(n_eff_init))

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if self.emb_in_proj is not None:
            nn.init.normal_(self.emb_in_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.emb_dim)))
        if self.emb_out_proj is not None:
            nn.init.normal_(self.emb_out_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.v26_config.d_model)))
        if not self.v26_config.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        for stack_idx, stack in enumerate((self.prelude_blocks, self.core_blocks, self.coda_blocks)):
            for blk_idx, blk in enumerate(stack):
                init_transformer_weights(blk, std=0.02, residual_scale=n_eff_init)
                nn.init.normal_(blk.o_proj.weight, mean=0.0, std=res_std)
                nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=res_std)
                if blk.dw_conv is not None:
                    # v2.6.5: Prelude-0 dw_conv uses `res_std` (NOT 0.02 which was 9.2x overscaled in v2.6.3!)
                    dw_std = res_std if (self.prelude_dw_conv and stack_idx == 0 and blk_idx == 0) else 0.02
                    nn.init.normal_(blk.dw_conv.conv.weight, mean=0.0, std=dw_std)
                    if blk.dw_conv.conv.bias is not None:
                        nn.init.zeros_(blk.dw_conv.conv.bias)
                if blk.delta_qkv_conv is not None:
                    # v2.6.1 / D3 parity: Non-residual Branch B QKV short conv uses Kaiming Uniform
                    # (U(-1/sqrt(k), 1/sqrt(k)), std ~ 0.29 for k=4) so post-SiLU Q/K/V stay lively!
                    blk.delta_qkv_conv.conv.reset_parameters()
                    if blk.delta_qkv_conv.conv.bias is not None:
                        nn.init.zeros_(blk.delta_qkv_conv.conv.bias)
                blk.reset_gate_biases()

        if self.inject_proj is not None:
            # v2.6.5: Scale inject_proj by `res_std` when `prelude_dw_conv=True` (cuts Step-0 shock 4.9x &
            # recur_gate grad 5.8x on wide+deep d=512 while keeping g_inj live); legacy v2.6.3/v2.6.4 keeps 0.02!
            inj_std = res_std if self.prelude_dw_conv else 0.02
            nn.init.normal_(self.inject_proj.weight, mean=0.0, std=inj_std)
        if self.anc_proj is not None:
            nn.init.normal_(self.anc_proj.weight, mean=0.0, std=res_std)
        if self.anc_scale is not None:
            nn.init.constant_(self.anc_scale, 0.1)
        if self.recur_gate is not None:
            nn.init.normal_(self.recur_gate.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.recur_gate.bias, self.recur_gate_bias_init)

        if self.has_branch_gen:
            assert self.branch_h_1 is not None and self.branch_h_2 is not None and self.sigma_h_raw is not None
            nn.init.normal_(self.branch_h_1.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.branch_h_2.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                val_t = _inv_softplus_tensor(
                    torch.tensor(max(1e-4, self.sigma_init - self.sigma_min), dtype=torch.float32)
                )
                self.sigma_h_raw.copy_(val_t.to(self.sigma_h_raw))

    def _sample_train_depth(self) -> int:
        if self.t_train_min >= self.t_train_max:
            return self.t_train_min
        mu = math.log(max(1.0, float(self.thinking_steps))) - 0.5 * (self.depth_sigma ** 2)
        rate = max(0.1, math.exp(mu + self.depth_sigma * float(torch.randn(1).item())))
        sampled = 1 + int(torch.poisson(torch.tensor(rate)).item())
        return max(self.t_train_min, min(self.t_train_max, sampled))

    def _select_world_branch_ids(self, K: int, device: torch.device) -> torch.Tensor:
        if K == 1:
            return torch.zeros((1,), device=device, dtype=torch.long)
        if self.training:
            pool = self.max_branch_pool
            if K - 1 <= pool:
                perm = torch.randperm(pool, device=device)[: K - 1] + 1
            else:
                perm = torch.randint(1, pool + 1, (K - 1,), device=device)
            return torch.cat([torch.zeros((1,), device=device, dtype=torch.long), perm], dim=0)
        return torch.arange(0, K, device=device, dtype=torch.long)

    def _get_cos_sin(
        self, branch_ids: torch.Tensor, dim: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_id = int(branch_ids.max().item())
        if max_id <= self.max_branch_pool:
            cached = self._angle_pool_cache.get(device)
            if cached is None:
                ks_pool = torch.arange(0, self.max_branch_pool + 1, device=device, dtype=torch.long)
                ang = _golden_angles(ks_pool, dim // 2, device=device)
                cached = (torch.cos(ang), torch.sin(ang))
                self._angle_pool_cache[device] = cached
            cos_buf, sin_buf = cached
            return cos_buf[branch_ids].to(dtype=dtype), sin_buf[branch_ids].to(dtype=dtype)
        ang = _golden_angles(branch_ids, dim // 2, device=device)
        return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)

    def _compute_anchor(self, x: torch.Tensor, valid_bool: Optional[torch.Tensor]) -> torch.Tensor:
        assert self.anc_norm is not None and self.anc_proj is not None
        x_anc = self.anc_proj(self.anc_norm(x))
        if self.anc_scale is not None:
            x_anc = x_anc * self.anc_scale.to(dtype=x_anc.dtype)
        if valid_bool is not None:
            x_anc = x_anc * valid_bool.unsqueeze(-1).to(x_anc.dtype)
        return x_anc

    def _init_parallel_worlds(
        self,
        x: torch.Tensor,
        valid_bool: Optional[torch.Tensor],
        K: int,
        sigma_scale: float = 1.0,
    ) -> torch.Tensor:
        B, N, D = x.shape
        device, dtype = x.device, x.dtype

        if self.input_inject_mode or self.residual_core_mode:
            # v2.6.2/v2.6.3: Preserve the unbroken residual stream scale (ZERO `_unit_sphere_rms` wall!)
            h_base = x
            if valid_bool is not None:
                h_base = h_base * valid_bool.unsqueeze(-1).to(dtype)
            if K == 1 or not self.has_branch_gen:
                return h_base

            assert self.branch_h_norm is not None and self.branch_h_1 is not None and self.branch_h_2 is not None
            assert self.sigma_h_raw is not None

            branch_ids = self._select_world_branch_ids(K, device)
            nonzero_mask = (branch_ids > 0).to(dtype=dtype)

            b_h = _unit_sphere_rms(
                self.branch_h_2(F.silu(self.branch_h_1(self.branch_h_norm(x)))), eps=self.norm_eps
            )
            cos_h, sin_h = self._get_cos_sin(branch_ids, D, device=device, dtype=dtype)
            b_h_rot = _apply_block_rot(
                b_h.unsqueeze(1).expand(B, K, N, D),
                cos_h.view(1, K, 1, D // 2),
                sin_h.view(1, K, 1, D // 2),
            )
            sh_raw = self.sigma_h_raw if torch.is_grad_enabled() else self.sigma_h_raw.detach()
            sigma_h = (self.sigma_min + F.softplus(sh_raw)) * float(sigma_scale)
            scale_h = (sigma_h.to(dtype) * nonzero_mask).view(1, K, 1, 1)
            # Match perturbation amplitude to x's own per-token RMS so world 0..K-1 stay on the exact residual scale
            x_rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.norm_eps).sqrt().to(dtype)
            h_worlds = h_base.unsqueeze(1) + (scale_h * x_rms.unsqueeze(1)) * b_h_rot
            h_worlds = torch.cat([h_base.unsqueeze(1), h_worlds[:, 1:]], dim=1)
            if valid_bool is not None:
                h_worlds = h_worlds * valid_bool.view(B, 1, N, 1).to(dtype)
            return h_worlds.reshape(B * K, N, D)

        # Legacy v2.6.0/v2.6.1 unit-sphere world init
        h_base = _unit_sphere_rms(x, eps=self.norm_eps)
        if valid_bool is not None:
            h_base = h_base * valid_bool.unsqueeze(-1).to(dtype)

        if K == 1 or not self.has_branch_gen:
            return h_base

        assert self.branch_h_norm is not None and self.branch_h_1 is not None and self.branch_h_2 is not None
        assert self.sigma_h_raw is not None

        branch_ids = self._select_world_branch_ids(K, device)
        nonzero_mask = (branch_ids > 0).to(dtype=dtype)

        b_h = _unit_sphere_rms(
            self.branch_h_2(F.silu(self.branch_h_1(self.branch_h_norm(x)))), eps=self.norm_eps
        )
        cos_h, sin_h = self._get_cos_sin(branch_ids, D, device=device, dtype=dtype)
        b_h_rot = _apply_block_rot(
            b_h.unsqueeze(1).expand(B, K, N, D),
            cos_h.view(1, K, 1, D // 2),
            sin_h.view(1, K, 1, D // 2),
        )
        sh_raw = self.sigma_h_raw if torch.is_grad_enabled() else self.sigma_h_raw.detach()
        sigma_h = (self.sigma_min + F.softplus(sh_raw)) * float(sigma_scale)
        scale_h = (sigma_h.to(dtype) * nonzero_mask).view(1, K, 1, 1)
        h_worlds = _unit_sphere_rms(h_base.unsqueeze(1) + scale_h * b_h_rot, eps=self.norm_eps)
        h_worlds = torch.cat([h_base.unsqueeze(1), h_worlds[:, 1:]], dim=1)
        if valid_bool is not None:
            h_worlds = h_worlds * valid_bool.view(B, 1, N, 1).to(dtype)
        return h_worlds.reshape(B * K, N, D)

    def _apply_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        if self.logit_softcap > 0.0:
            cap = self.logit_softcap
            return cap * torch.tanh(logits / cap)
        return logits

    @staticmethod
    def _compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits.float(), dim=-1)
        p = log_p.exp()
        return -(p * log_p).sum(dim=-1).clamp_min(1e-6)

    @staticmethod
    def _compute_z_loss_tensor(
        logits: torch.Tensor,
        valid_bool: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        lse_sq = torch.logsumexp(logits.float(), dim=-1).pow(2)
        if valid_bool is not None:
            vm = valid_bool.to(device=logits.device, dtype=torch.float32)
            while vm.ndim < lse_sq.ndim:
                vm = vm.unsqueeze(1)
            vm = vm.expand_as(lse_sq)
            return (lse_sq * vm).sum() / vm.sum().clamp_min(1.0)
        return lse_sq.mean()

    @staticmethod
    def _detect_left_pad(vm: torch.Tensor) -> Tuple[bool, torch.Tensor]:
        has_any = vm.any(dim=1)
        first_valid = vm.to(dtype=torch.int64).argmax(dim=1)
        lead_pad = torch.where(has_any, first_valid, torch.zeros_like(first_valid))
        needs_shift = bool((lead_pad > 0).any().item())
        return needs_shift, lead_pad

    @staticmethod
    def _shift_left_pad_ids(
        input_ids: torch.Tensor, vm: torch.Tensor, lead_pad: torch.Tensor, pad_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, N = input_ids.shape
        pos = torch.arange(N, dtype=torch.int64, device=input_ids.device).unsqueeze(0)
        src_pos = pos + lead_pad.unsqueeze(1)
        in_range = src_pos < N
        src_clamped = src_pos.clamp(max=N - 1)
        x_shifted = torch.where(
            in_range, input_ids.gather(1, src_clamped), torch.full_like(input_ids, int(pad_id))
        )
        m_shifted = torch.where(in_range, vm.gather(1, src_clamped), torch.zeros_like(vm))
        return x_shifted, m_shifted

    @staticmethod
    def _unshift_left_pad_tensor(
        tensor: torch.Tensor, vm: torch.Tensor, lead_pad: torch.Tensor
    ) -> torch.Tensor:
        B, N = vm.shape
        pos = torch.arange(N, dtype=torch.int64, device=tensor.device).unsqueeze(0)
        src_pos = (pos - lead_pad.unsqueeze(1)).clamp(min=0)
        valid_out = (pos >= lead_pad.unsqueeze(1)) & vm
        tail_shape = tensor.shape[2:]
        flat = tensor.reshape(B, N, -1)
        C = flat.size(-1)
        restored = flat.gather(1, src_pos.unsqueeze(-1).expand(B, N, C))
        restored = restored * valid_out.unsqueeze(-1).to(dtype=flat.dtype)
        return restored.reshape((B, N) + tail_shape)

    def _run_block(
        self,
        blk: HyperDeltaBlockV26,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        vm_is_right_pad: Optional[bool],
        use_ckpt: bool,
    ) -> torch.Tensor:
        if use_ckpt:
            return checkpoint(blk, x, mask, vm_is_right_pad, use_reentrant=False)
        return blk(x, attention_mask=mask, vm_is_right_pad=vm_is_right_pad)

    def _outer_input_inject_lyapunov_update(
        self,
        z: torch.Tensor,
        delta_z: torch.Tensor,
        x_pre: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """v2.6.3 / v2.6.4 Input-Injected Law #7 Lyapunov contraction directly on latent hypothesis `z`.

        - When `banach_contraction=True` (v2.6.4 P0 fix): exact convex Banach contraction
          `e = delta_z - z; r = ||e||_rms / (||z||_rms + ||x_pre||_rms + 1e-6);`
          `brake = rsqrt(1 + (r / r_max)^2); z_next = z + (g * brake) * e == (1 - alpha) * z + alpha * delta_z`.
          Has exact fixed point `z* = delta_z*` and strictly bounded `||z_T||` for ALL `T -> infinity`!
        - When `banach_contraction=False` (legacy v2.6.3 bit-identical compat):
          additive update `z_next = z + (g * brake) * delta_z`.
        - When `use_lyapunov_brake=False` (Ablation B): `brake = 1.0`.
        """
        g = torch.sigmoid(self.recur_gate(self.gate_norm(z)))
        if self.banach_contraction:
            e = delta_z - z
            if self.use_lyapunov_brake and self.lyapunov_r_max > 0.0:
                e_rms = e.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
                z_rms = z.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
                x_rms = x_pre.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
                r = e_rms / (z_rms + x_rms + 1e-6)
                brake = torch.rsqrt(1.0 + (r / float(self.lyapunov_r_max)).pow(2))
                step = (g.float() * brake).to(e.dtype) * e
            else:
                step = g * e
            z_next = z + step
        else:
            if self.use_lyapunov_brake and self.lyapunov_r_max > 0.0:
                dz_rms = delta_z.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
                z_rms = z.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
                x_rms = x_pre.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
                r = dz_rms / (z_rms + x_rms + 1e-6)
                brake = torch.rsqrt(1.0 + (r / float(self.lyapunov_r_max)).pow(2))
                step = (g.float() * brake).to(delta_z.dtype) * delta_z
            else:
                step = g * delta_z
            z_next = z + step
        if mask is not None:
            z_next = z_next * mask.unsqueeze(-1).to(z_next.dtype)
        return z_next

    def _outer_residual_lyapunov_update(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """v2.6.2 Scale-invariant Law #7 Lyapunov contraction directly on core refinement `delta_u = u - h`.

        - At small relative steps `r = ||delta_u||_rms / (||h||_rms + eps) << r_max`:
          `brake = 1 / sqrt(1 + (r / r_max)^2) -> 1.0` (ZERO small-gradient killing!).
        - At large steps (deep `T = 8..16+` OOD divergence):
          `||brake * delta_u||_rms <= r_max * ||h||_rms` (exact bounded Lyapunov contraction!).
        - When `use_lyapunov_brake=False` (Ablation B): `brake = 1.0` (raw unbraked residual recurrence).
        """
        delta_u = u - h
        g = torch.sigmoid(self.recur_gate(self.gate_norm(h)))
        if self.use_lyapunov_brake and self.lyapunov_r_max > 0.0:
            du_rms = delta_u.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
            h_rms = h.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
            r = du_rms / (h_rms + 1e-6)
            brake = torch.rsqrt(1.0 + (r / float(self.lyapunov_r_max)).pow(2))
            step = (g.float() * brake).to(delta_u.dtype) * delta_u
        else:
            step = g * delta_u
        h_next = h + step
        if mask is not None:
            h_next = h_next * mask.unsqueeze(-1).to(h_next.dtype)
        return h_next

    def _outer_lyapunov_update(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert self.core_out_norm is not None
        u_prop = _unit_sphere_rms(self.core_out_norm(u), eps=self.norm_eps)
        g = torch.sigmoid(self.recur_gate(self.gate_norm(h)))
        if self.use_lyapunov_brake and self.lyapunov_eps > 0.0:
            diff = u_prop.float() - h.float()
            delta_sq = diff.pow(2).mean(dim=-1, keepdim=True)
            if self.lyapunov_power == 2:
                eps_sq = self.lyapunov_eps * self.lyapunov_eps
                brake = delta_sq / (delta_sq + eps_sq)
            else:
                delta_p = delta_sq.clamp_min(1e-12).pow(0.5 * float(self.lyapunov_power))
                brake = delta_p / (delta_p + (self.lyapunov_eps ** float(self.lyapunov_power)))
            g = g * brake.to(g.dtype)
        h_next = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=self.norm_eps)
        if mask is not None:
            h_next = h_next * mask.unsqueeze(-1).to(h_next.dtype)
        return h_next

    def _collect_veto_metrics(self) -> Dict[str, float]:
        if self.attn_mode != "delta_veto":
            return {}
        g_vals: List[torch.Tensor] = []
        r_vals: List[torch.Tensor] = []
        dm_vals: List[torch.Tensor] = []
        dx_vals: List[torch.Tensor] = []
        for stack in (self.prelude_blocks, self.core_blocks, self.coda_blocks):
            for blk in stack:
                st = blk._last_veto_stats
                if st is not None:
                    g_vals.append(st["veto_gate_mean"])
                    r_vals.append(st["veto_rate"])
                    dm_vals.append(st["delta_norm_mean"])
                    dx_vals.append(st["delta_norm_max"])
        if not g_vals:
            return {}
        return {
            "veto_gate_mean": float(torch.stack(g_vals).mean().item()),
            "veto_rate": float(torch.stack(r_vals).mean().item()),
            "delta_norm_mean": float(torch.stack(dm_vals).mean().item()),
            "delta_norm_max": float(torch.stack(dx_vals).max().item()),
        }

    def _entropy_free_energy_mix(
        self,
        coda_worlds: torch.Tensor,
        valid_bool: Optional[torch.Tensor],
        return_world_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, K, N, _ = coda_worlds.shape
        V = self.v26_config.vocab_size
        tau_w = self.tau_w_train if self.training else self.tau_w_eval
        need_z = bool(self.training and self.z_loss_weight > 0.0)
        use_stream = (
            (V > self.stream_vocab_threshold)
            and (not return_world_logits)
            and (N > self.stream_tok_chunk)
        )
        use_stream_ckpt = bool(use_stream and self.training and self.gradient_checkpointing and torch.is_grad_enabled())

        if use_stream:
            logits_chunks: List[torch.Tensor] = []
            w_chunks: List[torch.Tensor] = []
            h_chunks: List[torch.Tensor] = []
            z_sum = torch.zeros((), device=coda_worlds.device, dtype=torch.float32)
            z_cnt = torch.zeros((), device=coda_worlds.device, dtype=torch.float32)
            cs = self.stream_tok_chunk

            def _run_chunk(cw_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                L_raw_c = self.project_lm_head(cw_c)
                lse_sq_c = (
                    torch.logsumexp(L_raw_c.float(), dim=-1).pow(2)
                    if need_z
                    else torch.zeros(cw_c.shape[:3], device=cw_c.device, dtype=torch.float32)
                )
                L_c = self._apply_softcap(L_raw_c)
                H_c = self._compute_entropy_from_logits(L_c)
                phi_c = torch.log(H_c + 1e-5)
                if self.selection_mode == "mean_logits":
                    w_c = torch.full_like(phi_c, 1.0 / float(K))
                    out_c = L_c.float().mean(dim=1)
                else:
                    w_c = F.softmax(-phi_c / tau_w, dim=1).detach()
                    log_p_c = F.log_softmax(L_c.float(), dim=-1)
                    out_c = torch.logsumexp(torch.log(w_c.clamp_min(1e-12)).unsqueeze(-1) + log_p_c, dim=1)
                return out_c, w_c, H_c, lse_sq_c

            for s in range(0, N, cs):
                e = min(N, s + cs)
                cw_slice = coda_worlds[:, :, s:e, :]
                if use_stream_ckpt:
                    out_c, w_c, H_c, lse_sq_c = checkpoint(_run_chunk, cw_slice, use_reentrant=False)
                else:
                    out_c, w_c, H_c, lse_sq_c = _run_chunk(cw_slice)

                if need_z:
                    if valid_bool is not None:
                        vm_c = valid_bool[:, s:e].unsqueeze(1).expand_as(lse_sq_c).float()
                        z_sum = z_sum + (lse_sq_c * vm_c).sum()
                        z_cnt = z_cnt + vm_c.sum()
                    else:
                        z_sum = z_sum + lse_sq_c.sum()
                        z_cnt = z_cnt + float(lse_sq_c.numel())

                logits_chunks.append(out_c)
                w_chunks.append(w_c)
                h_chunks.append(H_c)

            z_raw = (z_sum / z_cnt.clamp_min(1.0)) if need_z else None
            return (
                torch.cat(logits_chunks, dim=1),
                torch.cat(w_chunks, dim=2),
                torch.cat(h_chunks, dim=2),
                None,
                z_raw,
            )

        L_raw = self.project_lm_head(coda_worlds)
        z_raw = self._compute_z_loss_tensor(L_raw, valid_bool=valid_bool) if need_z else None
        L_k = self._apply_softcap(L_raw)
        H_tok = self._compute_entropy_from_logits(L_k)
        phi = torch.log(H_tok + 1e-5)

        if self.selection_mode == "mean_logits":
            w_sel = torch.full_like(phi, 1.0 / float(K))
            logits_out = L_k.float().mean(dim=1)
        else:
            w_sel = F.softmax(-phi / tau_w, dim=1).detach()
            log_p_k = F.log_softmax(L_k.float(), dim=-1)
            logits_out = torch.logsumexp(torch.log(w_sel.clamp_min(1e-12)).unsqueeze(-1) + log_p_k, dim=1)

        return logits_out, w_sel, H_tok, (L_k if return_world_logits else None), z_raw

    def _mix_worlds_flat(
        self,
        c_worlds_flat: torch.Tensor,
        *,
        need_z: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Pointwise entropy-free-energy mixing on pre-gathered `[M, K, D]` tokens (exact match to `_entropy_free_energy_mix`)."""
        tau_w = self.tau_w_train if self.training else self.tau_w_eval
        L_raw = self.project_lm_head(c_worlds_flat)  # [M, K, V]
        lse_sq = torch.logsumexp(L_raw.float(), dim=-1).pow(2) if need_z else None
        L_k = self._apply_softcap(L_raw)
        H_tok = self._compute_entropy_from_logits(L_k)
        phi = torch.log(H_tok + 1e-5)
        if self.selection_mode == "mean_logits":
            logits_out = L_k.float().mean(dim=1)
        else:
            w_sel = F.softmax(-phi / tau_w, dim=1).detach()
            log_p_k = F.log_softmax(L_k.float(), dim=-1)
            logits_out = torch.logsumexp(torch.log(w_sel.clamp_min(1e-12)).unsqueeze(-1) + log_p_k, dim=1)
        return logits_out, lse_sq

    def compute_chunked_world_loss(
        self,
        c_worlds: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        loss_mask: Optional[torch.Tensor] = None,
        chunk_tokens: int = 128,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Memory-safe pre-gather + chunked CE/z-loss for `K > 1` Golden-Angle worlds (`[B, K, N, D]`).

        Pre-gathers active tokens (`loss_mask > 0` when `z_loss=0`, or `targets != ignore_index` when
        `z_loss > 0`) BEFORE `project_lm_head` & entropy mixing, then chunks by `max(1, chunk_tokens // K)`
        so `[B, N, V]` is NEVER materialized (`< 100 MB` VRAM even at `V=100,352, K=2, N=4096`!).
        """
        B, K, N, D = c_worlds.shape
        cw_flat = c_worlds.permute(0, 2, 1, 3).reshape(B * N, K, D)
        t_flat = targets.reshape(B * N)
        m_flat = loss_mask.reshape(B * N) if loss_mask is not None else None
        valid_all = t_flat != int(ignore_index)
        w_all = (m_flat.to(dtype=torch.float32) * valid_all.float()) if m_flat is not None else valid_all.float()

        zw = float(self.z_loss_weight) if self.training else 0.0
        need_z = zw > 0.0
        active_mask = valid_all if need_z else (w_all > 0.0)
        if not bool(active_mask.any().item()):
            # Keep lm_head & c_worlds attached to graph with exact 0.0 loss (DDP find_unused_parameters=False safe!)
            dummy = (self.project_lm_head(cw_flat[:1]).sum() * 0.0).float()
            return dummy, (dummy if need_z else None)

        cw_act = cw_flat[active_mask]  # [M_act, K, D]
        t_act = t_flat[active_mask]
        w_act = w_all[active_mask]
        M_act = int(cw_act.size(0))
        eff_cs = max(1, int(chunk_tokens) // max(1, K))
        do_ckpt = (
            bool(torch.is_grad_enabled())
            if use_checkpoint is None
            else bool(use_checkpoint and torch.is_grad_enabled())
        )

        ce_sum = torch.zeros((), device=c_worlds.device, dtype=torch.float32)
        z_sum = torch.zeros((), device=c_worlds.device, dtype=torch.float32)
        weight_sum = w_act.sum()

        for s in range(0, M_act, eff_cs):
            e = min(M_act, s + eff_cs)
            cw_s = cw_act[s:e]
            t_s = t_act[s:e]
            w_s = w_act[s:e]

            def _world_chunk_fn(
                cw_in: torch.Tensor,
                _t: torch.Tensor = t_s,
                _w: torch.Tensor = w_s,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                logits_c, lse_sq_c = self._mix_worlds_flat(cw_in, need_z=need_z)
                ce_part = (F.cross_entropy(logits_c, _t, reduction="none") * _w).sum()
                z_part = lse_sq_c.sum() if lse_sq_c is not None else torch.zeros((), device=logits_c.device, dtype=torch.float32)
                return ce_part, z_part

            if do_ckpt:
                ce_part, z_part = checkpoint(_world_chunk_fn, cw_s, use_reentrant=False)
            else:
                ce_part, z_part = _world_chunk_fn(cw_s)

            ce_sum = ce_sum + ce_part
            z_sum = z_sum + z_part

        ce_loss = ce_sum / weight_sum.clamp_min(1.0)
        z_loss = (z_sum / float(max(1, M_act * K))) * zw if need_z else None
        return ce_loss, z_loss

    def _resolve_T_K(self, num_steps: Optional[int], num_worlds: Optional[int]) -> Tuple[int, int]:
        if self.n_core_layers == 0:
            T = 1
        elif num_steps is not None:
            T = int(num_steps)
        elif self.training and self.randomize_depth:
            T = self._sample_train_depth()
        else:
            T = int(self.thinking_steps)
        if T < 1:
            raise ValueError(f"num_steps must be >= 1, got {T}")

        if num_worlds is not None:
            K = max(1, int(num_worlds))
            if K > 1 and not self.has_branch_gen:
                raise ValueError("Cannot request num_worlds > 1 on a K=1 model without branch generators")
        else:
            K = self.k_train if self.training else self.k_eval
        return T, K

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        num_worlds: Optional[int] = None,
        return_world_logits: bool = False,
        sigma_scale: float = 1.0,
        return_hidden: bool = False,
        skip_lm_head: bool = False,
        deep_sup_step_idx: Optional[int] = None,
        deep_sup_weight: float = 0.0,
        chunked_loss_targets: Optional[torch.Tensor] = None,
        chunked_loss_mask: Optional[torch.Tensor] = None,
        ce_chunk_tokens: int = 128,
        **kwargs: Any,
    ) -> ModelOutput:
        T, K = self._resolve_T_K(num_steps, num_worlds)
        B, N = input_ids.shape
        device = input_ids.device

        # Outer causal left-pad compaction
        vm_orig: Optional[torch.Tensor] = None
        did_shift = False
        lead_pad: Optional[torch.Tensor] = None
        ids_work = input_ids
        vm_work: Optional[torch.Tensor] = None

        if attention_mask is not None:
            vm = attention_mask.to(device=device, dtype=torch.bool)
            if not vm.all():
                vm_orig = vm.contiguous()
                did_shift, lead_pad = self._detect_left_pad(vm_orig)
                if did_shift:
                    ids_work, vm_work = self._shift_left_pad_ids(
                        input_ids, vm_orig, lead_pad, pad_id=self.v26_config.pad_token_id
                    )
                    if vm_work.all():
                        vm_work = None
                else:
                    vm_work = vm_orig

        vm_is_right_pad: Optional[bool] = None
        if vm_work is not None:
            vm_is_right_pad = bool(N <= 1 or not bool((~vm_work[:, :-1] & vm_work[:, 1:]).any().item()))

        use_ckpt = bool(self.training and self.gradient_checkpointing and torch.is_grad_enabled())

        # 1. Token embedding + Prelude Stack
        x = self._embed_tokens(ids_work)
        if vm_work is not None:
            x = x * vm_work.unsqueeze(-1).to(x.dtype)
        for blk in self.prelude_blocks:
            x = self._run_block(blk, x, vm_work, vm_is_right_pad, use_ckpt=use_ckpt)
        if self.prelude_norm is not None:
            x = self.prelude_norm(x)
            if vm_work is not None:
                x = x * vm_work.unsqueeze(-1).to(x.dtype)

        # 2. Initialize K parallel worlds & input anchor / pristine x_pre
        h_init = self._init_parallel_worlds(x, vm_work, K=K, sigma_scale=sigma_scale)
        if K > 1:
            mask_bk = (
                vm_work.unsqueeze(1).expand(B, K, N).reshape(B * K, N).contiguous()
                if vm_work is not None
                else None
            )
        else:
            mask_bk = vm_work

        # 3. Multi-Stage Recurrent Core Stack (T passes over L_core distinct untied blocks)
        latents: Optional[List[torch.Tensor]] = [] if return_latents else None
        h_deep_sup: Optional[torch.Tensor] = None

        if self.n_core_layers == 0:
            h = h_init
            if latents is not None:
                latents.append(h.view(B, K, N, -1)[:, 0] if K > 1 else h)
        elif self.input_inject_mode:
            # v2.6.3: Non-collapsing input-injected latent recurrence (causal digital regenerative repeater!)
            x_pre = h_init
            z = torch.zeros_like(x_pre)
            for t_idx in range(T):
                if t_idx == 0:
                    u_t = x_pre
                else:
                    assert self.inject_norm is not None and self.inject_proj is not None
                    u_t = x_pre + self.inject_proj(self.inject_norm(z))
                if mask_bk is not None:
                    u_t = u_t * mask_bk.unsqueeze(-1).to(u_t.dtype)
                y_t = u_t
                for blk in self.core_blocks:
                    y_t = self._run_block(blk, y_t, mask_bk, vm_is_right_pad, use_ckpt=use_ckpt)
                delta_z = y_t - u_t
                if t_idx == 0:
                    z = delta_z
                    if mask_bk is not None:
                        z = z * mask_bk.unsqueeze(-1).to(z.dtype)
                    if self.training and T == 1 and torch.is_grad_enabled():
                        # Keep DDP `find_unused_parameters=False` clean when T == 1 (e.g. weighted_sample)
                        assert self.inject_norm is not None and self.inject_proj is not None
                        z = z + 0.0 * (
                            self.inject_norm.weight.sum()
                            + self.inject_proj.weight.sum()
                            + self.gate_norm.weight.sum()
                            + self.recur_gate.weight.sum()
                            + self.recur_gate.bias.sum()
                        ).to(z.dtype)
                else:
                    z = self._outer_input_inject_lyapunov_update(z, delta_z, x_pre, mask_bk)
                h_cur = x_pre + z
                if mask_bk is not None:
                    h_cur = h_cur * mask_bk.unsqueeze(-1).to(h_cur.dtype)
                if deep_sup_step_idx is not None and t_idx == int(deep_sup_step_idx):
                    h_deep_sup = h_cur
                if latents is not None:
                    latents.append(h_cur.view(B, K, N, -1)[:, 0] if K > 1 else h_cur)
            h = x_pre + z
            if mask_bk is not None:
                h = h * mask_bk.unsqueeze(-1).to(h.dtype)
        else:
            h = h_init
            x_anc_1w = self._compute_anchor(x, vm_work)
            if K > 1:
                x_anc = x_anc_1w.unsqueeze(1).expand(B, K, N, -1).reshape(B * K, N, -1).contiguous()
            else:
                x_anc = x_anc_1w

            for t_idx in range(T):
                u = h + x_anc
                if mask_bk is not None:
                    u = u * mask_bk.unsqueeze(-1).to(u.dtype)
                for blk in self.core_blocks:
                    u = self._run_block(blk, u, mask_bk, vm_is_right_pad, use_ckpt=use_ckpt)
                if self.residual_core_mode:
                    if t_idx == 0:
                        # Pure unbroken Pre-RMSNorm residual pass (zero attenuation!)
                        h = u
                        if mask_bk is not None:
                            h = h * mask_bk.unsqueeze(-1).to(h.dtype)
                        if self.training and T == 1 and torch.is_grad_enabled():
                            # Keep DDP `find_unused_parameters=False` clean when T == 1
                            h = h + 0.0 * (
                                self.recur_gate.weight.sum()
                                + self.recur_gate.bias.sum()
                                + self.gate_norm.weight.sum()
                            ).to(h.dtype)
                    else:
                        h = self._outer_residual_lyapunov_update(h, u, mask_bk)
                elif self.clean_t0_core and t_idx == 0:
                    assert self.core_out_norm is not None
                    h = _unit_sphere_rms(self.core_out_norm(u), eps=self.norm_eps)
                    if mask_bk is not None:
                        h = h * mask_bk.unsqueeze(-1).to(h.dtype)
                    if self.training and T == 1 and torch.is_grad_enabled():
                        h = h + 0.0 * (
                            self.recur_gate.weight.sum() + self.recur_gate.bias.sum() + self.gate_norm.weight.sum()
                        ).to(h.dtype)
                else:
                    h = self._outer_lyapunov_update(h, u, mask_bk)
                if deep_sup_step_idx is not None and t_idx == int(deep_sup_step_idx):
                    h_deep_sup = h
                if latents is not None:
                    latents.append(h.view(B, K, N, -1)[:, 0] if K > 1 else h)

        # 4. Coda Stack (plus optional in-forward deep supervision coda pass for clean DDP compatibility!)
        c = h
        for blk in self.coda_blocks:
            c = self._run_block(blk, c, mask_bk, vm_is_right_pad, use_ckpt=use_ckpt)
        c = self.final_norm(c)
        if mask_bk is not None:
            c = c * mask_bk.unsqueeze(-1).to(c.dtype)

        mid_hidden_out: Optional[torch.Tensor] = None
        if h_deep_sup is not None:
            c_mid = h_deep_sup
            for blk in self.coda_blocks:
                c_mid = self._run_block(blk, c_mid, mask_bk, vm_is_right_pad, use_ckpt=use_ckpt)
            c_mid = self.final_norm(c_mid)
            if mask_bk is not None:
                c_mid = c_mid * mask_bk.unsqueeze(-1).to(c_mid.dtype)
            if K == 1:
                if did_shift and vm_orig is not None and lead_pad is not None:
                    c_mid = self._unshift_left_pad_tensor(c_mid, vm_orig, lead_pad)
                mid_hidden_out = c_mid
            else:
                cm_worlds = c_mid.view(B, K, N, -1)
                if did_shift and vm_orig is not None and lead_pad is not None:
                    cm_worlds = self._unshift_left_pad_tensor(
                        cm_worlds.transpose(1, 2).contiguous(), vm_orig, lead_pad
                    ).transpose(1, 2).contiguous()
                mid_hidden_out = cm_worlds[:, 0]

        # 5. Unshift back to original left-padded positions BEFORE LMHead
        computed_ce_loss: Optional[torch.Tensor] = None
        computed_mid_ce: Optional[torch.Tensor] = None
        computed_total_loss: Optional[torch.Tensor] = None
        world_hidden_out: Optional[torch.Tensor] = None
        use_internal_chunked_loss = chunked_loss_targets is not None

        if K == 1:
            hidden = c
            if did_shift and vm_orig is not None and lead_pad is not None:
                hidden = self._unshift_left_pad_tensor(hidden, vm_orig, lead_pad)
            if use_internal_chunked_loss:
                assert chunked_loss_targets is not None
                computed_ce_loss, z_loss_scaled = self.compute_chunked_loss(
                    hidden,
                    chunked_loss_targets,
                    ignore_index=-100,
                    loss_mask=chunked_loss_mask,
                    chunk_tokens=int(ce_chunk_tokens),
                )
                computed_total_loss = computed_ce_loss + (z_loss_scaled if z_loss_scaled is not None else 0.0)
                if mid_hidden_out is not None and float(deep_sup_weight) > 0.0:
                    w_mid = max(0.0, min(0.9, float(deep_sup_weight)))
                    computed_mid_ce, mid_z_scaled = self.compute_chunked_loss(
                        mid_hidden_out,
                        chunked_loss_targets,
                        ignore_index=-100,
                        loss_mask=chunked_loss_mask,
                        chunk_tokens=int(ce_chunk_tokens),
                    )
                    mid_total = computed_mid_ce + (mid_z_scaled if mid_z_scaled is not None else 0.0)
                    computed_total_loss = (1.0 - w_mid) * computed_total_loss + w_mid * mid_total
                logits = torch.empty((B, 0, self.v26_config.vocab_size), device=device, dtype=hidden.dtype)
                z_raw = (z_loss_scaled / float(self.z_loss_weight)) if (z_loss_scaled is not None and self.z_loss_weight > 0.0) else None
            elif skip_lm_head:
                logits = torch.empty((B, 0, self.v26_config.vocab_size), device=device, dtype=hidden.dtype)
                z_raw = None
            else:
                raw_logits = self.project_lm_head(hidden)
                z_raw = (
                    self._compute_z_loss_tensor(raw_logits, valid_bool=vm_orig)
                    if (self.training and self.z_loss_weight > 0.0)
                    else None
                )
                logits = self._apply_softcap(raw_logits)
            world_logits = None
            hidden_out = hidden
        else:
            c_worlds = c.view(B, K, N, -1)
            if did_shift and vm_orig is not None and lead_pad is not None:
                c_worlds_bn = self._unshift_left_pad_tensor(c_worlds.transpose(1, 2).contiguous(), vm_orig, lead_pad)
                c_worlds = c_worlds_bn.transpose(1, 2).contiguous()
            world_hidden_out = c_worlds
            if use_internal_chunked_loss:
                assert chunked_loss_targets is not None
                computed_ce_loss, z_loss_scaled = self.compute_chunked_world_loss(
                    c_worlds,
                    chunked_loss_targets,
                    ignore_index=-100,
                    loss_mask=chunked_loss_mask,
                    chunk_tokens=int(ce_chunk_tokens),
                )
                computed_total_loss = computed_ce_loss + (z_loss_scaled if z_loss_scaled is not None else 0.0)
                if mid_hidden_out is not None and float(deep_sup_weight) > 0.0:
                    w_mid = max(0.0, min(0.9, float(deep_sup_weight)))
                    computed_mid_ce, mid_z_scaled = self.compute_chunked_loss(
                        mid_hidden_out,
                        chunked_loss_targets,
                        ignore_index=-100,
                        loss_mask=chunked_loss_mask,
                        chunk_tokens=int(ce_chunk_tokens),
                    )
                    mid_total = computed_mid_ce + (mid_z_scaled if mid_z_scaled is not None else 0.0)
                    computed_total_loss = (1.0 - w_mid) * computed_total_loss + w_mid * mid_total
                logits = torch.empty((B, 0, self.v26_config.vocab_size), device=device, dtype=c_worlds.dtype)
                world_logits = None
                z_raw = (z_loss_scaled / float(self.z_loss_weight)) if (z_loss_scaled is not None and self.z_loss_weight > 0.0) else None
            elif skip_lm_head:
                logits = torch.empty((B, 0, self.v26_config.vocab_size), device=device, dtype=c_worlds.dtype)
                world_logits = None
                z_raw = None
            else:
                logits, _, _, world_logits, z_raw = self._entropy_free_energy_mix(
                    c_worlds, valid_bool=vm_orig, return_world_logits=return_world_logits
                )
            hidden_out = c_worlds.mean(dim=1)

        aux_loss: Optional[torch.Tensor] = None
        metrics: Dict[str, Any] = {
            "arch_version": "v2.6",
            "attn_mode": self.attn_mode,
            "window_size": self.window_size,
            "beta_max": self.beta_max,
            "n_householder": self.n_householder,
            "b1_bias_init": self.b1_bias_init,
            "householder_layers": list(self.householder_layers) if self.householder_layers is not None else None,
            "use_lyapunov_brake": self.use_lyapunov_brake,
            "banach_contraction": self.banach_contraction,
            "prelude_dw_conv": self.prelude_dw_conv,
            "triton_save_fp32": self.triton_save_fp32,
            "n_prelude_layers": self.n_prelude_layers,
            "n_core_layers": self.n_core_layers,
            "n_coda_layers": self.n_coda_layers,
            "effective_layers": self.n_prelude_layers + self.n_core_layers * T + self.n_coda_layers,
            "num_steps": T,
            "num_worlds": K,
            "head_dim": int(self.v26_config.d_model // self.v26_config.n_heads),
            "pos_encoding": self.pos_encoding,
            "end_to_end_linear_n": True,
            "kv_cache_o1": True,
            "triton_h_deltascan": bool(input_ids.is_cuda and _v26_triton_enabled()),
        }
        metrics.update(self._collect_veto_metrics())
        if z_raw is not None:
            aux_loss = z_raw * float(self.z_loss_weight)
            metrics["z_loss"] = float(z_raw.detach().item())

        flops_pre = sum(blk.estimate_flops_b1(N) for blk in self.prelude_blocks)
        flops_core = T * sum(blk.estimate_flops_b1(N) for blk in self.core_blocks)
        flops_coda = sum(blk.estimate_flops_b1(N) for blk in self.coda_blocks)
        flops_head = 2.0 * float(N * self.v26_config.d_model * self.v26_config.vocab_size)
        metrics["flops_est"] = (flops_pre + float(K) * (flops_core + flops_coda + flops_head)) * float(B)

        out = ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=torch.tensor(float(T), device=device),
            latents=latents,
            metrics=metrics,
        )
        if return_hidden:
            out.metrics["hidden"] = hidden_out
            if world_hidden_out is not None:
                out.metrics["world_hidden"] = world_hidden_out
        if mid_hidden_out is not None:
            out.metrics["mid_hidden"] = mid_hidden_out
        if computed_total_loss is not None:
            out.metrics["chunked_total_loss"] = computed_total_loss
        if computed_ce_loss is not None:
            out.metrics["chunked_ce_loss"] = computed_ce_loss
        if computed_mid_ce is not None:
            out.metrics["chunked_mid_ce_loss"] = computed_mid_ce
        if return_world_logits and world_logits is not None:
            out.metrics["world_logits"] = world_logits
        return out

    # =========================================================================
    # 4. Strictly O(1)-VRAM Chunk-Wise Streaming Prefill, Eval, and Decode
    # =========================================================================

    def init_streaming_state(
        self,
        num_steps: Optional[int] = None,
        num_worlds: Optional[int] = None,
    ) -> HyperDeltaV26StreamState:
        """Create an empty O(1)-in-N streaming state for any runtime `(T, K)`."""
        T, K = self._resolve_T_K(num_steps, num_worlds)
        return HyperDeltaV26StreamState(
            prelude_states=[BlockStreamState() for _ in range(self.n_prelude_layers)],
            core_states=[[BlockStreamState() for _ in range(self.n_core_layers)] for _ in range(T)],
            coda_states=[BlockStreamState() for _ in range(self.n_coda_layers)],
            num_steps=T,
            num_worlds=K,
            tokens_seen=0,
        )

    def forward_chunk(
        self,
        input_ids: torch.Tensor,
        state: Optional[HyperDeltaV26StreamState] = None,
        *,
        num_steps: Optional[int] = None,
        num_worlds: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        sigma_scale: float = 1.0,
        return_logits: bool = True,
        return_hidden: bool = False,
    ) -> Tuple[Optional[torch.Tensor], HyperDeltaV26StreamState, Optional[torch.Tensor]]:
        """Process a single slice `[B, L]` (`L >= 1`), updating `O(1)` streaming state in-place."""
        if state is None:
            state = self.init_streaming_state(num_steps=num_steps, num_worlds=num_worlds)
        T = state.num_steps
        K = state.num_worlds
        pos_offset = state.tokens_seen
        B, L = input_ids.shape
        device = input_ids.device

        vm_work: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=device, dtype=torch.bool)
            if not vm.all():
                vm_work = vm.contiguous()

        # 1. Token embedding + Prelude
        x = self._embed_tokens(input_ids)
        if vm_work is not None:
            x = x * vm_work.unsqueeze(-1).to(x.dtype)

        new_pre_states: List[BlockStreamState] = []
        for blk, st in zip(self.prelude_blocks, state.prelude_states):
            x, new_st = blk.forward_streaming(x, st, pos_offset=pos_offset, attention_mask=vm_work)
            new_pre_states.append(new_st)
        if self.prelude_norm is not None:
            x = self.prelude_norm(x)
            if vm_work is not None:
                x = x * vm_work.unsqueeze(-1).to(x.dtype)

        # 2. Parallel worlds & anchor / pristine x_pre
        h_init = self._init_parallel_worlds(x, vm_work, K=K, sigma_scale=sigma_scale)
        if K > 1:
            mask_bk = (
                vm_work.unsqueeze(1).expand(B, K, L).reshape(B * K, L).contiguous()
                if vm_work is not None
                else None
            )
        else:
            mask_bk = vm_work

        # 3. Recurrent Core Stack (T passes)
        new_core_states: List[List[BlockStreamState]] = []
        if self.n_core_layers == 0:
            h = h_init
            new_core_states = [[] for _ in range(T)]
        elif self.input_inject_mode:
            x_pre = h_init
            z = torch.zeros_like(x_pre)
            for t_idx in range(T):
                if t_idx == 0:
                    u_t = x_pre
                else:
                    assert self.inject_norm is not None and self.inject_proj is not None
                    u_t = x_pre + self.inject_proj(self.inject_norm(z))
                if mask_bk is not None:
                    u_t = u_t * mask_bk.unsqueeze(-1).to(u_t.dtype)
                y_t = u_t
                pass_states: List[BlockStreamState] = []
                for blk, st in zip(self.core_blocks, state.core_states[t_idx]):
                    y_t, new_st = blk.forward_streaming(y_t, st, pos_offset=pos_offset, attention_mask=mask_bk)
                    pass_states.append(new_st)
                new_core_states.append(pass_states)
                delta_z = y_t - u_t
                if t_idx == 0:
                    z = delta_z
                    if mask_bk is not None:
                        z = z * mask_bk.unsqueeze(-1).to(z.dtype)
                else:
                    z = self._outer_input_inject_lyapunov_update(z, delta_z, x_pre, mask_bk)
            h = x_pre + z
            if mask_bk is not None:
                h = h * mask_bk.unsqueeze(-1).to(h.dtype)
        else:
            h = h_init
            x_anc_1w = self._compute_anchor(x, vm_work)
            if K > 1:
                x_anc = x_anc_1w.unsqueeze(1).expand(B, K, L, -1).reshape(B * K, L, -1).contiguous()
            else:
                x_anc = x_anc_1w

            for t_idx in range(T):
                u = h + x_anc
                if mask_bk is not None:
                    u = u * mask_bk.unsqueeze(-1).to(u.dtype)
                pass_states = []
                for blk, st in zip(self.core_blocks, state.core_states[t_idx]):
                    u, new_st = blk.forward_streaming(u, st, pos_offset=pos_offset, attention_mask=mask_bk)
                    pass_states.append(new_st)
                new_core_states.append(pass_states)
                if self.residual_core_mode:
                    if t_idx == 0:
                        h = u
                        if mask_bk is not None:
                            h = h * mask_bk.unsqueeze(-1).to(h.dtype)
                    else:
                        h = self._outer_residual_lyapunov_update(h, u, mask_bk)
                elif self.clean_t0_core and t_idx == 0:
                    assert self.core_out_norm is not None
                    h = _unit_sphere_rms(self.core_out_norm(u), eps=self.norm_eps)
                    if mask_bk is not None:
                        h = h * mask_bk.unsqueeze(-1).to(h.dtype)
                else:
                    h = self._outer_lyapunov_update(h, u, mask_bk)

        # 4. Coda Stack
        c = h
        new_coda_states: List[BlockStreamState] = []
        for blk, st in zip(self.coda_blocks, state.coda_states):
            c, new_st = blk.forward_streaming(c, st, pos_offset=pos_offset, attention_mask=mask_bk)
            new_coda_states.append(new_st)
        c = self.final_norm(c)
        if mask_bk is not None:
            c = c * mask_bk.unsqueeze(-1).to(c.dtype)

        logits: Optional[torch.Tensor] = None
        hidden_out: Optional[torch.Tensor] = None
        if return_logits:
            if K == 1:
                logits = self._apply_softcap(self.project_lm_head(c))
                if return_hidden:
                    hidden_out = c
            else:
                c_worlds = c.view(B, K, L, -1)
                logits, _, _, _, _ = self._entropy_free_energy_mix(c_worlds, valid_bool=vm_work)
                if return_hidden:
                    hidden_out = c_worlds.mean(dim=1)
        elif return_hidden:
            hidden_out = c if K == 1 else c.view(B, K, L, -1).mean(dim=1)

        next_state = HyperDeltaV26StreamState(
            prelude_states=new_pre_states,
            core_states=new_core_states,
            coda_states=new_coda_states,
            num_steps=T,
            num_worlds=K,
            tokens_seen=pos_offset + L,
        )
        return logits, next_state, hidden_out

    def forward_streaming(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 512,
        num_steps: Optional[int] = None,
        num_worlds: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[HyperDeltaV26StreamState] = None,
        sigma_scale: float = 1.0,
        return_logits: bool = True,
        return_last_n_logits: Optional[int] = None,
        return_state: bool = False,
    ) -> ModelOutput:
        """Process arbitrarily long sequences (`64K-256K+`) in bounded `chunk_size` slices with O(1) VRAM.

        Set `return_last_n_logits=M` (or use `prefill_streaming`) on very long contexts to avoid
        materializing an `[B, N, V]` output logits tensor while still computing exact tail logits.
        """
        B, N = input_ids.shape
        cs = max(1, int(chunk_size))
        cur_state = state if state is not None else self.init_streaming_state(num_steps=num_steps, num_worlds=num_worlds)
        T, K = cur_state.num_steps, cur_state.num_worlds

        tail_start = (N - int(return_last_n_logits)) if (return_last_n_logits is not None and return_logits) else 0
        tail_start = max(0, tail_start)
        logits_parts: List[torch.Tensor] = []

        for s in range(0, N, cs):
            e = min(N, s + cs)
            ids_c = input_ids[:, s:e]
            am_c = attention_mask[:, s:e] if attention_mask is not None else None
            need_chunk_logits = bool(return_logits and (e > tail_start))
            chunk_logits, cur_state, _ = self.forward_chunk(
                ids_c,
                state=cur_state,
                attention_mask=am_c,
                sigma_scale=sigma_scale,
                return_logits=need_chunk_logits,
            )
            if need_chunk_logits and chunk_logits is not None:
                if s < tail_start:
                    chunk_logits = chunk_logits[:, tail_start - s :, :]
                logits_parts.append(chunk_logits)

        if return_logits and logits_parts:
            logits = torch.cat(logits_parts, dim=1)
        else:
            logits = torch.empty((B, 0, self.v26_config.vocab_size), device=input_ids.device, dtype=self.tok_emb.weight.dtype)

        metrics: Dict[str, Any] = {
            "arch_version": "v2.6",
            "attn_mode": self.attn_mode,
            "n_householder": self.n_householder,
            "b1_bias_init": self.b1_bias_init,
            "householder_layers": list(self.householder_layers) if self.householder_layers is not None else None,
            "banach_contraction": self.banach_contraction,
            "prelude_dw_conv": self.prelude_dw_conv,
            "triton_save_fp32": self.triton_save_fp32,
            "streaming": True,
            "stream_chunk_size": cs,
            "num_steps": T,
            "num_worlds": K,
            "effective_layers": self.n_prelude_layers + self.n_core_layers * T + self.n_coda_layers,
            "state_summary": cur_state.summary(),
        }
        metrics.update(self._collect_veto_metrics())
        if return_state:
            metrics["stream_state"] = cur_state

        return ModelOutput(
            logits=logits,
            aux_loss=None,
            steps_used=torch.tensor(float(T), device=input_ids.device),
            latents=None,
            metrics=metrics,
        )

    @torch.no_grad()
    def prefill_streaming(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 512,
        num_steps: Optional[int] = None,
        num_worlds: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[HyperDeltaV26StreamState] = None,
        compute_last_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], HyperDeltaV26StreamState]:
        """O(1)-VRAM streaming prompt prefill for `64K-256K+` contexts.

        Returns `(last_token_logits [B, 1, V] or None, final_stream_state)`.
        """
        out = self.forward_streaming(
            input_ids,
            chunk_size=chunk_size,
            num_steps=num_steps,
            num_worlds=num_worlds,
            attention_mask=attention_mask,
            state=state,
            return_logits=compute_last_logits,
            return_last_n_logits=1 if compute_last_logits else None,
            return_state=True,
        )
        final_state: HyperDeltaV26StreamState = out.metrics["stream_state"]
        return (out.logits if compute_last_logits else None), final_state

    @torch.no_grad()
    def generate_streaming(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        chunk_size: int = 512,
        num_steps: Optional[int] = None,
        num_worlds: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        """O(1)-VRAM streaming prefill + O(1)-per-token autoregressive generation."""
        was_training = self.training
        self.eval()
        try:
            last_logits, state = self.prefill_streaming(
                input_ids,
                chunk_size=chunk_size,
                num_steps=num_steps,
                num_worlds=num_worlds,
                compute_last_logits=True,
            )
            assert last_logits is not None
            cur_logits = last_logits[:, -1, :]
            generated = [input_ids]
            finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)

            for _ in range(int(max_new_tokens)):
                if temperature <= 0.0:
                    next_tok = cur_logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(cur_logits.float() / float(temperature), dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                if eos_token_id is not None:
                    next_tok = torch.where(
                        finished[:, None], torch.full_like(next_tok, int(eos_token_id)), next_tok
                    )
                    finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
                generated.append(next_tok)
                if eos_token_id is not None and finished.all():
                    break
                step_logits, state, _ = self.forward_chunk(next_tok, state=state, return_logits=True)
                assert step_logits is not None
                cur_logits = step_logits[:, -1, :]
            return torch.cat(generated, dim=1)
        finally:
            if was_training:
                self.train()


__all__ = [
    "VALID_ATTN_MODES",
    "V26_PRESETS",
    "chunked_cross_entropy_loss",
    "HyperDeltaV26Config",
    "BlockStreamState",
    "HyperDeltaV26StreamState",
    "StreamingCausalDepthwiseConv1d",
    "HyperDeltaBlockV26",
    "HyperDeltaRTv26",
    "build_v26_config",
    "resolve_v26_head_split",
    "long_overwrite_gate_biases",
]
