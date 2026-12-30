"""HyperDelta-RT v2.5: Multi-Stage Hybrid O(N) Recurrent Stack (Strictly O(N), O(1)-State, Zero-CoT).

Breaks the 1-layer shared-core unique circuit depth bottleneck identified in BabyLM Wave 1 while
preserving EVERY structural invariant of HyperDelta-RT:
1. **Strictly O(N) Compute & O(1) Streaming State**:
   - Every block (`HybridALiBiDeltaBlockV25`) across `prelude_blocks`, `core_blocks`, AND
     `coda_blocks` combines:
     * Left-pad-safe causal depthwise conv (`k=3`),
     * Branch A (`h_attn` heads): bounded causal `ALiBiWindowAttention(W <= 512)` with Press-style
       geometric slopes, QK-RMSNorm, Branch A RMSNorm, and per-device cached broadcast masks
       (strictly `O(N * W)` compute, `O(W)` KV ring-buffer state independent of `N`),
     * Branch B (`h_delta` heads): causal `H-DeltaScan` with Law #6 multi-timescale spectral
       Householder init and SM_86/SM_120 Triton v2.4 WY kernels (`dh in {64, 96, 128}`),
     * Balanced Branch A/B RMSNorm -> `o_proj` -> SwiGLU FFN.
   - Zero global quadratic SDPA, zero `nn.MultiheadAttention`, zero CoT tokens.
2. **Multi-Stage Recurrent Core (`L_pre + L_core * T + L_coda`)**:
   - `n_core_layers` (`4, 5, 6, 8, 10`) **DISTINCT untied** hybrid `O(N)` blocks looped `T` times
     (e.g., `1 + 8*T + 1` = `10` unique layers -> `18` effective layers at `T=2`, `26` at `T=3`!).
   - **Anchor Law**: small-init `x_anc = anc_proj(anc_norm(x))` injected at every pass `t` (zero
     `t`-dependence) so sharp Prelude lexical/entity bindings are never washed out across passes.
   - **Autonomous Law #7 Lyapunov Contraction Gate**: outer residual gate `recur_gate` initialized
     with bias `+1.5` (`g_0 ~= 0.818`) + superlinear contraction brake `delta^2 / (delta^2 + eps^2)`
     so `T=1` immediately realizes the full `L_pre + L_core + L_coda` deep circuit while `T=2..4`
     monotonically refine reasoning with bounded norms and zero `t`-dependence.
3. **First-Class Golden-Angle Parallel Worlds (`K in {1, 2}`) + Calibration**:
   - Exact Golden-Angle orthogonal block-rotation branch generator + entropy-weighted free-energy
     mixing with checkpointed streaming LMHead (`< 0.5 GB` VRAM at `K=2, V=32K`).
   - Independent `emb_dropout`, `attn_dropout`, `dropout`, and PaLM/Gemma logit `z_loss_weight`.
   - Outer causal left-pad compaction guarantees exact `<= 1e-5` left-padding invariance for ANY
     `(n_core_layers, T, K, N, P)`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.common import ModelConfig, ModelOutput, SwiGLU, init_transformer_weights
from src.models.delta_workspace_rt import _FusedRMSNorm, _chunkwise_wy_core_from_chunks, _unit_sphere_rms
from src.models.hyper_delta_v2 import CausalSafeDepthwiseConv1d, _inv_softplus_tensor
from src.models.hyper_delta_v21 import press_alibi_slopes
from src.models.hyper_delta_v23 import spectral_householder_gate_biases

try:
    from experiments.babylm_v2.models.triton_h_deltascan_v24 import (
        is_triton_scan_enabled as _v24_triton_enabled,
        triton_h_deltascan_from_chunks as _v24_triton_scan,
    )
except Exception:
    from src.kernels.triton_h_deltascan import (
        is_triton_scan_enabled as _v24_triton_enabled,
        triton_h_deltascan_from_chunks as _v24_triton_scan,
    )

_PHI: float = 0.5 * (1.0 + math.sqrt(5.0))
_UNSET = object()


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


def _compute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    base: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact rotary `(cos, sin)` tables `[N, dh // 2]` in fp32 then cast to `dtype`."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    inv_freq = 1.0 / (
        float(base) ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim))
    )
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs).to(dtype=dtype), torch.sin(freqs).to(dtype=dtype)


def _apply_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply orthogonal RoPE rotation to `[B, H, N, dh]` queries and keys."""
    c = cos.view(1, 1, q.size(2), -1)
    s = sin.view(1, 1, q.size(2), -1)
    return _apply_block_rot(q, c, s), _apply_block_rot(k, c, s)


def long_overwrite_gate_biases(
    n_heads: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Long-horizon surgical-overwrite H-DeltaScan gate init (`alpha in [0.818, 0.996]`, `beta in [0.80, 1.25]`)."""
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
    """Inverse-softplus initial raw parameters for gentle learnable ALiBi slopes in `[0.015, 0.06]`."""
    n = int(n_rec_heads)
    if n <= 0:
        return torch.empty((0,), dtype=torch.float32)
    targets = torch.tensor([0.03], dtype=torch.float32) if n == 1 else torch.linspace(0.015, 0.06, n, dtype=torch.float32)
    return torch.log(torch.expm1(targets.clamp_min(1e-6)))


def resolve_hybrid_head_split(n_heads: int, delta_head_ratio: float = 0.5) -> Tuple[int, int]:
    """Deterministically split `n_heads >= 2` into `(h_attn, h_delta)` with both >= 1."""
    H = int(n_heads)
    if H < 2:
        raise ValueError(f"HybridALiBiDeltaBlockV25 requires n_heads >= 2, got {H}")
    r = float(delta_head_ratio)
    if r <= 0.0 or r >= 1.0:
        raise ValueError(f"delta_head_ratio must be in (0, 1), got {r}")
    h_delta = max(1, min(H - 1, int(math.floor(H * r + 1e-6))))
    h_attn = H - h_delta
    return h_attn, h_delta


# Validated HyperDelta-RT v2.5 BabyLM Strict-Small Presets (strictly O(N), O(1)-state, zero-CoT)
V25_PRESETS: Dict[str, Dict[str, Any]] = {
    "v25_tiny": {
        "d_model": 128,
        "n_heads": 4,
        "d_ff": 320,
        "n_prelude_layers": 1,
        "n_core_layers": 2,
        "n_coda_layers": 1,
        "bookend_window": 64,
        "chunk_size": 32,
        "delta_head_ratio": 0.5,
    },
    # 49.50M @ V=32,768 (32.72M non-embed, 16.8M emb), 10 unique layers (1+8+1), T=2 -> 18 eff layers
    "v25_50m_L10_d512": {
        "d_model": 512,
        "n_heads": 8,
        "d_ff": 1408,
        "n_prelude_layers": 1,
        "n_core_layers": 8,
        "n_coda_layers": 1,
        "bookend_window": 512,
        "chunk_size": 64,
        "delta_head_ratio": 0.5,
    },
    # 53.58M @ V=32,768 (36.80M non-embed, 16.8M emb), 12 unique layers (1+10+1), T=2 -> 22 eff layers
    "v25_54m_L12_d512": {
        "d_model": 512,
        "n_heads": 8,
        "d_ff": 1280,
        "n_prelude_layers": 1,
        "n_core_layers": 10,
        "n_coda_layers": 1,
        "bookend_window": 512,
        "chunk_size": 64,
        "delta_head_ratio": 0.5,
    },
    # 59.44M @ V=32,768 (40.56M non-embed, 18.9M emb), 10 unique layers (1+8+1), dh=96, T=2 -> 18 eff
    "v25_59m_L10_d576": {
        "d_model": 576,
        "n_heads": 6,
        "d_ff": 1536,
        "n_prelude_layers": 1,
        "n_core_layers": 8,
        "n_coda_layers": 1,
        "bookend_window": 512,
        "chunk_size": 64,
        "delta_head_ratio": 0.5,
    },
    # 59.45M @ V=32,768 (40.57M non-embed, 18.9M emb), 10 unique layers (1+8+1), dh=64 (5A/4D)
    "v25_59m_L10_d576_d64": {
        "d_model": 576,
        "n_heads": 9,
        "d_ff": 1536,
        "n_prelude_layers": 1,
        "n_core_layers": 8,
        "n_coda_layers": 1,
        "bookend_window": 512,
        "chunk_size": 64,
        "delta_head_ratio": 0.5,
    },
    # 51.46M @ V=32,768 (32.58M non-embed, 18.9M emb), 8 unique layers (1+6+1), dh=96, ideal for K=2+seq1024
    "v25_52m_L8_d576": {
        "d_model": 576,
        "n_heads": 6,
        "d_ff": 1536,
        "n_prelude_layers": 1,
        "n_core_layers": 6,
        "n_coda_layers": 1,
        "bookend_window": 512,
        "chunk_size": 64,
        "delta_head_ratio": 0.5,
    },
    # 57.43M @ V=32,768 (36.46M non-embed, 21.0M emb), 7 unique layers (1+5+1), d=640, dh=64 (5A/5D)
    "v25_57m_L7_d640": {
        "d_model": 640,
        "n_heads": 10,
        "d_ff": 1792,
        "n_prelude_layers": 1,
        "n_core_layers": 5,
        "n_coda_layers": 1,
        "bookend_window": 512,
        "chunk_size": 64,
        "delta_head_ratio": 0.5,
    },
    # 55.26M @ V=32,768 (34.29M non-embed, 21.0M emb), 6 unique layers (1+4+1), d=640, dh=128 (3A/2D), T=1..4
    "v25_55m_L6_d640_d128": {
        "d_model": 640,
        "n_heads": 5,
        "d_ff": 2048,
        "n_prelude_layers": 1,
        "n_core_layers": 4,
        "n_coda_layers": 1,
        "bookend_window": 512,
        "chunk_size": 64,
        "delta_head_ratio": 0.4,
    },
}


def build_v25_config(
    preset_name: str = "v25_50m_L10_d512",
    *,
    vocab_size: int = 32768,
    pad_token_id: int = 2,
    max_seq_len: int = 2048,
    dropout: float = 0.14,
    emb_dropout: Optional[float] = None,
    attn_dropout: Optional[float] = None,
    z_loss_weight: float = 1e-4,
    num_steps: int = 2,
    k_train: int = 1,
    k_eval: int = 1,
    t_train_min: int = 1,
    t_train_max: int = 3,
    depth_sigma: float = 0.35,
    gradient_checkpointing: bool = True,
    overrides: Optional[Dict[str, Any]] = None,
) -> ModelConfig:
    """Build a validated `ModelConfig` for `HyperDeltaV25` from a named preset + overrides."""
    if preset_name not in V25_PRESETS:
        raise ValueError(f"Unknown v2.5 preset '{preset_name}', choose from {sorted(V25_PRESETS.keys())}")
    p = dict(V25_PRESETS[preset_name])
    ov = dict(overrides or {})

    d_model = int(ov.pop("d_model", p["d_model"]))
    n_heads = int(ov.pop("n_heads", p["n_heads"]))
    d_ff = int(ov.pop("d_ff", p["d_ff"]))
    n_prelude_layers = int(ov.pop("n_prelude_layers", p["n_prelude_layers"]))
    n_core_layers = int(ov.pop("n_core_layers", p["n_core_layers"]))
    n_coda_layers = int(ov.pop("n_coda_layers", p["n_coda_layers"]))
    bookend_window = int(ov.pop("bookend_window", p["bookend_window"]))
    chunk_size = int(ov.pop("chunk_size", p["chunk_size"]))
    delta_head_ratio = float(ov.pop("delta_head_ratio", p["delta_head_ratio"]))
    pos_encoding = str(ov.pop("pos_encoding", "alibi")).strip().lower()
    rope_base = float(ov.pop("rope_base", 10000.0))
    delta_gate_init = str(ov.pop("delta_gate_init", "spectral")).strip().lower()
    dw_conv_mode = str(ov.pop("dw_conv_mode", "shared")).strip().lower()
    head_o_norm = bool(ov.pop("head_o_norm", False))
    emb_scale_sqrt_d = bool(ov.pop("emb_scale_sqrt_d", False))
    qk_norm_init = float(ov.pop("qk_norm_init", 1.0))
    lyapunov_eps = float(ov.pop("lyapunov_eps", 0.10))
    clean_t0_core = bool(ov.pop("clean_t0_core", False))

    if pos_encoding not in ("alibi", "rope", "rope_alibi"):
        raise ValueError(f"pos_encoding must be 'alibi', 'rope', or 'rope_alibi', got '{pos_encoding}'")
    if delta_gate_init not in ("spectral", "long_overwrite"):
        raise ValueError(f"delta_gate_init must be 'spectral' or 'long_overwrite', got '{delta_gate_init}'")
    if dw_conv_mode not in ("shared", "delta_only"):
        raise ValueError(f"dw_conv_mode must be 'shared' or 'delta_only', got '{dw_conv_mode}'")
    if d_model % n_heads != 0:
        raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
    if pos_encoding in ("rope", "rope_alibi") and (d_model // n_heads) % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {d_model // n_heads}")
    if bookend_window <= 0 or bookend_window > 512:
        raise ValueError(f"bookend_window must be in [1, 512] for strict O(N)/O(1)-state, got {bookend_window}")
    if n_prelude_layers < 1 or n_core_layers < 1 or n_coda_layers < 1:
        raise ValueError(
            f"Layer counts must be >= 1, got pre={n_prelude_layers}, core={n_core_layers}, coda={n_coda_layers}"
        )
    resolve_hybrid_head_split(n_heads, delta_head_ratio)

    extra: Dict[str, Any] = {
        "arch_version": "v2.5",
        "v25_preset": preset_name,
        "n_prelude_layers": n_prelude_layers,
        "n_core_layers": n_core_layers,
        "n_coda_layers": n_coda_layers,
        "bookend_window": bookend_window,
        "delta_head_ratio": delta_head_ratio,
        "pos_encoding": pos_encoding,
        "rope_base": rope_base,
        "delta_gate_init": delta_gate_init,
        "dw_conv_mode": dw_conv_mode,
        "head_o_norm": head_o_norm,
        "emb_scale_sqrt_d": emb_scale_sqrt_d,
        "qk_norm_init": qk_norm_init,
        "clean_t0_core": clean_t0_core,
        "chunk_size": chunk_size,
        "m_slots": 0,
        "d_w": 0,
        "n_ws_heads": 0,
        "use_bookend_alibi": (pos_encoding == "alibi"),
        "use_dw_conv": True,
        "use_coda_branch_norm": True,
        "use_spectral_gate_init": True,
        "use_lyapunov_brake": (lyapunov_eps > 0.0),
        "lyapunov_eps": lyapunov_eps,
        "lyapunov_power": 2,
        "recur_gate_bias_init": 1.5,
        "beta_max": 2.0,
        "use_qk_norm": True,
        "qk_norm_attn": True,
        "logit_softcap": 30.0,
        "fixed_ws_block_size": True,
        "emb_dropout": float(dropout if emb_dropout is None else emb_dropout),
        "attn_dropout": float(dropout if attn_dropout is None else attn_dropout),
        "z_loss_weight": float(z_loss_weight),
        "k_train": int(k_train),
        "k_eval": int(k_eval),
        "t_train_min": int(t_train_min),
        "t_train_max": int(t_train_max),
        "depth_sigma": float(depth_sigma),
        "randomize_depth": True,
        "gradient_checkpointing": bool(gradient_checkpointing),
        "branch_sigma_init": 0.20,
        "branch_sigma_min": 0.05,
        "max_branch_pool": 16,
        "tau_w_train": 0.5,
        "tau_w_eval": 0.5,
        "selection_mode": "entropy",
        "stream_vocab_threshold": 4096,
        "stream_tok_chunk": 128,
    }
    extra.update(ov)

    return ModelConfig(
        vocab_size=int(vocab_size),
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=int(max_seq_len),
        dropout=float(dropout),
        is_causal=True,
        rope_base=rope_base,
        norm_eps=1e-6,
        tie_embeddings=True,
        pad_token_id=int(pad_token_id),
        num_steps=int(num_steps),
        extra=extra,
    )


class HybridALiBiDeltaBlockV25(nn.Module):
    """Strictly O(N), O(1)-state Hybrid ALiBi-Window(W<=512) + H-DeltaScan Block for HyperDelta-RT v2.5.

    Exposes `.window_size` (finite `<= 512`) and `.is_causal` (`True`) for compliance verification.
    Uses per-device cached broadcast masks for Branch A (`vm is None`) and SM_86/SM_120 Triton v2.4
    WY scan kernels for Branch B (`dh in {64, 96, 128}`).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        delta_head_ratio: float = 0.5,
        is_causal: bool = True,
        window_size: int = 512,
        pos_encoding: str = "alibi",
        rope_base: float = 10000.0,
        use_alibi: bool = True,
        use_dw_conv: bool = True,
        dw_conv_mode: str = "shared",
        delta_gate_init: str = "spectral",
        chunk_size: int = 64,
        beta_max: float = 2.0,
        use_qk_norm: bool = True,
        qk_norm_attn: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm_eps: float = 1e-6,
        use_branch_norm: bool = True,
        head_o_norm: bool = False,
        qk_norm_init: float = 1.0,
        use_spectral_gate_init: bool = True,
    ) -> None:
        super().__init__()
        if not is_causal:
            raise ValueError("HyperDelta-RT v2.5 requires strictly causal blocks (is_causal=True)")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if window_size is None or int(window_size) <= 0 or int(window_size) > 512:
            raise ValueError(f"window_size must be in [1, 512], got {window_size}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.h_attn, self.h_delta = resolve_hybrid_head_split(self.n_heads, delta_head_ratio)
        self.d_attn = self.h_attn * self.head_dim
        self.d_delta = self.h_delta * self.head_dim
        self.delta_head_ratio = float(delta_head_ratio)
        self.is_causal = True
        self.window_size = int(window_size)
        self.pos_encoding = str(pos_encoding).strip().lower()
        if self.pos_encoding not in ("alibi", "rope", "rope_alibi"):
            raise ValueError(f"pos_encoding must be 'alibi', 'rope', or 'rope_alibi', got '{self.pos_encoding}'")
        if self.pos_encoding in ("rope", "rope_alibi") and (self.head_dim % 2 != 0):
            raise ValueError(f"RoPE requires even head_dim, got {self.head_dim}")
        self.rope_base = float(rope_base)
        self.use_rope = self.pos_encoding in ("rope", "rope_alibi")
        self.use_alibi = bool(use_alibi) and (self.pos_encoding == "alibi")
        self.use_learnable_alibi = self.pos_encoding == "rope_alibi"
        self.h_pure_rope = (self.h_attn // 2) if self.use_learnable_alibi else 0
        self.h_rec_alibi = (self.h_attn - self.h_pure_rope) if self.use_learnable_alibi else 0
        self.use_dw_conv = bool(use_dw_conv)
        self.dw_conv_mode = str(dw_conv_mode).strip().lower()
        if self.dw_conv_mode not in ("shared", "delta_only"):
            raise ValueError(f"dw_conv_mode must be 'shared' or 'delta_only', got '{self.dw_conv_mode}'")
        self.delta_gate_init = str(delta_gate_init).strip().lower()
        if self.delta_gate_init not in ("spectral", "long_overwrite"):
            raise ValueError(f"delta_gate_init must be 'spectral' or 'long_overwrite', got '{self.delta_gate_init}'")
        self.chunk_size = int(chunk_size)
        self.beta_max = float(beta_max)
        self.use_qk_norm = bool(use_qk_norm)
        self.qk_norm_attn = bool(qk_norm_attn)
        self.dropout_p = float(dropout)
        self.attn_dropout = float(attn_dropout)
        self.use_branch_norm = bool(use_branch_norm)
        self.head_o_norm = bool(head_o_norm)
        self.qk_norm_init = float(qk_norm_init)
        self.use_spectral_gate_init = bool(use_spectral_gate_init)

        # Optional causal left-pad-safe depthwise conv (k=3)
        if self.use_dw_conv:
            self.conv_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.d_model, eps=norm_eps)
            self.dw_conv: Optional[CausalSafeDepthwiseConv1d] = CausalSafeDepthwiseConv1d(
                self.d_model, kernel_size=3, is_causal=True
            )
        else:
            self.conv_norm = None
            self.dw_conv = None

        self.norm1 = _FusedRMSNorm(self.d_model, eps=norm_eps)

        # Branch A: Bounded Causal ALiBi-Window Attention (O(N * W), O(W) KV state)
        self.attn_qkv_proj = nn.Linear(self.d_model, 3 * self.d_attn, bias=False)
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

        # Branch B: Causal H-DeltaScan (O(N) chunkwise WY + Law #6 Spectral Householder Init)
        self.delta_qkv_proj = nn.Linear(self.d_model, 3 * self.d_delta, bias=False)
        self.delta_gate_proj = nn.Linear(self.d_model, 2 * self.h_delta, bias=True)
        self.delta_o_norm = _FusedRMSNorm(self.d_delta, eps=norm_eps)

        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.resid_drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        self.norm2 = _FusedRMSNorm(self.d_model, eps=norm_eps)
        self.ffn = SwiGLU(self.d_model, int(d_ff), dropout=self.dropout_p)

        # WY chunk fallback helpers
        tril_s = torch.tril(torch.ones((self.chunk_size, self.chunk_size), dtype=torch.bool), diagonal=-1)
        eye_c = torch.eye(self.chunk_size, dtype=torch.float32)
        self.register_buffer("_tril_strict", tril_s, persistent=False)
        self.register_buffer("_eye_c", eye_c, persistent=False)

        # Per-device non-persistent mask & RoPE cache (DataParallel-safe, bounded to 16 entries)
        self._mask_cache: Dict[Tuple[Any, ...], Any] = {}

        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            dev = self.delta_gate_proj.bias.device
            dt = self.delta_gate_proj.bias.dtype
            if self.delta_gate_init == "long_overwrite":
                a_bias, b_bias = long_overwrite_gate_biases(self.h_delta, device=dev, dtype=dt)
                self.delta_gate_proj.bias[: self.h_delta].copy_(a_bias)
                self.delta_gate_proj.bias[self.h_delta :].copy_(b_bias)
            elif self.use_spectral_gate_init:
                a_bias, b_bias = spectral_householder_gate_biases(
                    self.h_delta, is_causal=True, device=dev, dtype=dt
                )
                self.delta_gate_proj.bias[: self.h_delta].copy_(a_bias)
                self.delta_gate_proj.bias[self.h_delta :].copy_(b_bias)
            else:
                self.delta_gate_proj.bias[: self.h_delta].fill_(2.0)
                self.delta_gate_proj.bias[self.h_delta :].fill_(0.0)
            if self.alibi_slope_raw is not None:
                self.alibi_slope_raw.copy_(
                    _gentle_alibi_init_raw(self.h_rec_alibi).to(device=self.alibi_slope_raw.device, dtype=self.alibi_slope_raw.dtype)
                )
            if self.q_norm_a is not None:
                self.q_norm_a.weight.fill_(self.qk_norm_init)
            if self.k_norm_a is not None:
                self.k_norm_a.weight.fill_(self.qk_norm_init)

    def _apply_branch_o_norm(self, out: torch.Tensor, norm: _FusedRMSNorm, n_heads: int) -> torch.Tensor:
        if self.head_o_norm:
            B_o, N_o, D_o = out.shape
            dh_o = self.head_dim
            w_o = norm.weight if norm.weight.dtype == out.dtype else norm.weight.to(out.dtype)
            return F.rms_norm(out.reshape(B_o, N_o, n_heads, dh_o), (dh_o,), None, norm.eps).reshape(B_o, N_o, D_o) * w_o
        return norm(out)

    def effective_chunk_size(self, seq_len: int) -> int:
        if seq_len <= 1:
            return 1
        return min(self.chunk_size, int(seq_len))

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

    def _get_cached_short_geom(self, N: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cache zero-grad `(dist [1,1,N,N], causal_ok [1,1,N,N])` for learnable `rope_alibi`."""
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
        """Cache zero-grad `(dist [1,1,W,2W], allow [nb,1,W,2W])` for learnable `rope_alibi`."""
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

    def _get_rope_cos_sin(
        self, N: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = ("rope", device, dtype, int(N))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        cs = _compute_rope_cos_sin(N, self.head_dim, self.rope_base, device=device, dtype=dtype)
        if len(self._mask_cache) >= 16:
            self._mask_cache.clear()
        self._mask_cache[key] = cs
        return cs

    def _get_cached_unmasked_bias(
        self, N: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        """Cache `(1, Ha, N, N)` causal ALiBi mask for `N <= W` when `vm is None`."""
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
        """Cache `(nb, Ha|1, W, 2*W)` causal sliding-window mask for `N > W` when `vm is None`."""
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
            # Broadcastable pure boolean causal band mask `(nb, 1, W, 2*W)` — 12x smaller than float ALiBi!
            mask = allow.contiguous()
        if len(self._mask_cache) >= 16:
            self._mask_cache.clear()
        self._mask_cache[key] = mask
        return mask

    def _forward_branch_a(
        self,
        x_in: torch.Tensor,
        vm: Optional[torch.Tensor],
    ) -> torch.Tensor:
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
            cos, sin = self._get_rope_cos_sin(N, device=device, dtype=q.dtype)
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
                idx = torch.arange(N, device=device)
                rel = idx.unsqueeze(1) - idx.unsqueeze(0)
                eye = (rel == 0).view(1, 1, N, N)
                allow = (vm.view(B, 1, 1, N) & (rel >= 0).view(1, 1, N, N)) | eye
                bias = self._compute_bias_a(rel, q.dtype)
                if bias is not None:
                    attn_mask = bias.expand(B, Ha, N, N).masked_fill(~allow, float("-inf"))
                else:
                    attn_mask = allow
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

    def _forward_branch_b(
        self,
        x_in: torch.Tensor,
        vm: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, N, _ = x_in.shape
        Hb, dh, Db = self.h_delta, self.head_dim, self.d_delta
        BH = B * Hb
        orig_dtype = x_in.dtype
        C = self.effective_chunk_size(N)
        tril_s = self._tril_strict[:C, :C]
        eye_c = self._eye_c[:C, :C]
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        qkv = self.delta_qkv_proj(x_in)
        gates = self.delta_gate_proj(x_in)
        use_triton = bool(x_in.is_cuda and _v24_triton_enabled())
        use_bf16_dot = qkv.dtype == torch.bfloat16

        pad_len = (-N) % C
        N_pad = N + pad_len
        nc = N_pad // C

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            if pad_len > 0:
                qkv_p = F.pad(qkv, (0, 0, 0, pad_len), value=0.0)
                gates_p = F.pad(gates, (0, 0, 0, pad_len), value=0.0)
            else:
                qkv_p, gates_p = qkv, gates

            qkv_c = (
                qkv_p.view(B, nc, C, 3, Hb, dh)
                .permute(3, 1, 0, 4, 2, 5)
                .reshape(3, nc, BH, C, dh)
                .float()
            )
            qc, kc, vc = qkv_c.unbind(0)
            gates_c = (
                gates_p.view(B, nc, C, 2, Hb)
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
            if vm is not None:
                vm_p = F.pad(vm, (0, pad_len), value=False) if pad_len > 0 else vm
                vmc = (
                    vm_p.view(B, nc, C)
                    .unsqueeze(2)
                    .expand(B, nc, Hb, C)
                    .permute(1, 0, 2, 3)
                    .reshape(nc, BH, C)
                )
            elif pad_len > 0:
                vm_p = torch.ones((B, N_pad), device=x_in.device, dtype=torch.bool)
                vm_p[:, N:] = False
                vmc = (
                    vm_p.view(B, nc, C)
                    .unsqueeze(2)
                    .expand(B, nc, Hb, C)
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

            if use_triton:
                o_all, _, _ = _v24_triton_scan(
                    qc,
                    kc,
                    vc,
                    log_a,
                    bc,
                    vmc=vmc,
                    return_final_state=False,
                    use_triton=True,
                    use_bf16_dot=use_bf16_dot,
                )
            else:
                o_all, _, _ = _chunkwise_wy_core_from_chunks(
                    qc, kc, vc, log_a, bc, vmc, tril_s, eye_c, return_final_state=False
                )
            out_b = (
                o_all.view(nc, B, Hb, C, dh)
                .permute(1, 0, 3, 2, 4)
                .reshape(B, N_pad, Db)[:, :N, :]
                .to(orig_dtype)
            )

        out_b = self._apply_branch_o_norm(out_b, self.delta_o_norm, self.h_delta)
        if vm is not None:
            out_b = out_b * vm.unsqueeze(-1).to(out_b.dtype)
        return out_b

    def estimate_flops_b1(self, N: int) -> float:
        W = self.window_size
        C = self.effective_chunk_size(N)
        N_pad = N + ((-N) % C)
        nc = N_pad // C
        proj_ffn = 2.0 * float(N) * float(4 * self.d_model * self.d_model + 3 * self.d_model * self.ffn.w_down.in_features)
        sdpa = float(4 * N * N * self.d_attn) if N <= W else float(8 * (N + ((-N) % W)) * W * self.d_attn)
        wy = 6.0 * float(N_pad * C * self.d_delta) + 6.0 * float(max(0, nc - 1) * C * self.d_delta * self.head_dim)
        return proj_ffn + sdpa + wy

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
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
                out_a = self._forward_branch_a(x_a, vm=vm_clean)
                out_b = self._forward_branch_b(x_b, vm=vm_clean)
            else:
                x = x + self.dw_conv(self.conv_norm(x), valid_mask=vm_clean)
                x_in = self.norm1(x)
                out_a = self._forward_branch_a(x_in, vm=vm_clean)
                out_b = self._forward_branch_b(x_in, vm=vm_clean)
        else:
            x_in = self.norm1(x)
            out_a = self._forward_branch_a(x_in, vm=vm_clean)
            out_b = self._forward_branch_b(x_in, vm=vm_clean)

        merged = torch.cat([out_a, out_b], dim=-1)
        x = x + self.resid_drop(self.o_proj(merged))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)
        return x


class HyperDeltaV25(nn.Module):
    """HyperDelta-RT v2.5: Multi-Stage Hybrid O(N) Recurrent Stack (`L_pre + L_core * T + L_coda`)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if not config.is_causal:
            raise ValueError("HyperDeltaV25 currently supports strictly causal language modeling (is_causal=True)")
        self.config = config
        ex = dict(config.extra or {})

        d = int(config.d_model)
        H = int(config.n_heads)
        d_ff = int(config.resolved_d_ff())
        self.norm_eps = float(config.norm_eps)
        self.is_causal = True

        self.n_prelude_layers = int(ex.get("n_prelude_layers", 1))
        self.n_core_layers = int(ex.get("n_core_layers", 8))
        self.n_coda_layers = int(ex.get("n_coda_layers", 1))
        self.bookend_window = int(ex.get("bookend_window", 512))
        self.delta_head_ratio = float(ex.get("delta_head_ratio", 0.5))
        self.pos_encoding = str(ex.get("pos_encoding", "alibi")).strip().lower()
        self.rope_base = float(ex.get("rope_base", getattr(config, "rope_base", 10000.0)))
        self.delta_gate_init = str(ex.get("delta_gate_init", "spectral")).strip().lower()
        self.dw_conv_mode = str(ex.get("dw_conv_mode", "shared")).strip().lower()
        self.head_o_norm = bool(ex.get("head_o_norm", False))
        self.emb_scale_sqrt_d = bool(ex.get("emb_scale_sqrt_d", False))
        self._emb_scale = math.sqrt(float(d)) if self.emb_scale_sqrt_d else 1.0
        self.qk_norm_init = float(ex.get("qk_norm_init", 1.0))
        self.clean_t0_core = bool(ex.get("clean_t0_core", False))
        self.chunk_size = int(ex.get("chunk_size", 64))
        self.use_bookend_alibi = bool(ex.get("use_bookend_alibi", self.pos_encoding == "alibi")) and (
            self.pos_encoding == "alibi"
        )
        self.use_dw_conv = bool(ex.get("use_dw_conv", True))
        self.use_coda_branch_norm = bool(ex.get("use_coda_branch_norm", True))
        self.use_spectral_gate_init = bool(ex.get("use_spectral_gate_init", True))
        self.lyapunov_eps = float(ex.get("lyapunov_eps", 0.10))
        self.use_lyapunov_brake = bool(ex.get("use_lyapunov_brake", self.lyapunov_eps > 0.0)) and (self.lyapunov_eps > 0.0)
        self.lyapunov_power = int(ex.get("lyapunov_power", 2))
        self.recur_gate_bias_init = float(ex.get("recur_gate_bias_init", 1.5))
        self.beta_max = float(ex.get("beta_max", 2.0))
        self.use_qk_norm = bool(ex.get("use_qk_norm", True))
        self.qk_norm_attn = bool(ex.get("qk_norm_attn", True))
        self.logit_softcap = float(ex.get("logit_softcap", 30.0))

        self.emb_dropout = float(ex.get("emb_dropout", config.dropout))
        self.attn_dropout = float(ex.get("attn_dropout", config.dropout))
        self.z_loss_weight = float(ex.get("z_loss_weight", 0.0))

        self.k_train = max(1, int(ex.get("k_train", 1)))
        self.k_eval = max(1, int(ex.get("k_eval", 1)))
        self.t_train_min = max(1, int(ex.get("t_train_min", 1)))
        self.t_train_max = max(self.t_train_min, int(ex.get("t_train_max", max(3, config.num_steps))))
        self.depth_sigma = float(ex.get("depth_sigma", 0.35))
        self.randomize_depth = bool(ex.get("randomize_depth", True))
        self.gradient_checkpointing = bool(ex.get("gradient_checkpointing", True))

        self.sigma_init = float(ex.get("branch_sigma_init", 0.20))
        self.sigma_min = float(ex.get("branch_sigma_min", 0.05))
        self.max_branch_pool = int(ex.get("max_branch_pool", 16))
        self.tau_w_train = float(ex.get("tau_w_train", 0.5))
        self.tau_w_eval = float(ex.get("tau_w_eval", 0.5))
        self.selection_mode = str(ex.get("selection_mode", "entropy"))
        self.stream_vocab_threshold = int(ex.get("stream_vocab_threshold", 4096))
        self.stream_tok_chunk = int(ex.get("stream_tok_chunk", 128))

        # 1. Token embedding (named `tok_emb` so `build_v2_optimizer` routes it cleanly to `adam_embed`)
        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(self.emb_dropout) if self.emb_dropout > 0.0 else nn.Identity()

        def _make_block() -> HybridALiBiDeltaBlockV25:
            return HybridALiBiDeltaBlockV25(
                d_model=d,
                n_heads=H,
                d_ff=d_ff,
                delta_head_ratio=self.delta_head_ratio,
                is_causal=True,
                window_size=self.bookend_window,
                pos_encoding=self.pos_encoding,
                rope_base=self.rope_base,
                use_alibi=self.use_bookend_alibi,
                use_dw_conv=self.use_dw_conv,
                dw_conv_mode=self.dw_conv_mode,
                delta_gate_init=self.delta_gate_init,
                chunk_size=self.chunk_size,
                beta_max=self.beta_max,
                use_qk_norm=self.use_qk_norm,
                qk_norm_attn=self.qk_norm_attn,
                dropout=config.dropout,
                attn_dropout=self.attn_dropout,
                norm_eps=self.norm_eps,
                use_branch_norm=self.use_coda_branch_norm,
                head_o_norm=self.head_o_norm,
                qk_norm_init=self.qk_norm_init,
                use_spectral_gate_init=self.use_spectral_gate_init,
            )

        # 2. Prelude Stack
        self.prelude_blocks = nn.ModuleList([_make_block() for _ in range(self.n_prelude_layers)])
        self.prelude_norm = _FusedRMSNorm(d, eps=self.norm_eps)

        # 3. Golden-Angle Parallel World Branch Generator (allocated only when K > 1)
        self.has_branch_gen = bool(self.k_train > 1 or self.k_eval > 1 or ex.get("always_init_branch_gen", False))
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

        # 4. Multi-Stage Recurrent Core Stack + Anchor Injection + Law #7 Outer Gate
        self.anc_norm = _FusedRMSNorm(d, eps=self.norm_eps)
        self.anc_proj = nn.Linear(d, d, bias=False)
        self.core_blocks = nn.ModuleList([_make_block() for _ in range(self.n_core_layers)])
        self.core_out_norm = _FusedRMSNorm(d, eps=self.norm_eps)
        self.gate_norm = _FusedRMSNorm(d, eps=self.norm_eps)
        self.recur_gate = nn.Linear(d, d, bias=True)

        # 5. Coda Stack + Tied LM Head
        self.coda_blocks = nn.ModuleList([_make_block() for _ in range(self.n_coda_layers)])
        self.final_norm = _FusedRMSNorm(d, eps=self.norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.reset_parameters()

    def reset_parameters(self) -> None:
        n_eff_init = max(1, self.n_prelude_layers + self.n_core_layers * max(1, int(self.config.num_steps)) + self.n_coda_layers)
        res_std = 0.02 / math.sqrt(2.0 * float(n_eff_init))

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if not self.config.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        for stack in (self.prelude_blocks, self.core_blocks, self.coda_blocks):
            for blk in stack:
                init_transformer_weights(blk, std=0.02, residual_scale=n_eff_init)
                nn.init.normal_(blk.o_proj.weight, mean=0.0, std=res_std)
                nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=res_std)
                if blk.dw_conv is not None:
                    nn.init.normal_(blk.dw_conv.conv.weight, mean=0.0, std=0.02)
                    if blk.dw_conv.conv.bias is not None:
                        nn.init.zeros_(blk.dw_conv.conv.bias)
                blk.reset_gate_biases()

        nn.init.normal_(self.anc_proj.weight, mean=0.0, std=res_std)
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
        mu = math.log(max(1.0, float(self.config.num_steps))) - 0.5 * (self.depth_sigma ** 2)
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

    def _init_parallel_worlds(
        self,
        x: torch.Tensor,
        valid_bool: Optional[torch.Tensor],
        K: int,
        sigma_scale: float = 1.0,
    ) -> torch.Tensor:
        B, N, D = x.shape
        device, dtype = x.device, x.dtype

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
        B, N = vm.shape
        has_any = vm.any(dim=1)
        first_valid = vm.to(dtype=torch.int64).argmax(dim=1)
        lead_pad = torch.where(has_any, first_valid, torch.zeros_like(first_valid))
        needs_shift = bool((lead_pad > 0).any().item())
        return needs_shift, lead_pad

    @staticmethod
    def _shift_left_pad_ids(
        input_ids: torch.Tensor, vm: torch.Tensor, lead_pad: torch.Tensor, pad_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N = input_ids.shape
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
        """Restore `[B, N, ...]` tensor from left-compacted positions back to original positions."""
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
        blk: HybridALiBiDeltaBlockV25,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        use_ckpt: bool,
    ) -> torch.Tensor:
        if use_ckpt:
            return checkpoint(blk, x, mask, use_reentrant=False)
        return blk(x, attention_mask=mask)

    def _outer_lyapunov_update(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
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

    def _entropy_free_energy_mix(
        self,
        coda_worlds: torch.Tensor,
        valid_bool: Optional[torch.Tensor],
        return_world_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Checkpointed streaming LMHead (`<0.5 GB` VRAM at `K=2, V=32K`) + exact raw-world z-loss."""
        B, K, N, _ = coda_worlds.shape
        V = self.config.vocab_size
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
                L_raw_c = self.lm_head(cw_c)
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

        L_raw = self.lm_head(coda_worlds)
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
            K = max(1, int(num_worlds))
            if K > 1 and not self.has_branch_gen:
                raise ValueError("Cannot request num_worlds > 1 on a K=1 model without branch generators")
        else:
            K = self.k_train if self.training else self.k_eval

        B, N = input_ids.shape
        device = input_ids.device

        # Outer causal left-pad compaction (guarantees <= 1e-5 left-pad invariance for ANY L_core, T, K!)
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
                        input_ids, vm_orig, lead_pad, pad_id=self.config.pad_token_id
                    )
                    if vm_work.all():
                        vm_work = None
                else:
                    vm_work = vm_orig

        use_ckpt = bool(self.training and self.gradient_checkpointing and torch.is_grad_enabled())

        # 1. Token embedding + Prelude Stack
        raw_emb = self.tok_emb(ids_work)
        if self.emb_scale_sqrt_d:
            raw_emb = raw_emb * self._emb_scale
        x = self.emb_drop(raw_emb)
        if vm_work is not None:
            x = x * vm_work.unsqueeze(-1).to(x.dtype)
        for blk in self.prelude_blocks:
            x = self._run_block(blk, x, vm_work, use_ckpt=use_ckpt)
        x = self.prelude_norm(x)
        if vm_work is not None:
            x = x * vm_work.unsqueeze(-1).to(x.dtype)

        # 2. Initialize K parallel worlds & input anchor
        h = self._init_parallel_worlds(x, vm_work, K=K, sigma_scale=sigma_scale)
        x_anc_1w = self.anc_proj(self.anc_norm(x))
        if vm_work is not None:
            x_anc_1w = x_anc_1w * vm_work.unsqueeze(-1).to(x_anc_1w.dtype)

        if K > 1:
            x_anc = x_anc_1w.unsqueeze(1).expand(B, K, N, -1).reshape(B * K, N, -1).contiguous()
            mask_bk = (
                vm_work.unsqueeze(1).expand(B, K, N).reshape(B * K, N).contiguous()
                if vm_work is not None
                else None
            )
        else:
            x_anc = x_anc_1w
            mask_bk = vm_work

        # 3. Multi-Stage Recurrent Core Stack (T passes over L_core distinct untied blocks)
        latents: Optional[List[torch.Tensor]] = [] if return_latents else None
        for t_idx in range(T):
            u = h + x_anc
            if mask_bk is not None:
                u = u * mask_bk.unsqueeze(-1).to(u.dtype)
            for blk in self.core_blocks:
                u = self._run_block(blk, u, mask_bk, use_ckpt=use_ckpt)
            if self.clean_t0_core and t_idx == 0:
                h = _unit_sphere_rms(self.core_out_norm(u), eps=self.norm_eps)
                if mask_bk is not None:
                    h = h * mask_bk.unsqueeze(-1).to(h.dtype)
                if self.training and T == 1 and torch.is_grad_enabled():
                    # Zero-value DDP graph touch so T=1 microbatches never trigger unused-param errors
                    h = h + 0.0 * (
                        self.recur_gate.weight.sum() + self.recur_gate.bias.sum() + self.gate_norm.weight.sum()
                    ).to(h.dtype)
            else:
                h = self._outer_lyapunov_update(h, u, mask_bk)
            if latents is not None:
                latents.append(h.view(B, K, N, -1)[:, 0] if K > 1 else h)

        # 4. Coda Stack
        c = h
        for blk in self.coda_blocks:
            c = self._run_block(blk, c, mask_bk, use_ckpt=use_ckpt)
        c = self.final_norm(c)
        if mask_bk is not None:
            c = c * mask_bk.unsqueeze(-1).to(c.dtype)

        # 5. Unshift back to original left-padded positions BEFORE LMHead / z_loss
        if K == 1:
            hidden = c
            if did_shift and vm_orig is not None and lead_pad is not None:
                hidden = self._unshift_left_pad_tensor(hidden, vm_orig, lead_pad)
            raw_logits = self.lm_head(hidden)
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
                # Unshift `[B, N, K, D]` cleanly so dim 1 is sequence length N
                c_worlds_bn = self._unshift_left_pad_tensor(c_worlds.transpose(1, 2).contiguous(), vm_orig, lead_pad)
                c_worlds = c_worlds_bn.transpose(1, 2).contiguous()
            logits, _, _, world_logits, z_raw = self._entropy_free_energy_mix(
                c_worlds, valid_bool=vm_orig, return_world_logits=return_world_logits
            )
            hidden_out = c_worlds.mean(dim=1)

        aux_loss: Optional[torch.Tensor] = None
        metrics: Dict[str, Any] = {
            "arch_version": "v2.5",
            "n_prelude_layers": self.n_prelude_layers,
            "n_core_layers": self.n_core_layers,
            "n_coda_layers": self.n_coda_layers,
            "effective_layers": self.n_prelude_layers + self.n_core_layers * T + self.n_coda_layers,
            "num_steps": T,
            "num_worlds": K,
            "head_dim": int(self.config.d_model // self.config.n_heads),
            "bookend_window": self.bookend_window,
            "pos_encoding": self.pos_encoding,
            "end_to_end_linear_n": True,
            "triton_h_deltascan": bool(input_ids.is_cuda and _v24_triton_enabled()),
        }
        if z_raw is not None:
            aux_loss = z_raw * float(self.z_loss_weight)
            metrics["z_loss"] = float(z_raw.detach().item())

        # Analytical FLOPs estimate (batch=1)
        flops_pre = sum(blk.estimate_flops_b1(N) for blk in self.prelude_blocks)
        flops_core = T * sum(blk.estimate_flops_b1(N) for blk in self.core_blocks)
        flops_coda = sum(blk.estimate_flops_b1(N) for blk in self.coda_blocks)
        flops_head = 2.0 * float(N * self.config.d_model * self.config.vocab_size)
        flops_total = (flops_pre + float(K) * (flops_core + flops_coda + flops_head)) * float(B)

        metrics["flops_est"] = flops_total

        out = ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=torch.tensor(float(T), device=device),
            latents=latents,
            metrics=metrics,
        )
        if return_hidden:
            out.metrics["hidden"] = hidden_out
        if return_world_logits and world_logits is not None:
            out.metrics["world_logits"] = world_logits
        return out


__all__ = [
    "V25_PRESETS",
    "resolve_hybrid_head_split",
    "build_v25_config",
    "HybridALiBiDeltaBlockV25",
    "HyperDeltaV25",
]
