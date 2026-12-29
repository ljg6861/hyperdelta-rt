"""Shared model interface, configuration, and modern Transformer primitives.

Every baseline in `src/baselines/` and every novel architecture in `src/models/`
implements `BaseModel` and returns `ModelOutput`, ensuring identical training,
evaluation, FLOPs accounting, and test-time depth scaling across all models.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


IGNORE_INDEX = -100


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def default_swiglu_hidden_dim(d_model: int, multiple_of: int = 64) -> int:
    """Compute standard Llama-style SwiGLU hidden dim (~8/3 * d_model, rounded)."""
    hidden = int(2 * (4 * d_model) / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


@dataclass
class TaskSpec:
    """Metadata describing a benchmark task for model/trainer compatibility."""

    name: str
    task_type: str  # "seq_classification", "seq_to_seq", "lm", "grid_csp"
    vocab_size: int
    pad_token_id: int = 0
    ignore_index: int = IGNORE_INDEX
    is_causal: bool = True
    max_seq_len: int = 512
    primary_metric: str = "exact_match"  # or "ppl" for language modeling
    metric_names: List[str] = field(default_factory=lambda: ["loss", "token_acc", "exact_match"])
    supports_cot: bool = False
    bytes_per_token: Optional[float] = None
    description: str = ""


@dataclass
class ModelConfig:
    """Common configuration shared across baselines and novel architectures."""

    vocab_size: int
    d_model: int = 256
    n_heads: int = 4
    n_kv_heads: Optional[int] = None
    d_ff: Optional[int] = None
    max_seq_len: int = 512
    dropout: float = 0.0
    is_causal: bool = True
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    pad_token_id: int = 0
    num_steps: int = 8  # Default recurrent iterations (ignored by non-recurrent models)
    extra: Dict[str, Any] = field(default_factory=dict)

    def resolved_n_kv_heads(self) -> int:
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    def resolved_d_ff(self) -> int:
        return default_swiglu_hidden_dim(self.d_model) if self.d_ff is None else self.d_ff


@dataclass
class ModelOutput:
    """Unified output container returned by every model's forward()."""

    logits: torch.Tensor  # [B, L, V]
    aux_loss: Optional[torch.Tensor] = None  # Scalar auxiliary training loss or None
    steps_used: Optional[torch.Tensor] = None  # Scalar or [B] or [B, L] steps executed
    halt_probs: Optional[torch.Tensor] = None  # [B, T] or [B, L, T] halting distribution
    latents: Optional[List[torch.Tensor]] = None  # List of [B, L, D] states per step
    metrics: Dict[str, Any] = field(default_factory=dict)


class BaseModel(nn.Module):
    """Abstract base class for all baseline and novel sequence models."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ModelOutput:
        raise NotImplementedError

    @property
    def supports_variable_steps(self) -> bool:
        """Whether `num_steps` changes compute depth at inference time."""
        return False

    def model_summary(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "class": self.__class__.__name__,
            "d_model": self.config.d_model,
            "n_heads": self.config.n_heads,
            "d_ff": self.config.resolved_d_ff(),
            "is_causal": self.config.is_causal,
            "supports_variable_steps": self.supports_variable_steps,
            "total_params": total,
            "trainable_params": trainable,
        }


# ---------------------------------------------------------------------------
# Modern Transformer Primitives (RMSNorm, Dynamic RoPE, SwiGLU, GQA/SDPA)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (fp32 variance for bf16 stability)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with automatic length extension for OOD eval."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("_cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)  # [L, head_dim]
        self._cos_cached = emb.cos()[None, None, :, :]  # [1, 1, L, D]
        self._sin_cached = emb.sin()[None, None, :, :]
        self._cached_len = seq_len

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._cached_len or self._cos_cached.device != device:
            new_len = max(seq_len, self._cached_len * 2 if self._cached_len > 0 else seq_len)
            self._build_cache(new_len, device=device)
        return (
            self._cos_cached[:, :, :seq_len, :].to(dtype),
            self._sin_cached[:, :, :seq_len, :].to(dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q, k of shape [B, H, L, head_dim]."""
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


def build_sdpa_mask(
    seq_len: int,
    is_causal: bool,
    attention_mask: Optional[torch.Tensor],
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], bool]:
    """Build SDPA attention mask (boolean allow-mask) or fast is_causal flag.

    Returns `(attn_mask, use_is_causal_flag)`:
    - If `attention_mask is None`, returns `(None, is_causal)` so PyTorch can
      dispatch directly to FlashAttention / fused causal SDPA.
    - If `attention_mask` (`[B, L]`, True=valid, False=pad) is provided, builds
      a `[B, 1, L, L]` boolean mask combining key padding with optional causal
      masking, while guaranteeing every query row has at least its own diagonal
      unmasked to prevent NaN in softmax on padded rows.
    """
    if attention_mask is None:
        return None, is_causal

    key_valid = attention_mask.to(device=device, dtype=torch.bool)  # [B, L]
    if key_valid.all():
        return None, is_causal

    # Key mask: [B, 1, 1, L] broadcast across queries
    allow = key_valid[:, None, None, :].expand(-1, 1, seq_len, -1)
    if is_causal:
        causal = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool).tril()
        allow = allow & causal[None, None, :, :]

    # Prevent all-False rows (on padded query positions) from producing NaNs in softmax
    diag = torch.eye(seq_len, device=device, dtype=torch.bool)[None, None, :, :]
    allow = allow | diag
    return allow, False


class SwiGLU(nn.Module):
    """Gated Linear Unit FFN with SiLU activation (Llama-style)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(gate) * up))


class MultiHeadAttention(nn.Module):
    """Multi-Head / Grouped-Query Attention with RoPE and PyTorch SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        max_seq_len: int = 512,
        rope_base: float = 10000.0,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads
        self.dropout_p = dropout

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rope(seq_len, device=x.device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        sdpa_mask, causal_flag = build_sdpa_mask(seq_len, is_causal, attention_mask, x.device)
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
        return self.resid_drop(self.o_proj(out))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE GQA/MHA and SwiGLU FFN."""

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
        qk_norm: bool = False,
        sandwich_norm: bool = False,
    ) -> None:
        super().__init__()
        self.sandwich_norm = sandwich_norm
        self.norm1 = RMSNorm(d_model, eps=norm_eps)
        self.attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
        )
        self.post_attn_norm = RMSNorm(d_model, eps=norm_eps) if sandwich_norm else nn.Identity()
        self.norm2 = RMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.post_ffn_norm = RMSNorm(d_model, eps=norm_eps) if sandwich_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.post_attn_norm(
            self.attn(self.norm1(x), is_causal=is_causal, attention_mask=attention_mask)
        )
        x = x + self.post_ffn_norm(self.ffn(self.norm2(x)))
        return x


def init_transformer_weights(module: nn.Module, std: float = 0.02, residual_scale: Optional[float] = None) -> None:
    """Standard GPT/Llama-style normal initialization with optional residual scaling."""
    for name, m in module.named_modules():
        if isinstance(m, nn.Linear):
            s = std
            if residual_scale is not None and (name.endswith("o_proj") or name.endswith("w_down")):
                s = std / math.sqrt(2.0 * residual_scale)
            nn.init.normal_(m.weight, mean=0.0, std=s)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)
