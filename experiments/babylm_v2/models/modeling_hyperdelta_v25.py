"""Self-contained HuggingFace `trust_remote_code=True` implementation of HyperDelta-RT v2.5.

ZERO external repository imports: safe to copy into an exported HuggingFace directory and load
under `python -I` from any working directory via:
    AutoModel.from_pretrained(out_dir, trust_remote_code=True)
    AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=True)

Guarantees:
- Strictly O(N) compute & O(1) streaming state (every block enforces finite causal `window_size <= 512`,
  exposes `.window_size` & `.is_causal == True`, zero global quadratic SDPA / `nn.MultiheadAttention`).
- `HyperDeltaV25HFModel` (`AutoModel`) strictly has NO `.logits` attribute on model or output.
- Exact causal left-padding invariance `<= 1e-5` across all `N >= 1`, `P >= 1`, `L_core`, `T`, `K`.
- Runtime overrides without re-exporting:
    * `LRT_EVAL_T=<int>` -> overrides test-time recurrent passes `T`
    * `LRT_EVAL_K=<int>` -> overrides test-time parallel worlds `K`
    * `LRT_NO_GRAD_CKPT=1` -> disables activation checkpointing for fast `(Super)GLUE` fine-tuning
    * `LRT_TRITON_SCAN=1` -> dynamically uses co-located `triton_h_deltascan_v24.py` on CUDA if present
- `nn.DataParallel`-safe per-device caches (zero cross-device buffer races on multi-GPU eval/fine-tuning).
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import transformers
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutputWithPast

try:
    from transformers.generation import GenerationMixin as _GenerationMixin
except Exception:
    _GenerationMixin = object  # type: ignore[assignment,misc]

try:
    from .configuration_hyperdelta_v25 import HyperDeltaV25HFConfig
except ImportError:
    from configuration_hyperdelta_v25 import HyperDeltaV25HFConfig  # type: ignore[no-redef]


_TF_MAJOR = int(str(getattr(transformers, "__version__", "4.0")).split(".")[0])
_PHI: float = 0.5 * (1.0 + math.sqrt(5.0))


# ---------------------------------------------------------------------------
# Optional Co-Located SM_86/SM_120 Triton v2.4 Kernel Loader (Zero Repo Imports)
# ---------------------------------------------------------------------------

_TRITON_V24_SCAN_FN: Optional[Callable[..., Any]] = None
_TRITON_V24_CHECKED: bool = False


def _is_triton_scan_env_on() -> bool:
    return os.environ.get("LRT_TRITON_SCAN", "0").strip().lower() in ("1", "true", "yes", "on")


def _get_colocated_triton_v24_scan() -> Optional[Callable[..., Any]]:
    """Dynamically load co-located `triton_h_deltascan_v24.py` if present and `LRT_TRITON_SCAN=1`."""
    global _TRITON_V24_SCAN_FN, _TRITON_V24_CHECKED
    if not _is_triton_scan_env_on():
        return None
    if _TRITON_V24_CHECKED:
        return _TRITON_V24_SCAN_FN
    _TRITON_V24_CHECKED = True
    try:
        kern_path = Path(__file__).resolve().parent / "triton_h_deltascan_v24.py"
        if not kern_path.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_hd_v25_triton_v24", str(kern_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, "triton_h_deltascan_from_chunks", None)
        if callable(fn):
            _TRITON_V24_SCAN_FN = fn
    except Exception:
        _TRITON_V24_SCAN_FN = None
    return _TRITON_V24_SCAN_FN


# ---------------------------------------------------------------------------
# Core Primitives (100% Standalone — Zero Repo Imports)
# ---------------------------------------------------------------------------


class _FusedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, (self.dim,), w, self.eps)


def _unit_sphere_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), None, eps)


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(gate) * up))


def _inv_softplus_tensor(y: float) -> torch.Tensor:
    y_val = max(float(y), 1e-6)
    if y_val > 20.0:
        return torch.tensor(y_val, dtype=torch.float32)
    return torch.tensor(math.log(math.expm1(y_val)), dtype=torch.float32)


def _press_alibi_slopes(n_heads: int) -> torch.Tensor:
    if n_heads <= 0:
        return torch.empty((0,), dtype=torch.float32)
    exps = torch.arange(1, n_heads + 1, dtype=torch.float32) * (8.0 / float(n_heads))
    return 2.0 ** (-exps)


def _spectral_householder_gate_biases(
    n_heads: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    H = int(n_heads)
    if H == 1:
        return (
            torch.tensor([3.5], device=device, dtype=dtype),
            torch.tensor([1.0], device=device, dtype=dtype),
        )
    return (
        torch.linspace(1.0, 4.5, H, device=device, dtype=dtype),
        torch.linspace(-0.8, 1.6, H, device=device, dtype=dtype),
    )


def _long_overwrite_gate_biases(
    n_heads: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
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
    c = cos.view(1, 1, q.size(2), -1)
    s = sin.view(1, 1, q.size(2), -1)
    return _apply_block_rot(q, c, s), _apply_block_rot(k, c, s)


def _resolve_hybrid_head_split(n_heads: int, delta_head_ratio: float = 0.5) -> Tuple[int, int]:
    H = int(n_heads)
    if H < 2:
        raise ValueError(f"HybridALiBiDeltaBlockV25 requires n_heads >= 2, got {H}")
    h_delta = max(1, min(H - 1, int(math.floor(H * float(delta_head_ratio) + 1e-6))))
    return H - h_delta, h_delta


class _CausalSafeDepthwiseConv1d(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 3, is_causal: bool = True) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        self.is_causal = bool(is_causal)
        self.conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.kernel_size,
            groups=self.d_model,
            bias=True,
        )

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        xt = x.transpose(1, 2)
        if self.is_causal:
            xt = F.pad(xt, (self.kernel_size - 1, 0), value=0.0)
        else:
            pad_l = self.kernel_size // 2
            pad_r = self.kernel_size - 1 - pad_l
            xt = F.pad(xt, (pad_l, pad_r), value=0.0)
        y = self.conv(xt).transpose(1, 2)
        if valid_mask is not None:
            y = y * valid_mask.unsqueeze(-1).to(dtype=y.dtype)
        return y


def _chunkwise_wy_core_from_chunks(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    log_a: torch.Tensor,
    bc: torch.Tensor,
    vmc: Optional[torch.Tensor],
    tril_strict: torch.Tensor,
    eye_c: torch.Tensor,
    return_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Pure-PyTorch exact chunkwise WY H-DeltaScan (bit-for-bit identical to native v2.4/v2.5)."""
    nc, BH, C, dh = qc.shape
    device = qc.device

    g_cum = torch.cumsum(log_a, dim=-1)
    decay_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    tril_mask = tril_strict.to(device=device)
    eye = eye_c.to(device=device, dtype=torch.float32)

    kk_gram = torch.matmul(kc, kc.transpose(-1, -2))
    L_mat = torch.where(tril_mask, bc.unsqueeze(-1) * torch.exp(decay_diff) * kk_gram, torch.zeros_like(kk_gram))
    A_mat = eye + L_mat

    rhs_k = bc.unsqueeze(-1) * torch.exp(g_cum).unsqueeze(-1) * kc
    rhs_v = bc.unsqueeze(-1) * vc
    rhs = torch.cat([rhs_k, rhs_v], dim=-1)
    sol = torch.linalg.solve_triangular(A_mat, rhs, upper=False, unitriangular=True)
    w_all = sol[..., :dh]
    u_all = sol[..., dh:]

    g_end = g_cum[..., -1:]
    decay_to_end = torch.exp((g_end - g_cum).clamp(max=0.0))
    decay_from_start = torch.exp(g_cum.clamp(max=0.0))

    k_end = decay_to_end.unsqueeze(-1) * kc
    qk_gram = torch.matmul(qc, kc.transpose(-1, -2))
    tril_incl = tril_mask | eye.bool()
    causal_decay = torch.where(tril_incl, torch.exp(decay_diff), torch.zeros_like(decay_diff))
    M_intra = causal_decay * qk_gram

    S = torch.zeros((BH, dh, dh), device=device, dtype=torch.float32)
    o_list: List[torch.Tensor] = []
    dn_list: List[torch.Tensor] = []

    for c_idx in range(nc):
        u_c = u_all[c_idx]
        w_c = w_all[c_idx]
        q_c = qc[c_idx]
        k_end_c = k_end[c_idx]
        d_start_c = decay_from_start[c_idx]
        g_end_c = torch.exp(g_end[c_idx].clamp(max=0.0))

        u_corr = u_c - torch.matmul(w_c, S)
        dn_c = torch.sqrt(u_corr.pow(2).sum(dim=-1) + 1e-12)
        if vmc is not None:
            dn_c = torch.where(vmc[c_idx], dn_c, torch.zeros_like(dn_c))

        o_inter = d_start_c.unsqueeze(-1) * torch.matmul(q_c, S)
        o_intra = torch.matmul(M_intra[c_idx], u_corr)
        o_c = o_inter + o_intra
        if vmc is not None:
            o_c = o_c * vmc[c_idx].unsqueeze(-1).to(o_c.dtype)

        o_list.append(o_c)
        dn_list.append(dn_c)

        if (c_idx + 1 < nc) or return_final_state:
            S = g_end_c.unsqueeze(-1) * S + torch.matmul(k_end_c.transpose(-1, -2), u_corr)

    return torch.stack(o_list, dim=0), (S if return_final_state else None), torch.stack(dn_list, dim=0)


# ---------------------------------------------------------------------------
# Standalone HybridALiBiDeltaBlockV25 & StandaloneHyperDeltaV25
# ---------------------------------------------------------------------------


class _StandaloneHybridALiBiDeltaBlockV25(nn.Module):
    """Exact standalone mirror of `HybridALiBiDeltaBlockV25` (1:1 identical state_dict keys)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        delta_head_ratio: float = 0.5,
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
        if window_size is None or int(window_size) <= 0 or int(window_size) > 512:
            raise ValueError(f"window_size must be in [1, 512], got {window_size}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.h_attn, self.h_delta = _resolve_hybrid_head_split(self.n_heads, delta_head_ratio)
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
        self.delta_gate_init = str(delta_gate_init).strip().lower()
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

        if self.use_dw_conv:
            self.conv_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.d_model, eps=norm_eps)
            self.dw_conv: Optional[_CausalSafeDepthwiseConv1d] = _CausalSafeDepthwiseConv1d(
                self.d_model, kernel_size=3, is_causal=True
            )
        else:
            self.conv_norm = None
            self.dw_conv = None

        self.norm1 = _FusedRMSNorm(self.d_model, eps=norm_eps)

        self.attn_qkv_proj = nn.Linear(self.d_model, 3 * self.d_attn, bias=False)
        if self.qk_norm_attn:
            self.q_norm_a: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm_a: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm_a = None
            self.k_norm_a = None
        self.attn_o_norm: Optional[_FusedRMSNorm] = (
            _FusedRMSNorm(self.d_attn, eps=norm_eps) if self.use_branch_norm else None
        )
        if self.use_learnable_alibi:
            self.alibi_slope_raw: Optional[nn.Parameter] = nn.Parameter(_gentle_alibi_init_raw(self.h_rec_alibi))
        else:
            self.alibi_slope_raw = None

        self.delta_qkv_proj = nn.Linear(self.d_model, 3 * self.d_delta, bias=False)
        self.delta_gate_proj = nn.Linear(self.d_model, 2 * self.h_delta, bias=True)
        self.delta_o_norm = _FusedRMSNorm(self.d_delta, eps=norm_eps)

        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.resid_drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        self.norm2 = _FusedRMSNorm(self.d_model, eps=norm_eps)
        self.ffn = _SwiGLU(self.d_model, int(d_ff), dropout=self.dropout_p)

        # Pure per-device cache for ALiBi slopes, causal masks, and WY helpers
        # (immune to `transformers 5.x` `init_empty_weights()` meta-device non-persistent buffer corruption!)
        self._mask_cache: Dict[Tuple[Any, ...], Any] = {}
        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            dev = self.delta_gate_proj.bias.device
            dt = self.delta_gate_proj.bias.dtype
            if self.delta_gate_init == "long_overwrite":
                a_bias, b_bias = _long_overwrite_gate_biases(self.h_delta, device=dev, dtype=dt)
                self.delta_gate_proj.bias[: self.h_delta].copy_(a_bias)
                self.delta_gate_proj.bias[self.h_delta :].copy_(b_bias)
            elif self.use_spectral_gate_init:
                a_bias, b_bias = _spectral_householder_gate_biases(self.h_delta, device=dev, dtype=dt)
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

    def _get_alibi_slopes(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = ("slopes", device, dtype)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        slopes = _press_alibi_slopes(self.h_attn).to(device=device, dtype=dtype)
        self._mask_cache[key] = slopes
        return slopes

    def _get_tril_eye(self, C: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = ("tril_eye", device, int(C))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
        eye_c = torch.eye(C, device=device, dtype=torch.float32)
        self._mask_cache[key] = (tril_s, eye_c)
        return tril_s, eye_c

    def _get_effective_alibi_slopes(self, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.use_learnable_alibi and self.alibi_slope_raw is not None:
            m_rec = F.softplus(self.alibi_slope_raw.float())
            if self.h_pure_rope > 0:
                zeros = torch.zeros((self.h_pure_rope,), device=m_rec.device, dtype=torch.float32)
                m_all = torch.cat([zeros, m_rec], dim=0)
            else:
                m_all = m_rec
            return m_all.to(device=device, dtype=dtype)
        if self.use_alibi:
            return self._get_alibi_slopes(device, dtype)
        return None

    def _compute_bias_a(self, rel: torch.Tensor, dtype: torch.dtype) -> Optional[torch.Tensor]:
        slopes = self._get_effective_alibi_slopes(rel.device, dtype)
        if slopes is None:
            return None
        dist = rel.clamp(min=0).to(dtype=dtype)
        return -slopes.view(1, self.h_attn, 1, 1) * dist.unsqueeze(0).unsqueeze(0)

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
                    # Exact mathematical equivalence for monotone right-padded causal SDPA (hits FlashAttention2!):
                    # valid tokens i < L_b only ever attend to j <= i < L_b, and pad rows i >= L_b are zeroed below.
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

    def _forward_branch_b(self, x_in: torch.Tensor, vm: Optional[torch.Tensor]) -> torch.Tensor:
        B, N, _ = x_in.shape
        Hb, dh, Db = self.h_delta, self.head_dim, self.d_delta
        BH = B * Hb
        orig_dtype = x_in.dtype
        C = self.effective_chunk_size(N)
        tril_s, eye_c = self._get_tril_eye(C, x_in.device)
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        qkv = self.delta_qkv_proj(x_in)
        gates = self.delta_gate_proj(x_in)
        triton_fn = _get_colocated_triton_v24_scan() if x_in.is_cuda else None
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

            if triton_fn is not None:
                o_all, _, _ = triton_fn(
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

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        vm_is_right_pad: Optional[bool] = None,
    ) -> torch.Tensor:
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            if vm_is_right_pad is not None and attention_mask.dtype == torch.bool and attention_mask.device == x.device:
                vm_clean = attention_mask
            else:
                vm = attention_mask.to(device=x.device, dtype=torch.bool)
                if not vm.all():
                    vm_clean = vm.contiguous()

        if self.use_dw_conv and self.dw_conv is not None and self.conv_norm is not None:
            if self.dw_conv_mode == "delta_only":
                x_a = self.norm1(x)
                x_b = self.norm1(x + self.dw_conv(self.conv_norm(x), valid_mask=vm_clean))
                out_a = self._forward_branch_a(x_a, vm=vm_clean, vm_is_right_pad=vm_is_right_pad)
                out_b = self._forward_branch_b(x_b, vm=vm_clean)
            else:
                x = x + self.dw_conv(self.conv_norm(x), valid_mask=vm_clean)
                x_in = self.norm1(x)
                out_a = self._forward_branch_a(x_in, vm=vm_clean, vm_is_right_pad=vm_is_right_pad)
                out_b = self._forward_branch_b(x_in, vm=vm_clean)
        else:
            x_in = self.norm1(x)
            out_a = self._forward_branch_a(x_in, vm=vm_clean, vm_is_right_pad=vm_is_right_pad)
            out_b = self._forward_branch_b(x_in, vm=vm_clean)

        merged = torch.cat([out_a, out_b], dim=-1)
        x = x + self.resid_drop(self.o_proj(merged))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)
        return x


class StandaloneHyperDeltaV25(nn.Module):
    """Standalone backbone mirror of `HyperDeltaV25` (1:1 identical state_dict keys)."""

    def __init__(self, config: HyperDeltaV25HFConfig) -> None:
        super().__init__()
        self.config = config
        ex = dict(config.extra or {})

        d = int(config.d_model)
        H = int(config.n_heads)
        d_ff = int(config.resolved_d_ff())
        self.norm_eps = float(config.norm_eps)
        self.is_causal = True

        self.n_prelude_layers = int(getattr(config, "n_prelude_layers", ex.get("n_prelude_layers", 1)))
        self.n_core_layers = int(getattr(config, "n_core_layers", ex.get("n_core_layers", 8)))
        self.n_coda_layers = int(getattr(config, "n_coda_layers", ex.get("n_coda_layers", 1)))
        self.bookend_window = int(getattr(config, "bookend_window", ex.get("bookend_window", 512)))
        self.delta_head_ratio = float(getattr(config, "delta_head_ratio", ex.get("delta_head_ratio", 0.5)))
        self.pos_encoding = str(getattr(config, "pos_encoding", ex.get("pos_encoding", "alibi"))).strip().lower()
        self.rope_base = float(getattr(config, "rope_base", ex.get("rope_base", 10000.0)))
        self.delta_gate_init = str(getattr(config, "delta_gate_init", ex.get("delta_gate_init", "spectral"))).strip().lower()
        self.dw_conv_mode = str(getattr(config, "dw_conv_mode", ex.get("dw_conv_mode", "shared"))).strip().lower()
        self.head_o_norm = bool(getattr(config, "head_o_norm", ex.get("head_o_norm", False)))
        self.emb_scale_sqrt_d = bool(getattr(config, "emb_scale_sqrt_d", ex.get("emb_scale_sqrt_d", False)))
        self._emb_scale = math.sqrt(float(d)) if self.emb_scale_sqrt_d else 1.0
        self.qk_norm_init = float(getattr(config, "qk_norm_init", ex.get("qk_norm_init", 1.0)))
        self.clean_t0_core = bool(getattr(config, "clean_t0_core", ex.get("clean_t0_core", False)))
        self.chunk_size = int(ex.get("chunk_size", 64))
        self.use_bookend_alibi = bool(ex.get("use_bookend_alibi", self.pos_encoding == "alibi")) and (
            self.pos_encoding == "alibi"
        )
        self.use_dw_conv = bool(ex.get("use_dw_conv", True))
        self.use_coda_branch_norm = bool(ex.get("use_coda_branch_norm", True))
        self.use_spectral_gate_init = bool(ex.get("use_spectral_gate_init", True))
        self.lyapunov_eps = float(getattr(config, "lyapunov_eps", ex.get("lyapunov_eps", 0.10)))
        self.use_lyapunov_brake = bool(ex.get("use_lyapunov_brake", self.lyapunov_eps > 0.0)) and (self.lyapunov_eps > 0.0)
        self.lyapunov_power = int(ex.get("lyapunov_power", 2))
        self.recur_gate_bias_init = float(ex.get("recur_gate_bias_init", 1.5))
        self.beta_max = float(ex.get("beta_max", 2.0))
        self.use_qk_norm = bool(ex.get("use_qk_norm", True))
        self.qk_norm_attn = bool(ex.get("qk_norm_attn", True))
        self.logit_softcap = float(ex.get("logit_softcap", 30.0))

        self.emb_dropout = float(getattr(config, "emb_dropout", ex.get("emb_dropout", config.dropout)))
        self.attn_dropout = float(getattr(config, "attn_dropout", ex.get("attn_dropout", config.dropout)))

        self.k_train = max(1, int(ex.get("k_train", 1)))
        self.k_eval = max(1, int(getattr(config, "eval_k", ex.get("k_eval", 1))))
        self.t_train_min = max(1, int(ex.get("t_train_min", 1)))
        self.t_train_max = max(self.t_train_min, int(ex.get("t_train_max", max(3, config.num_steps))))
        self.depth_sigma = float(ex.get("depth_sigma", 0.35))
        self.gradient_checkpointing = bool(ex.get("gradient_checkpointing", True))

        self.sigma_init = float(ex.get("branch_sigma_init", 0.20))
        self.sigma_min = float(ex.get("branch_sigma_min", 0.05))
        self.max_branch_pool = int(ex.get("max_branch_pool", 16))
        self.tau_w_train = float(ex.get("tau_w_train", 0.5))
        self.tau_w_eval = float(ex.get("tau_w_eval", 0.5))
        self.selection_mode = str(ex.get("selection_mode", "entropy"))
        self.stream_vocab_threshold = int(ex.get("stream_vocab_threshold", 4096))
        self.stream_tok_chunk = int(ex.get("stream_tok_chunk", 128))

        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(self.emb_dropout) if self.emb_dropout > 0.0 else nn.Identity()

        def _make_block() -> _StandaloneHybridALiBiDeltaBlockV25:
            return _StandaloneHybridALiBiDeltaBlockV25(
                d_model=d,
                n_heads=H,
                d_ff=d_ff,
                delta_head_ratio=self.delta_head_ratio,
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

        self.prelude_blocks = nn.ModuleList([_make_block() for _ in range(self.n_prelude_layers)])
        self.prelude_norm = _FusedRMSNorm(d, eps=self.norm_eps)

        self.has_branch_gen = bool(self.k_train > 1 or self.k_eval > 1 or ex.get("always_init_branch_gen", False))
        if self.has_branch_gen:
            br_dim = max(64, d // 4)
            self.branch_h_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(d, eps=self.norm_eps)
            self.branch_h_1: Optional[nn.Linear] = nn.Linear(d, br_dim, bias=False)
            self.branch_h_2: Optional[nn.Linear] = nn.Linear(br_dim, d, bias=False)
            self.sigma_h_raw: Optional[nn.Parameter] = nn.Parameter(
                _inv_softplus_tensor(max(1e-4, self.sigma_init - self.sigma_min))
            )
        else:
            self.branch_h_norm = None
            self.branch_h_1 = None
            self.branch_h_2 = None
            self.sigma_h_raw = None
        self._angle_pool_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}

        self.anc_norm = _FusedRMSNorm(d, eps=self.norm_eps)
        self.anc_proj = nn.Linear(d, d, bias=False)
        self.core_blocks = nn.ModuleList([_make_block() for _ in range(self.n_core_layers)])
        self.core_out_norm = _FusedRMSNorm(d, eps=self.norm_eps)
        self.gate_norm = _FusedRMSNorm(d, eps=self.norm_eps)
        self.recur_gate = nn.Linear(d, d, bias=True)

        self.coda_blocks = nn.ModuleList([_make_block() for _ in range(self.n_coda_layers)])
        self.final_norm = _FusedRMSNorm(d, eps=self.norm_eps)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        n_eff_init = max(1, self.n_prelude_layers + self.n_core_layers * max(1, int(self.config.num_steps)) + self.n_coda_layers)
        res_std = 0.02 / math.sqrt(2.0 * float(n_eff_init))

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for stack in (self.prelude_blocks, self.core_blocks, self.coda_blocks):
            for blk in stack:
                for m in blk.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, mean=0.0, std=0.02)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
                    elif isinstance(m, _FusedRMSNorm):
                        nn.init.ones_(m.weight)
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
                self.sigma_h_raw.copy_(_inv_softplus_tensor(max(1e-4, self.sigma_init - self.sigma_min)).to(self.sigma_h_raw))

    def _resolve_num_steps(self, num_steps: Optional[int]) -> int:
        if num_steps is not None:
            return max(1, int(num_steps))
        env_t = os.environ.get("LRT_EVAL_T", "").strip()
        if env_t:
            try:
                val = int(env_t)
                if val >= 1:
                    return val
            except ValueError:
                pass
        if self.training and getattr(self.config, "hf_randomize_depth", False) and self.t_train_max > self.t_train_min:
            mu = math.log(max(1.0, float(self.config.num_steps))) - 0.5 * (self.depth_sigma ** 2)
            rate = max(0.1, math.exp(mu + self.depth_sigma * float(torch.randn(1).item())))
            sampled = 1 + int(torch.poisson(torch.tensor(rate)).item())
            return max(self.t_train_min, min(self.t_train_max, sampled))
        return max(1, int(getattr(self.config, "default_num_steps", getattr(self.config, "eval_num_steps", 2))))

    def _resolve_num_worlds(self, num_worlds: Optional[int]) -> int:
        if num_worlds is not None:
            K = max(1, int(num_worlds))
        else:
            env_k = os.environ.get("LRT_EVAL_K", "").strip()
            if env_k:
                try:
                    K = max(1, int(env_k))
                except ValueError:
                    K = self.k_eval
            elif not getattr(self.config, "hf_randomize_depth", False):
                # Exported HF models always use consistent eval_k in train & eval (prevents GLUE K=2/K=1 mismatch!)
                K = self.k_eval
            else:
                K = self.k_train if self.training else self.k_eval
        if K > 1 and not self.has_branch_gen:
            return 1
        return K

    def _select_world_branch_ids(self, K: int, device: torch.device, *, deterministic: bool = False) -> torch.Tensor:
        if K == 1:
            return torch.zeros((1,), device=device, dtype=torch.long)
        if self.training and (not deterministic) and getattr(self.config, "hf_randomize_depth", False):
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
        self, x: torch.Tensor, valid_bool: Optional[torch.Tensor], K: int, *, deterministic_branches: bool = False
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

        branch_ids = self._select_world_branch_ids(K, device, deterministic=deterministic_branches)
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
        sigma_h = self.sigma_min + F.softplus(sh_raw)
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
    def _detect_left_pad(vm: torch.Tensor) -> Tuple[bool, torch.Tensor]:
        has_any = vm.any(dim=1)
        first_valid = vm.to(dtype=torch.int64).argmax(dim=1)
        lead_pad = torch.where(has_any, first_valid, torch.zeros_like(first_valid))
        return bool((lead_pad > 0).any().item()), lead_pad

    @staticmethod
    def _shift_left_pad_embeds(
        embeds: torch.Tensor, vm: torch.Tensor, lead_pad: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = embeds.shape
        pos = torch.arange(N, dtype=torch.int64, device=embeds.device).unsqueeze(0)
        src_pos = pos + lead_pad.unsqueeze(1)
        in_range = src_pos < N
        src_clamped = src_pos.clamp(max=N - 1)
        e_shifted = embeds.gather(1, src_clamped.unsqueeze(-1).expand(B, N, D))
        e_shifted = e_shifted * in_range.unsqueeze(-1).to(dtype=embeds.dtype)
        m_shifted = torch.where(in_range, vm.gather(1, src_clamped), torch.zeros_like(vm))
        return e_shifted, m_shifted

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
        blk: _StandaloneHybridALiBiDeltaBlockV25,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        use_ckpt: bool,
        vm_is_right_pad: Optional[bool] = None,
    ) -> torch.Tensor:
        if use_ckpt:
            return checkpoint(blk, x, mask, vm_is_right_pad, use_reentrant=False)
        return blk(x, attention_mask=mask, vm_is_right_pad=vm_is_right_pad)

    def _outer_lyapunov_update(
        self, h: torch.Tensor, u: torch.Tensor, mask: Optional[torch.Tensor]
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

    def _mix_worlds_logits(
        self,
        coda_worlds: torch.Tensor,
        lm_head: nn.Linear,
        use_ckpt: bool,
    ) -> torch.Tensor:
        B, K, N, _ = coda_worlds.shape
        V = self.config.vocab_size
        tau_w = self.tau_w_train if self.training else self.tau_w_eval
        use_stream = (V > self.stream_vocab_threshold) and (N > self.stream_tok_chunk)
        if use_stream:
            chunks: List[torch.Tensor] = []
            cs = self.stream_tok_chunk

            def _run_c(cw_c: torch.Tensor) -> torch.Tensor:
                L_c = self._apply_softcap(lm_head(cw_c))
                H_c = self._compute_entropy_from_logits(L_c)
                phi_c = torch.log(H_c + 1e-5)
                if self.selection_mode == "mean_logits":
                    return L_c.float().mean(dim=1)
                w_c = F.softmax(-phi_c / tau_w, dim=1).detach()
                log_p_c = F.log_softmax(L_c.float(), dim=-1)
                return torch.logsumexp(torch.log(w_c.clamp_min(1e-12)).unsqueeze(-1) + log_p_c, dim=1)

            for s in range(0, N, cs):
                e = min(N, s + cs)
                cw_slice = coda_worlds[:, :, s:e, :]
                if use_ckpt:
                    chunks.append(checkpoint(_run_c, cw_slice, use_reentrant=False))
                else:
                    chunks.append(_run_c(cw_slice))
            return torch.cat(chunks, dim=1)

        L_k = self._apply_softcap(lm_head(coda_worlds))
        H_tok = self._compute_entropy_from_logits(L_k)
        phi = torch.log(H_tok + 1e-5)
        if self.selection_mode == "mean_logits":
            return L_k.float().mean(dim=1)
        w_sel = F.softmax(-phi / tau_w, dim=1).detach()
        log_p_k = F.log_softmax(L_k.float(), dim=-1)
        return torch.logsumexp(torch.log(w_sel.clamp_min(1e-12)).unsqueeze(-1) + log_p_k, dim=1)

    def forward_backbone(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        num_worlds: Optional[int] = None,
        output_hidden_states: bool = False,
        lm_head: Optional[nn.Linear] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, ...]]]:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Provide either input_ids or inputs_embeds")
            raw_emb = self.tok_emb(input_ids)
            if self.emb_scale_sqrt_d:
                raw_emb = raw_emb * self._emb_scale
            embeds = self.emb_drop(raw_emb)
        else:
            embeds = self.emb_drop(inputs_embeds)

        B, N, _ = embeds.shape
        device = embeds.device
        T = self._resolve_num_steps(num_steps)
        K = self._resolve_num_worlds(num_worlds)

        no_ckpt_env = os.environ.get("LRT_NO_GRAD_CKPT", "0").strip().lower() in ("1", "true", "yes", "on")
        use_ckpt = bool(self.training and self.gradient_checkpointing and torch.is_grad_enabled() and not no_ckpt_env)

        vm_orig: Optional[torch.Tensor] = None
        did_shift = False
        lead_pad: Optional[torch.Tensor] = None
        x_work = embeds
        vm_work: Optional[torch.Tensor] = None

        if attention_mask is not None:
            vm = attention_mask.to(device=device, dtype=torch.bool)
            if not vm.all():
                vm_orig = vm.contiguous()
                did_shift, lead_pad = self._detect_left_pad(vm_orig)
                if did_shift:
                    x_work, vm_work = self._shift_left_pad_embeds(embeds, vm_orig, lead_pad)
                    if vm_work.all():
                        vm_work = None
                else:
                    vm_work = vm_orig

        vm_is_right_pad: Optional[bool] = None
        if vm_work is not None:
            vm_work = vm_work.contiguous()
            x_work = x_work * vm_work.unsqueeze(-1).to(x_work.dtype)
            vm_is_right_pad = True if N <= 1 else not bool((~vm_work[:, :-1] & vm_work[:, 1:]).any().item())

        all_hidden: Optional[List[torch.Tensor]] = [] if output_hidden_states else None
        if all_hidden is not None:
            all_hidden.append(
                self._unshift_left_pad_tensor(x_work, vm_orig, lead_pad)
                if (did_shift and vm_orig is not None and lead_pad is not None)
                else x_work
            )

        # 1. Prelude Stack
        x = x_work
        for blk in self.prelude_blocks:
            x = self._run_block(blk, x, vm_work, use_ckpt=use_ckpt, vm_is_right_pad=vm_is_right_pad)
        x = self.prelude_norm(x)
        if vm_work is not None:
            x = x * vm_work.unsqueeze(-1).to(x.dtype)
        if all_hidden is not None:
            all_hidden.append(
                self._unshift_left_pad_tensor(x, vm_orig, lead_pad)
                if (did_shift and vm_orig is not None and lead_pad is not None)
                else x
            )

        # 2. Initialize K parallel worlds & input anchor (deterministic branches in AutoModel / exported HF)
        h = self._init_parallel_worlds(x, vm_work, K=K, deterministic_branches=(lm_head is None))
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

        # 3. Multi-Stage Recurrent Core Stack
        for t_idx in range(T):
            u = h + x_anc
            if mask_bk is not None:
                u = u * mask_bk.unsqueeze(-1).to(u.dtype)
            for blk in self.core_blocks:
                u = self._run_block(blk, u, mask_bk, use_ckpt=use_ckpt, vm_is_right_pad=vm_is_right_pad)
            if self.clean_t0_core and t_idx == 0:
                h = _unit_sphere_rms(self.core_out_norm(u), eps=self.norm_eps)
                if mask_bk is not None:
                    h = h * mask_bk.unsqueeze(-1).to(h.dtype)
            else:
                h = self._outer_lyapunov_update(h, u, mask_bk)
            if all_hidden is not None:
                h_snap = h.view(B, K, N, -1).mean(dim=1) if K > 1 else h
                all_hidden.append(
                    self._unshift_left_pad_tensor(h_snap, vm_orig, lead_pad)
                    if (did_shift and vm_orig is not None and lead_pad is not None)
                    else h_snap
                )

        # 4. Coda Stack
        c = h
        for blk in self.coda_blocks:
            c = self._run_block(blk, c, mask_bk, use_ckpt=use_ckpt, vm_is_right_pad=vm_is_right_pad)
        c = self.final_norm(c)
        if mask_bk is not None:
            c = c * mask_bk.unsqueeze(-1).to(c.dtype)

        # 5. Unshift back & optional LMHead
        if K == 1:
            last_hidden = c
            if did_shift and vm_orig is not None and lead_pad is not None:
                last_hidden = self._unshift_left_pad_tensor(last_hidden, vm_orig, lead_pad)
            logits = self._apply_softcap(lm_head(last_hidden)) if lm_head is not None else None
        else:
            c_worlds = c.view(B, K, N, -1)
            if did_shift and vm_orig is not None and lead_pad is not None:
                c_worlds = self._unshift_left_pad_tensor(
                    c_worlds.transpose(1, 2).contiguous(), vm_orig, lead_pad
                ).transpose(1, 2).contiguous()
            last_hidden = c_worlds.mean(dim=1)
            logits = self._mix_worlds_logits(c_worlds, lm_head, use_ckpt=use_ckpt) if lm_head is not None else None

        if all_hidden is not None:
            all_hidden.append(last_hidden)

        return last_hidden, logits, (tuple(all_hidden) if all_hidden is not None else None)


# ---------------------------------------------------------------------------
# HuggingFace PreTrainedModel Wrappers (AutoModel & AutoModelForCausalLM)
# ---------------------------------------------------------------------------


class HyperDeltaV25HFPreTrainedModel(PreTrainedModel):
    config_class = HyperDeltaV25HFConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, StandaloneHyperDeltaV25):
            module.reset_parameters()
        elif isinstance(module, nn.Linear) and module is getattr(self, "lm_head", None):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


class HyperDeltaV25HFModel(HyperDeltaV25HFPreTrainedModel):
    """Base backbone for `AutoModel.from_pretrained(..., trust_remote_code=True)`.

    STRICTLY has NO `.logits` attribute on the model OR on its returned `BaseModelOutput`.
    """

    def __init__(self, config: HyperDeltaV25HFConfig) -> None:
        super().__init__(config)
        self.core = StandaloneHyperDeltaV25(config)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.core.tok_emb

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.core.tok_emb = value

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        num_steps: Optional[int] = None,
        num_worlds: Optional[int] = None,
        **kwargs: Any,
    ) -> Union[Tuple[Any, ...], BaseModelOutput]:
        use_return_dict = getattr(self.config, "return_dict", True) if return_dict is None else bool(return_dict)
        want_hidden = bool(output_hidden_states) if output_hidden_states is not None else False

        last_hidden_state, _, all_hidden = self.core.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            num_steps=num_steps,
            num_worlds=num_worlds,
            output_hidden_states=want_hidden,
            lm_head=None,
        )

        if not use_return_dict:
            out: Tuple[Any, ...] = (last_hidden_state,)
            if all_hidden is not None:
                out = out + (all_hidden,)
            return out

        return BaseModelOutput(
            last_hidden_state=last_hidden_state,
            hidden_states=all_hidden,
            attentions=None,
        )


class HyperDeltaV25HFForCausalLM(HyperDeltaV25HFPreTrainedModel, _GenerationMixin):
    """Causal LM wrapper for `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`."""

    _tied_weights_keys: Any = (
        {"lm_head.weight": "model.core.tok_emb.weight"}
        if _TF_MAJOR >= 5
        else ["lm_head.weight"]
    )

    def __init__(self, config: HyperDeltaV25HFConfig) -> None:
        super().__init__(config)
        self.model = HyperDeltaV25HFModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.core.tok_emb

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.core.tok_emb = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def get_decoder(self) -> HyperDeltaV25HFModel:
        return self.model

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        num_steps: Optional[int] = None,
        num_worlds: Optional[int] = None,
        **kwargs: Any,
    ) -> Union[Tuple[Any, ...], CausalLMOutputWithPast]:
        use_return_dict = getattr(self.config, "return_dict", True) if return_dict is None else bool(return_dict)
        want_hidden = bool(output_hidden_states) if output_hidden_states is not None else False

        _, logits, all_hidden = self.model.core.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            num_steps=num_steps,
            num_worlds=num_worlds,
            output_hidden_states=want_hidden,
            lm_head=self.lm_head,
        )
        assert logits is not None

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not use_return_dict:
            out: Tuple[Any, ...] = (logits,)
            if all_hidden is not None:
                out = out + (all_hidden,)
            return ((loss,) + out) if loss is not None else out

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            hidden_states=all_hidden,
            attentions=None,
        )


__all__ = [
    "HyperDeltaV25HFConfig",
    "HyperDeltaV25HFPreTrainedModel",
    "HyperDeltaV25HFModel",
    "HyperDeltaV25HFForCausalLM",
    "StandaloneHyperDeltaV25",
]
