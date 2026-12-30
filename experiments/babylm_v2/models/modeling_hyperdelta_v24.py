"""Self-contained HuggingFace PreTrainedModel implementation for HyperDelta-RT v2.4.

ZERO external repository imports: safe to copy directly into an exported HuggingFace
model directory alongside `configuration_hyperdelta_v24.py` for standalone `python -I` +
`AutoModel.from_pretrained(..., trust_remote_code=True)` and
`AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` loading.

Key contracts guaranteed for `babylm-eval` & `lm-eval`:
1. `HyperDeltaV24HFModel` returns `BaseModelOutput(last_hidden_state=...)` with STRICTLY NO
   `.logits` attribute on either the model or output (required by `classifier_model.py`).
2. `HyperDeltaV24HFForCausalLM` returns `CausalLMOutputWithPast(loss=..., logits=...)` with
   tied `lm_head.weight <-> model.core.tok_emb.weight` across `transformers 4.x` & `5.x`.
3. Left-padding invariance `<= 1e-4` (exact `< 1e-5` in fp32) at ALL lengths `N >= 1` for
   both `K=1` and `K=2`, via `fixed_ws_block_size=True` default + causal left-pad compaction.
4. Supports wider head dims `dh in {64, 96, 128}` (including odd causal `H`, e.g. `H=7, dh=128`),
   `bookend_window in {256, 512}`, `K in {1, 2}`, independent `emb_dropout` / `attn_dropout`.
5. Runtime environment controls (no re-export required!):
   - `LRT_EVAL_T=<int>`: overrides default recurrent depth `default_num_steps` (`eval_num_steps`)!
   - `LRT_EVAL_K=<int>`: overrides default parallel worlds `eval_k` (if branch generators exist)!
   - `LRT_NO_GRAD_CKPT=1`: disables core gradient checkpointing for fast `(Super)GLUE` fine-tuning!
   - `LRT_EVAL_DP=1`: 100% `nn.DataParallel`-safe per-device caching!
   - `LRT_TRITON_SCAN=1`: optionally loads co-located `triton_h_deltascan_v24.py` on CUDA!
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
import transformers as _transformers
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutputWithPast

try:
    from transformers.generation import GenerationMixin as _GenerationMixin
except Exception:
    class _GenerationMixin:  # type: ignore[no-redef]
        pass

try:
    from .configuration_hyperdelta_v24 import HyperDeltaV24HFConfig
except ImportError:
    from configuration_hyperdelta_v24 import HyperDeltaV24HFConfig  # type: ignore[no-redef]


_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_TF_MAJOR = int(str(getattr(_transformers, "__version__", "5.0.0")).split(".")[0])

_TRITON_SCAN_CACHE: Dict[str, Tuple[Optional[Callable[[], bool]], Optional[Callable[..., Any]]]] = {}


def _resolve_triton_v24(model_dir_hint: Optional[str] = None) -> Tuple[bool, Optional[Callable[..., Any]]]:
    """Dynamically locate co-located `triton_h_deltascan_v24.py` without static external imports."""
    if os.environ.get("LRT_TRITON_SCAN", "0").strip() != "1":
        return False, None
    key = str(model_dir_hint or "")
    if key in _TRITON_SCAN_CACHE:
        en_fn, scan_fn = _TRITON_SCAN_CACHE[key]
        return bool(en_fn is not None and scan_fn is not None and en_fn()), scan_fn

    candidates: List[Path] = [Path(__file__).resolve().parent / "triton_h_deltascan_v24.py"]
    if model_dir_hint:
        p_hint = Path(model_dir_hint)
        if p_hint.is_dir():
            candidates.append(p_hint / "triton_h_deltascan_v24.py")

    en_fn = None
    scan_fn = None
    for cand in candidates:
        if cand.is_file():
            try:
                spec = importlib.util.spec_from_file_location("_hf_triton_h_deltascan_v24", str(cand))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    en_fn = getattr(mod, "is_triton_scan_enabled", None)
                    scan_fn = getattr(mod, "triton_h_deltascan_from_chunks", None)
                    if en_fn is not None and scan_fn is not None:
                        break
            except Exception:
                en_fn = None
                scan_fn = None

    _TRITON_SCAN_CACHE[key] = (en_fn, scan_fn)
    return bool(en_fn is not None and scan_fn is not None and en_fn()), scan_fn


# ---------------------------------------------------------------------------
# Self-contained Primitives (100% DataParallel-Safe, Exact v2.4 Parity)
# ---------------------------------------------------------------------------


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def _inv_softplus_tensor(y: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(y.clamp_min(1e-6)))


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class _FusedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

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


class _RotaryEmbedding(nn.Module):
    """Per-device cached RoPE safe under `nn.DataParallel` multi-GPU replication."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        self._init_max_seq_len = int(max_seq_len)
        self._dev_cache: Dict[torch.device, Tuple[int, torch.Tensor, torch.Tensor]] = {}

    def _build_cache(self, seq_len: int, device: torch.device) -> Tuple[int, torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        entry = (seq_len, emb.cos()[None, None, :, :], emb.sin()[None, None, :, :])
        self._dev_cache[device] = entry
        return entry

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        entry = self._dev_cache.get(device)
        if entry is None or seq_len > entry[0]:
            prev_len = entry[0] if entry is not None else 0
            new_len = max(seq_len, self._init_max_seq_len, prev_len * 2 if prev_len > 0 else seq_len)
            entry = self._build_cache(new_len, device=device)
        _, cos_c, sin_c = entry
        return cos_c[:, :, :seq_len, :].to(dtype), sin_c[:, :, :seq_len, :].to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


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


def _alibi_geometric_slopes(n_heads: int, m_max: float = 0.5, m_min: float = 0.5 / 64.0) -> torch.Tensor:
    if n_heads <= 1:
        return torch.tensor([m_max], dtype=torch.float32)
    exps = torch.linspace(0.0, 1.0, n_heads, dtype=torch.float32)
    return m_max * (m_min / m_max) ** exps


def _press_alibi_slopes(n_heads: int) -> torch.Tensor:
    exps = torch.arange(1, n_heads + 1, dtype=torch.float32) * (8.0 / float(n_heads))
    return 2.0 ** (-exps)


def _bidir_directional_alibi_init(n_heads: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if n_heads < 2 or n_heads % 2 != 0:
        raise ValueError(f"Bidirectional directional ALiBi requires even n_heads >= 2, got {n_heads}")
    half = n_heads // 2
    if half == 2:
        base = torch.tensor([0.25, 0.015625], dtype=torch.float32)
    else:
        exps = torch.linspace(2.0, 6.0, half, dtype=torch.float32)
        base = 2.0 ** (-exps)
    steep = 2.0 * base + 0.5
    return torch.cat([base, steep], dim=0), torch.cat([steep, base], dim=0)


def _hybrid_coda_causal_alibi_init(n_heads_a: int) -> torch.Tensor:
    if n_heads_a == 2:
        return torch.tensor([0.25, 0.0078125], dtype=torch.float32)
    return _press_alibi_slopes(n_heads_a)


def _hybrid_coda_bidir_alibi_init(n_heads_a: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if n_heads_a < 2 or n_heads_a % 2 != 0:
        raise ValueError(f"Bidirectional HybridALiBiDeltaCoda Branch A requires even H_a >= 2, got {n_heads_a}")
    if n_heads_a == 2:
        return (
            torch.tensor([0.25, 1.0], dtype=torch.float32),
            torch.tensor([1.0, 0.25], dtype=torch.float32),
        )
    return _bidir_directional_alibi_init(n_heads_a)


def _spectral_householder_gate_biases(
    n_heads: int,
    is_causal: bool,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    H = int(n_heads)
    if H < 1:
        raise ValueError(f"n_heads must be >= 1, got {H}")
    if is_causal:
        if H == 1:
            return (
                torch.tensor([3.5], device=device, dtype=dtype),
                torch.tensor([1.0], device=device, dtype=dtype),
            )
        return (
            torch.linspace(1.0, 4.5, H, device=device, dtype=dtype),
            torch.linspace(-0.8, 1.6, H, device=device, dtype=dtype),
        )
    if H % 2 != 0:
        raise ValueError(f"Bidirectional spectral gate init requires even n_heads, got {H}")
    half = H // 2
    if half == 1:
        a_half = torch.tensor([3.5], device=device, dtype=dtype)
        b_half = torch.tensor([1.0], device=device, dtype=dtype)
    else:
        a_half = torch.linspace(1.2, 4.0, half, device=device, dtype=dtype)
        b_half = torch.linspace(-0.5, 1.2, half, device=device, dtype=dtype)
    return torch.cat([a_half, a_half], dim=0), torch.cat([b_half, b_half], dim=0)


def _init_transformer_weights(module: nn.Module, std: float = 0.02, residual_scale: int = 4) -> None:
    res_std = std / math.sqrt(2.0 * max(1, residual_scale))
    for name, m in module.named_modules():
        if isinstance(m, nn.Linear):
            s = res_std if (name.endswith("o_proj") or name.endswith("w_down")) else std
            nn.init.normal_(m.weight, mean=0.0, std=s)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, (_RMSNorm, _FusedRMSNorm)):
            nn.init.ones_(m.weight)


# ---------------------------------------------------------------------------
# Overflow-Proof Chunkwise Parallel WY Gated Householder-DeltaNet Kernel
# ---------------------------------------------------------------------------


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
    nc, BH, C, dk = qc.shape
    dv = vc.shape[-1]
    work_dtype = qc.dtype

    log_gamma = torch.cumsum(log_a, dim=-1)
    gamma = torch.exp(log_gamma)

    diff = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)
    G_strict = torch.exp(diff.clamp(max=0.0)).masked_fill(~tril_s, 0.0)
    G_incl = G_strict + eye

    KK = torch.matmul(kc, kc.transpose(-1, -2))
    L = eye + bc.unsqueeze(-1) * (G_strict * KK)

    rhs = torch.cat([bc.unsqueeze(-1) * vc, (bc * gamma).unsqueeze(-1) * kc], dim=-1)
    UP = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    U_chunk, P_chunk = UP.split([dv, dk], dim=-1)

    QK_G = G_incl * torch.matmul(qc, kc.transpose(-1, -2))

    if nc == 1 and not return_final_state:
        W_eff_all = U_chunk
        o_all = torch.matmul(QK_G, W_eff_all)
        S_final: Optional[torch.Tensor] = None
    else:
        U_chunk = U_chunk.contiguous()
        P_chunk = P_chunk.contiguous()
        gamma_end_unsq = gamma[..., -1].unsqueeze(-1).unsqueeze(-1).contiguous()
        end_ratio = torch.exp((log_gamma[..., -1:] - log_gamma).clamp(max=0.0))
        k_weighted_t = (end_ratio.unsqueeze(-1) * kc).transpose(-1, -2).contiguous()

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

            W_eff_all = torch.stack(W_list, dim=0)
            S_prev = torch.stack(S_hist, dim=0)
            o_local = torch.matmul(QK_G, W_eff_all)
            qS_tail = torch.matmul(qc[1:], S_prev)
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


def _chunkwise_wy_householder_delta(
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
                vm = vm.unsqueeze(1).expand(B, H, N)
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
            qf, kf, vf = qf * vm_f, kf * vm_f, vf * vm_f
            af = torch.where(vm, af, torch.ones_like(af))
            bf = torch.where(vm, bf, torch.zeros_like(bf))

        qc = qf.reshape(BH, nc, C, dk).transpose(0, 1).contiguous()
        kc = kf.reshape(BH, nc, C, dk).transpose(0, 1).contiguous()
        vc = vf.reshape(BH, nc, C, dv).transpose(0, 1).contiguous()
        log_a = torch.log(af.reshape(BH, nc, C).transpose(0, 1).contiguous().clamp_min(1e-6))
        bc = bf.reshape(BH, nc, C).transpose(0, 1).contiguous()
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


# ---------------------------------------------------------------------------
# Architecture Submodules (1:1 state_dict parity with HyperDeltaV24 / V23)
# ---------------------------------------------------------------------------


class _CausalSafeDepthwiseConv1d(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 3, is_causal: bool = True) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        self.is_causal = bool(is_causal)
        self.conv = nn.Conv1d(self.d_model, self.d_model, self.kernel_size, groups=self.d_model, bias=True)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        vm_f: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_f = vm.unsqueeze(-1).to(dtype=x.dtype)
                x = x * vm_f
        xt = x.transpose(1, 2)
        if self.is_causal:
            xt = F.pad(xt, (self.kernel_size - 1, 0), value=0.0)
        else:
            pad = self.kernel_size // 2
            xt = F.pad(xt, (pad, pad), value=0.0)
        y = self.conv(xt).transpose(1, 2)
        if vm_f is not None:
            y = y * vm_f
        return y


class _RoPEFreeALiBiWindowAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        is_causal: bool = True,
        window_size: Optional[int] = 512,
        use_alibi: bool = True,
        qk_norm: bool = True,
        dropout: float = 0.0,
        attn_dropout: Optional[float] = None,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.is_causal = bool(is_causal)
        self.window_size: Optional[int] = int(window_size) if window_size is not None else None
        self.use_alibi = bool(use_alibi)
        self.dropout_p = float(dropout if attn_dropout is None else attn_dropout)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if qk_norm:
            self.q_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        if self.use_alibi:
            if self.is_causal:
                self.slopes_left_raw = nn.Parameter(_inv_softplus_tensor(_press_alibi_slopes(self.n_heads)))
                self.register_parameter("slopes_right_raw", None)
            else:
                ml, mr = _bidir_directional_alibi_init(self.n_heads)
                self.slopes_left_raw = nn.Parameter(_inv_softplus_tensor(ml))
                self.slopes_right_raw = nn.Parameter(_inv_softplus_tensor(mr))
        else:
            self.register_parameter("slopes_left_raw", None)
            self.register_parameter("slopes_right_raw", None)

    def _compute_bias(self, rel: torch.Tensor, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if not self.use_alibi or self.slopes_left_raw is None:
            return None
        sl_raw = self.slopes_left_raw if torch.is_grad_enabled() else self.slopes_left_raw.detach()
        ml = F.softplus(sl_raw).to(dtype=dtype).view(1, self.n_heads, 1, 1)
        rel_l = rel.clamp_min(0).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
        if self.is_causal or self.slopes_right_raw is None:
            return -ml * rel_l
        sr_raw = self.slopes_right_raw if torch.is_grad_enabled() else self.slopes_right_raw.detach()
        mr = F.softplus(sr_raw).to(dtype=dtype).view(1, self.n_heads, 1, 1)
        rel_r = (-rel).clamp_min(0).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
        return -ml * rel_l - mr * rel_r

    def forward(
        self,
        x: torch.Tensor,
        is_causal: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        causal = self.is_causal if is_causal is None else bool(is_causal)
        B, N, D = x.shape
        H, dh = self.n_heads, self.head_dim
        device, dtype = x.device, x.dtype
        drop_p = self.dropout_p if self.training else 0.0

        q = self.q_proj(x).view(B, N, H, dh).transpose(1, 2)
        k = self.k_proj(x).view(B, N, H, dh).transpose(1, 2)
        v = self.v_proj(x).view(B, N, H, dh).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        vm: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm_raw = attention_mask.to(device=device, dtype=torch.bool)
            if not vm_raw.all():
                vm = vm_raw

        W = self.window_size
        if W is None or N <= W:
            idx = torch.arange(N, device=device)
            rel = idx.unsqueeze(1) - idx.unsqueeze(0)
            bias = self._compute_bias(rel, q.dtype)
            if bias is not None:
                if causal:
                    bias = bias.masked_fill((rel < 0).view(1, 1, N, N), float("-inf"))
                if vm is not None:
                    eye = (rel == 0).view(1, 1, N, N)
                    allow = vm.view(B, 1, 1, N) | eye
                    if causal:
                        allow = (vm.view(B, 1, 1, N) & (rel >= 0).view(1, 1, N, N)) | eye
                    bias = bias.expand(B, H, N, N).masked_fill(~allow, float("-inf"))
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=drop_p, is_causal=False)
            elif vm is not None:
                eye = (rel == 0).view(1, 1, N, N)
                allow = vm.view(B, 1, 1, N)
                if causal:
                    allow = allow & (rel >= 0).view(1, 1, N, N)
                allow = allow | eye
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow, dropout_p=drop_p, is_causal=False)
            else:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=causal)

            out = out.transpose(1, 2).contiguous().view(B, N, D)
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(dtype)
            return self.resid_drop(self.o_proj(out))

        pad_r = (-N) % W
        N_pad = N + pad_r
        nb = N_pad // W

        if pad_r > 0:
            qp = F.pad(q, (0, 0, 0, pad_r), value=0.0)
            kp = F.pad(k, (0, 0, 0, pad_r), value=0.0)
            vp = F.pad(v, (0, 0, 0, pad_r), value=0.0)
        else:
            qp, kp, vp = q, k, v

        if vm is not None:
            vmp = F.pad(vm, (0, pad_r), value=False) if pad_r > 0 else vm
        else:
            vmp = torch.ones((B, N_pad), device=device, dtype=torch.bool)
            if pad_r > 0:
                vmp[:, N:] = False

        q_blk = qp.view(B, H, nb, W, dh).transpose(1, 2).reshape(B * nb, H, W, dh)

        if causal:
            k_win = F.pad(kp, (0, 0, W, 0), value=0.0).unfold(2, 2 * W, W).permute(0, 2, 1, 4, 3).reshape(
                B * nb, H, 2 * W, dh
            )
            v_win = F.pad(vp, (0, 0, W, 0), value=0.0).unfold(2, 2 * W, W).permute(0, 2, 1, 4, 3).reshape(
                B * nb, H, 2 * W, dh
            )
            vm_win = F.pad(vmp, (W, 0), value=False).unfold(1, 2 * W, W).reshape(B * nb, 1, 1, 2 * W)
            rel = (torch.arange(W, device=device).unsqueeze(1) + W) - torch.arange(2 * W, device=device).unsqueeze(0)
            in_win = (rel >= 0) & (rel < W)
            eye = rel == 0
            allow = (in_win.view(1, 1, W, 2 * W) & vm_win) | eye.view(1, 1, W, 2 * W)
            bias = self._compute_bias(rel, q.dtype)
            attn_mask = (
                bias.expand(B * nb, H, W, 2 * W).masked_fill(~allow, float("-inf"))
                if bias is not None
                else allow
            )
        else:
            k_win = F.pad(kp, (0, 0, W, W), value=0.0).unfold(2, 3 * W, W).permute(0, 2, 1, 4, 3).reshape(
                B * nb, H, 3 * W, dh
            )
            v_win = F.pad(vp, (0, 0, W, W), value=0.0).unfold(2, 3 * W, W).permute(0, 2, 1, 4, 3).reshape(
                B * nb, H, 3 * W, dh
            )
            vm_win = F.pad(vmp, (W, W), value=False).unfold(1, 3 * W, W).reshape(B * nb, 1, 1, 3 * W)
            rel = (torch.arange(W, device=device).unsqueeze(1) + W) - torch.arange(3 * W, device=device).unsqueeze(0)
            in_win = rel.abs() < W
            eye = rel == 0
            allow = (in_win.view(1, 1, W, 3 * W) & vm_win) | eye.view(1, 1, W, 3 * W)
            bias = self._compute_bias(rel, q.dtype)
            attn_mask = (
                bias.expand(B * nb, H, W, 3 * W).masked_fill(~allow, float("-inf"))
                if bias is not None
                else allow
            )

        out_blk = F.scaled_dot_product_attention(q_blk, k_win, v_win, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        out = out_blk.view(B, nb, H, W, dh).permute(0, 1, 3, 2, 4).reshape(B, N_pad, D)[:, :N, :]
        if vm is not None:
            out = out * vm.unsqueeze(-1).to(dtype)
        return self.resid_drop(self.o_proj(out))


class _RoPEFreeALiBiBookend(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        is_causal: bool = True,
        window_size: Optional[int] = 512,
        use_alibi: bool = True,
        use_dw_conv: bool = False,
        qk_norm: bool = True,
        dropout: float = 0.0,
        attn_dropout: Optional[float] = None,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.use_dw_conv = bool(use_dw_conv)
        if self.use_dw_conv:
            self.conv_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(d_model, eps=norm_eps)
            self.dw_conv: Optional[_CausalSafeDepthwiseConv1d] = _CausalSafeDepthwiseConv1d(
                d_model, kernel_size=3, is_causal=is_causal
            )
        else:
            self.conv_norm = None
            self.dw_conv = None

        self.norm1 = _FusedRMSNorm(d_model, eps=norm_eps)
        self.attn = _RoPEFreeALiBiWindowAttention(
            d_model=d_model,
            n_heads=n_heads,
            is_causal=is_causal,
            window_size=window_size,
            use_alibi=use_alibi,
            qk_norm=qk_norm,
            dropout=dropout,
            attn_dropout=attn_dropout,
            norm_eps=norm_eps,
        )
        self.norm2 = _FusedRMSNorm(d_model, eps=norm_eps)
        self.ffn = _SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm

        if self.use_dw_conv and self.dw_conv is not None and self.conv_norm is not None:
            x = x + self.dw_conv(self.conv_norm(x), valid_mask=vm_clean)

        x = x + self.attn(self.norm1(x), is_causal=is_causal, attention_mask=vm_clean)
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)
        return x


class _HouseholderDeltaScan(nn.Module):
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
        model_dir_hint: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.is_causal = bool(is_causal)
        self.chunk_size = int(chunk_size)
        self.beta_max = float(beta_max)
        self.use_qk_norm = bool(use_qk_norm)
        self.n_householder = int(n_householder)
        self._model_dir_hint = model_dir_hint

        self.anchor_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.anchor_proj = nn.Linear(d_model, d_model, bias=False)
        self.pre_norm = _FusedRMSNorm(d_model, eps=norm_eps)

        self.qkv_proj = nn.Linear(d_model, (1 + 2 * self.n_householder) * d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, (1 + self.n_householder) * n_heads, bias=True)
        self.o_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self._wy_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_wy_runtime_masks(self, C: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (C, device)
        cached = self._wy_cache.get(key)
        if cached is None:
            tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
            tril_i = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=0)
            eye_c = torch.eye(C, device=device, dtype=torch.float32)
            cached = (tril_s, tril_i, eye_c)
            self._wy_cache[key] = cached
        return cached

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            self.gate_proj.bias[: self.n_heads].fill_(2.0)
            self.gate_proj.bias[self.n_heads :].zero_()

    def effective_chunk_size(self, seq_len_eff: int) -> int:
        if seq_len_eff <= 32 and self.chunk_size > 32:
            return 32
        return self.chunk_size

    def compute_anchor(self, x_anc: torch.Tensor) -> torch.Tensor:
        return self.anchor_proj(self.anchor_norm(x_anc))

    def forward(
        self,
        h: torch.Tensor,
        x_anc: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        precomputed_anc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        H, dh, r = self.n_heads, self.head_dim, self.n_householder
        orig_dtype = h.dtype
        BH = B * H
        N_eff = N * r
        C = self.effective_chunk_size(N_eff)
        tril_s, tril_i, eye_c = self._get_wy_runtime_masks(C, h.device)
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        anc_term = precomputed_anc if precomputed_anc is not None else self.compute_anchor(x_anc)
        h_in = self.pre_norm(h + anc_term)
        qkv = self.qkv_proj(h_in)
        gates = self.gate_proj(h_in)
        tri_ok, tri_fn = _resolve_triton_v24(self._model_dir_hint)
        use_triton = bool(self.is_causal and r == 1 and h.is_cuda and tri_ok and tri_fn is not None)
        use_bf16_dot = qkv.dtype == torch.bfloat16

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            pad_len = (-N_eff) % C
            N_pad = N_eff + pad_len
            nc = N_pad // C

            if r == 1 and self.is_causal:
                if pad_len > 0:
                    qkv_p = F.pad(qkv, (0, 0, 0, pad_len), value=0.0)
                    gates_p = F.pad(gates, (0, 0, 0, pad_len), value=0.0)
                else:
                    qkv_p, gates_p = qkv, gates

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
                    qc, kc, vc = qc * vmc_f, kc * vmc_f, vc * vmc_f
                    log_a = torch.where(vmc, log_a, torch.zeros_like(log_a))
                    bc = torch.where(vmc, bc, torch.zeros_like(bc))

                if use_triton and tri_fn is not None:
                    o_all, _, delta_norm = tri_fn(
                        qc, kc, vc, log_a, bc, vmc=vmc, return_final_state=False, use_triton=True, use_bf16_dot=use_bf16_dot
                    )
                else:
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
                half = H // 2
                if pad_len > 0:
                    qkv_p = F.pad(qkv, (0, 0, 0, pad_len), value=0.0)
                    gates_p = F.pad(gates, (0, 0, 0, pad_len), value=0.0)
                else:
                    qkv_p, gates_p = qkv, gates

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
                    vm_h = vm_tok.unsqueeze(-1).expand(B, N_pad, H)
                    vm_f = vm_h.unsqueeze(-1).to(q_f.dtype)
                    q_f, k_f, v_f = q_f * vm_f, k_f * vm_f, v_f * vm_f
                    log_a = torch.where(vm_h, log_a, torch.zeros_like(log_a))
                    bc = torch.where(vm_h, bc, torch.zeros_like(bc))
                    vm_bi = torch.cat([vm_h[:, :, :half], torch.flip(vm_h[:, :, half:], dims=[1])], dim=2)
                    vmc = vm_bi.view(B, nc, C, H).permute(1, 0, 3, 2).reshape(nc, BH, C)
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
                gates_f = gates.float()
                q_raw, k_raw, v_raw = qkv.split([D, r * D, r * D], dim=-1)
                q_tok = q_raw.float().view(B, N, H, dh).transpose(1, 2)
                k_tok = k_raw.float().view(B, N, r, H, dh).permute(0, 3, 1, 2, 4)
                v_tok = v_raw.float().view(B, N, r, H, dh).permute(0, 3, 1, 2, 4)
                if self.use_qk_norm:
                    q_tok = F.rms_norm(q_tok, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                    k_tok = F.rms_norm(k_tok, (dh,), None, 1e-12 / dh) * inv_sqrt_dh

                alpha_logit = gates_f[..., :H]
                beta_logit = gates_f[..., H:].view(B, N, r, H)
                alpha_0 = torch.sigmoid(alpha_logit).transpose(1, 2).unsqueeze(-1)
                alpha_ones = torch.ones((B, H, N, r - 1), device=h.device, dtype=torch.float32)
                alpha_tok = torch.cat([alpha_0, alpha_ones], dim=-1)
                beta_tok = (self.beta_max * torch.sigmoid(beta_logit)).permute(0, 3, 1, 2)

                q_pad_sub = torch.zeros((B, H, N, r - 1, dh), device=h.device, dtype=torch.float32)
                q_sub = torch.cat([q_pad_sub, q_tok.unsqueeze(3)], dim=3)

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
                    vm_eff: Optional[torch.Tensor] = vm_t.unsqueeze(-1).expand(B, H, N, r).reshape(B, H, N_eff)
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

                o_raw, _, s_raw = _chunkwise_wy_householder_delta(
                    q_sub.reshape(B, H, N_eff, dh),
                    k_tok.reshape(B, H, N_eff, dh),
                    v_tok.reshape(B, H, N_eff, dh),
                    alpha_tok.reshape(B, H, N_eff),
                    beta_tok.reshape(B, H, N_eff),
                    valid_mask=vm_eff,
                    chunk_size=C,
                    tril_strict=tril_s,
                    tril_incl=tril_i,
                    eye_c=eye_c,
                    return_final_state=False,
                )
                o_tok = o_raw.view(B, H, N, r, dh)[:, :, :, r - 1, :]
                s_tok = s_raw.view(B, H, N, r).mean(dim=-1)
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

        return self.resid_drop(self.o_proj(self.o_norm(o_merged))), surprise


class _WorkspaceBlock(nn.Module):
    def __init__(
        self,
        d_w: int,
        n_ws_heads: int,
        d_ff_w: int,
        dropout: float = 0.0,
        attn_dropout: Optional[float] = None,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_w = int(d_w)
        self.n_ws_heads = int(n_ws_heads)
        self.head_dim = self.d_w // self.n_ws_heads
        self.dropout_p = float(dropout if attn_dropout is None else attn_dropout)

        self.norm1 = _FusedRMSNorm(d_w, eps=norm_eps)
        self.qkv_proj = nn.Linear(d_w, 3 * d_w, bias=False)
        self.o_proj = nn.Linear(d_w, d_w, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = _FusedRMSNorm(d_w, eps=norm_eps)
        self.ffn = _SwiGLU(d_w, d_ff_w, dropout=dropout)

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


class _ShiftedMultiWorldGlobalWorkspace(nn.Module):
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
        use_shifted_windows: bool = True,
        use_local_decay: bool = True,
        fixed_ws_block_size: bool = True,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
        attn_dropout: Optional[float] = None,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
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
        self.use_shifted_windows = bool(use_shifted_windows)
        self.use_local_decay = bool(use_local_decay) and (self.is_causal or self.use_bidir_local_attn)
        self.fixed_ws_block_size = bool(fixed_ws_block_size)
        self.dropout_p = float(dropout if attn_dropout is None else attn_dropout)
        self.norm_eps = float(norm_eps)

        self.norm_tok = _FusedRMSNorm(d_model, eps=norm_eps)
        self.norm_ws_read = _FusedRMSNorm(d_w, eps=norm_eps)
        self.read_q = nn.Linear(d_w, d_w, bias=False)
        self.read_kv = nn.Linear(d_model, 2 * d_w, bias=False)
        self.read_o = nn.Linear(d_w, d_w, bias=False)

        if self.use_surprise_routing:
            self.surprise_gamma: Optional[nn.Parameter] = nn.Parameter(torch.full((self.m_slots,), 0.5))
        else:
            self.surprise_gamma = None

        self.ws_block = _WorkspaceBlock(
            d_w=d_w,
            n_ws_heads=n_ws_heads,
            d_ff_w=d_ff_w,
            dropout=dropout,
            attn_dropout=attn_dropout,
            norm_eps=norm_eps,
        )

        self.norm_ws_write = _FusedRMSNorm(d_w, eps=norm_eps)
        self.write_q = nn.Linear(d_model, d_w, bias=False)
        self.write_kv = nn.Linear(d_w, 2 * d_w, bias=False)
        self.write_o = nn.Linear(d_w, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        max_loc = max(self.ws_block_size, self.bidir_local_window)
        self.local_rope = _RotaryEmbedding(self.head_dim, max_seq_len=max_loc, base=rope_base)
        self._mask_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}

        if self.is_causal:
            self.ws_depth_logit: Optional[nn.Parameter] = nn.Parameter(torch.zeros(d_w))
            self.ws_prefix_decay: Optional[nn.Parameter] = nn.Parameter(torch.tensor(2.0))
        else:
            self.ws_depth_logit = None
            self.ws_prefix_decay = None

        if self.use_local_decay:
            self.local_decay_raw = nn.Parameter(_inv_softplus_tensor(_alibi_geometric_slopes(self.n_ws_heads)))
        else:
            self.register_parameter("local_decay_raw", None)

    def _get_local_masks(self, size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (size, device)
        cached = self._mask_cache.get(key)
        if cached is None:
            eye = torch.eye(size, device=device, dtype=torch.bool)
            tril = torch.tril(torch.ones((size, size), device=device, dtype=torch.bool))
            cached = (eye, tril)
            self._mask_cache[key] = cached
        return cached

    def effective_block_size(self, seq_len: int) -> int:
        if self.fixed_ws_block_size:
            return self.ws_block_size
        if seq_len >= 2 and seq_len <= self.ws_block_size:
            return max(1, seq_len // 2)
        return self.ws_block_size

    def _get_local_slopes(self, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if not self.use_local_decay or self.local_decay_raw is None:
            return None
        raw = self.local_decay_raw if torch.is_grad_enabled() else self.local_decay_raw.detach()
        return F.softplus(raw).to(dtype=dtype)

    def _build_read_bias(
        self,
        surprise: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int,
        seq_len: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        bias: Optional[torch.Tensor] = None
        if self.use_surprise_routing and surprise is not None and self.surprise_gamma is not None:
            raw_gamma = self.surprise_gamma if torch.is_grad_enabled() else self.surprise_gamma.detach()
            gamma = raw_gamma.view(1, 1, self.m_slots, 1).to(dtype=dtype)
            s = surprise.to(dtype=dtype).view(batch_size, 1, 1, seq_len)
            bias = gamma * s

        row_has_valid: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=device, dtype=torch.bool)
            if not vm.all():
                row_has_valid = vm.any(dim=-1)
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

    def precompute_causal_constants(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]]:
        if not self.is_causal:
            return None
        assert self.ws_depth_logit is not None and self.ws_prefix_decay is not None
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

    def _forward_causal(
        self,
        h_mid: torch.Tensor,
        W0: torch.Tensor,
        W_pre_prev: torch.Tensor,
        surprise: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        causal_consts: Optional[
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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

        h_norm = self.norm_tok(h_pad)
        q_tok_all = self.write_q(h_norm).view(B, nb, C, Hw, dhw)
        k_tok_all, v_tok_all = self.read_kv(h_norm).chunk(2, dim=-1)
        k_tok_all = k_tok_all.view(B, nb, C, Hw, dhw)
        v_tok_all = v_tok_all.view(B, nb, C, Hw, dhw)

        q_loc = q_tok_all.permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C, dhw)
        k_loc = k_tok_all.permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C, dhw)
        v_loc = v_tok_all.permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C, dhw)

        if causal_consts is None:
            causal_consts = self.precompute_causal_constants(N, device, q_loc.dtype)
        assert causal_consts is not None
        cos, sin, P_causal, init_decay, g_depth = causal_consts
        q_loc_r, k_loc_r = _apply_rotary_pos_emb(q_loc, k_loc, cos, sin)

        slopes = self._get_local_slopes(q_loc_r.dtype)
        local_eye_c, local_tril_c = self._get_local_masks(C, device)
        if slopes is not None:
            idx = torch.arange(C, device=device)
            rel = idx.unsqueeze(1) - idx.unsqueeze(0)
            loc_bias = -slopes.view(1, Hw, 1, 1) * rel.clamp_min(0).to(q_loc_r.dtype).view(1, 1, C, C)
            if has_pad_mask and vm_pad is not None:
                vm_blk = vm_pad.reshape(B * nb, 1, 1, C)
                local_allow = (vm_blk & local_tril_c[None, None, :, :]) | local_eye_c[None, None, :, :]
                loc_bias = loc_bias.expand(B * nb, Hw, C, C).masked_fill(~local_allow, float("-inf"))
            else:
                loc_bias = loc_bias.masked_fill((rel < 0).view(1, 1, C, C), float("-inf"))
            loc_out = F.scaled_dot_product_attention(
                q_loc_r, k_loc_r, v_loc, attn_mask=loc_bias, dropout_p=drop_p, is_causal=False
            )
        elif has_pad_mask and vm_pad is not None:
            vm_blk = vm_pad.reshape(B * nb, 1, 1, C)
            local_allow = (vm_blk & local_tril_c[None, None, :, :]) | local_eye_c[None, None, :, :]
            loc_out = F.scaled_dot_product_attention(
                q_loc_r, k_loc_r, v_loc, attn_mask=local_allow, dropout_p=drop_p, is_causal=False
            )
        else:
            loc_out = F.scaled_dot_product_attention(
                q_loc_r, k_loc_r, v_loc, dropout_p=drop_p, is_causal=True
            )
        loc_out = loc_out.view(B, nb, Hw, C, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Dw)

        w0_safe = W0 if torch.is_grad_enabled() else W0.detach()
        if w0_safe.ndim == 2:
            W_init = _unit_sphere_rms(w0_safe.to(dtype=h_mid.dtype), eps=self.norm_eps).view(1, 1, M, Dw).expand(
                B, 1, M, Dw
            )
        else:
            W_init = _unit_sphere_rms(w0_safe.to(dtype=h_mid.dtype), eps=self.norm_eps).unsqueeze(1)

        if nb > 1:
            m = nb - 1
            W_q_in = W_pre_prev[:, :m].reshape(B * m, M, Dw)
            q_ws = self.read_q(self.norm_ws_read(W_q_in)).view(B * m, M, Hw, dhw).transpose(1, 2)
            k_fold = k_tok_all[:, :m].permute(0, 1, 3, 2, 4).reshape(B * m, Hw, C, dhw)
            v_fold = v_tok_all[:, :m].permute(0, 1, 3, 2, 4).reshape(B * m, Hw, C, dhw)

            s_fold = s_pad.reshape(B, nb, C)[:, :m].reshape(B * m, C) if s_pad is not None else None
            vm_fold = vm_pad.reshape(B, nb, C)[:, :m].reshape(B * m, C) if vm_pad is not None else None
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

            W_tail = _unit_sphere_rms(
                self.ws_block(W_tilde_tail.reshape(B * m, M, Dw)), eps=self.norm_eps
            ).view(B, m, M, Dw)
            W_pre_next = torch.cat([W_init, W_tail], dim=1)
        else:
            W_pre_next = W_init

        k_ws, v_ws = self.write_kv(self.norm_ws_write(W_pre_next)).chunk(2, dim=-1)
        k_ws = k_ws.view(B * nb, M, Hw, dhw).transpose(1, 2)
        v_ws = v_ws.view(B * nb, M, Hw, dhw).transpose(1, 2)
        ws_out = F.scaled_dot_product_attention(q_loc, k_ws, v_ws, dropout_p=drop_p, is_causal=False)
        ws_out = ws_out.view(B, nb, Hw, C, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Dw)

        u_ws = self.resid_drop(self.write_o(ws_out + loc_out))[:, :N, :]
        return u_ws, W_pre_next

    def _forward_bidirectional(
        self,
        h_mid: torch.Tensor,
        W_state: torch.Tensor,
        surprise: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        step_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = h_mid.shape
        M, Hw, dhw, Dw = self.m_slots, self.n_ws_heads, self.head_dim, self.d_w
        drop_p = self.dropout_p if self.training else 0.0
        device = h_mid.device

        h_norm = self.norm_tok(h_mid)
        k_tok_flat, v_tok_flat = self.read_kv(h_norm).chunk(2, dim=-1)
        k_tok = k_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)
        v_tok = v_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)

        q_ws = self.read_q(self.norm_ws_read(W_state)).view(B, M, Hw, dhw).transpose(1, 2)
        attn_bias, row_has_valid = self._build_read_bias(surprise, attention_mask, q_ws.dtype, device, B, N)
        read_out = F.scaled_dot_product_attention(
            q_ws, k_tok, v_tok, attn_mask=attn_bias, dropout_p=drop_p, is_causal=False
        )
        read_out = read_out.transpose(1, 2).contiguous().view(B, M, Dw)
        W_tilde = W_state + self.resid_drop(self.read_o(read_out))

        W_next = _unit_sphere_rms(self.ws_block(W_tilde), eps=self.norm_eps)
        if row_has_valid is not None and not row_has_valid.all():
            W_next = torch.where(row_has_valid[:, None, None], W_next, W_state)

        q_tok_flat = self.write_q(h_norm)
        q_tok = q_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)
        k_ws, v_ws = self.write_kv(self.norm_ws_write(W_next)).chunk(2, dim=-1)
        k_ws = k_ws.view(B, M, Hw, dhw).transpose(1, 2)
        v_ws = v_ws.view(B, M, Hw, dhw).transpose(1, 2)
        ws_out = F.scaled_dot_product_attention(q_tok, k_ws, v_ws, dropout_p=drop_p, is_causal=False)
        ws_out = ws_out.transpose(1, 2).contiguous().view(B, N, Dw)

        if self.use_bidir_local_attn:
            W = self.bidir_local_window
            if N <= W:
                C_loc, shift, pad_right = N, 0, 0
            else:
                C_loc = W
                shift = (W // 2) if (self.use_shifted_windows and (step_idx % 2 == 1)) else 0
                pad_right = (-(N + shift)) % W

            N_tot = shift + N + pad_right
            nb = N_tot // C_loc

            if shift > 0 or pad_right > 0:
                ql = F.pad(q_tok_flat, (0, 0, shift, pad_right), value=0.0)
                kl = F.pad(k_tok_flat, (0, 0, shift, pad_right), value=0.0)
                vl = F.pad(v_tok_flat, (0, 0, shift, pad_right), value=0.0)
            else:
                ql, kl, vl = q_tok_flat, k_tok_flat, v_tok_flat

            ql = ql.view(B, nb, C_loc, Hw, dhw).permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C_loc, dhw)
            kl = kl.view(B, nb, C_loc, Hw, dhw).permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C_loc, dhw)
            vl = vl.view(B, nb, C_loc, Hw, dhw).permute(0, 1, 3, 2, 4).reshape(B * nb, Hw, C_loc, dhw)

            cos, sin = self.local_rope(C_loc, device=device, dtype=ql.dtype)
            ql_r, kl_r = _apply_rotary_pos_emb(ql, kl, cos, sin)

            has_pad = False
            vm_pad: Optional[torch.Tensor] = None
            if attention_mask is not None:
                vm = attention_mask.to(device=device, dtype=torch.bool)
                if not vm.all() or shift > 0 or pad_right > 0:
                    has_pad = True
                    vm_pad = F.pad(vm, (shift, pad_right), value=False) if (shift > 0 or pad_right > 0) else vm
            elif shift > 0 or pad_right > 0:
                has_pad = True
                vm_pad = torch.zeros((B, N_tot), device=device, dtype=torch.bool)
                vm_pad[:, shift : shift + N] = True

            slopes = self._get_local_slopes(ql_r.dtype)
            local_eye_loc, _ = self._get_local_masks(C_loc, device)
            if slopes is not None:
                idx = torch.arange(C_loc, device=device)
                dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs().to(ql_r.dtype)
                loc_bias = -slopes.view(1, Hw, 1, 1) * dist.view(1, 1, C_loc, C_loc)
                if has_pad and vm_pad is not None:
                    vm_blk = vm_pad.view(B * nb, 1, 1, C_loc)
                    local_allow = vm_blk | local_eye_loc[None, None, :, :]
                    loc_bias = loc_bias.expand(B * nb, Hw, C_loc, C_loc).masked_fill(~local_allow, float("-inf"))
                loc_out = F.scaled_dot_product_attention(
                    ql_r, kl_r, vl, attn_mask=loc_bias, dropout_p=drop_p, is_causal=False
                )
            elif has_pad and vm_pad is not None:
                vm_blk = vm_pad.view(B * nb, 1, 1, C_loc).expand(-1, 1, C_loc, -1)
                local_allow = vm_blk | local_eye_loc[None, None, :, :]
                loc_out = F.scaled_dot_product_attention(
                    ql_r, kl_r, vl, attn_mask=local_allow, dropout_p=drop_p, is_causal=False
                )
            else:
                loc_out = F.scaled_dot_product_attention(ql_r, kl_r, vl, dropout_p=drop_p, is_causal=False)

            loc_out = loc_out.view(B, nb, Hw, C_loc, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_tot, Dw)[
                :, shift : shift + N, :
            ]
            combined = ws_out + loc_out
        else:
            combined = ws_out

        return self.resid_drop(self.write_o(combined)), W_next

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
        step_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_causal:
            return self._forward_causal(
                h_mid, W0, W_state, surprise, attention_mask, causal_consts=causal_consts
            )
        return self._forward_bidirectional(h_mid, W_state, surprise, attention_mask, step_idx=step_idx)


class _HybridALiBiDeltaCodaV24(nn.Module):
    """Balanced Hybrid ALiBi-Window + H-DeltaScan Coda (supports odd causal `H`, `dh=64/96/128`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        is_causal: bool = True,
        window_size: Optional[int] = 512,
        use_alibi: bool = True,
        use_dw_conv: bool = True,
        chunk_size: int = 64,
        beta_max: float = 2.0,
        use_qk_norm: bool = True,
        qk_norm_attn: bool = True,
        dropout: float = 0.0,
        attn_dropout: Optional[float] = None,
        norm_eps: float = 1e-6,
        use_coda_branch_norm: bool = True,
        use_spectral_gate_init: bool = True,
        model_dir_hint: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.h_attn = self.n_heads // 2
        self.h_delta = self.n_heads - self.h_attn
        self.d_attn = self.h_attn * self.head_dim
        self.d_delta = self.h_delta * self.head_dim

        self.is_causal = bool(is_causal)
        self.window_size: Optional[int] = int(window_size) if window_size is not None else None
        self.use_alibi = bool(use_alibi)
        self.use_dw_conv = bool(use_dw_conv)
        self.chunk_size = int(chunk_size)
        self.beta_max = float(beta_max)
        self.use_qk_norm = bool(use_qk_norm)
        self.dropout_p = float(dropout if attn_dropout is None else attn_dropout)
        self.use_coda_branch_norm = bool(use_coda_branch_norm)
        self.use_spectral_gate_init = bool(use_spectral_gate_init)
        self._model_dir_hint = model_dir_hint

        if self.use_dw_conv:
            self.conv_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(d_model, eps=norm_eps)
            self.dw_conv: Optional[_CausalSafeDepthwiseConv1d] = _CausalSafeDepthwiseConv1d(
                d_model, kernel_size=3, is_causal=is_causal
            )
        else:
            self.conv_norm = None
            self.dw_conv = None

        self.norm1 = _FusedRMSNorm(d_model, eps=norm_eps)

        self.q_a = nn.Linear(d_model, self.d_attn, bias=False)
        self.k_a = nn.Linear(d_model, self.d_attn, bias=False)
        self.v_a = nn.Linear(d_model, self.d_attn, bias=False)
        if qk_norm_attn:
            self.q_norm_a: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm_a: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm_a = None
            self.k_norm_a = None

        if self.use_alibi:
            if self.is_causal:
                self.slopes_left_raw = nn.Parameter(_inv_softplus_tensor(_hybrid_coda_causal_alibi_init(self.h_attn)))
                self.register_parameter("slopes_right_raw", None)
            else:
                ml, mr = _hybrid_coda_bidir_alibi_init(self.h_attn)
                self.slopes_left_raw = nn.Parameter(_inv_softplus_tensor(ml))
                self.slopes_right_raw = nn.Parameter(_inv_softplus_tensor(mr))
        else:
            self.register_parameter("slopes_left_raw", None)
            self.register_parameter("slopes_right_raw", None)

        if self.use_coda_branch_norm:
            self.attn_o_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.d_attn, eps=norm_eps)
        else:
            self.attn_o_norm = None

        self.delta_qkv_proj = nn.Linear(d_model, 3 * self.d_delta, bias=False)
        self.delta_gate_proj = nn.Linear(d_model, 2 * self.h_delta, bias=True)
        self.delta_o_norm = _FusedRMSNorm(self.d_delta, eps=norm_eps)

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.norm2 = _FusedRMSNorm(d_model, eps=norm_eps)
        self.ffn = _SwiGLU(d_model, d_ff, dropout=dropout)

        self._wy_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_wy_runtime_masks(self, C: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (C, device)
        cached = self._wy_cache.get(key)
        if cached is None:
            tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
            eye_c = torch.eye(C, device=device, dtype=torch.float32)
            cached = (tril_s, eye_c)
            self._wy_cache[key] = cached
        return cached

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            if self.use_spectral_gate_init:
                a_bias, b_bias = _spectral_householder_gate_biases(
                    self.h_delta,
                    is_causal=self.is_causal,
                    device=self.delta_gate_proj.bias.device,
                    dtype=self.delta_gate_proj.bias.dtype,
                )
                self.delta_gate_proj.bias[: self.h_delta].copy_(a_bias)
                self.delta_gate_proj.bias[self.h_delta :].copy_(b_bias)
            else:
                self.delta_gate_proj.bias[: self.h_delta].fill_(2.0)
                self.delta_gate_proj.bias[self.h_delta :].zero_()

    def effective_chunk_size(self, seq_len: int) -> int:
        if seq_len <= 32 and self.chunk_size > 32:
            return 32
        return self.chunk_size

    def _compute_bias_a(self, rel: torch.Tensor, dtype: torch.dtype, causal: bool) -> Optional[torch.Tensor]:
        if not self.use_alibi or self.slopes_left_raw is None:
            return None
        sl_raw = self.slopes_left_raw if torch.is_grad_enabled() else self.slopes_left_raw.detach()
        ml = F.softplus(sl_raw).to(dtype=dtype).view(1, self.h_attn, 1, 1)
        rel_l = rel.clamp_min(0).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
        if causal or self.slopes_right_raw is None:
            return -ml * rel_l
        sr_raw = self.slopes_right_raw if torch.is_grad_enabled() else self.slopes_right_raw.detach()
        mr = F.softplus(sr_raw).to(dtype=dtype).view(1, self.h_attn, 1, 1)
        rel_r = (-rel).clamp_min(0).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
        return -ml * rel_l - mr * rel_r

    def _forward_branch_a(
        self, x_in: torch.Tensor, causal: bool, vm: Optional[torch.Tensor]
    ) -> torch.Tensor:
        B, N, _ = x_in.shape
        Ha, dh, Da = self.h_attn, self.head_dim, self.d_attn
        device, dtype = x_in.device, x_in.dtype
        drop_p = self.dropout_p if self.training else 0.0

        q = self.q_a(x_in).view(B, N, Ha, dh).transpose(1, 2)
        k = self.k_a(x_in).view(B, N, Ha, dh).transpose(1, 2)
        v = self.v_a(x_in).view(B, N, Ha, dh).transpose(1, 2)

        if self.q_norm_a is not None and self.k_norm_a is not None:
            q = self.q_norm_a(q)
            k = self.k_norm_a(k)

        W = self.window_size
        if W is None or N <= W:
            idx = torch.arange(N, device=device)
            rel = idx.unsqueeze(1) - idx.unsqueeze(0)
            bias = self._compute_bias_a(rel, q.dtype, causal)
            if bias is not None:
                if causal:
                    bias = bias.masked_fill((rel < 0).view(1, 1, N, N), float("-inf"))
                if vm is not None:
                    eye = (rel == 0).view(1, 1, N, N)
                    allow = vm.view(B, 1, 1, N) | eye
                    if causal:
                        allow = (vm.view(B, 1, 1, N) & (rel >= 0).view(1, 1, N, N)) | eye
                    bias = bias.expand(B, Ha, N, N).masked_fill(~allow, float("-inf"))
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=drop_p, is_causal=False)
            elif vm is not None:
                eye = (rel == 0).view(1, 1, N, N)
                allow = vm.view(B, 1, 1, N)
                if causal:
                    allow = allow & (rel >= 0).view(1, 1, N, N)
                allow = allow | eye
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow, dropout_p=drop_p, is_causal=False)
            else:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=causal)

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

            if vm is not None:
                vmp = F.pad(vm, (0, pad_r), value=False) if pad_r > 0 else vm
            else:
                vmp = torch.ones((B, N_pad), device=device, dtype=torch.bool)
                if pad_r > 0:
                    vmp[:, N:] = False

            q_blk = qp.view(B, Ha, nb, W, dh).transpose(1, 2).reshape(B * nb, Ha, W, dh)

            if causal:
                k_win = F.pad(kp, (0, 0, W, 0), value=0.0).unfold(2, 2 * W, W).permute(0, 2, 1, 4, 3).reshape(
                    B * nb, Ha, 2 * W, dh
                )
                v_win = F.pad(vp, (0, 0, W, 0), value=0.0).unfold(2, 2 * W, W).permute(0, 2, 1, 4, 3).reshape(
                    B * nb, Ha, 2 * W, dh
                )
                vm_win = F.pad(vmp, (W, 0), value=False).unfold(1, 2 * W, W).reshape(B * nb, 1, 1, 2 * W)
                rel = (torch.arange(W, device=device).unsqueeze(1) + W) - torch.arange(2 * W, device=device).unsqueeze(0)
                in_win = (rel >= 0) & (rel < W)
                eye = rel == 0
                allow = (in_win.view(1, 1, W, 2 * W) & vm_win) | eye.view(1, 1, W, 2 * W)
                bias = self._compute_bias_a(rel, q.dtype, causal=True)
                attn_mask = (
                    bias.expand(B * nb, Ha, W, 2 * W).masked_fill(~allow, float("-inf"))
                    if bias is not None
                    else allow
                )
            else:
                k_win = F.pad(kp, (0, 0, W, W), value=0.0).unfold(2, 3 * W, W).permute(0, 2, 1, 4, 3).reshape(
                    B * nb, Ha, 3 * W, dh
                )
                v_win = F.pad(vp, (0, 0, W, W), value=0.0).unfold(2, 3 * W, W).permute(0, 2, 1, 4, 3).reshape(
                    B * nb, Ha, 3 * W, dh
                )
                vm_win = F.pad(vmp, (W, W), value=False).unfold(1, 3 * W, W).reshape(B * nb, 1, 1, 3 * W)
                rel = (torch.arange(W, device=device).unsqueeze(1) + W) - torch.arange(3 * W, device=device).unsqueeze(0)
                in_win = rel.abs() < W
                eye = rel == 0
                allow = (in_win.view(1, 1, W, 3 * W) & vm_win) | eye.view(1, 1, W, 3 * W)
                bias = self._compute_bias_a(rel, q.dtype, causal=False)
                attn_mask = (
                    bias.expand(B * nb, Ha, W, 3 * W).masked_fill(~allow, float("-inf"))
                    if bias is not None
                    else allow
                )

            out_blk = F.scaled_dot_product_attention(q_blk, k_win, v_win, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
            out = out_blk.view(B, nb, Ha, W, dh).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Da)[:, :N, :]
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(dtype)

        if self.attn_o_norm is not None:
            out = self.attn_o_norm(out)
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(out.dtype)
        return out

    def _forward_branch_b(
        self, x_in: torch.Tensor, causal: bool, vm: Optional[torch.Tensor]
    ) -> torch.Tensor:
        B, N, _ = x_in.shape
        Hb, dh, Db = self.h_delta, self.head_dim, self.d_delta
        BH = B * Hb
        orig_dtype = x_in.dtype
        C = self.effective_chunk_size(N)
        tril_s, eye_c = self._get_wy_runtime_masks(C, x_in.device)
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        qkv = self.delta_qkv_proj(x_in)
        gates = self.delta_gate_proj(x_in)
        tri_ok, tri_fn = _resolve_triton_v24(self._model_dir_hint)
        use_triton = bool(causal and x_in.is_cuda and tri_ok and tri_fn is not None)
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

            if causal:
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
                    qc, kc, vc = qc * vmc_f, kc * vmc_f, vc * vmc_f
                    log_a = torch.where(vmc, log_a, torch.zeros_like(log_a))
                    bc = torch.where(vmc, bc, torch.zeros_like(bc))

                if use_triton and tri_fn is not None:
                    o_all, _, _ = tri_fn(
                        qc, kc, vc, log_a, bc, vmc=vmc, return_final_state=False, use_triton=True, use_bf16_dot=use_bf16_dot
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
            else:
                half = Hb // 2
                q_f, k_f, v_f = qkv_p.float().view(B, N_pad, 3, Hb, dh).unbind(2)
                a_logit, b_logit = gates_p.float().view(B, N_pad, 2, Hb).unbind(2)
                if self.use_qk_norm:
                    q_f = F.rms_norm(q_f, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                    k_f = F.rms_norm(k_f, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                log_a = F.logsigmoid(a_logit)
                bc = self.beta_max * torch.sigmoid(b_logit)

                vm_tok: Optional[torch.Tensor] = None
                if vm is not None:
                    vm_tok = F.pad(vm, (0, pad_len), value=False) if pad_len > 0 else vm
                elif pad_len > 0:
                    vm_tok = torch.ones((B, N_pad), device=x_in.device, dtype=torch.bool)
                    vm_tok[:, N:] = False

                if vm_tok is not None:
                    vm_h = vm_tok.unsqueeze(-1).expand(B, N_pad, Hb)
                    vm_f = vm_h.unsqueeze(-1).to(q_f.dtype)
                    q_f, k_f, v_f = q_f * vm_f, k_f * vm_f, v_f * vm_f
                    log_a = torch.where(vm_h, log_a, torch.zeros_like(log_a))
                    bc = torch.where(vm_h, bc, torch.zeros_like(bc))
                    vm_bi = torch.cat([vm_h[:, :, :half], torch.flip(vm_h[:, :, half:], dims=[1])], dim=2)
                    vmc = vm_bi.view(B, nc, C, Hb).permute(1, 0, 3, 2).reshape(nc, BH, C)
                else:
                    vmc = None

                q_bi = torch.cat([q_f[:, :, :half], torch.flip(q_f[:, :, half:], dims=[1])], dim=2)
                k_bi = torch.cat([k_f[:, :, :half], torch.flip(k_f[:, :, half:], dims=[1])], dim=2)
                v_bi = torch.cat([v_f[:, :, :half], torch.flip(v_f[:, :, half:], dims=[1])], dim=2)
                la_bi = torch.cat([log_a[:, :, :half], torch.flip(log_a[:, :, half:], dims=[1])], dim=2)
                bc_bi = torch.cat([bc[:, :, :half], torch.flip(bc[:, :, half:], dims=[1])], dim=2)

                qc = q_bi.view(B, nc, C, Hb, dh).permute(1, 0, 3, 2, 4).reshape(nc, BH, C, dh)
                kc = k_bi.view(B, nc, C, Hb, dh).permute(1, 0, 3, 2, 4).reshape(nc, BH, C, dh)
                vc = v_bi.view(B, nc, C, Hb, dh).permute(1, 0, 3, 2, 4).reshape(nc, BH, C, dh)
                la_c = la_bi.view(B, nc, C, Hb).permute(1, 0, 3, 2).reshape(nc, BH, C)
                bc_c = bc_bi.view(B, nc, C, Hb).permute(1, 0, 3, 2).reshape(nc, BH, C)

                o_all, _, _ = _chunkwise_wy_core_from_chunks(
                    qc, kc, vc, la_c, bc_c, vmc, tril_s, eye_c, return_final_state=False
                )
                o_bi_tok = o_all.view(nc, B, Hb, C, dh).permute(1, 0, 3, 2, 4).reshape(B, N_pad, Hb, dh)
                o_unflip = torch.cat(
                    [o_bi_tok[:, :, :half], torch.flip(o_bi_tok[:, :, half:], dims=[1])], dim=2
                )[:, :N, :, :]
                out_b = o_unflip.reshape(B, N, Db).to(orig_dtype)

        return self.delta_o_norm(out_b)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        causal = self.is_causal if is_causal is None else bool(is_causal)
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm

        if self.use_dw_conv and self.dw_conv is not None and self.conv_norm is not None:
            x = x + self.dw_conv(self.conv_norm(x), valid_mask=vm_clean)

        x_in = self.norm1(x)
        out_a = self._forward_branch_a(x_in, causal=causal, vm=vm_clean)
        out_b = self._forward_branch_b(x_in, causal=causal, vm=vm_clean)

        merged = torch.cat([out_a, out_b], dim=-1)
        x = x + self.resid_drop(self.o_proj(merged))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)
        return x


class _LinearDeltaCoda(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        is_causal: bool = True,
        chunk_size: int = 64,
        beta_max: float = 2.0,
        use_qk_norm: bool = True,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        use_spectral_gate_init: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.is_causal = bool(is_causal)
        self.chunk_size = int(chunk_size)
        self.beta_max = float(beta_max)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_spectral_gate_init = bool(use_spectral_gate_init)

        self.conv_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.dw_conv = _CausalSafeDepthwiseConv1d(d_model, kernel_size=3, is_causal=is_causal)
        self.delta_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        self.o_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ffn_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.ffn = _SwiGLU(d_model, d_ff, dropout=dropout)

        self._wy_cache: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_wy_runtime_masks(self, C: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (C, device)
        cached = self._wy_cache.get(key)
        if cached is None:
            tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
            eye_c = torch.eye(C, device=device, dtype=torch.float32)
            cached = (tril_s, eye_c)
            self._wy_cache[key] = cached
        return cached

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            if self.use_spectral_gate_init:
                a_bias, b_bias = _spectral_householder_gate_biases(
                    self.n_heads,
                    is_causal=self.is_causal,
                    device=self.gate_proj.bias.device,
                    dtype=self.gate_proj.bias.dtype,
                )
                self.gate_proj.bias[: self.n_heads].copy_(a_bias)
                self.gate_proj.bias[self.n_heads :].copy_(b_bias)
            else:
                self.gate_proj.bias[: self.n_heads].fill_(2.0)
                self.gate_proj.bias[self.n_heads :].zero_()

    def effective_chunk_size(self, seq_len: int) -> int:
        if seq_len <= 32 and self.chunk_size > 32:
            return 32
        return self.chunk_size

    def forward(
        self,
        h: torch.Tensor,
        is_causal: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, D = h.shape
        H, dh = self.n_heads, self.head_dim
        BH = B * H
        orig_dtype = h.dtype
        C = self.effective_chunk_size(N)
        tril_s, eye_c = self._get_wy_runtime_masks(C, h.device)
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm_raw = attention_mask.to(device=h.device, dtype=torch.bool)
            if not vm_raw.all():
                vm_clean = vm_raw

        h = h + self.dw_conv(self.conv_norm(h), valid_mask=vm_clean)
        x_in = self.delta_norm(h)
        qkv = self.qkv_proj(x_in)
        gates = self.gate_proj(x_in)

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            pad_len = (-N) % C
            N_pad = N + pad_len
            nc = N_pad // C
            if pad_len > 0:
                qkv_p = F.pad(qkv, (0, 0, 0, pad_len), value=0.0)
                gates_p = F.pad(gates, (0, 0, 0, pad_len), value=0.0)
            else:
                qkv_p, gates_p = qkv, gates

            if self.is_causal:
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
                if vm_clean is not None:
                    vm_p = F.pad(vm_clean, (0, pad_len), value=False) if pad_len > 0 else vm_clean
                    vmc = (
                        vm_p.view(B, nc, C)
                        .unsqueeze(2)
                        .expand(B, nc, H, C)
                        .permute(1, 0, 2, 3)
                        .reshape(nc, BH, C)
                    )
                elif pad_len > 0:
                    vm_p = torch.ones((B, N_pad), device=h.device, dtype=torch.bool)
                    vm_p[:, N:] = False
                    vmc = (
                        vm_p.view(B, nc, C)
                        .unsqueeze(2)
                        .expand(B, nc, H, C)
                        .permute(1, 0, 2, 3)
                        .reshape(nc, BH, C)
                    )
                if vmc is not None:
                    vmc_f = vmc.unsqueeze(-1).to(qc.dtype)
                    qc, kc, vc = qc * vmc_f, kc * vmc_f, vc * vmc_f
                    log_a = torch.where(vmc, log_a, torch.zeros_like(log_a))
                    bc = torch.where(vmc, bc, torch.zeros_like(bc))
                o_all, _, _ = _chunkwise_wy_core_from_chunks(
                    qc, kc, vc, log_a, bc, vmc, tril_s, eye_c, return_final_state=False
                )
                o_merged = (
                    o_all.view(nc, B, H, C, dh)
                    .permute(1, 0, 3, 2, 4)
                    .reshape(B, N_pad, D)[:, :N, :]
                    .to(orig_dtype)
                )
            else:
                half = H // 2
                q_f, k_f, v_f = qkv_p.float().view(B, N_pad, 3, H, dh).unbind(2)
                a_logit, b_logit = gates_p.float().view(B, N_pad, 2, H).unbind(2)
                if self.use_qk_norm:
                    q_f = F.rms_norm(q_f, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                    k_f = F.rms_norm(k_f, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                log_a = F.logsigmoid(a_logit)
                bc = self.beta_max * torch.sigmoid(b_logit)
                vm_tok = F.pad(vm_clean, (0, pad_len), value=False) if (vm_clean is not None and pad_len > 0) else vm_clean
                if vm_tok is None and pad_len > 0:
                    vm_tok = torch.ones((B, N_pad), device=h.device, dtype=torch.bool)
                    vm_tok[:, N:] = False
                if vm_tok is not None:
                    vm_h = vm_tok.unsqueeze(-1).expand(B, N_pad, H)
                    vm_f = vm_h.unsqueeze(-1).to(q_f.dtype)
                    q_f, k_f, v_f = q_f * vm_f, k_f * vm_f, v_f * vm_f
                    log_a = torch.where(vm_h, log_a, torch.zeros_like(log_a))
                    bc = torch.where(vm_h, bc, torch.zeros_like(bc))
                    vm_bi = torch.cat([vm_h[:, :, :half], torch.flip(vm_h[:, :, half:], dims=[1])], dim=2)
                    vmc = vm_bi.view(B, nc, C, H).permute(1, 0, 3, 2).reshape(nc, BH, C)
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
                o_all, _, _ = _chunkwise_wy_core_from_chunks(
                    qc, kc, vc, la_c, bc_c, vmc, tril_s, eye_c, return_final_state=False
                )
                o_bi_tok = o_all.view(nc, B, H, C, dh).permute(1, 0, 3, 2, 4).reshape(B, N_pad, H, dh)
                o_unflip = torch.cat(
                    [o_bi_tok[:, :, :half], torch.flip(o_bi_tok[:, :, half:], dims=[1])], dim=2
                )[:, :N, :, :]
                o_merged = o_unflip.reshape(B, N, D).to(orig_dtype)

        h = h + self.resid_drop(self.o_proj(self.o_norm(o_merged)))
        h = h + self.ffn(self.ffn_norm(h))
        if vm_clean is not None:
            h = h * vm_clean.unsqueeze(-1).to(orig_dtype)
        return h


# ---------------------------------------------------------------------------
# Standalone HyperDelta-RT v2.4 Backbone (1:1 state_dict match sans lm_head)
# ---------------------------------------------------------------------------


class StandaloneHyperDeltaV24(nn.Module):
    """Self-contained HyperDelta-RT v2.4 backbone with exact 1:1 weight names & math."""

    def __init__(self, config: HyperDeltaV24HFConfig) -> None:
        super().__init__()
        self.config = config
        ex = dict(config.extra or {})
        model_dir_hint = getattr(config, "_name_or_path", None)

        d = int(config.d_model)
        H = int(config.n_heads)
        d_ff = int(config.resolved_d_ff())
        self.norm_eps = float(config.norm_eps)
        emb_dropout = float(getattr(config, "emb_dropout", ex.get("emb_dropout", config.dropout)))
        attn_dropout = float(getattr(config, "attn_dropout", ex.get("attn_dropout", config.dropout)))

        self.use_spectral_gate_init = bool(ex.get("use_spectral_gate_init", True))
        self.use_coda_branch_norm = bool(ex.get("use_coda_branch_norm", True))
        self.use_lyapunov_brake = bool(ex.get("use_lyapunov_brake", True))
        self.lyapunov_eps = float(ex.get("lyapunov_eps", 0.15))
        self.lyapunov_power = int(ex.get("lyapunov_power", 2))
        self.fixed_ws_block_size = bool(ex.get("fixed_ws_block_size", True))

        raw_hw = ex.get("grid_2d_hw", None)
        self.grid_2d_hw: Optional[Tuple[int, int]] = (
            (int(raw_hw[0]), int(raw_hw[1])) if raw_hw is not None else None
        )

        nw_override = ex.get("num_worlds", None)
        if nw_override is not None:
            nw_i = max(1, int(nw_override))
            self.k_train = nw_i
            self.k_eval = nw_i
        else:
            self.k_train = max(1, int(ex.get("k_train", 1)))
            self.k_eval = max(1, int(ex.get("k_eval", self.k_train)))

        self.has_branch_gen = max(self.k_train, self.k_eval) > 1
        self.max_branch_pool = max(15, int(ex.get("max_branch_pool", 15)))
        self.sigma_min = float(ex.get("sigma_min", 0.40))
        self.sigma_init = float(ex.get("sigma_init", 0.80))
        if self.sigma_init <= self.sigma_min:
            self.sigma_init = self.sigma_min + 0.10

        bw = ex.get("bookend_window", 512)
        self.bookend_window: Optional[int] = int(bw) if bw is not None else None
        self.use_bookend_alibi = bool(ex.get("use_bookend_alibi", True))
        self.use_coda_dw_conv = bool(ex.get("use_coda_dw_conv", True))
        self.coda_mode = str(ex.get("coda_mode", "hybrid_alibi_delta"))
        self.use_local_decay = bool(ex.get("use_local_decay", True))
        self.use_shifted_windows = bool(ex.get("use_shifted_windows", True))

        lsc = ex.get("logit_softcap", 20.0)
        self.logit_softcap: Optional[float] = float(lsc) if lsc is not None else None
        self.use_traj_jsd = bool(ex.get("use_traj_jsd", True))
        self.traj_alpha = float(ex.get("traj_alpha", 0.75))
        self.traj_min_T = max(4, int(ex.get("traj_min_T", 24)))

        self.t_ent = float(ex.get("t_ent", 2.5))
        self.tau_w_train = float(ex.get("tau_w_train", 0.25))
        default_tau_eval = 0.25 if config.is_causal else 0.04
        self.tau_w_eval = float(ex.get("tau_w_eval", default_tau_eval))
        self.selection_mode = str(ex.get("selection_mode", "entropy_log_mix"))
        self.stream_vocab_threshold = int(ex.get("stream_vocab_threshold", 512))
        self.stream_tok_chunk = max(16, int(ex.get("stream_tok_chunk", 64)))

        default_ws_heads = H
        default_d_w = int(round((0.75 * d) / default_ws_heads)) * default_ws_heads
        default_m_slots = 16 if d <= 384 else 24

        self.m_slots = int(ex.get("m_slots", default_m_slots))
        self.n_ws_heads = int(ex.get("n_ws_heads", default_ws_heads))
        self.d_w = int(ex.get("d_w", default_d_w))
        self.d_ff_w = int(ex.get("d_ff_w", 2 * self.d_w))
        self.chunk_size = int(ex.get("chunk_size", 64))
        default_ws_blk = 32 if config.max_seq_len > 64 else 8
        self.ws_block_size = int(ex.get("ws_block_size", default_ws_blk))
        self.bidir_local_window = int(ex.get("bidir_local_window", 64))
        self.n_householder = int(ex.get("n_householder", 1))

        self.beta_max = float(ex.get("beta_max", 2.0))
        self.use_workspace = bool(ex.get("use_workspace", True))
        self.use_surprise_routing = bool(ex.get("use_surprise_routing", True))
        self.use_delta_scan = bool(ex.get("use_delta_scan", True))
        self.use_qk_norm = bool(ex.get("use_qk_norm", True))
        self.use_bidir_local_attn = bool(ex.get("use_bidir_local_attn", True))

        self.randomize_depth = bool(config.hf_randomize_depth)
        self.depth_sigma = float(ex.get("depth_sigma", 0.35))
        self.min_train_steps = max(1, int(ex.get("min_train_steps", 2)))
        max_ts = ex.get("max_train_steps", None)
        self.max_train_steps = int(max_ts) if max_ts is not None else max(4, 2 * int(config.num_steps))
        self.gradient_checkpointing = bool(ex.get("gradient_checkpointing", True))
        self.qk_norm_prelude_coda = bool(ex.get("qk_norm_prelude_coda", True))
        self.compensate_ablation_params = bool(ex.get("compensate_ablation_params", True))

        # 1. Embeddings & Prelude
        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(emb_dropout) if emb_dropout > 0.0 else nn.Identity()
        self.prelude = _RoPEFreeALiBiBookend(
            d_model=d,
            n_heads=H,
            d_ff=d_ff,
            is_causal=config.is_causal,
            window_size=self.bookend_window,
            use_alibi=self.use_bookend_alibi,
            use_dw_conv=False,
            qk_norm=self.qk_norm_prelude_coda,
            dropout=config.dropout,
            attn_dropout=attn_dropout,
            norm_eps=config.norm_eps,
        )
        self.prelude_norm = _RMSNorm(d, eps=config.norm_eps)

        if self.use_workspace:
            self.W0 = nn.Parameter(torch.empty(self.m_slots, self.d_w))
        else:
            self.register_parameter("W0", None)

        branch_params = 0
        if self.has_branch_gen:
            r_h = max(16, d // 4)
            self.branch_h_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(d, eps=config.norm_eps)
            self.branch_h_1: Optional[nn.Linear] = nn.Linear(d, r_h, bias=False)
            self.branch_h_2: Optional[nn.Linear] = nn.Linear(r_h, d, bias=False)
            self.sigma_h_raw = nn.Parameter(torch.tensor(_inv_softplus(self.sigma_init - self.sigma_min)))
            branch_params += 2 * d * r_h + d + 1

            if self.use_workspace:
                r_w = max(16, self.d_w // 4)
                self.branch_w_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(self.d_w, eps=config.norm_eps)
                self.branch_w_1: Optional[nn.Linear] = nn.Linear(self.d_w, r_w, bias=False)
                self.branch_w_2: Optional[nn.Linear] = nn.Linear(r_w, self.d_w, bias=False)
                self.sigma_w_raw = nn.Parameter(torch.tensor(_inv_softplus(self.sigma_init - self.sigma_min)))
                branch_params += 2 * self.d_w * r_w + self.d_w + 1
            else:
                self.branch_w_norm = None
                self.branch_w_1 = None
                self.branch_w_2 = None
                self.register_parameter("sigma_w_raw", None)

            self._angle_pool_cache: Dict[Tuple[bool, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}
        else:
            self.branch_h_norm = None
            self.branch_h_1 = None
            self.branch_h_2 = None
            self.register_parameter("sigma_h_raw", None)
            self.branch_w_norm = None
            self.branch_w_1 = None
            self.branch_w_2 = None
            self.register_parameter("sigma_w_raw", None)
            self._angle_pool_cache = {}

        # 2. Core Channel 1 — H-DeltaScan
        if self.use_delta_scan:
            self.h_delta_scan: Optional[_HouseholderDeltaScan] = _HouseholderDeltaScan(
                d_model=d,
                n_heads=H,
                is_causal=config.is_causal,
                chunk_size=self.chunk_size,
                beta_max=self.beta_max,
                use_qk_norm=self.use_qk_norm,
                n_householder=self.n_householder,
                dropout=config.dropout,
                norm_eps=config.norm_eps,
                model_dir_hint=model_dir_hint,
            )
            self.fallback_anchor_norm: Optional[_FusedRMSNorm] = None
            self.fallback_anchor_proj: Optional[nn.Linear] = None
        else:
            self.h_delta_scan = None
            self.fallback_anchor_norm = _FusedRMSNorm(d, eps=config.norm_eps)
            self.fallback_anchor_proj = nn.Linear(d, d, bias=False)

        # 3. Core Channel 2 — Global Workspace
        if self.use_workspace:
            self.workspace: Optional[_ShiftedMultiWorldGlobalWorkspace] = _ShiftedMultiWorldGlobalWorkspace(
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
                use_shifted_windows=self.use_shifted_windows,
                use_local_decay=self.use_local_decay,
                fixed_ws_block_size=self.fixed_ws_block_size,
                rope_base=config.rope_base,
                dropout=config.dropout,
                attn_dropout=attn_dropout,
                norm_eps=config.norm_eps,
            )
        else:
            self.workspace = None

        core_d_ff = d_ff
        if self.compensate_ablation_params:
            delta_params = -branch_params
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
                delta_params -= 2 * (self.n_householder - 1) * d * d
            if delta_params != 0:
                adjust_ff = int(round(delta_params / float(3 * d) / 64.0)) * 64
                core_d_ff = max(128, d_ff + adjust_ff)
        self.core_d_ff = int(core_d_ff)

        # 4. Surprise-Gated Spherical Token Fusion
        self.fusion_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        self.token_ffn = _SwiGLU(d, self.core_d_ff, dropout=config.dropout)
        self.gate_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        gate_in_dim = d + (1 if self.use_delta_scan else 0)
        self.surprise_gate = nn.Linear(gate_in_dim, d, bias=True)

        # 5. Balanced Hybrid ALiBi-Delta Coda v2.4 + final_norm
        if self.coda_mode == "hybrid_alibi_delta":
            self.coda: nn.Module = _HybridALiBiDeltaCodaV24(
                d_model=d,
                n_heads=H,
                d_ff=d_ff,
                is_causal=config.is_causal,
                window_size=self.bookend_window,
                use_alibi=self.use_bookend_alibi,
                use_dw_conv=self.use_coda_dw_conv,
                chunk_size=self.chunk_size,
                beta_max=self.beta_max,
                use_qk_norm=self.use_qk_norm,
                qk_norm_attn=self.qk_norm_prelude_coda,
                dropout=config.dropout,
                attn_dropout=attn_dropout,
                norm_eps=config.norm_eps,
                use_coda_branch_norm=self.use_coda_branch_norm,
                use_spectral_gate_init=self.use_spectral_gate_init,
                model_dir_hint=model_dir_hint,
            )
        elif self.coda_mode == "alibi_window":
            self.coda = _RoPEFreeALiBiBookend(
                d_model=d,
                n_heads=H,
                d_ff=d_ff,
                is_causal=config.is_causal,
                window_size=self.bookend_window,
                use_alibi=self.use_bookend_alibi,
                use_dw_conv=self.use_coda_dw_conv,
                qk_norm=self.qk_norm_prelude_coda,
                dropout=config.dropout,
                attn_dropout=attn_dropout,
                norm_eps=config.norm_eps,
            )
        elif self.coda_mode == "linear_delta":
            self.coda = _LinearDeltaCoda(
                d_model=d,
                n_heads=H,
                d_ff=d_ff,
                is_causal=config.is_causal,
                chunk_size=self.chunk_size,
                beta_max=self.beta_max,
                use_qk_norm=self.use_qk_norm,
                dropout=config.dropout,
                norm_eps=config.norm_eps,
                use_spectral_gate_init=self.use_spectral_gate_init,
            )
        else:
            raise ValueError(f"Unsupported coda_mode='{self.coda_mode}' in StandaloneHyperDeltaV24")

        self.final_norm = _RMSNorm(d, eps=config.norm_eps)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.tok_emb.weight.is_meta:
            return
        _init_transformer_weights(self, std=0.02, residual_scale=4)
        res_std = 0.02 / math.sqrt(2.0 * 4.0)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear) and (
                name.endswith("read_o") or name.endswith("write_o") or name.endswith("o_proj")
            ):
                nn.init.normal_(mod.weight, mean=0.0, std=res_std)
        if self.W0 is not None:
            nn.init.normal_(self.W0, mean=0.0, std=0.5)
        if self.h_delta_scan is not None:
            if self.use_spectral_gate_init:
                with torch.no_grad():
                    bias = self.h_delta_scan.gate_proj.bias
                    a_bias, b_bias = _spectral_householder_gate_biases(
                        self.h_delta_scan.n_heads,
                        is_causal=self.config.is_causal,
                        device=bias.device,
                        dtype=bias.dtype,
                    )
                    bias[: self.h_delta_scan.n_heads].copy_(a_bias)
                    bias[self.h_delta_scan.n_heads :].copy_(b_bias.repeat(self.h_delta_scan.n_householder))
            else:
                self.h_delta_scan.reset_gate_biases()
        if isinstance(self.coda, _HybridALiBiDeltaCodaV24):
            self.coda.reset_gate_biases()
            if self.coda.dw_conv is not None:
                nn.init.normal_(self.coda.dw_conv.conv.weight, mean=0.0, std=0.02)
                if self.coda.dw_conv.conv.bias is not None:
                    nn.init.zeros_(self.coda.dw_conv.conv.bias)
        elif isinstance(self.coda, _RoPEFreeALiBiBookend) and self.coda.dw_conv is not None:
            nn.init.normal_(self.coda.dw_conv.conv.weight, mean=0.0, std=0.02)
            if self.coda.dw_conv.conv.bias is not None:
                nn.init.zeros_(self.coda.dw_conv.conv.bias)
        elif isinstance(self.coda, _LinearDeltaCoda):
            self.coda.reset_gate_biases()
            nn.init.normal_(self.coda.dw_conv.conv.weight, mean=0.0, std=0.02)
            if self.coda.dw_conv.conv.bias is not None:
                nn.init.zeros_(self.coda.dw_conv.conv.bias)
        if self.surprise_gate.bias is not None:
            nn.init.constant_(self.surprise_gate.bias, 0.5)
        if self.branch_h_1 is not None and self.branch_h_2 is not None:
            nn.init.normal_(self.branch_h_1.weight, mean=0.0, std=1.0 / math.sqrt(self.config.d_model))
            nn.init.normal_(self.branch_h_2.weight, mean=0.0, std=1.0 / math.sqrt(self.branch_h_2.in_features))
        if self.branch_w_1 is not None and self.branch_w_2 is not None:
            nn.init.normal_(self.branch_w_1.weight, mean=0.0, std=1.0 / math.sqrt(self.d_w))
            nn.init.normal_(self.branch_w_2.weight, mean=0.0, std=1.0 / math.sqrt(self.branch_w_2.in_features))

    def apply_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        if self.logit_softcap is not None and self.logit_softcap > 0.0:
            c = self.logit_softcap
            return c * torch.tanh(logits / c)
        return logits

    def _resolve_steps(self, num_steps: Optional[int]) -> int:
        if num_steps is not None:
            T = int(num_steps)
        elif self.training and self.randomize_depth:
            mean_r = max(1.0, float(self.config.num_steps))
            sigma = self.depth_sigma
            mu = math.log(mean_r) - 0.5 * (sigma ** 2)
            z = torch.randn((), device="cpu").item()
            rate = math.exp(mu + sigma * z)
            k = int(torch.poisson(torch.tensor(max(0.1, rate), dtype=torch.float32)).item()) + 1
            T = max(self.min_train_steps, min(self.max_train_steps, k))
        else:
            env_t = os.environ.get("LRT_EVAL_T", "").strip()
            if env_t:
                T = int(env_t)
            else:
                T = int(getattr(self.config, "default_num_steps", self.config.eval_num_steps))
        if T < 1:
            raise ValueError(f"num_steps must be >= 1, got {T}")
        return T

    def _resolve_worlds(self, num_worlds: Optional[int]) -> int:
        if num_worlds is not None:
            K = max(1, int(num_worlds))
        else:
            env_k = os.environ.get("LRT_EVAL_K", "").strip()
            K = max(1, int(env_k)) if env_k else max(1, int(self.config.eval_k))
        if K > 1 and not self.has_branch_gen:
            return 1
        return K

    @staticmethod
    def _detect_left_pad(
        is_causal: bool, attention_mask: Optional[torch.Tensor]
    ) -> Tuple[bool, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if (not is_causal) or (attention_mask is None):
            return False, None, None
        vm = attention_mask.to(dtype=torch.bool)
        if vm.numel() == 0:
            return False, None, None
        has_valid = vm.any(dim=1)
        needs_shift = bool((has_valid & (~vm[:, 0])).any().item())
        if not needs_shift:
            return False, None, None
        lead_pad = torch.where(
            has_valid,
            vm.to(dtype=torch.int64).argmax(dim=1),
            torch.zeros(vm.size(0), dtype=torch.int64, device=vm.device),
        )
        return True, vm, lead_pad

    def _shift_left_pad_ids(
        self, input_ids: torch.Tensor, vm: torch.Tensor, lead_pad: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, N = input_ids.shape
        pos = torch.arange(N, dtype=torch.int64, device=input_ids.device).unsqueeze(0)
        src_pos = pos + lead_pad.unsqueeze(1)
        in_range = src_pos < N
        src_clamped = src_pos.clamp(max=N - 1)
        pad_id = int(self.config.pad_token_id) if self.config.pad_token_id is not None else 0
        x_shifted = torch.where(
            in_range,
            input_ids.gather(1, src_clamped),
            torch.full_like(input_ids, pad_id),
        )
        m_shifted = torch.where(in_range, vm.gather(1, src_clamped), torch.zeros_like(vm))
        return x_shifted, m_shifted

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
        self, branch_ids: torch.Tensor, dim: int, is_workspace: bool, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_id = int(branch_ids.max().item())
        if max_id <= self.max_branch_pool:
            key = (bool(is_workspace), device)
            cached = self._angle_pool_cache.get(key)
            if cached is None:
                ks_pool = torch.arange(0, self.max_branch_pool + 1, device=device, dtype=torch.long)
                ang = _golden_angles(ks_pool, dim // 2, device=device)
                cached = (torch.cos(ang), torch.sin(ang))
                self._angle_pool_cache[key] = cached
            cos_buf, sin_buf = cached
            return cos_buf[branch_ids].to(dtype=dtype), sin_buf[branch_ids].to(dtype=dtype)
        ang = _golden_angles(branch_ids, dim // 2, device=device)
        return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)

    def _init_parallel_worlds(
        self, x: torch.Tensor, valid_bool: Optional[torch.Tensor], K: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, N, D = x.shape
        device, dtype = x.device, x.dtype

        h_base = _unit_sphere_rms(x, eps=self.norm_eps)
        if valid_bool is not None:
            h_base = h_base * valid_bool.unsqueeze(-1).to(dtype)

        w0_unit: Optional[torch.Tensor] = None
        if self.use_workspace and self.W0 is not None:
            w0_live = self.W0 if torch.is_grad_enabled() else self.W0.detach()
            w0_unit = _unit_sphere_rms(w0_live.to(dtype), eps=self.norm_eps)

        if K == 1 or not self.has_branch_gen:
            W_state: Optional[torch.Tensor] = None
            if self.use_workspace and w0_unit is not None and self.workspace is not None:
                if self.config.is_causal:
                    c_eff = self.workspace.effective_block_size(N)
                    nb = (N + c_eff - 1) // c_eff
                    W_state = w0_unit.view(1, 1, self.m_slots, self.d_w).expand(
                        B, nb, self.m_slots, self.d_w
                    ).contiguous()
                else:
                    W_state = w0_unit.unsqueeze(0).expand(B, self.m_slots, self.d_w).contiguous()
            return h_base, W_state, self.W0

        assert self.branch_h_norm is not None and self.branch_h_1 is not None and self.branch_h_2 is not None
        assert self.sigma_h_raw is not None

        branch_ids = self._select_world_branch_ids(K, device)
        nonzero_mask = (branch_ids > 0).to(dtype=dtype)

        b_h = _unit_sphere_rms(
            self.branch_h_2(F.silu(self.branch_h_1(self.branch_h_norm(x)))), eps=self.norm_eps
        )
        cos_h, sin_h = self._get_cos_sin(branch_ids, D, is_workspace=False, device=device, dtype=dtype)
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
        h_bk = h_worlds.reshape(B * K, N, D)

        W_state_bk: Optional[torch.Tensor] = None
        W0_bk: Optional[torch.Tensor] = None
        if self.use_workspace and w0_unit is not None and self.workspace is not None:
            assert (
                self.branch_w_norm is not None
                and self.branch_w_1 is not None
                and self.branch_w_2 is not None
                and self.sigma_w_raw is not None
            )
            b_w = _unit_sphere_rms(
                self.branch_w_2(F.silu(self.branch_w_1(self.branch_w_norm(w0_unit)))), eps=self.norm_eps
            )
            cos_w, sin_w = self._get_cos_sin(branch_ids, self.d_w, is_workspace=True, device=device, dtype=dtype)
            b_w_rot = _apply_block_rot(
                b_w.unsqueeze(0).expand(K, self.m_slots, self.d_w),
                cos_w.view(K, 1, self.d_w // 2),
                sin_w.view(K, 1, self.d_w // 2),
            )
            sw_raw = self.sigma_w_raw if torch.is_grad_enabled() else self.sigma_w_raw.detach()
            sigma_w = self.sigma_min + F.softplus(sw_raw)
            scale_w = (sigma_w.to(dtype) * nonzero_mask).view(K, 1, 1)
            w0_k = _unit_sphere_rms(w0_unit.unsqueeze(0) + scale_w * b_w_rot, eps=self.norm_eps)
            w0_k = torch.cat([w0_unit.unsqueeze(0), w0_k[1:]], dim=0)
            W0_bk = w0_k.unsqueeze(0).expand(B, K, self.m_slots, self.d_w).reshape(
                B * K, self.m_slots, self.d_w
            ).contiguous()
            if self.config.is_causal:
                c_eff = self.workspace.effective_block_size(N)
                nb = (N + c_eff - 1) // c_eff
                W_state_bk = W0_bk.unsqueeze(1).expand(B * K, nb, self.m_slots, self.d_w).contiguous()
            else:
                W_state_bk = W0_bk

        return h_bk, W_state_bk, W0_bk

    def _core_step_tensors(
        self,
        h: torch.Tensor,
        W_state: Optional[torch.Tensor],
        W0_step: Optional[torch.Tensor],
        x_anc_proj: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        causal_consts: Optional[
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
        ] = None,
        step_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        BK, N, D_h = h.shape
        do_2d_transpose = False
        H_g = W_g = 0
        ws_step_idx = step_idx
        if self.grid_2d_hw is not None:
            H_g, W_g = self.grid_2d_hw
            if N == H_g * W_g:
                ws_step_idx = step_idx // 2
                do_2d_transpose = (step_idx % 2) == 1

        if do_2d_transpose:
            h_work = h.view(BK, H_g, W_g, D_h).transpose(1, 2).reshape(BK, N, D_h)
            anc_work = x_anc_proj.view(BK, H_g, W_g, D_h).transpose(1, 2).reshape(BK, N, D_h)
            mask_work = (
                attention_mask.view(BK, H_g, W_g).transpose(1, 2).reshape(BK, N)
                if attention_mask is not None
                else None
            )
        else:
            h_work, anc_work, mask_work = h, x_anc_proj, attention_mask

        if self.h_delta_scan is not None:
            u_mem, surprise_w = self.h_delta_scan(
                h_work, anc_work, attention_mask=mask_work, precomputed_anc=anc_work
            )
            h_mid = h_work + u_mem
        else:
            h_mid = h_work + anc_work
            surprise_w = torch.zeros((BK, N), device=h.device, dtype=torch.float32)

        if self.workspace is not None and W_state is not None and W0_step is not None:
            u_ws, W_next = self.workspace(
                h_mid,
                W_state,
                W0_step,
                surprise=surprise_w,
                attention_mask=mask_work,
                causal_consts=causal_consts,
                step_idx=ws_step_idx,
            )
            fused_w = h_mid + u_ws
        else:
            W_next = W_state
            fused_w = h_mid

        if do_2d_transpose:
            fused_in = fused_w.view(BK, W_g, H_g, D_h).transpose(1, 2).reshape(BK, N, D_h)
            surprise = surprise_w.view(BK, W_g, H_g).transpose(1, 2).reshape(BK, N)
        else:
            fused_in, surprise = fused_w, surprise_w

        u_prop = _unit_sphere_rms(fused_in + self.token_ffn(self.fusion_norm(fused_in)), eps=self.norm_eps)
        h_gn = self.gate_norm(h)
        if self.use_delta_scan:
            gate_in = torch.cat([h_gn, surprise.to(h_gn.dtype).unsqueeze(-1)], dim=-1)
        else:
            gate_in = h_gn
        g = torch.sigmoid(self.surprise_gate(gate_in))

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

        if attention_mask is not None:
            vm = attention_mask.to(device=h.device, dtype=torch.bool)
            if not vm.all():
                h_next = h_next * vm.unsqueeze(-1).to(h_next.dtype)

        return h_next, W_next

    def _run_coda_normed(
        self, h: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.coda(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.final_norm(x)

    def _compute_entropy_from_logits(
        self, L_T: torch.Tensor, L_ref: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if L_ref is None:
            lp_t = F.log_softmax(L_T.detach().float() / self.t_ent, dim=-1)
            return (-(lp_t.exp() * lp_t).sum(dim=-1)).clamp_min(0.0)
        p_T = F.softmax(L_T.detach().float() / self.t_ent, dim=-1)
        p_ref = F.softmax(L_ref.detach().float() / self.t_ent, dim=-1)
        a = self.traj_alpha
        p_mix = a * p_T + (1.0 - a) * p_ref
        return (-(p_mix * torch.log(p_mix.clamp_min(1e-12))).sum(dim=-1)).clamp_min(0.0)

    def _entropy_free_energy_mix(
        self,
        coda_worlds: torch.Tensor,
        coda_ref_worlds: Optional[torch.Tensor],
        valid_bool: Optional[torch.Tensor],
        lm_head: nn.Linear,
    ) -> torch.Tensor:
        B, K, N, _ = coda_worlds.shape
        V = self.config.vocab_size
        tau_w = self.tau_w_train if self.training else self.tau_w_eval
        use_stream = (
            self.config.is_causal
            and (V > self.stream_vocab_threshold)
            and (N > self.stream_tok_chunk)
        )

        if use_stream:
            logits_chunks: List[torch.Tensor] = []
            cs = self.stream_tok_chunk
            env_no_ckpt = os.environ.get("LRT_NO_GRAD_CKPT", "0").strip() == "1"
            use_stream_ckpt = bool(
                self.training
                and self.gradient_checkpointing
                and (not env_no_ckpt)
                and torch.is_grad_enabled()
                and coda_ref_worlds is None
            )

            def _run_chunk(cw_c: torch.Tensor) -> torch.Tensor:
                L_c = self.apply_softcap(lm_head(cw_c))
                H_c = self._compute_entropy_from_logits(L_c, None)
                phi_c = torch.log(H_c + 1e-5)
                if self.selection_mode == "mean_logits":
                    return L_c.float().mean(dim=1)
                w_c = F.softmax(-phi_c / tau_w, dim=1).detach()
                log_p_c = F.log_softmax(L_c.float(), dim=-1)
                return torch.logsumexp(torch.log(w_c.clamp_min(1e-12)).unsqueeze(-1) + log_p_c, dim=1)

            for s in range(0, N, cs):
                e = min(N, s + cs)
                cw_slice = coda_worlds[:, :, s:e, :]
                if use_stream_ckpt:
                    out_c = checkpoint(_run_chunk, cw_slice, use_reentrant=False)
                elif coda_ref_worlds is None:
                    out_c = _run_chunk(cw_slice)
                else:
                    L_c = self.apply_softcap(lm_head(cw_slice))
                    L_ref_c = self.apply_softcap(lm_head(coda_ref_worlds[:, :, s:e, :]))
                    H_c = self._compute_entropy_from_logits(L_c, L_ref_c)
                    phi_c = torch.log(H_c + 1e-5)
                    if self.selection_mode == "mean_logits":
                        out_c = L_c.float().mean(dim=1)
                    else:
                        w_c = F.softmax(-phi_c / tau_w, dim=1).detach()
                        log_p_c = F.log_softmax(L_c.float(), dim=-1)
                        out_c = torch.logsumexp(torch.log(w_c.clamp_min(1e-12)).unsqueeze(-1) + log_p_c, dim=1)
                logits_chunks.append(out_c)
            return torch.cat(logits_chunks, dim=1)

        L_k = self.apply_softcap(lm_head(coda_worlds))
        L_ref_k = self.apply_softcap(lm_head(coda_ref_worlds)) if coda_ref_worlds is not None else None
        H_tok = self._compute_entropy_from_logits(L_k, L_ref_k)

        if self.config.is_causal:
            phi = torch.log(H_tok + 1e-5)
        else:
            if valid_bool is not None:
                vf = valid_bool.float().unsqueeze(1)
                H_board = (H_tok * vf).sum(dim=-1) / vf.sum(dim=-1).clamp_min(1.0)
            else:
                H_board = H_tok.mean(dim=-1)
            phi = torch.log(H_board + 1e-5).unsqueeze(-1)

        if self.selection_mode == "mean_logits":
            return L_k.float().mean(dim=1)
        w_sel = F.softmax(-phi / tau_w, dim=1).detach()
        log_p_k = F.log_softmax(L_k.float(), dim=-1)
        return torch.logsumexp(torch.log(w_sel.clamp_min(1e-12)).unsqueeze(-1) + log_p_k, dim=1)

    def _run_core(
        self,
        input_ids: Optional[torch.Tensor],
        inputs_embeds: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        num_steps: Optional[int],
        num_worlds: Optional[int],
        output_hidden_states: bool,
        lm_head: Optional[nn.Linear],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, ...]]]:
        T = self._resolve_steps(num_steps)
        K = self._resolve_worlds(num_worlds)

        if inputs_embeds is not None:
            emb = self.emb_drop(inputs_embeds)
        else:
            assert input_ids is not None
            emb = self.emb_drop(self.tok_emb(input_ids))

        B, N, _ = emb.shape
        device = emb.device

        x = self.prelude(emb, is_causal=self.config.is_causal, attention_mask=attention_mask)
        x = self.prelude_norm(x)

        valid_bool: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=device, dtype=torch.bool)
            if not vm.all():
                valid_bool = vm
                x = x * valid_bool.unsqueeze(-1).to(x.dtype)

        h, W_state, W0_step = self._init_parallel_worlds(x, valid_bool, K=K)

        if self.h_delta_scan is not None:
            x_anc_1w = self.h_delta_scan.compute_anchor(x)
        else:
            assert self.fallback_anchor_proj is not None and self.fallback_anchor_norm is not None
            x_anc_1w = self.fallback_anchor_proj(self.fallback_anchor_norm(x))

        if K > 1:
            x_anc_bk = x_anc_1w.unsqueeze(1).expand(B, K, N, self.config.d_model).reshape(
                B * K, N, self.config.d_model
            )
            valid_bk = (
                valid_bool.unsqueeze(1).expand(B, K, N).reshape(B * K, N).contiguous()
                if valid_bool is not None
                else None
            )
            attn_mask_bk = (
                attention_mask.unsqueeze(1).expand(B, K, N).reshape(B * K, N).contiguous()
                if attention_mask is not None
                else None
            )
        else:
            x_anc_bk = x_anc_1w
            valid_bk = valid_bool
            attn_mask_bk = attention_mask

        want_traj_ref = bool(
            (lm_head is not None)
            and (not self.training)
            and self.use_traj_jsd
            and (K > 1)
            and (T >= self.traj_min_T)
            and (self.selection_mode != "mean_logits")
        )
        t_ref_step = (3 * T) // 4 if want_traj_ref else -1
        h_ref_snap: Optional[torch.Tensor] = None

        env_no_ckpt = os.environ.get("LRT_NO_GRAD_CKPT", "0").strip() == "1"
        use_ckpt = bool(
            self.training
            and self.gradient_checkpointing
            and (not env_no_ckpt)
            and torch.is_grad_enabled()
            and T > 1
        )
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

        hidden_list: Optional[List[torch.Tensor]] = (
            [h.view(B, K, N, self.config.d_model)[:, 0]] if output_hidden_states else None
        )

        for t in range(T):
            if use_ckpt:
                h, W_state = checkpoint(
                    self._core_step_tensors,
                    h,
                    W_state,
                    W0_step,
                    x_anc_bk,
                    valid_bk,
                    None,
                    t,
                    use_reentrant=False,
                )
            else:
                h, W_state = self._core_step_tensors(
                    h, W_state, W0_step, x_anc_bk, valid_bk, causal_consts, t
                )
            if hidden_list is not None:
                hidden_list.append(h.view(B, K, N, self.config.d_model)[:, 0])
            if want_traj_ref and (t + 1) == t_ref_step:
                h_ref_snap = h.detach()

        if K == 1:
            coda_h = self._run_coda_normed(h, attention_mask=attention_mask)
            if valid_bool is not None:
                coda_h = coda_h * valid_bool.unsqueeze(-1).to(coda_h.dtype)
            logits = self.apply_softcap(lm_head(coda_h)) if lm_head is not None else None
        else:
            coda_bk = self._run_coda_normed(h, attention_mask=attn_mask_bk)
            coda_worlds = coda_bk.view(B, K, N, self.config.d_model)
            coda_h = coda_worlds.mean(dim=1)
            if valid_bool is not None:
                coda_h = coda_h * valid_bool.unsqueeze(-1).to(coda_h.dtype)
            if lm_head is not None:
                coda_ref_worlds: Optional[torch.Tensor] = None
                if h_ref_snap is not None and T > t_ref_step:
                    coda_ref_bk = self._run_coda_normed(h_ref_snap, attention_mask=attn_mask_bk)
                    coda_ref_worlds = coda_ref_bk.view(B, K, N, self.config.d_model)
                logits = self._entropy_free_energy_mix(coda_worlds, coda_ref_worlds, valid_bool, lm_head)
            else:
                logits = None

        if hidden_list is not None:
            hidden_list.append(coda_h)
            all_hidden: Optional[Tuple[torch.Tensor, ...]] = tuple(hidden_list)
        else:
            all_hidden = None

        return coda_h, logits, all_hidden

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
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of `input_ids` or `inputs_embeds`")

        needs_shift, vm_orig, lead_pad = self._detect_left_pad(self.config.is_causal, attention_mask)
        if needs_shift and vm_orig is not None and lead_pad is not None:
            if input_ids is not None:
                ids_s, m_s = self._shift_left_pad_ids(input_ids, vm_orig, lead_pad)
                emb_s = None
            else:
                assert inputs_embeds is not None
                emb_s, m_s = self._shift_left_pad_embeds(inputs_embeds, vm_orig, lead_pad)
                ids_s = None

            coda_h, logits, all_hidden = self._run_core(
                input_ids=ids_s,
                inputs_embeds=emb_s,
                attention_mask=m_s,
                num_steps=num_steps,
                num_worlds=num_worlds,
                output_hidden_states=output_hidden_states,
                lm_head=lm_head,
            )
            coda_h = self._unshift_left_pad_tensor(coda_h, vm_orig, lead_pad)
            if logits is not None:
                logits = self._unshift_left_pad_tensor(logits, vm_orig, lead_pad)
            if all_hidden is not None:
                all_hidden = tuple(self._unshift_left_pad_tensor(h_i, vm_orig, lead_pad) for h_i in all_hidden)
            return coda_h, logits, all_hidden

        return self._run_core(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            num_steps=num_steps,
            num_worlds=num_worlds,
            output_hidden_states=output_hidden_states,
            lm_head=lm_head,
        )


# ---------------------------------------------------------------------------
# HuggingFace PreTrainedModel Wrappers (`AutoModel` & `AutoModelForCausalLM`)
# ---------------------------------------------------------------------------


class HyperDeltaV24HFPreTrainedModel(PreTrainedModel):
    """Shared HuggingFace base class for HyperDelta-RT v2.4 models."""

    config_class = HyperDeltaV24HFConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, StandaloneHyperDeltaV24):
            module.reset_parameters()
        elif isinstance(module, nn.Linear) and module is getattr(self, "lm_head", None):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


class HyperDeltaV24HFModel(HyperDeltaV24HFPreTrainedModel):
    """Base backbone for `AutoModel.from_pretrained(..., trust_remote_code=True)`.

    STRICTLY has NO `.logits` attribute on the model OR on its returned `BaseModelOutput`.
    """

    def __init__(self, config: HyperDeltaV24HFConfig) -> None:
        super().__init__(config)
        self.core = StandaloneHyperDeltaV24(config)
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


class HyperDeltaV24HFForCausalLM(HyperDeltaV24HFPreTrainedModel, _GenerationMixin):
    """Causal LM wrapper for `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`."""

    _tied_weights_keys: Any = (
        {"lm_head.weight": "model.core.tok_emb.weight"}
        if _TF_MAJOR >= 5
        else ["lm_head.weight"]
    )

    def __init__(self, config: HyperDeltaV24HFConfig) -> None:
        super().__init__(config)
        self.model = HyperDeltaV24HFModel(config)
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

    def get_decoder(self) -> HyperDeltaV24HFModel:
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
    "HyperDeltaV24HFConfig",
    "HyperDeltaV24HFPreTrainedModel",
    "HyperDeltaV24HFModel",
    "HyperDeltaV24HFForCausalLM",
    "StandaloneHyperDeltaV24",
]
