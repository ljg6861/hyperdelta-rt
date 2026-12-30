"""HyperDelta-RT v2.4: Wider Fast-Weight Capacity, Flexible Bookend Windows, & Calibration Controls.

Subclasses `HyperDeltaV23` (`src/models/hyper_delta_v23.py`, untouched!) while staying strictly
O(N) compute, O(1) recurrent/KV state, and zero-CoT:
1. **Associative State Capacity (`dh in {64, 96, 128}`) + Odd-Head Causal Hybrid Coda**:
   - `HybridALiBiDeltaCodaV24` supports arbitrary causal head counts `H >= 2` (including `H=6, dh=128`,
     `H=8, dh=96`, and `H=7, dh=128` at `d_model=896`), multiplying `d_h x d_h` fast-weight state
     capacity by `2.25x - 4.0x` per head at ZERO extra parameters!
   - Dispatches causal `r=1` `H-DeltaScan` (Core & Coda Branch B) to the SM_86-optimized v2.4 Triton
     kernel (`experiments/babylm_v2/models/triton_h_deltascan_v24.py`) when `LRT_TRITON_SCAN=1`,
     with exact fallback to `src.kernels.triton_h_deltascan` / pure-PyTorch WY.
   - Preserves 1:1 identical `state_dict` keys with `HyperDeltaV23`!
2. **Context & Local Precision (`bookend_window in {256, 512}`, `seq_len in {512, 1024}`)**:
   - Strictly constant `O(W)` sliding window (`O(N)` compute, `O(1)` KV cache `W - 1` tokens).
   - Defaults `fixed_ws_block_size=True` so causal left-padding invariance `<= 1e-5` holds at all `N >= 1`.
3. **Golden-Angle Parallel Worlds (`k_train in {1, 2}`, `k_eval in {1, 2}`)**:
   - Cleanly supports both `K=1` and `K=2` with streaming chunked LMHead and exact left-pad invariance.
4. **Overfitting & Calibration Controls**:
   - Independent `emb_dropout`, `attn_dropout`, and residual/FFN `dropout`.
   - Optional PaLM/Gemma logit `z_loss_weight` (`z_loss = weight * mean(logsumexp(raw_logits)^2)` over
     valid tokens & worlds, computed cleanly for BOTH `K=1` and `K=2` and returned in `out.aux_loss`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.common import ModelConfig, ModelOutput, SwiGLU, init_transformer_weights
from src.models.delta_workspace_rt import _FusedRMSNorm, _chunkwise_wy_core_from_chunks
from src.models.hyper_delta_v2 import CausalSafeDepthwiseConv1d, _inv_softplus_tensor
from src.models.hyper_delta_v21 import bidir_directional_alibi_init, press_alibi_slopes
from src.models.hyper_delta_v22 import _hybrid_coda_bidir_alibi_init, _hybrid_coda_causal_alibi_init
from src.models.hyper_delta_v23 import HyperDeltaV23, spectral_householder_gate_biases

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

_UNSET = object()


# Validated HyperDelta-RT v2.4 BabyLM Strict-Small Presets (strictly O(N), O(1)-state, zero-CoT)
V24_PRESETS: Dict[str, Dict[str, int]] = {
    "tiny": {
        "d_model": 128,
        "n_heads": 4,
        "d_ff": 320,
        "d_w": 96,
        "n_ws_heads": 4,
        "m_slots": 8,
        "bookend_window": 64,
        "ws_block_size": 32,
        "chunk_size": 32,
    },
    # ~54.6M @ V=32,768 (29.5M non-embed), dh=96 -> 2.25x per-head fast-weight state (even H=8)
    "55m_dh96": {
        "d_model": 768,
        "n_heads": 8,
        "d_ff": 2304,
        "d_w": 512,
        "n_ws_heads": 8,
        "m_slots": 24,
        "bookend_window": 512,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
    # ~58.2M @ V=32,768 (33.0M non-embed), dh=128 -> 4.0x per-head fast-weight state (even H=6, 0% Triton waste!)
    "58m_dh128": {
        "d_model": 768,
        "n_heads": 6,
        "d_ff": 2688,
        "d_w": 512,
        "n_ws_heads": 8,
        "m_slots": 24,
        "bookend_window": 512,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
    # ~58.2M @ V=32,768 (33.0M non-embed), iso-param dh=96 (even H=8)
    "58m_dh96": {
        "d_model": 768,
        "n_heads": 8,
        "d_ff": 2688,
        "d_w": 512,
        "n_ws_heads": 8,
        "m_slots": 24,
        "bookend_window": 512,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
    # ~58.2M @ V=32,768 (33.0M non-embed), iso-param dh=64 ablation baseline (even H=12)
    "58m_dh64": {
        "d_model": 768,
        "n_heads": 12,
        "d_ff": 2688,
        "d_w": 512,
        "n_ws_heads": 8,
        "m_slots": 24,
        "bookend_window": 512,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
    # ~58.9M @ V=32,768 (33.7M non-embed), dh=128 in BOTH H-DeltaScan (6x128) & Workspace (5x128)
    "59m_dh128": {
        "d_model": 768,
        "n_heads": 6,
        "d_ff": 2560,
        "d_w": 640,
        "n_ws_heads": 5,
        "m_slots": 24,
        "bookend_window": 512,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
    # ~62.7M @ V=32,768 (33.3M non-embed), d=896, H=7, dh=128 -> 112k total fast-weight state (2.0x Run #1)
    "63m_dh128": {
        "d_model": 896,
        "n_heads": 7,
        "d_ff": 2048,
        "d_w": 512,
        "n_ws_heads": 4,
        "m_slots": 24,
        "bookend_window": 512,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
    # ~67.3M @ V=32,768 (37.9M non-embed), d=896, H=7, dh=128, full Run #1 non-embed width + 4x head state
    "67m_dh128": {
        "d_model": 896,
        "n_heads": 7,
        "d_ff": 2304,
        "d_w": 640,
        "n_ws_heads": 5,
        "m_slots": 24,
        "bookend_window": 512,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
    # ~67.3M @ V=32,768 (37.9M non-embed), exact Run #1 backbone scaled to 32K vocab for 1-var ablation
    "67m_dh64": {
        "d_model": 896,
        "n_heads": 14,
        "d_ff": 2304,
        "d_w": 640,
        "n_ws_heads": 10,
        "m_slots": 24,
        "bookend_window": 512,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
    # Run #1 exact legacy geometry (52.6M @ V=16,384)
    "52m_dh64": {
        "d_model": 896,
        "n_heads": 14,
        "d_ff": 2304,
        "d_w": 640,
        "n_ws_heads": 10,
        "m_slots": 24,
        "bookend_window": 256,
        "ws_block_size": 32,
        "chunk_size": 64,
    },
}


def build_v24_config(
    preset_name: str = "58m_dh128",
    *,
    vocab_size: int = 32768,
    pad_token_id: int = 2,
    max_seq_len: int = 2048,
    dropout: float = 0.10,
    emb_dropout: Optional[float] = None,
    attn_dropout: Optional[float] = None,
    z_loss_weight: float = 1e-4,
    num_steps: int = 4,
    k_train: int = 1,
    k_eval: int = 1,
    t_train_min: int = 1,
    t_train_max: int = 8,
    depth_sigma: float = 0.35,
    gradient_checkpointing: bool = True,
    overrides: Optional[Dict[str, Any]] = None,
) -> ModelConfig:
    """Build a validated `ModelConfig` for `HyperDeltaV24` from a named preset + overrides."""
    if preset_name not in V24_PRESETS:
        raise ValueError(f"Unknown v2.4 preset '{preset_name}', choose from {sorted(V24_PRESETS.keys())}")
    p = dict(V24_PRESETS[preset_name])
    ov = dict(overrides or {})

    d_model = int(ov.pop("d_model", p["d_model"]))
    n_heads = int(ov.pop("n_heads", p["n_heads"]))
    d_ff = int(ov.pop("d_ff", p["d_ff"]))
    d_w = int(ov.pop("d_w", p["d_w"]))
    n_ws_heads = int(ov.pop("n_ws_heads", p["n_ws_heads"]))
    m_slots = int(ov.pop("m_slots", p["m_slots"]))
    bookend_window = ov.pop("bookend_window", p["bookend_window"])
    bookend_window = int(bookend_window) if bookend_window is not None else None
    ws_block_size = int(ov.pop("ws_block_size", p["ws_block_size"]))
    chunk_size = int(ov.pop("chunk_size", p["chunk_size"]))

    extra: Dict[str, Any] = {
        "k_train": int(k_train),
        "k_eval": int(k_eval),
        "d_w": d_w,
        "n_ws_heads": n_ws_heads,
        "m_slots": m_slots,
        "bookend_window": bookend_window,
        "ws_block_size": ws_block_size,
        "chunk_size": chunk_size,
        "fixed_ws_block_size": True,
        "coda_mode": "hybrid_alibi_delta",
        "use_spectral_gate_init": True,
        "use_coda_branch_norm": True,
        "use_lyapunov_brake": True,
        "randomize_depth": False,
        "min_train_steps": int(t_train_min),
        "max_train_steps": int(t_train_max),
        "depth_sigma": float(depth_sigma),
        "gradient_checkpointing": bool(gradient_checkpointing),
        "emb_dropout": float(dropout if emb_dropout is None else emb_dropout),
        "attn_dropout": float(dropout if attn_dropout is None else attn_dropout),
        "z_loss_weight": float(z_loss_weight),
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
        rope_base=10000.0,
        norm_eps=1e-6,
        tie_embeddings=True,
        pad_token_id=int(pad_token_id),
        num_steps=int(num_steps),
        extra=extra,
    )


class HybridALiBiDeltaCodaV24(nn.Module):
    """Balanced Hybrid ALiBi-Window + H-DeltaScan Coda supporting `dh in {64, 96, 128}` & odd causal `H`.

    Maintains 1:1 identical `state_dict` keys with `HybridALiBiDeltaCodaV23` while:
    - Supporting ANY causal `n_heads >= 2` (e.g. `H=7, dh=128` -> `h_attn=3, h_delta=4`),
    - Supporting independent `attn_dropout` on Branch A SDPA,
    - Dispatching causal Branch B to SM_86-safe `triton_h_deltascan_v24` when enabled on CUDA.
    """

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
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if n_heads < 2:
            raise ValueError(f"HybridALiBiDeltaCodaV24 requires n_heads >= 2, got {n_heads}")
        if not is_causal and (n_heads < 4 or n_heads % 4 != 0):
            raise ValueError(
                f"Bidirectional HybridALiBiDeltaCodaV24 requires n_heads divisible by 4, got {n_heads}"
            )
        if window_size is not None and window_size < 2:
            raise ValueError(f"window_size must be None or >= 2, got {window_size}")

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

        if self.use_dw_conv:
            self.conv_norm: Optional[_FusedRMSNorm] = _FusedRMSNorm(d_model, eps=norm_eps)
            self.dw_conv: Optional[CausalSafeDepthwiseConv1d] = CausalSafeDepthwiseConv1d(
                d_model, kernel_size=3, is_causal=is_causal
            )
        else:
            self.conv_norm = None
            self.dw_conv = None

        self.norm1 = _FusedRMSNorm(d_model, eps=norm_eps)

        # Branch A: RoPE-Free Directional-ALiBi Sliding-Window Attention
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
                self.slopes_left_raw = nn.Parameter(
                    _inv_softplus_tensor(_hybrid_coda_causal_alibi_init(self.h_attn))
                )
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

        # Branch B: RoPE-Free Chunkwise Parallel WY H-DeltaScan
        self.delta_qkv_proj = nn.Linear(d_model, 3 * self.d_delta, bias=False)
        self.delta_gate_proj = nn.Linear(d_model, 2 * self.h_delta, bias=True)
        self.delta_o_norm = _FusedRMSNorm(self.d_delta, eps=norm_eps)

        # Shared output projection & SwiGLU FFN
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.norm2 = _FusedRMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

        C = self.chunk_size
        self.register_buffer(
            "_tril_strict", torch.tril(torch.ones((C, C), dtype=torch.bool), diagonal=-1), persistent=False
        )
        self.register_buffer("_eye_c", torch.eye(C, dtype=torch.float32), persistent=False)

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            if self.use_spectral_gate_init:
                dev = self.delta_gate_proj.bias.device
                dt = self.delta_gate_proj.bias.dtype
                a_bias, b_bias = spectral_householder_gate_biases(
                    self.h_delta, is_causal=self.is_causal, device=dev, dtype=dt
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
        self,
        x_in: torch.Tensor,
        causal: bool,
        vm: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, float]:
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
            sdpa_flops_b1 = float(4 * N * N * Da)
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
                sdpa_flops_b1 = float(8 * N_pad * W * Da)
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
                sdpa_flops_b1 = float(12 * N_pad * W * Da)

            out_blk = F.scaled_dot_product_attention(q_blk, k_win, v_win, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
            out = out_blk.view(B, nb, Ha, W, dh).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Da)[:, :N, :]
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(dtype)

        if self.attn_o_norm is not None:
            out = self.attn_o_norm(out)
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(out.dtype)
        return out, sdpa_flops_b1

    def _forward_branch_b(
        self,
        x_in: torch.Tensor,
        causal: bool,
        vm: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, float]:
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
        use_triton = bool(causal and x_in.is_cuda and _v24_triton_enabled())
        use_bf16_dot = qkv.dtype == torch.bfloat16

        pad_len = (-N) % C
        N_pad = N + pad_len
        nc = N_pad // C
        wy_flops_b1 = 6.0 * float(N_pad * C * Db) + 6.0 * float(max(0, nc - 1) * C * Db * dh)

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
                    q_f = q_f * vm_f
                    k_f = k_f * vm_f
                    v_f = v_f * vm_f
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

        return self.delta_o_norm(out_b), wy_flops_b1

    def forward(
        self,
        x: torch.Tensor,
        is_causal: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        causal = self.is_causal if is_causal is None else bool(is_causal)
        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                vm_clean = vm.contiguous()

        if self.use_dw_conv and self.dw_conv is not None and self.conv_norm is not None:
            x = x + self.dw_conv(self.conv_norm(x), valid_mask=vm_clean)

        x_in = self.norm1(x)
        out_a, sdpa_flops_b1 = self._forward_branch_a(x_in, causal=causal, vm=vm_clean)
        out_b, wy_flops_b1 = self._forward_branch_b(x_in, causal=causal, vm=vm_clean)

        merged = torch.cat([out_a, out_b], dim=-1)
        x = x + self.resid_drop(self.o_proj(merged))
        x = x + self.ffn(self.norm2(x))
        if vm_clean is not None:
            x = x * vm_clean.unsqueeze(-1).to(x.dtype)
        return x, sdpa_flops_b1 + wy_flops_b1


class HyperDeltaV24(HyperDeltaV23):
    """HyperDelta-RT v2.4: Wider `dh in {64, 96, 128}`, `W in {256, 512}`, `K in {1, 2}`, & Calibration Controls."""

    def __init__(
        self,
        config: ModelConfig,
        emb_dropout: Any = _UNSET,
        attn_dropout: Any = _UNSET,
        z_loss_weight: Any = _UNSET,
        coda_mode: Any = _UNSET,
        **kwargs: Any,
    ) -> None:
        ex = config.extra or {}

        def _get(val: Any, key: str, default: Any) -> Any:
            if val is not _UNSET:
                return val
            return ex.get(key, default)

        self.emb_dropout = float(_get(emb_dropout, "emb_dropout", config.dropout))
        self.attn_dropout = float(_get(attn_dropout, "attn_dropout", config.dropout))
        self.z_loss_weight = float(_get(z_loss_weight, "z_loss_weight", 0.0))
        if self.emb_dropout < 0.0 or self.emb_dropout >= 1.0:
            raise ValueError(f"emb_dropout must be in [0, 1), got {self.emb_dropout}")
        if self.attn_dropout < 0.0 or self.attn_dropout >= 1.0:
            raise ValueError(f"attn_dropout must be in [0, 1), got {self.attn_dropout}")
        if self.z_loss_weight < 0.0:
            raise ValueError(f"z_loss_weight must be >= 0, got {self.z_loss_weight}")

        resolved_coda = str(_get(coda_mode, "coda_mode", "hybrid_alibi_delta"))
        if resolved_coda not in ("hybrid_alibi_delta", "alibi_window", "linear_delta", "std_rope"):
            raise ValueError(f"Unknown coda_mode='{resolved_coda}'")

        # Ensure `fixed_ws_block_size` defaults True in v2.4 for exact left-pad invariance at all N >= 1
        if "fixed_ws_block_size" not in ex:
            config.extra = dict(ex)
            config.extra["fixed_ws_block_size"] = True

        # Defer HybridALiBiDeltaCoda creation to v2.4 so odd causal `n_heads` (e.g. H=7, dh=128) work cleanly!
        parent_coda = "alibi_window" if resolved_coda == "hybrid_alibi_delta" else resolved_coda
        super().__init__(config, coda_mode=parent_coda, **kwargs)
        self.coda_mode = resolved_coda

        # 1. Independent embedding dropout
        self.emb_drop = nn.Dropout(self.emb_dropout) if self.emb_dropout > 0.0 else nn.Identity()

        # 2. Independent attention dropout on Prelude & Workspace SDPA
        if hasattr(self.prelude, "attn") and hasattr(self.prelude.attn, "dropout_p"):
            self.prelude.attn.dropout_p = self.attn_dropout
        if self.workspace is not None:
            self.workspace.dropout_p = self.attn_dropout
            if hasattr(self.workspace, "ws_block"):
                self.workspace.ws_block.dropout_p = self.attn_dropout

        # 3. Install HybridALiBiDeltaCodaV24 (supports dh in {64, 96, 128}, odd causal H, attn_dropout, SM_86 Triton)
        if self.coda_mode == "hybrid_alibi_delta":
            d = int(config.d_model)
            H = int(config.n_heads)
            d_ff = int(config.resolved_d_ff())
            self.coda = HybridALiBiDeltaCodaV24(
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
                attn_dropout=self.attn_dropout,
                norm_eps=config.norm_eps,
                use_coda_branch_norm=self.use_coda_branch_norm,
                use_spectral_gate_init=self.use_spectral_gate_init,
            )
            self._init_hybrid_coda_v24()
        elif hasattr(self.coda, "attn") and hasattr(self.coda.attn, "dropout_p"):
            self.coda.attn.dropout_p = self.attn_dropout

        self._last_raw_z_loss: Optional[torch.Tensor] = None

    def _init_hybrid_coda_v24(self) -> None:
        assert isinstance(self.coda, HybridALiBiDeltaCodaV24)
        init_transformer_weights(self.coda, std=0.02, residual_scale=4)
        res_std = 0.02 / math.sqrt(2.0 * 4.0)
        nn.init.normal_(self.coda.o_proj.weight, mean=0.0, std=res_std)
        self.coda.reset_gate_biases()
        if self.coda.dw_conv is not None:
            nn.init.normal_(self.coda.dw_conv.conv.weight, mean=0.0, std=0.02)
            if self.coda.dw_conv.conv.bias is not None:
                nn.init.zeros_(self.coda.dw_conv.conv.bias)

    def _should_use_triton_core(self, h: torch.Tensor) -> bool:
        return bool(
            self.h_delta_scan is not None
            and self.h_delta_scan.is_causal
            and self.h_delta_scan.n_householder == 1
            and h.is_cuda
            and _v24_triton_enabled()
        )

    def _run_core_h_delta_scan_triton(
        self,
        h: torch.Tensor,
        anc_term: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Causal r=1 H-DeltaScan dispatched to SM_86-safe v2.4 Triton WY kernels (`dh in {64, 96, 128}`)."""
        assert self.h_delta_scan is not None
        scan = self.h_delta_scan
        B, N, D = h.shape
        H = scan.n_heads
        dh = scan.head_dim
        orig_dtype = h.dtype
        BH = B * H
        C = scan.effective_chunk_size(N)
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        h_in = scan.pre_norm(h + anc_term)
        qkv = scan.qkv_proj(h_in)
        gates = scan.gate_proj(h_in)
        use_bf16_dot = qkv.dtype == torch.bfloat16

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            pad_len = (-N) % C
            N_pad = N + pad_len
            nc = N_pad // C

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

            if scan.use_qk_norm:
                qc = F.rms_norm(qc, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                kc = F.rms_norm(kc, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
            log_a = F.logsigmoid(a_logit)
            bc = scan.beta_max * torch.sigmoid(b_logit)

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

            o_all, _, delta_norm = _v24_triton_scan(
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
            if attention_mask is not None:
                surprise = torch.where(
                    attention_mask.to(device=h.device, dtype=torch.bool),
                    surprise,
                    torch.zeros_like(surprise),
                )

        u_mem = scan.resid_drop(scan.o_proj(scan.o_norm(o_merged)))
        N_pad_f = float(nc * C)
        extra_flops_b1 = 6.0 * N_pad_f * float(C * D) + 6.0 * float(max(0, nc - 1) * C * D * dh)
        return u_mem, surprise, extra_flops_b1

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
        compute_vel: bool = False,
        step_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        # Ensure expanded K>1 masks (`B=1` zero-stride views) are contiguous for workspace `.view(...)`
        if attention_mask is not None and not attention_mask.is_contiguous():
            attention_mask = attention_mask.contiguous()
        return super()._core_step_tensors(
            h,
            W_state,
            W0_step,
            x_anc_proj,
            attention_mask,
            causal_consts=causal_consts,
            compute_vel=compute_vel,
            step_idx=step_idx,
        )

    def _run_coda_normed(
        self, h: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, float]:
        if isinstance(self.coda, HybridALiBiDeltaCodaV24):
            x, extra_flops_b1 = self.coda(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
            return self.final_norm(x), extra_flops_b1
        return super()._run_coda_normed(h, attention_mask=attention_mask)

    @staticmethod
    def _compute_z_loss_tensor(
        logits: torch.Tensor,
        valid_bool: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute mean squared log-partition function `mean(logsumexp(logits)^2)` over valid tokens."""
        lse_sq = torch.logsumexp(logits.float(), dim=-1).pow(2)  # [..., N]
        if valid_bool is not None:
            vm = valid_bool.to(device=logits.device, dtype=torch.float32)
            while vm.ndim < lse_sq.ndim:
                vm = vm.unsqueeze(1)
            vm = vm.expand_as(lse_sq)
            return (lse_sq * vm).sum() / vm.sum().clamp_min(1.0)
        return lse_sq.mean()

    def _entropy_free_energy_mix(
        self,
        coda_worlds: torch.Tensor,
        coda_ref_worlds: Optional[torch.Tensor],
        valid_bool: Optional[torch.Tensor],
        return_world_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Checkpointed streaming LMHead (`<0.5 GB` VRAM at `K=2, V=32K`) + exact raw-world z-loss."""
        need_z = bool(self.training and self.z_loss_weight > 0.0)
        B, K, N, _ = coda_worlds.shape
        V = self.config.vocab_size
        tau_w = self.tau_w_train if self.training else self.tau_w_eval
        use_stream = (
            self.config.is_causal
            and (V > self.stream_vocab_threshold)
            and (not return_world_logits)
            and (N > self.stream_tok_chunk)
        )
        use_stream_ckpt = bool(
            use_stream and self.training and self.gradient_checkpointing and torch.is_grad_enabled() and coda_ref_worlds is None
        )

        if (not need_z) and (not use_stream_ckpt):
            self._last_raw_z_loss = None
            return super()._entropy_free_energy_mix(
                coda_worlds, coda_ref_worlds, valid_bool, return_world_logits=return_world_logits
            )

        if use_stream:
            logits_chunks: List[torch.Tensor] = []
            w_chunks: List[torch.Tensor] = []
            h_chunks: List[torch.Tensor] = []
            z_sum = torch.zeros((), device=coda_worlds.device, dtype=torch.float32)
            z_cnt = torch.zeros((), device=coda_worlds.device, dtype=torch.float32)
            cs = self.stream_tok_chunk

            def _run_chunk_train(cw_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                L_raw_c = self.lm_head(cw_c)
                lse_sq_c = torch.logsumexp(L_raw_c.float(), dim=-1).pow(2) if need_z else torch.zeros(
                    cw_c.shape[:3], device=cw_c.device, dtype=torch.float32
                )
                L_c = self._apply_softcap(L_raw_c)
                H_c = self._compute_entropy_from_logits(L_c, None)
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
                    out_c, w_c, H_c, lse_sq_c = checkpoint(_run_chunk_train, cw_slice, use_reentrant=False)
                elif coda_ref_worlds is None:
                    out_c, w_c, H_c, lse_sq_c = _run_chunk_train(cw_slice)
                else:
                    L_raw_c = self.lm_head(cw_slice)
                    lse_sq_c = torch.logsumexp(L_raw_c.float(), dim=-1).pow(2) if need_z else torch.zeros(
                        cw_slice.shape[:3], device=cw_slice.device, dtype=torch.float32
                    )
                    L_c = self._apply_softcap(L_raw_c)
                    L_ref_c = self._apply_softcap(self.lm_head(coda_ref_worlds[:, :, s:e, :]))
                    H_c = self._compute_entropy_from_logits(L_c, L_ref_c)
                    phi_c = torch.log(H_c + 1e-5)
                    if self.selection_mode == "mean_logits":
                        w_c = torch.full_like(phi_c, 1.0 / float(K))
                        out_c = L_c.float().mean(dim=1)
                    else:
                        w_c = F.softmax(-phi_c / tau_w, dim=1).detach()
                        log_p_c = F.log_softmax(L_c.float(), dim=-1)
                        out_c = torch.logsumexp(torch.log(w_c.clamp_min(1e-12)).unsqueeze(-1) + log_p_c, dim=1)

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

            self._last_raw_z_loss = (z_sum / z_cnt.clamp_min(1.0)) if need_z else None
            return (
                torch.cat(logits_chunks, dim=1),
                torch.cat(w_chunks, dim=2),
                torch.cat(h_chunks, dim=2),
                None,
            )

        L_raw = self.lm_head(coda_worlds)
        self._last_raw_z_loss = self._compute_z_loss_tensor(L_raw, valid_bool=valid_bool) if need_z else None
        L_k = self._apply_softcap(L_raw)
        L_ref_k = (
            self._apply_softcap(self.lm_head(coda_ref_worlds))
            if coda_ref_worlds is not None
            else None
        )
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
            w_sel = torch.full_like(phi, 1.0 / float(K))
            logits_out = L_k.float().mean(dim=1)
        else:
            w_sel = F.softmax(-phi / tau_w, dim=1).detach()
            log_p_k = F.log_softmax(L_k.float(), dim=-1)
            logits_out = torch.logsumexp(torch.log(w_sel.clamp_min(1e-12)).unsqueeze(-1) + log_p_k, dim=1)

        return logits_out, w_sel, H_tok, (L_k if return_world_logits else None)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        num_worlds: Optional[int] = None,
        return_world_logits: bool = False,
        sigma_scale: float = 1.0,
        carry_state: Optional[Dict[str, Any]] = None,
        return_carry_state: bool = False,
        step_offset: int = 0,
        return_hidden: bool = False,
        **kwargs: Any,
    ) -> ModelOutput:
        self._last_raw_z_loss = None
        out = super().forward(
            input_ids=input_ids,
            num_steps=num_steps,
            return_latents=return_latents,
            attention_mask=attention_mask,
            num_worlds=num_worlds,
            return_world_logits=return_world_logits,
            sigma_scale=sigma_scale,
            carry_state=carry_state,
            return_carry_state=return_carry_state,
            step_offset=step_offset,
            return_hidden=return_hidden,
            **kwargs,
        )

        # Attach PaLM/Gemma logit z-loss strictly during training when z_loss_weight > 0
        # (guard `"z_loss" not in out.metrics` prevents double-adding on recursive left-pad calls)
        if self.training and self.z_loss_weight > 0.0 and ("z_loss" not in out.metrics):
            if self._last_raw_z_loss is not None:
                z_raw = self._last_raw_z_loss
            else:
                vm = attention_mask.to(device=input_ids.device, dtype=torch.bool) if attention_mask is not None else None
                z_raw = self._compute_z_loss_tensor(out.logits, valid_bool=vm)
            z_scaled = z_raw * float(self.z_loss_weight)
            out.aux_loss = z_scaled if out.aux_loss is None else (out.aux_loss + z_scaled)
            out.metrics["z_loss"] = float(z_raw.detach().item())
            self._last_raw_z_loss = None

        out.metrics["arch_version"] = "v2.4"
        out.metrics["head_dim"] = int(self.config.d_model // self.config.n_heads)
        out.metrics["bookend_window"] = self.bookend_window
        out.metrics["end_to_end_linear_n"] = bool(
            self.bookend_window is not None
            and self.coda_mode in ("hybrid_alibi_delta", "alibi_window", "linear_delta")
        )
        out.metrics["triton_h_deltascan"] = bool(self._should_use_triton_core(input_ids))
        return out


__all__ = [
    "V24_PRESETS",
    "build_v24_config",
    "HybridALiBiDeltaCodaV24",
    "HyperDeltaV24",
]
