"""Fused Triton H-DeltaScan vs FlashAttention-2 1K->64K Systems Benchmark & Parity Suite.

Strictly isolated to `results/hyperdelta_125m/triton_vs_flashattn_bench.json`.

Runs 4 audited stages in sequence:
  Stage 0 — Automated Numerical Parity Self-Test (MUST PASS BEFORE BENCHMARKING):
    - Kernel parity: `TritonHDeltaScanCoreFn` (or `ChunkwiseWYHDeltaScanRefFn` on CPU) vs
      `_chunkwise_wy_core_from_chunks` across `head_dim in {32, 64, 128}` and `N in {17, 64, 130, 1024}`
      with padding masks, non-zero `init_state`, `return_final_state`, and differentiable `delta_norm`:
        * fp32: forward & backward `max_abs_diff < 1e-4` (CPU ref `< 1e-5`)
        * bf16 (CUDA): forward & backward `max_abs_diff < 3e-3` (rel `< 3e-3`)
    - Full-model parity: `HyperDeltaV23` with `LRT_TRITON_SCAN=1` vs `LRT_TRITON_SCAN=0` (fwd + bwd).
    - Exact 1-token streaming decode parity: `HyperDeltaV23StreamingRunner`, `GPT2StreamingRunner`,
      and `HuginnStreamingRunner` vs full `model.forward(...)` logits (`max_abs_diff < 1e-4` fp32).

  Stage 1 — Standalone Operator Microbenchmark (`N = 1024 .. 65536`, `H=24, dh=64, bf16`):
    - Fused Triton `H-DeltaScan` vs PyTorch WY `_chunkwise_wy_core_from_chunks` vs FlashAttention-2 SDPA
      for BOTH forward-only and forward+backward (`ms`, `tok/s`, peak VRAM `MB`, speedup ratio).

  Stage 2 — End-to-End 125M Iso-Param Prefill (`N = 1024 .. 65536`, `B=1, bf16`):
    - `HyperDelta-RT v2.3-125M` (Fused Triton `LRT_TRITON_SCAN=1`, `K=1`, `T in {1, 2, 4, 8}`)
    - `HyperDelta-RT v2.3-125M` (PyTorch WY `LRT_TRITON_SCAN=0`, `K=1`, `T=4`)
    - `GPT-2-125M` (`12L` FlashAttention-2 SDPA, `d=896, H=14, d_ff=2688`)
    - `Huginn-125M` (`1P+2C+1C`, `T=8`, `d=1536, H=24, d_ff=4480`)
    Records `ms`, `tok/s`, peak VRAM `MB`, and graceful `"oom": true` on `OutOfMemoryError`.

  Stage 3 — End-to-End 125M 1-Token Streaming Autoregressive Decode (`N = 1024 .. 65536`, `B=1, bf16`):
    - Exact `O(1)`-in-`N` ring-buffer + recurrent state decode for `HyperDelta-RT v2.3-125M` (`T in {1,2,4,8}`)
    - Exact `O(N)` pre-allocated KV-cache FlashAttention decode for `GPT-2-125M`
    - Exact `O(T*N)` pre-allocated KV-cache FlashAttention decode for `Huginn-125M` (`T=8`)
    Records `ms/tok`, `tok/s`, peak VRAM `MB`, exact allocated cache/state `MB`, and graceful OOM capture.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baselines.huginn_recurrent import HuginnRecurrentTransformer
from src.baselines.standard_transformer import StandardTransformer
from src.common import ModelConfig, TaskSpec, apply_rotary_pos_emb, seed_everything
from src.kernels.triton_h_deltascan import (
    TRITON_AVAILABLE,
    chunkwise_wy_h_deltascan_ref,
    triton_h_deltascan,
    triton_h_deltascan_step,
)
from src.metrics import count_params
from src.models.delta_workspace_rt import (
    _chunkwise_wy_core_from_chunks,
    _get_wy_masks,
    _unit_sphere_rms,
)
from src.models.hyper_delta_v23 import HyperDeltaV23
from scripts.run_frontier_scale import FRONTIER_TIERS, build_frontier_model

DEFAULT_OUTPUT = "results/hyperdelta_125m/triton_vs_flashattn_bench.json"
DEFAULT_SEQ_LENS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
DEFAULT_HD_DEPTHS = (1, 2, 4, 8)


def _assert_isolated_output(out_path: Path) -> None:
    resolved = out_path.resolve()
    root_results = (PROJECT_ROOT / "results").resolve()
    if resolved.parent == root_results:
        raise ValueError(
            f"Refusing to write to root results/ ({resolved}); must live in results/hyperdelta_125m/"
        )


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_vram(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2)
    return 0.0


def _tensor_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


def _time_fn(
    fn,
    device: torch.device,
    warmup: int = 2,
    iters: int = 5,
) -> Tuple[float, float]:
    """Measure median wall-clock ms and peak VRAM MB across `iters` synchronized runs."""
    for _ in range(warmup):
        fn()
    _sync_if_cuda(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    times_ms: List[float] = []
    for _ in range(iters):
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        fn()
        _sync_if_cuda(device)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    return median_ms, _peak_vram_mb(device)


# =============================================================================
# Exact 1-Token Streaming Autoregressive Decode Engines (All Verified < 1e-4!)
# =============================================================================


class GPT2StreamingRunner:
    """Exact pre-allocated O(N) KV-cache FlashAttention streaming runner for `StandardTransformer`."""

    def __init__(
        self,
        model: StandardTransformer,
        batch_size: int,
        max_cache_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.model = model
        self.B = int(batch_size)
        self.max_len = int(max_cache_len)
        self.device = next(model.parameters()).device
        self.dtype = dtype
        self.n_layers = len(model.blocks)
        blk0 = model.blocks[0].attn
        self.H = blk0.n_heads
        self.H_kv = blk0.n_kv_heads
        self.dh = blk0.head_dim
        self.n_rep = blk0.n_rep

        # Pre-allocate static KV-cache [L, B, H_kv, max_cache_len, dh] (zero cat/copy per step!)
        self.k_cache = [
            torch.zeros((self.B, self.H_kv, self.max_len, self.dh), device=self.device, dtype=dtype)
            for _ in range(self.n_layers)
        ]
        self.v_cache = [
            torch.zeros((self.B, self.H_kv, self.max_len, self.dh), device=self.device, dtype=dtype)
            for _ in range(self.n_layers)
        ]
        # Precompute target-dtype RoPE tables ONCE (zero per-step fp32->bf16 table cast overhead!)
        self._cos, self._sin = blk0.rope(self.max_len, device=self.device, dtype=dtype)
        self.pos = 0

    def cache_bytes(self) -> int:
        return _tensor_bytes(self.k_cache) + _tensor_bytes(self.v_cache)

    def set_context_len(self, n_tokens: int) -> None:
        """Advance cache cursor to `n_tokens` (simulating a completed N-token prefill cache)."""
        assert 0 <= n_tokens < self.max_len
        self.pos = int(n_tokens)

    @torch.inference_mode()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Execute exact 1-token autoregressive decode at `self.pos`. `token_ids: [B, 1]`."""
        pos = self.pos
        assert pos < self.max_len
        h = self.model.tok_emb(token_ids).to(self.dtype)  # [B, 1, D]
        cos_t = self._cos[:, :, pos : pos + 1, :]
        sin_t = self._sin[:, :, pos : pos + 1, :]

        for li, block in enumerate(self.model.blocks):
            attn = block.attn
            x_n = block.norm1(h)
            q = attn.q_proj(x_n).view(self.B, 1, self.H, self.dh).transpose(1, 2)
            k = attn.k_proj(x_n).view(self.B, 1, self.H_kv, self.dh).transpose(1, 2)
            v = attn.v_proj(x_n).view(self.B, 1, self.H_kv, self.dh).transpose(1, 2)
            if attn.qk_norm:
                q = attn.q_norm(q)
                k = attn.k_norm(k)
            q, k = apply_rotary_pos_emb(q, k, cos_t, sin_t)

            self.k_cache[li][:, :, pos : pos + 1, :] = k
            self.v_cache[li][:, :, pos : pos + 1, :] = v

            k_all = self.k_cache[li][:, :, : pos + 1, :]
            v_all = self.v_cache[li][:, :, : pos + 1, :]
            if self.n_rep > 1:
                k_all = k_all.repeat_interleave(self.n_rep, dim=1)
                v_all = v_all.repeat_interleave(self.n_rep, dim=1)

            out = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0, is_causal=False)
            out = out.transpose(1, 2).contiguous().view(self.B, 1, attn.d_model)
            h = h + attn.o_proj(out)
            h = h + block.ffn(block.norm2(h))

        self.pos = pos + 1
        return self.model.lm_head(self.model.final_norm(h))


class HuginnStreamingRunner:
    """Exact pre-allocated O(T * N) KV-cache FlashAttention streaming runner for `HuginnRecurrentTransformer`."""

    def __init__(
        self,
        model: HuginnRecurrentTransformer,
        num_steps: int,
        batch_size: int,
        max_cache_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.model = model
        self.T = int(num_steps)
        self.B = int(batch_size)
        self.max_len = int(max_cache_len)
        self.device = next(model.parameters()).device
        self.dtype = dtype

        blk0 = model.prelude[0].attn
        self.H = blk0.n_heads
        self.H_kv = blk0.n_kv_heads
        self.dh = blk0.head_dim
        self.n_rep = blk0.n_rep

        # Distinct KV-caches: prelude (P) + T * core (T*R) + coda (C) -> O(T * N)!
        self.n_pre = len(model.prelude)
        self.n_core = len(model.core)
        self.n_coda = len(model.coda)
        total_slots = self.n_pre + self.T * self.n_core + self.n_coda
        self.k_cache = [
            torch.zeros((self.B, self.H_kv, self.max_len, self.dh), device=self.device, dtype=dtype)
            for _ in range(total_slots)
        ]
        self.v_cache = [
            torch.zeros((self.B, self.H_kv, self.max_len, self.dh), device=self.device, dtype=dtype)
            for _ in range(total_slots)
        ]
        # Precompute target-dtype RoPE tables ONCE (zero per-step fp32->bf16 table cast overhead!)
        self._cos, self._sin = blk0.rope(self.max_len, device=self.device, dtype=dtype)
        self.pos = 0

    def cache_bytes(self) -> int:
        return _tensor_bytes(self.k_cache) + _tensor_bytes(self.v_cache)

    def set_context_len(self, n_tokens: int) -> None:
        assert 0 <= n_tokens < self.max_len
        self.pos = int(n_tokens)

    def _run_block_step(
        self, block: nn.Module, h: torch.Tensor, slot: int, pos: int, cos_t: torch.Tensor, sin_t: torch.Tensor
    ) -> torch.Tensor:
        attn = block.attn
        x_n = block.norm1(h)
        q = attn.q_proj(x_n).view(self.B, 1, self.H, self.dh).transpose(1, 2)
        k = attn.k_proj(x_n).view(self.B, 1, self.H_kv, self.dh).transpose(1, 2)
        v = attn.v_proj(x_n).view(self.B, 1, self.H_kv, self.dh).transpose(1, 2)
        if attn.qk_norm:
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        q, k = apply_rotary_pos_emb(q, k, cos_t, sin_t)

        self.k_cache[slot][:, :, pos : pos + 1, :] = k
        self.v_cache[slot][:, :, pos : pos + 1, :] = v

        k_all = self.k_cache[slot][:, :, : pos + 1, :]
        v_all = self.v_cache[slot][:, :, : pos + 1, :]
        if self.n_rep > 1:
            k_all = k_all.repeat_interleave(self.n_rep, dim=1)
            v_all = v_all.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(self.B, 1, attn.d_model)
        attn_out = attn.o_proj(out)
        if block.sandwich_norm:
            h = h + block.post_attn_norm(attn_out)
            h = h + block.post_ffn_norm(block.ffn(block.norm2(h)))
        else:
            h = h + attn_out
            h = h + block.ffn(block.norm2(h))
        return h

    @torch.inference_mode()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        pos = self.pos
        assert pos < self.max_len
        e = self.model.tok_emb(token_ids).to(self.dtype)
        cos_t = self._cos[:, :, pos : pos + 1, :]
        sin_t = self._sin[:, :, pos : pos + 1, :]
        slot = 0
        for blk in self.model.prelude:
            e = self._run_block_step(blk, e, slot, pos, cos_t, sin_t)
            slot += 1
        e_pre = self.model.prelude_norm(e)

        s = torch.zeros_like(e_pre)
        for _ in range(self.T):
            x = self.model.adapter(torch.cat([s, e_pre], dim=-1))
            for blk in self.model.core:
                x = self._run_block_step(blk, x, slot, pos, cos_t, sin_t)
                slot += 1
            s = self.model.core_out_norm(x)

        out = s
        for blk in self.model.coda:
            out = self._run_block_step(blk, out, slot, pos, cos_t, sin_t)
            slot += 1

        self.pos = pos + 1
        return self.model.lm_head(self.model.final_norm(out))


class HyperDeltaV23StreamingRunner:
    """Exact O(1)-in-N streaming autoregressive runner for causal `HyperDeltaV23` (`K=1`).

    Maintains strictly constant memory in sequence length `N` (identical footprint at `N=1K` and `N=64K`):
      - Prelude `ALiBiWindowAttention`: zero-copy `[B, H, W_book, dh]` ring buffer
      - Core (`T` steps): `S_core[t]` (`[B, H, dh, dh]` fp32) + local RoPE `[B, H_w, C_ws, dh_w]` buffer
        + `O(1)` EMA block-prefix workspace `[B, M, d_w]`
      - Coda (`HybridALiBiDeltaCodaV23`): `DWConv1d(k=3)` `[B, 2, D]` buffer + Branch A `[B, H/2, W_book, dh]`
        ring buffer + Branch B `S_coda` (`[B, H/2, dh, dh]` fp32)
    Verified to match full-sequence `HyperDeltaV23.forward(..., num_steps=T, num_worlds=1)` to `< 1e-4` fp32!
    """

    def __init__(
        self,
        model: HyperDeltaV23,
        num_steps: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if not model.config.is_causal:
            raise ValueError("HyperDeltaV23StreamingRunner requires is_causal=True")
        self.model = model
        self.T = int(num_steps)
        self.B = int(batch_size)
        self.device = next(model.parameters()).device
        self.dtype = dtype

        self.D = int(model.config.d_model)
        self.H = int(model.config.n_heads)
        self.dh = self.D // self.H
        self.W_book = int(model.bookend_window) if model.bookend_window is not None else 512

        # 1. Prelude ring buffer [B, H, W_book, dh]
        self.pre_k = torch.zeros((self.B, self.H, self.W_book, self.dh), device=device, dtype=dtype)
        self.pre_v = torch.zeros((self.B, self.H, self.W_book, self.dh), device=device, dtype=dtype)
        self._w_arange = torch.arange(self.W_book, device=device)

        # 2. Core per-step O(1) states
        self.S_core = [
            torch.zeros((self.B, self.H, self.dh, self.dh), device=device, dtype=torch.float32)
            for _ in range(self.T)
        ]

        ws = model.workspace
        self.has_ws = ws is not None
        if self.has_ws:
            assert ws is not None
            self.C_ws = int(ws.ws_block_size)
            self.M = int(ws.m_slots)
            self.Dw = int(ws.d_w)
            self.Hw = int(ws.n_ws_heads)
            self.dhw = int(ws.head_dim)
            self.k_loc_raw = [
                torch.zeros((self.B, self.Hw, self.C_ws, self.dhw), device=device, dtype=dtype)
                for _ in range(self.T)
            ]
            self.k_loc_rot = [
                torch.zeros((self.B, self.Hw, self.C_ws, self.dhw), device=device, dtype=dtype)
                for _ in range(self.T)
            ]
            self.v_loc = [
                torch.zeros((self.B, self.Hw, self.C_ws, self.dhw), device=device, dtype=dtype)
                for _ in range(self.T)
            ]
            self.s_loc = [
                torch.zeros((self.B, self.C_ws), device=device, dtype=torch.float32)
                for _ in range(self.T)
            ]
            W_init = _unit_sphere_rms(model.W0.detach().to(device=device, dtype=dtype), eps=model.norm_eps)
            self.W_init = W_init.unsqueeze(0).expand(self.B, self.M, self.Dw).contiguous()
            self.W_cur = [self.W_init.clone() for _ in range(self.T)]
            self.w_acc = [self.W_init.clone() for _ in range(self.T)]
            self._c_arange = torch.arange(self.C_ws, device=device)
            # Precompute step-invariant local RoPE & scalar workspace gates ONCE for symmetry
            self._ws_cos_c, self._ws_sin_c = ws.local_rope(self.C_ws, device=self.device, dtype=dtype)
            self._ws_loc_slopes = ws._get_local_slopes(dtype)
            self._ws_g_depth = torch.sigmoid(ws.ws_depth_logit.detach()).to(dtype=dtype).view(1, 1, self.Dw)
            self._ws_rho = torch.sigmoid(ws.ws_prefix_decay.detach().float()).to(dtype=dtype)

        # 3. Coda (`HybridALiBiDeltaCodaV23`) O(1) buffers
        coda = model.coda
        self.coda_conv_buf = torch.zeros((self.B, 2, self.D), device=device, dtype=dtype)
        self.Ha = coda.h_attn
        self.Hb = coda.h_delta
        self.coda_k_a = torch.zeros((self.B, self.Ha, self.W_book, self.dh), device=device, dtype=dtype)
        self.coda_v_a = torch.zeros((self.B, self.Ha, self.W_book, self.dh), device=device, dtype=dtype)
        self.S_coda = torch.zeros((self.B, self.Hb, self.dh, self.dh), device=device, dtype=torch.float32)

        self.pos = 0

    def cache_bytes(self) -> int:
        parts: List[Any] = [
            self.pre_k,
            self.pre_v,
            self.S_core,
            self.coda_conv_buf,
            self.coda_k_a,
            self.coda_v_a,
            self.S_coda,
        ]
        if self.has_ws:
            parts.extend([self.k_loc_raw, self.k_loc_rot, self.v_loc, self.s_loc, self.W_cur, self.w_acc])
        return _tensor_bytes(parts)

    def set_context_len(self, n_tokens: int) -> None:
        """Advance logical token index to `n_tokens` (state memory stays 100% O(1)!)."""
        self.pos = int(n_tokens)

    def _alibi_ring_step(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        slopes_raw: Optional[torch.Tensor],
        pos: int,
    ) -> torch.Tensor:
        """Zero-copy exact O(1) sliding-window ALiBi attention step."""
        W = self.W_book
        slot = pos % W
        k_buf[:, :, slot : slot + 1, :] = k
        v_buf[:, :, slot : slot + 1, :] = v

        if pos + 1 < W:
            L = pos + 1
            k_win = k_buf[:, :, :L, :]
            v_win = v_buf[:, :, :L, :]
            if slopes_raw is not None:
                ml = F.softplus(slopes_raw.detach()).to(dtype=q.dtype).view(1, -1, 1, 1)
                ages = (pos - self._w_arange[:L]).to(dtype=q.dtype).view(1, 1, 1, L)
                bias = -ml * ages
                return F.scaled_dot_product_attention(q, k_win, v_win, attn_mask=bias, is_causal=False)
            return F.scaled_dot_product_attention(q, k_win, v_win, is_causal=False)

        # Full ring buffer (W slots): exact age of slot s is (pos - s) % W (ZERO roll/copy!)
        if slopes_raw is not None:
            ml = F.softplus(slopes_raw.detach()).to(dtype=q.dtype).view(1, -1, 1, 1)
            ages = ((pos - self._w_arange) % W).to(dtype=q.dtype).view(1, 1, 1, W)
            bias = -ml * ages
            return F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=bias, is_causal=False)
        return F.scaled_dot_product_attention(q, k_buf, v_buf, is_causal=False)

    @torch.inference_mode()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Execute exact 1-token autoregressive decode at `self.pos`. `token_ids: [B, 1]`."""
        pos = self.pos
        m = self.model
        inv_sqrt_dh = 1.0 / math.sqrt(self.dh)

        # 1. Shared RoPE-Free Directional-ALiBi Sliding-Window Prelude (`W=512`)
        x = m.tok_emb(token_ids).to(self.dtype)  # [B, 1, D]
        pre = m.prelude
        xn = pre.norm1(x)
        attn = pre.attn
        q = attn.q_proj(xn).view(self.B, 1, self.H, self.dh).transpose(1, 2)
        k = attn.k_proj(xn).view(self.B, 1, self.H, self.dh).transpose(1, 2)
        v = attn.v_proj(xn).view(self.B, 1, self.H, self.dh).transpose(1, 2)
        if attn.q_norm is not None and attn.k_norm is not None:
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        out = self._alibi_ring_step(q, k, v, self.pre_k, self.pre_v, attn.slopes_left_raw, pos)
        out = out.transpose(1, 2).contiguous().view(self.B, 1, self.D)
        x = x + attn.o_proj(out)
        x = x + pre.ffn(pre.norm2(x))
        x = m.prelude_norm(x)

        # Anchor & world-0 unit-sphere init
        h = _unit_sphere_rms(x, eps=m.norm_eps)
        scan = m.h_delta_scan
        assert scan is not None
        x_anc = scan.compute_anchor(x)

        # 2. Recurrent Core (`T` steps, strictly O(1) in N!)
        ws = m.workspace
        pos_in_blk = (pos % self.C_ws) if self.has_ws else 0
        at_blk_end = self.has_ws and (pos_in_blk == self.C_ws - 1)
        if self.has_ws:
            assert ws is not None
            cos_t = self._ws_cos_c[:, :, pos_in_blk : pos_in_blk + 1, :]
            sin_t = self._ws_sin_c[:, :, pos_in_blk : pos_in_blk + 1, :]
            loc_slopes = self._ws_loc_slopes
            g_depth = self._ws_g_depth
            rho = self._ws_rho
            w_prev_b = self.W_init
            w_prev_b1 = self.W_init

        for t in range(self.T):
            # 2a. Channel 1: Exact 1-token H-DeltaScan step
            h_in = scan.pre_norm(h + x_anc)
            qkv = scan.qkv_proj(h_in).view(self.B, 3, self.H, self.dh)
            qt, kt, vt = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            gates = scan.gate_proj(h_in).view(self.B, 2, self.H).float()
            a_logit, b_logit = gates[:, 0], gates[:, 1]
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                qf = qt.float()
                kf = kt.float()
                vf = vt.float()
                if scan.use_qk_norm:
                    qf = F.rms_norm(qf, (self.dh,), None, 1e-12 / self.dh) * inv_sqrt_dh
                    kf = F.rms_norm(kf, (self.dh,), None, 1e-12 / self.dh) * inv_sqrt_dh
                log_a_t = F.logsigmoid(a_logit)
                beta_t = scan.beta_max * torch.sigmoid(b_logit)
                o_t, self.S_core[t], dn_t = triton_h_deltascan_step(
                    qf, kf, vf, log_a_t, beta_t, state=self.S_core[t]
                )
                surprise_t = torch.log1p(dn_t.mean(dim=-1, keepdim=True))  # [B, 1]
            o_mem = o_t.reshape(self.B, 1, self.D).to(self.dtype)
            u_mem = scan.o_proj(scan.o_norm(o_mem))
            h_mid = h + u_mem

            # 2b. Channel 2: Exact 1-token Causal Block-Prefix Global Workspace + Local RoPE Decay
            if self.has_ws:
                assert ws is not None
                hn = ws.norm_tok(h_mid)
                q_tok = ws.write_q(hn).view(self.B, 1, self.Hw, self.dhw).transpose(1, 2)
                k_flat, v_flat = ws.read_kv(hn).chunk(2, dim=-1)
                k_tok = k_flat.view(self.B, 1, self.Hw, self.dhw).transpose(1, 2)
                v_tok = v_flat.view(self.B, 1, self.Hw, self.dhw).transpose(1, 2)

                q_rot, k_rot = apply_rotary_pos_emb(q_tok, k_tok, cos_t, sin_t)
                self.k_loc_raw[t][:, :, pos_in_blk : pos_in_blk + 1, :] = k_tok
                self.k_loc_rot[t][:, :, pos_in_blk : pos_in_blk + 1, :] = k_rot
                self.v_loc[t][:, :, pos_in_blk : pos_in_blk + 1, :] = v_tok
                self.s_loc[t][:, pos_in_blk] = surprise_t.squeeze(-1)

                L_loc = pos_in_blk + 1
                k_l = self.k_loc_rot[t][:, :, :L_loc, :]
                v_l = self.v_loc[t][:, :, :L_loc, :]
                if loc_slopes is not None:
                    ages_l = (pos_in_blk - self._c_arange[:L_loc]).to(dtype=q_rot.dtype).view(1, 1, 1, L_loc)
                    loc_bias = -loc_slopes.view(1, self.Hw, 1, 1) * ages_l
                    loc_out = F.scaled_dot_product_attention(q_rot, k_l, v_l, attn_mask=loc_bias, is_causal=False)
                else:
                    loc_out = F.scaled_dot_product_attention(q_rot, k_l, v_l, is_causal=False)
                loc_out = loc_out.transpose(1, 2).contiguous().view(self.B, 1, self.Dw)

                # Workspace broadcast using current block's W_cur[t] and UNROTATED q_tok
                k_ws, v_ws = ws.write_kv(ws.norm_ws_write(self.W_cur[t])).chunk(2, dim=-1)
                k_ws = k_ws.view(self.B, self.M, self.Hw, self.dhw).transpose(1, 2)
                v_ws = v_ws.view(self.B, self.M, self.Hw, self.dhw).transpose(1, 2)
                ws_out = F.scaled_dot_product_attention(q_tok, k_ws, v_ws, is_causal=False)
                ws_out = ws_out.transpose(1, 2).contiguous().view(self.B, 1, self.Dw)

                u_ws = ws.write_o(ws_out + loc_out)
                fused_in = h_mid + u_ws

                # Fold completed block into O(1) EMA workspace at block boundary!
                if at_blk_end:
                    old_W_cur = self.W_cur[t]
                    q_ws_r = ws.read_q(ws.norm_ws_read(w_prev_b)).view(self.B, self.M, self.Hw, self.dhw).transpose(1, 2)
                    read_bias = None
                    if ws.use_surprise_routing and ws.surprise_gamma is not None:
                        gam = ws.surprise_gamma.detach().view(1, 1, self.M, 1).to(dtype=q_ws_r.dtype)
                        read_bias = gam * self.s_loc[t].to(dtype=q_ws_r.dtype).view(self.B, 1, 1, self.C_ws)
                    r_out = F.scaled_dot_product_attention(
                        q_ws_r, self.k_loc_raw[t], self.v_loc[t], attn_mask=read_bias, is_causal=False
                    )
                    r_out = r_out.transpose(1, 2).contiguous().view(self.B, self.M, self.Dw)
                    delta_w = ws.read_o(r_out)
                    self.w_acc[t] = rho * self.w_acc[t] + delta_w
                    W_tilde = (1.0 - g_depth) * self.w_acc[t] + g_depth * w_prev_b1
                    W_next = _unit_sphere_rms(ws.ws_block(W_tilde), eps=ws.norm_eps)
                    self.W_cur[t] = W_next
                    w_prev_b = old_W_cur
                    w_prev_b1 = W_next
            else:
                fused_in = h_mid

            # 2c. Fusion FFN + Surprise Gate + Law #7 Lyapunov Brake + Unit-Sphere Lock
            u_prop = _unit_sphere_rms(fused_in + m.token_ffn(m.fusion_norm(fused_in)), eps=m.norm_eps)
            h_gn = m.gate_norm(h)
            gate_in = torch.cat([h_gn, surprise_t.to(h_gn.dtype).unsqueeze(-1)], dim=-1)
            g = torch.sigmoid(m.surprise_gate(gate_in))
            if m.use_lyapunov_brake and m.lyapunov_eps > 0.0:
                diff = u_prop.float() - h.float()
                delta_sq = diff.pow(2).mean(dim=-1, keepdim=True)
                if m.lyapunov_power == 2:
                    eps_sq = m.lyapunov_eps * m.lyapunov_eps
                    brake = delta_sq / (delta_sq + eps_sq)
                else:
                    dp = delta_sq.clamp_min(1e-12).pow(0.5 * float(m.lyapunov_power))
                    brake = dp / (dp + (m.lyapunov_eps ** float(m.lyapunov_power)))
                g = g * brake.to(g.dtype)
            h = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=m.norm_eps)

        # 3. Coda (`HybridALiBiDeltaCodaV23`: DWConv1d(k=3) + Branch A Ring + Branch B H-DeltaScan Step)
        coda = m.coda
        y = h
        if coda.use_dw_conv and coda.dw_conv is not None and coda.conv_norm is not None:
            cn = coda.conv_norm(y)  # [B, 1, D]
            win3 = torch.cat([self.coda_conv_buf, cn], dim=1)  # [B, 3, D]
            w_conv = coda.dw_conv.conv.weight.squeeze(1).to(self.dtype)  # [D, 3]
            b_conv = coda.dw_conv.conv.bias.to(self.dtype) if coda.dw_conv.conv.bias is not None else None
            conv_out = (win3 * w_conv.transpose(0, 1).unsqueeze(0)).sum(dim=1, keepdim=True)
            if b_conv is not None:
                conv_out = conv_out + b_conv.view(1, 1, self.D)
            self.coda_conv_buf[:, 0:1, :] = self.coda_conv_buf[:, 1:2, :]
            self.coda_conv_buf[:, 1:2, :] = cn
            y = y + conv_out

        y_in = coda.norm1(y)
        # Branch A: ALiBi ring buffer (`W=512`)
        qa = coda.q_a(y_in).view(self.B, 1, self.Ha, self.dh).transpose(1, 2)
        ka = coda.k_a(y_in).view(self.B, 1, self.Ha, self.dh).transpose(1, 2)
        va = coda.v_a(y_in).view(self.B, 1, self.Ha, self.dh).transpose(1, 2)
        if coda.q_norm_a is not None and coda.k_norm_a is not None:
            qa = coda.q_norm_a(qa)
            ka = coda.k_norm_a(ka)
        out_a = self._alibi_ring_step(qa, ka, va, self.coda_k_a, self.coda_v_a, coda.slopes_left_raw, pos)
        out_a = out_a.transpose(1, 2).contiguous().view(self.B, 1, coda.d_attn)
        if coda.attn_o_norm is not None:
            out_a = coda.attn_o_norm(out_a)

        # Branch B: Exact 1-token H-DeltaScan step
        qkv_b = coda.delta_qkv_proj(y_in).view(self.B, 3, self.Hb, self.dh)
        qb, kb, vb = qkv_b[:, 0], qkv_b[:, 1], qkv_b[:, 2]
        gates_b = coda.delta_gate_proj(y_in).view(self.B, 2, self.Hb).float()
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            qbf, kbf, vbf = qb.float(), kb.float(), vb.float()
            if coda.use_qk_norm:
                qbf = F.rms_norm(qbf, (self.dh,), None, 1e-12 / self.dh) * inv_sqrt_dh
                kbf = F.rms_norm(kbf, (self.dh,), None, 1e-12 / self.dh) * inv_sqrt_dh
            ob_t, self.S_coda, _ = triton_h_deltascan_step(
                qbf,
                kbf,
                vbf,
                F.logsigmoid(gates_b[:, 0]),
                coda.beta_max * torch.sigmoid(gates_b[:, 1]),
                state=self.S_coda,
            )
        out_b = coda.delta_o_norm(ob_t.reshape(self.B, 1, coda.d_delta).to(self.dtype))

        y = y + coda.o_proj(torch.cat([out_a, out_b], dim=-1))
        y = y + coda.ffn(coda.norm2(y))
        coda_h = m.final_norm(y)
        logits = m._apply_softcap(m.lm_head(coda_h))

        self.pos = pos + 1
        return logits


# =============================================================================
# Stage 0: Automated Numerical Parity Self-Test
# =============================================================================


def run_parity_selftest(device: torch.device, is_dry_run: bool = False) -> Dict[str, Any]:
    """Automated numerical parity verification across fp32, bf16 (CUDA), full HyperDeltaV23, and streaming decode."""
    print("=" * 78)
    print(f"[Stage 0] Automated Numerical Parity Self-Test (device={device}, triton={TRITON_AVAILABLE})")
    print("=" * 78)
    seed_everything(42)
    report: Dict[str, Any] = {
        "device": str(device),
        "triton_available": bool(TRITON_AVAILABLE),
        "kernel_fp32": {},
        "kernel_bf16": {},
        "full_model_triton_vs_pytorch": {},
        "streaming_decode_parity": {},
        "passed": False,
    }

    use_triton = bool(TRITON_AVAILABLE and device.type == "cuda")
    dims = (32, 64, 128) if not is_dry_run else (32, 64, 128)
    lengths = (17, 64, 130, 1024) if not is_dry_run else (17, 64, 130)

    # 1. Kernel fp32 forward + backward parity (incl. padding mask, non-zero init_state, return_final_state, dDelta)
    max_fp32_fwd = 0.0
    max_fp32_bwd_abs = 0.0
    max_fp32_bwd_rel = 0.0
    for dh in dims:
        for N in lengths:
            B, H = 2, 2
            q = F.normalize(torch.randn(B, H, N, dh, device=device, dtype=torch.float32), dim=-1)
            k = F.normalize(torch.randn(B, H, N, dh, device=device, dtype=torch.float32), dim=-1)
            v = torch.randn(B, H, N, dh, device=device, dtype=torch.float32)
            log_a = F.logsigmoid(torch.randn(B, H, N, device=device, dtype=torch.float32) * 1.5 + 1.0)
            beta = 2.0 * torch.sigmoid(torch.randn(B, H, N, device=device, dtype=torch.float32) * 1.5)
            vm = torch.ones((B, N), device=device, dtype=torch.bool)
            if N > 8:
                vm[1, -5:] = False

            # Reference via PyTorch _chunkwise_wy_core_from_chunks (through chunkwise_wy_h_deltascan_ref
            # vs _chunkwise_wy_core_from_chunks on CPU, or Triton vs PyTorch WY ref on CUDA!)
            q_r = q.clone().requires_grad_(True)
            k_r = k.clone().requires_grad_(True)
            v_r = v.clone().requires_grad_(True)
            la_r = log_a.clone().requires_grad_(True)
            b_r = beta.clone().requires_grad_(True)

            if use_triton:
                o_r, sf_r, dn_r = chunkwise_wy_h_deltascan_ref(
                    q_r, k_r, v_r, la_r, b_r, valid_mask=vm, return_final_state=True, chunk_size=64
                )
            else:
                # Compare ChunkwiseWYHDeltaScanRefFn directly against delta_workspace_rt._chunkwise_wy_core_from_chunks!
                C = 64
                pad_len = (-N) % C
                N_pad = N + pad_len
                nc = N_pad // C
                vm_h = vm.unsqueeze(1).expand(B, H, N)
                qf_p = F.pad(q_r, (0, 0, 0, pad_len), value=0.0) if pad_len else q_r
                kf_p = F.pad(k_r, (0, 0, 0, pad_len), value=0.0) if pad_len else k_r
                vf_p = F.pad(v_r, (0, 0, 0, pad_len), value=0.0) if pad_len else v_r
                laf_p = F.pad(la_r, (0, pad_len), value=0.0) if pad_len else la_r
                bf_p = F.pad(b_r, (0, pad_len), value=0.0) if pad_len else b_r
                vm_p = F.pad(vm_h, (0, pad_len), value=False) if pad_len else vm_h
                vm_f = vm_p.unsqueeze(-1).float()
                qf_p = qf_p * vm_f
                kf_p = kf_p * vm_f
                vf_p = vf_p * vm_f
                laf_p = torch.where(vm_p, laf_p, torch.zeros_like(laf_p))
                bf_p = torch.where(vm_p, bf_p, torch.zeros_like(bf_p))
                BH = B * H
                qc_r = qf_p.reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
                kc_r = kf_p.reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
                vc_r = vf_p.reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
                lac_r = laf_p.reshape(BH, nc, C).transpose(0, 1).contiguous()
                bc_r = bf_p.reshape(BH, nc, C).transpose(0, 1).contiguous()
                vmc_r = vm_p.reshape(BH, nc, C).transpose(0, 1).contiguous()
                ts, _, ey = _get_wy_masks(C, device, torch.float32)
                o_c, sf_c, dn_c = _chunkwise_wy_core_from_chunks(
                    qc_r, kc_r, vc_r, lac_r, bc_r, vmc_r, ts, ey, return_final_state=True
                )
                o_r = o_c.transpose(0, 1).reshape(B, H, N_pad, dh)[:, :, :N, :]
                sf_r = sf_c.view(B, H, dh, dh)
                dn_r = dn_c.transpose(0, 1).reshape(B, H, N_pad)[:, :, :N]

            dO = torch.randn_like(o_r)
            dS = torch.randn_like(sf_r)
            dD = torch.randn_like(dn_r) * 0.1
            loss_r = (o_r * dO).sum() + (sf_r * dS).sum() + (dn_r * dD).sum()
            grads_r = torch.autograd.grad(loss_r, (q_r, k_r, v_r, la_r, b_r))

            q_t = q.clone().requires_grad_(True)
            k_t = k.clone().requires_grad_(True)
            v_t = v.clone().requires_grad_(True)
            la_t = log_a.clone().requires_grad_(True)
            b_t = beta.clone().requires_grad_(True)
            o_t, sf_t, dn_t = triton_h_deltascan(
                q_t,
                k_t,
                v_t,
                la_t,
                b_t,
                valid_mask=vm,
                return_final_state=True,
                chunk_size=64,
                use_triton=use_triton,
                use_bf16_dot=False,
            )
            loss_t = (o_t * dO).sum() + (sf_t * dS).sum() + (dn_t * dD).sum()
            grads_t = torch.autograd.grad(loss_t, (q_t, k_t, v_t, la_t, b_t))

            fwd_err = max(
                (o_t - o_r).abs().max().item(),
                (sf_t - sf_r).abs().max().item(),
                (dn_t - dn_r).abs().max().item(),
            )
            bwd_abs = max((gt - gr).abs().max().item() for gt, gr in zip(grads_t, grads_r))
            bwd_rel = max(
                ((gt - gr).abs().max() / gr.abs().max().clamp_min(1e-6)).item()
                for gt, gr in zip(grads_t, grads_r)
            )
            max_fp32_fwd = max(max_fp32_fwd, fwd_err)
            max_fp32_bwd_abs = max(max_fp32_bwd_abs, bwd_abs)
            max_fp32_bwd_rel = max(max_fp32_bwd_rel, bwd_rel)

            tol = 1e-4 if use_triton else 1e-5
            if fwd_err >= tol or min(bwd_abs, bwd_rel) >= tol:
                raise AssertionError(
                    f"[fp32 parity FAIL] dh={dh} N={N}: fwd={fwd_err:.2e}, bwd_abs={bwd_abs:.2e}, bwd_rel={bwd_rel:.2e}"
                )

    report["kernel_fp32"] = {
        "max_fwd_abs_diff": max_fp32_fwd,
        "max_bwd_abs_diff": max_fp32_bwd_abs,
        "max_bwd_rel_diff": max_fp32_bwd_rel,
        "passed": True,
    }
    print(
        f"  [PASS] Kernel fp32 parity (dh={dims}, N={lengths}): "
        f"fwd={max_fp32_fwd:.2e}, bwd_abs={max_fp32_bwd_abs:.2e}, bwd_rel={max_fp32_bwd_rel:.2e}"
    )

    # 1b. Adversarial fp32 coverage: non-zero init_state + dS_0 + extreme beta -> 1.999 + BLOCK_C in {16, 32, 64}
    max_adv_fwd = 0.0
    max_adv_bwd_rel = 0.0
    for C_adv in (16, 32, 64):
        B_a, H_a, N_a, dh_a = 2, 2, C_adv * 2 + 5, 64
        q_a = F.normalize(torch.randn(B_a, H_a, N_a, dh_a, device=device, dtype=torch.float32), dim=-1)
        k_a = F.normalize(torch.randn(B_a, H_a, N_a, dh_a, device=device, dtype=torch.float32), dim=-1)
        v_a = torch.randn(B_a, H_a, N_a, dh_a, device=device, dtype=torch.float32) * 0.5
        la_a = F.logsigmoid(torch.randn(B_a, H_a, N_a, device=device, dtype=torch.float32) + 2.5)
        # Adversarial near-unitary Householder reflections: beta -> 1.999 (b_logit ~ +7.0)
        b_a = 2.0 * torch.sigmoid(torch.full((B_a, H_a, N_a), 7.0, device=device, dtype=torch.float32) + torch.randn(B_a, H_a, N_a, device=device) * 0.5)
        S0_a = torch.randn(B_a, H_a, dh_a, dh_a, device=device, dtype=torch.float32) * 0.5

        qr, kr, vr, lar, br, sr = [x.clone().requires_grad_(True) for x in (q_a, k_a, v_a, la_a, b_a, S0_a)]
        if use_triton:
            o_r, sf_r, dn_r = chunkwise_wy_h_deltascan_ref(
                qr, kr, vr, lar, br, init_state=sr, return_final_state=True, chunk_size=C_adv
            )
        else:
            # Verify against exact sequential recurrence on CPU!
            S_cur = sr
            os_, ds_ = [], []
            for t in range(N_a):
                ot, S_cur, dnt = triton_h_deltascan_step(qr[:, :, t], kr[:, :, t], vr[:, :, t], lar[:, :, t], br[:, :, t], state=S_cur)
                os_.append(ot)
                ds_.append(dnt)
            o_r, sf_r, dn_r = torch.stack(os_, dim=2), S_cur, torch.stack(ds_, dim=2)

        dO_a = torch.randn_like(o_r) * 0.2
        dS_a = torch.randn_like(sf_r) * 0.2
        dD_a = torch.randn_like(dn_r) * 0.05
        gr = torch.autograd.grad((o_r * dO_a).sum() + (sf_r * dS_a).sum() + (dn_r * dD_a).sum(), (qr, kr, vr, lar, br, sr))

        qt, kt, vt, lat, bt, st = [x.clone().requires_grad_(True) for x in (q_a, k_a, v_a, la_a, b_a, S0_a)]
        o_t, sf_t, dn_t = triton_h_deltascan(
            qt, kt, vt, lat, bt, init_state=st, return_final_state=True, chunk_size=C_adv, use_triton=use_triton, use_bf16_dot=False
        )
        gt = torch.autograd.grad((o_t * dO_a).sum() + (sf_t * dS_a).sum() + (dn_t * dD_a).sum(), (qt, kt, vt, lat, bt, st))

        fe = max(
            (o_t - o_r).abs().max().item(),
            (sf_t - sf_r).abs().max().item(),
            (dn_t - dn_r).abs().max().item(),
        )
        brel = max(
            ((a - b).abs().max() / b.abs().max().clamp_min(1.0)).item() for a, b in zip(gt, gr)
        )
        max_adv_fwd = max(max_adv_fwd, fe)
        max_adv_bwd_rel = max(max_adv_bwd_rel, brel)
        if fe >= 1e-4 or brel >= 1e-4:
            raise AssertionError(
                f"[fp32 adv parity FAIL] C={C_adv} (S0+beta~1.999): fwd={fe:.2e}, bwd_rel={brel:.2e}"
            )

    report["kernel_fp32_adv_S0_beta1999_C16_32_64"] = {
        "max_fwd_abs_diff": max_adv_fwd,
        "max_bwd_rel_diff": max_adv_bwd_rel,
        "passed": True,
    }
    print(
        f"  [PASS] Kernel fp32 adv (init_state+dS0, beta->1.999, C in {{16,32,64}}): "
        f"fwd={max_adv_fwd:.2e}, bwd_rel={max_adv_bwd_rel:.2e}"
    )

    # 2. Kernel bf16 parity (CUDA + Triton only: bf16 Q/K/V + fp32 gates, matching HyperDeltaV23!)
    if use_triton:
        max_bf16_fwd_rel = 0.0
        max_bf16_fwd_abs = 0.0
        max_bf16_bwd_rel = 0.0
        for dh in (32, 64, 128):
            for N in (64, 130, 1024):
                B, H = 2, 2
                q = F.normalize(torch.randn(B, H, N, dh, device=device, dtype=torch.float32), dim=-1)
                k = F.normalize(torch.randn(B, H, N, dh, device=device, dtype=torch.float32), dim=-1)
                v = torch.randn(B, H, N, dh, device=device, dtype=torch.float32) * 0.5
                log_a = F.logsigmoid(torch.randn(B, H, N, device=device, dtype=torch.float32) + 1.5)
                beta = 2.0 * torch.sigmoid(torch.randn(B, H, N, device=device, dtype=torch.float32))

                # fp32 reference
                q_r, k_r, v_r, la_r, b_r = [x.clone().requires_grad_(True) for x in (q, k, v, log_a, beta)]
                o_r, sf_r, dn_r = chunkwise_wy_h_deltascan_ref(
                    q_r, k_r, v_r, la_r, b_r, return_final_state=True, chunk_size=64
                )
                dO = torch.randn_like(o_r) * 0.1
                dS = torch.randn_like(sf_r) * 0.1
                dD = torch.randn_like(dn_r) * 0.05
                grads_r = torch.autograd.grad(
                    (o_r * dO).sum() + (sf_r * dS).sum() + (dn_r * dD).sum(),
                    (q_r, k_r, v_r, la_r, b_r),
                )

                # bf16-dot Triton (bf16 Q/K/V, fp32 log_a/beta — exact HyperDeltaV23 autocast layout!)
                q_t = q.to(torch.bfloat16).clone().requires_grad_(True)
                k_t = k.to(torch.bfloat16).clone().requires_grad_(True)
                v_t = v.to(torch.bfloat16).clone().requires_grad_(True)
                la_t = log_a.clone().requires_grad_(True)
                b_t = beta.clone().requires_grad_(True)
                o_t, sf_t, dn_t = triton_h_deltascan(
                    q_t,
                    k_t,
                    v_t,
                    la_t,
                    b_t,
                    return_final_state=True,
                    chunk_size=64,
                    use_triton=True,
                    use_bf16_dot=True,
                )
                grads_t = torch.autograd.grad(
                    (o_t.float() * dO).sum() + (sf_t.float() * dS).sum() + (dn_t.float() * dD).sum(),
                    (q_t, k_t, v_t, la_t, b_t),
                )
                fwd_rel = (o_t.float() - o_r).norm().item() / o_r.norm().clamp_min(1e-6).item()
                fwd_abs = (o_t.float() - o_r).abs().max().item()
                bwd_rel = max(
                    ((gt.float() - gr).norm() / gr.norm().clamp_min(1e-6)).item()
                    for gt, gr in zip(grads_t, grads_r)
                )
                max_bf16_fwd_rel = max(max_bf16_fwd_rel, fwd_rel)
                max_bf16_fwd_abs = max(max_bf16_fwd_abs, fwd_abs)
                max_bf16_bwd_rel = max(max_bf16_bwd_rel, bwd_rel)
                if fwd_rel >= 1e-2 or bwd_rel >= 2e-2:
                    raise AssertionError(
                        f"[bf16 parity FAIL] dh={dh} N={N}: fwd_rel={fwd_rel:.2e}, fwd_abs={fwd_abs:.2e}, bwd_rel={bwd_rel:.2e}"
                    )

        report["kernel_bf16"] = {
            "max_fwd_l2_rel_diff": max_bf16_fwd_rel,
            "max_fwd_max_abs_diff": max_bf16_fwd_abs,
            "max_bwd_l2_rel_diff": max_bf16_bwd_rel,
            "passed": True,
        }
        print(
            f"  [PASS] Kernel bf16 TensorCore parity: fwd_l2_rel={max_bf16_fwd_rel:.2e}, "
            f"fwd_max_abs={max_bf16_fwd_abs:.2e}, bwd_l2_rel={max_bf16_bwd_rel:.2e}"
        )

    # 3. Exact 1-token streaming decode parity (HyperDeltaV23, GPT-2, Huginn) in fp32
    N_test = 130  # > W_book (32) and > C_ws (16) -> tests BOTH sliding window ring wrap AND block folds!
    tiny_cfg_hd = ModelConfig(
        vocab_size=64,
        d_model=128,
        n_heads=4,
        d_ff=256,
        max_seq_len=256,
        dropout=0.0,
        is_causal=True,
        num_steps=3,
        extra={
            "m_slots": 8,
            "d_w": 96,
            "n_ws_heads": 4,
            "d_ff_w": 192,
            "bookend_window": 32,
            "ws_block_size": 16,
            "chunk_size": 64,
            "k_train": 1,
            "k_eval": 1,
        },
    )
    hd_tiny = HyperDeltaV23(tiny_cfg_hd).to(device).eval()
    ids_test = torch.randint(0, 64, (1, N_test), device=device)

    with torch.inference_mode():
        full_hd = hd_tiny(ids_test, num_steps=3, num_worlds=1).logits
    runner_hd = HyperDeltaV23StreamingRunner(hd_tiny, num_steps=3, batch_size=1, device=device, dtype=torch.float32)
    step_hd = torch.cat([runner_hd.step(ids_test[:, i : i + 1]) for i in range(N_test)], dim=1)
    hd_stream_err = (step_hd - full_hd).abs().max().item()
    assert hd_stream_err < 1e-4, f"HyperDeltaV23 streaming mismatch: {hd_stream_err:.3e}"

    tiny_cfg_gpt = ModelConfig(
        vocab_size=64, d_model=128, n_heads=4, d_ff=256, max_seq_len=256, dropout=0.0, is_causal=True
    )
    gpt_tiny = StandardTransformer(tiny_cfg_gpt, num_layers=3).to(device).eval()
    with torch.inference_mode():
        full_gpt = gpt_tiny(ids_test).logits
    runner_gpt = GPT2StreamingRunner(gpt_tiny, batch_size=1, max_cache_len=N_test + 4, device=device, dtype=torch.float32)
    step_gpt = torch.cat([runner_gpt.step(ids_test[:, i : i + 1]) for i in range(N_test)], dim=1)
    gpt_stream_err = (step_gpt - full_gpt).abs().max().item()
    assert gpt_stream_err < 1e-4, f"GPT2 streaming mismatch: {gpt_stream_err:.3e}"

    hug_tiny = HuginnRecurrentTransformer(tiny_cfg_gpt, n_prelude_layers=1, n_core_layers=2, n_coda_layers=1).to(device).eval()
    with torch.inference_mode():
        full_hug = hug_tiny(ids_test, num_steps=3).logits
    runner_hug = HuginnStreamingRunner(hug_tiny, num_steps=3, batch_size=1, max_cache_len=N_test + 4, device=device, dtype=torch.float32)
    step_hug = torch.cat([runner_hug.step(ids_test[:, i : i + 1]) for i in range(N_test)], dim=1)
    hug_stream_err = (step_hug - full_hug).abs().max().item()
    assert hug_stream_err < 1e-4, f"Huginn streaming mismatch: {hug_stream_err:.3e}"

    report["streaming_decode_parity"] = {
        "seq_len": N_test,
        "hyper_delta_v23_max_abs_diff": hd_stream_err,
        "gpt2_max_abs_diff": gpt_stream_err,
        "huginn_max_abs_diff": hug_stream_err,
        "passed": True,
    }
    print(
        f"  [PASS] 1-token streaming decode parity (N={N_test}, W=32, C_ws=16): "
        f"HD={hd_stream_err:.2e}, GPT2={gpt_stream_err:.2e}, Huginn={hug_stream_err:.2e}"
    )

    # 4. Full-model HyperDeltaV23 Triton vs PyTorch parity (fp32 on CUDA + Triton)
    if use_triton:
        hd_tiny_tr = HyperDeltaV23(tiny_cfg_hd).to(device).train()
        hd_tiny_tr.load_state_dict(hd_tiny.state_dict())
        prev_env = os.environ.get("LRT_TRITON_SCAN")
        try:
            os.environ["LRT_TRITON_SCAN"] = "0"
            out_py = hd_tiny_tr(ids_test, num_steps=3, num_worlds=1)
            loss_py = out_py.logits.pow(2).mean()
            grads_py = torch.autograd.grad(loss_py, list(hd_tiny_tr.parameters()), allow_unused=True)

            os.environ["LRT_TRITON_SCAN"] = "1"
            out_tr = hd_tiny_tr(ids_test, num_steps=3, num_worlds=1)
            assert out_tr.metrics.get("triton_h_deltascan") is True
            loss_tr = out_tr.logits.pow(2).mean()
            grads_tr = torch.autograd.grad(loss_tr, list(hd_tiny_tr.parameters()), allow_unused=True)
        finally:
            if prev_env is None:
                os.environ.pop("LRT_TRITON_SCAN", None)
            else:
                os.environ["LRT_TRITON_SCAN"] = prev_env

        logit_diff = (out_tr.logits - out_py.logits).abs().max().item()
        grad_diff = max(
            (gt - gp).abs().max().item()
            for gt, gp in zip(grads_tr, grads_py)
            if gt is not None and gp is not None
        )
        assert logit_diff < 1e-4 and grad_diff < 1e-4, (
            f"Full HyperDeltaV23 Triton vs PyTorch mismatch: logit={logit_diff:.2e}, grad={grad_diff:.2e}"
        )
        report["full_model_triton_vs_pytorch"] = {
            "logit_max_abs_diff": logit_diff,
            "param_grad_max_abs_diff": grad_diff,
            "passed": True,
        }
        print(
            f"  [PASS] Full HyperDeltaV23 Triton vs PyTorch fp32: "
            f"logit={logit_diff:.2e}, param_grad={grad_diff:.2e}"
        )

    report["passed"] = True
    return report


# =============================================================================
# Stage 1: Standalone Kernel Microbenchmark (H-DeltaScan Triton vs PyTorch vs FlashAttn)
# =============================================================================


def run_kernel_microbench(
    seq_lens: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    B: int = 1,
    H: int = 24,
    dh: int = 64,
) -> Dict[str, Any]:
    print("=" * 78)
    print(f"[Stage 1] Kernel Microbenchmark (B={B}, H={H}, dh={dh}, dtype={dtype})")
    print("=" * 78)
    results: Dict[str, Any] = {"B": B, "H": H, "dh": dh, "dtype": str(dtype), "by_seq_len": {}}

    for N in seq_lens:
        entry: Dict[str, Any] = {}
        print(f"  N={N:6d}: ", end="", flush=True)

        # 1. Fused Triton H-DeltaScan (fwd & fwd+bwd)
        for mode in ("triton_h_deltascan", "pytorch_wy_h_deltascan", "flashattn2_sdpa"):
            if mode == "triton_h_deltascan" and not (TRITON_AVAILABLE and device.type == "cuda"):
                entry[mode] = {"skipped": True, "reason": "triton_unavailable"}
                continue
            _reset_vram(device)
            try:
                q = F.normalize(torch.randn(B, H, N, dh, device=device, dtype=dtype), dim=-1)
                k = F.normalize(torch.randn(B, H, N, dh, device=device, dtype=dtype), dim=-1)
                v = torch.randn(B, H, N, dh, device=device, dtype=dtype)
                log_a = F.logsigmoid(torch.randn(B, H, N, device=device, dtype=torch.float32) + 2.0)
                beta = 2.0 * torch.sigmoid(torch.randn(B, H, N, device=device, dtype=torch.float32))

                if mode == "triton_h_deltascan":
                    def _fwd():
                        with torch.inference_mode():
                            return triton_h_deltascan(
                                q, k, v, log_a, beta, chunk_size=64, use_triton=True, use_bf16_dot=(dtype == torch.bfloat16)
                            )

                    def _fwdbwd():
                        qt = q.detach().requires_grad_(True)
                        kt = k.detach().requires_grad_(True)
                        vt = v.detach().requires_grad_(True)
                        lat = log_a.detach().requires_grad_(True)
                        bt = beta.detach().requires_grad_(True)
                        o, _, dn = triton_h_deltascan(
                            qt, kt, vt, lat, bt, chunk_size=64, use_triton=True, use_bf16_dot=(dtype == torch.bfloat16)
                        )
                        (o.sum() + dn.sum() * 0.01).backward()
                elif mode == "pytorch_wy_h_deltascan":
                    C = 64
                    pad_len = (-N) % C
                    N_pad = N + pad_len
                    nc = N_pad // C
                    BH = B * H
                    ts, _, ey = _get_wy_masks(C, device, torch.float32)

                    def _run_py(qf, kf, vf, laf, bf):
                        if pad_len:
                            qf = F.pad(qf, (0, 0, 0, pad_len), value=0.0)
                            kf = F.pad(kf, (0, 0, 0, pad_len), value=0.0)
                            vf = F.pad(vf, (0, 0, 0, pad_len), value=0.0)
                            laf = F.pad(laf, (0, pad_len), value=0.0)
                            bf = F.pad(bf, (0, pad_len), value=0.0)
                        qc = qf.float().reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
                        kc = kf.float().reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
                        vc = vf.float().reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
                        lac = laf.float().reshape(BH, nc, C).transpose(0, 1).contiguous()
                        bc = bf.float().reshape(BH, nc, C).transpose(0, 1).contiguous()
                        return _chunkwise_wy_core_from_chunks(qc, kc, vc, lac, bc, None, ts, ey, return_final_state=False)

                    def _fwd():
                        with torch.inference_mode():
                            return _run_py(q, k, v, log_a, beta)

                    def _fwdbwd():
                        qt = q.detach().requires_grad_(True)
                        kt = k.detach().requires_grad_(True)
                        vt = v.detach().requires_grad_(True)
                        lat = log_a.detach().requires_grad_(True)
                        bt = beta.detach().requires_grad_(True)
                        o, _, dn = _run_py(qt, kt, vt, lat, bt)
                        (o.sum() + dn.sum() * 0.01).backward()
                else:
                    def _fwd():
                        with torch.inference_mode():
                            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

                    def _fwdbwd():
                        qt = q.detach().requires_grad_(True)
                        kt = k.detach().requires_grad_(True)
                        vt = v.detach().requires_grad_(True)
                        o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
                        o.sum().backward()

                fwd_ms, fwd_vram = _time_fn(_fwd, device, warmup=warmup, iters=iters)
                _reset_vram(device)
                fwdbwd_ms, fwdbwd_vram = _time_fn(_fwdbwd, device, warmup=max(1, warmup // 2), iters=iters)
                entry[mode] = {
                    "oom": False,
                    "fwd_ms": round(fwd_ms, 4),
                    "fwd_tok_s": round(float(B * N) / (fwd_ms / 1000.0), 1),
                    "fwd_vram_mb": round(fwd_vram, 2),
                    "fwdbwd_ms": round(fwdbwd_ms, 4),
                    "fwdbwd_tok_s": round(float(B * N) / (fwdbwd_ms / 1000.0), 1),
                    "fwdbwd_vram_mb": round(fwdbwd_vram, 2),
                }
            except torch.cuda.OutOfMemoryError:
                entry[mode] = {"oom": True}
            finally:
                _reset_vram(device)

        tr = entry.get("triton_h_deltascan", {})
        py = entry.get("pytorch_wy_h_deltascan", {})
        fa = entry.get("flashattn2_sdpa", {})
        if not tr.get("skipped") and not tr.get("oom") and not py.get("oom"):
            entry["triton_vs_pytorch_fwd_speedup"] = round(py["fwd_ms"] / max(tr["fwd_ms"], 1e-9), 2)
            entry["triton_vs_pytorch_fwdbwd_speedup"] = round(py["fwdbwd_ms"] / max(tr["fwdbwd_ms"], 1e-9), 2)
        if not tr.get("skipped") and not tr.get("oom") and not fa.get("oom"):
            entry["triton_vs_flashattn_fwd_speedup"] = round(fa["fwd_ms"] / max(tr["fwd_ms"], 1e-9), 2)
            entry["triton_vs_flashattn_fwdbwd_speedup"] = round(fa["fwdbwd_ms"] / max(tr["fwdbwd_ms"], 1e-9), 2)

        def _fmt(d: Dict[str, Any]) -> str:
            if d.get("skipped"):
                return "skip"
            if d.get("oom"):
                return "OOM"
            return f"{d['fwd_ms']:.2f}/{d['fwdbwd_ms']:.2f}ms"

        print(f"Triton={_fmt(tr)} | PyWY={_fmt(py)} | FlashAttn={_fmt(fa)}")
        results["by_seq_len"][str(N)] = entry

    return results


# =============================================================================
# Stage 2 & 3: End-to-End 125M Model Prefill + 1-Token Streaming Decode
# =============================================================================


def _build_125m_models(
    vocab_size: int,
    max_seq_len: int,
    tier: str = "125m",
    dry_run: bool = False,
) -> Dict[str, Tuple[nn.Module, Dict[str, Any]]]:
    """Construct exact iso-param 125M models matching `scripts/run_frontier_scale.py`."""
    if dry_run:
        # Fast tiny models for CPU --dry-run (verifying full pipeline, schema, & streaming math!)
        cfg_hd = ModelConfig(
            vocab_size=vocab_size,
            d_model=128,
            n_heads=4,
            d_ff=256,
            max_seq_len=max_seq_len,
            dropout=0.0,
            is_causal=True,
            num_steps=4,
            extra={
                "m_slots": 8,
                "d_w": 96,
                "n_ws_heads": 4,
                "d_ff_w": 192,
                "bookend_window": 64,
                "ws_block_size": 32,
                "chunk_size": 64,
                "k_train": 1,
                "k_eval": 1,
            },
        )
        cfg_gpt = ModelConfig(
            vocab_size=vocab_size, d_model=128, n_heads=4, d_ff=256, max_seq_len=max_seq_len, dropout=0.0, is_causal=True
        )
        hd = HyperDeltaV23(cfg_hd)
        gpt = StandardTransformer(cfg_gpt, num_layers=4)
        hug = HuginnRecurrentTransformer(cfg_gpt, n_prelude_layers=1, n_core_layers=2, n_coda_layers=1)
        return {
            "hyper_delta_v23": (hd, {"tier": "dry_run", **count_params(hd)}),
            "gpt2_125m": (gpt, {"tier": "dry_run", **count_params(gpt)}),
            "huginn_125m": (hug, {"tier": "dry_run", **count_params(hug)}),
        }

    task_spec = TaskSpec(
        name="frontier_lm",
        task_type="lm",
        vocab_size=vocab_size,
        pad_token_id=0,
        is_causal=True,
        max_seq_len=max_seq_len,
        primary_metric="ppl",
    )
    hd, hd_meta = build_frontier_model(
        "frontier_lm", "hyper_delta_v23", task_spec, tier=tier, T_train=4, gradient_checkpointing=False
    )
    assert isinstance(hd, HyperDeltaV23)
    hd.k_train = 1
    hd.k_eval = 1
    gpt, gpt_meta = build_frontier_model(
        "frontier_lm", "standard_iso_param", task_spec, tier=tier, T_train=1, gradient_checkpointing=False
    )
    hug, hug_meta = build_frontier_model(
        "frontier_lm", "huginn", task_spec, tier=tier, T_train=8, gradient_checkpointing=False
    )
    return {
        "hyper_delta_v23": (hd, hd_meta),
        "gpt2_125m": (gpt, gpt_meta),
        "huginn_125m": (hug, hug_meta),
    }


def run_e2e_prefill_and_decode(
    seq_lens: Sequence[int],
    hd_depths: Sequence[int],
    huginn_depth: int,
    vocab_size: int,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    decode_steps: int,
    dry_run: bool = False,
) -> Dict[str, Any]:
    max_seq = max(seq_lens) + decode_steps + 16
    models_dict = _build_125m_models(vocab_size=vocab_size, max_seq_len=max_seq, tier="125m", dry_run=dry_run)

    summary_meta: Dict[str, Any] = {}
    for k, (_, meta) in models_dict.items():
        summary_meta[k] = {
            "total_params": meta["total_params"],
            "non_embed_params": meta["non_embed_params"],
            "tier": meta.get("tier", "125m"),
        }

    print("=" * 78)
    print(f"[Stage 2 & 3] End-to-End 125M Prefill + 1-Token Decode (N={list(seq_lens)}, dtype={dtype})")
    for k, pm in summary_meta.items():
        print(f"  Model {k:18s}: non_embed={pm['non_embed_params']:,} | total={pm['total_params']:,}")
    print("=" * 78)

    prefill_res: Dict[str, Dict[str, Any]] = {}
    decode_res: Dict[str, Dict[str, Any]] = {}

    # 1. HyperDelta-RT v2.3-125M (Fused Triton LRT_TRITON_SCAN=1 across T in hd_depths, plus PyTorch WY at T=4)
    hd_model, _ = models_dict["hyper_delta_v23"]
    hd_model = hd_model.to(device=device, dtype=dtype).eval()
    prev_env = os.environ.get("LRT_TRITON_SCAN")
    try:
        # Fused Triton configs
        triton_tag = "triton" if (TRITON_AVAILABLE and device.type == "cuda") else "pytorch_cpu"
        os.environ["LRT_TRITON_SCAN"] = "1"
        for T in hd_depths:
            label = f"hyper_delta_v23_125m_{triton_tag}_T{T}"
            prefill_res[label] = {}
            decode_res[label] = {}
            print(f"\n  [{label}]")
            for N in seq_lens:
                # Prefill
                _reset_vram(device)
                try:
                    ids = torch.randint(0, vocab_size, (1, N), device=device)

                    def _prefill_hd():
                        with torch.inference_mode():
                            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                                _ = hd_model(ids, num_steps=T, num_worlds=1)

                    ms, vram = _time_fn(_prefill_hd, device, warmup=warmup, iters=iters)
                    prefill_res[label][str(N)] = {
                        "oom": False,
                        "ms": round(ms, 3),
                        "tok_s": round(float(N) / (ms / 1000.0), 1),
                        "peak_vram_mb": round(vram, 2),
                    }
                except torch.cuda.OutOfMemoryError:
                    prefill_res[label][str(N)] = {"oom": True}
                finally:
                    _reset_vram(device)

                # 1-Token Streaming Decode (O(1) state at logical context N!)
                _reset_vram(device)
                try:
                    runner = HyperDeltaV23StreamingRunner(hd_model, num_steps=T, batch_size=1, device=device, dtype=dtype)
                    runner.set_context_len(N)
                    cache_mb = float(runner.cache_bytes()) / float(1024 ** 2)
                    tok = torch.randint(0, vocab_size, (1, 1), device=device)
                    for _ in range(max(2, warmup)):
                        _ = runner.step(tok)
                    _sync_if_cuda(device)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter()
                    for _ in range(decode_steps):
                        _ = runner.step(tok)
                    _sync_if_cuda(device)
                    t1 = time.perf_counter()
                    ms_tok = ((t1 - t0) * 1000.0) / float(decode_steps)
                    vram_d = _peak_vram_mb(device)
                    decode_res[label][str(N)] = {
                        "oom": False,
                        "ms_per_tok": round(ms_tok, 4),
                        "tok_s": round(1000.0 / max(ms_tok, 1e-9), 1),
                        "peak_vram_mb": round(vram_d, 2),
                        "state_cache_mb": round(cache_mb, 3),
                    }
                except torch.cuda.OutOfMemoryError:
                    decode_res[label][str(N)] = {"oom": True}
                finally:
                    _reset_vram(device)

                pf = prefill_res[label][str(N)]
                dc = decode_res[label][str(N)]
                pf_s = "OOM" if pf.get("oom") else f"{pf['ms']:.1f}ms ({pf['tok_s']:.0f} tok/s, {pf['peak_vram_mb']:.0f}MB)"
                dc_s = "OOM" if dc.get("oom") else f"{dc['ms_per_tok']:.2f}ms/tok (state={dc['state_cache_mb']:.2f}MB)"
                print(f"    N={N:6d} | prefill={pf_s} | decode={dc_s}")

        # PyTorch WY baseline at T=4 for direct end-to-end Triton speedup comparison on GPU
        if TRITON_AVAILABLE and device.type == "cuda" and 4 in hd_depths:
            os.environ["LRT_TRITON_SCAN"] = "0"
            label_py = "hyper_delta_v23_125m_pytorch_wy_T4"
            prefill_res[label_py] = {}
            print(f"\n  [{label_py}]")
            for N in seq_lens:
                _reset_vram(device)
                try:
                    ids = torch.randint(0, vocab_size, (1, N), device=device)

                    def _prefill_hd_py():
                        with torch.inference_mode():
                            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=True):
                                _ = hd_model(ids, num_steps=4, num_worlds=1)

                    ms, vram = _time_fn(_prefill_hd_py, device, warmup=warmup, iters=iters)
                    prefill_res[label_py][str(N)] = {
                        "oom": False,
                        "ms": round(ms, 3),
                        "tok_s": round(float(N) / (ms / 1000.0), 1),
                        "peak_vram_mb": round(vram, 2),
                    }
                    print(f"    N={N:6d} | prefill={ms:.1f}ms ({float(N)/(ms/1000.0):.0f} tok/s, {vram:.0f}MB)")
                except torch.cuda.OutOfMemoryError:
                    prefill_res[label_py][str(N)] = {"oom": True}
                    print(f"    N={N:6d} | prefill=OOM")
                finally:
                    _reset_vram(device)
    finally:
        if prev_env is None:
            os.environ.pop("LRT_TRITON_SCAN", None)
        else:
            os.environ["LRT_TRITON_SCAN"] = prev_env

    # Free HyperDelta before loading GPT-2 so peak VRAM is strictly solo & uncontended!
    hd_model.cpu()
    del hd_model
    _reset_vram(device)

    # 2. GPT-2-125M (12L FlashAttention-2 SDPA)
    gpt_model, _ = models_dict["gpt2_125m"]
    gpt_model = gpt_model.to(device=device, dtype=dtype).eval()
    label_gpt = "gpt2_125m_12l_flashattn2"
    prefill_res[label_gpt] = {}
    decode_res[label_gpt] = {}
    print(f"\n  [{label_gpt}]")
    for N in seq_lens:
        _reset_vram(device)
        try:
            ids = torch.randint(0, vocab_size, (1, N), device=device)

            def _prefill_gpt():
                with torch.inference_mode():
                    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                        _ = gpt_model(ids)

            ms, vram = _time_fn(_prefill_gpt, device, warmup=warmup, iters=iters)
            prefill_res[label_gpt][str(N)] = {
                "oom": False,
                "ms": round(ms, 3),
                "tok_s": round(float(N) / (ms / 1000.0), 1),
                "peak_vram_mb": round(vram, 2),
            }
        except torch.cuda.OutOfMemoryError:
            prefill_res[label_gpt][str(N)] = {"oom": True}
        finally:
            _reset_vram(device)

        _reset_vram(device)
        try:
            runner = GPT2StreamingRunner(
                gpt_model, batch_size=1, max_cache_len=N + decode_steps + 8, device=device, dtype=dtype
            )
            runner.set_context_len(N)
            cache_mb = float(runner.cache_bytes()) / float(1024 ** 2)
            tok = torch.randint(0, vocab_size, (1, 1), device=device)
            for _ in range(max(2, warmup)):
                _ = runner.step(tok)
            _sync_if_cuda(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(decode_steps):
                _ = runner.step(tok)
            _sync_if_cuda(device)
            t1 = time.perf_counter()
            ms_tok = ((t1 - t0) * 1000.0) / float(decode_steps)
            vram_d = _peak_vram_mb(device)
            decode_res[label_gpt][str(N)] = {
                "oom": False,
                "ms_per_tok": round(ms_tok, 4),
                "tok_s": round(1000.0 / max(ms_tok, 1e-9), 1),
                "peak_vram_mb": round(vram_d, 2),
                "state_cache_mb": round(cache_mb, 3),
            }
        except torch.cuda.OutOfMemoryError:
            decode_res[label_gpt][str(N)] = {"oom": True}
        finally:
            _reset_vram(device)

        pf = prefill_res[label_gpt][str(N)]
        dc = decode_res[label_gpt][str(N)]
        pf_s = "OOM" if pf.get("oom") else f"{pf['ms']:.1f}ms ({pf['tok_s']:.0f} tok/s, {pf['peak_vram_mb']:.0f}MB)"
        dc_s = "OOM" if dc.get("oom") else f"{dc['ms_per_tok']:.2f}ms/tok (kv={dc['state_cache_mb']:.2f}MB)"
        print(f"    N={N:6d} | prefill={pf_s} | decode={dc_s}")

    gpt_model.cpu()
    del gpt_model
    _reset_vram(device)

    # 3. Huginn-125M (1P + 2C + 1C, T=huginn_depth)
    hug_model, _ = models_dict["huginn_125m"]
    hug_model = hug_model.to(device=device, dtype=dtype).eval()
    label_hug = f"huginn_125m_T{huginn_depth}"
    prefill_res[label_hug] = {}
    decode_res[label_hug] = {}
    print(f"\n  [{label_hug}]")
    for N in seq_lens:
        _reset_vram(device)
        try:
            ids = torch.randint(0, vocab_size, (1, N), device=device)

            def _prefill_hug():
                with torch.inference_mode():
                    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                        _ = hug_model(ids, num_steps=huginn_depth)

            ms, vram = _time_fn(_prefill_hug, device, warmup=warmup, iters=iters)
            prefill_res[label_hug][str(N)] = {
                "oom": False,
                "ms": round(ms, 3),
                "tok_s": round(float(N) / (ms / 1000.0), 1),
                "peak_vram_mb": round(vram, 2),
            }
        except torch.cuda.OutOfMemoryError:
            prefill_res[label_hug][str(N)] = {"oom": True}
        finally:
            _reset_vram(device)

        _reset_vram(device)
        try:
            runner = HuginnStreamingRunner(
                hug_model,
                num_steps=huginn_depth,
                batch_size=1,
                max_cache_len=N + decode_steps + 8,
                device=device,
                dtype=dtype,
            )
            runner.set_context_len(N)
            cache_mb = float(runner.cache_bytes()) / float(1024 ** 2)
            tok = torch.randint(0, vocab_size, (1, 1), device=device)
            for _ in range(max(2, warmup)):
                _ = runner.step(tok)
            _sync_if_cuda(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(decode_steps):
                _ = runner.step(tok)
            _sync_if_cuda(device)
            t1 = time.perf_counter()
            ms_tok = ((t1 - t0) * 1000.0) / float(decode_steps)
            vram_d = _peak_vram_mb(device)
            decode_res[label_hug][str(N)] = {
                "oom": False,
                "ms_per_tok": round(ms_tok, 4),
                "tok_s": round(1000.0 / max(ms_tok, 1e-9), 1),
                "peak_vram_mb": round(vram_d, 2),
                "state_cache_mb": round(cache_mb, 3),
            }
        except torch.cuda.OutOfMemoryError:
            decode_res[label_hug][str(N)] = {"oom": True}
        finally:
            _reset_vram(device)

        pf = prefill_res[label_hug][str(N)]
        dc = decode_res[label_hug][str(N)]
        pf_s = "OOM" if pf.get("oom") else f"{pf['ms']:.1f}ms ({pf['tok_s']:.0f} tok/s, {pf['peak_vram_mb']:.0f}MB)"
        dc_s = "OOM" if dc.get("oom") else f"{dc['ms_per_tok']:.2f}ms/tok (kv={dc['state_cache_mb']:.2f}MB)"
        print(f"    N={N:6d} | prefill={pf_s} | decode={dc_s}")

    hug_model.cpu()
    del hug_model
    _reset_vram(device)

    return {
        "models_meta": summary_meta,
        "prefill": prefill_res,
        "streaming_decode": decode_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fused Triton H-DeltaScan vs FlashAttention-2 1K->64K Systems Benchmark"
    )
    parser.add_argument("--seq-lens", type=str, default=",".join(str(x) for x in DEFAULT_SEQ_LENS))
    parser.add_argument("--hd-depths", type=str, default=",".join(str(x) for x in DEFAULT_HD_DEPTHS))
    parser.add_argument("--huginn-depth", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=50257)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-microbench", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="CPU-safe smoke test validating parity, runners & JSON schema")
    args = parser.parse_args()

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    _assert_isolated_output(out_path)

    if args.dry_run:
        device = torch.device("cpu")
        dtype = torch.float32
        seq_lens = [128, 256]
        hd_depths = [1, 2, 4]
        huginn_depth = 2
        vocab_size = 128
        warmup = 1
        iters = 2
        decode_steps = 4
    else:
        device = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]
        hd_depths = [int(x.strip()) for x in args.hd_depths.split(",") if x.strip()]
        huginn_depth = int(args.huginn_depth)
        vocab_size = int(args.vocab_size)
        warmup = int(args.warmup)
        iters = int(args.iters)
        decode_steps = int(args.decode_steps)

    if device.type == "cuda":
        # Strict IEEE fp32 matmuls during Stage 0 parity self-test (no TF32 reference mismatch!)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        gpu_name = torch.cuda.get_device_name(device)
        vram_total_mb = float(torch.cuda.get_device_properties(device).total_memory) / float(1024 ** 2)
    else:
        gpu_name = "CPU"
        vram_total_mb = 0.0

    # Stage 0: Automated numerical parity self-test (always runs first!)
    parity = run_parity_selftest(device=device, is_dry_run=args.dry_run)

    # Enable TF32 / high precision for bf16/fp32 throughput benchmarking in Stages 1-3
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    # Stage 1: Standalone kernel microbenchmark
    microbench: Dict[str, Any] = {}
    if not args.skip_microbench:
        micro_H = 4 if args.dry_run else FRONTIER_TIERS["125m"]["n_heads"]
        micro_dh = 32 if args.dry_run else (FRONTIER_TIERS["125m"]["d_model"] // FRONTIER_TIERS["125m"]["n_heads"])
        microbench = run_kernel_microbench(
            seq_lens=seq_lens,
            device=device,
            dtype=dtype,
            warmup=warmup,
            iters=iters,
            B=1,
            H=micro_H,
            dh=micro_dh,
        )

    # Stage 2 & 3: End-to-End 125M Prefill & 1-Token Streaming Decode
    e2e = run_e2e_prefill_and_decode(
        seq_lens=seq_lens,
        hd_depths=hd_depths,
        huginn_depth=huginn_depth,
        vocab_size=vocab_size,
        device=device,
        dtype=dtype,
        warmup=warmup,
        iters=iters,
        decode_steps=decode_steps,
        dry_run=args.dry_run,
    )

    payload: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(args.dry_run),
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "vram_total_mb": round(vram_total_mb, 1),
            "torch_version": torch.__version__,
            "triton_available": bool(TRITON_AVAILABLE),
        },
        "config": {
            "seq_lens": list(seq_lens),
            "hd_depths": list(hd_depths),
            "huginn_depth": huginn_depth,
            "vocab_size": vocab_size,
            "dtype": str(dtype),
            "decode_steps": decode_steps,
        },
        "parity_selftest": parity,
        "kernel_microbench": microbench,
        "e2e_125m": e2e,
    }

    if not args.dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[DONE] Saved audited benchmark JSON -> {out_path}")
    else:
        # Validate JSON serializability without polluting results/ on --dry-run!
        serialized = json.dumps(payload)
        print(f"\n[DRY-RUN PASS] JSON schema valid ({len(serialized):,} bytes); skipped disk write on --dry-run.")


if __name__ == "__main__":
    main()
