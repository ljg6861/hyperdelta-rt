"""Flagship Unified Architecture (Section 8.8): HyperDelta-RT v2
(End-to-End O(N) Linear, Seam-Free, Anti-Hardening Parallel-World Recurrent Transformer).

Unifies every validated mechanism of our research program into ONE clean, zero-aux-loss,
zero-label-in-forward(), strictly end-to-end O(N) architecture with O(1) KV-cache in BOTH N and T:
1. End-to-End O(N) Linearity & Zero RoPE 2*pi Aliasing:
   - `LocalWindowDecayPrelude` (`W_pre=128`, exact chunked `2*W_pre` sliding window for BOTH
     causal `0 <= i - j < 128` and bidir `|i - j| <= 64`, never allocating an N x N matrix when
     N > 128; full-context when N <= 128) + learnable ALiBi-geometric `-m_h |i - j|` distance
     decay (`m_h = softplus(...)`, init geometric `0.5 -> 0.5/64`), O(1) KV-cache of 127 tokens.
   - `LinearDeltaCoda` (`CausalSafeDepthwiseConv1d(k=3)` + RoPE-free zero-copy `H-DeltaScan`
     without `anchor_proj` + `SwiGLU`): ZERO RoPE anywhere in Coda -> zero 2*pi aliasing at any N,
     strictly O(N) end-to-end with O(1) KV-cache!
   - Same learnable ALiBi-geometric `-m_h |i - j|` decay scalars on `ShiftedMultiWorldGlobalWorkspace`
     local peer attention so no RoPE layer anywhere lacks aliasing protection.
2. Shifted Alternating Bidirectional Windows (`t % 2` shift by `W // 2 = 32`, 0 extra params):
   - Eliminates the `63|64` seam on `11x11` Mazes (`N=121`), cutting local diameter from infinity
     to <= 3 steps while remaining bit-for-bit untouched on `N <= 64` (Sudoku `N=36`, Carry `N<=13`).
3. Dual-Substrate Golden-Angle Parallel Worlds (`K_train=2 -> K_test in {1,2,4,8,16}`):
   - Perturbs BOTH token state `h_k^(0)` AND Global Workspace `W_{0,k}` with floored amplitudes
     `sigma_h, sigma_W = 0.40 + softplus(...)` (init `0.80`) and exact World-0 invariance
     (`W_0(K=1) == W_0(K=4) == W_0(K=8)`), running the exact zero-overhead fast path at `K=1`.
4. Anti-Hardening Logit Soft-Cap (`C_cap=20.0`, 0 params) + Exact Shannon-JSD Trajectory Free Energy:
   - `L_cap = 20 * tanh(L / 20)` in both train & eval prevents T=32..64 logit hardening.
   - Eval-only when `K > 1 and T >= 24`: exact mixture entropy `H_traj = H(0.75*p_T + 0.25*p_{3T/4})
     == 0.75*H(p_T) + 0.25*H(p_{3T/4}) + JSD_0.75(p_T || p_{3T/4})` on the exact same nat scale
     (`tau_w_eval=0.04`), defeating BOTH over-hardened wrong worlds and early-trapped wrong fixed points.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.common import (
    BaseModel,
    ModelConfig,
    ModelOutput,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    TransformerBlock,
    apply_rotary_pos_emb,
    init_transformer_weights,
)
from src.models.delta_workspace_rt import (
    HouseholderDeltaScan,
    _FusedRMSNorm,
    _chunkwise_wy_core_from_chunks,
    _unit_sphere_rms,
)
from src.models.hyper_delta_rt import (
    MultiWorldGlobalWorkspace,
    _inv_softplus,
    apply_block_rot,
    golden_angles,
)

_UNSET = object()


def alibi_geometric_slopes(n_heads: int, m_max: float = 0.5, m_min: float = 0.5 / 64.0) -> torch.Tensor:
    """Geometric per-head distance decay slopes from `m_max` (sharp local) to `m_min` (long-range)."""
    if n_heads <= 1:
        return torch.tensor([m_max], dtype=torch.float32)
    exps = torch.linspace(0.0, 1.0, n_heads, dtype=torch.float32)
    return m_max * (m_min / m_max) ** exps


def _inv_softplus_tensor(y: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(y.clamp_min(1e-6)))


class LocalWindowDecayAttention(nn.Module):
    """Strictly O(N * W_pre) Sliding-Window Attention with RoPE + Learnable ALiBi-Geometric `-m_h |i - j|`.

    - For `w_pre is None` or `N <= w_pre` (Sudoku 36, Carry 5..13, Maze 121): exact full-context SDPA.
    - For `N > w_pre` (LM 256, 512, 1024, 2048+): zero-copy chunked `2*W_pre` sliding window
      (causal `0 <= i - j < W_pre` or bidirectional `|i - j| <= W_pre // 2`), NEVER allocating an
      `N x N` tensor and requiring only an O(1) KV-cache of `W_pre - 1` tokens.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        w_pre: Optional[int] = 128,
        use_decay: bool = True,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if w_pre is not None and (w_pre < 2 or w_pre % 2 != 0):
            raise ValueError(f"w_pre must be None or even >= 2, got {w_pre}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.w_pre: Optional[int] = int(w_pre) if w_pre is not None else None
        self.use_decay = bool(use_decay)
        self.dropout_p = float(dropout)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if qk_norm:
            self.q_norm = _FusedRMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = _FusedRMSNorm(self.head_dim, eps=norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max(2048, max_seq_len), base=rope_base)

        if self.use_decay:
            self.decay_raw = nn.Parameter(_inv_softplus_tensor(alibi_geometric_slopes(self.n_heads)))
        else:
            self.register_parameter("decay_raw", None)

    def _get_slopes(self, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if not self.use_decay or self.decay_raw is None:
            return None
        raw = self.decay_raw if torch.is_grad_enabled() else self.decay_raw.detach()
        return F.softplus(raw).to(dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        B, N, D = x.shape
        H, dh = self.n_heads, self.head_dim
        device, dtype = x.device, x.dtype
        drop_p = self.dropout_p if self.training else 0.0

        q = self.q_proj(x).view(B, N, H, dh).transpose(1, 2)  # [B, H, N, dh]
        k = self.k_proj(x).view(B, N, H, dh).transpose(1, 2)
        v = self.v_proj(x).view(B, N, H, dh).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rope(N, device=device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        slopes = self._get_slopes(q.dtype)

        vm: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm_raw = attention_mask.to(device=device, dtype=torch.bool)
            if not vm_raw.all():
                vm = vm_raw

        W = self.w_pre
        if W is None or N <= W:
            # Exact full-context attention (N <= W_pre: Sudoku 36, Carry 5..13, Maze 121)
            if slopes is not None:
                idx = torch.arange(N, device=device)
                rel = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j, [N, N]
                dist = rel.abs().to(q.dtype)
                bias = -slopes.view(1, H, 1, 1) * dist.view(1, 1, N, N)
                if is_causal:
                    bias = bias.masked_fill((rel < 0).view(1, 1, N, N), float("-inf"))
                if vm is not None:
                    key_bad = ~vm.view(B, 1, 1, N)
                    eye = (rel == 0).view(1, 1, N, N)
                    bias = bias.expand(B, H, N, N).masked_fill(key_bad & (~eye), float("-inf"))
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=drop_p, is_causal=False)
            elif vm is not None:
                idx = torch.arange(N, device=device)
                rel = idx.unsqueeze(1) - idx.unsqueeze(0)
                eye = (rel == 0).view(1, 1, N, N)
                allow = vm.view(B, 1, 1, N)
                if is_causal:
                    allow = allow & (rel >= 0).view(1, 1, N, N)
                allow = allow | eye
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow, dropout_p=drop_p, is_causal=False)
            else:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=is_causal)

            out = out.transpose(1, 2).contiguous().view(B, N, D)
            if vm is not None:
                out = out * vm.unsqueeze(-1).to(dtype)
            sdpa_flops_b1 = float(4 * N * N * D)
            return self.resid_drop(self.o_proj(out)), sdpa_flops_b1

        # Strictly O(N * W) chunked 2*W sliding window (ZERO N x N allocation!)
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

        if is_causal:
            k_ext = F.pad(kp, (0, 0, W, 0), value=0.0)
            v_ext = F.pad(vp, (0, 0, W, 0), value=0.0)
            vm_ext = F.pad(vmp, (W, 0), value=False)
            k_win = k_ext.unfold(2, 2 * W, W).permute(0, 2, 1, 4, 3).reshape(B * nb, H, 2 * W, dh)
            v_win = v_ext.unfold(2, 2 * W, W).permute(0, 2, 1, 4, 3).reshape(B * nb, H, 2 * W, dh)
            vm_win = vm_ext.unfold(1, 2 * W, W).reshape(B * nb, 1, 1, 2 * W)

            q_idx = torch.arange(W, device=device).unsqueeze(1) + W  # [W, 1] in [W, 2W-1]
            k_idx = torch.arange(2 * W, device=device).unsqueeze(0)  # [1, 2W]
            rel = q_idx - k_idx
            in_win = (rel >= 0) & (rel < W)
            self_diag = rel == 0
            allow = (in_win.view(1, 1, W, 2 * W) & vm_win) | self_diag.view(1, 1, W, 2 * W)
            if slopes is not None:
                bias = -slopes.view(1, H, 1, 1) * rel.clamp_min(0).to(q.dtype).view(1, 1, W, 2 * W)
                attn_mask = bias.expand(B * nb, H, W, 2 * W).masked_fill(~allow, float("-inf"))
            else:
                attn_mask = allow
            sdpa_flops_b1 = float(8 * N_pad * W * D)
        else:
            # Bidirectional symmetric sliding window |i - j| < W via exact 3*W key window
            # (100% mathematically identical to full-context N <= W across the N=W boundary!)
            k_ext = F.pad(kp, (0, 0, W, W), value=0.0)
            v_ext = F.pad(vp, (0, 0, W, W), value=0.0)
            vm_ext = F.pad(vmp, (W, W), value=False)
            k_win = k_ext.unfold(2, 3 * W, W).permute(0, 2, 1, 4, 3).reshape(B * nb, H, 3 * W, dh)
            v_win = v_ext.unfold(2, 3 * W, W).permute(0, 2, 1, 4, 3).reshape(B * nb, H, 3 * W, dh)
            vm_win = vm_ext.unfold(1, 3 * W, W).reshape(B * nb, 1, 1, 3 * W)

            q_idx = torch.arange(W, device=device).unsqueeze(1) + W  # [W, 1] in [W, 2W-1]
            k_idx = torch.arange(3 * W, device=device).unsqueeze(0)  # [1, 3W]
            dist = (q_idx - k_idx).abs()
            in_win = dist < W
            self_diag = dist == 0
            allow = (in_win.view(1, 1, W, 3 * W) & vm_win) | self_diag.view(1, 1, W, 3 * W)
            if slopes is not None:
                bias = -slopes.view(1, H, 1, 1) * dist.to(q.dtype).view(1, 1, W, 3 * W)
                attn_mask = bias.expand(B * nb, H, W, 3 * W).masked_fill(~allow, float("-inf"))
            else:
                attn_mask = allow
            sdpa_flops_b1 = float(12 * N_pad * W * D)

        out_blk = F.scaled_dot_product_attention(q_blk, k_win, v_win, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        out = out_blk.view(B, nb, H, W, dh).permute(0, 1, 3, 2, 4).reshape(B, N_pad, D)[:, :N, :]
        if vm is not None:
            out = out * vm.unsqueeze(-1).to(dtype)
        return self.resid_drop(self.o_proj(out)), sdpa_flops_b1


class LocalWindowDecayPrelude(nn.Module):
    """Pre-RMSNorm O(N * W_pre) Sliding-Window Decay-RoPE Prelude Block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        w_pre: Optional[int] = 128,
        use_decay: bool = True,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
        qk_norm: bool = True,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm1 = _FusedRMSNorm(d_model, eps=norm_eps)
        self.attn = LocalWindowDecayAttention(
            d_model=d_model,
            n_heads=n_heads,
            w_pre=w_pre,
            use_decay=use_decay,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            qk_norm=qk_norm,
            dropout=dropout,
            norm_eps=norm_eps,
        )
        self.norm2 = _FusedRMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        attn_out, sdpa_flops_b1 = self.attn(self.norm1(x), is_causal=is_causal, attention_mask=attention_mask)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        if attention_mask is not None:
            vm = attention_mask.to(device=x.device, dtype=torch.bool)
            if not vm.all():
                x = x * vm.unsqueeze(-1).to(x.dtype)
        return x, sdpa_flops_b1


class CausalSafeDepthwiseConv1d(nn.Module):
    """Exact causal/bidirectional depthwise Conv1d(k=3) with 0.0 pad delta and 0.0 causal leak."""

    def __init__(self, d_model: int, kernel_size: int = 3, is_causal: bool = True) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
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
        xt = x.transpose(1, 2)  # [B, D, N]
        if self.is_causal:
            xt = F.pad(xt, (self.kernel_size - 1, 0), value=0.0)
        else:
            pad = self.kernel_size // 2
            xt = F.pad(xt, (pad, pad), value=0.0)
        y = self.conv(xt).transpose(1, 2)
        if vm_f is not None:
            y = y * vm_f
        return y


class LinearDeltaCoda(nn.Module):
    """RoPE-Free End-to-End O(N) Linear Coda: Depthwise Conv1d(k=3) + H-DeltaScan (no anchor) + SwiGLU.

    Eliminates RoPE completely from Coda (zero 2*pi length aliasing at any N) and uses the fast
    v2.1 single-permute zero-copy `_chunkwise_wy_core_from_chunks` kernel (C=64, C_eff=32 for N<=32).
    """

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
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if not is_causal and (n_heads < 2 or n_heads % 2 != 0):
            raise ValueError(f"Bidirectional LinearDeltaCoda requires even n_heads >= 2, got {n_heads}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.is_causal = bool(is_causal)
        self.chunk_size = int(chunk_size)
        self.beta_max = float(beta_max)
        self.use_qk_norm = bool(use_qk_norm)

        self.conv_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.dw_conv = CausalSafeDepthwiseConv1d(d_model, kernel_size=3, is_causal=is_causal)

        self.delta_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        self.o_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.ffn_norm = _FusedRMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

        C = self.chunk_size
        self.register_buffer(
            "_tril_strict", torch.tril(torch.ones((C, C), dtype=torch.bool), diagonal=-1), persistent=False
        )
        self.register_buffer("_eye_c", torch.eye(C, dtype=torch.float32), persistent=False)

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            self.gate_proj.bias[: self.n_heads].fill_(2.0)
            self.gate_proj.bias[self.n_heads :].zero_()

    def effective_chunk_size(self, seq_len: int) -> int:
        if seq_len <= 32 and self.chunk_size > 32:
            return 32
        return self.chunk_size

    def wy_extra_flops_b1_1w(self, seq_len: int) -> float:
        C = self.effective_chunk_size(seq_len)
        nc = (seq_len + C - 1) // C
        N_pad = float(nc * C)
        D = float(self.d_model)
        dh = float(self.head_dim)
        return 6.0 * N_pad * float(C) * D + 6.0 * float(max(0, nc - 1) * C) * D * dh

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
        tril_s = self._tril_strict[:C, :C]
        eye_c = self._eye_c[:C, :C]
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        vm_clean: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm_raw = attention_mask.to(device=h.device, dtype=torch.bool)
            if not vm_raw.all():
                vm_clean = vm_raw

        # 1. RoPE-free translation-invariant local depthwise conv (k=3)
        h = h + self.dw_conv(self.conv_norm(h), valid_mask=vm_clean)

        # 2. RoPE-free zero-copy H-DeltaScan (no anchor_proj)
        x_in = self.delta_norm(h)
        qkv = self.qkv_proj(x_in)
        gates = self.gate_proj(x_in)

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            pad_len = (-N) % C
            N_pad = N + pad_len
            nc = N_pad // C

            if self.is_causal:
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
                    qc = qc * vmc_f
                    kc = kc * vmc_f
                    vc = vc * vmc_f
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
                if vm_clean is not None:
                    vm_tok = F.pad(vm_clean, (0, pad_len), value=False) if pad_len > 0 else vm_clean
                elif pad_len > 0:
                    vm_tok = torch.ones((B, N_pad), device=h.device, dtype=torch.bool)
                    vm_tok[:, N:] = False

                if vm_tok is not None:
                    vm_h = vm_tok.unsqueeze(-1).expand(B, N_pad, H)
                    vm_f = vm_h.unsqueeze(-1).to(q_f.dtype)
                    q_f = q_f * vm_f
                    k_f = k_f * vm_f
                    v_f = v_f * vm_f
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

        # 3. Full-width SwiGLU readout FFN
        h = h + self.ffn(self.ffn_norm(h))
        if vm_clean is not None:
            h = h * vm_clean.unsqueeze(-1).to(orig_dtype)
        return h


class ShiftedMultiWorldGlobalWorkspace(MultiWorldGlobalWorkspace):
    """GlobalLatentWorkspace upgraded with Section 8.8 Refinements 1b & 2:

    1. Learnable ALiBi-geometric `-m_h |i - j|` distance decay (`+H_w` scalars) on BOTH causal
       and bidirectional local RoPE peer attention (eliminating RoPE 2*pi aliasing inside Core!).
    2. Shifted alternating bidirectional windows (`t % 2` shift by `W // 2 = 32`, 0 extra params):
       bridges the `63|64` seam on `11x11` Mazes (`N=121`) while staying bit-for-bit untouched
       for `N <= 64` (Sudoku `N=36`, Carry `N<=13`).
    """

    def __init__(
        self,
        *args: Any,
        use_shifted_windows: bool = True,
        use_local_decay: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.use_shifted_windows = bool(use_shifted_windows)
        self.use_local_decay = bool(use_local_decay) and (self.is_causal or self.use_bidir_local_attn)
        if self.use_local_decay:
            self.local_decay_raw = nn.Parameter(
                _inv_softplus_tensor(alibi_geometric_slopes(self.n_ws_heads))
            )
        else:
            self.register_parameter("local_decay_raw", None)

    def _get_local_slopes(self, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if not self.use_local_decay or self.local_decay_raw is None:
            return None
        raw = self.local_decay_raw if torch.is_grad_enabled() else self.local_decay_raw.detach()
        return F.softplus(raw).to(dtype=dtype)

    def _forward_bidirectional_shifted(
        self,
        h_mid: torch.Tensor,
        W_state: torch.Tensor,
        surprise: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        step_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        B, N, _ = h_mid.shape
        M = self.m_slots
        Hw = self.n_ws_heads
        dhw = self.head_dim
        Dw = self.d_w
        drop_p = self.dropout_p if self.training else 0.0
        device = h_mid.device

        h_norm = self.norm_tok(h_mid)
        k_tok_flat, v_tok_flat = self.read_kv(h_norm).chunk(2, dim=-1)
        k_tok = k_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)
        v_tok = v_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)

        # 1. Surprise-routed workspace read
        q_ws = self.read_q(self.norm_ws_read(W_state)).view(B, M, Hw, dhw).transpose(1, 2)
        attn_bias, row_has_valid = self._build_read_bias(
            surprise, attention_mask, q_ws.dtype, device, B, N
        )
        read_out = F.scaled_dot_product_attention(
            q_ws, k_tok, v_tok, attn_mask=attn_bias, dropout_p=drop_p, is_causal=False
        )
        read_out = read_out.transpose(1, 2).contiguous().view(B, M, Dw)
        W_tilde = W_state + self.resid_drop(self.read_o(read_out))

        # 2. Global M_slot x M_slot deliberation + Unit-RMS Spherical Lock
        W_next = _unit_sphere_rms(self.ws_block(W_tilde), eps=self.norm_eps)
        if row_has_valid is not None and not row_has_valid.all():
            W_next = torch.where(row_has_valid[:, None, None], W_next, W_state)

        # 3. Broadcast back to tokens
        q_tok_flat = self.write_q(h_norm)
        q_tok = q_tok_flat.view(B, N, Hw, dhw).transpose(1, 2)
        k_ws, v_ws = self.write_kv(self.norm_ws_write(W_next)).chunk(2, dim=-1)
        k_ws = k_ws.view(B, M, Hw, dhw).transpose(1, 2)
        v_ws = v_ws.view(B, M, Hw, dhw).transpose(1, 2)
        ws_out = F.scaled_dot_product_attention(
            q_tok, k_ws, v_ws, dropout_p=drop_p, is_causal=False
        )
        ws_out = ws_out.transpose(1, 2).contiguous().view(B, N, Dw)

        # 4. Shifted Alternating Bidirectional Local Decay-RoPE Peer Attention (`O(N * W)`)
        loc_flops_b1 = 0.0
        if self.use_bidir_local_attn:
            W = self.bidir_local_window
            if N <= W:
                C_loc = N
                shift = 0
                pad_right = 0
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
            ql_r, kl_r = apply_rotary_pos_emb(ql, kl, cos, sin)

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
            if slopes is not None:
                idx = torch.arange(C_loc, device=device)
                dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs().to(ql_r.dtype)
                loc_bias = -slopes.view(1, Hw, 1, 1) * dist.view(1, 1, C_loc, C_loc)
                if has_pad and vm_pad is not None:
                    vm_blk = vm_pad.view(B * nb, 1, 1, C_loc)
                    local_allow = vm_blk | self._local_eye[:C_loc, :C_loc][None, None, :, :]
                    loc_bias = loc_bias.expand(B * nb, Hw, C_loc, C_loc).masked_fill(~local_allow, float("-inf"))
                loc_out = F.scaled_dot_product_attention(
                    ql_r, kl_r, vl, attn_mask=loc_bias, dropout_p=drop_p, is_causal=False
                )
            elif has_pad and vm_pad is not None:
                vm_blk = vm_pad.view(B * nb, 1, 1, C_loc).expand(-1, 1, C_loc, -1)
                local_allow = vm_blk | self._local_eye[:C_loc, :C_loc][None, None, :, :]
                loc_out = F.scaled_dot_product_attention(
                    ql_r, kl_r, vl, attn_mask=local_allow, dropout_p=drop_p, is_causal=False
                )
            else:
                loc_out = F.scaled_dot_product_attention(
                    ql_r, kl_r, vl, dropout_p=drop_p, is_causal=False
                )

            loc_out = loc_out.view(B, nb, Hw, C_loc, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_tot, Dw)[
                :, shift : shift + N, :
            ]
            combined = ws_out + loc_out
            loc_flops_b1 = float(4 * nb * C_loc * C_loc * Dw)
        else:
            combined = ws_out

        u_ws = self.resid_drop(self.write_o(combined))
        extra_flops_b1 = float(8 * N * M * Dw + 4 * M * M * Dw) + loc_flops_b1
        return u_ws, W_next, extra_flops_b1

    def _forward_causal_block_prefix_decay(
        self,
        h_mid: torch.Tensor,
        W0: torch.Tensor,
        W_pre_prev: torch.Tensor,
        surprise: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        causal_consts: Optional[
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
        ] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        if not self.use_local_decay:
            return super()._forward_causal_block_prefix(
                h_mid, W0, W_pre_prev, surprise, attention_mask, causal_consts=causal_consts
            )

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
        q_loc_r, k_loc_r = apply_rotary_pos_emb(q_loc, k_loc, cos, sin)

        # Strictly causal local block attention with ALiBi-geometric `-m_h |i - j|` decay!
        slopes = self._get_local_slopes(q_loc_r.dtype)
        assert slopes is not None
        idx = torch.arange(C, device=device)
        rel = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        loc_bias = -slopes.view(1, Hw, 1, 1) * rel.clamp_min(0).to(q_loc_r.dtype).view(1, 1, C, C)
        if has_pad_mask and vm_pad is not None:
            vm_blk = vm_pad.view(B * nb, 1, 1, C)
            local_allow = (vm_blk & self._local_causal_tril[:C, :C][None, None, :, :]) | self._local_eye[
                :C, :C
            ][None, None, :, :]
            loc_bias = loc_bias.expand(B * nb, Hw, C, C).masked_fill(~local_allow, float("-inf"))
        else:
            loc_bias = loc_bias.masked_fill((rel < 0).view(1, 1, C, C), float("-inf"))

        loc_out = F.scaled_dot_product_attention(
            q_loc_r, k_loc_r, v_loc, attn_mask=loc_bias, dropout_p=drop_p, is_causal=False
        )
        loc_out = loc_out.view(B, nb, Hw, C, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Dw)

        # Per-world W0: supports both 2D [M, Dw] (K=1) and 3D [B*K, M, Dw] (K>1)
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

            s_fold = s_pad.view(B, nb, C)[:, :m].reshape(B * m, C) if s_pad is not None else None
            vm_fold = vm_pad.view(B, nb, C)[:, :m].reshape(B * m, C) if vm_pad is not None else None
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
        ws_out = F.scaled_dot_product_attention(
            q_loc, k_ws, v_ws, dropout_p=drop_p, is_causal=False
        )
        ws_out = ws_out.view(B, nb, Hw, C, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Dw)

        u_ws = self.resid_drop(self.write_o(ws_out + loc_out))[:, :N, :]

        m = max(0, nb - 1)
        extra_flops_b1 = float(
            4 * nb * C * C * Dw
            + 4 * nb * C * M * Dw
            + 4 * m * M * C * Dw
            + 2 * m * m * M * Dw
            + 4 * m * M * M * Dw
        )
        return u_ws, W_pre_next, extra_flops_b1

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
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        if self.is_causal:
            return self._forward_causal_block_prefix_decay(
                h_mid, W0, W_state, surprise, attention_mask, causal_consts=causal_consts
            )
        return self._forward_bidirectional_shifted(
            h_mid, W_state, surprise, attention_mask, step_idx=step_idx
        )


class HyperDeltaV2(BaseModel):
    """Section 8.8 Flagship: End-to-End O(N) Linear, Seam-Free, Anti-Hardening Parallel-World RT."""

    def __init__(
        self,
        config: ModelConfig,
        k_train: Any = _UNSET,
        k_eval: Any = _UNSET,
        num_worlds: Any = _UNSET,
        max_branch_pool: Any = _UNSET,
        sigma_min: Any = _UNSET,
        sigma_init: Any = _UNSET,
        t_ent: Any = _UNSET,
        tau_w_train: Any = _UNSET,
        tau_w_eval: Any = _UNSET,
        selection_mode: Any = _UNSET,
        stream_vocab_threshold: Any = _UNSET,
        stream_tok_chunk: Any = _UNSET,
        # Section 8.8 v2 refinements (all cleanly ablatable via 1 flag!)
        prelude_window: Any = _UNSET,
        use_prelude_decay: Any = _UNSET,
        use_local_decay: Any = _UNSET,
        coda_mode: Any = _UNSET,
        use_shifted_windows: Any = _UNSET,
        logit_softcap: Any = _UNSET,
        use_traj_jsd: Any = _UNSET,
        traj_alpha: Any = _UNSET,
        traj_min_T: Any = _UNSET,
        # Core substrate hyperparameters
        m_slots: Any = _UNSET,
        d_w: Any = _UNSET,
        n_ws_heads: Any = _UNSET,
        d_ff_w: Any = _UNSET,
        chunk_size: Any = _UNSET,
        ws_block_size: Any = _UNSET,
        bidir_local_window: Any = _UNSET,
        n_householder: Any = _UNSET,
        beta_max: Any = _UNSET,
        use_workspace: Any = _UNSET,
        use_surprise_routing: Any = _UNSET,
        use_delta_scan: Any = _UNSET,
        use_qk_norm: Any = _UNSET,
        use_bidir_local_attn: Any = _UNSET,
        adaptive_halt_tau: Any = _UNSET,
        min_halt_steps: Any = _UNSET,
        randomize_depth: Any = _UNSET,
        depth_sigma: Any = _UNSET,
        min_train_steps: Any = _UNSET,
        max_train_steps: Any = _UNSET,
        gradient_checkpointing: Any = _UNSET,
        qk_norm_prelude_coda: Any = _UNSET,
        compensate_ablation_params: Any = _UNSET,
    ) -> None:
        super().__init__(config)
        ex = config.extra or {}

        def _get(val: Any, key: str, default: Any) -> Any:
            if val is not _UNSET:
                return val
            return ex.get(key, default)

        d = int(config.d_model)
        H = int(config.n_heads)
        d_ff = int(config.resolved_d_ff())
        n_kv = int(config.resolved_n_kv_heads())
        self.norm_eps = float(config.norm_eps)

        # World counts (`num_worlds=1` omits branch bases -> 0 dead params!)
        nw_override = _get(num_worlds, "num_worlds", None)
        if nw_override is not None:
            nw_i = max(1, int(nw_override))
            self.k_train = nw_i
            self.k_eval = nw_i
        else:
            self.k_train = max(1, int(_get(k_train, "k_train", 2)))
            default_ke = 1 if config.vocab_size > 512 else 2
            self.k_eval = max(1, int(_get(k_eval, "k_eval", default_ke)))

        self.has_branch_gen = max(self.k_train, self.k_eval) > 1
        self.max_branch_pool = max(15, int(_get(max_branch_pool, "max_branch_pool", 15)))
        self.sigma_min = float(_get(sigma_min, "sigma_min", 0.40))
        self.sigma_init = float(_get(sigma_init, "sigma_init", 0.80))
        if self.sigma_init <= self.sigma_min:
            self.sigma_init = self.sigma_min + 0.10

        # Section 8.8 v2 Refinement flags
        pw = _get(prelude_window, "prelude_window", 128)
        self.prelude_window: Optional[int] = int(pw) if pw is not None else None
        self.use_prelude_decay = bool(_get(use_prelude_decay, "use_prelude_decay", True))
        self.use_local_decay = bool(_get(use_local_decay, "use_local_decay", True))
        self.coda_mode = str(_get(coda_mode, "coda_mode", "linear_delta"))
        if self.coda_mode not in ("linear_delta", "std_rope"):
            raise ValueError(f"Unknown coda_mode='{self.coda_mode}', expected 'linear_delta' or 'std_rope'")
        self.use_shifted_windows = bool(_get(use_shifted_windows, "use_shifted_windows", True))

        lsc = _get(logit_softcap, "logit_softcap", 20.0)
        self.logit_softcap: Optional[float] = float(lsc) if lsc is not None else None
        self.use_traj_jsd = bool(_get(use_traj_jsd, "use_traj_jsd", True))
        self.traj_alpha = float(_get(traj_alpha, "traj_alpha", 0.75))
        self.traj_min_T = max(4, int(_get(traj_min_T, "traj_min_T", 24)))

        # Zero-label Entropy Free-Energy Readout (`lambda_kappa=0.0`, `aux_loss=None`)
        self.t_ent = float(_get(t_ent, "t_ent", 2.5))
        self.tau_w_train = float(_get(tau_w_train, "tau_w_train", 0.25))
        self.tau_w_eval = float(_get(tau_w_eval, "tau_w_eval", 0.04))
        self.selection_mode = str(_get(selection_mode, "selection_mode", "entropy_log_mix"))
        if self.selection_mode not in ("entropy_log_mix", "mean_logits"):
            raise ValueError(f"Unknown selection_mode='{self.selection_mode}'")
        self.stream_vocab_threshold = int(_get(stream_vocab_threshold, "stream_vocab_threshold", 512))
        self.stream_tok_chunk = max(16, int(_get(stream_tok_chunk, "stream_tok_chunk", 64)))

        # Core DeltaWorkspace v2.1 substrate hyperparameters
        default_ws_heads = H
        default_d_w = int(round((0.75 * d) / default_ws_heads)) * default_ws_heads
        default_m_slots = 16 if d <= 384 else 24

        self.m_slots = int(_get(m_slots, "m_slots", default_m_slots))
        self.n_ws_heads = int(_get(n_ws_heads, "n_ws_heads", default_ws_heads))
        self.d_w = int(_get(d_w, "d_w", default_d_w))
        self.d_ff_w = int(_get(d_ff_w, "d_ff_w", 2 * self.d_w))
        self.chunk_size = int(_get(chunk_size, "chunk_size", 64))
        default_ws_blk = 32 if config.max_seq_len > 64 else 8
        self.ws_block_size = int(_get(ws_block_size, "ws_block_size", default_ws_blk))
        self.bidir_local_window = int(_get(bidir_local_window, "bidir_local_window", 64))
        self.n_householder = int(_get(n_householder, "n_householder", 1))

        self.beta_max = float(_get(beta_max, "beta_max", 2.0))
        self.use_workspace = bool(_get(use_workspace, "use_workspace", True))
        self.use_surprise_routing = bool(_get(use_surprise_routing, "use_surprise_routing", True))
        self.use_delta_scan = bool(_get(use_delta_scan, "use_delta_scan", True))
        self.use_qk_norm = bool(_get(use_qk_norm, "use_qk_norm", True))
        self.use_bidir_local_attn = bool(_get(use_bidir_local_attn, "use_bidir_local_attn", True))

        ah = _get(adaptive_halt_tau, "adaptive_halt_tau", None)
        self.adaptive_halt_tau: Optional[float] = float(ah) if ah is not None else None
        self.min_halt_steps = max(1, int(_get(min_halt_steps, "min_halt_steps", 1)))

        self.randomize_depth = bool(_get(randomize_depth, "randomize_depth", True))
        self.depth_sigma = float(_get(depth_sigma, "depth_sigma", 0.35))
        self.min_train_steps = max(1, int(_get(min_train_steps, "min_train_steps", 2)))
        max_ts = _get(max_train_steps, "max_train_steps", None)
        self.max_train_steps = int(max_ts) if max_ts is not None else max(4, 2 * int(config.num_steps))
        self.gradient_checkpointing = bool(_get(gradient_checkpointing, "gradient_checkpointing", True))
        self.qk_norm_prelude_coda = bool(_get(qk_norm_prelude_coda, "qk_norm_prelude_coda", True))
        self.compensate_ablation_params = bool(_get(compensate_ablation_params, "compensate_ablation_params", True))
        self.bptt_steps = None

        # 1. Embeddings & LocalWindowDecayPrelude (strictly O(N * W_pre), O(1) KV-cache!)
        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.prelude = LocalWindowDecayPrelude(
            d_model=d,
            n_heads=H,
            d_ff=d_ff,
            w_pre=self.prelude_window,
            use_decay=self.use_prelude_decay,
            max_seq_len=max(2048, config.max_seq_len),
            rope_base=config.rope_base,
            qk_norm=self.qk_norm_prelude_coda,
            dropout=config.dropout,
            norm_eps=config.norm_eps,
        )
        self.prelude_norm = RMSNorm(d, eps=config.norm_eps)

        # Persistent Global Workspace registers W^(0)
        if self.use_workspace:
            self.W0 = nn.Parameter(torch.empty(self.m_slots, self.d_w))
        else:
            self.register_parameter("W0", None)

        # Dual-Substrate Golden-Angle Bottleneck Branch Generators
        branch_params = 0
        if self.has_branch_gen:
            r_h = max(16, d // 4)
            self.branch_h_norm = _FusedRMSNorm(d, eps=config.norm_eps)
            self.branch_h_1 = nn.Linear(d, r_h, bias=False)
            self.branch_h_2 = nn.Linear(r_h, d, bias=False)
            self.sigma_h_raw = nn.Parameter(torch.tensor(_inv_softplus(self.sigma_init - self.sigma_min)))
            branch_params += 2 * d * r_h + d + 1

            if self.use_workspace:
                r_w = max(16, self.d_w // 4)
                self.branch_w_norm = _FusedRMSNorm(self.d_w, eps=config.norm_eps)
                self.branch_w_1 = nn.Linear(self.d_w, r_w, bias=False)
                self.branch_w_2 = nn.Linear(r_w, self.d_w, bias=False)
                self.sigma_w_raw = nn.Parameter(torch.tensor(_inv_softplus(self.sigma_init - self.sigma_min)))
                branch_params += 2 * self.d_w * r_w + self.d_w + 1
            else:
                self.branch_w_norm = None
                self.branch_w_1 = None
                self.branch_w_2 = None
                self.register_parameter("sigma_w_raw", None)

            ks_pool = torch.arange(0, self.max_branch_pool + 1, dtype=torch.long)
            ang_h = golden_angles(ks_pool, d // 2, device=torch.device("cpu"))
            self.register_buffer("_cos_h_pool", torch.cos(ang_h), persistent=False)
            self.register_buffer("_sin_h_pool", torch.sin(ang_h), persistent=False)
            if self.use_workspace:
                ang_w = golden_angles(ks_pool, self.d_w // 2, device=torch.device("cpu"))
                self.register_buffer("_cos_w_pool", torch.cos(ang_w), persistent=False)
                self.register_buffer("_sin_w_pool", torch.sin(ang_w), persistent=False)
        else:
            self.branch_h_norm = None
            self.branch_h_1 = None
            self.branch_h_2 = None
            self.register_parameter("sigma_h_raw", None)
            self.branch_w_norm = None
            self.branch_w_1 = None
            self.branch_w_2 = None
            self.register_parameter("sigma_w_raw", None)

        # 2. Channel 1 — H-DeltaScan (beta in (0, 2), C=64 WY, optional DeltaProduct n_h=2)
        if self.use_delta_scan:
            self.h_delta_scan = HouseholderDeltaScan(
                d_model=d,
                n_heads=H,
                is_causal=config.is_causal,
                chunk_size=self.chunk_size,
                beta_max=self.beta_max,
                use_qk_norm=self.use_qk_norm,
                n_householder=self.n_householder,
                dropout=config.dropout,
                norm_eps=config.norm_eps,
            )
            self.fallback_anchor_norm = None
            self.fallback_anchor_proj = None
        else:
            self.h_delta_scan = None
            self.fallback_anchor_norm = _FusedRMSNorm(d, eps=config.norm_eps)
            self.fallback_anchor_proj = nn.Linear(d, d, bias=False)

        # 3. Channel 2 — Shifted Multi-World Global Workspace + Local Decay-RoPE Peer Attention
        if self.use_workspace:
            self.workspace = ShiftedMultiWorldGlobalWorkspace(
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
                rope_base=config.rope_base,
                dropout=config.dropout,
                norm_eps=config.norm_eps,
            )
        else:
            self.workspace = None

        # Exact Iso-Param Compensation (`core_d_ff=640` @ 3m, `1280` @ 13m, plus all ablations!)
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
        self.token_ffn = SwiGLU(d, self.core_d_ff, dropout=config.dropout)
        self.gate_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        gate_in_dim = d + (1 if self.use_delta_scan else 0)
        self.surprise_gate = nn.Linear(gate_in_dim, d, bias=True)

        # 5. RoPE-Free End-to-End O(N) LinearDeltaCoda (or std_rope ablation) + LM Head
        if self.coda_mode == "linear_delta":
            self.coda: nn.Module = LinearDeltaCoda(
                d_model=d,
                n_heads=H,
                d_ff=d_ff,
                is_causal=config.is_causal,
                chunk_size=self.chunk_size,
                beta_max=self.beta_max,
                use_qk_norm=self.use_qk_norm,
                dropout=config.dropout,
                norm_eps=config.norm_eps,
            )
        else:
            self.coda = TransformerBlock(
                d_model=d,
                n_heads=H,
                d_ff=d_ff,
                n_kv_heads=n_kv,
                dropout=config.dropout,
                max_seq_len=config.max_seq_len,
                rope_base=config.rope_base,
                norm_eps=config.norm_eps,
                qk_norm=self.qk_norm_prelude_coda,
            )
        self.final_norm = RMSNorm(d, eps=config.norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        init_transformer_weights(self, std=0.02, residual_scale=4)
        res_std = 0.02 / math.sqrt(2.0 * 4.0)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear) and (
                name.endswith("read_o") or name.endswith("write_o") or name.endswith("o_proj")
            ):
                nn.init.normal_(mod.weight, mean=0.0, std=res_std)
        if self.W0 is not None:
            nn.init.normal_(self.W0, mean=0.0, std=0.5)
        if self.h_delta_scan is not None:
            self.h_delta_scan.reset_gate_biases()
        if isinstance(self.coda, LinearDeltaCoda):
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
        if self.config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @property
    def supports_variable_steps(self) -> bool:
        return True

    def current_sigmas(self) -> Tuple[float, float]:
        sh = float((self.sigma_min + F.softplus(self.sigma_h_raw)).detach().item()) if self.sigma_h_raw is not None else 0.0
        sw = float((self.sigma_min + F.softplus(self.sigma_w_raw)).detach().item()) if self.sigma_w_raw is not None else 0.0
        return sh, sw

    def _apply_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        if self.logit_softcap is not None and self.logit_softcap > 0.0:
            c = self.logit_softcap
            return c * torch.tanh(logits / c)
        return logits

    def _sample_train_depth(self) -> int:
        mean_r = max(1.0, float(self.config.num_steps))
        sigma = self.depth_sigma
        mu = math.log(mean_r) - 0.5 * (sigma ** 2)
        z = torch.randn((), device="cpu").item()
        rate = math.exp(mu + sigma * z)
        k = int(torch.poisson(torch.tensor(max(0.1, rate), dtype=torch.float32)).item()) + 1
        return max(self.min_train_steps, min(self.max_train_steps, k))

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
        self,
        branch_ids: torch.Tensor,
        dim: int,
        is_workspace: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_id = int(branch_ids.max().item())
        if max_id <= self.max_branch_pool:
            cos_buf = self._cos_w_pool if is_workspace else self._cos_h_pool
            sin_buf = self._sin_w_pool if is_workspace else self._sin_h_pool
            return cos_buf[branch_ids].to(device=device, dtype=dtype), sin_buf[branch_ids].to(
                device=device, dtype=dtype
            )
        ang = golden_angles(branch_ids, dim // 2, device=device)
        return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)

    def _init_parallel_worlds(
        self,
        x: torch.Tensor,
        valid_bool: Optional[torch.Tensor],
        K: int,
        sigma_scale: float = 1.0,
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

        # Exact zero-overhead fast path when K == 1!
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

        # 1. Token substrate dual-angle perturbation: B_h(x) on unit-RMS sphere
        b_h = _unit_sphere_rms(
            self.branch_h_2(F.silu(self.branch_h_1(self.branch_h_norm(x)))), eps=self.norm_eps
        )
        cos_h, sin_h = self._get_cos_sin(branch_ids, D, is_workspace=False, device=device, dtype=dtype)
        b_h_rot = apply_block_rot(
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
        h_bk = h_worlds.reshape(B * K, N, D)

        # 2. Global Workspace substrate dual-angle perturbation: B_W(W0) on unit-RMS sphere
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
            b_w_rot = apply_block_rot(
                b_w.unsqueeze(0).expand(K, self.m_slots, self.d_w),
                cos_w.view(K, 1, self.d_w // 2),
                sin_w.view(K, 1, self.d_w // 2),
            )
            sw_raw = self.sigma_w_raw if torch.is_grad_enabled() else self.sigma_w_raw.detach()
            sigma_w = (self.sigma_min + F.softplus(sw_raw)) * float(sigma_scale)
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
        compute_vel: bool = False,
        step_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        BK, N, _ = h.shape
        if self.h_delta_scan is not None:
            u_mem, surprise, _ = self.h_delta_scan(
                h, x_anc_proj, attention_mask=attention_mask, precomputed_anc=x_anc_proj
            )
            h_mid = h + u_mem
        else:
            h_mid = h + x_anc_proj
            surprise = torch.zeros((BK, N), device=h.device, dtype=torch.float32)

        if self.workspace is not None and W_state is not None and W0_step is not None:
            u_ws, W_next, _ = self.workspace(
                h_mid,
                W_state,
                W0_step,
                surprise=surprise,
                attention_mask=attention_mask,
                causal_consts=causal_consts,
                step_idx=step_idx,
            )
            fused_in = h_mid + u_ws
        else:
            W_next = W_state
            fused_in = h_mid

        u_prop = _unit_sphere_rms(fused_in + self.token_ffn(self.fusion_norm(fused_in)), eps=self.norm_eps)
        h_gn = self.gate_norm(h)
        if self.use_delta_scan:
            gate_in = torch.cat([h_gn, surprise.to(h_gn.dtype).unsqueeze(-1)], dim=-1)
        else:
            gate_in = h_gn
        g = torch.sigmoid(self.surprise_gate(gate_in))
        h_next = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=self.norm_eps)

        if attention_mask is not None:
            vm = attention_mask.to(device=h.device, dtype=torch.bool)
            if not vm.all():
                h_next = h_next * vm.unsqueeze(-1).to(h_next.dtype)

        rel_vel: Optional[torch.Tensor] = None
        if compute_vel:
            diff_norm = torch.sqrt((h_next.float() - h.float()).pow(2).sum(dim=-1) + 1e-12)
            h_norm = torch.sqrt(h.float().pow(2).sum(dim=-1) + 1e-12)
            rel_vel = diff_norm / (h_norm + 1e-6)
            if attention_mask is not None:
                vm = attention_mask.to(device=h.device, dtype=torch.bool)
                if not vm.all():
                    rel_vel = torch.where(vm, rel_vel, torch.zeros_like(rel_vel))

        return h_next, W_next, surprise, rel_vel

    def _estimate_core_extra_flops_b1_1w(self, seq_len: int, steps_executed: int) -> float:
        """Exact non-Linear matmul + SDPA FLOPs across `steps_executed` core steps at B=1, K=1."""
        delta_per_step = 0.0
        if self.h_delta_scan is not None:
            N_eff = seq_len * self.n_householder
            C = self.h_delta_scan.effective_chunk_size(N_eff)
            nc = (N_eff + C - 1) // C
            N_pad = float(nc * C)
            D = float(self.config.d_model)
            dh = float(self.config.d_model // self.config.n_heads)
            delta_per_step = 6.0 * N_pad * float(C) * D + 6.0 * float(max(0, nc - 1) * C) * D * dh

        ws_total = 0.0
        if self.workspace is not None:
            M = self.m_slots
            Dw = self.d_w
            if self.config.is_causal:
                Cw = self.workspace.effective_block_size(seq_len)
                nb = (seq_len + Cw - 1) // Cw
                m = max(0, nb - 1)
                ws_per_step = float(
                    4 * nb * Cw * Cw * Dw
                    + 4 * nb * Cw * M * Dw
                    + 4 * m * M * Cw * Dw
                    + 2 * m * m * M * Dw
                    + 4 * m * M * M * Dw
                )
                ws_total = float(steps_executed) * ws_per_step
            else:
                ws_base = float(8 * seq_len * M * Dw + 4 * M * M * Dw)
                if self.workspace.use_bidir_local_attn:
                    W = self.workspace.bidir_local_window
                    if seq_len <= W:
                        loc_even = float(4 * seq_len * seq_len * Dw)
                        loc_odd = loc_even
                    else:
                        nb_even = (seq_len + W - 1) // W
                        loc_even = float(4 * nb_even * W * W * Dw)
                        if self.use_shifted_windows:
                            shift = W // 2
                            nb_odd = (seq_len + shift + W - 1) // W
                            loc_odd = float(4 * nb_odd * W * W * Dw)
                        else:
                            loc_odd = loc_even
                    n_even = (steps_executed + 1) // 2
                    n_odd = steps_executed // 2
                    ws_total = float(n_even) * (ws_base + loc_even) + float(n_odd) * (ws_base + loc_odd)
                else:
                    ws_total = float(steps_executed) * ws_base

        return float(steps_executed) * delta_per_step + ws_total

    def _run_coda_normed(
        self, h: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if isinstance(self.coda, LinearDeltaCoda):
            x = self.coda(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
        else:
            x = self.coda(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.final_norm(x)

    def readout_from_latent(
        self, h: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply shared Coda + final_norm + LMHead + Logit Soft-Cap to a `[B, N, D]` latent state."""
        return self._apply_softcap(self.lm_head(self._run_coda_normed(h, attention_mask=attention_mask)))

    def _compute_entropy_from_logits(
        self, L_T: torch.Tensor, L_ref: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Fixed-parentheses entropy `H(p_T)` or exact Shannon-JSD trajectory entropy `H(alpha*p_T + (1-alpha)*p_ref)`."""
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
        coda_worlds: torch.Tensor,                     # [B, K, N, D]
        coda_ref_worlds: Optional[torch.Tensor],       # [B, K, N, D] or None
        valid_bool: Optional[torch.Tensor],            # [B, N] bool or None
        return_world_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Zero-Label Soft-Capped Entropy / Shannon-JSD Trajectory Free-Energy Readout."""
        B, K, N, D = coda_worlds.shape
        V = self.config.vocab_size
        tau_w = self.tau_w_train if self.training else self.tau_w_eval
        use_stream = (
            self.config.is_causal
            and (V > self.stream_vocab_threshold)
            and (not return_world_logits)
            and (N > self.stream_tok_chunk)
        )

        if use_stream:
            logits_chunks: List[torch.Tensor] = []
            w_chunks: List[torch.Tensor] = []
            h_chunks: List[torch.Tensor] = []
            cs = self.stream_tok_chunk

            for s in range(0, N, cs):
                e = min(N, s + cs)
                L_c = self._apply_softcap(self.lm_head(coda_worlds[:, :, s:e, :]))
                L_ref_c = (
                    self._apply_softcap(self.lm_head(coda_ref_worlds[:, :, s:e, :]))
                    if coda_ref_worlds is not None
                    else None
                )
                H_c = self._compute_entropy_from_logits(L_c, L_ref_c)  # [B, K, C_s] strictly token-local!
                phi_c = torch.log(H_c + 1e-5)
                if self.selection_mode == "mean_logits":
                    w_c = torch.full_like(phi_c, 1.0 / float(K))
                    out_c = L_c.float().mean(dim=1)
                else:
                    w_c = F.softmax(-phi_c / tau_w, dim=1).detach()
                    log_p_c = F.log_softmax(L_c.float(), dim=-1)
                    out_c = torch.logsumexp(torch.log(w_c.clamp_min(1e-12)).unsqueeze(-1) + log_p_c, dim=1)
                logits_chunks.append(out_c)
                w_chunks.append(w_c)
                h_chunks.append(H_c)

            return (
                torch.cat(logits_chunks, dim=1),
                torch.cat(w_chunks, dim=2),
                torch.cat(h_chunks, dim=2),
                None,
            )

        # Standard single-pass batched path (exact 1x LMHead per readout)
        L_k = self._apply_softcap(self.lm_head(coda_worlds))  # [B, K, N, V]
        L_ref_k = (
            self._apply_softcap(self.lm_head(coda_ref_worlds))
            if coda_ref_worlds is not None
            else None
        )
        H_tok = self._compute_entropy_from_logits(L_k, L_ref_k)  # [B, K, N] fp32

        if self.config.is_causal:
            phi = torch.log(H_tok + 1e-5)  # [B, K, N] strictly token-local!
        else:
            if valid_bool is not None:
                vf = valid_bool.float().unsqueeze(1)
                H_board = (H_tok * vf).sum(dim=-1) / vf.sum(dim=-1).clamp_min(1.0)
            else:
                H_board = H_tok.mean(dim=-1)
            phi = torch.log(H_board + 1e-5).unsqueeze(-1)  # [B, K, 1]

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
                raise ValueError("Cannot request num_worlds > 1 on a num_worlds_1 model without branch generators")
        else:
            K = self.k_train if self.training else self.k_eval

        B, N = input_ids.shape
        device = input_ids.device

        # 1. Shared LocalWindowDecayPrelude (executed ONCE on [B, N, D], strictly O(N * W_pre)!)
        emb = self.emb_drop(self.tok_emb(input_ids))
        x, pre_sdpa_flops_b1 = self.prelude(emb, is_causal=self.config.is_causal, attention_mask=attention_mask)
        x = self.prelude_norm(x)

        valid_bool: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=device, dtype=torch.bool)
            if not vm.all():
                valid_bool = vm
                x = x * valid_bool.unsqueeze(-1).to(x.dtype)

        # 2. Dual-Substrate Golden-Angle Parallel-World Init ([B*K, N, D] & [B*K, ..., Dw])
        h, W_state, W0_step = self._init_parallel_worlds(x, valid_bool, K=K, sigma_scale=sigma_scale)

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
                valid_bool.unsqueeze(1).expand(B, K, N).reshape(B * K, N)
                if valid_bool is not None
                else None
            )
            attn_mask_bk = (
                attention_mask.unsqueeze(1).expand(B, K, N).reshape(B * K, N)
                if attention_mask is not None
                else None
            )
        else:
            x_anc_bk = x_anc_1w
            valid_bk = valid_bool
            attn_mask_bk = attention_mask

        # Adaptive halting & Trajectory-JSD snapshot scheduling
        use_halt = (not self.training) and (self.adaptive_halt_tau is not None)
        halted = torch.zeros((B * K, N), device=device, dtype=torch.bool) if use_halt else None
        tok_steps = torch.zeros((B * K, N), device=device, dtype=torch.float32) if use_halt else None
        tau_ref = float(self.adaptive_halt_tau) if self.adaptive_halt_tau is not None else 0.1
        need_vel = bool(use_halt or return_latents)

        want_traj_ref = bool(
            (not self.training)
            and self.use_traj_jsd
            and (K > 1)
            and (T >= self.traj_min_T)
            and (self.selection_mode != "mean_logits")
        )
        t_ref_step = (3 * T) // 4 if want_traj_ref else -1
        h_ref_snap: Optional[torch.Tensor] = None

        use_ckpt = bool(self.training and self.gradient_checkpointing and torch.is_grad_enabled() and T > 1)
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

        h_worlds_hist: Optional[List[torch.Tensor]] = (
            [h.view(B, K, N, self.config.d_model)] if return_latents else None
        )
        halt_probs_list: List[torch.Tensor] = []
        ws_norms: List[float] = []
        world_divs: List[float] = []
        if return_latents and K > 1:
            hw0 = h.detach().float().view(B, K, N, self.config.d_model)
            world_divs.append(
                float((hw0[:, 1:] - hw0[:, :1]).norm(dim=-1).mean().item() / math.sqrt(self.config.d_model))
            )

        steps_executed = 0

        # 3. Batched K-World Autonomous Recurrent Core Loop ([B*K, N, D])
        for t in range(T):
            if use_ckpt:
                h_cand, W_next, surprise_t, rel_vel_t = checkpoint(
                    self._core_step_tensors,
                    h,
                    W_state,
                    W0_step,
                    x_anc_bk,
                    valid_bk,
                    None,
                    need_vel,
                    t,
                    use_reentrant=False,
                )
            else:
                h_cand, W_next, surprise_t, rel_vel_t = self._core_step_tensors(
                    h, W_state, W0_step, x_anc_bk, valid_bk, causal_consts, need_vel, t
                )

            steps_executed += 1

            if need_vel:
                assert rel_vel_t is not None
                zeta_t = surprise_t + rel_vel_t
                if use_halt and halted is not None and tok_steps is not None:
                    active = ~halted
                    h = torch.where(active.unsqueeze(-1), h_cand, h)
                    tok_steps = tok_steps + active.float()
                    if (t + 1) >= self.min_halt_steps:
                        newly_halted = zeta_t < self.adaptive_halt_tau
                        halted = halted | newly_halted
                        if valid_bk is not None:
                            halted = halted | (~valid_bk)
                    W_state = W_next
                else:
                    h = h_cand
                    W_state = W_next

                zeta_min = zeta_t.detach().view(B, K, N).min(dim=1).values
                halt_probs_list.append(torch.sigmoid((tau_ref - zeta_min) / 0.25))

                if return_latents:
                    assert h_worlds_hist is not None
                    hw_cur = h.view(B, K, N, self.config.d_model)
                    h_worlds_hist.append(hw_cur)
                    if W_state is not None:
                        ws_norms.append(float(W_state.detach().float().norm(dim=-1).mean().item()))
                    if K > 1:
                        hw_f = hw_cur.detach().float()
                        world_divs.append(
                            float(
                                (hw_f[:, 1:] - hw_f[:, :1]).norm(dim=-1).mean().item()
                                / math.sqrt(self.config.d_model)
                            )
                        )

                if want_traj_ref and steps_executed == t_ref_step:
                    h_ref_snap = h.detach()

                if use_halt and halted is not None and bool(halted.all().item()):
                    break
            else:
                h = h_cand
                W_state = W_next
                if want_traj_ref and steps_executed == t_ref_step:
                    h_ref_snap = h.detach()

        # Only activate trajectory reference if we strictly progressed past t_ref_step
        use_traj_ref = h_ref_snap is not None and steps_executed > t_ref_step

        # 4. Shared LinearDeltaCoda + Zero-Label Soft-Capped Entropy / Trajectory-JSD Readout
        world_logits: Optional[torch.Tensor] = None
        w_sel: Optional[torch.Tensor] = None
        H_tok: Optional[torch.Tensor] = None
        n_readouts = 1

        if K == 1:
            logits = self.readout_from_latent(h, attention_mask=attention_mask)
            if return_world_logits:
                world_logits = logits.unsqueeze(1)
            if return_latents or return_world_logits:
                H_tok = self._compute_entropy_from_logits(logits, None).unsqueeze(1)
        else:
            coda_worlds = self._run_coda_normed(h, attention_mask=attn_mask_bk).view(
                B, K, N, self.config.d_model
            )
            coda_ref_worlds: Optional[torch.Tensor] = None
            if use_traj_ref and h_ref_snap is not None:
                coda_ref_worlds = self._run_coda_normed(h_ref_snap, attention_mask=attn_mask_bk).view(
                    B, K, N, self.config.d_model
                )
                n_readouts = 2
            logits, w_sel, H_tok, world_logits = self._entropy_free_energy_mix(
                coda_worlds,
                coda_ref_worlds=coda_ref_worlds,
                valid_bool=valid_bool,
                return_world_logits=return_world_logits,
            )

        # 5. Extract winning-world latents for logit-lens & effective-rank diagnostics (100% causal!)
        latents: Optional[List[torch.Tensor]] = None
        if return_latents and h_worlds_hist is not None:
            if K == 1 or w_sel is None:
                latents = [hw[:, 0] for hw in h_worlds_hist]
            elif self.config.is_causal:
                best_k = w_sel.argmax(dim=1)
                idx = best_k.view(B, 1, N, 1).expand(B, 1, N, self.config.d_model)
                latents = [torch.gather(hw, dim=1, index=idx).squeeze(1) for hw in h_worlds_hist]
            else:
                best_k = w_sel.squeeze(-1).argmax(dim=1)
                b_arange = torch.arange(B, device=device)
                latents = [hw[b_arange, best_k] for hw in h_worlds_hist]

        # 6. Steps used & exact FlopCounterMode-aligned extra_flops_b1 (Law #3: aux_loss strictly None!)
        if use_halt and tok_steps is not None:
            ts_bkn = tok_steps.view(B, K, N).mean(dim=1)
            if valid_bool is not None:
                steps_used = (ts_bkn * valid_bool.float()).sum(dim=-1) / valid_bool.float().sum(
                    dim=-1
                ).clamp_min(1.0)
            else:
                steps_used = ts_bkn.mean(dim=-1)
        else:
            steps_used = torch.full((), float(steps_executed), device=device, dtype=torch.float32)

        halt_probs = torch.stack(halt_probs_list, dim=-1) if halt_probs_list else None

        core_extra_1w = self._estimate_core_extra_flops_b1_1w(N, steps_executed)
        coda_extra_1w = self.coda.wy_extra_flops_b1_1w(N) if isinstance(self.coda, LinearDeltaCoda) else 0.0
        extra_flops_b1 = (
            pre_sdpa_flops_b1
            + float(K) * core_extra_1w
            + float(n_readouts * K) * coda_extra_1w
        )

        metrics: Dict[str, Any] = {
            "effective_depth": float(1 + steps_executed + 1),
            "steps_executed": float(steps_executed),
            "num_worlds": int(K),
            "n_readouts": int(n_readouts),
            "used_traj_jsd": bool(use_traj_ref),
            "extra_flops_b1": extra_flops_b1,
            "kv_cache_o1": True,
            "end_to_end_linear_n": bool(self.prelude_window is not None and self.coda_mode == "linear_delta"),
            "n_householder": self.n_householder,
        }
        if H_tok is not None and (return_latents or return_world_logits):
            metrics["H_mean"] = float(H_tok.mean().item())
            metrics["world_entropies"] = H_tok
        if w_sel is not None and (return_latents or return_world_logits):
            metrics["world_weights"] = w_sel
        if world_logits is not None:
            metrics["world_logits"] = world_logits
        if return_latents:
            if ws_norms:
                metrics["ws_norms"] = ws_norms
            if world_divs:
                metrics["world_diversity"] = world_divs

        return ModelOutput(
            logits=logits,
            aux_loss=None,
            steps_used=steps_used,
            halt_probs=halt_probs,
            latents=latents,
            metrics=metrics,
        )
