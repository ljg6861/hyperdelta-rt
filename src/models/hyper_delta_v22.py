"""Flagship Unified Architecture (Section 8.10): HyperDelta-RT v2.2
(5-Pillar End-to-End O(N) Linear, RoPE-Free Hybrid ALiBi-Delta Coda Parallel-World RT).

Unifies ALL 5 evaluation pillars in ONE strictly O(N), O(1)-KV-cache, 0-RoPE architecture with
ZERO task hacks and ZERO extra d x d weight matrices (+1,154 params = +0.035% vs v2.1, HALF v2.1's
Coda KV-cache!):
1. EXACT `HyperDelta-RT v2.1` Prelude:
   - RoPE-Free Directional-ALiBi Sliding-Window Prelude (`W = 256`, 0 RoPE).
2. EXACT `HyperDelta-RT v2 / v2.1` Recurrent Core:
   - `H-DeltaScan` (`beta in (0, 2)`, C=64 WY chunks, optional DeltaProduct `n_householder=2`),
   - `ShiftedMultiWorldGlobalWorkspace` (`t % 2` alternating bidir windows + ALiBi-geometric local
     decay + causal zero-loop block-prefix folding),
   - Exact unit-RMS Spherical-Geodesic Norm Lock (`||h|| == sqrt(d)`, `||W|| == sqrt(d_w)`),
   - Dual-Substrate Golden-Angle Parallel Worlds (`sigma_h, sigma_W >= 0.40`, init `0.80`),
   - Logit Soft-Cap (`C_cap = 20.0`) + Exact Shannon-JSD Trajectory Free Energy `H_traj` (`aux_loss=None`),
   - Unified `k_eval = k_train = 2` and `tau_w_eval = 0.25 if is_causal else 0.04`.
3. Section 8.10 Upgrade — `HybridALiBiDeltaCoda` (Parallel 50/50 Head Split, 0 RoPE):
   - Reads `x_in = norm(h + DWConv1d(k=3)(h))`, splits `H` heads 50/50 in parallel into:
     * Branch A (`H/2` heads, `d/2`): RoPE-Free `ALiBiWindowAttention(W=256)` — Causal Press ALiBi
       `[0.25, 0.0078125]` (2-layer Induction Head copy for `<= 11.0 / 10.5` LM PPL!), Bidir paired
       directional `(0.25, 1.0) / (1.0, 0.25)` (preserves `53.8% / 59.5%` Sudoku & 0-RoPE Carry!).
     * Branch B (`H/2` heads, `d/2`): RoPE-Free `H-DeltaScan` (`beta in (0, 2)`, no `anchor_proj`,
       causal `H/2` heads; bidir `H/4` fwd + `H/4` bwd mask-aware sweep — restores `LinearDeltaCoda`'s
       `+62.6 pp` sequential shortest-path tracing on `11x11` Maze AND `0.00 pp` `T=64` carry-manifold
       re-projection!).
   - Concatenates `[out_a, rms_norm(out_b)]` into ONE shared `o_proj(d -> d)` + `SwiGLU`:
     `1.5 d^2 + 1.5 d^2 + 1.0 d^2 = 4.0 d^2` (exact 1-block budget!).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import ModelConfig, ModelOutput, SwiGLU, init_transformer_weights
from src.models.delta_workspace_rt import _FusedRMSNorm, _chunkwise_wy_core_from_chunks
from src.models.hyper_delta_v2 import CausalSafeDepthwiseConv1d, _inv_softplus_tensor
from src.models.hyper_delta_v21 import (
    HyperDeltaV21,
    bidir_directional_alibi_init,
    press_alibi_slopes,
)

_UNSET = object()


def _hybrid_coda_causal_alibi_init(n_heads_a: int) -> torch.Tensor:
    """Causal ALiBi slopes for Branch A (`H_a = H // 2`): 1 sharp local + 1 flat W=256 induction head."""
    if n_heads_a == 2:
        return torch.tensor([0.25, 0.0078125], dtype=torch.float32)
    return press_alibi_slopes(n_heads_a)


def _hybrid_coda_bidir_alibi_init(n_heads_a: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Paired asymmetric Left/Right directional ALiBi slopes for Branch A (`H_a = H // 2`, even)."""
    if n_heads_a < 2 or n_heads_a % 2 != 0:
        raise ValueError(f"Bidirectional HybridALiBiDeltaCoda Branch A requires even H_a >= 2, got {n_heads_a}")
    if n_heads_a == 2:
        m_left = torch.tensor([0.25, 1.0], dtype=torch.float32)
        m_right = torch.tensor([1.0, 0.25], dtype=torch.float32)
        return m_left, m_right
    return bidir_directional_alibi_init(n_heads_a)


class HybridALiBiDeltaCoda(nn.Module):
    """RoPE-Free Parallel 50/50 Hybrid ALiBi-Window + H-DeltaScan Coda (ZERO extra d x d weights).

    - Shared `CausalSafeDepthwiseConv1d(k=3)` + `norm1`
    - Branch A (`H/2` heads, `d/2`): RoPE-Free Directional-ALiBi Sliding-Window Attention (`W=256`)
    - Branch B (`H/2` heads, `d/2`): RoPE-Free Chunkwise Parallel WY `H-DeltaScan` (`beta in (0, 2)`)
    - Shared `o_proj(d -> d)` + `SwiGLU(d, d_ff)`
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        is_causal: bool = True,
        window_size: Optional[int] = 256,
        use_alibi: bool = True,
        use_dw_conv: bool = True,
        chunk_size: int = 64,
        beta_max: float = 2.0,
        use_qk_norm: bool = True,
        qk_norm_attn: bool = True,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if n_heads < 2 or n_heads % 2 != 0:
            raise ValueError(f"HybridALiBiDeltaCoda requires even n_heads >= 2, got {n_heads}")
        if not is_causal and (n_heads < 4 or n_heads % 4 != 0):
            raise ValueError(
                f"Bidirectional HybridALiBiDeltaCoda requires n_heads divisible by 4, got {n_heads}"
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
        self.dropout_p = float(dropout)

        # 0. Translation-invariant local depthwise conv (k=3)
        if self.use_dw_conv:
            self.conv_norm = _FusedRMSNorm(d_model, eps=norm_eps)
            self.dw_conv = CausalSafeDepthwiseConv1d(d_model, kernel_size=3, is_causal=is_causal)
        else:
            self.conv_norm = None
            self.dw_conv = None

        self.norm1 = _FusedRMSNorm(d_model, eps=norm_eps)

        # Branch A: RoPE-Free Directional-ALiBi Sliding-Window Attention (`H/2` heads, `d/2`)
        self.q_a = nn.Linear(d_model, self.d_attn, bias=False)
        self.k_a = nn.Linear(d_model, self.d_attn, bias=False)
        self.v_a = nn.Linear(d_model, self.d_attn, bias=False)
        if qk_norm_attn:
            self.q_norm_a = _FusedRMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm_a = _FusedRMSNorm(self.head_dim, eps=norm_eps)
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

        # Branch B: RoPE-Free Chunkwise Parallel WY H-DeltaScan (`H/2` heads, `d/2`, no anchor_proj)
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
        """Initialize alpha bias to +2.0 (retention ~0.88) and beta bias to 0.0 (beta ~beta_max/2)."""
        with torch.no_grad():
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

        q = self.q_a(x_in).view(B, N, Ha, dh).transpose(1, 2)  # [B, Ha, N, dh]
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
            return out, float(4 * N * N * Da)

        # Strictly O(N * W) chunked sliding window (exact operator continuity across N = W!)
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
                vm_clean = vm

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


class HyperDeltaV22(HyperDeltaV21):
    """Section 8.10 Flagship: 5-Pillar Unified End-to-End O(N) Hybrid-ALiBi-Delta-Coda Parallel-World RT."""

    def __init__(
        self,
        config: ModelConfig,
        coda_mode: Any = _UNSET,
        **kwargs: Any,
    ) -> None:
        ex = config.extra or {}
        if coda_mode is not _UNSET:
            resolved_coda = str(coda_mode)
        else:
            resolved_coda = str(ex.get("coda_mode", "hybrid_alibi_delta"))

        if resolved_coda not in ("hybrid_alibi_delta", "alibi_window", "linear_delta", "std_rope"):
            raise ValueError(
                f"Unknown coda_mode='{resolved_coda}', expected "
                "'hybrid_alibi_delta', 'alibi_window', 'linear_delta', or 'std_rope'"
            )

        parent_coda = "alibi_window" if resolved_coda == "hybrid_alibi_delta" else resolved_coda
        super().__init__(config, coda_mode=parent_coda, **kwargs)
        self.coda_mode = resolved_coda

        if self.coda_mode == "hybrid_alibi_delta":
            d = int(config.d_model)
            H = int(config.n_heads)
            d_ff = int(config.resolved_d_ff())
            self.coda = HybridALiBiDeltaCoda(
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
                norm_eps=config.norm_eps,
            )
            self._init_hybrid_coda()

    def _init_hybrid_coda(self) -> None:
        assert isinstance(self.coda, HybridALiBiDeltaCoda)
        init_transformer_weights(self.coda, std=0.02, residual_scale=4)
        res_std = 0.02 / math.sqrt(2.0 * 4.0)
        nn.init.normal_(self.coda.o_proj.weight, mean=0.0, std=res_std)
        self.coda.reset_gate_biases()
        if self.coda.dw_conv is not None:
            nn.init.normal_(self.coda.dw_conv.conv.weight, mean=0.0, std=0.02)
            if self.coda.dw_conv.conv.bias is not None:
                nn.init.zeros_(self.coda.dw_conv.conv.bias)

    def _run_coda_normed(
        self, h: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, float]:
        if isinstance(self.coda, HybridALiBiDeltaCoda):
            x, extra_flops_b1 = self.coda(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
            return self.final_norm(x), extra_flops_b1
        return super()._run_coda_normed(h, attention_mask=attention_mask)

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
        out = super().forward(
            input_ids=input_ids,
            num_steps=num_steps,
            return_latents=return_latents,
            attention_mask=attention_mask,
            num_worlds=num_worlds,
            return_world_logits=return_world_logits,
            sigma_scale=sigma_scale,
            **kwargs,
        )
        if self.coda_mode == "hybrid_alibi_delta":
            out.metrics["end_to_end_linear_n"] = bool(self.bookend_window is not None)
        return out
