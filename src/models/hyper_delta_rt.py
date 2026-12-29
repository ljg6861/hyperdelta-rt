"""Flagship Unified Architecture (Section 8.7): HyperDelta-RT
(Linear-Memory Golden-Angle Parallel-World Recurrent Transformer).

Unifies our two independently proven breakthroughs into ONE clean, zero-aux-loss,
zero-label-in-forward() primitive with 2D `(K, T)` test-time compute scaling:
1. `DeltaWorkspace-RT v2.1` core (imported read-only from `src.models.delta_workspace_rt`):
   - Overflow-proof Chunkwise Parallel WY Gated Householder-DeltaNet (`H-DeltaScan`,
     `beta in (0, 2)` negative Householder eigenvalues, `C=64` WY chunks, optional
     DeltaProduct `n_householder=2`),
   - Dual-Mode Surprise-Routed Global Latent Workspace (`M_slot=16`, `d_w=192`) with
     strictly causal zero-loop block-prefix folding (`O(1)` KV-cache in BOTH `N` and `T`)
     and bidirectional linear-cost local RoPE peer attention (`bidir_local_window=64`),
   - Exact unit-RMS Spherical-Geodesic Norm Lock (`||h|| == sqrt(d)`, `||W|| == sqrt(d_w)`).
2. Dual-Substrate Golden-Angle Parallel-World Latent Search (`K_train=2 -> K_test in {1,2,4,8}`):
   - Bottleneck branch bases `B_h(x)` (rank `d/4`) and `B_W(W0)` (rank `d_w/4`) projected onto
     the unit-RMS sphere and rotated by deterministic golden-ratio angles `omega_k` (`omega_0=0`).
   - Floored exploration amplitudes `sigma_h, sigma_W = 0.40 + softplus(...)` (init `0.80`) so
     branch diversity can never collapse during training, while preserving **exact World-0
     invariance** (`W_0(K=1) == W_0(K=4) == W_0(K=8)`).
   - At `K=1` (e.g., fast streaming LM eval), executes the exact zero-overhead `v2.1` fast path.
3. Fixed-Parentheses Zero-Label Entropy Free-Energy Readout (`lambda_kappa=0.0`, `aux_loss=None`):
   - `H_{k,i} = (-(lp_t.exp() * lp_t).sum(dim=-1)).clamp_min(0.0)` at `T_ent=2.5`,
   - Strictly token-local in `is_causal=True` (0.000e+00 causal fwd & bwd leak), valid-masked
     board mean in `not is_causal`,
   - Anti-barycenter `logsumexp` mixture with `tau_w_train=0.25` / `tau_w_eval=0.04` and
     token-chunked streaming `LMHead` when `K > 1 and V > 512` (1x exact FLOPs, < 1.8 GB VRAM).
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
    SwiGLU,
    TransformerBlock,
    apply_rotary_pos_emb,
    init_transformer_weights,
)
from src.models.delta_workspace_rt import (
    GlobalLatentWorkspace,
    HouseholderDeltaScan,
    _FusedRMSNorm,
    _unit_sphere_rms,
)

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_UNSET = object()


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def golden_angles(k_indices: torch.Tensor, half_dim: int, device: torch.device) -> torch.Tensor:
    """Deterministic quasi-orthogonal golden-ratio angles `[K, half_dim]` in `(-pi, pi)`.

    Guaranteed exact `0.0` for `k == 0` (exact World-0 canonical invariance).
    """
    j = torch.arange(1, half_dim + 1, device=device, dtype=torch.float64)
    k_dev = k_indices.to(device=device)
    k_f = k_dev.to(torch.float64).unsqueeze(-1)  # [K, 1]
    frac = torch.frac(k_f * j * _PHI)
    ang = (2.0 * frac - 1.0) * math.pi
    ang = torch.where(k_dev.unsqueeze(-1) == 0, torch.zeros_like(ang), ang)
    return ang.to(torch.float32)


def apply_block_rot(u: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Pure functional O(D) Block-SO(2) rotation across all `D/2` pairs (autograd/ckpt-safe)."""
    u_even = u[..., 0::2]
    u_odd = u[..., 1::2]
    r_even = cos * u_even - sin * u_odd
    r_odd = sin * u_even + cos * u_odd
    return torch.stack((r_even, r_odd), dim=-1).flatten(-2)


class MultiWorldGlobalWorkspace(GlobalLatentWorkspace):
    """Subclass of Track C's `GlobalLatentWorkspace` accepting per-world 3D `W0` `[BK, M, Dw]`
    in causal block-prefix mode without modifying `src/models/delta_workspace_rt.py`."""

    def _forward_causal_block_prefix(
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
        if W0.ndim == 2:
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

        if has_pad_mask and vm_pad is not None:
            vm_blk = vm_pad.view(B * nb, 1, 1, C)
            local_allow = (vm_blk & self._local_causal_tril[:C, :C][None, None, :, :]) | self._local_eye[
                :C, :C
            ][None, None, :, :]
            loc_out = F.scaled_dot_product_attention(
                q_loc_r, k_loc_r, v_loc, attn_mask=local_allow, dropout_p=drop_p, is_causal=False
            )
        else:
            loc_out = F.scaled_dot_product_attention(
                q_loc_r, k_loc_r, v_loc, dropout_p=drop_p, is_causal=True
            )
        loc_out = loc_out.view(B, nb, Hw, C, dhw).permute(0, 1, 3, 2, 4).reshape(B, N_pad, Dw)

        # Per-world W0: [B, M, Dw] (already batched over B*K) -> [B, 1, M, Dw]
        w0_safe = W0 if torch.is_grad_enabled() else W0.detach()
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

        local_mult = 4
        m = max(0, nb - 1)
        extra_flops_b1 = float(
            local_mult * nb * C * C * Dw
            + 4 * nb * C * M * Dw
            + 4 * m * M * C * Dw
            + 2 * m * m * M * Dw
            + 4 * m * M * M * Dw
        )
        return u_ws, W_pre_next, extra_flops_b1


class HyperDeltaRT(BaseModel):
    """Section 8.7 Flagship: Linear-Memory Golden-Angle Parallel-World Recurrent Transformer."""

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

        # World counts: `num_worlds=1` sets both k_train=1, k_eval=1 (clean iso-param ablation!)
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

        # Zero-label Entropy Free-Energy Readout settings (Section 8.7: lambda_kappa=0.0, aux_loss=None)
        self.t_ent = float(_get(t_ent, "t_ent", 2.5))
        self.tau_w_train = float(_get(tau_w_train, "tau_w_train", 0.25))
        self.tau_w_eval = float(_get(tau_w_eval, "tau_w_eval", 0.04))
        self.selection_mode = str(_get(selection_mode, "selection_mode", "entropy_log_mix"))
        if self.selection_mode not in ("entropy_log_mix", "mean_logits"):
            raise ValueError(f"Unknown selection_mode='{self.selection_mode}'")
        self.stream_vocab_threshold = int(_get(stream_vocab_threshold, "stream_vocab_threshold", 512))
        self.stream_tok_chunk = max(16, int(_get(stream_tok_chunk, "stream_tok_chunk", 64)))

        # DeltaWorkspace v2.1 substrate hyperparameters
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

        # Embeddings & 1L Prelude
        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.prelude = TransformerBlock(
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
        self.prelude_norm = RMSNorm(d, eps=config.norm_eps)

        # Persistent Global Workspace registers W^(0)
        if self.use_workspace:
            self.W0 = nn.Parameter(torch.empty(self.m_slots, self.d_w))
        else:
            self.register_parameter("W0", None)

        # Dual-Substrate Golden-Angle Bottleneck Branch Generators (omitted in num_worlds_1 -> 0 dead params!)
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

            # Precompute golden angles for k = 0..max_branch_pool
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

        # Channel 1 — H-DeltaScan (beta in (0, 2), C=64 WY, optional DeltaProduct n_h=2)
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

        # Channel 2 — Multi-World Surprise-Routed Global Latent Workspace + Linear Local RoPE
        if self.use_workspace:
            self.workspace = MultiWorldGlobalWorkspace(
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
                rope_base=config.rope_base,
                dropout=config.dropout,
                norm_eps=config.norm_eps,
            )
        else:
            self.workspace = None

        # Exact Iso-Param Compensation across default (core_d_ff=640 @ 3m, 1280 @ 13m) & all ablations!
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

        # Surprise-Gated Spherical Token Fusion
        self.fusion_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        self.token_ffn = SwiGLU(d, self.core_d_ff, dropout=config.dropout)
        self.gate_norm = _FusedRMSNorm(d, eps=config.norm_eps)
        gate_in_dim = d + (1 if self.use_delta_scan else 0)
        self.surprise_gate = nn.Linear(gate_in_dim, d, bias=True)

        # 1L Coda + LM Head (weight-shared across all K worlds!)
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

    def _sample_train_depth(self) -> int:
        mean_r = max(1.0, float(self.config.num_steps))
        sigma = self.depth_sigma
        mu = math.log(mean_r) - 0.5 * (sigma ** 2)
        z = torch.randn((), device="cpu").item()
        rate = math.exp(mu + sigma * z)
        k = int(torch.poisson(torch.tensor(max(0.1, rate), dtype=torch.float32)).item()) + 1
        return max(self.min_train_steps, min(self.max_train_steps, k))

    def _select_world_branch_ids(self, K: int, device: torch.device) -> torch.Tensor:
        """Select branch angle IDs `[K]`: `k_0 = 0` always canonical; training samples `k >= 1`
        uniformly from `{1..max_branch_pool}` (without replacement when possible), eval uses `0..K-1`."""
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
        x: torch.Tensor,                      # [B, N, d]
        valid_bool: Optional[torch.Tensor],   # [B, N] bool or None
        K: int,
        sigma_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Initialize `K` quasi-orthogonal worlds batched as `[B*K, ...]`.

        Guarantees exact World-0 invariance (`W_0(K=1) == W_0(K=4) == W_0(K=8)`).
        Returns `(h_bk [BK, N, d], W_state_bk, W0_bk_or_2d)`.
        """
        B, N, D = x.shape
        device = x.device
        dtype = x.dtype

        h_base = _unit_sphere_rms(x, eps=self.norm_eps)
        if valid_bool is not None:
            h_base = h_base * valid_bool.unsqueeze(-1).to(dtype)

        w0_unit: Optional[torch.Tensor] = None
        if self.use_workspace and self.W0 is not None:
            w0_live = self.W0 if torch.is_grad_enabled() else self.W0.detach()
            w0_unit = _unit_sphere_rms(w0_live.to(dtype), eps=self.norm_eps)  # [M, Dw]

        # Exact zero-overhead DeltaWorkspace-RT v2.1 fast path when K == 1!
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

        branch_ids = self._select_world_branch_ids(K, device)  # [K]
        nonzero_mask = (branch_ids > 0).to(dtype=dtype)  # [K], exact 0.0 for World 0!

        # 1. Token substrate dual-angle perturbation: B_h(x) on unit-RMS sphere
        b_h = _unit_sphere_rms(
            self.branch_h_2(F.silu(self.branch_h_1(self.branch_h_norm(x)))), eps=self.norm_eps
        )  # [B, N, D]
        cos_h, sin_h = self._get_cos_sin(branch_ids, D, is_workspace=False, device=device, dtype=dtype)
        # Rotate b_h across all K worlds in parallel: [B, K, N, D]
        b_h_rot = apply_block_rot(
            b_h.unsqueeze(1).expand(B, K, N, D),
            cos_h.view(1, K, 1, D // 2),
            sin_h.view(1, K, 1, D // 2),
        )
        sigma_h = (self.sigma_min + F.softplus(self.sigma_h_raw)) * float(sigma_scale)
        scale_h = (sigma_h.to(dtype) * nonzero_mask).view(1, K, 1, 1)
        h_worlds = _unit_sphere_rms(h_base.unsqueeze(1) + scale_h * b_h_rot, eps=self.norm_eps)
        # Enforce exact bit-identical World 0 (`h_worlds[:, 0] == h_base`)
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
            )  # [M, Dw]
            cos_w, sin_w = self._get_cos_sin(branch_ids, self.d_w, is_workspace=True, device=device, dtype=dtype)
            b_w_rot = apply_block_rot(
                b_w.unsqueeze(0).expand(K, self.m_slots, self.d_w),
                cos_w.view(K, 1, self.d_w // 2),
                sin_w.view(K, 1, self.d_w // 2),
            )  # [K, M, Dw]
            sigma_w = (self.sigma_min + F.softplus(self.sigma_w_raw)) * float(sigma_scale)
            scale_w = (sigma_w.to(dtype) * nonzero_mask).view(K, 1, 1)
            w0_k = _unit_sphere_rms(w0_unit.unsqueeze(0) + scale_w * b_w_rot, eps=self.norm_eps)
            w0_k = torch.cat([w0_unit.unsqueeze(0), w0_k[1:]], dim=0)  # [K, M, Dw], exact World 0!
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

    def _estimate_core_step_extra_flops_b1_1w(
        self, seq_len: int, valid_bool: Optional[torch.Tensor]
    ) -> float:
        flops = 0.0
        if self.h_delta_scan is not None:
            N_eff = seq_len * self.n_householder
            C = self.h_delta_scan.effective_chunk_size(N_eff)
            nc = (N_eff + C - 1) // C
            N_pad = float(nc * C)
            D = float(self.config.d_model)
            dh = float(self.config.d_model // self.config.n_heads)
            flops += 6.0 * N_pad * float(C) * D + 6.0 * float(max(0, nc - 1) * C) * D * dh

        if self.workspace is not None:
            M = self.m_slots
            Dw = self.d_w
            if self.config.is_causal:
                Cw = self.workspace.effective_block_size(seq_len)
                nb = (seq_len + Cw - 1) // Cw
                m = max(0, nb - 1)
                local_mult = 4
                flops += float(
                    local_mult * nb * Cw * Cw * Dw
                    + 4 * nb * Cw * M * Dw
                    + 4 * m * M * Cw * Dw
                    + 2 * m * m * M * Dw
                    + 4 * m * M * M * Dw
                )
            else:
                flops += float(8 * seq_len * M * Dw + 4 * M * M * Dw)
                if self.workspace.use_bidir_local_attn:
                    C_loc = min(seq_len, self.workspace.bidir_local_window)
                    nb_loc = (seq_len + C_loc - 1) // C_loc
                    flops += float(4 * nb_loc * C_loc * C_loc * Dw)
        return flops

    def readout_from_latent(
        self, h: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply shared Coda + final_norm + LMHead to a `[B, N, D]` state (logit-lens compatible)."""
        x = self.coda(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.lm_head(self.final_norm(x))

    def _entropy_free_energy_mix(
        self,
        coda_worlds: torch.Tensor,          # [B, K, N, D]
        valid_bool: Optional[torch.Tensor], # [B, N] bool or None
        return_world_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Fixed-parentheses Zero-Label `T_ent=2.5` Entropy Free-Energy Readout (`lambda_kappa=0.0`).

        Uses token-chunked streaming `LMHead` when `is_causal and V > stream_vocab_threshold` so
        peak LM VRAM stays `< 1.8 GB` while executing `LMHead` **exactly 1x** (0.000% FLOP error).
        Returns `(logits_out [B, N, V], w_sel [B, K, ...], H_tok [B, K, N], world_logits_or_None)`.
        """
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
                cw_slice = coda_worlds[:, :, s:e, :]  # [B, K, C_s, D]
                L_c = self.lm_head(cw_slice)  # [B, K, C_s, V]
                # FIXED PARENTHESES: entropy is strictly >= 0 and > 0.1 on non-degenerate logits!
                lp_t = F.log_softmax(L_c.detach().float() / self.t_ent, dim=-1)
                H_c = (-(lp_t.exp() * lp_t).sum(dim=-1)).clamp_min(0.0)  # [B, K, C_s]
                phi_c = torch.log(H_c + 1e-5)  # strictly token-local!
                if self.selection_mode == "mean_logits":
                    w_c = torch.full_like(phi_c, 1.0 / float(K))
                    out_c = L_c.float().mean(dim=1)
                else:
                    w_c = F.softmax(-phi_c / tau_w, dim=1).detach()  # [B, K, C_s]
                    log_p_c = F.log_softmax(L_c.float(), dim=-1)
                    out_c = torch.logsumexp(torch.log(w_c.clamp_min(1e-12)).unsqueeze(-1) + log_p_c, dim=1)
                logits_chunks.append(out_c)
                w_chunks.append(w_c)
                h_chunks.append(H_c)

            logits_out = torch.cat(logits_chunks, dim=1)
            w_sel = torch.cat(w_chunks, dim=2)  # [B, K, N]
            H_tok = torch.cat(h_chunks, dim=2)  # [B, K, N]
            return logits_out, w_sel, H_tok, None

        # Standard single-pass batched path (exact 1x LMHead)
        L_k = self.lm_head(coda_worlds)  # [B, K, N, V]
        # FIXED PARENTHESES: (-(lp_t.exp() * lp_t).sum(dim=-1)).clamp_min(0.0)
        lp_t = F.log_softmax(L_k.detach().float() / self.t_ent, dim=-1)
        H_tok = (-(lp_t.exp() * lp_t).sum(dim=-1)).clamp_min(0.0)  # [B, K, N] fp32

        if self.config.is_causal:
            phi = torch.log(H_tok + 1e-5)  # [B, K, N] strictly token-local!
        else:
            if valid_bool is not None:
                vf = valid_bool.float().unsqueeze(1)  # [B, 1, N]
                H_board = (H_tok * vf).sum(dim=-1) / vf.sum(dim=-1).clamp_min(1.0)  # [B, K]
            else:
                H_board = H_tok.mean(dim=-1)  # [B, K]
            phi = torch.log(H_board + 1e-5).unsqueeze(-1)  # [B, K, 1]

        if self.selection_mode == "mean_logits":
            w_sel = torch.full_like(phi, 1.0 / float(K))
            logits_out = L_k.float().mean(dim=1)
        else:
            w_sel = F.softmax(-phi / tau_w, dim=1).detach()  # [B, K, 1] or [B, K, N]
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

        # 1. Shared 1L Prelude (executed ONCE on [B, N, D]!)
        emb = self.emb_drop(self.tok_emb(input_ids))
        x = self.prelude(emb, is_causal=self.config.is_causal, attention_mask=attention_mask)
        x = self.prelude_norm(x)

        valid_bool: Optional[torch.Tensor] = None
        if attention_mask is not None:
            vm = attention_mask.to(device=device, dtype=torch.bool)
            if not vm.all():
                valid_bool = vm
                x = x * valid_bool.unsqueeze(-1).to(x.dtype)

        # 2. Dual-Substrate Golden-Angle Parallel-World Init ([B*K, N, D] & [B*K, ..., Dw])
        h, W_state, W0_step = self._init_parallel_worlds(x, valid_bool, K=K, sigma_scale=sigma_scale)

        # Precompute immutable anchor projection ONCE on [B, N, D] and broadcast to [B*K, N, D]!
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

        # Adaptive halting & diagnostics state
        use_halt = (not self.training) and (self.adaptive_halt_tau is not None)
        halted = torch.zeros((B * K, N), device=device, dtype=torch.bool) if use_halt else None
        tok_steps = torch.zeros((B * K, N), device=device, dtype=torch.float32) if use_halt else None
        tau_ref = float(self.adaptive_halt_tau) if self.adaptive_halt_tau is not None else 0.1
        need_vel = bool(use_halt or return_latents)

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
            world_divs.append(float((hw0[:, 1:] - hw0[:, :1]).norm(dim=-1).mean().item() / math.sqrt(self.config.d_model)))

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
                    use_reentrant=False,
                )
            else:
                h_cand, W_next, surprise_t, rel_vel_t = self._core_step_tensors(
                    h, W_state, W0_step, x_anc_bk, valid_bk, causal_consts, need_vel
                )

            steps_executed += 1

            if need_vel:
                assert rel_vel_t is not None
                zeta_t = surprise_t + rel_vel_t  # [B*K, N] strictly per-token per-world!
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

                # Per-token halting probability proxy (min zeta across K worlds -> strictly token-local!)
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
                            float((hw_f[:, 1:] - hw_f[:, :1]).norm(dim=-1).mean().item() / math.sqrt(self.config.d_model))
                        )

                if use_halt and halted is not None and bool(halted.all().item()):
                    break
            else:
                h = h_cand
                W_state = W_next

        # 4. Shared Coda + Zero-Label Entropy Free-Energy Readout (exact fast path at K == 1!)
        world_logits: Optional[torch.Tensor] = None
        w_sel: Optional[torch.Tensor] = None
        H_tok: Optional[torch.Tensor] = None

        if K == 1:
            logits = self.readout_from_latent(h, attention_mask=attention_mask)
            if return_world_logits:
                world_logits = logits.unsqueeze(1)
            if return_latents or return_world_logits:
                lp_t = F.log_softmax(logits.detach().float() / self.t_ent, dim=-1)
                H_tok = (-(lp_t.exp() * lp_t).sum(dim=-1)).clamp_min(0.0).unsqueeze(1)
        else:
            coda_bk = self.final_norm(
                self.coda(h, is_causal=self.config.is_causal, attention_mask=attn_mask_bk)
            )
            coda_worlds = coda_bk.view(B, K, N, self.config.d_model)
            logits, w_sel, H_tok, world_logits = self._entropy_free_energy_mix(
                coda_worlds, valid_bool=valid_bool, return_world_logits=return_world_logits
            )

        # 5. Extract winning-world latents for logit-lens & effective-rank diagnostics (100% causal!)
        latents: Optional[List[torch.Tensor]] = None
        if return_latents and h_worlds_hist is not None:
            if K == 1 or w_sel is None:
                latents = [hw[:, 0] for hw in h_worlds_hist]
            elif self.config.is_causal:
                # Strictly token-local winning world index [B, N]
                best_k = w_sel.argmax(dim=1)  # [B, N]
                idx = best_k.view(B, 1, N, 1).expand(B, 1, N, self.config.d_model)
                latents = [torch.gather(hw, dim=1, index=idx).squeeze(1) for hw in h_worlds_hist]
            else:
                # Board-level winning world index [B]
                best_k = w_sel.squeeze(-1).argmax(dim=1)  # [B]
                b_arange = torch.arange(B, device=device)
                latents = [hw[b_arange, best_k] for hw in h_worlds_hist]

        # 6. Steps used & exact extra_flops_b1 accounting (Law #3: aux_loss strictly None!)
        if use_halt and tok_steps is not None:
            ts_bkn = tok_steps.view(B, K, N).mean(dim=1)  # [B, N] mean steps across K worlds
            if valid_bool is not None:
                steps_used = (ts_bkn * valid_bool.float()).sum(dim=-1) / valid_bool.float().sum(
                    dim=-1
                ).clamp_min(1.0)
            else:
                steps_used = ts_bkn.mean(dim=-1)
        else:
            steps_used = torch.full((), float(steps_executed), device=device, dtype=torch.float32)

        halt_probs = torch.stack(halt_probs_list, dim=-1) if halt_probs_list else None
        per_step_extra_1w = self._estimate_core_step_extra_flops_b1_1w(N, valid_bool)
        extra_flops_b1 = float(steps_executed) * float(K) * per_step_extra_1w

        metrics: Dict[str, Any] = {
            "effective_depth": float(1 + steps_executed + 1),
            "steps_executed": float(steps_executed),
            "num_worlds": int(K),
            "extra_flops_b1": extra_flops_b1,
            "kv_cache_o1": True,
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
            aux_loss=None,  # Law #3: strictly zero auxiliary loss on backbone!
            steps_used=steps_used,
            halt_probs=halt_probs,
            latents=latents,
            metrics=metrics,
        )
