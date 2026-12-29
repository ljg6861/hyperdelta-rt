"""Baseline 4: Faithful HRM / TRM-style Dual-Timescale Recursive Reasoning Model.

Implements nested fast/slow latent recursion inspired by Hierarchical Reasoning Model
(HRM, Wang et al. 2025) and Tiny Recursive Model (TRM, Jolicoeur-Martineau 2025):
- Two persistent coupled latent streams per token:
  * `z_L` (fast low-level worker state): runs `n_inner` rapid local updates conditioned
    on input embedding `x_emb` and slow strategic state `z_H`.
  * `z_H` (slow high-level planner state): updates once per outer cycle after `z_L`
    settles, integrating the refined `z_L` back into the strategic plan.
- Deep Supervision (training-only when `labels` are supplied): computes auxiliary
  cross-entropy loss from intermediate outer-cycle `z_H` readouts without ever feeding
  labels into latent states (strictly zero leakage; eval logits are label-independent).
- Truncated outer-cycle BPTT (`bptt_outer_cycles`) keeps training memory bounded while
  allowing OOD test-time scaling across arbitrary `num_steps` T in [1, 2, 4, 8, 16, 32, 64].
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import (
    IGNORE_INDEX,
    BaseModel,
    ModelConfig,
    ModelOutput,
    RMSNorm,
    TransformerBlock,
    init_transformer_weights,
)


class DualStreamRecursiveTransformer(BaseModel):
    """HRM/TRM-style Dual-Timescale (z_L fast / z_H slow) Recursive Transformer."""

    def __init__(
        self,
        config: ModelConfig,
        n_low_layers: int = 1,
        n_high_layers: int = 1,
        n_inner: int = 2,
        share_lh_weights: bool = False,
        bptt_outer_cycles: int = 2,
        deep_sup_weight: float = 0.25,
        qk_norm: bool = True,
    ) -> None:
        super().__init__(config)
        self.n_low_layers = int(n_low_layers)
        self.n_high_layers = int(n_high_layers)
        self.n_inner = max(1, int(n_inner))
        self.share_lh_weights = bool(share_lh_weights)
        self.bptt_outer_cycles = int(bptt_outer_cycles)
        self.deep_sup_weight = float(deep_sup_weight)
        # Expose approximate inner-step BPTT span for FLOP accounting
        self.bptt_steps = self.bptt_outer_cycles * self.n_inner

        d_ff = config.resolved_d_ff()
        n_kv = config.resolved_n_kv_heads()

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.input_norm = RMSNorm(config.d_model, eps=config.norm_eps)

        # Deterministic zero-initialized starting states (non-trainable buffers so 100% of
        # trainable parameters receive live gradients even under truncated outer BPTT!)
        self.register_buffer("z_L_init", torch.zeros(1, 1, config.d_model), persistent=False)
        self.register_buffer("z_H_init", torch.zeros(1, 1, config.d_model), persistent=False)

        # Explicit state-coupling projections (HRM/TRM cross-stream injection)
        self.low_in_proj = nn.Linear(3 * config.d_model, config.d_model, bias=False)
        self.high_in_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)

        self.low_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=d_ff,
                    n_kv_heads=n_kv,
                    dropout=config.dropout,
                    max_seq_len=config.max_seq_len,
                    rope_base=config.rope_base,
                    norm_eps=config.norm_eps,
                    qk_norm=qk_norm,
                    sandwich_norm=True,
                )
                for _ in range(self.n_low_layers)
            ]
        )
        if self.share_lh_weights:
            self.high_blocks = self.low_blocks
        else:
            self.high_blocks = nn.ModuleList(
                [
                    TransformerBlock(
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                        d_ff=d_ff,
                        n_kv_heads=n_kv,
                        dropout=config.dropout,
                        max_seq_len=config.max_seq_len,
                        rope_base=config.rope_base,
                        norm_eps=config.norm_eps,
                        qk_norm=qk_norm,
                        sandwich_norm=True,
                    )
                    for _ in range(self.n_high_layers)
                ]
            )

        self.low_out_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.high_out_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        init_transformer_weights(
            self, std=0.02, residual_scale=max(1, self.n_low_layers + self.n_high_layers)
        )
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @property
    def supports_variable_steps(self) -> bool:
        return True

    def readout_from_latent(self, z_h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(z_h))

    def _low_step(
        self,
        z_L: torch.Tensor,
        z_H: torch.Tensor,
        x_emb: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        inp = self.low_in_proj(torch.cat([z_L, z_H, x_emb], dim=-1))
        for blk in self.low_blocks:
            inp = blk(inp, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.low_out_norm(z_L + inp)

    def _high_step(
        self,
        z_H: torch.Tensor,
        z_L: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        inp = self.high_in_proj(torch.cat([z_H, z_L], dim=-1))
        for blk in self.high_blocks:
            inp = blk(inp, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.high_out_norm(z_H + inp)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ModelOutput:
        """Execute dual-timescale recursion with total fast steps `T = num_steps`.

        Splits `T` total inner `z_L` updates across `n_outer = ceil(T / n_inner)` slow
        `z_H` outer cycles (e.g., for n_inner=2: T=1 -> 1x(1L,1H), T=2 -> 1x(2L,1H),
        T=8 -> 4x(2L,1H), T=64 -> 32x(2L,1H)) so compute scales smoothly with T and
        both fast and slow modules execute at every T >= 1.
        """
        T = int(self.config.num_steps if num_steps is None else num_steps)
        if T < 1:
            raise ValueError(f"num_steps must be >= 1, got {T}")

        bsz, seq_len = input_ids.shape
        x_emb = self.input_norm(self.emb_drop(self.tok_emb(input_ids)))
        z_L = self.z_L_init.expand(bsz, seq_len, -1).to(dtype=x_emb.dtype)
        z_H = self.z_H_init.expand(bsz, seq_len, -1).to(dtype=x_emb.dtype)

        n_outer = max(1, math.ceil(T / self.n_inner))
        # Partition T inner steps across n_outer cycles cleanly
        inner_schedule: List[int] = []
        rem = T
        for c in range(n_outer):
            steps_c = min(self.n_inner, rem)
            inner_schedule.append(steps_c)
            rem -= steps_c

        no_grad_outer = (
            max(0, n_outer - self.bptt_outer_cycles)
            if (self.training and self.bptt_outer_cycles > 0)
            else 0
        )

        latents: Optional[List[torch.Tensor]] = [z_H] if return_latents else None
        deep_sup_losses: List[torch.Tensor] = []

        # Early cycles under no_grad (bounded memory truncated BPTT)
        if no_grad_outer > 0:
            x_det = x_emb.detach()
            with torch.no_grad():
                for c in range(no_grad_outer):
                    for _ in range(inner_schedule[c]):
                        z_L = self._low_step(z_L, z_H, x_det, attention_mask)
                    z_H = self._high_step(z_H, z_L, attention_mask)
                    if latents is not None:
                        latents.append(z_H)
            z_L = z_L.detach()
            z_H = z_H.detach()

        # Differentiable outer cycles (with optional deep supervision on intermediate z_H)
        for c in range(no_grad_outer, n_outer):
            for _ in range(inner_schedule[c]):
                z_L = self._low_step(z_L, z_H, x_emb, attention_mask)
            z_H = self._high_step(z_H, z_L, attention_mask)
            if latents is not None:
                latents.append(z_H)

            # Deep supervision strictly during training on intermediate outer cycles
            if (
                self.training
                and labels is not None
                and self.deep_sup_weight > 0.0
                and c < n_outer - 1
            ):
                mid_logits = self.readout_from_latent(z_H)
                ds_loss = F.cross_entropy(
                    mid_logits.float().reshape(-1, mid_logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
                if torch.isfinite(ds_loss):
                    deep_sup_losses.append(ds_loss)

        logits = self.readout_from_latent(z_H)
        aux_loss: Optional[torch.Tensor] = None
        if deep_sup_losses:
            aux_loss = self.deep_sup_weight * (sum(deep_sup_losses) / len(deep_sup_losses))

        steps_used = torch.tensor(float(T), device=input_ids.device, dtype=torch.float32)
        eff_depth = float(T * self.n_low_layers + n_outer * self.n_high_layers)

        return ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=steps_used,
            halt_probs=None,
            latents=latents,
            metrics={
                "effective_depth": eff_depth,
                "n_outer_cycles": float(n_outer),
                "n_inner_steps": float(T),
            },
        )
