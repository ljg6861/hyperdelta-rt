"""Baseline 2: Universal / Looped Transformer (Dehghani et al. / Giannou et al.).

Weight-tied modern Transformer core (RMSNorm, RoPE, SwiGLU, GQA/SDPA) iterated `T`
times with unbounded sinusoidal step conditioning (generalizes seamlessly to OOD
depths T=1..64+) and optional per-token Adaptive Computation Time (ACT) halting.

Strict Causality Guarantee:
- Step embeddings broadcast uniformly across positions [1, 1, D].
- Per-token ACT halting probabilities depend strictly on each token's own hidden
  state (zero cross-position pooling), preserving zero future leakage at any T.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

import torch
import torch.nn as nn

from src.common import (
    BaseModel,
    ModelConfig,
    ModelOutput,
    RMSNorm,
    TransformerBlock,
    init_transformer_weights,
)


class SinusoidalStepEmbedding(nn.Module):
    """Continuous sinusoidal step encoding projected into d_model (supports arbitrary OOD T)."""

    def __init__(self, d_model: int, base: float = 1000.0) -> None:
        super().__init__()
        self.d_model = d_model
        half = d_model // 2
        freqs = torch.exp(
            -math.log(base) * torch.arange(0, half, dtype=torch.float32) / max(1, half)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
        )
        # Initialize final projection small so initial steps behave smoothly
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, step_idx: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = torch.tensor(float(step_idx + 1), device=device, dtype=torch.float32)
        angles = t * self.freqs.to(device)
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if emb.numel() < self.d_model:
            emb = torch.cat([emb, torch.zeros(1, device=device)], dim=-1)
        return self.proj(emb.to(dtype))[None, None, :]  # [1, 1, D]


class LoopedTransformer(BaseModel):
    """Weight-tied Universal / Looped Transformer with step conditioning and optional ACT."""

    def __init__(
        self,
        config: ModelConfig,
        n_core_layers: int = 2,
        use_act: bool = False,
        act_threshold: float = 0.99,
        ponder_weight: float = 0.01,
        sandwich_norm: bool = True,
        qk_norm: bool = True,
        bptt_steps: Optional[int] = None,
    ) -> None:
        super().__init__(config)
        self.n_core_layers = int(n_core_layers)
        self.use_act = bool(use_act)
        self.act_threshold = float(act_threshold)
        self.ponder_weight = float(ponder_weight)
        self.bptt_steps = bptt_steps

        d_ff = config.resolved_d_ff()
        n_kv = config.resolved_n_kv_heads()

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.step_emb = SinusoidalStepEmbedding(config.d_model)

        self.core_blocks = nn.ModuleList(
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
                    sandwich_norm=sandwich_norm,
                )
                for _ in range(self.n_core_layers)
            ]
        )
        self.step_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if self.use_act:
            self.halt_norm = RMSNorm(config.d_model, eps=config.norm_eps)
            self.halt_head = nn.Linear(config.d_model, 1, bias=True)
        else:
            self.halt_norm = None
            self.halt_head = None

        init_transformer_weights(self, std=0.02, residual_scale=max(1, self.n_core_layers))
        # Preserve small near-zero step-embedding output init (while keeping non-zero step-1 grads)
        nn.init.normal_(self.step_emb.proj[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.step_emb.proj[-1].bias)
        if self.use_act and self.halt_head is not None:
            # Bias halting slightly negative initially so model explores multiple steps
            nn.init.constant_(self.halt_head.bias, -2.0)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @property
    def supports_variable_steps(self) -> bool:
        return True

    def readout_from_latent(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(h))

    def _run_core_step(
        self,
        h: torch.Tensor,
        step_idx: int,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        se = self.step_emb(step_idx, device=h.device, dtype=h.dtype)
        x = h + se
        for blk in self.core_blocks:
            x = blk(x, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.step_norm(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ModelOutput:
        T = int(self.config.num_steps if num_steps is None else num_steps)
        if T < 1:
            raise ValueError(f"num_steps must be >= 1, got {T}")

        bsz, seq_len = input_ids.shape
        h = self.emb_drop(self.tok_emb(input_ids))
        latents: Optional[List[torch.Tensor]] = [h] if return_latents else None

        # Optional truncated BPTT during training
        grad_start = 0
        if self.training and self.bptt_steps is not None and T > self.bptt_steps:
            grad_start = T - self.bptt_steps

        if not self.use_act:
            for t in range(T):
                if t < grad_start:
                    with torch.no_grad():
                        h = self._run_core_step(h, t, attention_mask)
                    h = h.detach()
                else:
                    h = self._run_core_step(h, t, attention_mask)
                if latents is not None:
                    latents.append(h)

            logits = self.lm_head(self.final_norm(h))
            steps_used = torch.tensor(float(T), device=input_ids.device, dtype=torch.float32)
            return ModelOutput(
                logits=logits,
                aux_loss=None,
                steps_used=steps_used,
                halt_probs=None,
                latents=latents,
                metrics={"effective_depth": float(T * self.n_core_layers)},
            )

        # Per-token Graves ACT halting (strictly token-wise -> 100% causal-safe)
        assert self.halt_norm is not None and self.halt_head is not None
        cum_halt = torch.zeros((bsz, seq_len), device=h.device, dtype=torch.float32)
        remainders = torch.zeros((bsz, seq_len), device=h.device, dtype=torch.float32)
        n_updates = torch.zeros((bsz, seq_len), device=h.device, dtype=torch.float32)
        still_running = torch.ones((bsz, seq_len), device=h.device, dtype=torch.bool)
        acc_state = torch.zeros_like(h, dtype=torch.float32)
        step_weights: List[torch.Tensor] = []

        for t in range(T):
            if t < grad_start:
                with torch.no_grad():
                    h_next = self._run_core_step(h, t, attention_mask)
                h_next = h_next.detach()
            else:
                h_next = self._run_core_step(h, t, attention_mask)

            # Freeze state for tokens that already halted (preserves causality strictly)
            h = torch.where(still_running.unsqueeze(-1), h_next, h)
            if latents is not None:
                latents.append(h)

            p_halt = torch.sigmoid(self.halt_head(self.halt_norm(h)).squeeze(-1).float())
            if t == T - 1:
                # Last step consumes all remaining probability mass
                w = torch.where(still_running, (1.0 - cum_halt).clamp_min(0.0), torch.zeros_like(cum_halt))
                remainders = torch.where(still_running, (1.0 - cum_halt).clamp_min(0.0), remainders)
                n_updates = n_updates + still_running.float()
                still_running = torch.zeros_like(still_running)
            else:
                new_cum = cum_halt + p_halt
                newly_halted = still_running & (new_cum >= self.act_threshold)
                continuing = still_running & (~newly_halted)

                rem = (1.0 - cum_halt).clamp_min(0.0)
                w = torch.where(newly_halted, rem, torch.where(continuing, p_halt, torch.zeros_like(p_halt)))
                remainders = torch.where(newly_halted, rem, remainders)
                cum_halt = torch.where(continuing, new_cum, torch.where(newly_halted, torch.ones_like(cum_halt), cum_halt))
                n_updates = n_updates + still_running.float()
                still_running = continuing

            acc_state = acc_state + w.unsqueeze(-1) * h.float()
            step_weights.append(w)

            if not self.training and not still_running.any():
                break

        h_out = acc_state.to(h.dtype)
        logits = self.lm_head(self.final_norm(h_out))
        halt_probs = torch.stack(step_weights, dim=-1)  # [B, L, T_exec]
        ponder_cost = (n_updates + remainders).mean()
        aux_loss = self.ponder_weight * ponder_cost if self.training else None
        steps_used = n_updates.mean()

        return ModelOutput(
            logits=logits,
            aux_loss=aux_loss,
            steps_used=steps_used,
            halt_probs=halt_probs,
            latents=latents,
            metrics={
                "effective_depth": float(steps_used.detach().item() * self.n_core_layers),
                "ponder_cost": float(ponder_cost.detach().item()),
            },
        )
