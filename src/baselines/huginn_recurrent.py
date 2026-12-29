"""Baseline 3: Faithful Huginn-style Recurrent Depth Transformer (Geiping et al. 2025).

Architecture (Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning:
A Recurrent Depth Approach", 2025):
1. Prelude (P): Contextualizes input token embeddings into persistent input representation `e`.
2. Recurrent Core (R) with Input-Injection Adapter (A):
   At every step t = 1..T:
       x_t = Adapter(concat([s_{t-1}, e]))
       s_t = RMSNorm(Core(x_t))
   Re-injecting `e` at every step prevents forgetting the prompt across deep unrolling (T=1..64),
   and Sandwich RMSNorm + end-of-step RMSNorm stabilize fixed-point trajectories.
3. Coda (C): Maps final recurrent latent state `s_T` to output logits.
4. Training Protocol:
   - Randomized recurrent depth T ~ LogNormal-Poisson centered near `config.num_steps`
     when `randomize_depth=True` and `num_steps is None` during training.
   - Truncated BPTT (`bptt_steps`, default 4 or 8): runs early steps under `torch.no_grad()`
     and backpropagates cleanly through the final `bptt_steps` (and into Prelude via `e`!).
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


class HuginnRecurrentTransformer(BaseModel):
    """Faithful Huginn Recurrent-Depth Transformer (Prelude + Adapter-Core + Coda)."""

    def __init__(
        self,
        config: ModelConfig,
        n_prelude_layers: int = 1,
        n_core_layers: int = 2,
        n_coda_layers: int = 1,
        bptt_steps: int = 4,
        randomize_depth: bool = True,
        depth_sigma: float = 0.5,
        min_train_steps: int = 1,
        max_train_steps: Optional[int] = None,
        init_state_std: float = 0.0,
        qk_norm: bool = True,
    ) -> None:
        super().__init__(config)
        self.n_prelude_layers = int(n_prelude_layers)
        self.n_core_layers = int(n_core_layers)
        self.n_coda_layers = int(n_coda_layers)
        self.bptt_steps = int(bptt_steps)
        self.randomize_depth = bool(randomize_depth)
        self.depth_sigma = float(depth_sigma)
        self.min_train_steps = int(min_train_steps)
        self.max_train_steps = (
            int(max_train_steps) if max_train_steps is not None else max(4, 2 * int(config.num_steps))
        )
        self.init_state_std = float(init_state_std)

        d_ff = config.resolved_d_ff()
        n_kv = config.resolved_n_kv_heads()

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

        # 1. Prelude
        self.prelude = nn.ModuleList(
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
                for _ in range(self.n_prelude_layers)
            ]
        )
        self.prelude_norm = RMSNorm(config.d_model, eps=config.norm_eps)

        # 2. Input-injection adapter: concat([s_{t-1}, e_prelude]) -> d_model
        self.adapter = nn.Linear(2 * config.d_model, config.d_model, bias=False)

        # 3. Recurrent Core with Sandwich RMSNorm stabilization
        self.core = nn.ModuleList(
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
                for _ in range(self.n_core_layers)
            ]
        )
        self.core_out_norm = RMSNorm(config.d_model, eps=config.norm_eps)

        # 4. Coda
        self.coda = nn.ModuleList(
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
                for _ in range(self.n_coda_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        total_unique = max(1, self.n_prelude_layers + self.n_core_layers + self.n_coda_layers)
        init_transformer_weights(self, std=0.02, residual_scale=total_unique)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @property
    def supports_variable_steps(self) -> bool:
        return True

    def _sample_train_depth(self, device: torch.device) -> int:
        """Huginn LogNormal-Poisson randomized recurrence depth sampler."""
        mean_r = max(1.0, float(self.config.num_steps))
        sigma = self.depth_sigma
        mu = math.log(mean_r) - 0.5 * (sigma ** 2)
        z = torch.randn((), device="cpu").item()
        rate = math.exp(mu + sigma * z)
        # Poisson draw via PyTorch RNG (respects torch.manual_seed for reproducibility!)
        k = int(torch.poisson(torch.tensor(max(0.1, rate), dtype=torch.float32)).item()) + 1
        return max(self.min_train_steps, min(self.max_train_steps, k))

    def _core_step(
        self,
        s: torch.Tensor,
        e_pre: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = self.adapter(torch.cat([s, e_pre], dim=-1))
        for blk in self.core:
            x = blk(x, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.core_out_norm(x)

    def readout_from_latent(
        self, s: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply Coda + final_norm + lm_head to an intermediate recurrent state `s`."""
        x = s
        for blk in self.coda:
            x = blk(x, is_causal=self.config.is_causal, attention_mask=attention_mask)
        return self.lm_head(self.final_norm(x))

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ModelOutput:
        if num_steps is not None:
            T = int(num_steps)
        elif self.training and self.randomize_depth:
            T = self._sample_train_depth(input_ids.device)
        else:
            T = int(self.config.num_steps)
        if T < 1:
            raise ValueError(f"num_steps must be >= 1, got {T}")

        # 1. Prelude
        e = self.emb_drop(self.tok_emb(input_ids))
        for blk in self.prelude:
            e = blk(e, is_causal=self.config.is_causal, attention_mask=attention_mask)
        e_pre = self.prelude_norm(e)

        # 2. Initial latent state s_0
        if self.training and self.init_state_std > 0.0:
            s = torch.randn_like(e_pre) * self.init_state_std
        else:
            s = torch.zeros_like(e_pre)

        latents: Optional[List[torch.Tensor]] = [e_pre] if return_latents else None

        # 3. Recurrent loop with truncated BPTT during training
        k_grad = self.bptt_steps if (self.training and self.bptt_steps > 0) else T
        no_grad_steps = max(0, T - k_grad) if self.training else 0

        if no_grad_steps > 0:
            e_det = e_pre.detach()
            with torch.no_grad():
                for _ in range(no_grad_steps):
                    s = self._core_step(s, e_det, attention_mask)
                    if latents is not None:
                        latents.append(s)
            s = s.detach()

        # Differentiable final k steps (Prelude receives full gradients via live `e_pre`!)
        for _ in range(T - no_grad_steps):
            s = self._core_step(s, e_pre, attention_mask)
            if latents is not None:
                latents.append(s)

        # 4. Coda + Readout
        logits = self.readout_from_latent(s, attention_mask=attention_mask)
        steps_used = torch.tensor(float(T), device=input_ids.device, dtype=torch.float32)
        eff_depth = float(self.n_prelude_layers + T * self.n_core_layers + self.n_coda_layers)

        return ModelOutput(
            logits=logits,
            aux_loss=None,
            steps_used=steps_used,
            halt_probs=None,
            latents=latents,
            metrics={
                "effective_depth": eff_depth,
                "no_grad_steps": float(no_grad_steps),
                "bptt_steps": float(T - no_grad_steps),
            },
        )
