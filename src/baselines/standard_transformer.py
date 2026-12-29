"""Baseline 1: Modern Llama/GPT-style Standard Transformer (RMSNorm, RoPE, SwiGLU, GQA/SDPA).

Supports:
- Iso-Parameter configuration (matched unique parameter count to recurrent models)
- Iso-FLOP configuration (deeper/wider stack matching recurrent forward FLOPs)
- Explicit Chain-of-Thought autoregressive generation (`generate()`) for CoT comparator
- Both strictly causal (`is_causal=True`) and bidirectional (`is_causal=False`) modes
"""

from __future__ import annotations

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


class StandardTransformer(BaseModel):
    """Non-recurrent modern Pre-RMSNorm Transformer baseline."""

    def __init__(
        self,
        config: ModelConfig,
        num_layers: int = 6,
        qk_norm: bool = False,
    ) -> None:
        super().__init__(config)
        self.num_layers = int(num_layers)
        d_ff = config.resolved_d_ff()
        n_kv = config.resolved_n_kv_heads()

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.blocks = nn.ModuleList(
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
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        init_transformer_weights(self, std=0.02, residual_scale=max(1, self.num_layers))
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @property
    def supports_variable_steps(self) -> bool:
        return False

    def readout_from_latent(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(h))

    def forward(
        self,
        input_ids: torch.Tensor,
        num_steps: Optional[int] = None,
        return_latents: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ModelOutput:
        h = self.emb_drop(self.tok_emb(input_ids))
        latents: Optional[List[torch.Tensor]] = [h] if return_latents else None

        for block in self.blocks:
            h = block(h, is_causal=self.config.is_causal, attention_mask=attention_mask)
            if latents is not None:
                latents.append(h)

        logits = self.lm_head(self.final_norm(h))
        steps_used = torch.tensor(1.0, device=input_ids.device, dtype=torch.float32)
        return ModelOutput(
            logits=logits,
            aux_loss=None,
            steps_used=steps_used,
            halt_probs=None,
            latents=latents,
            metrics={"effective_depth": float(self.num_layers)},
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        eos_token_id: Optional[int] = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        """Greedy/sampled autoregressive decoding for Explicit-CoT comparator."""
        if not self.config.is_causal:
            raise ValueError("Autoregressive generate() requires is_causal=True")
        was_training = self.training
        self.eval()
        cur = input_ids
        finished = torch.zeros(cur.size(0), dtype=torch.bool, device=cur.device)
        try:
            for _ in range(max_new_tokens):
                out = self.forward(cur)
                next_logits = out.logits[:, -1, :]
                if temperature <= 0.0:
                    next_tok = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(next_logits / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                if eos_token_id is not None:
                    next_tok = torch.where(
                        finished[:, None],
                        torch.full_like(next_tok, eos_token_id),
                        next_tok,
                    )
                    finished = finished | (next_tok.squeeze(-1) == eos_token_id)
                cur = torch.cat([cur, next_tok], dim=1)
                if eos_token_id is not None and finished.all():
                    break
        finally:
            if was_training:
                self.train()
        return cur
