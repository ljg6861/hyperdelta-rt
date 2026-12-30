"""Self-contained HuggingFace PretrainedConfig for HyperDelta-RT v2.4.

Zero external repository imports: safe to copy directly into an exported
HuggingFace model directory for standalone `python -I` + `trust_remote_code=True` loading.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from transformers import PretrainedConfig


def _default_swiglu_hidden_dim(d_model: int, multiple_of: int = 64) -> int:
    """Compute standard Llama-style SwiGLU hidden dim (~8/3 * d_model, rounded)."""
    hidden = int(2 * (4 * int(d_model)) / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class HyperDeltaV24HFConfig(PretrainedConfig):
    """HuggingFace configuration for `HyperDelta-RT v2.4` (`AutoConfig` / `trust_remote_code=True`).

    Exposes standard HF attributes (`hidden_size`, `vocab_size`, `num_attention_heads`,
    `num_hidden_layers`, `max_position_embeddings`, `bos_token_id`, `eos_token_id`,
    `pad_token_id`, `tie_word_embeddings`) plus v2.4 controls (`default_num_steps` /
    `eval_num_steps`, `eval_k`, `emb_dropout`, `attn_dropout`, `z_loss_weight`).
    """

    model_type = "hyperdelta_v24"

    def __init__(
        self,
        vocab_size: int = 32768,
        d_model: int = 768,
        hidden_size: Optional[int] = None,
        n_heads: int = 6,
        n_kv_heads: Optional[int] = None,
        d_ff: Optional[int] = None,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
        emb_dropout: Optional[float] = None,
        attn_dropout: Optional[float] = None,
        z_loss_weight: float = 0.0,
        is_causal: bool = True,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
        tie_word_embeddings: Optional[bool] = None,
        tie_embeddings: Optional[bool] = None,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        num_steps: int = 4,
        default_num_steps: Optional[int] = None,
        eval_num_steps: Optional[int] = None,
        eval_k: int = 1,
        hf_randomize_depth: bool = False,
        extra: Optional[Dict[str, Any]] = None,
        auto_map: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> None:
        resolved_d = int(hidden_size) if hidden_size is not None else int(d_model)
        resolved_d_ff = int(d_ff) if d_ff is not None else _default_swiglu_hidden_dim(resolved_d)
        resolved_n_heads = int(kwargs.pop("num_attention_heads", n_heads))
        resolved_max_len = int(kwargs.pop("max_position_embeddings", max_seq_len))
        if tie_word_embeddings is not None:
            resolved_tie = bool(tie_word_embeddings)
        elif tie_embeddings is not None:
            resolved_tie = bool(tie_embeddings)
        else:
            resolved_tie = True

        if default_num_steps is not None:
            resolved_eval_steps = max(1, int(default_num_steps))
        elif eval_num_steps is not None:
            resolved_eval_steps = max(1, int(eval_num_steps))
        else:
            resolved_eval_steps = 8

        kwargs.pop("num_hidden_layers", None)
        kwargs.pop("intermediate_size", None)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=resolved_tie,
            **kwargs,
        )

        self.vocab_size = int(vocab_size)
        self.d_model = resolved_d
        self.hidden_size = resolved_d
        self.n_heads = resolved_n_heads
        self.num_attention_heads = resolved_n_heads
        self.n_kv_heads = int(n_kv_heads) if n_kv_heads is not None else None
        self.d_ff = resolved_d_ff
        self.intermediate_size = resolved_d_ff
        self.max_seq_len = resolved_max_len
        self.max_position_embeddings = resolved_max_len
        self.dropout = float(dropout)
        ex_dict: Dict[str, Any] = dict(extra) if extra is not None else {}
        self.emb_dropout = float(
            emb_dropout if emb_dropout is not None else ex_dict.get("emb_dropout", self.dropout)
        )
        self.attn_dropout = float(
            attn_dropout if attn_dropout is not None else ex_dict.get("attn_dropout", self.dropout)
        )
        self.z_loss_weight = float(
            z_loss_weight if z_loss_weight else ex_dict.get("z_loss_weight", 0.0)
        )
        self.is_causal = bool(is_causal)
        self.rope_base = float(rope_base)
        self.norm_eps = float(norm_eps)
        self.tie_embeddings = resolved_tie
        self.num_steps = max(1, int(num_steps))
        self.default_num_steps = resolved_eval_steps
        self.eval_num_steps = resolved_eval_steps
        self.num_hidden_layers = 2 + resolved_eval_steps
        self.eval_k = max(1, int(eval_k))
        self.hf_randomize_depth = bool(hf_randomize_depth)
        self.extra: Dict[str, Any] = ex_dict

        if auto_map is None:
            self.auto_map = {
                "AutoConfig": "configuration_hyperdelta_v24.HyperDeltaV24HFConfig",
                "AutoModel": "modeling_hyperdelta_v24.HyperDeltaV24HFModel",
                "AutoModelForCausalLM": "modeling_hyperdelta_v24.HyperDeltaV24HFForCausalLM",
            }
        else:
            self.auto_map = dict(auto_map)

    def resolved_n_kv_heads(self) -> int:
        return self.n_heads if self.n_kv_heads is None else int(self.n_kv_heads)

    def resolved_d_ff(self) -> int:
        return _default_swiglu_hidden_dim(self.d_model) if self.d_ff is None else int(self.d_ff)
