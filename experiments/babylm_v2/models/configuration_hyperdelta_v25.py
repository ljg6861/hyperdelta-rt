"""Self-contained HuggingFace PretrainedConfig for HyperDelta-RT v2.5.

Zero external repository imports: safe to copy directly into an exported
HuggingFace model directory for standalone `python -I` + `trust_remote_code=True` loading.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from transformers import PretrainedConfig


def _default_swiglu_hidden_dim(d_model: int, multiple_of: int = 64) -> int:
    hidden = int(2 * (4 * int(d_model)) / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class HyperDeltaV25HFConfig(PretrainedConfig):
    """HuggingFace configuration for `HyperDelta-RT v2.5` (`AutoConfig` / `trust_remote_code=True`).

    Records `n_prelude_layers`, `n_core_layers`, `n_coda_layers`, `bookend_window`, and
    `delta_head_ratio` both at top-level and inside `.extra` for Gate 3 O(N)/O(1)-state verification.
    """

    model_type = "hyperdelta_v25"

    def __init__(
        self,
        vocab_size: int = 32768,
        d_model: int = 512,
        hidden_size: Optional[int] = None,
        n_heads: int = 8,
        d_ff: Optional[int] = None,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
        emb_dropout: Optional[float] = None,
        attn_dropout: Optional[float] = None,
        z_loss_weight: float = 0.0,
        is_causal: bool = True,
        norm_eps: float = 1e-6,
        tie_word_embeddings: Optional[bool] = None,
        tie_embeddings: Optional[bool] = None,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        n_prelude_layers: Optional[int] = None,
        n_core_layers: Optional[int] = None,
        n_coda_layers: Optional[int] = None,
        bookend_window: Optional[int] = None,
        delta_head_ratio: Optional[float] = None,
        pos_encoding: Optional[str] = None,
        rope_base: Optional[float] = None,
        delta_gate_init: Optional[str] = None,
        dw_conv_mode: Optional[str] = None,
        head_o_norm: Optional[bool] = None,
        emb_scale_sqrt_d: Optional[bool] = None,
        qk_norm_init: Optional[float] = None,
        lyapunov_eps: Optional[float] = None,
        clean_t0_core: Optional[bool] = None,
        num_steps: int = 2,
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
            resolved_eval_steps = max(1, int(num_steps))

        kwargs.pop("num_hidden_layers", None)
        kwargs.pop("intermediate_size", None)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=resolved_tie,
            **kwargs,
        )

        ex_dict: Dict[str, Any] = dict(extra) if extra is not None else {}

        res_pre = int(n_prelude_layers if n_prelude_layers is not None else ex_dict.get("n_prelude_layers", 1))
        res_core = int(n_core_layers if n_core_layers is not None else ex_dict.get("n_core_layers", 8))
        res_coda = int(n_coda_layers if n_coda_layers is not None else ex_dict.get("n_coda_layers", 1))
        res_win = int(bookend_window if bookend_window is not None else ex_dict.get("bookend_window", 512))
        res_ratio = float(delta_head_ratio if delta_head_ratio is not None else ex_dict.get("delta_head_ratio", 0.5))
        res_pos = str(pos_encoding if pos_encoding is not None else ex_dict.get("pos_encoding", "alibi")).strip().lower()
        res_rope = float(rope_base if rope_base is not None else ex_dict.get("rope_base", 10000.0))
        res_dgi = str(delta_gate_init if delta_gate_init is not None else ex_dict.get("delta_gate_init", "spectral")).strip().lower()
        res_dwm = str(dw_conv_mode if dw_conv_mode is not None else ex_dict.get("dw_conv_mode", "shared")).strip().lower()
        res_hon = bool(head_o_norm if head_o_norm is not None else ex_dict.get("head_o_norm", False))
        res_esd = bool(emb_scale_sqrt_d if emb_scale_sqrt_d is not None else ex_dict.get("emb_scale_sqrt_d", False))
        res_qki = float(qk_norm_init if qk_norm_init is not None else ex_dict.get("qk_norm_init", 1.0))
        res_lyap = float(lyapunov_eps if lyapunov_eps is not None else ex_dict.get("lyapunov_eps", 0.10))
        res_ct0 = bool(clean_t0_core if clean_t0_core is not None else ex_dict.get("clean_t0_core", False))

        ex_dict["arch_version"] = "v2.5"
        ex_dict["n_prelude_layers"] = res_pre
        ex_dict["n_core_layers"] = res_core
        ex_dict["n_coda_layers"] = res_coda
        ex_dict["bookend_window"] = res_win
        ex_dict["delta_head_ratio"] = res_ratio
        ex_dict["pos_encoding"] = res_pos
        ex_dict["rope_base"] = res_rope
        ex_dict["delta_gate_init"] = res_dgi
        ex_dict["dw_conv_mode"] = res_dwm
        ex_dict["head_o_norm"] = res_hon
        ex_dict["emb_scale_sqrt_d"] = res_esd
        ex_dict["qk_norm_init"] = res_qki
        ex_dict["lyapunov_eps"] = res_lyap
        ex_dict["use_lyapunov_brake"] = (res_lyap > 0.0)
        ex_dict["clean_t0_core"] = res_ct0
        ex_dict["use_bookend_alibi"] = (res_pos == "alibi") and bool(ex_dict.get("use_bookend_alibi", True))
        ex_dict.setdefault("m_slots", 0)
        ex_dict.setdefault("d_w", 0)
        ex_dict.setdefault("n_ws_heads", 0)

        self.vocab_size = int(vocab_size)
        self.d_model = resolved_d
        self.hidden_size = resolved_d
        self.n_heads = resolved_n_heads
        self.num_attention_heads = resolved_n_heads
        self.d_ff = resolved_d_ff
        self.intermediate_size = resolved_d_ff
        self.max_seq_len = resolved_max_len
        self.max_position_embeddings = resolved_max_len
        self.dropout = float(dropout)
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
        self.norm_eps = float(norm_eps)
        self.tie_embeddings = resolved_tie

        self.n_prelude_layers = res_pre
        self.n_core_layers = res_core
        self.n_coda_layers = res_coda
        self.bookend_window = res_win
        self.delta_head_ratio = res_ratio
        self.pos_encoding = res_pos
        self.rope_base = res_rope
        self.delta_gate_init = res_dgi
        self.dw_conv_mode = res_dwm
        self.head_o_norm = res_hon
        self.emb_scale_sqrt_d = res_esd
        self.qk_norm_init = res_qki
        self.lyapunov_eps = res_lyap
        self.clean_t0_core = res_ct0

        self.num_steps = max(1, int(num_steps))
        self.default_num_steps = resolved_eval_steps
        self.eval_num_steps = resolved_eval_steps
        self.num_hidden_layers = res_pre + res_core * resolved_eval_steps + res_coda
        self.eval_k = max(1, int(eval_k))
        self.hf_randomize_depth = bool(hf_randomize_depth)
        self.extra: Dict[str, Any] = ex_dict

        if auto_map is None:
            self.auto_map = {
                "AutoConfig": "configuration_hyperdelta_v25.HyperDeltaV25HFConfig",
                "AutoModel": "modeling_hyperdelta_v25.HyperDeltaV25HFModel",
                "AutoModelForCausalLM": "modeling_hyperdelta_v25.HyperDeltaV25HFForCausalLM",
            }
        else:
            self.auto_map = dict(auto_map)

    def resolved_d_ff(self) -> int:
        return _default_swiglu_hidden_dim(self.d_model) if self.d_ff is None else int(self.d_ff)
