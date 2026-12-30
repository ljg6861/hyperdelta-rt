"""Standalone HuggingFace `trust_remote_code=True` exporter for HyperDelta-RT v2.4.

Exports any `HyperDeltaV24` (or `HyperDeltaV23`) `.pt` checkpoint into a 100% self-contained
HuggingFace directory with ZERO external repository imports:
- `config.json` (`model_type="hyperdelta_v24"`, `default_num_steps`, `eval_num_steps`, `eval_k`, `auto_map`)
- `model.safetensors` (safetensors with tied embeddings)
- `configuration_hyperdelta_v24.py`
- `modeling_hyperdelta_v24.py`
- `triton_h_deltascan_v24.py` (optional CUDA speed boost when `LRT_TRITON_SCAN=1`, zero static import dependency)
- Tokenizer files copied from `tokenizer_dir` (if provided)

Supports runtime `LRT_EVAL_T=<int>` and `LRT_EVAL_K=<int>` overrides without re-exporting!
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
_MODELS_DIR = _THIS_DIR / "models"
if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))

from configuration_hyperdelta_v24 import HyperDeltaV24HFConfig  # type: ignore[import-not-found]
from modeling_hyperdelta_v24 import (  # type: ignore[import-not-found]
    HyperDeltaV24HFForCausalLM,
    HyperDeltaV24HFModel,
    HyperDeltaV24HFPreTrainedModel,
    StandaloneHyperDeltaV24,
)
from configuration_hyperdelta_v25 import HyperDeltaV25HFConfig  # type: ignore[import-not-found]
from modeling_hyperdelta_v25 import (  # type: ignore[import-not-found]
    HyperDeltaV25HFForCausalLM,
    HyperDeltaV25HFModel,
    HyperDeltaV25HFPreTrainedModel,
    StandaloneHyperDeltaV25,
)

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "chat_template.jinja",
    "provenance.json",
)


def _strip_wrapper_prefixes(key: str) -> str:
    out = key
    changed = True
    while changed:
        changed = False
        for prefix in ("module.", "_orig_mod."):
            if out.startswith(prefix):
                out = out[len(prefix) :]
                changed = True
    return out


def _read_tokenizer_special_ids(
    tokenizer_dir: Optional[Union[str, Path]],
) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    if tokenizer_dir is None:
        return None, None, None, None
    tdir = Path(tokenizer_dir)
    if not tdir.exists():
        return None, None, None, None

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tdir))
        return len(tok), tok.bos_token_id, tok.eos_token_id, tok.pad_token_id
    except Exception:
        pass

    vocab_size: Optional[int] = None
    bos_id: Optional[int] = None
    eos_id: Optional[int] = None
    pad_id: Optional[int] = None

    tok_json = tdir / "tokenizer.json"
    tok_cfg = tdir / "tokenizer_config.json"
    token_to_id: Dict[str, int] = {}
    if tok_json.exists():
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        vocab = data.get("model", {}).get("vocab", {})
        if isinstance(vocab, dict):
            token_to_id.update({str(k): int(v) for k, v in vocab.items()})
        elif isinstance(vocab, list):
            for idx, entry in enumerate(vocab):
                if isinstance(entry, list) and len(entry) >= 1:
                    token_to_id[str(entry[0])] = idx
        for added in data.get("added_tokens", []):
            if isinstance(added, dict) and "content" in added and "id" in added:
                token_to_id[str(added["content"])] = int(added["id"])
        if token_to_id:
            vocab_size = max(token_to_id.values()) + 1

    if tok_cfg.exists():
        cfg = json.loads(tok_cfg.read_text(encoding="utf-8"))

        def _extract_tok_str(val: Any) -> Optional[str]:
            if isinstance(val, str):
                return val
            if isinstance(val, dict) and isinstance(val.get("content"), str):
                return str(val["content"])
            return None

        b_s = _extract_tok_str(cfg.get("bos_token"))
        e_s = _extract_tok_str(cfg.get("eos_token"))
        p_s = _extract_tok_str(cfg.get("pad_token"))
        if b_s in token_to_id:
            bos_id = token_to_id[b_s]
        if e_s in token_to_id:
            eos_id = token_to_id[e_s]
        if p_s in token_to_id:
            pad_id = token_to_id[p_s]

    return vocab_size, bos_id, eos_id, pad_id


def build_hf_config_v24(
    model_cfg: Union[Mapping[str, Any], Any],
    *,
    default_num_steps: int = 8,
    eval_k: int = 1,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    tokenizer_dir: Optional[Union[str, Path]] = None,
    hf_randomize_depth: bool = False,
) -> HyperDeltaV24HFConfig:
    if is_dataclass(model_cfg):
        cfg_d: Dict[str, Any] = asdict(model_cfg)
    elif isinstance(model_cfg, Mapping):
        cfg_d = dict(model_cfg)
    else:
        raise TypeError(f"Unsupported model_cfg type: {type(model_cfg)}")

    _, tok_bos, tok_eos, tok_pad = _read_tokenizer_special_ids(tokenizer_dir)

    resolved_bos = int(bos_token_id) if bos_token_id is not None else (int(tok_bos) if tok_bos is not None else 0)
    resolved_eos = int(eos_token_id) if eos_token_id is not None else (int(tok_eos) if tok_eos is not None else 1)
    if pad_token_id is not None:
        resolved_pad = int(pad_token_id)
    elif tok_pad is not None:
        resolved_pad = int(tok_pad)
    else:
        resolved_pad = int(cfg_d.get("pad_token_id", 2))

    tie_val = cfg_d.get("tie_word_embeddings", cfg_d.get("tie_embeddings", True))
    extra = dict(cfg_d.get("extra", {}) or {})
    extra.setdefault("fixed_ws_block_size", True)

    return HyperDeltaV24HFConfig(
        vocab_size=int(cfg_d["vocab_size"]),
        d_model=int(cfg_d["d_model"]),
        n_heads=int(cfg_d["n_heads"]),
        n_kv_heads=cfg_d.get("n_kv_heads", None),
        d_ff=cfg_d.get("d_ff", None),
        max_seq_len=int(cfg_d.get("max_seq_len", 2048)),
        dropout=float(cfg_d.get("dropout", 0.0)),
        emb_dropout=float(extra.get("emb_dropout", cfg_d.get("dropout", 0.0))),
        attn_dropout=float(extra.get("attn_dropout", cfg_d.get("dropout", 0.0))),
        z_loss_weight=float(extra.get("z_loss_weight", 0.0)),
        is_causal=bool(cfg_d.get("is_causal", True)),
        rope_base=float(cfg_d.get("rope_base", 10000.0)),
        norm_eps=float(cfg_d.get("norm_eps", 1e-6)),
        tie_word_embeddings=bool(tie_val),
        bos_token_id=resolved_bos,
        eos_token_id=resolved_eos,
        pad_token_id=resolved_pad,
        num_steps=int(cfg_d.get("num_steps", 4)),
        default_num_steps=max(1, int(default_num_steps)),
        eval_num_steps=max(1, int(default_num_steps)),
        eval_k=max(1, int(eval_k)),
        hf_randomize_depth=bool(hf_randomize_depth),
        extra=extra,
    )


def convert_v24_state_dict_to_hf(
    v24_state_dict: Mapping[str, torch.Tensor],
    *,
    tie_word_embeddings: bool = True,
) -> Dict[str, torch.Tensor]:
    hf_sd: Dict[str, torch.Tensor] = {}
    lm_head_w: Optional[torch.Tensor] = None

    for raw_k, tensor in v24_state_dict.items():
        k = _strip_wrapper_prefixes(str(raw_k))
        if k == "lm_head.weight":
            lm_head_w = tensor
            continue
        hf_sd[f"model.core.{k}"] = tensor

    if tie_word_embeddings:
        if "model.core.tok_emb.weight" not in hf_sd:
            raise KeyError("Source state_dict is missing `tok_emb.weight`")
        hf_sd["lm_head.weight"] = hf_sd["model.core.tok_emb.weight"]
    else:
        if lm_head_w is None:
            raise KeyError("Untied model state_dict is missing `lm_head.weight`")
        hf_sd["lm_head.weight"] = lm_head_w

    return hf_sd


def _extract_ckpt_payload(
    ckpt_or_model: Union[str, Path, nn.Module, Mapping[str, Any]],
    *,
    use_ema: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    if isinstance(ckpt_or_model, nn.Module):
        cfg = getattr(ckpt_or_model, "config", None)
        if cfg is None:
            raise ValueError("Live model instance must expose `.config`")
        cfg_d = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
        sd = {k: v.detach().cpu() for k, v in ckpt_or_model.state_dict().items()}
        return sd, cfg_d

    if isinstance(ckpt_or_model, (str, Path)):
        payload = torch.load(str(ckpt_or_model), map_location="cpu", weights_only=False)
    elif isinstance(ckpt_or_model, Mapping):
        payload = dict(ckpt_or_model)
    else:
        raise TypeError(f"Unsupported ckpt_path type: {type(ckpt_or_model)}")

    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint must deserialize to a mapping")

    if use_ema and "ema_state_dict" in payload and payload["ema_state_dict"] is not None:
        sd = dict(payload["ema_state_dict"])
    elif "model_state_dict" in payload:
        sd = dict(payload["model_state_dict"])
    elif "state_dict" in payload:
        sd = dict(payload["state_dict"])
    elif "model" in payload and isinstance(payload["model"], Mapping):
        sd = dict(payload["model"])
    else:
        raise KeyError(
            f"Checkpoint missing model_state_dict / state_dict / ema_state_dict; keys={sorted(payload.keys())}"
        )

    cfg_raw = payload.get("model_config") or payload.get("config")
    if cfg_raw is None:
        raise KeyError("Checkpoint missing `model_config` or `config`")
    cfg_d = asdict(cfg_raw) if is_dataclass(cfg_raw) else dict(cfg_raw)
    return sd, cfg_d


def export_hf_model_v24_dir(
    ckpt_path: Union[str, Path, nn.Module, Mapping[str, Any]],
    tokenizer_dir: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
    default_num_steps: int = 8,
    eval_k: int = 1,
    *,
    use_ema: bool = False,
    dtype: Optional[torch.dtype] = None,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    model_config_override: Optional[Mapping[str, Any]] = None,
    include_triton_kernel: bool = True,
) -> Path:
    """Export a `HyperDeltaV24` checkpoint into a 100% self-contained HF directory."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    raw_sd, cfg_d = _extract_ckpt_payload(ckpt_path, use_ema=use_ema)
    if model_config_override is not None:
        cfg_d = dict(cfg_d)
        for k, v in model_config_override.items():
            if k == "extra" and isinstance(v, Mapping):
                merged_ex = dict(cfg_d.get("extra", {}) or {})
                merged_ex.update(dict(v))
                cfg_d["extra"] = merged_ex
            else:
                cfg_d[k] = v

    hf_cfg = build_hf_config_v24(
        cfg_d,
        default_num_steps=default_num_steps,
        eval_k=eval_k,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        tokenizer_dir=tokenizer_dir,
    )

    hf_model = HyperDeltaV24HFForCausalLM(hf_cfg)
    hf_sd = convert_v24_state_dict_to_hf(raw_sd, tie_word_embeddings=hf_cfg.tie_word_embeddings)
    hf_model.load_state_dict(hf_sd, strict=True)
    if hf_cfg.tie_word_embeddings:
        hf_model.tie_weights()
    if dtype is not None:
        hf_model = hf_model.to(dtype=dtype)
    hf_model.eval()

    hf_model.save_pretrained(str(out_path), safe_serialization=True)

    copy_files = ["configuration_hyperdelta_v24.py", "modeling_hyperdelta_v24.py"]
    if include_triton_kernel and (_MODELS_DIR / "triton_h_deltascan_v24.py").exists():
        copy_files.append("triton_h_deltascan_v24.py")
    for fname in copy_files:
        src_file = _MODELS_DIR / fname
        if not src_file.exists():
            raise FileNotFoundError(f"Missing standalone HF module: {src_file}")
        shutil.copy2(src_file, out_path / fname)

    if tokenizer_dir is not None:
        tok_path = Path(tokenizer_dir)
        if not tok_path.exists():
            raise FileNotFoundError(f"tokenizer_dir does not exist: {tok_path}")
        for fname in _TOKENIZER_FILES:
            src_tok = tok_path / fname
            if src_tok.exists() and src_tok.is_file():
                shutil.copy2(src_tok, out_path / fname)

    return out_path


def _is_v25_config(cfg_d: Mapping[str, Any]) -> bool:
    ex = cfg_d.get("extra", {}) or {}
    if isinstance(ex, Mapping):
        if str(ex.get("arch_version", "")).lower() == "v2.5":
            return True
        if "n_core_layers" in ex or "v25_preset" in ex:
            return True
    return str(cfg_d.get("model_type", "")).lower() == "hyperdelta_v25"


def build_hf_config_v25(
    model_cfg: Union[Mapping[str, Any], Any],
    *,
    default_num_steps: int = 2,
    eval_k: int = 1,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    tokenizer_dir: Optional[Union[str, Path]] = None,
    hf_randomize_depth: bool = False,
) -> HyperDeltaV25HFConfig:
    if is_dataclass(model_cfg):
        cfg_d: Dict[str, Any] = asdict(model_cfg)
    elif isinstance(model_cfg, Mapping):
        cfg_d = dict(model_cfg)
    else:
        raise TypeError(f"Unsupported model_cfg type: {type(model_cfg)}")

    _, tok_bos, tok_eos, tok_pad = _read_tokenizer_special_ids(tokenizer_dir)

    resolved_bos = int(bos_token_id) if bos_token_id is not None else (int(tok_bos) if tok_bos is not None else 0)
    resolved_eos = int(eos_token_id) if eos_token_id is not None else (int(tok_eos) if tok_eos is not None else 1)
    if pad_token_id is not None:
        resolved_pad = int(pad_token_id)
    elif tok_pad is not None:
        resolved_pad = int(tok_pad)
    else:
        resolved_pad = int(cfg_d.get("pad_token_id", 2))

    tie_val = cfg_d.get("tie_word_embeddings", cfg_d.get("tie_embeddings", True))
    extra = dict(cfg_d.get("extra", {}) or {})
    extra["arch_version"] = "v2.5"

    return HyperDeltaV25HFConfig(
        vocab_size=int(cfg_d["vocab_size"]),
        d_model=int(cfg_d["d_model"]),
        n_heads=int(cfg_d["n_heads"]),
        d_ff=cfg_d.get("d_ff", None),
        max_seq_len=int(cfg_d.get("max_seq_len", 2048)),
        dropout=float(cfg_d.get("dropout", 0.0)),
        emb_dropout=float(extra.get("emb_dropout", cfg_d.get("dropout", 0.0))),
        attn_dropout=float(extra.get("attn_dropout", cfg_d.get("dropout", 0.0))),
        z_loss_weight=float(extra.get("z_loss_weight", 0.0)),
        is_causal=bool(cfg_d.get("is_causal", True)),
        norm_eps=float(cfg_d.get("norm_eps", 1e-6)),
        tie_word_embeddings=bool(tie_val),
        bos_token_id=resolved_bos,
        eos_token_id=resolved_eos,
        pad_token_id=resolved_pad,
        n_prelude_layers=int(extra.get("n_prelude_layers", 1)),
        n_core_layers=int(extra.get("n_core_layers", 8)),
        n_coda_layers=int(extra.get("n_coda_layers", 1)),
        bookend_window=int(extra.get("bookend_window", 512)),
        delta_head_ratio=float(extra.get("delta_head_ratio", 0.5)),
        pos_encoding=str(extra.get("pos_encoding", "alibi")),
        rope_base=float(extra.get("rope_base", cfg_d.get("rope_base", 10000.0))),
        delta_gate_init=str(extra.get("delta_gate_init", "spectral")),
        dw_conv_mode=str(extra.get("dw_conv_mode", "shared")),
        head_o_norm=bool(extra.get("head_o_norm", False)),
        emb_scale_sqrt_d=bool(extra.get("emb_scale_sqrt_d", False)),
        qk_norm_init=float(extra.get("qk_norm_init", 1.0)),
        lyapunov_eps=float(extra.get("lyapunov_eps", 0.10)),
        clean_t0_core=bool(extra.get("clean_t0_core", False)),
        num_steps=int(cfg_d.get("num_steps", 2)),
        default_num_steps=max(1, int(default_num_steps)),
        eval_num_steps=max(1, int(default_num_steps)),
        eval_k=max(1, int(eval_k)),
        hf_randomize_depth=bool(hf_randomize_depth),
        extra=extra,
    )


def _resolve_export_defaults(
    cfg_d: Mapping[str, Any],
    default_num_steps: Optional[int],
    eval_k: Optional[int],
    *,
    is_v25: bool,
) -> Tuple[int, int]:
    ex = cfg_d.get("extra", {}) or {}
    if default_num_steps is not None:
        res_t = max(1, int(default_num_steps))
    else:
        raw_t = int(cfg_d.get("num_steps", 2 if is_v25 else 8))
        t_max = ex.get("t_train_max", None) if isinstance(ex, Mapping) else None
        if t_max is not None:
            raw_t = min(raw_t, int(t_max))
        res_t = max(1, raw_t)
    if eval_k is not None:
        res_k = max(1, int(eval_k))
    else:
        res_k = max(1, int(ex.get("k_eval", 1) if isinstance(ex, Mapping) else 1))
    return res_t, res_k


def _apply_export_dropout_overrides(
    cfg_d: Dict[str, Any],
    export_dropout: Optional[float],
    export_emb_dropout: Optional[float],
    export_attn_dropout: Optional[float],
) -> Dict[str, Any]:
    if export_dropout is None and export_emb_dropout is None and export_attn_dropout is None:
        return cfg_d
    out = dict(cfg_d)
    ex = dict(out.get("extra", {}) or {})
    if export_dropout is not None:
        out["dropout"] = float(export_dropout)
    if export_emb_dropout is not None:
        ex["emb_dropout"] = float(export_emb_dropout)
    if export_attn_dropout is not None:
        ex["attn_dropout"] = float(export_attn_dropout)
    out["extra"] = ex
    return out


def export_hf_model_v25_dir(
    ckpt_path: Union[str, Path, nn.Module, Mapping[str, Any]],
    tokenizer_dir: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
    default_num_steps: Optional[int] = None,
    eval_k: Optional[int] = None,
    *,
    use_ema: bool = False,
    dtype: Optional[torch.dtype] = None,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    model_config_override: Optional[Mapping[str, Any]] = None,
    export_dropout: Optional[float] = None,
    export_emb_dropout: Optional[float] = None,
    export_attn_dropout: Optional[float] = None,
    include_triton_kernel: bool = True,
) -> Path:
    """Export a `HyperDeltaV25` checkpoint into a 100% self-contained HF directory."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    raw_sd, cfg_d = _extract_ckpt_payload(ckpt_path, use_ema=use_ema)
    if model_config_override is not None:
        cfg_d = dict(cfg_d)
        for k, v in model_config_override.items():
            if k == "extra" and isinstance(v, Mapping):
                merged_ex = dict(cfg_d.get("extra", {}) or {})
                merged_ex.update(dict(v))
                cfg_d["extra"] = merged_ex
            else:
                cfg_d[k] = v

    cfg_d = _apply_export_dropout_overrides(cfg_d, export_dropout, export_emb_dropout, export_attn_dropout)
    res_t, res_k = _resolve_export_defaults(cfg_d, default_num_steps, eval_k, is_v25=True)

    hf_cfg = build_hf_config_v25(
        cfg_d,
        default_num_steps=res_t,
        eval_k=res_k,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        tokenizer_dir=tokenizer_dir,
    )

    hf_model = HyperDeltaV25HFForCausalLM(hf_cfg)
    hf_sd = convert_v24_state_dict_to_hf(raw_sd, tie_word_embeddings=hf_cfg.tie_word_embeddings)
    hf_model.load_state_dict(hf_sd, strict=True)
    if hf_cfg.tie_word_embeddings:
        hf_model.tie_weights()
    if dtype is not None:
        hf_model = hf_model.to(dtype=dtype)
    hf_model.eval()

    hf_model.save_pretrained(str(out_path), safe_serialization=True)

    copy_files = ["configuration_hyperdelta_v25.py", "modeling_hyperdelta_v25.py"]
    if include_triton_kernel and (_MODELS_DIR / "triton_h_deltascan_v24.py").exists():
        copy_files.append("triton_h_deltascan_v24.py")
    for fname in copy_files:
        src_file = _MODELS_DIR / fname
        if not src_file.exists():
            raise FileNotFoundError(f"Missing standalone HF module: {src_file}")
        shutil.copy2(src_file, out_path / fname)

    if tokenizer_dir is not None:
        tok_path = Path(tokenizer_dir)
        if not tok_path.exists():
            raise FileNotFoundError(f"tokenizer_dir does not exist: {tok_path}")
        for fname in _TOKENIZER_FILES:
            src_tok = tok_path / fname
            if src_tok.exists() and src_tok.is_file():
                shutil.copy2(src_tok, out_path / fname)

    return out_path


def export_hf_model_auto_dir(
    ckpt_path: Union[str, Path, nn.Module, Mapping[str, Any]],
    tokenizer_dir: Optional[Union[str, Path]],
    out_dir: Union[str, Path],
    default_num_steps: Optional[int] = None,
    eval_k: Optional[int] = None,
    *,
    use_ema: bool = False,
    dtype: Optional[torch.dtype] = None,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    model_config_override: Optional[Mapping[str, Any]] = None,
    export_dropout: Optional[float] = None,
    export_emb_dropout: Optional[float] = None,
    export_attn_dropout: Optional[float] = None,
    include_triton_kernel: bool = True,
) -> Path:
    """Auto-detect v2.4 vs v2.5 checkpoint and export into a standalone HF directory."""
    _, cfg_d = _extract_ckpt_payload(ckpt_path, use_ema=use_ema)
    is_v25 = _is_v25_config(cfg_d)
    res_t, res_k = _resolve_export_defaults(cfg_d, default_num_steps, eval_k, is_v25=is_v25)
    if is_v25:
        return export_hf_model_v25_dir(
            ckpt_path=ckpt_path,
            tokenizer_dir=tokenizer_dir,
            out_dir=out_dir,
            default_num_steps=res_t,
            eval_k=res_k,
            use_ema=use_ema,
            dtype=dtype,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            model_config_override=model_config_override,
            export_dropout=export_dropout,
            export_emb_dropout=export_emb_dropout,
            export_attn_dropout=export_attn_dropout,
            include_triton_kernel=include_triton_kernel,
        )
    merged_ov = dict(model_config_override or {})
    if export_dropout is not None:
        merged_ov["dropout"] = float(export_dropout)
    if export_emb_dropout is not None or export_attn_dropout is not None:
        ex_ov = dict(merged_ov.get("extra", {}) or {})
        if export_emb_dropout is not None:
            ex_ov["emb_dropout"] = float(export_emb_dropout)
        if export_attn_dropout is not None:
            ex_ov["attn_dropout"] = float(export_attn_dropout)
        merged_ov["extra"] = ex_ov
    return export_hf_model_v24_dir(
        ckpt_path=ckpt_path,
        tokenizer_dir=tokenizer_dir,
        out_dir=out_dir,
        default_num_steps=res_t,
        eval_k=res_k,
        use_ema=use_ema,
        dtype=dtype,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        model_config_override=merged_ov or None,
        include_triton_kernel=include_triton_kernel,
    )


def _parse_dtype(name: Optional[str]) -> Optional[torch.dtype]:
    if name is None or name.lower() == "none":
        return None
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype '{name}', choose from {sorted(mapping.keys())}")
    return mapping[key]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HyperDeltaV24 checkpoint to standalone HF dir")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to HyperDeltaV24 .pt checkpoint")
    parser.add_argument("--tokenizer-dir", type=str, default=None, help="Path to HF tokenizer directory")
    parser.add_argument("--out-dir", type=str, required=True, help="Output HuggingFace model directory")
    parser.add_argument(
        "--default-num-steps",
        "--eval-num-steps",
        dest="default_num_steps",
        type=int,
        default=None,
        help="Default test-time recurrent depth T* (default: auto-resolved from ckpt num_steps, capped <= t_train_max)",
    )
    parser.add_argument("--eval-k", type=int, default=None, help="Default test-time parallel worlds K (default: from ckpt)")
    parser.add_argument("--export-dropout", type=float, default=None, help="Optional dropout override in exported config.json (e.g. 0.05 for GLUE)")
    parser.add_argument("--export-emb-dropout", type=float, default=None, help="Optional emb_dropout override in exported config.json (e.g. 0.0 for GLUE)")
    parser.add_argument("--export-attn-dropout", type=float, default=None, help="Optional attn_dropout override in exported config.json")
    parser.add_argument("--use-ema", action="store_true", help="Export ema_state_dict if present")
    parser.add_argument("--dtype", type=str, default="none", help="Optional export dtype: none|fp32|bf16|fp16")
    parser.add_argument("--no-triton-copy", action="store_true", help="Skip copying triton_h_deltascan_v24.py")
    args = parser.parse_args()

    out = export_hf_model_auto_dir(
        ckpt_path=args.ckpt,
        tokenizer_dir=args.tokenizer_dir,
        out_dir=args.out_dir,
        default_num_steps=args.default_num_steps,
        eval_k=args.eval_k,
        use_ema=args.use_ema,
        dtype=_parse_dtype(args.dtype),
        export_dropout=args.export_dropout,
        export_emb_dropout=args.export_emb_dropout,
        export_attn_dropout=args.export_attn_dropout,
        include_triton_kernel=not bool(args.no_triton_copy),
    )
    print(f"[hf_export_v2] Exported self-contained HF model to: {out}")


if __name__ == "__main__":
    main()


__all__ = [
    "HyperDeltaV24HFConfig",
    "HyperDeltaV24HFPreTrainedModel",
    "HyperDeltaV24HFModel",
    "HyperDeltaV24HFForCausalLM",
    "StandaloneHyperDeltaV24",
    "HyperDeltaV25HFConfig",
    "HyperDeltaV25HFPreTrainedModel",
    "HyperDeltaV25HFModel",
    "HyperDeltaV25HFForCausalLM",
    "StandaloneHyperDeltaV25",
    "build_hf_config_v24",
    "build_hf_config_v25",
    "convert_v24_state_dict_to_hf",
    "export_hf_model_v24_dir",
    "export_hf_model_v25_dir",
    "export_hf_model_auto_dir",
]
