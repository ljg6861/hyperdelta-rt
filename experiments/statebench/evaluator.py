"""Official-parity Ai2 StateBench Evaluator (5-Way MC + Zero-CoT Generative EM + O(1) Streaming).

Implements 100% parity with `allenai/olmo-eval@e21cc26cde89d3f347d48d4b122d03f7d64c9761`
(`src/olmo_eval/evals/tasks/state_bench_lc.py` & `LogprobPerTokenMCAccuracyMetric`) plus
Zero-CoT greedy generative exact-match evaluation matching Ai2's Frontier LLM protocol
(arXiv:2611.03094 Fig 5).

Key capabilities:
1. Exact `LogprobPerTokenMCAccuracyMetric` (`acc_per_token`):
   - Per-choice score = `sum(log P(t_j | prefix, t_<j)) / max(num_tokens, 1)`
   - Exact Python `list.index(max(scores))` tie-breaking
   - Configurable `joiner` (`"\n"` for Phase 2 DT models trained on `prefix + "\n" + completion`;
     `" "` for Phase 3 pretrained models matching `olmo-eval` `format_request`), plus optional
     automatic alternate-joiner sensitivity check.
2. Zero-CoT greedy generative Exact Match (`gen_em`, `gen_em_ord`, `gen_var_acc`, `gen_string_em`)
   with strict state-assertion parsers covering ALL 6 official formats (`integer-code`,
   `integer-code-modular`, `spreadsheet-cells`, `spreadsheet-cells-modular`, `people-in-rooms`,
   `cube-painting`, `status-lights`, `ruler`).
3. Streaming O(1)-VRAM prefix-once + 5-way state fork scoring for `HyperDeltaRTv26` and
   `VanillaGDN` (keeping recurrent state `S` strictly in `float32` per `allenai/olmicro`
   eval requirements), with clean full-forward / KV-cache fallback for `StateBenchTransformer`
   and pretrained HF checkpoints (`HyperDelta-125M`, `HyperDelta-59M-BabyLM-v25-w3A`, etc.).
4. Explicit OOM / max-position recording — NEVER silently left-truncates prompts!
5. Peak CUDA VRAM (`torch.cuda.max_memory_allocated()`) & tok/s profiler per stratum.
6. Exact Ai2 bucketing + 95% Wilson CIs + side-by-side delta tables vs `official_baselines.json`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import pathlib
import re
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.statebench.data_pipeline import (
    OFFICIAL_HF_REPO,
    OFFICIAL_HF_REVISION_V2,
    OFFICIAL_TOKENIZER_NAME,
    TokenizerProtocol,
    load_statebench_tokenizer,
)

STATEBENCH_DIR = Path(__file__).resolve().parent
OFFICIAL_BASELINES_PATH = STATEBENCH_DIR / "official_baselines.json"

# Official StateBench v2 token strata (exact half-open intervals matching default.yaml / solvable.yaml)
OFFICIAL_TOKEN_STRATA: tuple[tuple[str, int, int | None], ...] = (
    ("tokens_under_2k", 0, 2048),
    ("tokens_4k", 2048, 4096),
    ("tokens_8k", 4096, 8192),
    ("tokens_16k", 8192, 16384),
    ("tokens_32k", 16384, 32768),
    ("tokens_64k", 32768, 65536),
    ("tokens_128k", 65536, 131072),
    ("tokens_256k", 131072, 262144),
    ("tokens_512k", 262144, 524288),
    ("tokens_1m", 524288, 1048576),
    ("tokens_2m_plus", 1048576, None),
)

# Official Ai2 Fig 2 log2 assignment buckets: [8, 16), [16, 32), ..., [32768, 65536)
ASSIGNMENT_LOG2_BUCKETS: tuple[tuple[str, int, int, float], ...] = tuple(
    (
        f"[{1 << k}, {1 << (k + 1)})",
        1 << k,
        1 << (k + 1),
        round((1 << k) * math.sqrt(2.0), 2),
    )
    for k in range(3, 16)
)

SENSITIVITY_DECILES: tuple[tuple[str, float, float], ...] = tuple(
    (f"[{i * 10}%, {(i + 1) * 10}%{']' if i == 9 else ')'}", i / 10.0, (i + 1) / 10.0)
    for i in range(10)
)


# ---------------------------------------------------------------------------
# 95% Wilson Confidence Interval & Bucket Helpers
# ---------------------------------------------------------------------------


def wilson_ci(correct: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return `(mean_pct, ci_low_pct, ci_high_pct)` using the exact Wilson score interval."""
    if total <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = correct / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (round(p * 100.0, 2), round(lo * 100.0, 2), round(hi * 100.0, 2))


def assign_log2_bucket(n_assignments: int) -> str:
    """Map an integer assignment count into Ai2 Fig 2's `[2^k, 2^{k+1})` bucket label."""
    if n_assignments < 8:
        return "<8"
    for label, lo, hi, _ in ASSIGNMENT_LOG2_BUCKETS:
        if lo <= n_assignments < hi:
            return label
    return ">=65536"


def assign_token_stratum(token_length: int) -> str:
    """Map a prefix token count into official StateBench half-open `token_stratum`."""
    for name, lo, hi in OFFICIAL_TOKEN_STRATA:
        if token_length >= lo and (hi is None or token_length < hi):
            return name
    return OFFICIAL_TOKEN_STRATA[-1][0]


def assign_sensitivity_decile(sensitivity_coverage: float) -> str:
    """Map `sensitivity_coverage in [0, 1]` to its decile bin label."""
    s = min(max(float(sensitivity_coverage), 0.0), 1.0)
    idx = min(9, int(math.floor(s * 10.0)))
    return SENSITIVITY_DECILES[idx][0]


# ---------------------------------------------------------------------------
# Exact Multi-Format State Assertion Parser (All 6 Official Formats)
# ---------------------------------------------------------------------------

_FORMAT_PATTERNS: dict[str, re.Pattern[str]] = {
    "integer-code": re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*\?=\s*([^\s;]+)\s*;"),
    "integer-code-modular": re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*\?=\s*([^\s;]+)\s*;"),
    "spreadsheet-cells": re.compile(r"(cell\s+[A-Z]\d+|scratch\s+cell)\s+contains\s+([^.\n]+?)\."),
    "spreadsheet-cells-modular": re.compile(r"(cell\s+[A-Z]\d+|scratch\s+cell)\s+contains\s+([^.\n]+?)\."),
    "people-in-rooms": re.compile(r"([A-Z][a-z]+)\s+is\s+in\s+the\s+([^.\n]+?)\."),
    "cube-painting": re.compile(r"(cube\s+\d+|mixing\s+cube)\s+is\s+([^.\n]+?)\."),
    "status-lights": re.compile(r"(light\s+[A-Z]|buffer\s+light)\s+displays\s+([^.\n]+?)\."),
    "ruler": re.compile(r"([a-z]+)\s+is\s+(\d+)\."),
}


def parse_state_assertions(
    text: str,
    formatter: str,
    *,
    expected_variables: Sequence[str] | None = None,
) -> dict[str, str]:
    """Parse a rendered StateBench completion into `{surface_var: surface_val}` strictly.

    Handles all 6 official formats (8 formatter YAMLs): `integer-code`, `integer-code-modular`,
    `spreadsheet-cells`, `spreadsheet-cells-modular`, `people-in-rooms`, `cube-painting`,
    `status-lights`, and `ruler`. If a variable appears multiple times in malformed output,
    only the first assertion is retained (preventing gaming via guessing multiple values).
    """
    cleaned = text.strip()
    if not cleaned:
        return {}
    # Truncate at first newline to enforce single-line zero-CoT assertion format
    first_line = cleaned.splitlines()[0].strip()

    pat = _FORMAT_PATTERNS.get(formatter)
    parsed: dict[str, str] = {}
    if pat is not None:
        for m in pat.finditer(first_line):
            var = re.sub(r"\s+", " ", m.group(1).strip())
            val = re.sub(r"\s+", " ", m.group(2).strip())
            if var not in parsed:
                parsed[var] = val
        return parsed

    # Generic fallback for custom formatters using known expected_variables
    if expected_variables:
        escaped = "|".join(re.escape(v) for v in sorted(expected_variables, key=len, reverse=True))
        generic = re.compile(rf"({escaped})\s*(?:\?=|contains|is in the|is|displays)\s*([^\s.;]+)")
        for m in generic.finditer(first_line):
            var = m.group(1).strip()
            val = m.group(2).strip()
            if var not in parsed:
                parsed[var] = val
    return parsed


@dataclass(frozen=True)
class GenerativeScore:
    gen_em: float          # 1.0 iff all queried registers (including TMP) match exactly
    gen_em_ord: float      # 1.0 iff all ordinary variables match exactly
    gen_var_acc: float     # fraction of queried registers matching exactly
    gen_string_em: float   # strict stripped string equality
    parsed_pred: dict[str, str]
    parsed_gold: dict[str, str]


def score_generative_completion(
    predicted_text: str,
    gold_completion: str,
    formatter: str,
    *,
    surface_variables: Sequence[str] | None = None,
    temporary_variable: str | None = None,
) -> GenerativeScore:
    """Compute strict zero-CoT generative exact-match metrics against the gold completion."""
    gold_map = parse_state_assertions(
        gold_completion, formatter, expected_variables=surface_variables
    )
    pred_map = parse_state_assertions(
        predicted_text, formatter, expected_variables=surface_variables
    )

    if not gold_map:
        str_em = 1.0 if predicted_text.strip() == gold_completion.strip() else 0.0
        return GenerativeScore(str_em, str_em, str_em, str_em, pred_map, gold_map)

    all_vars = list(gold_map.keys())
    matched_all = sum(1 for v in all_vars if pred_map.get(v) == gold_map[v])
    # Exact match requires every gold variable to match AND no extraneous bogus assertions
    gen_em = 1.0 if (matched_all == len(all_vars) and set(pred_map.keys()) == set(all_vars)) else 0.0
    gen_var_acc = matched_all / len(all_vars)

    if temporary_variable is not None and temporary_variable in gold_map:
        ord_vars = [v for v in all_vars if v != temporary_variable]
    else:
        ord_vars = all_vars
    matched_ord = sum(1 for v in ord_vars if pred_map.get(v) == gold_map[v])
    gen_em_ord = 1.0 if (ord_vars and matched_ord == len(ord_vars)) else 0.0

    pred_line = predicted_text.strip().splitlines()[0].strip() if predicted_text.strip() else ""
    str_em = 1.0 if pred_line == gold_completion.strip() else 0.0

    return GenerativeScore(
        gen_em=gen_em,
        gen_em_ord=gen_em_ord,
        gen_var_acc=gen_var_acc,
        gen_string_em=str_em,
        parsed_pred=pred_map,
        parsed_gold=gold_map,
    )


# ---------------------------------------------------------------------------
# Exact `olmo-eval` LogprobPerTokenMCAccuracyMetric
# ---------------------------------------------------------------------------


def select_mc_choice_per_token(
    total_logprobs: Sequence[float],
    token_counts: Sequence[int],
) -> tuple[int, list[float]]:
    """Exact replica of `olmo_eval.common.metrics.base.LogprobPerTokenMCAccuracyMetric`.

    Computes `score_k = total_logprobs[k] / max(token_counts[k], 1)` and returns
    `(scores.index(max(scores)), scores)` with exact Python first-index tie-breaking.
    """
    if not total_logprobs or len(total_logprobs) != len(token_counts):
        raise ValueError("total_logprobs and token_counts must be non-empty and equal length")
    scores = [float(lp) / max(int(nt), 1) for lp, nt in zip(total_logprobs, token_counts, strict=True)]
    pred_idx = scores.index(max(scores))
    return pred_idx, scores


# ---------------------------------------------------------------------------
# Unified Model Scoring & Streaming State Interface
# ---------------------------------------------------------------------------


def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits") and out.logits is not None:
        return out.logits
    if isinstance(out, (tuple, list)) and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Could not extract logits tensor from model output of type {type(out)}")


def _iter_block_states(obj: Any) -> Iterable[Any]:
    """Recursively flatten nested block-state containers (e.g. `core_states: List[List[BlockStreamState]]`)."""
    if obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_block_states(item)
    else:
        yield obj


def _assert_fp32_stream_state(state: Any) -> int:
    """Verify ALL recurrent delta state `S` tensors (prelude, nested core[t][l], coda, layers) are `float32`."""
    total_bytes = 0
    if hasattr(state, "memory_bytes") and callable(state.memory_bytes):
        total_bytes = int(state.memory_bytes())
    for attr in ("prelude_states", "core_states", "coda_states", "layer_states"):
        val = getattr(state, attr, None)
        for bst in _iter_block_states(val):
            s_tensor = getattr(bst, "delta_state", None)
            if isinstance(s_tensor, torch.Tensor) and s_tensor.dtype != torch.float32:
                raise RuntimeError(
                    f"PROTOCOL VIOLATION: recurrent state S in {attr} has dtype {s_tensor.dtype}, "
                    "expected torch.float32! (Per Ai2 olmicro eval docs, bf16 state silently degrades "
                    "long-context StateBench accuracy.)"
                )
    return total_bytes


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _get_max_position_embeddings(model: nn.Module) -> int | None:
    """Return hard positional limit ONLY for models with learned absolute position embeddings.

    RoPE / NoPE / recurrent models (`HyperDeltaRTv26`, `VanillaGDN`, `StateBenchTransformer`,
    `Olmo`, `Olmicro`) extrapolate dynamically beyond training context and return `None`.
    """
    cfg = getattr(model, "config", None)
    if cfg is not None:
        mtype = str(getattr(cfg, "model_type", "")).lower()
        if mtype in {"gpt2", "gpt_neo", "opt", "bloom"}:
            n_pos = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None)
            return int(n_pos) if n_pos is not None else None
    # Check for an nn.Embedding named pos_emb / wpe
    for attr in ("pos_emb", "wpe"):
        emb = getattr(model, attr, None)
        if isinstance(emb, nn.Embedding):
            return int(emb.num_embeddings)
    return None


def _supports_streaming(model: nn.Module) -> bool:
    has_prefill = hasattr(model, "prefill_streaming") and callable(model.prefill_streaming)
    has_step = (hasattr(model, "forward_chunk") and callable(model.forward_chunk)) or (
        hasattr(model, "forward_streaming") and callable(model.forward_streaming)
    )
    return has_prefill and has_step


def _prepare_prefill_and_continuations(
    prefix: str,
    choices: Sequence[str],
    joiner: str,
    tokenizer: TokenizerProtocol,
) -> tuple[list[int], list[int], list[list[int]], int]:
    """Build exact BPE-safe `(bare_prefix_ids, prefill_ids, cont_id_lists, boundary_fallbacks)`.

    - For `joiner == "\\n"` (or any joiner that merges backward into the tail of `prefix`, such as
      cl100k/Dolma2 `";\\n"` and `":\\n"`): prefills `encode(prefix + joiner)` so every continuation
      slices cleanly at `full_ids[len(prefill_ids):]` with 0 boundary merges and 100% token parity
      with `data_pipeline.tokenize_example`.
    - For `joiner == " "` (exact `allenai/olmo-eval` pretrained parity, where space merges forward
      into `" a"` / `" Alice"`): prefills `encode(prefix)` so continuations preserve exact
      forward-merged space tokens `encode(prefix + " " + choice)[len(prefill_ids):]`.
    """
    bare_ids = [int(t) for t in tokenizer.encode(prefix, add_special_tokens=False)]
    if not joiner:
        prefill_ids = bare_ids
        include_joiner_in_prefill = False
    else:
        joined_ids = [int(t) for t in tokenizer.encode(prefix + joiner, add_special_tokens=False)]
        merges_backward = not (
            len(joined_ids) >= len(bare_ids) and joined_ids[: len(bare_ids)] == bare_ids
        )
        include_joiner_in_prefill = (joiner == "\n") or merges_backward
        prefill_ids = joined_ids if include_joiner_in_prefill else bare_ids

    cont_lists: list[list[int]] = []
    fallbacks = 0
    for ch in choices:
        full_ids = [int(t) for t in tokenizer.encode(prefix + joiner + str(ch), add_special_tokens=False)]
        if len(full_ids) >= len(prefill_ids) and full_ids[: len(prefill_ids)] == prefill_ids:
            cont = full_ids[len(prefill_ids) :]
            if cont:
                cont_lists.append(cont)
                continue
        fallbacks += 1
        fallback_txt = str(ch) if include_joiner_in_prefill else (joiner + str(ch))
        cont_lists.append([int(t) for t in tokenizer.encode(fallback_txt, add_special_tokens=False)])
    return bare_ids, prefill_ids, cont_lists, fallbacks


class StateBenchModelAdapter:
    """Unified zero-truncation scoring & greedy decoding wrapper for streaming and non-streaming models."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: TokenizerProtocol,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        chunk_size: int = 512,
        num_steps: int | None = None,
        num_worlds: int | None = None,
        enforce_fp32_state: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.dtype = dtype
        self.chunk_size = int(chunk_size)
        self.num_steps = num_steps
        self.num_worlds = num_worlds
        self.enforce_fp32_state = enforce_fp32_state
        self.is_streaming = _supports_streaming(model)
        self.max_abs_pos = _get_max_position_embeddings(model)

        # Inspect whether prefill_streaming / forward_chunk / forward_streaming accept num_steps & num_worlds
        self._has_forward_chunk = hasattr(model, "forward_chunk") and callable(model.forward_chunk)
        if self.is_streaming:
            psig = inspect.signature(model.prefill_streaming).parameters
            step_fn = model.forward_chunk if self._has_forward_chunk else model.forward_streaming
            fsig = inspect.signature(step_fn).parameters
            self._prefill_accepts_tk = ("num_steps" in psig) and ("num_worlds" in psig)
            self._stream_accepts_tk = ("num_steps" in fsig) and ("num_worlds" in fsig)
        else:
            self._prefill_accepts_tk = False
            self._stream_accepts_tk = False

    def _stream_step(
        self,
        tokens: torch.Tensor,
        state: Any,
        *,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor, Any]:
        """Run one streaming continuation/decode step via `forward_chunk` (preferred) or `forward_streaming`."""
        if self._has_forward_chunk:
            # Process in bounded chunk_size slices if continuation > chunk_size
            cs = self.chunk_size
            cur_state = state
            logits_parts: list[torch.Tensor] = []
            L = tokens.size(1)
            for s in range(0, L, cs):
                e = min(L, s + cs)
                fkwargs: dict[str, Any] = {"state": cur_state, "return_logits": return_logits}
                if self._stream_accepts_tk:
                    fkwargs["num_steps"] = self.num_steps
                    fkwargs["num_worlds"] = self.num_worlds
                with self._autocast_ctx():
                    chunk_logits, cur_state, _ = self.model.forward_chunk(tokens[:, s:e], **fkwargs)
                if return_logits and chunk_logits is not None:
                    logits_parts.append(chunk_logits)
            logits = torch.cat(logits_parts, dim=1) if logits_parts else torch.empty(0, device=tokens.device)
            return logits, cur_state

        fkwargs = {
            "chunk_size": self.chunk_size,
            "state": state,
            "return_logits": return_logits,
            "return_state": True,
        }
        if self._stream_accepts_tk:
            fkwargs["num_steps"] = self.num_steps
            fkwargs["num_worlds"] = self.num_worlds
        with self._autocast_ctx():
            out = self.model.forward_streaming(tokens, **fkwargs)
        return _extract_logits(out), out.metrics["stream_state"]

    def _autocast_ctx(self):
        if self.dtype is not None and self.device.type == "cuda" and self.dtype in (torch.bfloat16, torch.float16):
            return torch.amp.autocast(device_type="cuda", dtype=self.dtype)
        return torch.no_grad()  # no-op nested context

    @torch.no_grad()
    def prefill_prefix(self, prefix_ids: list[int]) -> tuple[torch.Tensor | None, Any, int]:
        """Prefill `prefix_ids` ONCE for streaming models; return `(last_logits, state, state_bytes)`."""
        if not self.is_streaming:
            return None, None, 0
        x = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        kwargs: dict[str, Any] = {
            "chunk_size": self.chunk_size,
            "compute_last_logits": True,
        }
        if self._prefill_accepts_tk:
            kwargs["num_steps"] = self.num_steps
            kwargs["num_worlds"] = self.num_worlds
        with self._autocast_ctx():
            last_logits, state = self.model.prefill_streaming(x, **kwargs)
        state_bytes = _assert_fp32_stream_state(state) if self.enforce_fp32_state else 0
        return last_logits, state, state_bytes

    @torch.no_grad()
    def score_continuations_from_state(
        self,
        prefix_ids: list[int],
        continuations_ids: Sequence[list[int]],
        *,
        last_logits: torch.Tensor | None = None,
        state: Any = None,
    ) -> tuple[list[float], list[int]]:
        """Score every continuation `cont_ids` given prefix (or cached O(1) post-prefix state).

        Returns `(total_logprobs, token_counts)` with exact log-softmax in `float32`.
        """
        total_lps: list[float] = []
        tok_counts: list[int] = []

        if self.is_streaming:
            if state is None or last_logits is None:
                last_logits, state, _ = self.prefill_prefix(prefix_ids)
            assert last_logits is not None and state is not None

            for cont_ids in continuations_ids:
                L_c = len(cont_ids)
                if L_c == 0:
                    total_lps.append(float("-inf"))
                    tok_counts.append(0)
                    continue
                if L_c == 1:
                    logits_seq = last_logits[:, -1:, :]  # [1, 1, V]
                else:
                    feed = torch.tensor([cont_ids[:-1]], dtype=torch.long, device=self.device)
                    cont_logits, _ = self._stream_step(feed, state.clone(), return_logits=True)
                    logits_seq = torch.cat([last_logits[:, -1:, :], cont_logits], dim=1)  # [1, L_c, V]

                log_probs = F.log_softmax(logits_seq[0].float(), dim=-1)  # [L_c, V]
                target = torch.tensor(cont_ids, dtype=torch.long, device=self.device)
                tok_lps = log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
                total_lps.append(float(tok_lps.sum().item()))
                tok_counts.append(L_c)
            return total_lps, tok_counts

        # Non-streaming fallback (StandardTransformer, HyperDelta-125M, HF checkpoints)
        # Never silently left-truncate! Check hard learned-position-embedding limit first.
        max_total_len = len(prefix_ids) + max((len(c) for c in continuations_ids), default=0)
        if self.max_abs_pos is not None and max_total_len > self.max_abs_pos:
            raise ValueError(
                f"EXCEEDS_MAX_POS: sequence length {max_total_len} > max_position_embeddings={self.max_abs_pos}"
            )

        P = len(prefix_ids)
        for cont_ids in continuations_ids:
            L_c = len(cont_ids)
            if L_c == 0:
                total_lps.append(float("-inf"))
                tok_counts.append(0)
                continue
            full_seq = prefix_ids + cont_ids
            inp = torch.tensor([full_seq[:-1]], dtype=torch.long, device=self.device)
            with self._autocast_ctx():
                out = self.model(inp)
            logits = _extract_logits(out)  # [1, P + L_c - 1, V]
            # Logits at positions P-1 .. P+L_c-2 predict cont_ids[0 .. L_c-1]
            pred_logits = logits[0, P - 1 : P - 1 + L_c, :].float()
            log_probs = F.log_softmax(pred_logits, dim=-1)
            target = torch.tensor(cont_ids, dtype=torch.long, device=self.device)
            tok_lps = log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
            total_lps.append(float(tok_lps.sum().item()))
            tok_counts.append(L_c)
        return total_lps, tok_counts

    @torch.no_grad()
    def greedy_generate_from_state(
        self,
        prefix_ids: list[int],
        *,
        max_new_tokens: int,
        joiner_ids: Sequence[int] = (),
        last_logits: torch.Tensor | None = None,
        state: Any = None,
        stop_on_newline: bool = True,
    ) -> str:
        """Zero-CoT greedy decoding directly from cached post-prefix state (or full forward)."""
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        gen_ids: list[int] = []

        if self.is_streaming:
            if state is None or last_logits is None:
                last_logits, state, _ = self.prefill_prefix(prefix_ids)
            assert last_logits is not None and state is not None
            cur_state = state.clone()
            cur_logits = last_logits[:, -1, :]

            # Advance state through joiner tokens (e.g., "\n" or " ") so generation starts at completion
            if joiner_ids:
                j_tensor = torch.tensor([list(joiner_ids)], dtype=torch.long, device=self.device)
                j_logits, cur_state = self._stream_step(j_tensor, cur_state, return_logits=True)
                cur_logits = j_logits[:, -1, :]

            for _ in range(int(max_new_tokens)):
                next_id = int(cur_logits[0].argmax(dim=-1).item())
                if eos_id is not None and next_id == int(eos_id):
                    break
                gen_ids.append(next_id)
                if stop_on_newline:
                    decoded_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                    if "\n" in decoded_so_far.lstrip():
                        break
                step_in = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                s_logits, cur_state = self._stream_step(step_in, cur_state, return_logits=True)
                cur_logits = s_logits[:, -1, :]
            return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        # Non-streaming greedy generation (full-sequence loop; bounded short completion)
        seq = list(prefix_ids) + list(joiner_ids)
        if self.max_abs_pos is not None and len(seq) + int(max_new_tokens) > self.max_abs_pos:
            raise ValueError(
                f"EXCEEDS_MAX_POS: generation length {len(seq) + int(max_new_tokens)} > {self.max_abs_pos}"
            )
        for _ in range(int(max_new_tokens)):
            inp = torch.tensor([seq], dtype=torch.long, device=self.device)
            with self._autocast_ctx():
                out = self.model(inp)
            next_id = int(_extract_logits(out)[0, -1, :].argmax(dim=-1).item())
            if eos_id is not None and next_id == int(eos_id):
                break
            seq.append(next_id)
            gen_ids.append(next_id)
            if stop_on_newline:
                decoded_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                if "\n" in decoded_so_far.lstrip():
                    break
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# End-to-End Evaluation Runner & Aggregation
# ---------------------------------------------------------------------------


@dataclass
class EvalConfig:
    joiner: str = "\n"                # "\n" for Phase 2 DT models; " " for Phase 3 pretrained/olmo-eval
    eval_mc: bool = True
    eval_generative: bool = True
    check_alt_joiner_n: int = 0       # >0 runs format-sensitivity sanity check with alternate joiner
    gen_extra_tokens: int = 16        # max_new_tokens = len(gold_tokens) + gen_extra_tokens (zero-CoT cap)
    chunk_size: int = 512
    num_steps: int | None = None
    num_worlds: int | None = None
    enforce_fp32_state: bool = True
    profile_vram: bool = True
    max_examples: int | None = None
    include_per_example: bool = True


@dataclass
class InstanceEvalResult:
    example_id: str
    formatter: str
    complexity: str
    num_variables: int
    num_assignments: int
    num_extra_assignments: int
    token_length: int
    token_stratum: str
    sensitivity_coverage: float | None
    filler_proportion: float
    filler_distraction: str | None
    status: Literal["ok", "OOM", "EXCEEDS_MAX_POS"]
    mc_correct: float | None = None
    mc_pred_idx: int | None = None
    mc_gold_idx: int | None = None
    alt_joiner_mc_correct: float | None = None
    gen_em: float | None = None
    gen_em_ord: float | None = None
    gen_var_acc: float | None = None
    gen_string_em: float | None = None
    prefill_tokens: int = 0
    prefill_time_s: float = 0.0
    state_bytes: int = 0
    boundary_fallbacks: int = 0


def _aggregate_bucket(rows: Sequence[InstanceEvalResult]) -> dict[str, Any]:
    ok_rows = [r for r in rows if r.status == "ok"]
    oom_rows = [r for r in rows if r.status == "OOM"]
    pos_rows = [r for r in rows if r.status == "EXCEEDS_MAX_POS"]

    out: dict[str, Any] = {
        "total": len(rows),
        "evaluated": len(ok_rows),
        "oom": len(oom_rows),
        "exceeds_max_pos": len(pos_rows),
    }

    mc_vals = [int(round(r.mc_correct)) for r in ok_rows if r.mc_correct is not None]
    if mc_vals:
        mean, lo, hi = wilson_ci(sum(mc_vals), len(mc_vals))
        out["mc_acc_pct"] = mean
        out["mc_ci95_pct"] = [lo, hi]
        out["mc_n"] = len(mc_vals)

    alt_vals = [int(round(r.alt_joiner_mc_correct)) for r in ok_rows if r.alt_joiner_mc_correct is not None]
    if alt_vals:
        mean, lo, hi = wilson_ci(sum(alt_vals), len(alt_vals))
        out["alt_joiner_mc_acc_pct"] = mean
        out["alt_joiner_n"] = len(alt_vals)

    gen_vals = [int(round(r.gen_em)) for r in ok_rows if r.gen_em is not None]
    if gen_vals:
        mean, lo, hi = wilson_ci(sum(gen_vals), len(gen_vals))
        out["gen_em_pct"] = mean
        out["gen_em_ci95_pct"] = [lo, hi]
        out["gen_n"] = len(gen_vals)
        ord_vals = [int(round(r.gen_em_ord)) for r in ok_rows if r.gen_em_ord is not None]
        if ord_vals:
            om, olo, ohi = wilson_ci(sum(ord_vals), len(ord_vals))
            out["gen_em_ord_pct"] = om
            out["gen_em_ord_ci95_pct"] = [olo, ohi]
        var_vals = [r.gen_var_acc for r in ok_rows if r.gen_var_acc is not None]
        if var_vals:
            out["gen_var_acc_pct"] = round(sum(var_vals) / len(var_vals) * 100.0, 2)
        str_vals = [int(round(r.gen_string_em)) for r in ok_rows if r.gen_string_em is not None]
        if str_vals:
            sm, _, _ = wilson_ci(sum(str_vals), len(str_vals))
            out["gen_string_em_pct"] = sm

    total_toks = sum(r.prefill_tokens for r in ok_rows)
    total_time = sum(r.prefill_time_s for r in ok_rows)
    if total_time > 0.0 and total_toks > 0:
        out["prefill_tok_per_s"] = round(total_toks / total_time, 1)
    max_state = max((r.state_bytes for r in ok_rows), default=0)
    if max_state > 0:
        out["state_mb"] = round(max_state / (1024.0 * 1024.0), 3)
    return out


def evaluate_records(
    model: nn.Module,
    tokenizer: TokenizerProtocol,
    records: Iterable[Mapping[str, Any]],
    *,
    config: EvalConfig | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    model_name: str = "model",
) -> dict[str, Any]:
    """Evaluate a model over StateBench records with exact Ai2 parity & O(1) streaming."""
    cfg = config if config is not None else EvalConfig()
    was_training = model.training
    model.eval()
    adapter = StateBenchModelAdapter(
        model,
        tokenizer,
        device=device,
        dtype=dtype,
        chunk_size=cfg.chunk_size,
        num_steps=cfg.num_steps,
        num_worlds=cfg.num_worlds,
        enforce_fp32_state=cfg.enforce_fp32_state,
    )
    alt_joiner = " " if cfg.joiner == "\n" else "\n"
    is_cuda = adapter.device.type == "cuda"

    results: list[InstanceEvalResult] = []
    peak_vram_by_stratum: dict[str, float] = {}
    stratum_active: str | None = None

    try:
        for idx, rec in enumerate(records):
            if cfg.max_examples is not None and idx >= cfg.max_examples:
                break
            prefix = str(rec["prefix"])
            completion = str(rec["completion"])
            formatter = str(rec.get("formatter", "integer-code-modular"))
            complexity = str(rec.get("complexity", "unknown"))
            num_vars = int(rec.get("num_variables", 0))
            num_assn = int(rec.get("num_assignments", 0))
            tmp_var = rec.get("temporary_variable")
            if rec.get("num_extra_assignments") is not None:
                num_extra = int(rec["num_extra_assignments"])
            else:
                num_extra = max(0, num_assn - (num_vars + (1 if tmp_var is not None else 0)))

            choices = rec.get("choices")
            gold_idx = rec.get("correct_choice_index")
            has_mc = bool(
                cfg.eval_mc
                and isinstance(choices, Sequence)
                and len(choices) > 0
                and isinstance(gold_idx, int)
                and 0 <= gold_idx < len(choices)
            )
            bare_prefix_ids, prefill_ids, cont_id_lists, boundary_fallbacks = (
                _prepare_prefill_and_continuations(
                    prefix,
                    choices if has_mc and choices is not None else (),
                    cfg.joiner,
                    tokenizer,
                )
            )
            tok_len = int(rec["token_length"]) if rec.get("token_length") is not None else len(bare_prefix_ids)
            stratum = str(rec.get("token_stratum") or assign_token_stratum(tok_len))
            sens = float(rec["sensitivity_coverage"]) if rec.get("sensitivity_coverage") is not None else None
            filler_p = float(rec.get("filler_proportion", 0.0) or 0.0)
            filler_d = rec.get("filler_distraction")

            if is_cuda and cfg.profile_vram and stratum != stratum_active:
                torch.cuda.reset_peak_memory_stats(adapter.device)
                stratum_active = stratum

            base_kwargs: dict[str, Any] = dict(
                example_id=str(rec.get("example_id", idx)),
                formatter=formatter,
                complexity=complexity,
                num_variables=num_vars,
                num_assignments=num_assn,
                num_extra_assignments=num_extra,
                token_length=tok_len,
                token_stratum=stratum,
                sensitivity_coverage=sens,
                filler_proportion=filler_p,
                filler_distraction=str(filler_d) if filler_d is not None else None,
            )

            try:
                t0 = time.perf_counter()
                last_logits, state, state_bytes = adapter.prefill_prefix(prefill_ids)
                if is_cuda:
                    torch.cuda.synchronize(adapter.device)
                prefill_dt = time.perf_counter() - t0

                mc_correct: float | None = None
                mc_pred_idx: int | None = None
                alt_mc_correct: float | None = None

                if has_mc:
                    assert choices is not None and gold_idx is not None
                    lps, cnts = adapter.score_continuations_from_state(
                        prefill_ids, cont_id_lists, last_logits=last_logits, state=state
                    )
                    mc_pred_idx, _ = select_mc_choice_per_token(lps, cnts)
                    mc_correct = 1.0 if mc_pred_idx == int(gold_idx) else 0.0

                    if cfg.check_alt_joiner_n > 0 and idx < cfg.check_alt_joiner_n:
                        _, alt_prefill_ids, alt_lists, _ = _prepare_prefill_and_continuations(
                            prefix, choices, alt_joiner, tokenizer
                        )
                        if alt_prefill_ids == prefill_ids:
                            alt_last, alt_state = last_logits, state
                        else:
                            alt_last, alt_state, _ = adapter.prefill_prefix(alt_prefill_ids)
                        alps, acnts = adapter.score_continuations_from_state(
                            alt_prefill_ids, alt_lists, last_logits=alt_last, state=alt_state
                        )
                        apred, _ = select_mc_choice_per_token(alps, acnts)
                        alt_mc_correct = 1.0 if apred == int(gold_idx) else 0.0

                gen_em: float | None = None
                gen_em_ord: float | None = None
                gen_var_acc: float | None = None
                gen_str_em: float | None = None

                if cfg.eval_generative:
                    gold_toks = tokenizer.encode(completion, add_special_tokens=False)
                    # For joiner=="\n" (or backward-merging joiners), prefill_ids ALREADY ends with
                    # the merged `prefix + joiner` token (e.g. `;\n`). For joiner==" ", leaving
                    # joiner_ids=[] avoids splitting forward-space BPE tokens like `" Alice"`.
                    pred_txt = adapter.greedy_generate_from_state(
                        prefill_ids,
                        max_new_tokens=max(1, len(gold_toks)) + int(cfg.gen_extra_tokens),
                        joiner_ids=(),
                        last_logits=last_logits,
                        state=state,
                        stop_on_newline=True,
                    )
                    gscore = score_generative_completion(
                        pred_txt,
                        completion,
                        formatter,
                        surface_variables=rec.get("surface_variables"),
                        temporary_variable=str(tmp_var) if tmp_var is not None else None,
                    )
                    gen_em = gscore.gen_em
                    gen_em_ord = gscore.gen_em_ord
                    gen_var_acc = gscore.gen_var_acc
                    gen_str_em = gscore.gen_string_em

                if is_cuda and cfg.profile_vram:
                    peak_mb = torch.cuda.max_memory_allocated(adapter.device) / (1024.0 * 1024.0)
                    peak_vram_by_stratum[stratum] = round(
                        max(peak_vram_by_stratum.get(stratum, 0.0), peak_mb), 2
                    )

                results.append(
                    InstanceEvalResult(
                        **base_kwargs,
                        status="ok",
                        mc_correct=mc_correct,
                        mc_pred_idx=mc_pred_idx,
                        mc_gold_idx=int(gold_idx) if has_mc and gold_idx is not None else None,
                        alt_joiner_mc_correct=alt_mc_correct,
                        gen_em=gen_em,
                        gen_em_ord=gen_em_ord,
                        gen_var_acc=gen_var_acc,
                        gen_string_em=gen_str_em,
                        prefill_tokens=len(prefill_ids),
                        prefill_time_s=prefill_dt,
                        state_bytes=state_bytes,
                        boundary_fallbacks=boundary_fallbacks,
                    )
                )
            except Exception as exc:
                if _is_oom_error(exc):
                    if is_cuda:
                        torch.cuda.empty_cache()
                    results.append(InstanceEvalResult(**base_kwargs, status="OOM"))
                elif "EXCEEDS_MAX_POS" in str(exc):
                    results.append(InstanceEvalResult(**base_kwargs, status="EXCEEDS_MAX_POS"))
                else:
                    raise
    finally:
        if was_training:
            model.train()

    return aggregate_eval_results(
        results,
        model_name=model_name,
        config=cfg,
        is_streaming=adapter.is_streaming,
        peak_vram_by_stratum=peak_vram_by_stratum,
    )


def aggregate_eval_results(
    results: Sequence[InstanceEvalResult],
    *,
    model_name: str = "model",
    config: EvalConfig | None = None,
    is_streaming: bool = False,
    peak_vram_by_stratum: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregate per-instance results into exact Ai2 Fig 2/4/5/6/8 reporting tables."""
    by_tier: dict[str, list[InstanceEvalResult]] = defaultdict(list)
    by_tier_assign: dict[str, dict[str, list[InstanceEvalResult]]] = defaultdict(lambda: defaultdict(list))
    by_tier_extra: dict[str, dict[str, list[InstanceEvalResult]]] = defaultdict(lambda: defaultdict(list))
    by_tier_sens: dict[str, dict[str, list[InstanceEvalResult]]] = defaultdict(lambda: defaultdict(list))
    by_tier_stratum: dict[str, dict[str, list[InstanceEvalResult]]] = defaultdict(lambda: defaultdict(list))
    by_fmt_tier_stratum: dict[str, dict[str, dict[str, list[InstanceEvalResult]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    for r in results:
        by_tier[r.complexity].append(r)
        by_tier_assign[r.complexity][assign_log2_bucket(r.num_assignments)].append(r)
        by_tier_extra[r.complexity][assign_log2_bucket(r.num_extra_assignments)].append(r)
        by_tier_stratum[r.complexity][r.token_stratum].append(r)
        by_fmt_tier_stratum[r.formatter][r.complexity][r.token_stratum].append(r)
        if r.sensitivity_coverage is not None:
            by_tier_sens[r.complexity][assign_sensitivity_decile(r.sensitivity_coverage)].append(r)

    # Exact Ai2 Fig 4 aggregation: max accuracy across formats per (tier, token_stratum)
    max_across_formats: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    per_format_summary: dict[str, dict[str, dict[str, Any]]] = {}
    for fmt, tmap in sorted(by_fmt_tier_stratum.items()):
        per_format_summary[fmt] = {}
        for tier, smap in sorted(tmap.items()):
            per_format_summary[fmt][tier] = {}
            for stratum, srows in sorted(smap.items()):
                agg = _aggregate_bucket(srows)
                per_format_summary[fmt][tier][stratum] = agg
                if "mc_acc_pct" in agg:
                    cur = max_across_formats[tier].get(stratum)
                    if cur is None or agg["mc_acc_pct"] > cur["mc_acc_pct"]:
                        max_across_formats[tier][stratum] = {
                            "mc_acc_pct": agg["mc_acc_pct"],
                            "mc_ci95_pct": agg.get("mc_ci95_pct"),
                            "best_formatter": fmt,
                            "mc_n": agg["mc_n"],
                        }

    report: dict[str, Any] = {
        "model_name": model_name,
        "is_streaming": is_streaming,
        "eval_config": {
            "joiner": config.joiner if config else "\n",
            "chunk_size": config.chunk_size if config else 512,
            "num_steps": config.num_steps if config else None,
            "num_worlds": config.num_worlds if config else None,
            "enforce_fp32_state": config.enforce_fp32_state if config else True,
        },
        "overall": _aggregate_bucket(results),
        "by_tier": {t: _aggregate_bucket(rows) for t, rows in sorted(by_tier.items())},
        "by_tier_and_assignments": {
            t: {b: _aggregate_bucket(rows) for b, rows in bmap.items()}
            for t, bmap in sorted(by_tier_assign.items())
        },
        "by_tier_and_extra_assignments": {
            t: {b: _aggregate_bucket(rows) for b, rows in bmap.items()}
            for t, bmap in sorted(by_tier_extra.items())
        },
        "by_tier_and_sensitivity_decile": {
            t: {b: _aggregate_bucket(rows) for b, rows in bmap.items()}
            for t, bmap in sorted(by_tier_sens.items())
        },
        "by_tier_and_token_stratum": {
            t: {s: _aggregate_bucket(rows) for s, rows in smap.items()}
            for t, smap in sorted(by_tier_stratum.items())
        },
        "per_format_by_tier_and_token_stratum": per_format_summary,
        "max_across_formats": dict(max_across_formats),
        "peak_vram_mb_by_stratum": dict(peak_vram_by_stratum or {}),
    }
    if config is None or config.include_per_example:
        report["per_example"] = [
            {
                "example_id": r.example_id,
                "formatter": r.formatter,
                "complexity": r.complexity,
                "num_assignments": r.num_assignments,
                "num_extra_assignments": r.num_extra_assignments,
                "token_stratum": r.token_stratum,
                "status": r.status,
                "mc_correct": r.mc_correct,
                "gen_em": r.gen_em,
                "gen_em_ord": r.gen_em_ord,
            }
            for r in results
        ]
    return report


# ---------------------------------------------------------------------------
# Side-by-Side Comparison vs Official Ai2 Baselines (`official_baselines.json`)
# ---------------------------------------------------------------------------


def load_official_baselines(path: str | Path = OFFICIAL_BASELINES_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_against_official_baselines(
    eval_report: Mapping[str, Any],
    *,
    mode: Literal["direct_trained", "frontier_generative", "pretrained_mc"] = "direct_trained",
    baselines_path: str | Path = OFFICIAL_BASELINES_PATH,
) -> dict[str, Any]:
    """Compare an `evaluate_records` report directly against Ai2's locked official baselines.

    Returns both structured per-bucket deltas and a formatted Markdown table.
    """
    baselines = load_official_baselines(baselines_path)
    model_name = str(eval_report.get("model_name", "ours"))
    comparisons: dict[str, list[dict[str, Any]]] = {}
    md_lines: list[str] = [f"### StateBench Comparison ({mode}) — `{model_name}` vs Official Ai2 Baselines", ""]

    if mode == "direct_trained":
        dt = baselines["direct_trained_275m"]["tiers"]
        ref_models = ["GDN (±, 275M)", "Hybrid (±, 275M)", "GDN (+, 275M)", "Transformer (RoPE, 275M)"]
        ours_by_tier = eval_report.get("by_tier_and_assignments", {})
        for tier, tdata in dt.items():
            if tier not in ours_by_tier:
                continue
            rows_out: list[dict[str, Any]] = []
            md_lines.append(f"#### Tier: `{tier}` (5-way MC %, chance=20%)")
            md_lines.append(
                "| Bucket | Regime | " + model_name + " (MC / GenEM) | " + " | ".join(ref_models) + " | Delta vs GDN(±) |"
            )
            md_lines.append("|---|---|---:|" + "---:|" * len(ref_models) + "---:|")
            # Build lookup for each ref model by assignment_range
            ref_lookup: dict[str, dict[str, float]] = {}
            for rm in ref_models:
                ref_lookup[rm] = {
                    rec["assignment_range"]: float(rec["accuracy_pct"])
                    for rec in tdata["models"].get(rm, [])
                }
            for bucket_label, _, _, _ in ASSIGNMENT_LOG2_BUCKETS:
                if bucket_label not in ours_by_tier[tier]:
                    continue
                ob = ours_by_tier[tier][bucket_label]
                our_mc = ob.get("mc_acc_pct")
                our_gen = ob.get("gen_em_pct")
                # Determine regime from GDN(±) record
                regime = "ID" if bucket_label in ("[8, 16)", "[16, 32)", "[32, 64)", "[64, 128)", "[128, 256)") else "OOL"
                gdn_pm = ref_lookup["GDN (±, 275M)"].get(bucket_label)
                delta = round(our_mc - gdn_pm, 2) if (our_mc is not None and gdn_pm is not None) else None
                row = {
                    "assignment_range": bucket_label,
                    "regime": regime,
                    "ours_mc_pct": our_mc,
                    "ours_gen_em_pct": our_gen,
                    "official_275m": {rm: ref_lookup[rm].get(bucket_label) for rm in ref_models},
                    "delta_vs_gdn_pm_pct": delta,
                }
                rows_out.append(row)
                our_str = f"{our_mc if our_mc is not None else '—'} / {our_gen if our_gen is not None else '—'}"
                ref_strs = [
                    f"{ref_lookup[rm][bucket_label]:.2f}" if bucket_label in ref_lookup[rm] else "—"
                    for rm in ref_models
                ]
                d_str = f"{delta:+.2f}" if delta is not None else "—"
                md_lines.append(f"| `{bucket_label}` | {regime} | {our_str} | " + " | ".join(ref_strs) + f" | {d_str} |")
            comparisons[tier] = rows_out
            md_lines.append("")

    elif mode == "frontier_generative":
        fr = baselines["frontier_proprietary_llms"]["tiers"]
        ref_models = ["claude-opus-5-5", "gemini-3.8-flash", "gpt-6-sol", "gpt-6-luna"]
        ours_by_tier = eval_report.get("by_tier_and_token_stratum", {})
        for tier, tdata in fr.items():
            if tier not in ours_by_tier:
                continue
            rows_out = []
            md_lines.append(f"#### Tier: `{tier}` (Zero-CoT Generative EM %, chance=0%)")
            md_lines.append("| Token Stratum | " + model_name + " (GenEM) | " + " | ".join(ref_models) + " |")
            md_lines.append("|---|---:|" + "---:|" * len(ref_models))
            ref_lookup = {
                rm: {rec["token_stratum"]: float(rec["accuracy_pct"]) for rec in tdata["models"].get(rm, [])}
                for rm in ref_models
            }
            for stratum, _, _ in OFFICIAL_TOKEN_STRATA:
                if stratum not in ours_by_tier[tier]:
                    continue
                our_gen = ours_by_tier[tier][stratum].get("gen_em_pct")
                rows_out.append(
                    {
                        "token_stratum": stratum,
                        "ours_gen_em_pct": our_gen,
                        "frontier": {rm: ref_lookup[rm].get(stratum) for rm in ref_models},
                    }
                )
                ref_strs = [
                    f"{ref_lookup[rm][stratum]:.2f}" if stratum in ref_lookup[rm] else "—"
                    for rm in ref_models
                ]
                md_lines.append(
                    f"| `{stratum}` | {our_gen if our_gen is not None else '—'} | " + " | ".join(ref_strs) + " |"
                )
            comparisons[tier] = rows_out
            md_lines.append("")

    elif mode == "pretrained_mc":
        pt = baselines["pretrained_open_models_max_across_formats"]["tiers"]
        ref_models = [
            "Hybrid (±, 7B, Olmo-Hybrid-7B)",
            "Transformer (7B, Olmo-3-1025-7B)",
            "Hybrid (±, 2.7B, Olmicro)",
            "Hybrid (±, 275M, Olmicro)",
            "GDN (±, 275M)",
        ]
        ours_max = eval_report.get("max_across_formats", {})
        for tier, tdata in pt.items():
            if tier not in ours_max:
                continue
            rows_out = []
            md_lines.append(f"#### Tier: `{tier}` (Pretrained Max-Across-Formats 5-way MC %, chance=20%)")
            md_lines.append("| Token Stratum | " + model_name + " (Max MC) | " + " | ".join(ref_models) + " |")
            md_lines.append("|---|---:|" + "---:|" * len(ref_models))
            ref_lookup = {
                rm: {rec["token_stratum"]: float(rec["accuracy_pct"]) for rec in tdata["models"].get(rm, [])}
                for rm in ref_models
            }
            for stratum, _, _ in OFFICIAL_TOKEN_STRATA:
                if stratum not in ours_max[tier]:
                    continue
                our_mc = ours_max[tier][stratum].get("mc_acc_pct")
                rows_out.append(
                    {
                        "token_stratum": stratum,
                        "ours_max_mc_pct": our_mc,
                        "best_formatter": ours_max[tier][stratum].get("best_formatter"),
                        "pretrained_open": {rm: ref_lookup[rm].get(stratum) for rm in ref_models},
                    }
                )
                ref_strs = [
                    f"{ref_lookup[rm][stratum]:.2f}" if stratum in ref_lookup[rm] else "—"
                    for rm in ref_models
                ]
                md_lines.append(
                    f"| `{stratum}` | {our_mc if our_mc is not None else '—'} | " + " | ".join(ref_strs) + " |"
                )
            comparisons[tier] = rows_out
            md_lines.append("")

    return {
        "mode": mode,
        "model_name": model_name,
        "tiers": comparisons,
        "markdown": "\n".join(md_lines),
    }


# ---------------------------------------------------------------------------
# Pretrained HF & Local Checkpoint Loader
# ---------------------------------------------------------------------------


def load_pretrained_hf_model(
    model_id_or_path: str,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = True,
    cache_dir: str | Path | None = None,
) -> tuple[nn.Module, Any]:
    """Load any HuggingFace CausalLM (e.g., `firstStep-forMan/HyperDelta-59M-BabyLM-v25-w3A`,
    `allenai/olmicro-275m-base`, or local exported HF directory) alongside its tokenizer.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        model_id_or_path,
        trust_remote_code=trust_remote_code,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_path,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    model.to(device)
    model.eval()
    return model, tok


def load_hyperdelta_125m_checkpoint(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    tokenizer_name: str = "gpt2",
) -> tuple[nn.Module, Any]:
    """Load raw `.pt` `HyperDelta-125M` (`hyper_delta_v23`) checkpoint cleanly for StateBench eval."""
    from transformers import AutoTokenizer

    from src.common import ModelConfig
    from src.models.hyper_delta_v23 import HyperDeltaV23

    # Python 3.13 -> 3.12 cross-host checkpoint compat (Colab py3.13 pickles Path via `pathlib._local`)
    sys.modules.setdefault("pathlib._local", pathlib)
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    mc = ckpt["model_config"]
    cfg = mc if isinstance(mc, ModelConfig) else ModelConfig(**mc)
    model = HyperDeltaV23(cfg)
    state_dict = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt.get("model")
    if state_dict is None:
        raise ValueError(f"Checkpoint {ckpt_path} has no state_dict key")
    # Strip torch.compile `_orig_mod.` prefixes if present
    cleaned = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned, strict=True)
    model.to(device=device, dtype=dtype if str(device) != "cpu" else torch.float32)
    model.eval()
    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return model, tok


def load_statebench_checkpoint(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    tokenizer_name: str = OFFICIAL_TOKENIZER_NAME,
    tokenizer_cache_dir: str | Path | None = None,
) -> tuple[nn.Module, Any]:
    """Load a Phase 2/3 `.pt` checkpoint saved for `HyperDeltaRTv26` or `baselines.py` models."""
    from experiments.statebench.baselines import (
        StateBenchTransformer,
        StateBenchTransformerConfig,
        VanillaGDN,
        VanillaGDNConfig,
    )
    from src.models.hyper_delta_v26 import HyperDeltaRTv26, HyperDeltaV26Config

    # Python 3.13 -> 3.12 cross-host checkpoint compat (Colab py3.13 pickles Path via `pathlib._local`)
    sys.modules.setdefault("pathlib._local", pathlib)
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    arch = str(ckpt.get("arch") or ckpt.get("model_key") or "hyperdelta_v26").lower()
    raw_cfg = ckpt.get("config") or ckpt.get("model_config")
    if not isinstance(raw_cfg, Mapping):
        raise ValueError(f"Checkpoint {ckpt_path} missing dict `config`/`model_config`")

    from dataclasses import fields as dc_fields

    if arch in ("hyperdelta_v26", "hyperdelta_v25_control", "v26"):
        model: nn.Module = HyperDeltaRTv26(HyperDeltaV26Config.from_dict(dict(raw_cfg)))
    elif arch in ("vanilla_gdn", "vanilla_gdn_pm", "gdn", "gdn_pos", "gdn_pm"):
        valid = {f.name for f in dc_fields(VanillaGDNConfig)}
        filtered = {k: v for k, v in raw_cfg.items() if k in valid}
        if arch in ("vanilla_gdn_pm", "gdn_pm") and "beta_max" not in filtered:
            filtered["beta_max"] = 2.0
        model = VanillaGDN(VanillaGDNConfig(**filtered))
    elif arch in (
        "standard_transformer",
        "standard_transformer_nope",
        "transformer",
        "transformer_rope",
        "transformer_nope",
    ):
        valid = {f.name for f in dc_fields(StateBenchTransformerConfig)}
        filtered = {k: v for k, v in raw_cfg.items() if k in valid}
        if arch in ("standard_transformer_nope", "transformer_nope") and "use_rope" not in filtered:
            filtered["use_rope"] = False
        model = StateBenchTransformer(StateBenchTransformerConfig(**filtered))
    elif arch == "hyper_delta_v23":
        return load_hyperdelta_125m_checkpoint(ckpt_path, device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported StateBench checkpoint arch: {arch!r}")

    sd = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt.get("model")
    if sd is None:
        raise ValueError(f"Checkpoint {ckpt_path} missing state_dict")
    cleaned = {(k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    model.load_state_dict(cleaned, strict=True)
    model.to(device=device, dtype=dtype if str(device) != "cpu" else torch.float32)
    model.eval()
    tok_name = str(ckpt.get("tokenizer_name") or tokenizer_name)
    if tok_name.strip().lower() == "byte_test":
        from experiments.statebench.data_pipeline import ByteLevelTestTokenizer

        tok: Any = ByteLevelTestTokenizer()
    else:
        tok = load_statebench_tokenizer(tok_name, cache_dir=tokenizer_cache_dir)
    return model, tok


def load_hf_statebench_records(
    config_name: str,
    split: str,
    *,
    revision: str = OFFICIAL_HF_REVISION_V2,
    cache_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load a specific `(config_name, split)` from official `allenai/state-bench`."""
    from datasets import load_dataset

    ds = load_dataset(
        OFFICIAL_HF_REPO,
        config_name,
        split=split,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return [dict(row) for row in ds]


def load_jsonl_records(path: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Official-parity StateBench evaluator.")
    parser.add_argument("--hf-model", type=str, help="HF model ID or local HF dir to evaluate.")
    parser.add_argument("--ckpt", type=Path, help="Local .pt checkpoint (v26/baselines/HyperDelta-125M).")
    parser.add_argument("--tokenizer", type=str, default=OFFICIAL_TOKENIZER_NAME)
    parser.add_argument("--num-steps", type=int, default=None, help="Runtime latent thinking depth T override.")
    parser.add_argument("--num-worlds", type=int, default=None, help="Runtime Golden-Angle worlds K override.")
    parser.add_argument("--jsonl", type=Path, help="Local JSONL file to evaluate (if not using HF dataset).")
    parser.add_argument("--hf-config", type=str, default="integer-code-modular--periodic")
    parser.add_argument("--hf-split", type=str, default="test__tokens_under_2k")
    parser.add_argument("--hf-revision", type=str, default=OFFICIAL_HF_REVISION_V2)
    parser.add_argument("--hf-cache-dir", type=Path, default=None)
    parser.add_argument("--joiner", type=str, default=" ", help='Continuation joiner (" " for pretrained, "\\n" for DT).')
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-generative", action="store_true")
    parser.add_argument("--no-per-example", action="store_true", help="Omit compact per_example array from output JSON.")
    parser.add_argument("--model-name", type=str, default=None, help="Override model_name recorded in JSON report.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--compare-mode", choices=("direct_trained", "frontier_generative", "pretrained_mc"), default="pretrained_mc")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    dtype = dtype_map[args.dtype] if args.device != "cpu" else torch.float32

    if args.hf_model:
        model, tok = load_pretrained_hf_model(args.hf_model, device=args.device, dtype=dtype)
        mname = args.model_name or args.hf_model
    elif args.ckpt is not None:
        model, tok = load_statebench_checkpoint(
            args.ckpt, device=args.device, dtype=dtype, tokenizer_name=args.tokenizer
        )
        default_name = (
            args.ckpt.parent.name
            if args.ckpt.stem in ("best_val", "last", "final") and args.ckpt.parent.name
            else args.ckpt.stem
        )
        mname = args.model_name or default_name
    else:
        raise SystemExit("Provide either --hf-model or --ckpt for CLI evaluation.")
    records = (
        load_jsonl_records(args.jsonl, limit=args.limit)
        if args.jsonl is not None
        else load_hf_statebench_records(
            args.hf_config,
            args.hf_split,
            revision=args.hf_revision,
            cache_dir=args.hf_cache_dir,
            limit=args.limit,
        )
    )
    joiner = args.joiner.replace("\\n", "\n")
    report = evaluate_records(
        model,
        tok,
        records,
        config=EvalConfig(
            joiner=joiner,
            eval_mc=True,
            eval_generative=not args.no_generative,
            chunk_size=args.chunk_size,
            num_steps=args.num_steps,
            num_worlds=args.num_worlds,
            max_examples=args.limit,
            include_per_example=not args.no_per_example,
        ),
        device=args.device,
        dtype=dtype,
        model_name=mname,
    )
    comp = compare_against_official_baselines(report, mode=args.compare_mode)
    report["official_comparison"] = comp
    print(comp["markdown"])
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


__all__ = [
    "ASSIGNMENT_LOG2_BUCKETS",
    "EvalConfig",
    "GenerativeScore",
    "InstanceEvalResult",
    "OFFICIAL_BASELINES_PATH",
    "OFFICIAL_TOKEN_STRATA",
    "SENSITIVITY_DECILES",
    "StateBenchModelAdapter",
    "aggregate_eval_results",
    "assign_log2_bucket",
    "assign_sensitivity_decile",
    "assign_token_stratum",
    "compare_against_official_baselines",
    "evaluate_records",
    "load_hf_statebench_records",
    "load_hyperdelta_125m_checkpoint",
    "load_jsonl_records",
    "load_official_baselines",
    "load_pretrained_hf_model",
    "load_statebench_checkpoint",
    "parse_state_assertions",
    "score_generative_completion",
    "select_mc_choice_per_token",
    "wilson_ci",
]


if __name__ == "__main__":
    raise SystemExit(main())
