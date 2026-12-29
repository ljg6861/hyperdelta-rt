"""Official `lm-eval` + `64K` Needle-in-a-Haystack Evaluation Suite for `HyperDelta-125M` (`#577`, Path A).

Strictly isolated to `results/hyperdelta_125m/`.
Provides two publication-grade evaluations across silent latent thinking depth `T in {1, 2, 4, 8, 16}`
(ZERO Chain-of-Thought tokens!):
1. **Official EleutherAI `lm-evaluation-harness` (`lm_eval.api.model.LM` subclass):**
   Runs `wikitext` (WikiText-2), `lambada_openai`, `hellaswag`, `piqa`, `arc_easy`, `winogrande`
   (plus optional WikiText-103 direct PPL eval) across `T in {1, 2, 4, 8, 16}`, saving structured
   results to `results/hyperdelta_125m/lm_eval_results.json` merged with citation-verified
   reference scores (`results/hyperdelta_125m/published_lm_refs.json`: `GPT-2 Small 124M`,
   `Pythia-160M`, `Mamba-130M`, `RWKV-4-169M`, `Hybrid H3-130M`).
2. **Long-Context `64K` Needle-in-a-Haystack / Passkey Retrieval (`N = 1K..64K`, trained at `2K`!):**
   Deterministic seeded 5-digit passkey retrieval across `N in {1024, 2048, 4096, 8192, 16384, 32768, 65536}`
   and relative needle depths `{0.10, 0.30, 0.50, 0.70, 0.90}` across `T in {1, 2, 4, 8}`,
   measuring BOTH exact 5-digit match, digit-level accuracy, target passkey NLL, peak VRAM, and
   prefill latency — saving `results/hyperdelta_125m/niah_64k_results.json`.

Examples:
    # Fast CPU dry-run verifying 125M parity, GPT-2 BPE, lm-eval wrapper, & 64K NIAH prompt builder:
    python scripts/eval_hyperdelta_125m_suite.py --dry-run

    # Full GPU lm-eval + 64K NIAH on trained HyperDelta-125M checkpoint:
    LRT_TRITON_SCAN=1 python -u scripts/eval_hyperdelta_125m_suite.py \
        --ckpt results/hyperdelta_125m/checkpoints/chinchilla125m_hyper_delta_v23_..._best.pt \
        --eval-T 1,2,4,8,16 --niah-T 1,2,4,8 --run-lm-eval --run-niah
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.train_hyperdelta_125m_chinchilla import (
    DEFAULT_RESULTS_DIR,
    GPT2_EOS_ID,
    GPT2_VOCAB_SIZE,
    GPT2TokenizerAdapter,
    build_chinchilla_125m_model,
)
from src.baselines import StandardTransformer
from src.common import BaseModel, ModelConfig, seed_everything
from src.gpu_lock import clear_cuda_cache, get_peak_vram_mb, reset_peak_vram
from src.models.hyper_delta_v23 import HyperDeltaV23

DEFAULT_LM_EVAL_TASKS: Tuple[str, ...] = (
    "wikitext",
    "lambada_openai",
    "hellaswag",
    "piqa",
    "arc_easy",
    "winogrande",
)

DEFAULT_NIAH_LENGTHS: Tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
DEFAULT_NIAH_DEPTHS: Tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)

# Diverse non-repeating English-prose haystack sentences for clean 64K passkey evaluation
_HAYSTACK_SENTENCES: Tuple[str, ...] = (
    "The morning mist drifted quietly across the valley while distant trains echoed along the river.",
    "Astronomers catalogued hundreds of faint binary stars near the outer edge of the southern cluster.",
    "During the autumn harvest, local bakers prepared loaves of sourdough bread using freshly milled grain.",
    "Oceanographic buoys measured steady salinity shifts across the deeper currents of the Atlantic basin.",
    "In the archives, historians uncovered letters describing early trade routes across the mountain passes.",
    "Engineers calibrated the optical mirrors to minimize thermal distortion during long nighttime exposures.",
    "Botanists documented alpine mosses thriving along wind-swept granite ridges above the timberline.",
    "Every winter, migratory birds follow familiar coastal landmarks toward warmer southern wetlands.",
    "Geologists analyzed sedimentary cores to reconstruct ancient rainfall cycles over several millennia.",
    "Architects designed the library courtyard to maximize natural daylight throughout the shorter months.",
    "Musicians rehearsed the chamber concerto carefully, balancing delicate strings against warm woodwinds.",
    "Cartographers updated regional charts after spring floods carved new channels through the delta.",
)

# Dynamically inherit `lm_eval.api.model.LM` if installed; fallback lightweight ABC for CPU dry-run
try:
    from lm_eval.api.model import LM as _LMEvalBase  # type: ignore

    HAS_LM_EVAL = True
except Exception:
    HAS_LM_EVAL = False

    class _LMEvalBase:  # type: ignore
        def __init__(self) -> None:
            self._rank = 0
            self._world_size = 1


class HyperDeltaLMEvalWrapper(_LMEvalBase):
    """Official `lm_eval.api.model.LM` adapter supporting silent depth `T` & world count `K`."""

    def __init__(
        self,
        model: BaseModel,
        tokenizer: GPT2TokenizerAdapter,
        device: torch.device,
        num_steps: int = 4,
        num_worlds: int = 1,
        max_length: int = 2048,
        batch_size: int = 16,
    ) -> None:
        super().__init__()
        self.model = model.to(device).eval()
        self.tok = tokenizer
        self._device = device
        self.num_steps = int(num_steps)
        self.num_worlds = int(num_worlds)
        self._max_length = int(max_length)
        self._batch_size = int(batch_size)
        self.is_cuda = device.type == "cuda"

    @property
    def eot_token_id(self) -> int:
        return self.tok.eos_id

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return 64

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    def tok_encode(self, string: str, **kwargs: Any) -> List[int]:
        return self.tok.encode(string)

    def tok_decode(self, tokens: Sequence[int], **kwargs: Any) -> str:
        return self.tok.decode(tokens)

    @torch.no_grad()
    def _model_logits(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.amp.autocast(device_type=self._device.type, dtype=torch.bfloat16, enabled=self.is_cuda):
            if isinstance(self.model, HyperDeltaV23):
                out = self.model(
                    input_ids,
                    num_steps=self.num_steps,
                    num_worlds=self.num_worlds,
                    attention_mask=attention_mask,
                )
            elif self.model.supports_variable_steps:
                out = self.model(input_ids, num_steps=self.num_steps, attention_mask=attention_mask)
            else:
                out = self.model(input_ids, attention_mask=attention_mask)
        return out.logits.float()

    def _unpack_args(self, req: Any) -> Tuple[Any, ...]:
        return req.args if hasattr(req, "args") else tuple(req)

    def _encode_pair(self, ctx_s: str, cont_s: str) -> Tuple[List[int], List[int]]:
        """Exact EleutherAI HFLM `_encode_pair`: shift trailing spaces from context to continuation."""
        n_spaces = len(ctx_s) - len(ctx_s.rstrip())
        if n_spaces > 0:
            cont_s = ctx_s[-n_spaces:] + cont_s
            ctx_s = ctx_s[:-n_spaces]

        if ctx_s == "":
            ctx_ids = [self.eot_token_id]
            cont_ids = self.tok_encode(cont_s)
        else:
            whole_ids = self.tok_encode(ctx_s + cont_s)
            ctx_ids = self.tok_encode(ctx_s)
            if len(whole_ids) > len(ctx_ids) and whole_ids[: len(ctx_ids)] == ctx_ids:
                cont_ids = whole_ids[len(ctx_ids) :]
            else:
                # Rare BPE merge across non-space boundary: split at exact prefix length
                cont_ids = whole_ids[len(ctx_ids) :] if len(whole_ids) > len(ctx_ids) else self.tok_encode(cont_s)

        if not cont_ids:
            cont_ids = [self.eot_token_id]
        if len(cont_ids) > self._max_length:
            cont_ids = cont_ids[-self._max_length :]
        if len(ctx_ids) + len(cont_ids) > self._max_length + 1:
            keep_ctx = max(1, self._max_length + 1 - len(cont_ids))
            ctx_ids = ctx_ids[-keep_ctx:]
        return ctx_ids, cont_ids

    @torch.no_grad()
    def loglikelihood(self, requests: Sequence[Any]) -> List[Tuple[float, bool]]:
        """Compute exact `(sum_logprob, is_greedy)` for each `(context, continuation)` request."""
        encoded: List[Tuple[int, List[int], List[int]]] = []
        for idx, req in enumerate(requests):
            ctx_s, cont_s = self._unpack_args(req)
            ctx_ids, cont_ids = self._encode_pair(ctx_s, cont_s)
            encoded.append((idx, ctx_ids, cont_ids))

        # Sort by sequence length descending for minimal padding
        encoded.sort(key=lambda x: len(x[1]) + len(x[2]), reverse=True)
        results: List[Optional[Tuple[float, bool]]] = [None] * len(encoded)

        for start in range(0, len(encoded), self._batch_size):
            batch = encoded[start : start + self._batch_size]
            seqs = [(c + k)[:-1] for _, c, k in batch]
            max_L = max(len(s) for s in seqs)
            inp = torch.full((len(batch), max_L), self.eot_token_id, dtype=torch.long, device=self._device)
            mask = torch.zeros((len(batch), max_L), dtype=torch.bool, device=self._device)
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=self._device)
                mask[bi, : len(s)] = True

            logits = self._model_logits(inp, attention_mask=mask)
            log_probs = F.log_softmax(logits, dim=-1)

            for bi, (orig_idx, ctx_ids, cont_ids) in enumerate(batch):
                # Position `len(ctx_ids) - 1 + j` predicts `cont_ids[j]`
                pos_start = len(ctx_ids) - 1
                pos_end = pos_start + len(cont_ids)
                cont_lp = log_probs[bi, pos_start:pos_end]  # [len(cont), V]
                tgt = torch.tensor(cont_ids, dtype=torch.long, device=self._device)
                ll = float(cont_lp.gather(1, tgt.unsqueeze(1)).sum().item())
                is_greedy = bool((cont_lp.argmax(dim=-1) == tgt).all().item())
                results[orig_idx] = (ll, is_greedy)

        return [r if r is not None else (0.0, False) for r in results]

    @torch.no_grad()
    def loglikelihood_rolling(self, requests: Sequence[Any]) -> List[float]:
        """Compute rolling log-likelihood across arbitrarily long documents (e.g., WikiText)."""
        out_lls: List[float] = []
        win = self._max_length
        for req in requests:
            (text,) = self._unpack_args(req)
            ids = self.tok_encode(text)
            if not ids:
                out_lls.append(0.0)
                continue
            # Prepend EOT for the very first token
            full = [self.eot_token_id] + ids
            doc_ll = 0.0
            for start in range(0, len(ids), win):
                # Predict tokens `ids[start : end]`
                end = min(len(ids), start + win)
                seg = full[max(0, end - win) : end + 1]
                inp = torch.tensor(seg[:-1], dtype=torch.long, device=self._device).unsqueeze(0)
                tgt = torch.tensor(seg[1:], dtype=torch.long, device=self._device)
                logits = self._model_logits(inp)[0]
                lp = F.log_softmax(logits, dim=-1)
                n_score = end - start
                doc_ll += float(lp[-n_score:].gather(1, tgt[-n_score:].unsqueeze(1)).sum().item())
            out_lls.append(doc_ll)
        return out_lls

    @torch.no_grad()
    def generate_until(self, requests: Sequence[Any]) -> List[str]:
        """Greedy causal generation up to stop strings or `max_gen_toks`."""
        outs: List[str] = []
        for req in requests:
            ctx_s, gen_kwargs = self._unpack_args(req)
            until = gen_kwargs.get("until", []) if isinstance(gen_kwargs, dict) else []
            if isinstance(until, str):
                until = [until]
            max_toks = int(gen_kwargs.get("max_gen_toks", self.max_gen_toks)) if isinstance(gen_kwargs, dict) else self.max_gen_toks

            ids = self.tok_encode(ctx_s)
            if not ids:
                ids = [self.eot_token_id]
            ids = ids[-self._max_length :]
            gen_ids: List[int] = []
            for _ in range(max_toks):
                cur = torch.tensor((ids + gen_ids)[-self._max_length :], dtype=torch.long, device=self._device).unsqueeze(0)
                logits = self._model_logits(cur)
                nxt = int(logits[0, -1].argmax().item())
                if nxt == self.eot_token_id:
                    break
                gen_ids.append(nxt)
                text_so_far = self.tok_decode(gen_ids)
                if any(u in text_so_far for u in until):
                    for u in until:
                        if u in text_so_far:
                            text_so_far = text_so_far.split(u)[0]
                    outs.append(text_so_far)
                    break
            else:
                outs.append(self.tok_decode(gen_ids))
        return outs


# ---------------------------------------------------------------------------
# 64K Long-Context Needle-in-a-Haystack / Passkey Retrieval
# ---------------------------------------------------------------------------
def build_niah_passkey_example(
    tok: GPT2TokenizerAdapter,
    target_tokens: int,
    depth_frac: float,
    rng: np.random.Generator,
) -> Tuple[List[int], List[int], str, int]:
    """Build exact-length `target_tokens` passkey retrieval prompt with needle at `depth_frac`.

    Returns `(prompt_ids, passkey_ids, passkey_str, needle_token_pos)` where `len(prompt_ids) == target_tokens`.
    """
    passkey_str = "".join(str(int(d)) for d in rng.integers(0, 10, size=5))
    needle_text = f" The secret passkey is {passkey_str}. Remember this number carefully."
    # Exact GPT-2 BPE alignment: no trailing space on query_text; leading space on passkey_ids
    # so `tok.encode(query_text + " " + passkey_str)` matches `tok.encode(" is " + passkey_str)` bit-for-bit!
    query_text = "\nQuestion: What is the secret passkey? Answer: The secret passkey is"

    needle_ids = tok.encode(needle_text)
    query_ids = tok.encode(query_text)
    passkey_ids = tok.encode(" " + passkey_str)

    avail_hay = max(0, target_tokens - len(needle_ids) - len(query_ids))
    prefix_target = int(round(avail_hay * float(depth_frac)))
    suffix_target = avail_hay - prefix_target

    # Build deterministic varied prose filler tokens
    sent_ids = [tok.encode(" " + s) for s in _HAYSTACK_SENTENCES]

    def _fill_tokens(n_toks: int) -> List[int]:
        buf: List[int] = []
        while len(buf) < n_toks:
            idx = int(rng.integers(0, len(sent_ids)))
            buf.extend(sent_ids[idx])
        return buf[:n_toks]

    pre_ids = _fill_tokens(prefix_target)
    suf_ids = _fill_tokens(suffix_target)
    prompt_ids = pre_ids + needle_ids + suf_ids + query_ids
    # Guarantee exact token length == target_tokens
    if len(prompt_ids) > target_tokens:
        overflow = len(prompt_ids) - target_tokens
        prompt_ids = pre_ids[overflow:] + needle_ids + suf_ids + query_ids
    elif len(prompt_ids) < target_tokens:
        pad_n = target_tokens - len(prompt_ids)
        prompt_ids = _fill_tokens(pad_n) + prompt_ids
    assert len(prompt_ids) == target_tokens, f"Expected {target_tokens}, got {len(prompt_ids)}"
    needle_pos = len(prompt_ids) - len(query_ids) - len(suf_ids) - len(needle_ids)
    return prompt_ids, passkey_ids, passkey_str, needle_pos


@torch.no_grad()
def evaluate_niah_64k(
    model: BaseModel,
    tok: GPT2TokenizerAdapter,
    device: torch.device,
    lengths: Sequence[int] = DEFAULT_NIAH_LENGTHS,
    depths: Sequence[float] = DEFAULT_NIAH_DEPTHS,
    eval_Ts: Sequence[int] = (1, 2, 4, 8),
    num_worlds: int = 1,
    samples_per_cell: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate 1K..64K Passkey Retrieval across `(length N x depth d x latent steps T)`."""
    model = model.to(device).eval()
    is_cuda = device.type == "cuda"
    ts = list(eval_Ts) if model.supports_variable_steps else [1]
    rng = np.random.default_rng(seed + 57701)

    # Pre-generate exact deterministic prompts once so ALL depths T see identical needles
    cases: Dict[int, List[Tuple[float, List[int], List[int], str, int]]] = {}
    for N in lengths:
        cases[int(N)] = []
        for d in depths:
            for _ in range(samples_per_cell):
                p_ids, pk_ids, pk_str, npos = build_niah_passkey_example(tok, int(N), float(d), rng)
                cases[int(N)].append((float(d), p_ids, pk_ids, pk_str, npos))

    results_by_T: Dict[str, Any] = {}
    for T_ev in ts:
        by_len: Dict[str, Any] = {}
        for N in lengths:
            N_int = int(N)
            em_hits = 0
            tok_hits = 0
            tok_tot = 0
            nll_sum = 0.0
            n_eval = 0
            depth_hits: Dict[str, List[int]] = {f"{d:.2f}": [0, 0] for d in depths}
            oom = False

            if is_cuda:
                clear_cuda_cache()
                reset_peak_vram()
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            try:
                for d, p_ids, pk_ids, pk_str, _ in cases[N_int]:
                    # Teacher-forced exact passkey scoring + greedy argmax match over the passkey tokens
                    full = p_ids + pk_ids
                    inp = torch.tensor(full[:-1], dtype=torch.long, device=device).unsqueeze(0)
                    tgt = torch.tensor(pk_ids, dtype=torch.long, device=device)

                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                        if isinstance(model, HyperDeltaV23):
                            out = model(inp, num_steps=T_ev, num_worlds=num_worlds)
                        elif model.supports_variable_steps:
                            out = model(inp, num_steps=T_ev)
                        else:
                            out = model(inp)

                    k_len = len(pk_ids)
                    pk_logits = out.logits[0, -k_len:].float()
                    nll = float(F.cross_entropy(pk_logits, tgt, reduction="mean").item())
                    preds = pk_logits.argmax(dim=-1)
                    eq = preds == tgt
                    ex_ok = bool(eq.all().item())

                    em_hits += int(ex_ok)
                    tok_hits += int(eq.sum().item())
                    tok_tot += k_len
                    nll_sum += nll
                    n_eval += 1
                    dk = f"{d:.2f}"
                    depth_hits[dk][0] += int(ex_ok)
                    depth_hits[dk][1] += 1
            except torch.cuda.OutOfMemoryError:
                oom = True
                clear_cuda_cache()

            if is_cuda:
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            vram_mb = get_peak_vram_mb()["allocated_mb"] if is_cuda else 0.0

            by_len[str(N_int)] = {
                "oom": oom,
                "exact_match": float(em_hits / max(1, n_eval)) if not oom else None,
                "token_acc": float(tok_hits / max(1, tok_tot)) if not oom else None,
                "passkey_nll": float(nll_sum / max(1, n_eval)) if not oom else None,
                "n_examples": int(n_eval),
                "ms_per_ex": float(dt * 1000.0 / max(1, n_eval)) if not oom else None,
                "peak_vram_mb": float(vram_mb),
                "by_depth": {
                    dk: float(c[0] / max(1, c[1])) for dk, c in depth_hits.items()
                } if not oom else {},
            }
            if not oom:
                print(
                    f"  [NIAH T={T_ev:2d} | N={N_int:5d}] EM={by_len[str(N_int)]['exact_match']*100:5.1f}% | "
                    f"tok={by_len[str(N_int)]['token_acc']*100:5.1f}% | nll={by_len[str(N_int)]['passkey_nll']:.3f} | "
                    f"{by_len[str(N_int)]['ms_per_ex']:.1f}ms | VRAM={vram_mb:.0f}MB",
                    flush=True,
                )
            else:
                print(f"  [NIAH T={T_ev:2d} | N={N_int:5d}] CUDA OOM", flush=True)
        results_by_T[str(T_ev)] = by_len

    return {
        "lengths": [int(x) for x in lengths],
        "depths": [float(d) for d in depths],
        "samples_per_cell": int(samples_per_cell),
        "num_worlds": int(num_worlds),
        "results_by_T": results_by_T,
    }


@torch.no_grad()
def evaluate_wikitext103_test(
    model: BaseModel,
    tok: GPT2TokenizerAdapter,
    device: torch.device,
    eval_Ts: Sequence[int] = (1, 2, 4, 8, 16),
    num_worlds: int = 1,
    max_length: int = 2048,
    stride: int = 512,
) -> Dict[str, Any]:
    """Evaluate official `Salesforce/wikitext` `wikitext-103-raw-v1` test split (strided token + word PPL)."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    full_text = "".join(row["text"] for row in ds if row.get("text"))
    word_count = len(full_text.split())
    byte_count = len(full_text.encode("utf-8"))
    ids = tok.encode(full_text)
    full = [tok.eos_id] + ids

    model = model.to(device).eval()
    is_cuda = device.type == "cuda"
    ts = list(eval_Ts) if model.supports_variable_steps else [1]
    by_T: Dict[str, Any] = {}

    for T_ev in ts:
        nll_sum = 0.0
        n_scored = 0
        for start in range(0, len(ids), stride):
            end = min(len(ids), start + stride)
            win_start = max(0, end - max_length)
            seg = full[win_start : end + 1]
            inp = torch.tensor(seg[:-1], dtype=torch.long, device=device).unsqueeze(0)
            tgt = torch.tensor(seg[1:], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                if isinstance(model, HyperDeltaV23):
                    out = model(inp, num_steps=T_ev, num_worlds=num_worlds)
                elif model.supports_variable_steps:
                    out = model(inp, num_steps=T_ev)
                else:
                    out = model(inp)
            n_new = end - start
            logits_new = out.logits[0, -n_new:].float()
            nll_sum += float(F.cross_entropy(logits_new, tgt[-n_new:], reduction="sum").item())
            n_scored += n_new
            if end >= len(ids):
                break
        tok_nll = nll_sum / max(1, n_scored)
        word_nll = nll_sum / max(1, word_count)
        bpb = (nll_sum / math.log(2.0)) / max(1, byte_count)
        by_T[str(T_ev)] = {
            "token_ppl": float(math.exp(min(tok_nll, 20.0))),
            "word_ppl": float(math.exp(min(word_nll, 20.0))),
            "bpb": float(bpb),
            "n_tokens": int(n_scored),
            "n_words": int(word_count),
        }
        print(
            f"  [WT-103 T={T_ev:2d}] word_ppl={by_T[str(T_ev)]['word_ppl']:.2f} "
            f"tok_ppl={by_T[str(T_ev)]['token_ppl']:.2f} bpb={bpb:.4f}",
            flush=True,
        )
    return by_T


def load_model_from_checkpoint(
    ckpt_path: Path,
    max_seq_len: int = 65536,
) -> Tuple[BaseModel, Dict[str, Any]]:
    """Load `HyperDeltaV23` or `StandardTransformer` (`gpt2_125m`) cleanly from a saved `.pt` checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mkey = str(ck.get("model_key", "hyper_delta_v23"))
    cfg_dict = dict(ck["model_config"])
    # Allow extending RoPE cache cleanly up to 65536 for NIAH evaluation on gpt2_125m
    cfg_dict["max_seq_len"] = max(int(cfg_dict.get("max_seq_len", 2048)), int(max_seq_len))
    cfg = ModelConfig(**cfg_dict)
    if mkey == "gpt2_125m":
        nl = int(ck.get("meta", {}).get("num_layers", 12))
        model: BaseModel = StandardTransformer(cfg, num_layers=nl)
    else:
        model = HyperDeltaV23(cfg)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model, ck.get("meta", {"model_key": mkey})


def main() -> None:
    parser = argparse.ArgumentParser(description="Official lm-eval + 64K NIAH Suite for HyperDelta-125M")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to trained 125M checkpoint .pt")
    parser.add_argument("--model-key", type=str, default="hyper_delta_v23", choices=["hyper_delta_v23", "gpt2_125m"])
    parser.add_argument("--run-lm-eval", action="store_true", help="Run official EleutherAI lm-eval across silent depths T")
    parser.add_argument("--lm-tasks", type=str, default=",".join(DEFAULT_LM_EVAL_TASKS))
    parser.add_argument("--eval-T", type=str, default="1,2,4,8,16")
    parser.add_argument("--eval-K", type=int, default=1)
    parser.add_argument("--lm-eval-bs", type=int, default=16)
    parser.add_argument("--lm-eval-limit", type=int, default=None, help="Optional per-task sample cap for fast smoke runs")
    parser.add_argument("--run-wt103", action="store_true", help="Also run official WikiText-103 test split strided PPL across T")
    parser.add_argument("--run-niah", action="store_true", help="Run 1K..64K Passkey/NIAH suite")
    parser.add_argument("--niah-lengths", type=str, default=",".join(str(x) for x in DEFAULT_NIAH_LENGTHS))
    parser.add_argument("--niah-depths", type=str, default=",".join(str(x) for x in DEFAULT_NIAH_DEPTHS))
    parser.add_argument("--niah-T", type=str, default="1,2,4,8")
    parser.add_argument("--niah-samples", type=int, default=2)
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    if not res_dir.is_absolute():
        res_dir = PROJECT_ROOT / res_dir
    if res_dir.resolve() == (PROJECT_ROOT / "results").resolve():
        raise ValueError("Refusing to write into root results/; use results/hyperdelta_125m.")
    res_dir.mkdir(parents=True, exist_ok=True)

    tok = GPT2TokenizerAdapter()
    refs_path = PROJECT_ROOT / "results" / "hyperdelta_125m" / "published_lm_refs.json"
    pub_refs = json.loads(refs_path.read_text(encoding="utf-8")) if refs_path.exists() else {}

    if args.dry_run:
        print(f"\n{'='*104}")
        print(f"  HYPERDELTA-125M EVAL SUITE CPU DRY-RUN (lm_eval installed={HAS_LM_EVAL}, tok={tok.backend})")
        print(f"{'='*104}")
        # 1. Verify both 125M models & ±2% iso-param parity
        m_hd, meta_hd = build_chinchilla_125m_model("hyper_delta_v23", max_seq_len=65536, k_train=1, k_eval=1)
        m_gp, meta_gp = build_chinchilla_125m_model("gpt2_125m", max_seq_len=65536)
        print(f"  [OK] hyper_delta_v23: non_emb={meta_hd['non_embed_params']:,} ({meta_hd['rel_diff_vs_ref']:+.2%})")
        print(f"  [OK] gpt2_125m      : non_emb={meta_gp['non_embed_params']:,} ({meta_gp['rel_diff_vs_ref']:+.2%})")

        # 2. Verify HyperDeltaLMEvalWrapper loglikelihood + loglikelihood_rolling at T=1 & T=2 on compact test model
        tiny_cfg = ModelConfig(
            vocab_size=GPT2_VOCAB_SIZE, d_model=64, n_heads=4, d_ff=128, max_seq_len=512,
            is_causal=True, tie_embeddings=True, pad_token_id=GPT2_EOS_ID, num_steps=2,
            extra={"m_slots": 8, "d_w": 48, "n_ws_heads": 4, "d_ff_w": 96, "bookend_window": 64, "ws_block_size": 16, "k_train": 1, "k_eval": 1},
        )
        tiny_m = HyperDeltaV23(tiny_cfg)
        for T_chk in (1, 2):
            wrap = HyperDeltaLMEvalWrapper(tiny_m, tok, torch.device("cpu"), num_steps=T_chk, num_worlds=1, max_length=256, batch_size=2)
            lls = wrap.loglikelihood([("The capital of France is", " Paris."), ("Two plus two equals", " four.")])
            assert len(lls) == 2 and all(math.isfinite(ll) and ll < 0.0 for ll, _ in lls)
            rlls = wrap.loglikelihood_rolling([("Language modeling measures next-token prediction across text.",)])
            assert len(rlls) == 1 and math.isfinite(rlls[0]) and rlls[0] < 0.0
        print("  [OK] HyperDeltaLMEvalWrapper loglikelihood & loglikelihood_rolling verified across T=1,2")

        # 3. Verify 64K (N=65,536) NIAH prompt builder exact lengths & needle placement + short forward eval
        rng = np.random.default_rng(42)
        for N_test in (1024, 8192, 65536):
            for d in (0.10, 0.50, 0.90):
                p_ids, pk_ids, pk_s, npos = build_niah_passkey_example(tok, N_test, d, rng)
                assert len(p_ids) == N_test and len(pk_s) == 5 and len(pk_ids) >= 1
                assert pk_s in tok.decode(p_ids[max(0, npos - 4) : npos + 40])
        niah_smoke = evaluate_niah_64k(tiny_m, tok, torch.device("cpu"), lengths=(128, 256), depths=(0.25, 0.75), eval_Ts=(1, 2), samples_per_cell=1)
        assert "1" in niah_smoke["results_by_T"] and "2" in niah_smoke["results_by_T"]
        print("  [OK] 64K NIAH prompt builder (exact N=1K/8K/64K @ depths 0.1/0.5/0.9) & eval loop verified")

        # 4. Verify citation-backed published_lm_refs.json
        assert len(pub_refs.get("models", {})) >= 4
        print(f"  [OK] published_lm_refs.json verified: {list(pub_refs['models'].keys())}")
        print("\nHYPERDELTA-125M EVAL SUITE DRY-RUN 100% PASSED!")
        return

    if not args.ckpt:
        raise ValueError("--ckpt is required when not using --dry-run")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    niah_lens = [int(x.strip()) for x in args.niah_lengths.split(",") if x.strip()]
    max_needed_len = max([2048] + ([x + 16 for x in niah_lens] if args.run_niah else []))
    model, meta = load_model_from_checkpoint(Path(args.ckpt), max_seq_len=max_needed_len)
    mkey = str(meta.get("model_key", args.model_key))

    if args.run_lm_eval:
        if not HAS_LM_EVAL:
            raise ImportError("`lm-eval` is required for --run-lm-eval. Install via `pip install -q lm-eval`.")
        import lm_eval  # type: ignore

        tasks = [t.strip() for t in args.lm_tasks.split(",") if t.strip()]
        eval_Ts = [int(x.strip()) for x in args.eval_T.split(",") if x.strip()] if model.supports_variable_steps else [1]
        all_lm_res: Dict[str, Any] = {}

        for T_ev in eval_Ts:
            print(f"\n=== Running official lm-eval on {mkey} (silent T={T_ev}, K={args.eval_K}, ZERO CoT) ===", flush=True)
            wrapper = HyperDeltaLMEvalWrapper(
                model=model,
                tokenizer=tok,
                device=device,
                num_steps=T_ev,
                num_worlds=args.eval_K,
                max_length=2048,
                batch_size=args.lm_eval_bs,
            )
            out = lm_eval.simple_evaluate(
                model=wrapper,
                tasks=tasks,
                limit=args.lm_eval_limit,
                log_samples=False,
            )
            all_lm_res[str(T_ev)] = out.get("results", {})
            clear_cuda_cache()

        wt103_by_T: Optional[Dict[str, Any]] = None
        if args.run_wt103:
            print(f"\n=== Running official WikiText-103 test split on {mkey} (T={eval_Ts}) ===", flush=True)
            wt103_by_T = evaluate_wikitext103_test(model, tok, device, eval_Ts=eval_Ts, num_worlds=args.eval_K)

        out_path = res_dir / "lm_eval_results.json"
        existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        models_map = existing.get("models", {})
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "ckpt": str(args.ckpt),
            "model_key": mkey,
            "meta": meta,
            "eval_K": int(args.eval_K),
            "tasks": tasks,
            "results_by_T": all_lm_res,
            "wikitext103_by_T": wt103_by_T,
        }
        models_map[mkey] = entry
        payload = {
            **entry,
            "models": models_map,
            "published_references": pub_refs.get("models", {}),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[SAVED] Official lm-eval results -> {out_path}", flush=True)

    if args.run_niah:
        niah_depths = [float(x.strip()) for x in args.niah_depths.split(",") if x.strip()]
        niah_Ts = [int(x.strip()) for x in args.niah_T.split(",") if x.strip()]
        print(f"\n=== Running 1K..64K Passkey/NIAH on {mkey} (lengths={niah_lens}, T={niah_Ts}) ===", flush=True)
        niah_res = evaluate_niah_64k(
            model=model,
            tok=tok,
            device=device,
            lengths=niah_lens,
            depths=niah_depths,
            eval_Ts=niah_Ts,
            num_worlds=args.eval_K,
            samples_per_cell=args.niah_samples,
        )
        out_path = res_dir / "niah_64k_results.json"
        existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        models_map = existing.get("models", {})
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "ckpt": str(args.ckpt),
            "model_key": mkey,
            "meta": meta,
            **niah_res,
        }
        models_map[mkey] = entry
        payload = {**entry, "models": models_map}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[SAVED] 64K NIAH results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
