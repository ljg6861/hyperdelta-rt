"""Live Brain Evolution Sampler for `HyperDelta-125M` & `GPT-2 125M` (`#617`).

Strictly isolated to `results/hyperdelta_125m/evolution_samples.jsonl` (refuses root `results/`).
Runs strictly on CPU (`--device cpu --threads 12`) alongside live Blackwell GPU training with
ZERO GPU VRAM usage and 0% training slowdown, watching a checkpoint directory for every new
training interval (`52M -> 105M -> 250M -> 500M -> 750M -> 1.0B` tokens) and generating batched
completions across 10 challenging advanced-concept prompts at BOTH:
  - `T=1` (Fast Reflex)
  - `T=8` (Silent Deep Thinking, ZERO Chain-of-Thought tokens!)

Examples:
    # Fast 5-second CPU dry-run smoke test (zero GPU):
    CUDA_VISIBLE_DEVICES=-1 python -u scripts/sample_125m_evolution.py --dry-run

    # One-shot evaluation of a specific 125M checkpoint:
    CUDA_VISIBLE_DEVICES=-1 python -u scripts/sample_125m_evolution.py \
        --device cpu --threads 12 \
        --ckpt results/hyperdelta_125m/checkpoints/chinchilla125m_hyper_delta_v23_latest.pt \
        --out results/hyperdelta_125m/evolution_samples.jsonl

    # Live background CPU watcher alongside Blackwell GPU pretraining:
    CUDA_VISIBLE_DEVICES=-1 python -u scripts/sample_125m_evolution.py \
        --device cpu --threads 12 \
        --watch-dir results/hyperdelta_125m/checkpoints \
        --out results/hyperdelta_125m/evolution_samples.jsonl \
        --poll-sec 60
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.eval_hyperdelta_125m_suite import load_model_from_checkpoint
from scripts.train_hyperdelta_125m_chinchilla import (
    DEFAULT_RESULTS_DIR,
    GPT2_EOS_ID,
    GPT2_VOCAB_SIZE,
    GPT2TokenizerAdapter,
)
from src.baselines import StandardTransformer
from src.common import BaseModel, ModelConfig
from src.models.hyper_delta_v23 import HyperDeltaV23

DEFAULT_OUT_PATH = f"{DEFAULT_RESULTS_DIR}/evolution_samples.jsonl"

# Fixed, diverse 10-prompt Advanced Concepts Suite (`#617`)
EVOLUTION_PROMPTS: Tuple[Tuple[str, str], ...] = (
    (
        "Quantum Physics",
        "Quantum entanglement occurs when two particles interact in such a way that",
    ),
    (
        "Molecular Biology",
        "Inside a living cell, the ribosome reads messenger RNA and translates it into",
    ),
    (
        "CS / Algorithms",
        "The fundamental difference between a breadth-first search and a depth-first search in a graph is that",
    ),
    (
        "Math / Proof",
        "Euclid proved that there are infinitely many prime numbers by assuming the opposite and constructing",
    ),
    (
        "Astrophysics",
        "When a massive star exhausts its nuclear fuel, the collapse of its core can produce",
    ),
    (
        "Neuroscience",
        "Long-term potentiation strengthens synaptic connections between neurons whenever",
    ),
    (
        "Economics",
        "When a central bank raises interest rates to combat inflation, the immediate effect on borrowing and investment is",
    ),
    (
        "History",
        "The invention of the movable-type printing press in fifteenth-century Europe transformed society by",
    ),
    (
        "Logic / Deduction",
        "If every metal conducts electricity, and copper is a metal used inside household wiring, then we can conclude that",
    ),
    (
        "Python Code",
        "def binary_search(arr, target):\n"
        "    # Return the index of target in sorted list arr, or -1 if missing\n"
        "    low, high = 0, len(arr) - 1\n"
        "    while low <= high:\n",
    ),
)


def _ensure_isolated_out_path(out_path: str) -> Path:
    p = Path(out_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    root_res = (PROJECT_ROOT / "results").resolve()
    if p.parent.resolve() == root_res:
        raise ValueError(
            "sample_125m_evolution.py refuses to write directly into root `results/`; "
            "use `results/hyperdelta_125m/evolution_samples.jsonl`."
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _sample_next_token(
    logits_1d: torch.Tensor,
    seen_ids: Sequence[int],
    temperature: float,
    top_p: float,
    rep_penalty: float,
    gen: torch.Generator,
) -> int:
    """Deterministic nucleus (top-p) sampling with clean repetition penalty."""
    logits = logits_1d.float().clone()
    if rep_penalty != 1.0 and seen_ids:
        uniq = torch.tensor(sorted(set(seen_ids)), dtype=torch.long, device=logits.device)
        vals = logits[uniq]
        logits[uniq] = torch.where(vals < 0, vals * rep_penalty, vals / rep_penalty)

    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    logits = logits / float(temperature)
    probs = torch.softmax(logits, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        denom = float(sorted_probs.sum().item())
        if denom > 0.0 and math.isfinite(denom):
            sorted_probs = sorted_probs / denom
            pick = int(torch.multinomial(sorted_probs, num_samples=1, generator=gen).item())
            return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, num_samples=1, generator=gen).item())


@torch.no_grad()
def generate_batched_completions(
    model: BaseModel,
    tokenizer: GPT2TokenizerAdapter,
    prompts: Sequence[Tuple[str, str]],
    device: torch.device,
    num_steps: int = 1,
    num_worlds: int = 1,
    max_new_tokens: int = 48,
    temperature: float = 0.6,
    top_p: float = 0.9,
    rep_penalty: float = 1.12,
    seed: int = 42,
) -> Tuple[List[str], float]:
    """Generate continuations for all prompts in a single right-padded causal batch.

    Right-padding with per-row `cur_len[i]` guarantees causal positions `0..cur_len[i]-1`
    have zero leading pad tokens (bit-for-bit identical to unbatched inference for both
    `HyperDeltaV23` and `StandardTransformer`) while saturating batched GEMM on CPU/GPU.
    """
    model.eval()
    t0 = time.perf_counter()
    bs = len(prompts)
    prompt_ids_list = [tokenizer.encode(p_text) for _, p_text in prompts]
    prompt_lens = [len(ids) for ids in prompt_ids_list]
    max_init_len = max(prompt_lens)
    total_cap = max_init_len + int(max_new_tokens)

    buf = torch.full((bs, total_cap), int(model.config.pad_token_id), dtype=torch.long, device=device)
    for i, ids in enumerate(prompt_ids_list):
        buf[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    cur_lens = list(prompt_lens)
    gen_tokens: List[List[int]] = [[] for _ in range(bs)]
    finished = [False] * bs
    row_idx = torch.arange(bs, dtype=torch.long, device=device)

    # Deterministic per-row generators so batch ordering/completion never perturbs another row
    row_gens = [torch.Generator(device="cpu").manual_seed(int(seed) + 1009 * i) for i in range(bs)]
    is_cuda = device.type == "cuda"
    use_bf16 = is_cuda  # Clean fp32 on CPU (universal AVX2/AVX-512), bf16 on CUDA

    for _ in range(int(max_new_tokens)):
        if all(finished):
            break
        max_cur = max(cur_lens)
        x_in = buf[:, :max_cur]
        cur_lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)
        attn_mask = torch.arange(max_cur, dtype=torch.long, device=device).unsqueeze(0) < cur_lens_t.unsqueeze(1)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if isinstance(model, HyperDeltaV23):
                out = model(x_in, num_steps=int(num_steps), num_worlds=int(num_worlds), attention_mask=attn_mask)
            elif model.supports_variable_steps:
                out = model(x_in, num_steps=int(num_steps), attention_mask=attn_mask)
            else:
                out = model(x_in, attention_mask=attn_mask)

        last_pos = cur_lens_t - 1
        next_logits = out.logits[row_idx, last_pos, :].detach().cpu()

        for i in range(bs):
            if finished[i]:
                continue
            seen = prompt_ids_list[i] + gen_tokens[i]
            nxt = _sample_next_token(
                next_logits[i],
                seen_ids=seen,
                temperature=temperature,
                top_p=top_p,
                rep_penalty=rep_penalty,
                gen=row_gens[i],
            )
            if nxt == tokenizer.eos_id:
                finished[i] = True
                continue
            gen_tokens[i].append(nxt)
            buf[i, cur_lens[i]] = nxt
            cur_lens[i] += 1

    elapsed_s = time.perf_counter() - t0
    completions = [tokenizer.decode(toks) for toks in gen_tokens]
    return completions, elapsed_s


def _lookup_val_loss_from_progress(ckpt_path: Path, model_key: str, step: int) -> Optional[float]:
    """Lookup exact finite `val_loss` for `(model_key, step)` from sibling `*_progress.jsonl`."""
    res_dir = ckpt_path.parent.parent
    if not res_dir.exists():
        return None
    for pfile in sorted(res_dir.glob("*progress.jsonl")):
        if model_key and model_key not in pfile.name:
            continue
        try:
            for line in pfile.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if int(rec.get("step", -1)) == int(step) and "val_loss" in rec:
                    vl = float(rec["val_loss"])
                    if math.isfinite(vl):
                        return vl
        except Exception:
            continue
    return None


def read_checkpoint_metadata(ckpt_path: Path) -> Dict[str, Any]:
    """Read lightweight training metadata (`step`, `tokens_seen`, `model_key`, `best_val_loss`) cleanly."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mkey = str(ck.get("model_key", ck.get("meta", {}).get("model_key", "hyper_delta_v23")))
    step = int(ck.get("step", 0))
    tokens_seen = int(ck.get("tokens_seen", 0))
    raw_vl = ck.get("best_val_loss", None)
    val_loss: Optional[float] = None
    # Prefer exact step-matched val_loss from sibling progress.jsonl (handles step=100 inf before update)
    prog_vl = _lookup_val_loss_from_progress(ckpt_path, mkey, step)
    if prog_vl is not None and math.isfinite(prog_vl):
        val_loss = float(prog_vl)
    elif raw_vl is not None:
        try:
            fv = float(raw_vl)
            if math.isfinite(fv):
                val_loss = fv
        except Exception:
            pass
    del ck
    gc.collect()
    val_ppl = float(math.exp(min(val_loss, 20.0))) if (val_loss is not None and math.isfinite(val_loss)) else None
    return {
        "model_key": mkey,
        "step": step,
        "tokens_seen": tokens_seen,
        "val_loss": val_loss,
        "val_ppl": val_ppl,
    }


def load_seen_keys(out_path: Path) -> Set[Tuple[str, int]]:
    seen: Set[Tuple[str, int]] = set()
    if not out_path.exists():
        return seen
    for line in out_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            seen.add((str(rec.get("model_key", "")), int(rec.get("step", -1))))
        except Exception:
            continue
    return seen


def sample_checkpoint(
    ckpt_path: Path,
    tokenizer: GPT2TokenizerAdapter,
    device: torch.device,
    out_path: Path,
    max_new_tokens: int = 48,
    temperature: float = 0.6,
    top_p: float = 0.9,
    rep_penalty: float = 1.12,
    seed: int = 42,
    prompts: Sequence[Tuple[str, str]] = EVOLUTION_PROMPTS,
    preloaded_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load checkpoint via `load_model_from_checkpoint`, sample T=1 (& T=8 for HD), and append JSONL."""
    meta_ck = preloaded_meta if preloaded_meta is not None else read_checkpoint_metadata(ckpt_path)
    model, _ = load_model_from_checkpoint(ckpt_path, max_seq_len=2048)
    model = model.to(device).eval()

    mkey = str(meta_ck["model_key"])
    step = int(meta_ck["step"])
    tokens_seen = int(meta_ck["tokens_seen"])
    val_loss = meta_ck["val_loss"]
    val_ppl = meta_ck["val_ppl"]

    print(
        f"[EVOLVE] Sampling {ckpt_path.name} | model={mkey} step={step} "
        f"tokens={tokens_seen/1e6:.2f}M val_loss={val_loss} device={device.type}",
        flush=True,
    )

    t1_comps, dt_t1 = generate_batched_completions(
        model,
        tokenizer,
        prompts,
        device=device,
        num_steps=1,
        num_worlds=1,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        rep_penalty=rep_penalty,
        seed=seed,
    )

    t8_comps: Optional[List[str]] = None
    dt_t8: Optional[float] = None
    if model.supports_variable_steps:
        t8_comps, dt_t8 = generate_batched_completions(
            model,
            tokenizer,
            prompts,
            device=device,
            num_steps=8,
            num_worlds=1,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            rep_penalty=rep_penalty,
            seed=seed,
        )

    samples: List[Dict[str, Any]] = []
    for i, (cat, prompt_txt) in enumerate(prompts):
        samples.append(
            {
                "category": cat,
                "prompt": prompt_txt,
                "t1_completion": t1_comps[i],
                "t8_completion": t8_comps[i] if t8_comps is not None else None,
            }
        )

    record: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_key": mkey,
        "checkpoint": ckpt_path.name,
        "step": step,
        "tokens_seen": tokens_seen,
        "tokens_m": round(tokens_seen / 1e6, 2),
        "val_loss": round(val_loss, 4) if (val_loss is not None and math.isfinite(val_loss)) else None,
        "val_ppl": round(val_ppl, 2) if (val_ppl is not None and math.isfinite(val_ppl)) else None,
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "rep_penalty": float(rep_penalty),
        "seed": int(seed),
        "gen_sec_t1": round(dt_t1, 2),
        "gen_sec_t8": round(dt_t8, 2) if dt_t8 is not None else None,
        "samples": samples,
    }

    # Strict allow_nan=False guarantees valid JSON for the browser LAN dashboard
    line_str = json.dumps(record, allow_nan=False)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(line_str + "\n")
        f.flush()

    t8_s = f" | T8={dt_t8:.1f}s" if dt_t8 is not None else ""
    print(
        f"[EVOLVE DONE] {mkey} step={step} ({tokens_seen/1e6:.1f}M tok) | "
        f"T1={dt_t1:.1f}s{t8_s} -> {out_path}",
        flush=True,
    )

    del model
    gc.collect()
    return record


def _discover_candidate_ckpts(watch_dir: Path) -> List[Path]:
    """Return non-tmp checkpoint files (`*_tok*m.pt`, `*_best.pt`, `*_latest.pt`), oldest first."""
    if not watch_dir.exists():
        return []
    candidates: List[Path] = []
    for p in watch_dir.glob("*.pt"):
        name = p.name
        if name.endswith(".tmp.pt"):
            continue
        if any(tag in name for tag in ("_tok", "_latest.pt", "_best.pt", "_final.pt")):
            candidates.append(p)

    # Prefer milestone (`_tok*m.pt`) / `_best.pt` before `_latest.pt` when mtimes tie
    def _sort_key(p: Path) -> Tuple[int, int, str]:
        try:
            st = p.stat()
            prio = 0 if "_tok" in p.name else (1 if "_best.pt" in p.name else 2)
            return (int(st.st_mtime_ns), prio, p.name)
        except OSError:
            return (0, 9, p.name)

    candidates.sort(key=_sort_key)
    return candidates


def run_watch_loop(
    watch_dir: Path,
    out_path: Path,
    tokenizer: GPT2TokenizerAdapter,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    seen_steps = load_seen_keys(out_path)
    file_fingerprints: Dict[str, Tuple[int, int]] = {}
    print(
        f"[WATCH] Monitoring {watch_dir} every {args.poll_sec}s -> {out_path} "
        f"(existing_snapshots={len(seen_steps)}, device={device.type}, threads={args.threads})",
        flush=True,
    )

    while True:
        try:
            for ckpt_path in _discover_candidate_ckpts(watch_dir):
                try:
                    st = ckpt_path.stat()
                except OSError:
                    continue
                fp = (int(st.st_mtime_ns), int(st.st_size))
                key_str = str(ckpt_path)
                if file_fingerprints.get(key_str) == fp:
                    continue
                # Snapshot file metadata; if file is replaced concurrently, skip until next poll
                try:
                    meta_ck = read_checkpoint_metadata(ckpt_path)
                except Exception as exc:
                    print(f"[WATCH WARN] Could not read {ckpt_path.name} ({exc}); will retry next poll.", flush=True)
                    continue

                file_fingerprints[key_str] = fp
                dedup_key = (str(meta_ck["model_key"]), int(meta_ck["step"]))
                if dedup_key in seen_steps:
                    continue
                if int(meta_ck["step"]) <= 0:
                    continue

                try:
                    sample_checkpoint(
                        ckpt_path=ckpt_path,
                        tokenizer=tokenizer,
                        device=device,
                        out_path=out_path,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        rep_penalty=args.rep_penalty,
                        seed=args.seed,
                        preloaded_meta=meta_ck,
                    )
                    seen_steps.add(dedup_key)
                except Exception as exc:
                    print(f"[WATCH ERROR] Sampling failed for {ckpt_path.name}: {exc}", flush=True)
                    file_fingerprints.pop(key_str, None)
        except KeyboardInterrupt:
            print("[WATCH] Interrupted; exiting cleanly.", flush=True)
            break

        if args.once:
            break
        time.sleep(max(1.0, float(args.poll_sec)))


def run_dry_run_smoke(tokenizer: GPT2TokenizerAdapter) -> None:
    """Fast 5-second strictly CPU-only dry-run verifying all 10 prompts, batching parity, & watch dedup."""
    print(f"\n{'='*96}")
    print(f"  SAMPLE 125M EVOLUTION CPU DRY-RUN (tokenizer={tokenizer.backend}, V={tokenizer.vocab_size})")
    print(f"{'='*96}")
    assert len(EVOLUTION_PROMPTS) == 10
    for cat, ptxt in EVOLUTION_PROMPTS:
        ids = tokenizer.encode(ptxt)
        assert len(ids) >= 8 and max(ids) < GPT2_VOCAB_SIZE
        assert tokenizer.decode(ids) == ptxt
        print(f"  [PROMPT OK] {cat:18s} ({len(ids):2d} tok): {ptxt.splitlines()[0][:64]}")

    # Verify isolation guard refuses root `results/`
    try:
        _ensure_isolated_out_path(str(PROJECT_ROOT / "results" / "bad.jsonl"))
        raise AssertionError("Isolation guard failed to block root results/!")
    except ValueError:
        print("  [OK] Root `results/` write strictly blocked.")

    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ckpt_dir = td_p / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = td_p / "evolution_samples.jsonl"

        # 1. Tiny HyperDeltaV23 checkpoint (matching exact train_hyperdelta_125m_chinchilla.py schema)
        hd_cfg = ModelConfig(
            vocab_size=GPT2_VOCAB_SIZE,
            d_model=64,
            n_heads=4,
            d_ff=128,
            max_seq_len=512,
            dropout=0.0,
            is_causal=True,
            tie_embeddings=True,
            pad_token_id=0,
            num_steps=4,
            extra={
                "m_slots": 4,
                "d_w": 32,
                "n_ws_heads": 2,
                "d_ff_w": 64,
                "bookend_window": 64,
                "ws_block_size": 16,
                "chunk_size": 32,
                "k_train": 1,
                "k_eval": 1,
                "randomize_depth": False,
            },
        )
        hd_m = HyperDeltaV23(hd_cfg).eval()
        hd_ckpt = ckpt_dir / "chinchilla125m_hyper_delta_v23_tok52m.pt"
        torch.save(
            {
                "state_dict": hd_m.state_dict(),
                "model_config": {k: v for k, v in hd_cfg.__dict__.items()},
                "model_key": "hyper_delta_v23",
                "meta": {"model_key": "hyper_delta_v23"},
                "step": 100,
                "tokens_seen": 52_428_800,
                "best_val_loss": 5.25,
            },
            hd_ckpt,
        )

        # Verify right-padded batched generation == solo unbatched generation (greedy exact parity!)
        c_batch, _ = generate_batched_completions(
            hd_m, tokenizer, EVOLUTION_PROMPTS[:2], device=device, num_steps=2, max_new_tokens=4, temperature=0.0, seed=42
        )
        c_solo0, _ = generate_batched_completions(
            hd_m, tokenizer, [EVOLUTION_PROMPTS[0]], device=device, num_steps=2, max_new_tokens=4, temperature=0.0, seed=42
        )
        assert c_batch[0] == c_solo0[0], f"Batch vs solo mismatch: {c_batch[0]!r} vs {c_solo0[0]!r}"
        print("  [OK] Right-padded batched causal generation == unbatched solo generation (exact greedy match!)")

        # 2. Tiny gpt2_125m checkpoint (1 layer)
        gp_cfg = ModelConfig(
            vocab_size=GPT2_VOCAB_SIZE,
            d_model=64,
            n_heads=4,
            d_ff=128,
            max_seq_len=512,
            dropout=0.0,
            is_causal=True,
            tie_embeddings=True,
            pad_token_id=0,
            num_steps=1,
        )
        gp_m = StandardTransformer(gp_cfg, num_layers=1).eval()
        gp_ckpt = ckpt_dir / "chinchilla125m_gpt2_125m_latest.pt"
        torch.save(
            {
                "state_dict": gp_m.state_dict(),
                "model_config": {k: v for k, v in gp_cfg.__dict__.items()},
                "model_key": "gpt2_125m",
                "meta": {"model_key": "gpt2_125m", "num_layers": 1},
                "step": 100,
                "tokens_seen": 52_428_800,
                "best_val_loss": float("inf"),  # Verify inf -> None sanitization!
            },
            gp_ckpt,
        )

        # 3. Test watch-dir `--once` + dedup on second pass
        ns = argparse.Namespace(
            poll_sec=1.0,
            threads=4,
            max_new_tokens=6,
            temperature=0.6,
            top_p=0.9,
            rep_penalty=1.12,
            seed=42,
            once=True,
        )
        run_watch_loop(ckpt_dir, out_jsonl, tokenizer, device, ns)
        lines1 = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines1) == 2, f"Expected 2 snapshots, got {len(lines1)}"
        by_m = {r["model_key"]: r for r in lines1}
        assert len(by_m["hyper_delta_v23"]["samples"]) == 10
        assert by_m["hyper_delta_v23"]["samples"][0]["t1_completion"] is not None
        assert by_m["hyper_delta_v23"]["samples"][0]["t8_completion"] is not None
        assert by_m["gpt2_125m"]["samples"][0]["t1_completion"] is not None
        assert by_m["gpt2_125m"]["samples"][0]["t8_completion"] is None
        assert by_m["gpt2_125m"]["val_loss"] is None  # inf sanitized cleanly!

        # Re-run watch loop -> strict dedup must append 0 duplicate lines
        run_watch_loop(ckpt_dir, out_jsonl, tokenizer, device, ns)
        lines2 = [l for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines2) == 2, f"Dedup failed: got {len(lines2)} lines"
        print("  [OK] Both HyperDeltaV23 (T=1 + T=8) & gpt2_125m (T=1) watch + JSONL schema + inf-safe + dedup PASSED!")

    print("\nSAMPLE 125M EVOLUTION CPU DRY-RUN 100% PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 125M Brain Evolution Sampler (CPU-safe, 0 GPU VRAM)")
    parser.add_argument("--ckpt", type=str, default=None, help="Single checkpoint .pt to sample once")
    parser.add_argument("--watch-dir", type=str, default=None, help="Directory of checkpoints to poll for new steps")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH, help="Output JSONL path (isolated to results/hyperdelta_125m/)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=12, help="CPU torch thread count (default 12 on 48-core Colab host)")
    parser.add_argument("--poll-sec", type=float, default=60.0, help="Polling interval in seconds for --watch-dir")
    parser.add_argument("--once", action="store_true", help="Scan --watch-dir once and exit")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--rep-penalty", type=float, default=1.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(max(1, int(args.threads)))

    tokenizer = GPT2TokenizerAdapter()

    if args.dry_run:
        run_dry_run_smoke(tokenizer)
        return

    out_path = _ensure_isolated_out_path(args.out)
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    if args.ckpt:
        ckpt_p = Path(args.ckpt)
        if not ckpt_p.is_absolute():
            ckpt_p = PROJECT_ROOT / ckpt_p
        sample_checkpoint(
            ckpt_path=ckpt_p,
            tokenizer=tokenizer,
            device=device,
            out_path=out_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            seed=args.seed,
        )
    elif args.watch_dir:
        wdir = Path(args.watch_dir)
        if not wdir.is_absolute():
            wdir = PROJECT_ROOT / wdir
        run_watch_loop(wdir, out_path, tokenizer, device, args)
    else:
        parser.error("Specify one of --dry-run, --ckpt <path>, or --watch-dir <dir>.")


if __name__ == "__main__":
    main()
