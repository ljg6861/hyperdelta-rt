"""Track 2: Latent AlphaZero Bounded Recursive Self-Improvement (RSI) on `7.2M` `Sudoku-Extreme`.

Proves genuine ZERO-HUMAN-LABEL, ZERO-CoT recursive self-improvement starting from our audited
`74.98%` (`N=10,000`) / `73.55%` (`N=2,000`) `7.20M HyperDelta-RT v2.3` checkpoint:

  Round 0: Audited `7.20M` anchor checkpoint (`1,000` human-labeled puzzles + `[AUG]`).
  Rounds r = 1, 2, 3 (Exact Latent AlphaZero Loop — ZERO extra human labels!):
    Step A (Deep Silent Self-Play Search):
      Take `4,000` fresh unlabeled puzzles (strictly from `train.csv` rows >= 7,000, `answer`
      column NEVER read/stored, 0% exact/canonical/D4 overlap with `train`, `id_val`, `id_test`,
      `public_test N=2,000`, `public_test N=10,000`, AND all 422,786 rows of `test_full.csv`!)
      and run deep latent adaptive search `(K=16, T_max=256, dT=16, p>=0.98)`.
    Step B (Exact Mathematical Verifier Filter — 27-Unit Rules ONLY):
      Keep ONLY model-generated predictions passing `verify_sudoku9_solution(puzzle, pred) == True`
      (checking ensemble prediction first, then the `K=16` parallel latent worlds, logging both
      rates separately!) AND verified 0% solved-grid canonical overlap against all eval splits.
    Step C (Fast-Weight Distillation):
      Train from previous round's best `id_val` EMA weights on `original_1k + all_verified_pairs`
      with `[AUG]` symmetry, `N_sup=8x4` (`step_per_cycle=True`), `K=2`, `EMA=0.999`, `bs=64`,
      cosine LR `3e-4 -> 2e-5`, strict `id_val`-only best checkpoint selection!
    Step D (Pure Unsupervised Held-Out Evaluation — ZERO Sudoku rules / ZERO verifier):
      Evaluate round `r`'s best `id_val` EMA checkpoint on canonical `N=2,000` (`1587f058e1df`)
      at BOTH Fast `(K=2, T=32)` AND Deep Unsupervised Adaptive Halt `(K=2,4,8,16, T_max=256)`.
  Final Official Evaluation:
    Evaluate the strictly `id_val`-best RSI round on official full-CSV `N=10,000` (`e364f44834c2`).

Strictly isolated to `results/reasoning_benchmarks/latent_alphazero_rsi/` and
`results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl` (refuses root `results/`).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import socket
import sys
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.benchmarks.base import BenchmarkDataset, ExampleRecord, make_collate_fn, sha256_str, split_digest
from src.benchmarks.reasoning_grids import (
    REASONING_GRIDS_DIR,
    SUDOKU_EXTREME_TEST_URL,
    SUDOKU_EXTREME_TRAIN_URL,
    AugmentedGridDataset,
    _download_file,
    build_sudoku_extreme_splits,
)
from src.benchmarks.sudoku9x9 import (
    BLANK_ID as S9_BLANK_ID,
    DIGIT_OFFSET as S9_DIGIT_OFFSET,
    PAD_ID as S9_PAD_ID,
    VOCAB_SIZE as S9_VOCAB_SIZE,
    canonical_digit_relabel9,
    verify_sudoku9_solution,
)
from src.common import IGNORE_INDEX, ModelConfig, TaskSpec, seed_everything
from src.gpu_lock import assert_vram_budget, clear_cuda_cache, get_peak_vram_mb, gpu_lock, reset_peak_vram
from src.models.hyper_delta_v23 import HyperDeltaV23
from src.trainer import _build_adamw
from scripts.run_reasoning_benchmarks import (
    ModelEMA,
    _compute_lr,
    _estimate_flops_kt,
    _slice_carry_state,
    evaluate_sudoku_adaptive_halt,
)

DEFAULT_ANCHOR_CKPT = (
    "results/reasoning_benchmarks/checkpoints/"
    "bench_v23_trm7m_sota_aug_sudoku_extreme_7m_hyper_delta_v23_lr1e-03_s42_best.pt"
)
DEFAULT_RSI_DIR = "results/reasoning_benchmarks/latent_alphazero_rsi"
DEFAULT_SUMMARY_JSONL = "results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl"
UNLABELED_POOL_15K_PATH = REASONING_GRIDS_DIR / "sudoku_extreme" / "unlabeled_pool_15k.json"
UNLABELED_POOL_PATH = UNLABELED_POOL_15K_PATH
OFFICIAL_10K_CACHE_PATH = REASONING_GRIDS_DIR / "sudoku_extreme" / "official_10k_e364f448_cache.json"
TRM_TARGET_PCT = 87.4

# Precomputed 8 dihedral (D4) index permutations on a 9x9 grid (exact match to np.rot90 + np.fliplr)
_D4_BASE = np.arange(81, dtype=np.int32).reshape(9, 9)
_D4_PERMS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple((np.fliplr(np.rot90(_D4_BASE, k=(s % 4))) if s >= 4 else np.rot90(_D4_BASE, k=(s % 4))).reshape(81).tolist())
    for s in range(8)
)


def _default_pool_path(n_pool: int) -> Path:
    if n_pool == 15000:
        return UNLABELED_POOL_15K_PATH
    tag = f"{n_pool // 1000}k" if (n_pool % 1000 == 0) else str(n_pool)
    return REASONING_GRIDS_DIR / "sudoku_extreme" / f"unlabeled_pool_{tag}.json"


def _assert_isolated(path: Path) -> None:
    resolved = path.resolve()
    root_res = (PROJECT_ROOT / "results").resolve()
    if resolved.parent == root_res:
        raise ValueError(f"Refusing to write to root results/: {resolved}")


def _puzzle_str_to_digits(q: str) -> List[int]:
    return [0 if ch in (".", "0") else int(ch) for ch in q]


def _digits_to_input_ids(puz_digits: Sequence[int]) -> List[int]:
    return [S9_BLANK_ID if d == 0 else (S9_DIGIT_OFFSET + d - 1) for d in puz_digits]


def _digits_to_labels(sol_digits: Sequence[int]) -> List[int]:
    return [S9_DIGIT_OFFSET + d - 1 for d in sol_digits]


def _canonical_puzzle_d4_hash_str(q_norm: str) -> str:
    """Fast exact D4 + digit-relabeling canonical hash on an 81-char '0'..'9' puzzle string."""
    best: Optional[str] = None
    for perm in _D4_PERMS:
        mapping: Dict[str, str] = {"0": "0"}
        nxt = 1
        chars: List[str] = []
        for idx in perm:
            ch = q_norm[idx]
            mapped = mapping.get(ch)
            if mapped is None:
                mapped = str(nxt)
                mapping[ch] = mapped
                nxt += 1
            chars.append(mapped)
        cand = "".join(chars)
        if best is None or cand < best:
            best = cand
    assert best is not None
    return sha256_str("sx:puz_d4_digit:" + best)


def _canonical_puzzle_d4_hash(puz_digits: Sequence[int]) -> str:
    """D4 (8 dihedral symmetries) + digit-relabeling canonical hash of a puzzle (NO answer needed!)."""
    q_norm = "".join("0" if int(d) == 0 else str(int(d)) for d in puz_digits)
    return _canonical_puzzle_d4_hash_str(q_norm)


def _record_puz_digits(rec: ExampleRecord) -> List[int]:
    return [0 if int(tk) == S9_BLANK_ID else (int(tk) - S9_DIGIT_OFFSET + 1) for tk in rec.input_ids]


def _record_sol_digits(rec: ExampleRecord) -> List[int]:
    return [int(tk) - S9_DIGIT_OFFSET + 1 for tk in rec.labels]


def _ds_hash(ds: BenchmarkDataset) -> str:
    return split_digest(ds.example_hashes())


def _load_or_build_official_10k_dataset(task_spec: TaskSpec, seed: int = 42) -> Tuple[BenchmarkDataset, str]:
    """Load exact official full-CSV N=10,000 split (`e364f44834c2`), caching parsed JSON for speed."""
    if OFFICIAL_10K_CACHE_PATH.exists():
        data = json.loads(OFFICIAL_10K_CACHE_PATH.read_text(encoding="utf-8"))
        recs = [
            ExampleRecord(
                input_ids=r["input_ids"],
                labels=r["labels"],
                example_hash=r["example_hash"],
                canonical_hash=r["canonical_hash"],
                difficulty=float(r["difficulty"]),
                meta=r["meta"],
            )
            for r in data["records"]
        ]
        ds = BenchmarkDataset(recs, "public_test", task_spec)
        h = _ds_hash(ds)
        assert h == data["split_hash"] and h.startswith("e364f44834c2"), f"Bad cached 10k hash: {h}"
        return ds, h

    print("[DATA] Building exact official full-CSV N=10,000 split (`e364f44834c2`)...", flush=True)
    splits_10k = build_sudoku_extreme_splits(
        seed=seed, n_train=1000, n_val=500, n_test=10000, augment=False, download_full_csv=True, use_cache=True
    )
    ds_10k = splits_10k.ood_tests["public_test"]
    h10 = _ds_hash(ds_10k)
    assert h10.startswith("e364f44834c2"), f"Expected e364f44834c2, got {h10}"
    OFFICIAL_10K_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split_hash": h10,
        "n_examples": len(ds_10k),
        "records": [
            {
                "input_ids": list(r.input_ids),
                "labels": list(r.labels),
                "example_hash": r.example_hash,
                "canonical_hash": r.canonical_hash,
                "difficulty": float(r.difficulty),
                "meta": dict(r.meta),
            }
            for r in ds_10k.records
        ],
    }
    OFFICIAL_10K_CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[DATA] Cached official N=10,000 split ({h10[:12]}) -> {OFFICIAL_10K_CACHE_PATH}", flush=True)
    return ds_10k, h10


def build_or_load_unlabeled_pool_15k(
    splits_2k,
    ds_10k: BenchmarkDataset,
    n_pool: int = 15000,
    seed: int = 42,
    force_rebuild: bool = False,
    pool_path: Optional[Path] = None,
    preserve_prefix_from: Optional[Path] = None,
    preserve_prefix_n: int = 4000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Set[str]]:
    """Build or load strictly ZERO-LABEL unlabeled pool (`15k` or `30k`) from `train.csv` rows >= 7,001.

    - NEVER reads, parses, or stores the `answer` column for unlabeled candidates (`labels = None`).
    - Guarantees 0% exact AND 0% D4+digit canonical puzzle overlap against:
        `train (1k)`, `id_val (500)`, `id_test (500)`, `public_test N=2,000 (1587f058e1df)`,
        `public_test N=10,000 (e364f44834c2)`, AND ALL 422,786 rows of HuggingFace `test_full.csv`!
    - When building `n_pool > 15000` (e.g. `30,000`), strictly preserves the exact first
      `preserve_prefix_n=4,000` Round 1 rows from `unlabeled_pool_15k.json` so Rounds 2..5 draw
      disjoint `6,000`-puzzle slices (`4k..10k`, `10k..16k`, `16k..22k`, `22k..28k`).
    - Also returns `eval_canon_sol_hashes` (canonical solved-grid hashes of `id_val`, `id_test`,
      `public_test_2k`, `public_test_10k`) so post-verification self-play solutions also prove 0%
      solved-grid isomorphism leakage against every evaluation split!
    """
    sx_dir = REASONING_GRIDS_DIR / "sudoku_extreme"
    sx_dir.mkdir(parents=True, exist_ok=True)
    target_pool_path = Path(pool_path) if pool_path is not None else _default_pool_path(n_pool)

    # 1. Build exact & D4+digit exclusion sets from ALL canonical & official eval splits
    excl_ex_hashes: Set[str] = set()
    excl_d4_puz_hashes: Set[str] = set()
    eval_canon_sol_hashes: Set[str] = set()

    protected_splits = {
        "train_1k": splits_2k.train.records,
        "id_val": splits_2k.id_val.records,
        "id_test": splits_2k.id_test.records,
        "public_test_2k": splits_2k.ood_tests["public_test"].records,
        "public_test_10k": ds_10k.records,
    }
    for sname, recs in protected_splits.items():
        for r in recs:
            excl_ex_hashes.add(r.example_hash)
            excl_d4_puz_hashes.add(_canonical_puzzle_d4_hash(_record_puz_digits(r)))
            if sname != "train_1k":
                eval_canon_sol_hashes.add(r.canonical_hash)

    # Fast load path when pre-built pool JSON already exists on disk (avoids 718 MB download on Colab!)
    if target_pool_path.exists() and not force_rebuild:
        cached = json.loads(target_pool_path.read_text(encoding="utf-8"))
        pool = cached["puzzles"]
        if len(pool) >= n_pool:
            # Re-verify ZERO answer field, exact pool hash, and ZERO overlap vs protected splits!
            sub = pool[:n_pool]
            seen_ex: Set[str] = set()
            seen_d4: Set[str] = set()
            for item in sub:
                assert "answer" not in item and "labels" not in item, "Unlabeled pool MUST NOT contain answers!"
                assert item["train_csv_row"] > 7000, f"Row <= 7000 in pool: {item['train_csv_row']}"
                assert item["example_hash"] not in excl_ex_hashes, "Exact overlap detected in cached pool!"
                assert item["puz_d4_hash"] not in excl_d4_puz_hashes, "D4-digit overlap detected in cached pool!"
                assert item["example_hash"] not in seen_ex, "Duplicate example_hash in cached pool!"
                assert item["puz_d4_hash"] not in seen_d4, "Duplicate puz_d4_hash in cached pool!"
                seen_ex.add(item["example_hash"])
                seen_d4.add(item["puz_d4_hash"])
            print(
                f"[DATA] Loaded verified ZERO-LABEL pool ({len(sub):,} puzzles, "
                f"hash={cached['audit']['pool_hash'][:12]}) <- {target_pool_path.name}",
                flush=True,
            )
            return sub, cached["audit"], eval_canon_sol_hashes

    # 2. Exclude BOTH exact `q` AND D4+digit canonical hash of ALL 422,786 rows in `test_full.csv`!
    test_full_csv = _download_file(SUDOKU_EXTREME_TEST_URL, sx_dir / "test_full.csv", max_bytes=None)
    print(f"[DATA] Indexing exact + D4+digit hashes for ALL rows of {test_full_csv.name}...", flush=True)
    t_idx0 = time.perf_counter()
    n_test_full_rows = 0
    with open(test_full_csv, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("question") or "").strip()
            if len(q) == 81:
                excl_ex_hashes.add(sha256_str(f"sx:puz:{q}"))
                excl_d4_puz_hashes.add(_canonical_puzzle_d4_hash_str(q.replace(".", "0")))
                n_test_full_rows += 1
    print(
        f"[DATA] Indexed {n_test_full_rows:,} test_full.csv rows (exact + D4+digit) in "
        f"{time.perf_counter() - t_idx0:.1f}s.",
        flush=True,
    )

    # 3. Optionally preserve exact Round 1 prefix (rows 0..4,000) from `unlabeled_pool_15k.json`!
    prefix_items: List[Dict[str, Any]] = []
    seen_pool_ex: Set[str] = set()
    seen_pool_d4: Set[str] = set()
    prefix_src = preserve_prefix_from
    if prefix_src is None and n_pool > 15000 and UNLABELED_POOL_15K_PATH.exists():
        prefix_src = UNLABELED_POOL_15K_PATH
    if prefix_src is not None and prefix_src.exists() and preserve_prefix_n > 0:
        prev_data = json.loads(prefix_src.read_text(encoding="utf-8"))
        prev_puzzles = prev_data["puzzles"][:preserve_prefix_n]
        assert len(prev_puzzles) == preserve_prefix_n
        for item in prev_puzzles:
            assert "answer" not in item and "labels" not in item
            assert item["train_csv_row"] > 7000
            assert item["example_hash"] not in excl_ex_hashes, (
                f"Preserved prefix row {item['train_csv_row']} has exact overlap with test_full.csv!"
            )
            assert item["puz_d4_hash"] not in excl_d4_puz_hashes, (
                f"Preserved prefix row {item['train_csv_row']} has D4+digit overlap with test_full.csv!"
            )
            seen_pool_ex.add(item["example_hash"])
            seen_pool_d4.add(item["puz_d4_hash"])
            prefix_items.append(item)
        print(
            f"[DATA] Preserved exact {len(prefix_items):,} Round 1 prefix rows from {prefix_src.name} "
            f"(verified 0 exact & 0 D4+digit overlap vs all {n_test_full_rows:,} test_full.csv rows!)",
            flush=True,
        )

    n_remaining = n_pool - len(prefix_items)
    assert n_remaining >= 0

    # 4. Stream ONLY `question, rating, source` from `train_full.csv` (or `train_prefix_unlabeled_30mb.csv`)
    #    strictly at `row_idx > 7000`, NEVER reading `answer` column!
    train_full_path = sx_dir / "train_full.csv"
    if train_full_path.exists() and train_full_path.stat().st_size > 100_000_000:
        train_src = train_full_path
        drop_last_line = False
    elif n_pool <= 15000:
        train_src = _download_file(
            SUDOKU_EXTREME_TRAIN_URL, sx_dir / "train_prefix_unlabeled_30mb.csv", max_bytes=30_000_000
        )
        drop_last_line = True
    else:
        train_src = _download_file(
            SUDOKU_EXTREME_TRAIN_URL, sx_dir / "train_prefix_unlabeled_80mb.csv", max_bytes=80_000_000
        )
        drop_last_line = True

    print(
        f"[DATA] Streaming {train_src.name} (rows > 7,000, STRIPPING answer column completely) "
        f"for {n_remaining:,} fresh unlabeled puzzles...",
        flush=True,
    )
    buckets: Dict[str, List[Dict[str, Any]]] = {"r0": [], "r1_19": [], "r20p": []}
    # Target difficulty mix for remaining slices: 10% r0, 40% r1-19, 50% r20+
    target_counts = {
        "r0": int(round(0.10 * n_remaining)),
        "r1_19": int(round(0.40 * n_remaining)),
        "r20p": n_remaining - int(round(0.10 * n_remaining)) - int(round(0.40 * n_remaining)),
    }
    cap_mult = 2
    skipped_overlap = 0
    row_idx = 0

    with open(train_src, "r", encoding="utf-8", errors="ignore") as f:
        header_line = f.readline()
        headers = [h.strip() for h in next(csv.reader([header_line]))]
        q_col = headers.index("question")
        r_col = headers.index("rating")
        s_col = headers.index("source") if "source" in headers else -1
        # Explicitly NEVER index or read `answer` column!
        reader = csv.reader(f)
        for cols in reader:
            row_idx += 1
            if row_idx <= 7000:
                continue  # Strictly after ALL 6,914 rows of train_prefix_5000.csv!
            if len(cols) <= max(q_col, r_col):
                continue
            q = cols[q_col].strip()
            if len(q) != 81:
                continue
            try:
                rating = int(cols[r_col])
            except (TypeError, ValueError):
                rating = 0
            bkey = "r0" if rating == 0 else ("r1_19" if rating < 20 else "r20p")
            if len(buckets[bkey]) >= target_counts[bkey] * cap_mult:
                if all(len(buckets[k]) >= target_counts[k] * cap_mult for k in buckets):
                    break
                continue

            ex_h = sha256_str(f"sx:puz:{q}")
            if ex_h in excl_ex_hashes or ex_h in seen_pool_ex:
                skipped_overlap += 1
                continue
            d4_h = _canonical_puzzle_d4_hash_str(q.replace(".", "0"))
            if d4_h in excl_d4_puz_hashes or d4_h in seen_pool_d4:
                skipped_overlap += 1
                continue

            seen_pool_ex.add(ex_h)
            seen_pool_d4.add(d4_h)
            buckets[bkey].append(
                {
                    "question": q,
                    "rating": int(rating),
                    "source": cols[s_col].strip() if (s_col >= 0 and s_col < len(cols)) else "",
                    "example_hash": ex_h,
                    "puz_d4_hash": d4_h,
                    "train_csv_row": int(row_idx),
                }
            )
        if drop_last_line:
            # Drop potentially truncated final HTTP-Range candidate if any
            for k in buckets:
                if buckets[k] and buckets[k][-1]["train_csv_row"] == row_idx:
                    buckets[k].pop()

    rng = np.random.default_rng(seed + 90909 + (0 if n_pool == 15000 else n_pool))
    tail_pool: List[Dict[str, Any]] = []
    for k in ("r0", "r1_19", "r20p"):
        arr = buckets[k]
        if len(arr) < target_counts[k]:
            raise RuntimeError(f"Only collected {len(arr)}/{target_counts[k]} unlabeled puzzles for bucket {k}")
        perm = rng.permutation(len(arr))[: target_counts[k]]
        for idx in perm:
            tail_pool.append(arr[int(idx)])
    # Uniformly interleave buckets so EVERY 6,000-puzzle slice (4k..10k, 10k..16k, 16k..22k, 22k..28k)
    # has an identical ~10% r0 / 40% r1-19 / 50% r20+ difficulty mix!
    final_perm = rng.permutation(len(tail_pool))
    tail_pool = [tail_pool[int(i)] for i in final_perm]
    pool = prefix_items + tail_pool
    assert len(pool) == n_pool

    # Final ironclad zero-overlap & zero-label verification across entire pool
    chk_ex: Set[str] = set()
    chk_d4: Set[str] = set()
    for item in pool:
        assert "answer" not in item and "labels" not in item
        assert item["train_csv_row"] > 7000
        assert item["example_hash"] not in excl_ex_hashes
        assert item["puz_d4_hash"] not in excl_d4_puz_hashes
        assert item["example_hash"] not in chk_ex
        assert item["puz_d4_hash"] not in chk_d4
        chk_ex.add(item["example_hash"])
        chk_d4.add(item["puz_d4_hash"])

    pool_hash = sha256_str(",".join(x["example_hash"] for x in pool))
    prefix_hash = sha256_str(",".join(x["example_hash"] for x in pool[: len(prefix_items)])) if prefix_items else ""
    audit = {
        "n_pool": len(pool),
        "pool_hash": pool_hash,
        "preserved_prefix_n": len(prefix_items),
        "preserved_prefix_hash": prefix_hash,
        "min_train_csv_row": min(x["train_csv_row"] for x in pool),
        "max_train_csv_row": max(x["train_csv_row"] for x in pool),
        "answer_column_read": False,
        "n_test_full_rows_excluded": n_test_full_rows,
        "test_full_d4_digit_excluded": True,
        "skipped_overlap_candidates": skipped_overlap,
        "exact_overlap_vs_all_protected": 0,
        "d4_digit_overlap_vs_all_protected": 0,
        "exact_overlap_vs_test_full_422k": 0,
        "d4_digit_overlap_vs_test_full_422k": 0,
        "strata_counts": {
            "r0": sum(1 for x in pool if x["rating"] == 0),
            "r1_19": sum(1 for x in pool if 1 <= x["rating"] < 20),
            "r20p": sum(1 for x in pool if x["rating"] >= 20),
        },
        "protected_hashes": {
            "train_1k": _ds_hash(splits_2k.train),
            "id_val": _ds_hash(splits_2k.id_val),
            "id_test": _ds_hash(splits_2k.id_test),
            "public_test_2k": _ds_hash(splits_2k.ood_tests["public_test"]),
            "public_test_10k": _ds_hash(ds_10k),
        },
    }
    target_pool_path.parent.mkdir(parents=True, exist_ok=True)
    target_pool_path.write_text(json.dumps({"audit": audit, "puzzles": pool}), encoding="utf-8")
    print(
        f"[DATA] Built ZERO-LABEL pool ({len(pool):,} puzzles, hash={pool_hash[:12]}, "
        f"prefix={len(prefix_items):,}, min_row={audit['min_train_csv_row']}, "
        f"strata={audit['strata_counts']}, excluded_test_full={n_test_full_rows:,} [exact+D4], overlap=0) "
        f"-> {target_pool_path}",
        flush=True,
    )
    return pool, audit, eval_canon_sol_hashes


# =============================================================================
# Step A + Step B: Deep Silent Self-Play Search + 27-Unit Verifier Filter
# =============================================================================


@torch.no_grad()
def run_self_play_generation(
    model: HyperDeltaV23,
    unlabeled_slice: List[Dict[str, Any]],
    eval_canon_sol_hashes: Set[str],
    existing_train_canon_sols: Set[str],
    device: torch.device,
    search_K: int = 16,
    search_T_max: int = 256,
    search_dT: int = 16,
    halt_prob: float = 0.98,
    batch_size: int = 64,
    allow_world_fallback: bool = True,
    is_main: bool = True,
    log_scale: int = 1,
    log_total: Optional[int] = None,
) -> Tuple[List[ExampleRecord], Dict[str, Any]]:
    """Run deep latent adaptive self-play search on unlabeled puzzles & filter via 27-unit Sudoku rules ONLY."""
    model.eval()
    is_cuda = device.type == "cuda"
    n_total = len(unlabeled_slice)

    verified_recs: List[ExampleRecord] = []
    verified_json_rows: List[Dict[str, Any]] = []
    n_ens_solved = 0
    n_world_bonus = 0
    n_rejected_eval_iso = 0
    n_rejected_dup_sol = 0
    strata_stats: Dict[str, List[int]] = {
        "r0": [0, 0, 0],     # [ens_solved, total_verified, total_queried]
        "r1_19": [0, 0, 0],
        "r20p": [0, 0, 0],
    }

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for start in range(0, n_total, batch_size):
        chunk = unlabeled_slice[start : start + batch_size]
        B = len(chunk)
        puz_digits_list = [_puzzle_str_to_digits(item["question"]) for item in chunk]
        inp_full = torch.tensor(
            [_digits_to_input_ids(pd) for pd in puz_digits_list], dtype=torch.long, device=device
        )

        final_ens_preds = torch.empty((B, 81), dtype=torch.long, device=device)
        final_world_preds = (
            torch.empty((B, search_K, 81), dtype=torch.long, device=device)
            if allow_world_fallback and search_K > 1
            else None
        )
        halt_T = torch.zeros((B,), dtype=torch.long, device=device)
        active_orig = torch.arange(B, device=device)
        inp_act = inp_full
        carry: Optional[Dict[str, Any]] = None
        prev_preds: Optional[torch.Tensor] = None
        step_offset = 0

        while active_orig.numel() > 0 and step_offset < search_T_max:
            cur_dT = min(search_dT, search_T_max - step_offset)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                out = model(
                    inp_act,
                    num_steps=cur_dT,
                    num_worlds=search_K,
                    return_world_logits=bool(allow_world_fallback and search_K > 1),
                    carry_state=carry,
                    return_carry_state=True,
                    step_offset=step_offset,
                )
            probs = F.softmax(out.logits.float(), dim=-1)
            max_prob, cur_preds = probs.max(dim=-1)
            min_cell_prob = max_prob.min(dim=-1).values
            step_offset += cur_dT

            if step_offset >= search_T_max:
                halt_mask = torch.ones((active_orig.numel(),), dtype=torch.bool, device=device)
            elif prev_preds is not None:
                unchanged = (cur_preds == prev_preds).all(dim=-1)
                halt_mask = unchanged & (min_cell_prob >= float(halt_prob))
            else:
                halt_mask = torch.zeros((active_orig.numel(),), dtype=torch.bool, device=device)

            if halt_mask.any():
                done_orig = active_orig[halt_mask]
                final_ens_preds[done_orig] = cur_preds[halt_mask]
                halt_T[done_orig] = step_offset
                if final_world_preds is not None and out.metrics.get("world_logits") is not None:
                    w_preds = out.metrics["world_logits"][halt_mask].argmax(dim=-1)
                    final_world_preds[done_orig] = w_preds

            keep_mask = ~halt_mask
            if not keep_mask.any():
                break
            B_cur = int(active_orig.numel())
            active_orig = active_orig[keep_mask]
            inp_act = inp_act[keep_mask]
            prev_preds = cur_preds[keep_mask]
            carry = _slice_carry_state(out.metrics["carry_state"], keep_mask, B_cur=B_cur, K=search_K)

        ens_np = final_ens_preds.cpu().numpy()
        wld_np = final_world_preds.cpu().numpy() if final_world_preds is not None else None
        ht_np = halt_T.cpu().numpy()

        for i, item in enumerate(chunk):
            puz_d = puz_digits_list[i]
            rt = int(item["rating"])
            bkey = "r0" if rt == 0 else ("r1_19" if rt < 20 else "r20p")
            strata_stats[bkey][2] += 1

            pred_ens_d = [0 if int(tk) < S9_DIGIT_OFFSET else (int(tk) - S9_DIGIT_OFFSET + 1) for tk in ens_np[i]]
            chosen_sol_d: Optional[List[int]] = None
            sol_src = ""
            if verify_sudoku9_solution(puz_d, pred_ens_d):
                chosen_sol_d = pred_ens_d
                sol_src = "ensemble"
                n_ens_solved += 1
                strata_stats[bkey][0] += 1
            elif wld_np is not None:
                for k_idx in range(search_K):
                    cand_d = [
                        0 if int(tk) < S9_DIGIT_OFFSET else (int(tk) - S9_DIGIT_OFFSET + 1)
                        for tk in wld_np[i, k_idx]
                    ]
                    if verify_sudoku9_solution(puz_d, cand_d):
                        chosen_sol_d = cand_d
                        sol_src = f"world_{k_idx}"
                        n_world_bonus += 1
                        break

            if chosen_sol_d is None:
                continue

            # Final mathematical anti-leakage guard: reject if verified solution is isomorphic to ANY eval grid!
            canon_sol = canonical_digit_relabel9(chosen_sol_d)
            can_h = sha256_str("sx:canon_sol:" + "".join(map(str, canon_sol)))
            if can_h in eval_canon_sol_hashes:
                n_rejected_eval_iso += 1
                continue
            if can_h in existing_train_canon_sols:
                n_rejected_dup_sol += 1
                continue

            existing_train_canon_sols.add(can_h)
            strata_stats[bkey][1] += 1
            clues = sum(1 for d in puz_d if d != 0)
            rec = ExampleRecord(
                input_ids=_digits_to_input_ids(puz_d),
                labels=_digits_to_labels(chosen_sol_d),
                example_hash=item["example_hash"],
                canonical_hash=can_h,
                difficulty=float(rt),
                meta={
                    "source": f"selfplay:{sol_src}",
                    "rating": rt,
                    "clues": clues,
                    "blanks": 81 - clues,
                    "grid_size": 9,
                    "halt_T": int(ht_np[i]),
                },
            )
            verified_recs.append(rec)
            verified_json_rows.append(
                {
                    "question": item["question"],
                    "verified_pred": "".join(map(str, chosen_sol_d)),
                    "rating": rt,
                    "example_hash": item["example_hash"],
                    "canonical_hash": can_h,
                    "sol_source": sol_src,
                    "halt_T": int(ht_np[i]),
                }
            )

        done_n = min(n_total, start + B)
        if is_main and ((done_n // 512) > ((done_n - B) // 512) or done_n == n_total):
            el = max(1e-6, time.perf_counter() - t0)
            tot_disp = log_total if log_total is not None else (n_total * log_scale)
            done_disp = min(tot_disp, done_n * log_scale)
            ens_disp = n_ens_solved * log_scale
            wb_disp = n_world_bonus * log_scale
            ver_disp = len(verified_recs) * log_scale
            print(
                f"  [SELF-PLAY] {done_disp:5d}/{tot_disp} | ens={ens_disp} ({n_ens_solved/done_n*100:.1f}%) "
                f"| +world_k={wb_disp} | verified={ver_disp} ({len(verified_recs)/done_n*100:.1f}%) "
                f"| {el/done_disp*1000:.1f} ms/ex",
                flush=True,
            )

    if is_cuda:
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    stats = {
        "n_queried": n_total,
        "ensemble_solved": n_ens_solved,
        "world_bonus_solved": n_world_bonus,
        "n_verified_added": len(verified_recs),
        "ensemble_solve_rate": float(n_ens_solved / max(1, n_total)),
        "total_solve_rate": float(len(verified_recs) / max(1, n_total)),
        "rejected_eval_iso": n_rejected_eval_iso,
        "rejected_dup_sol": n_rejected_dup_sol,
        "wall_sec": round(wall_s, 1),
        "strata": {
            k: {
                "n_queried": v[2],
                "ensemble_solved": v[0],
                "verified_added": v[1],
                "ensemble_rate": float(v[0] / max(1, v[2])),
                "verified_rate": float(v[1] / max(1, v[2])),
            }
            for k, v in strata_stats.items()
        },
        "verified_rows": verified_json_rows,
    }
    return verified_recs, stats


@torch.no_grad()
def run_self_play_generation_dist(
    model: HyperDeltaV23,
    unlabeled_slice: List[Dict[str, Any]],
    eval_canon_sol_hashes: Set[str],
    existing_train_canon_sols: Set[str],
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    search_K: int = 16,
    search_T_max: int = 256,
    search_dT: int = 16,
    halt_prob: float = 0.98,
    batch_size: int = 64,
    allow_world_fallback: bool = True,
) -> Tuple[List[ExampleRecord], Dict[str, Any]]:
    """Multi-GPU data-parallel self-play search (2.0x speedup on 2x3090, deterministic dedup merge)."""
    if world_size <= 1:
        return run_self_play_generation(
            model,
            unlabeled_slice,
            eval_canon_sol_hashes=eval_canon_sol_hashes,
            existing_train_canon_sols=existing_train_canon_sols,
            device=device,
            search_K=search_K,
            search_T_max=search_T_max,
            search_dT=search_dT,
            halt_prob=halt_prob,
            batch_size=batch_size,
            allow_world_fallback=allow_world_fallback,
        )

    # Interleaved stride ensures identical r0 / r1-19 / r20+ difficulty mix & balanced finish times across GPUs
    my_slice = unlabeled_slice[rank::world_size]
    local_seen = set(existing_train_canon_sols)
    _, local_stats = run_self_play_generation(
        model,
        my_slice,
        eval_canon_sol_hashes=eval_canon_sol_hashes,
        existing_train_canon_sols=local_seen,
        device=device,
        search_K=search_K,
        search_T_max=search_T_max,
        search_dT=search_dT,
        halt_prob=halt_prob,
        batch_size=batch_size,
        allow_world_fallback=allow_world_fallback,
        is_main=(rank == 0),
        log_scale=world_size,
        log_total=len(unlabeled_slice),
    )

    gathered: List[Optional[Dict[str, Any]]] = [None] * world_size
    dist.all_gather_object(gathered, local_stats)

    # Deterministic cross-rank merge on EVERY rank identically (exact dedup against shared existing_train_canon_sols)
    merged_recs: List[ExampleRecord] = []
    merged_rows: List[Dict[str, Any]] = []
    n_queried = 0
    n_ens = 0
    n_wb = 0
    n_rej_iso = 0
    n_rej_dup = 0
    strata_q = {"r0": 0, "r1_19": 0, "r20p": 0}
    strata_ens = {"r0": 0, "r1_19": 0, "r20p": 0}
    strata_ver = {"r0": 0, "r1_19": 0, "r20p": 0}
    max_wall = 0.0

    for g in gathered:
        assert g is not None
        n_queried += int(g["n_queried"])
        n_ens += int(g["ensemble_solved"])
        n_wb += int(g["world_bonus_solved"])
        n_rej_iso += int(g["rejected_eval_iso"])
        n_rej_dup += int(g["rejected_dup_sol"])
        max_wall = max(max_wall, float(g["wall_sec"]))
        for bk in ("r0", "r1_19", "r20p"):
            strata_q[bk] += int(g["strata"][bk]["n_queried"])
            strata_ens[bk] += int(g["strata"][bk]["ensemble_solved"])
        for row in g["verified_rows"]:
            can_h = row["canonical_hash"]
            if can_h in existing_train_canon_sols:
                n_rej_dup += 1
                continue
            existing_train_canon_sols.add(can_h)
            puz_d = _puzzle_str_to_digits(row["question"])
            sol_d = [int(ch) for ch in row["verified_pred"]]
            rt = int(row["rating"])
            bk = "r0" if rt == 0 else ("r1_19" if rt < 20 else "r20p")
            strata_ver[bk] += 1
            clues = sum(1 for d in puz_d if d != 0)
            merged_recs.append(
                ExampleRecord(
                    input_ids=_digits_to_input_ids(puz_d),
                    labels=_digits_to_labels(sol_d),
                    example_hash=row["example_hash"],
                    canonical_hash=can_h,
                    difficulty=float(rt),
                    meta={
                        "source": f"selfplay:{row['sol_source']}",
                        "rating": rt,
                        "clues": clues,
                        "blanks": 81 - clues,
                        "grid_size": 9,
                        "halt_T": int(row["halt_T"]),
                    },
                )
            )
            merged_rows.append(row)

    merged_stats = {
        "n_queried": n_queried,
        "ensemble_solved": n_ens,
        "world_bonus_solved": n_wb,
        "n_verified_added": len(merged_recs),
        "ensemble_solve_rate": float(n_ens / max(1, n_queried)),
        "total_solve_rate": float(len(merged_recs) / max(1, n_queried)),
        "rejected_eval_iso": n_rej_iso,
        "rejected_dup_sol": n_rej_dup,
        "wall_sec": round(max_wall, 1),
        "world_size": int(world_size),
        "strata": {
            bk: {
                "n_queried": strata_q[bk],
                "ensemble_solved": strata_ens[bk],
                "verified_added": strata_ver[bk],
                "ensemble_rate": float(strata_ens[bk] / max(1, strata_q[bk])),
                "verified_rate": float(strata_ver[bk] / max(1, strata_q[bk])),
            }
            for bk in ("r0", "r1_19", "r20p")
        },
        "verified_rows": merged_rows,
    }
    return merged_recs, merged_stats


# =============================================================================
# Fast Fixed-Depth Evaluator + Distributed Adaptive Halt + Step C DDP Distillation
# =============================================================================


@torch.no_grad()
def evaluate_fast_fixed(
    model: HyperDeltaV23,
    dataset: BenchmarkDataset,
    device: torch.device,
    K: int = 2,
    T: int = 32,
    batch_size: int = 64,
    rank: int = 0,
    world_size: int = 1,
) -> Dict[str, Any]:
    """Pure unsupervised fixed-depth `(K, T)` evaluation (ZERO Sudoku rules; supports multi-GPU)."""
    model.eval()
    sub_ds = (
        dataset
        if world_size <= 1
        else BenchmarkDataset(dataset.records[rank::world_size], dataset.split_name, dataset.task_spec)
    )
    loader = DataLoader(
        sub_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(dataset.task_spec.pad_token_id),
    )
    is_cuda = device.type == "cuda"
    tot_loss = 0.0
    tot_tok = 0
    tok_hits = 0
    ex_hits = 0
    valid_hits = 0
    n_tot = 0
    strata = {"r0": [0, 0], "r1_19": [0, 0], "r20p": [0, 0]}

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for batch in loader:
        inp = batch["input_ids"].to(device)
        lbl = batch["labels"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
            out = model(inp, num_steps=T, num_worlds=K)
            loss = F.cross_entropy(
                out.logits.reshape(-1, out.logits.size(-1)),
                lbl.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
        tot_loss += float(loss.item())
        preds = out.logits.argmax(dim=-1)
        tok_hits += int((preds == lbl).sum().item())
        tot_tok += int(lbl.numel())

        preds_np = preds.cpu().numpy()
        tgts_np = lbl.cpu().numpy()
        inps_np = batch["input_ids"].numpy()
        metas = batch["meta"]
        for i in range(len(preds_np)):
            ex = bool(np.array_equal(preds_np[i], tgts_np[i]))
            puz_d = [0 if int(tk) == S9_BLANK_ID else (int(tk) - S9_DIGIT_OFFSET + 1) for tk in inps_np[i]]
            pred_d = [0 if int(tk) < S9_DIGIT_OFFSET else (int(tk) - S9_DIGIT_OFFSET + 1) for tk in preds_np[i]]
            ex_hits += int(ex)
            valid_hits += int(verify_sudoku9_solution(puz_d, pred_d))
            n_tot += 1
            rt = int(metas[i].get("rating", 0))
            bkey = "r0" if rt == 0 else ("r1_19" if rt < 20 else "r20p")
            strata[bkey][0] += int(ex)
            strata[bkey][1] += 1

    if is_cuda:
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    if world_size > 1:
        local_pkg = {
            "tot_loss": tot_loss,
            "tot_tok": tot_tok,
            "tok_hits": tok_hits,
            "ex_hits": ex_hits,
            "valid_hits": valid_hits,
            "n_tot": n_tot,
            "strata": strata,
            "wall_s": wall_s,
        }
        gathered_eval: List[Optional[Dict[str, Any]]] = [None] * world_size
        dist.all_gather_object(gathered_eval, local_pkg)
        tot_loss = sum(float(g["tot_loss"]) for g in gathered_eval if g is not None)
        tot_tok = sum(int(g["tot_tok"]) for g in gathered_eval if g is not None)
        tok_hits = sum(int(g["tok_hits"]) for g in gathered_eval if g is not None)
        ex_hits = sum(int(g["ex_hits"]) for g in gathered_eval if g is not None)
        valid_hits = sum(int(g["valid_hits"]) for g in gathered_eval if g is not None)
        n_tot = sum(int(g["n_tot"]) for g in gathered_eval if g is not None)
        wall_s = max(float(g["wall_s"]) for g in gathered_eval if g is not None)
        strata = {
            k: [
                sum(int(g["strata"][k][0]) for g in gathered_eval if g is not None),
                sum(int(g["strata"][k][1]) for g in gathered_eval if g is not None),
            ]
            for k in ("r0", "r1_19", "r20p")
        }

    ms_ex = wall_s * 1000.0 / max(1, n_tot)
    fl = _estimate_flops_kt(model, seq_len=81, num_steps=T, num_worlds=K, device=device)
    return {
        "K": int(K),
        "T": int(T),
        "loss": float(tot_loss / max(1, tot_tok)),
        "token_acc": float(tok_hits / max(1, tot_tok)),
        "exact_match": float(ex_hits / max(1, n_tot)),
        "valid_27unit_rate": float(valid_hits / max(1, n_tot)),
        "n_examples": int(n_tot),
        "flops_per_ex": float(fl),
        "ms_per_ex": float(ms_ex),
        "rating_strata": {
            k: {"exact_match": float(v[0] / max(1, v[1])), "n": int(v[1])} for k, v in strata.items()
        },
    }


@torch.no_grad()
def evaluate_sudoku_adaptive_halt_dist(
    model: HyperDeltaV23,
    dataset: BenchmarkDataset,
    device: torch.device,
    eval_K: Sequence[int],
    dT: int = 16,
    T_max: int = 256,
    halt_prob: float = 0.98,
    batch_size: int = 64,
    rank: int = 0,
    world_size: int = 1,
) -> List[Dict[str, Any]]:
    """Multi-GPU sharded pure unsupervised adaptive-halt evaluation (2.0x speedup, exact weighted merge)."""
    if world_size <= 1:
        return evaluate_sudoku_adaptive_halt(
            model,
            dataset,
            device,
            eval_K=list(eval_K),
            dT=dT,
            T_max=T_max,
            halt_prob=halt_prob,
            batch_size=batch_size,
        )

    sub_ds = BenchmarkDataset(dataset.records[rank::world_size], dataset.split_name, dataset.task_spec)
    with contextlib.redirect_stdout(io.StringIO()):
        local_res = evaluate_sudoku_adaptive_halt(
            model,
            sub_ds,
            device,
            eval_K=list(eval_K),
            dT=dT,
            T_max=T_max,
            halt_prob=halt_prob,
            batch_size=batch_size,
        )

    gathered: List[Optional[List[Dict[str, Any]]]] = [None] * world_size
    dist.all_gather_object(gathered, local_res)

    merged_list: List[Dict[str, Any]] = []
    for j in range(len(eval_K)):
        shards = [g[j] for g in gathered if g is not None]
        n_tot = sum(int(s["n_examples"]) for s in shards)
        ex_hits = sum(int(round(float(s["exact_match"]) * int(s["n_examples"]))) for s in shards)
        val_hits = sum(int(round(float(s["valid_27unit_rate"]) * int(s["n_examples"]))) for s in shards)
        avg_T = sum(float(s["avg_T"]) * int(s["n_examples"]) for s in shards) / max(1, n_tot)
        avg_fl = sum(float(s["avg_flops_per_ex"]) * int(s["n_examples"]) for s in shards) / max(1, n_tot)
        wall_ms = max(float(s["ms_per_ex"]) * int(s["n_examples"]) for s in shards)
        ms_ex = wall_ms / max(1, n_tot)
        med_T = float(np.median([float(s["median_T"]) for s in shards]))
        p90_T = float(np.max([float(s["p90_T"]) for s in shards]))
        strata_merged: Dict[str, Dict[str, Any]] = {}
        for bk in ("r0", "r1_19", "r20p"):
            bn = sum(int(s["rating_strata"][bk]["n"]) for s in shards)
            bh = sum(
                int(round(float(s["rating_strata"][bk]["exact_match"]) * int(s["rating_strata"][bk]["n"])))
                for s in shards
            )
            bt = sum(float(s["rating_strata"][bk]["avg_T"]) * int(s["rating_strata"][bk]["n"]) for s in shards)
            strata_merged[bk] = {
                "exact_match": float(bh / max(1, bn)),
                "avg_T": round(float(bt / max(1, bn)), 2),
                "n": int(bn),
            }
        entry = {
            "K": int(shards[0]["K"]),
            "T_max": int(shards[0]["T_max"]),
            "dT": int(shards[0]["dT"]),
            "halt_prob": float(shards[0]["halt_prob"]),
            "exact_match": float(ex_hits / max(1, n_tot)),
            "valid_27unit_rate": float(val_hits / max(1, n_tot)),
            "n_examples": int(n_tot),
            "avg_T": round(avg_T, 2),
            "median_T": round(med_T, 1),
            "p90_T": round(p90_T, 1),
            "avg_flops_per_ex": float(avg_fl),
            "ms_per_ex": float(ms_ex),
            "rating_strata": strata_merged,
        }
        merged_list.append(entry)
        if rank == 0:
            r0s, r1s, r20s = strata_merged["r0"], strata_merged["r1_19"], strata_merged["r20p"]
            print(
                f"  [ADAPTIVE HALT K={entry['K']:2d} Tmax={entry['T_max']} dT={entry['dT']} p>={entry['halt_prob']}] "
                f"EM={entry['exact_match']*100:6.2f}% | valid27={entry['valid_27unit_rate']*100:6.2f}% | "
                f"avg_T={entry['avg_T']:5.1f} "
                f"(r0={r0s['avg_T']:.1f} [{r0s['exact_match']*100:.1f}%], "
                f"r1-19={r1s['avg_T']:.1f} [{r1s['exact_match']*100:.1f}%], "
                f"r20+={r20s['avg_T']:.1f} [{r20s['exact_match']*100:.1f}%]) | "
                f"{entry['avg_flops_per_ex']/1e9:6.1f} GF | {entry['ms_per_ex']:6.2f} ms/ex",
                flush=True,
            )
    return merged_list


def _aug_worker_init_fn(worker_id: int) -> None:
    """Ensure every DataLoader worker has an independent RNG stream for Sudoku symmetry augmentation."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_rng"):
        info.dataset._rng = np.random.default_rng((int(info.seed) + 100003 * (worker_id + 1)) % (2**32 - 1))


def distill_round(
    model: HyperDeltaV23,
    train_records: List[ExampleRecord],
    id_val_ds: BenchmarkDataset,
    task_spec: TaskSpec,
    device: torch.device,
    round_idx: int,
    max_steps: int,
    batch_size: int,
    lr: float,
    min_lr_ratio: float,
    warmup_steps: int,
    weight_decay: float,
    ema_decay: float,
    deep_sup_cycles: int,
    cycle_steps: int,
    eval_every: int,
    max_vram_mb: float,
    seed: int,
    best_ckpt_path: Path,
    progress_jsonl: Path,
    eval_bs: int = 64,
    num_workers: int = 0,
    rank: int = 0,
    world_size: int = 1,
) -> Dict[str, Any]:
    """Step C: Fast-weight distillation on `original_1k + verified_selfplay` with strict `id_val` selection.

    Supports both single-GPU and multi-GPU `DistributedDataParallel` (`eff_bs = batch_size * world_size`).
    """
    is_main = rank == 0
    seed_everything(seed + 1000 * round_idx + 17 * rank)
    is_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if is_cuda else torch.float32

    if is_main:
        progress_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if progress_jsonl.exists():
            progress_jsonl.unlink()

    train_ds = AugmentedGridDataset(
        train_records,
        "train",
        task_spec,
        augment_kind="sudoku9",
        aug_seed=seed + 1000 * round_idx + 17 * rank,
    )
    sampler: Optional[DistributedSampler] = None
    if world_size > 1:
        sampler = DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed + 1000 * round_idx,
            drop_last=len(train_ds) >= batch_size * world_size,
        )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=len(train_ds) >= batch_size * max(1, world_size),
        num_workers=int(num_workers),
        pin_memory=is_cuda,
        persistent_workers=bool(num_workers > 0),
        worker_init_fn=_aug_worker_init_fn if num_workers > 0 else None,
        collate_fn=make_collate_fn(task_spec.pad_token_id),
    )

    raw_model = model
    ddp_model: nn.Module = raw_model
    if world_size > 1:
        if is_cuda:
            ddp_model = DDP(
                raw_model,
                device_ids=[device.index],
                output_device=device.index,
                find_unused_parameters=True,
            )
        else:
            ddp_model = DDP(raw_model, find_unused_parameters=True)

    ema = ModelEMA(raw_model, decay=ema_decay) if ema_decay > 0.0 else None
    opt = _build_adamw(raw_model, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    # Step-0 id_val anchor (guarantees monotonic id_val non-regression!)
    init_val = evaluate_fast_fixed(
        raw_model,
        id_val_ds,
        device,
        K=2,
        T=deep_sup_cycles * cycle_steps,
        batch_size=eval_bs,
        rank=rank,
        world_size=world_size,
    )
    best_val_em = float(init_val["exact_match"])
    best_val_loss = float(init_val["loss"])
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    if is_main:
        print(
            f"  [DISTILL R{round_idx}] Step-0 id_val anchor: EM={best_val_em*100:.2f}% | "
            f"loss={best_val_loss:.4f} | pool={len(train_records):,} verified puzzles "
            f"| eff_bs={batch_size * world_size} ({world_size}x{batch_size})",
            flush=True,
        )

    def _save_best(step_i: int) -> None:
        if not is_main:
            return
        best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "round": int(round_idx),
            "step": int(step_i),
            "best_val_em": float(best_val_em),
            "best_val_loss": float(best_val_loss),
            "verified_pool_size": len(train_records),
            "ema_decay": float(ema_decay),
            "world_size": int(world_size),
            "eff_batch_size": int(batch_size * world_size),
            "model_config": asdict(raw_model.config),
            "model_state_dict": best_state,
        }
        tmp = best_ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(best_ckpt_path)

    _save_best(0)

    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    it = iter(loader)

    def _next_batch():
        nonlocal it, epoch
        try:
            return next(it)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            it = iter(loader)
            return next(it)

    if is_cuda:
        reset_peak_vram()
    t_start = time.perf_counter()
    t_win = t_start
    win_steps = 0
    cur_step = 0
    diverged = False
    vram_checked = False
    ddp_model.train()

    while cur_step < max_steps:
        batch = _next_batch()
        inp = batch["input_ids"].to(device, non_blocking=True)
        lbl = batch["labels"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)

        carry = None
        for cyc in range(deep_sup_cycles):
            if cur_step >= max_steps:
                break
            cur_step += 1
            win_steps += 1
            # Cosine LR schedule from lr -> lr * min_lr_ratio
            if cur_step <= warmup_steps and warmup_steps > 0:
                cur_lr = lr * (cur_step / float(warmup_steps))
            else:
                prog = min(1.0, (cur_step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
                cur_lr = lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=is_cuda):
                out = ddp_model(
                    inp,
                    num_steps=cycle_steps,
                    attention_mask=mask,
                    carry_state=carry,
                    return_carry_state=True,
                    step_offset=cyc * cycle_steps,
                )
                loss_c = F.cross_entropy(
                    out.logits.reshape(-1, out.logits.size(-1)),
                    lbl.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
            lv = float(loss_c.detach().item())
            bad_local = int(not math.isfinite(lv))
            if world_size > 1:
                bad_t = torch.tensor([bad_local], dtype=torch.int32, device=device)
                dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
                bad_local = int(bad_t.item())
            if bad_local:
                diverged = True
                break
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(raw_model)
            carry = out.metrics["carry_state"]

            if not vram_checked and is_cuda and cur_step >= 8:
                assert_vram_budget(max_allocated_mb=max_vram_mb, max_reserved_mb=max_vram_mb + 2048.0)
                vram_checked = True

            if cur_step % eval_every == 0 or cur_step == max_steps:
                if ema is not None:
                    with ema.apply_shadow(raw_model):
                        vm = evaluate_fast_fixed(
                            raw_model,
                            id_val_ds,
                            device,
                            K=2,
                            T=deep_sup_cycles * cycle_steps,
                            batch_size=eval_bs,
                            rank=rank,
                            world_size=world_size,
                        )
                else:
                    vm = evaluate_fast_fixed(
                        raw_model,
                        id_val_ds,
                        device,
                        K=2,
                        T=deep_sup_cycles * cycle_steps,
                        batch_size=eval_bs,
                        rank=rank,
                        world_size=world_size,
                    )
                ddp_model.train()

                # Strictly id_val selection (EM primary, -loss tiebreak)
                improved = (vm["exact_match"] > best_val_em) or (
                    vm["exact_match"] == best_val_em and vm["loss"] < best_val_loss
                )
                if improved:
                    best_val_em = float(vm["exact_match"])
                    best_val_loss = float(vm["loss"])
                    best_step = cur_step
                    if is_main:
                        if ema is not None:
                            best_state = {
                                k: v.detach().cpu().to(raw_model.state_dict()[k].dtype).clone()
                                for k, v in ema.shadow.items()
                            }
                        else:
                            best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                        _save_best(cur_step)

                dt_w = max(1e-6, time.perf_counter() - t_win)
                sps = win_steps / dt_w
                t_win = time.perf_counter()
                win_steps = 0
                vram_mb = get_peak_vram_mb()["allocated_mb"] if is_cuda else 0.0
                if is_main:
                    row = {
                        "round": int(round_idx),
                        "step": int(cur_step),
                        "lr": cur_lr,
                        "train_loss": lv,
                        "id_val_em": vm["exact_match"],
                        "id_val_loss": vm["loss"],
                        "id_val_tok": vm["token_acc"],
                        "best_id_val_em": best_val_em,
                        "vram_mb": round(vram_mb, 1),
                        "steps_per_sec": round(sps, 2),
                        "world_size": int(world_size),
                    }
                    with open(progress_jsonl, "a", encoding="utf-8") as pf:
                        pf.write(json.dumps(row) + "\n")
                    print(
                        f"  [DISTILL R{round_idx}] step={cur_step:5d}/{max_steps} lr={cur_lr:.2e} "
                        f"tr_loss={lv:.4f} val_loss={vm['loss']:.4f} val_em={vm['exact_match']*100:5.2f}% "
                        f"best={best_val_em*100:5.2f}%@{best_step} ({sps:.2f} st/s, {vram_mb:.0f}MB)"
                        f"{' *BEST*' if improved else ''}",
                        flush=True,
                    )
        if diverged:
            if is_main:
                print(f"  [DISTILL R{round_idx}] DIVERGED at step={cur_step}!", flush=True)
            break

    # Load strictly id_val-best EMA state back into raw_model on rank 0 & broadcast identically to all ranks!
    if is_main:
        raw_model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    if world_size > 1:
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)
        for b in raw_model.buffers():
            dist.broadcast(b.data, src=0)
        dist.barrier()
    raw_model.eval()
    vram_peak = get_peak_vram_mb()["allocated_mb"] if is_cuda else 0.0
    return {
        "steps_completed": int(cur_step),
        "best_step": int(best_step),
        "init_id_val_em": float(init_val["exact_match"]),
        "best_id_val_em": float(best_val_em),
        "best_id_val_loss": float(best_val_loss),
        "diverged": bool(diverged),
        "train_wall_sec": round(time.perf_counter() - t_start, 1),
        "peak_vram_mb": round(vram_peak, 1),
        "world_size": int(world_size),
        "eff_batch_size": int(batch_size * world_size),
        "best_ckpt": _rel_str(best_ckpt_path),
    }


def _load_v23_checkpoint(
    ckpt_path: Path, device: torch.device, grad_ckpt: bool = False
) -> Tuple[HyperDeltaV23, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_raw = ck.get("model_config") or ck.get("config")
    cfg = cfg_raw if isinstance(cfg_raw, ModelConfig) else ModelConfig(**cfg_raw)
    if cfg.extra is None:
        cfg.extra = {}
    cfg.extra["gradient_checkpointing"] = bool(grad_ckpt)
    model = HyperDeltaV23(cfg).to(device)
    sd = ck.get("model_state_dict") or ck.get("state_dict") or ck["model"]
    model.load_state_dict(sd, strict=True)
    return model, ck


def _load_verified_selfplay_records(
    pool_files: Sequence[Path],
    eval_canon_sol_hashes: Set[str],
    seen_train_canon_sols: Set[str],
) -> Tuple[List[ExampleRecord], Dict[str, Any], int]:
    """Load and re-verify prior round verified self-play JSON files for clean `--resume-round`."""
    recs: List[ExampleRecord] = []
    last_sp_stats: Dict[str, Any] = {}
    total_queried = 0
    for p in pool_files:
        data = json.loads(p.read_text(encoding="utf-8"))
        total_queried += int(data.get("n_queried", 0))
        last_sp_stats = data
        for row in data.get("verified_rows", []):
            puz_d = _puzzle_str_to_digits(row["question"])
            sol_d = [int(ch) for ch in row["verified_pred"]]
            assert verify_sudoku9_solution(puz_d, sol_d), f"Invalid resumed self-play row in {p.name}!"
            canon_sol = canonical_digit_relabel9(sol_d)
            can_h = sha256_str("sx:canon_sol:" + "".join(map(str, canon_sol)))
            assert can_h not in eval_canon_sol_hashes, f"Eval-isomorphic row in {p.name}!"
            if can_h in seen_train_canon_sols:
                continue
            seen_train_canon_sols.add(can_h)
            clues = sum(1 for d in puz_d if d != 0)
            rt = int(row.get("rating", 0))
            recs.append(
                ExampleRecord(
                    input_ids=_digits_to_input_ids(puz_d),
                    labels=_digits_to_labels(sol_d),
                    example_hash=row["example_hash"],
                    canonical_hash=can_h,
                    difficulty=float(rt),
                    meta={
                        "source": f"selfplay:{row.get('sol_source', 'ensemble')}",
                        "rating": rt,
                        "clues": clues,
                        "blanks": 81 - clues,
                        "grid_size": 9,
                        "halt_T": int(row.get("halt_T", 0)),
                    },
                )
            )
    return recs, last_sp_stats, total_queried


def _rel_str(p: Path) -> str:
    try:
        return str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def _append_summary(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_distributed(force_cpu: bool = False) -> Tuple[int, int, int, torch.device, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        use_cuda = (not force_cpu) and torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=90))
        return rank, local_rank, world_size, device, True

    use_cuda = (not force_cpu) and torch.cuda.is_available()
    device = torch.device(f"cuda:{torch.cuda.current_device()}" if use_cuda else "cpu")
    return 0, 0, 1, device, False


def _cleanup_distributed(is_dist: bool) -> None:
    if is_dist and dist.is_initialized():
        try:
            dist.barrier()
        except Exception:
            pass
        dist.destroy_process_group()


def _mp_worker_entry(local_rank: int, world_size: int, port: int, raw_argv: List[str]) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    _main_impl(raw_argv)


def main() -> None:
    _main_impl(sys.argv[1:])


def _main_impl(raw_argv: List[str]) -> None:
    parser = argparse.ArgumentParser(description="Latent AlphaZero Bounded RSI on 7.2M Sudoku-Extreme")
    parser.add_argument("--anchor-ckpt", type=str, default=DEFAULT_ANCHOR_CKPT)
    parser.add_argument("--rsi-dir", type=str, default=DEFAULT_RSI_DIR)
    parser.add_argument("--summary-jsonl", type=str, default=DEFAULT_SUMMARY_JSONL)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--puzzles-per-round", type=int, default=4000)
    parser.add_argument("--pool-size", type=int, default=15000)
    parser.add_argument("--pool-path", type=str, default="", help="Optional explicit unlabeled pool JSON path")
    parser.add_argument("--build-pool-only", action="store_true", help="Build & audit unlabeled pool on CPU and exit")
    parser.add_argument("--force-rebuild-pool", action="store_true")
    parser.add_argument("--steps-per-round", "--distill-steps", dest="steps_per_round", type=int, default=6000)
    parser.add_argument("--batch-size", "--distill-bs", dest="batch_size", type=int, default=64)
    parser.add_argument("--eval-bs", type=int, default=64)
    parser.add_argument("--lr", "--distill-lr", dest="lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.067)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--deep-sup-cycles", type=int, default=8)
    parser.add_argument("--cycle-steps", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--search-K", type=int, default=16)
    parser.add_argument("--search-Tmax", type=int, default=256)
    parser.add_argument("--search-dT", type=int, default=16)
    parser.add_argument("--halt-prob", type=float, default=0.98)
    parser.add_argument("--eval-K", type=str, default="2,4,8,16")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--multi-gpu", action="store_true", help="Auto-spawn multi-GPU DDP across all visible GPUs")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (default)")
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing")
    parser.add_argument(
        "--max-vram-mb",
        type=float,
        default=0.0,
        help="VRAM budget in MB (0 = auto: 10000 MB on <=18GB GPUs, 85%% VRAM on >=24GB GPUs)",
    )
    parser.add_argument("--resume-round", type=int, default=1, help="Start/resume from round >= 2")
    parser.add_argument("--resume-ckpt", type=str, default="", help="Checkpoint from round (resume_round - 1)")
    parser.add_argument(
        "--resume-pool",
        type=str,
        default="",
        help="Comma-separated prior round*_verified_selfplay.json file(s) to restore cumulative verified pool",
    )
    parser.add_argument(
        "--resume-pool-offset",
        type=int,
        default=-1,
        help="Unlabeled pool start index for resume_round (-1 = auto from sum of prior n_queried, e.g. 4000)",
    )
    parser.add_argument(
        "--eval-resume-first",
        action="store_true",
        help="Run Step D held-out N=2,000 eval on --resume-ckpt and log round_(resume_round-1) before continuing",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-gpu-lock", action="store_true")
    parser.add_argument("--no-world-fallback", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU anti-leakage + pipeline smoke test")
    args = parser.parse_args(raw_argv)

    # Auto-spawn multi-GPU workers if `--multi-gpu` was passed outside `torchrun`
    if args.multi_gpu and int(os.environ.get("WORLD_SIZE", "1")) <= 1 and not args.build_pool_only:
        n_procs = 2 if args.dry_run else torch.cuda.device_count()
        if n_procs >= 2:
            port = _find_free_port()
            print(f"[MULTI-GPU] Spawning {n_procs} workers on 127.0.0.1:{port}...", flush=True)
            mp.spawn(_mp_worker_entry, nprocs=n_procs, args=(n_procs, port, raw_argv), join=True)
            return

    rank, local_rank, world_size, device, is_dist = _init_distributed(force_cpu=bool(args.dry_run or args.build_pool_only))
    is_main = rank == 0

    try:
        grad_ckpt = bool(args.grad_ckpt and not args.no_grad_ckpt)

        rsi_dir = Path(args.rsi_dir)
        if not rsi_dir.is_absolute():
            rsi_dir = PROJECT_ROOT / rsi_dir
        summary_jsonl = Path(args.summary_jsonl)
        if not summary_jsonl.is_absolute():
            summary_jsonl = PROJECT_ROOT / summary_jsonl
        _assert_isolated(rsi_dir)
        _assert_isolated(summary_jsonl)

        anchor_ckpt = Path(args.anchor_ckpt)
        if not anchor_ckpt.is_absolute():
            anchor_ckpt = PROJECT_ROOT / anchor_ckpt
        if args.resume_round <= 1 and not args.build_pool_only and not anchor_ckpt.exists():
            raise FileNotFoundError(f"Anchor checkpoint not found: {anchor_ckpt}")

        eval_K = [int(x.strip()) for x in args.eval_K.split(",") if x.strip()]
        explicit_pool_path: Optional[Path] = None
        if args.pool_path:
            explicit_pool_path = Path(args.pool_path)
            if not explicit_pool_path.is_absolute():
                explicit_pool_path = PROJECT_ROOT / explicit_pool_path

        # 1. Load canonical N=2,000 splits & official N=10,000 split & ZERO-LABEL unlabeled pool!
        if is_main:
            print("=" * 80)
            print(
                f"TRACK 2: LATENT ALPHAZERO BOUNDED RSI (7.20M HyperDelta-RT v2.3, Sudoku-Extreme, "
                f"pool={args.pool_size:,}, world_size={world_size})"
            )
            print("=" * 80, flush=True)
        # Rank 0 builds/caches data first if needed, then barrier so other ranks read cleanly from disk!
        if not is_main and is_dist:
            dist.barrier()
        splits_2k = build_sudoku_extreme_splits(
            seed=args.seed, n_train=1000, n_val=500, n_test=2000, augment=False, download_full_csv=False, use_cache=True
        )
        h2k = _ds_hash(splits_2k.ood_tests["public_test"])
        assert h2k.startswith("1587f058e1df"), f"Unexpected canonical N=2k hash: {h2k}"

        ds_10k, h10k = _load_or_build_official_10k_dataset(splits_2k.task_spec, seed=args.seed)
        unlabeled_pool, pool_audit, eval_canon_sol_hashes = build_or_load_unlabeled_pool_15k(
            splits_2k,
            ds_10k,
            n_pool=args.pool_size,
            seed=args.seed,
            force_rebuild=(args.force_rebuild_pool and is_main),
            pool_path=explicit_pool_path,
        )
        if is_main and is_dist:
            dist.barrier()

        if args.build_pool_only:
            if is_main:
                print(f"[BUILD-POOL-ONLY] Done! Audit: {json.dumps(pool_audit, indent=2)}", flush=True)
            return

        if args.dry_run:
            if is_main:
                print(
                    f"\n[DRY-RUN] CPU Pipeline & Anti-Leakage Verification (world_size={world_size}, zero writes to results/)...",
                    flush=True,
                )
            load_p = Path(args.resume_ckpt) if args.resume_ckpt else anchor_ckpt
            if not load_p.is_absolute():
                load_p = PROJECT_ROOT / load_p
            model, ck = _load_v23_checkpoint(load_p, device, grad_ckpt=grad_ckpt)
            if is_main:
                print(
                    f"  Loaded ckpt ({load_p.name}): step={ck.get('step')}, "
                    f"val={ck.get('best_val_score', ck.get('best_val_em'))}"
                )
            seen_tr_can = {r.canonical_hash for r in splits_2k.train.records}
            base_off = 0
            if args.resume_round >= 2 and args.resume_pool:
                pfiles = [
                    (PROJECT_ROOT / x.strip() if not Path(x.strip()).is_absolute() else Path(x.strip()))
                    for x in args.resume_pool.split(",")
                    if x.strip()
                ]
                res_recs, _, tot_q = _load_verified_selfplay_records(pfiles, eval_canon_sol_hashes, seen_tr_can)
                base_off = args.resume_pool_offset if args.resume_pool_offset >= 0 else tot_q
                if is_main:
                    print(f"  [DRY-RUN RESUME] Loaded +{len(res_recs):,} verified recs (offset={base_off:,})")
            mini_unlab = unlabeled_pool[base_off : base_off + 4]
            sp_recs, sp_stats = run_self_play_generation_dist(
                model,
                mini_unlab,
                eval_canon_sol_hashes,
                seen_tr_can,
                device=device,
                rank=rank,
                world_size=world_size,
                search_K=2,
                search_T_max=32,
                search_dT=16,
                batch_size=2,
                allow_world_fallback=not args.no_world_fallback,
            )
            if is_main:
                print(f"  [DRY-RUN] Self-play 4 unlabeled -> ens={sp_stats['ensemble_solved']}, verified={len(sp_recs)}")
            mini_val = BenchmarkDataset(splits_2k.id_val.records[:4], "id_val", splits_2k.task_spec)
            fast_m = evaluate_fast_fixed(
                model, mini_val, device, K=2, T=8, batch_size=2, rank=rank, world_size=world_size
            )
            ah_m = evaluate_sudoku_adaptive_halt_dist(
                model, mini_val, device, eval_K=[2], dT=16, T_max=32, batch_size=2, rank=rank, world_size=world_size
            )
            if is_main:
                print(
                    f"  [DRY-RUN] Fast eval EM={fast_m['exact_match']*100:.1f}%, "
                    f"Adaptive eval EM={ah_m[0]['exact_match']*100:.1f}%"
                )
            tmp_dir = Path(os.environ.get("TEMP", "/tmp")) / "rsi_dry_run_check"
            if is_main:
                tmp_dir.mkdir(parents=True, exist_ok=True)
            if is_dist:
                dist.barrier()
            dist_stats = distill_round(
                model,
                list(splits_2k.train.records[:8]) + sp_recs,
                mini_val,
                splits_2k.task_spec,
                device=device,
                round_idx=args.resume_round,
                max_steps=2,
                batch_size=2,
                lr=args.lr,
                min_lr_ratio=args.min_lr_ratio,
                warmup_steps=1,
                weight_decay=args.weight_decay,
                ema_decay=args.ema,
                deep_sup_cycles=2,
                cycle_steps=2,
                eval_every=2,
                max_vram_mb=10000.0,
                seed=args.seed,
                best_ckpt_path=tmp_dir / "dry_best.pt",
                progress_jsonl=tmp_dir / "dry_prog.jsonl",
                eval_bs=2,
                num_workers=0,
                rank=rank,
                world_size=world_size,
            )
            if is_main:
                print(
                    f"  [DRY-RUN PASS] Distill 2 steps OK (world_size={world_size}, "
                    f"eff_bs={dist_stats['eff_batch_size']}): {dist_stats['steps_completed']} steps, 0 overlap certified!"
                )
            return

        # Live GPU run (RTX 4080, 2x RTX 3090, or Blackwell 96 GB)
        max_vram_mb = float(args.max_vram_mb)
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            total_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0 * 1024.0)
            if max_vram_mb <= 0.0:
                max_vram_mb = 10000.0 if total_mb <= 18500.0 else round(0.85 * total_mb, 0)
            if is_main:
                print(
                    f"[GPU] {world_size}x {torch.cuda.get_device_name(device)} ({total_mb:.0f} MB/GPU) | "
                    f"VRAM budget <= {max_vram_mb:.0f} MB/GPU | grad_ckpt={grad_ckpt} | workers={args.num_workers}",
                    flush=True,
                )

        if is_main:
            rsi_dir.mkdir(parents=True, exist_ok=True)
            # Preserve existing summary JSONL when resuming from round >= 2; backup on fresh round-1 run
            if args.resume_round <= 1 and summary_jsonl.exists():
                bak = summary_jsonl.with_suffix(".jsonl.bak")
                summary_jsonl.replace(bak)
            (rsi_dir / "pool_audit.json").write_text(json.dumps(pool_audit, indent=2), encoding="utf-8")
        if is_dist:
            dist.barrier()

        def _run_all() -> None:
            pub_2k = splits_2k.ood_tests["public_test"]
            cum_train_records: List[ExampleRecord] = list(splits_2k.train.records)
            seen_train_canon_sols: Set[str] = {r.canonical_hash for r in cum_train_records}

            base_pool_offset = 0
            if args.resume_round <= 1:
                model, ck = _load_v23_checkpoint(anchor_ckpt, device, grad_ckpt=grad_ckpt)
                if is_main:
                    print(
                        f"[ROUND 0] Loaded anchor {anchor_ckpt.name} (step={ck.get('step')}, val={ck.get('best_val_score')})",
                        flush=True,
                    )

                # Round 0 Baseline Evaluation on canonical N=2,000 (`1587f058e1df`)
                r0_val = evaluate_fast_fixed(
                    model,
                    splits_2k.id_val,
                    device,
                    K=2,
                    T=args.deep_sup_cycles * args.cycle_steps,
                    batch_size=args.eval_bs,
                    rank=rank,
                    world_size=world_size,
                )
                r0_fast = evaluate_fast_fixed(
                    model, pub_2k, device, K=2, T=32, batch_size=args.eval_bs, rank=rank, world_size=world_size
                )
                r0_ah = evaluate_sudoku_adaptive_halt_dist(
                    model,
                    pub_2k,
                    device,
                    eval_K=eval_K,
                    dT=args.search_dT,
                    T_max=args.search_Tmax,
                    halt_prob=args.halt_prob,
                    batch_size=args.eval_bs,
                    rank=rank,
                    world_size=world_size,
                )
                r0_k16 = max(r0_ah, key=lambda x: x["K"])
                if is_main:
                    print(
                        f"[ROUND 0 ANCHOR] id_val(K2,T32)={r0_val['exact_match']*100:.2f}% | "
                        f"N=2k Fast(K2,T32)={r0_fast['exact_match']*100:.2f}% | "
                        f"N=2k Deep(K16,Tmax256)={r0_k16['exact_match']*100:.2f}% (avg_T={r0_k16['avg_T']})",
                        flush=True,
                    )
                    r0_rec: Dict[str, Any] = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "round": 0,
                        "stage": "round_0_anchor",
                        "anchor_ckpt": _rel_str(anchor_ckpt),
                        "verified_pool_size": len(splits_2k.train.records),
                        "unlabeled_queried": 0,
                        "unlabeled_solved": 0,
                        "id_val_em": r0_val["exact_match"],
                        "fast_k2_t32_em": r0_fast["exact_match"],
                        "deep_k16_em": r0_k16["exact_match"],
                        "deep_avg_T": r0_k16["avg_T"],
                        "eval_10k_em": 0.7498,  # Audited Round-0 official N=10,000 anchor (`#602`)
                        "gap_vs_trm_pp": round(74.98 - TRM_TARGET_PCT, 2),
                        "eval_2k": {
                            "split_hash": h2k,
                            "fast_k2_t32": r0_fast,
                            "adaptive_halt": r0_ah,
                            "adaptive_k16": r0_k16,
                        },
                        "pool_audit": pool_audit,
                    }
                    _append_summary(summary_jsonl, r0_rec)

                best_overall_val_em = float(r0_val["exact_match"])
                best_overall_round = 0
                best_overall_ckpt = anchor_ckpt
            else:
                if not args.resume_ckpt:
                    raise ValueError("--resume-ckpt is required when --resume-round >= 2")
                res_ckpt = Path(args.resume_ckpt)
                if not res_ckpt.is_absolute():
                    res_ckpt = PROJECT_ROOT / res_ckpt
                if not res_ckpt.exists():
                    raise FileNotFoundError(f"Resume checkpoint not found: {res_ckpt}")

                model, ck = _load_v23_checkpoint(res_ckpt, device, grad_ckpt=grad_ckpt)
                prev_round = args.resume_round - 1
                if is_main:
                    print(
                        f"[RESUME -> ROUND {args.resume_round}] Loaded {res_ckpt.name} "
                        f"(round={ck.get('round', prev_round)}, step={ck.get('step')}, best_val_em={ck.get('best_val_em')})",
                        flush=True,
                    )

                last_sp_stats: Dict[str, Any] = {}
                if args.resume_pool:
                    pool_files = [
                        (PROJECT_ROOT / x.strip() if not Path(x.strip()).is_absolute() else Path(x.strip()))
                        for x in args.resume_pool.split(",")
                        if x.strip()
                    ]
                    res_recs, last_sp_stats, tot_queried = _load_verified_selfplay_records(
                        pool_files, eval_canon_sol_hashes, seen_train_canon_sols
                    )
                    cum_train_records.extend(res_recs)
                    base_pool_offset = args.resume_pool_offset if args.resume_pool_offset >= 0 else tot_queried
                    if is_main:
                        print(
                            f"[RESUME] Restored +{len(res_recs):,} verified self-play puzzles from "
                            f"{[p.name for p in pool_files]} -> cumulative pool={len(cum_train_records):,} "
                            f"(next pool offset={base_pool_offset:,})",
                            flush=True,
                        )
                else:
                    base_pool_offset = args.resume_pool_offset if args.resume_pool_offset >= 0 else 0

                # Measure exact id_val on resumed checkpoint
                res_val = evaluate_fast_fixed(
                    model,
                    splits_2k.id_val,
                    device,
                    K=2,
                    T=args.deep_sup_cycles * args.cycle_steps,
                    batch_size=args.eval_bs,
                    rank=rank,
                    world_size=world_size,
                )
                best_overall_val_em = float(res_val["exact_match"])
                best_overall_round = prev_round
                best_overall_ckpt = res_ckpt

                # Optionally evaluate resumed checkpoint on canonical N=2,000 and log round_(resume_round-1)
                if args.eval_resume_first:
                    existing_stages: Set[str] = set()
                    if summary_jsonl.exists():
                        for line in summary_jsonl.read_text(encoding="utf-8").splitlines():
                            if line.strip():
                                try:
                                    existing_stages.add(str(json.loads(line).get("stage", "")))
                                except json.JSONDecodeError:
                                    pass
                    if is_main:
                        print("\n" + "-" * 80)
                        print(
                            f"[ROUND {prev_round} STEP D (RESUMED EVAL)] Pure Unsupervised Held-Out Eval on "
                            f"Canonical N=2,000 (`1587f058e1df`)"
                        )
                        print("-" * 80, flush=True)
                    clear_cuda_cache()
                    rp_fast = evaluate_fast_fixed(
                        model, pub_2k, device, K=2, T=32, batch_size=args.eval_bs, rank=rank, world_size=world_size
                    )
                    rp_ah = evaluate_sudoku_adaptive_halt_dist(
                        model,
                        pub_2k,
                        device,
                        eval_K=eval_K,
                        dT=args.search_dT,
                        T_max=args.search_Tmax,
                        halt_prob=args.halt_prob,
                        batch_size=args.eval_bs,
                        rank=rank,
                        world_size=world_size,
                    )
                    rp_k16 = max(rp_ah, key=lambda x: x["K"])
                    if is_main:
                        print(
                            f"[ROUND {prev_round} COMPLETE] id_val={res_val['exact_match']*100:.2f}% | "
                            f"N=2k Fast(K2,T32)={rp_fast['exact_match']*100:.2f}% | "
                            f"N=2k Deep(K16)={rp_k16['exact_match']*100:.2f}% (avg_T={rp_k16['avg_T']}) | "
                            f"gap vs TRM(87.4%)={rp_k16['exact_match']*100 - TRM_TARGET_PCT:+.2f} pp",
                            flush=True,
                        )
                        if f"round_{prev_round}" not in existing_stages:
                            sp_summary = {k: v for k, v in last_sp_stats.items() if k != "verified_rows"}
                            n_q = int(last_sp_stats.get("n_queried", 0))
                            n_v = int(
                                last_sp_stats.get(
                                    "n_verified_added", len(cum_train_records) - len(splits_2k.train.records)
                                )
                            )
                            rp_rec: Dict[str, Any] = {
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                "round": int(prev_round),
                                "stage": f"round_{prev_round}",
                                "unlabeled_queried": n_q,
                                "unlabeled_solved": n_v,
                                "ensemble_solved": int(last_sp_stats.get("ensemble_solved", n_v)),
                                "world_bonus_solved": int(last_sp_stats.get("world_bonus_solved", 0)),
                                "solve_rate_pct": round(float(last_sp_stats.get("total_solve_rate", 0.0)) * 100.0, 2),
                                "verified_pool_size": int(len(cum_train_records)),
                                "id_val_em": float(res_val["exact_match"]),
                                "fast_k2_t32_em": rp_fast["exact_match"],
                                "deep_k16_em": rp_k16["exact_match"],
                                "deep_avg_T": rp_k16["avg_T"],
                                "gap_vs_trm_pp": round(rp_k16["exact_match"] * 100.0 - TRM_TARGET_PCT, 2),
                                "self_play": sp_summary,
                                "distillation": {
                                    "best_step": int(ck.get("step", 0)),
                                    "best_id_val_em": float(ck.get("best_val_em", res_val["exact_match"])),
                                    "best_id_val_loss": float(ck.get("best_val_loss", res_val["loss"])),
                                    "best_ckpt": _rel_str(res_ckpt),
                                },
                                "eval_2k": {
                                    "split_hash": h2k,
                                    "fast_k2_t32": rp_fast,
                                    "adaptive_halt": rp_ah,
                                    "adaptive_k16": rp_k16,
                                },
                            }
                            _append_summary(summary_jsonl, rp_rec)

            start_round = max(1, int(args.resume_round))
            for r in range(start_round, args.rounds + 1):
                sl_start = base_pool_offset + (r - start_round) * args.puzzles_per_round
                sl_end = sl_start + args.puzzles_per_round
                if sl_end > len(unlabeled_pool):
                    raise RuntimeError(
                        f"Round {r} slice [{sl_start}:{sl_end}] exceeds unlabeled pool size {len(unlabeled_pool)}! "
                        f"Pass --pool-size >= {sl_end}."
                    )
                if is_main:
                    print("\n" + "=" * 80)
                    print(
                        f"[ROUND {r}/{args.rounds}] STEP A+B: Deep Silent Self-Play Search "
                        f"({args.puzzles_per_round:,} unlabeled puzzles [{sl_start:,}..{sl_end:,}], "
                        f"{world_size} GPU(s), ZERO labels!)"
                    )
                    print("=" * 80, flush=True)
                round_unlab = unlabeled_pool[sl_start:sl_end]
                assert len(round_unlab) == args.puzzles_per_round

                clear_cuda_cache()
                new_recs, sp_stats = run_self_play_generation_dist(
                    model,
                    round_unlab,
                    eval_canon_sol_hashes=eval_canon_sol_hashes,
                    existing_train_canon_sols=seen_train_canon_sols,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    search_K=args.search_K,
                    search_T_max=args.search_Tmax,
                    search_dT=args.search_dT,
                    halt_prob=args.halt_prob,
                    batch_size=args.eval_bs,
                    allow_world_fallback=not args.no_world_fallback,
                )

                # Save auditable verified self-play log for Round r (rank 0 only)
                sp_stats["pool_slice"] = [int(sl_start), int(sl_end)]
                if is_main:
                    sp_file = rsi_dir / f"round{r}_verified_selfplay.json"
                    sp_file.write_text(json.dumps(sp_stats, indent=2), encoding="utf-8")
                cum_train_records.extend(new_recs)
                if is_main:
                    print(
                        f"[ROUND {r}] Self-play verified +{len(new_recs):,} / {args.puzzles_per_round:,} "
                        f"(ens={sp_stats['ensemble_solved']:,} [{sp_stats['ensemble_solve_rate']*100:.1f}%], "
                        f"+world_k={sp_stats['world_bonus_solved']:,}) -> cumulative pool = {len(cum_train_records):,}!",
                        flush=True,
                    )

                    print("\n" + "-" * 80)
                    print(
                        f"[ROUND {r}/{args.rounds}] STEP C: Fast-Weight Distillation "
                        f"({args.steps_per_round:,} steps, eff_bs={args.batch_size * world_size} "
                        f"[{world_size}x{args.batch_size}], lr={args.lr:.1e}, pool={len(cum_train_records):,})"
                    )
                    print("-" * 80, flush=True)
                clear_cuda_cache()
                r_ckpt = rsi_dir / f"round{r}_best.pt"
                r_prog = rsi_dir / f"round{r}_progress.jsonl"
                dist_stats = distill_round(
                    model,
                    cum_train_records,
                    splits_2k.id_val,
                    splits_2k.task_spec,
                    device=device,
                    round_idx=r,
                    max_steps=args.steps_per_round,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    min_lr_ratio=args.min_lr_ratio,
                    warmup_steps=args.warmup_steps,
                    weight_decay=args.weight_decay,
                    ema_decay=args.ema,
                    deep_sup_cycles=args.deep_sup_cycles,
                    cycle_steps=args.cycle_steps,
                    eval_every=args.eval_every,
                    max_vram_mb=max_vram_mb,
                    seed=args.seed,
                    best_ckpt_path=r_ckpt,
                    progress_jsonl=r_prog,
                    eval_bs=args.eval_bs,
                    num_workers=args.num_workers,
                    rank=rank,
                    world_size=world_size,
                )

                if dist_stats["best_id_val_em"] >= best_overall_val_em:
                    best_overall_val_em = float(dist_stats["best_id_val_em"])
                    best_overall_round = r
                    best_overall_ckpt = r_ckpt

                if is_main:
                    print("\n" + "-" * 80)
                    print(
                        f"[ROUND {r}/{args.rounds}] STEP D: Pure Unsupervised Held-Out Eval on "
                        f"Canonical N=2,000 (`1587f058e1df`, {world_size} GPU(s))"
                    )
                    print("-" * 80, flush=True)
                clear_cuda_cache()
                r_fast = evaluate_fast_fixed(
                    model, pub_2k, device, K=2, T=32, batch_size=args.eval_bs, rank=rank, world_size=world_size
                )
                r_ah = evaluate_sudoku_adaptive_halt_dist(
                    model,
                    pub_2k,
                    device,
                    eval_K=eval_K,
                    dT=args.search_dT,
                    T_max=args.search_Tmax,
                    halt_prob=args.halt_prob,
                    batch_size=args.eval_bs,
                    rank=rank,
                    world_size=world_size,
                )
                r_k16 = max(r_ah, key=lambda x: x["K"])
                if is_main:
                    print(
                        f"[ROUND {r} COMPLETE] id_val={dist_stats['best_id_val_em']*100:.2f}% | "
                        f"N=2k Fast(K2,T32)={r_fast['exact_match']*100:.2f}% | "
                        f"N=2k Deep(K16)={r_k16['exact_match']*100:.2f}% (avg_T={r_k16['avg_T']}) | "
                        f"gap vs TRM(87.4%)={r_k16['exact_match']*100 - TRM_TARGET_PCT:+.2f} pp",
                        flush=True,
                    )

                    sp_summary = {k: v for k, v in sp_stats.items() if k != "verified_rows"}
                    round_rec: Dict[str, Any] = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "round": int(r),
                        "stage": f"round_{r}",
                        "unlabeled_queried": int(args.puzzles_per_round),
                        "unlabeled_solved": int(len(new_recs)),
                        "ensemble_solved": int(sp_stats["ensemble_solved"]),
                        "world_bonus_solved": int(sp_stats["world_bonus_solved"]),
                        "solve_rate_pct": round(sp_stats["total_solve_rate"] * 100.0, 2),
                        "verified_pool_size": int(len(cum_train_records)),
                        "id_val_em": dist_stats["best_id_val_em"],
                        "fast_k2_t32_em": r_fast["exact_match"],
                        "deep_k16_em": r_k16["exact_match"],
                        "deep_avg_T": r_k16["avg_T"],
                        "gap_vs_trm_pp": round(r_k16["exact_match"] * 100.0 - TRM_TARGET_PCT, 2),
                        "self_play": sp_summary,
                        "distillation": dist_stats,
                        "eval_2k": {
                            "split_hash": h2k,
                            "fast_k2_t32": r_fast,
                            "adaptive_halt": r_ah,
                            "adaptive_k16": r_k16,
                        },
                    }
                    _append_summary(summary_jsonl, round_rec)

            # Final Official Full-CSV N=10,000 Evaluation (`e364f44834c2`) on strictly id_val-best round!
            if is_dist:
                dist.barrier()
            if is_main:
                print("\n" + "=" * 80)
                print(
                    f"[FINAL OFFICIAL N=10,000 EVAL] Loading id_val-selected best round={best_overall_round} "
                    f"(id_val={best_overall_val_em*100:.2f}%, ckpt={best_overall_ckpt.name}, {world_size} GPU(s))"
                )
                print("=" * 80, flush=True)
            best_model, _ = _load_v23_checkpoint(best_overall_ckpt, device, grad_ckpt=grad_ckpt)
            clear_cuda_cache()
            final_10k_fast = evaluate_fast_fixed(
                best_model, ds_10k, device, K=2, T=32, batch_size=args.eval_bs, rank=rank, world_size=world_size
            )
            final_10k_ah = evaluate_sudoku_adaptive_halt_dist(
                best_model,
                ds_10k,
                device,
                eval_K=eval_K,
                dT=args.search_dT,
                T_max=args.search_Tmax,
                halt_prob=args.halt_prob,
                batch_size=args.eval_bs,
                rank=rank,
                world_size=world_size,
            )
            f10_k16 = max(final_10k_ah, key=lambda x: x["K"])
            if is_main:
                print(
                    f"[FINAL N=10,000 COMPLETE] Round {best_overall_round} | "
                    f"Fast(K2,T32)={final_10k_fast['exact_match']*100:.2f}% | "
                    f"Deep(K16)={f10_k16['exact_match']*100:.2f}% (avg_T={f10_k16['avg_T']}) | "
                    f"vs Round 0 (74.98%): {f10_k16['exact_match']*100 - 74.98:+.2f} pp | "
                    f"vs TRM (87.4%): {f10_k16['exact_match']*100 - TRM_TARGET_PCT:+.2f} pp",
                    flush=True,
                )
                final_10k_rec: Dict[str, Any] = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "stage": "final_10k",
                    "split": "public_test_10k",
                    "split_hash": h10k,
                    "n_examples": len(ds_10k),
                    "round": int(best_overall_round),
                    "best_ckpt": _rel_str(best_overall_ckpt),
                    "verified_pool_size": int(len(cum_train_records)),
                    "fast_k2_t32_em": final_10k_fast["exact_match"],
                    "eval_10k_em": f10_k16["exact_match"],
                    "deep_avg_T": f10_k16["avg_T"],
                    "delta_vs_round0_pp": round(f10_k16["exact_match"] * 100.0 - 74.98, 2),
                    "gap_vs_trm_pp": round(f10_k16["exact_match"] * 100.0 - TRM_TARGET_PCT, 2),
                    "eval_10k": {
                        "split_hash": h10k,
                        "fast_k2_t32": final_10k_fast,
                        "adaptive_halt": final_10k_ah,
                        "adaptive_k16": f10_k16,
                    },
                }
                _append_summary(summary_jsonl, final_10k_rec)
                (rsi_dir / "final_10k_eval.json").write_text(json.dumps(final_10k_rec, indent=2), encoding="utf-8")
                print(f"\n[ALL DONE] Saved summary -> {summary_jsonl}", flush=True)

        if args.use_gpu_lock and device.type == "cuda" and world_size == 1:
            with gpu_lock(timeout_s=300):
                _run_all()
        else:
            _run_all()
    finally:
        _cleanup_distributed(is_dist)


if __name__ == "__main__":
    main()
