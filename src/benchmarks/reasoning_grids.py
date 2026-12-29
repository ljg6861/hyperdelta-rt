"""External Reasoning Grid Benchmarks (HRM/TRM Leaderboards) (`#414`, ZERO Chain-of-Thought).

Exact loaders for the two canonical public HuggingFace reasoning leaderboards:
1. `sapientinc/sudoku-extreme` (9x9 Extreme Sudoku; exact public `test.csv` split
   used by HRM [55%] & TRM [87.4%]; 81/81 whole-grid exact match + 27-unit validity;
   zero CoT; optional train-only Sudoku-group symmetry augmentation flagged [AUG]/[NO-AUG]).
2. `sapientinc/maze-30x30-hard-1k` (30x30 = 900-cell Hard Mazes; exact public 1,000-maze
   `train.csv` / `test.csv`; 900/900 whole-maze exact match; zero CoT; optional train-only
   D4 dihedral symmetry augmentation flagged [AUG]/[NO-AUG]).

Protocol & Anti-Leakage Guarantees:
- `id_val` is carved STRICTLY from `train.csv` (ZERO test-set peeking on `test.csv`!).
- Every split pair is verified 0% overlap on BOTH exact SHA-256 hash AND symmetry-canonical
  hash (digit-relabeled solved grid for Sudoku-Extreme; D4 canonical grid for Maze-30x30).
- Every Sudoku answer is verified 27-unit valid and clue-consistent; every Maze-30x30 grid
  is verified exact 900 cells with unique Start/Goal and valid path cells.
- Train-time augmentation is strictly opt-in (`augment=False` default), applied ONLY inside
  training `__getitem__`, never on `id_val` or `test`, and recorded explicitly in `manifest`.
"""

from __future__ import annotations

import csv
import io
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from src.benchmarks.base import (
    BenchmarkDataset,
    BenchmarkSplits,
    ExampleRecord,
    sha256_str,
    verify_and_build_manifest,
)
from src.benchmarks.sudoku9x9 import (
    BLANK_ID as S9_BLANK_ID,
    DIGIT_OFFSET as S9_DIGIT_OFFSET,
    PAD_ID as S9_PAD_ID,
    VOCAB_SIZE as S9_VOCAB_SIZE,
    canonical_digit_relabel9,
    verify_sudoku9_solution,
)
from src.common import IGNORE_INDEX, TaskSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REASONING_GRIDS_DIR = PROJECT_ROOT / "data" / "reasoning_benchmarks"

SUDOKU_EXTREME_TRAIN_URL = (
    "https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/main/train.csv"
)
SUDOKU_EXTREME_TEST_URL = (
    "https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/main/test.csv"
)
MAZE30_TRAIN_URL = (
    "https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/resolve/main/train.csv"
)
MAZE30_TEST_URL = (
    "https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/resolve/main/test.csv"
)

# Maze-30x30 vocab layout (VOCAB_SIZE = 6)
MAZE30_PAD = 0
MAZE30_WALL = 1   # '#'
MAZE30_OPEN = 2   # ' '
MAZE30_START = 3  # 'S'
MAZE30_GOAL = 4   # 'G'
MAZE30_PATH = 5   # 'o'
MAZE30_VOCAB_SIZE = 6
MAZE30_SIZE = 30
MAZE30_CELLS = 900

_MAZE30_CHAR_TO_ID: Dict[str, int] = {
    "#": MAZE30_WALL,
    " ": MAZE30_OPEN,
    "S": MAZE30_START,
    "G": MAZE30_GOAL,
    "o": MAZE30_PATH,
}


def _download_file(url: str, dest: Path, max_bytes: Optional[int] = None, force: bool = False) -> Path:
    """Download `url` cleanly to `dest` (optionally prefix-bounded via HTTP Range)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.exists() and dest.stat().st_size > 1000:
        return dest
    headers = {"User-Agent": "LatentRecurrentTransformer/1.0"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{int(max_bytes) - 1}"
    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out_f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out_f.write(chunk)
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------------------
# Symmetry-Preserving Train-Only Augmentations (Strictly [AUG] Mode Only)
# ---------------------------------------------------------------------------
def augment_sudoku9_tokens(
    input_ids: np.ndarray, labels: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a uniformly random Sudoku-preserving symmetry (digit S_9 + transpose +
    row/col band/stack & within-band/stack permutations) to token arrays `[81]`."""
    puz = input_ids.reshape(9, 9).copy()
    sol = labels.reshape(9, 9).copy()

    # 1. Random digit permutation pi in S_9 over tokens 2..10 (leaving BLANK=1 fixed)
    perm_d = rng.permutation(9) + S9_DIGIT_OFFSET  # length 9
    lut = np.arange(S9_VOCAB_SIZE, dtype=puz.dtype)
    lut[S9_DIGIT_OFFSET : S9_DIGIT_OFFSET + 9] = perm_d
    puz = lut[puz]
    sol = lut[sol]

    # 2. Random transpose (50%)
    if rng.random() < 0.5:
        puz = puz.T
        sol = sol.T

    # 3. Random band/within-band row permutation & stack/within-stack col permutation
    row_idx = np.concatenate(
        [b * 3 + rng.permutation(3) for b in rng.permutation(3)]
    )
    col_idx = np.concatenate(
        [s * 3 + rng.permutation(3) for s in rng.permutation(3)]
    )
    puz = puz[np.ix_(row_idx, col_idx)]
    sol = sol[np.ix_(row_idx, col_idx)]
    return np.ascontiguousarray(puz.reshape(81)), np.ascontiguousarray(sol.reshape(81))


def _d4_transform_grid(grid_2d: np.ndarray, sym_idx: int) -> np.ndarray:
    """Apply dihedral D4 transform `sym_idx in 0..7` to an H x W grid."""
    k = sym_idx % 4
    out = np.rot90(grid_2d, k=k)
    if sym_idx >= 4:
        out = np.fliplr(out)
    return np.ascontiguousarray(out)


def canonical_d4_hash_maze30(tokens: Sequence[int]) -> str:
    """Return canonical D4-invariant SHA-256 hash of a 30x30 maze token array."""
    arr = np.asarray(tokens, dtype=np.uint8).reshape(MAZE30_SIZE, MAZE30_SIZE)
    best: Optional[bytes] = None
    for s in range(8):
        b = _d4_transform_grid(arr, s).tobytes()
        if best is None or b < best:
            best = b
    assert best is not None
    return sha256_str("maze30_d4:" + best.hex())


class AugmentedGridDataset(BenchmarkDataset):
    """BenchmarkDataset with optional train-only symmetry augmentation ([AUG] vs [NO-AUG])."""

    def __init__(
        self,
        records: List[ExampleRecord],
        split_name: str,
        task_spec: TaskSpec,
        augment_kind: Optional[str] = None,
        aug_seed: int = 42,
    ) -> None:
        super().__init__(records, split_name, task_spec)
        if augment_kind is not None and split_name != "train":
            raise ValueError(
                f"Augmentation '{augment_kind}' is strictly forbidden on eval split '{split_name}'!"
            )
        self.augment_kind = augment_kind
        self._rng = np.random.default_rng(aug_seed + 77777)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        inp_np = np.asarray(rec.input_ids, dtype=np.int64)
        lbl_np = np.asarray(rec.labels, dtype=np.int64)

        if self.augment_kind == "sudoku9":
            inp_np, lbl_np = augment_sudoku9_tokens(inp_np, lbl_np, self._rng)
        elif self.augment_kind == "maze30_d4":
            sym = int(self._rng.integers(0, 8))
            inp_np = _d4_transform_grid(inp_np.reshape(MAZE30_SIZE, MAZE30_SIZE), sym).reshape(MAZE30_CELLS)
            lbl_np = _d4_transform_grid(lbl_np.reshape(MAZE30_SIZE, MAZE30_SIZE), sym).reshape(MAZE30_CELLS)

        inp = torch.from_numpy(inp_np.copy())
        lbl = torch.from_numpy(lbl_np.copy())
        mask = torch.ones_like(inp, dtype=torch.bool)
        return {
            "input_ids": inp,
            "labels": lbl,
            "attention_mask": mask,
            "example_hash": rec.example_hash,
            "canonical_hash": rec.canonical_hash,
            "difficulty": float(rec.difficulty),
            "meta": rec.meta,
        }


# ---------------------------------------------------------------------------
# External Reasoning Benchmark 1: sapientinc/sudoku-extreme
# ---------------------------------------------------------------------------
def _parse_sudoku_extreme_rows(
    csv_path: Path,
    max_rows: Optional[int],
    drop_last_incomplete: bool = False,
) -> List[Tuple[str, str, str, int]]:
    rows: List[Tuple[str, str, str, int]] = []
    text = csv_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    if drop_last_incomplete and len(lines) > 1:
        lines = lines[:-1]
    reader = csv.DictReader(lines)
    for r in reader:
        q = (r.get("question") or "").strip()
        a = (r.get("answer") or "").strip()
        if len(q) != 81 or len(a) != 81:
            continue
        try:
            rating = int(r.get("rating", 0))
        except (TypeError, ValueError):
            rating = 0
        src = (r.get("source") or "").strip()
        rows.append((src, q, a, rating))
        if max_rows is not None and len(rows) >= max_rows:
            break
    return rows


def _sudoku_extreme_row_to_record(src: str, q: str, a: str, rating: int) -> ExampleRecord:
    puz_digits = [0 if ch in (".", "0") else int(ch) for ch in q]
    sol_digits = [int(ch) for ch in a]
    if not verify_sudoku9_solution(puz_digits, sol_digits):
        raise ValueError(f"Invalid Sudoku-Extreme row from source={src}")

    input_ids = [S9_BLANK_ID if d == 0 else (S9_DIGIT_OFFSET + d - 1) for d in puz_digits]
    labels = [S9_DIGIT_OFFSET + d - 1 for d in sol_digits]
    ex_h = sha256_str(f"sx:puz:{q}")
    canon_sol = canonical_digit_relabel9(sol_digits)
    can_h = sha256_str("sx:canon_sol:" + "".join(map(str, canon_sol)))
    clues = sum(1 for d in puz_digits if d != 0)
    return ExampleRecord(
        input_ids=input_ids,
        labels=labels,
        example_hash=ex_h,
        canonical_hash=can_h,
        difficulty=float(rating),
        meta={
            "source": src,
            "rating": int(rating),
            "clues": int(clues),
            "blanks": int(81 - clues),
            "grid_size": 9,
        },
    )


def build_sudoku_extreme_splits(
    seed: int = 42,
    n_train: int = 1000,
    n_val: int = 500,
    n_test: int = 2000,
    augment: bool = False,
    download_full_csv: bool = False,
    use_cache: bool = True,
) -> BenchmarkSplits:
    """Build exact `sapientinc/sudoku-extreme` splits (ZERO test-set peeking).

    - `train` (`n_train`, default `1,000` matching HRM/TRM 1k benchmark) and `id_val` (`n_val`)
      are sampled strictly from `train.csv` after exact + canonical solved-grid dedup.
    - `id_test` & `ood_tests["public_test"]` (plus rating-stratified views) come strictly from
      HuggingFace `test.csv`, verified 0% overlap against `train` and `id_val`.
    - When `download_full_csv=False` (fast default), streams only an exact prefix window
      (`~220 bytes/row * 2.5x`) via HTTP Range so local & Colab builds finish in seconds
      without downloading 718 MB unless `download_full_csv=True`.
    """
    sx_dir = REASONING_GRIDS_DIR / "sudoku_extreme"
    sx_dir.mkdir(parents=True, exist_ok=True)

    # Estimate safe HTTP byte prefix (~260 bytes/row in CSV) when not downloading full 718MB
    force_dl = not bool(use_cache)
    if download_full_csv:
        tr_csv = _download_file(SUDOKU_EXTREME_TRAIN_URL, sx_dir / "train_full.csv", max_bytes=None, force=force_dl)
        te_csv = _download_file(SUDOKU_EXTREME_TEST_URL, sx_dir / "test_full.csv", max_bytes=None, force=force_dl)
        drop_last = False
        tr_limit = None
        te_limit = None
    else:
        tr_need = max(n_train + n_val + min(500, n_val) + 2000, 5000)
        te_need = max((n_test if n_test > 0 else 2000) + 1000, 3000)
        tr_bytes = min(718_000_000, tr_need * 260)
        te_bytes = min(79_000_000, te_need * 260)
        tr_csv = _download_file(
            SUDOKU_EXTREME_TRAIN_URL, sx_dir / f"train_prefix_{tr_need}.csv", max_bytes=tr_bytes, force=force_dl
        )
        te_csv = _download_file(
            SUDOKU_EXTREME_TEST_URL, sx_dir / f"test_prefix_{te_need}.csv", max_bytes=te_bytes, force=force_dl
        )
        drop_last = True
        tr_limit = tr_need
        te_limit = te_need

    raw_train = _parse_sudoku_extreme_rows(tr_csv, max_rows=tr_limit, drop_last_incomplete=drop_last)
    raw_test = _parse_sudoku_extreme_rows(te_csv, max_rows=te_limit, drop_last_incomplete=drop_last)

    rng = np.random.default_rng(seed + 41401)
    tr_perm = rng.permutation(len(raw_train))
    te_perm = rng.permutation(len(raw_test))

    seen_ex: Set[str] = set()
    seen_can: Set[str] = set()

    # Build public test split first (from test.csv) to reserve its canonical hashes cleanly
    test_recs: List[ExampleRecord] = []
    for idx in te_perm:
        if n_test > 0 and len(test_recs) >= n_test:
            break
        rec = _sudoku_extreme_row_to_record(*raw_test[int(idx)])
        if rec.example_hash in seen_ex or rec.canonical_hash in seen_can:
            continue
        seen_ex.add(rec.example_hash)
        seen_can.add(rec.canonical_hash)
        test_recs.append(rec)

    # Build train + id_val strictly from train.csv, strictly disjoint from test.csv
    train_pool: List[ExampleRecord] = []
    target_tr_pool = n_train + n_val
    for idx in tr_perm:
        if len(train_pool) >= target_tr_pool:
            break
        rec = _sudoku_extreme_row_to_record(*raw_train[int(idx)])
        if rec.example_hash in seen_ex or rec.canonical_hash in seen_can:
            continue
        seen_ex.add(rec.example_hash)
        seen_can.add(rec.canonical_hash)
        train_pool.append(rec)

    if len(train_pool) < target_tr_pool:
        raise RuntimeError(
            f"sudoku-extreme: collected only {len(train_pool)}/{target_tr_pool} disjoint train+val rows."
        )
    if n_test > 0 and not download_full_csv and len(test_recs) < n_test:
        raise RuntimeError(
            f"sudoku-extreme: collected only {len(test_recs)}/{n_test} unique test rows."
        )

    train_recs = train_pool[:n_train]
    val_recs = train_pool[n_train : n_train + n_val]

    aug_tag = "[AUG]" if augment else "[NO-AUG]"
    task_spec = TaskSpec(
        name="sudoku_extreme",
        task_type="grid_csp",
        vocab_size=S9_VOCAB_SIZE,
        pad_token_id=S9_PAD_ID,
        ignore_index=IGNORE_INDEX,
        is_causal=False,
        max_seq_len=81,
        primary_metric="exact_match",
        metric_names=["loss", "token_acc", "exact_match"],
        supports_cot=False,
        description=(
            f"External Reasoning sapientinc/sudoku-extreme 9x9 Hard Sudoku {aug_tag} "
            f"(ZERO CoT, 81/81 Whole-Grid EM, train={n_train}, val={n_val} from train.csv, "
            f"test={n_test} from public test.csv)."
        ),
    )

    train_ds = AugmentedGridDataset(
        train_recs,
        "train",
        task_spec,
        augment_kind="sudoku9" if augment else None,
        aug_seed=seed,
    )
    val_ds = BenchmarkDataset(val_recs, "id_val", task_spec)
    # Use a small held-out val slice for id_test? No: in external reasoning benchmarks,
    # public test.csv is the primary evaluation split! Keep `id_test` disjoint as a
    # held-out slice from `train.csv` OR split `test_recs` into `public_test` while
    # keeping `id_test` = dedicated held-out `train.csv` slice so verify_and_build_manifest
    # maintains 100% pairwise disjointness across ALL splits!
    # Wait: better yet, reserve `n_val` from train.csv for `id_val`, `min(500, n_val)` for
    # `id_test` (strictly from train.csv, same distribution as train), AND put ALL `n_test`
    # public `test.csv` rows into `ood_tests["public_test"]`!
    # That way: (1) `train`, `id_val`, `id_test`, `public_test` are 100% pairwise disjoint,
    # (2) `ood_tests["public_test"]` is evaluated at EVERY depth `T = 1, 2, 4, 8, 16, 32, 64`!
    extra_id_test: List[ExampleRecord] = []
    n_id_test = min(500, n_val)
    for idx in tr_perm:
        if len(extra_id_test) >= n_id_test:
            break
        rec = _sudoku_extreme_row_to_record(*raw_train[int(idx)])
        if rec.example_hash in seen_ex or rec.canonical_hash in seen_can:
            continue
        seen_ex.add(rec.example_hash)
        seen_can.add(rec.canonical_hash)
        extra_id_test.append(rec)
    if len(extra_id_test) < n_id_test:
        raise RuntimeError(
            f"sudoku-extreme: collected only {len(extra_id_test)}/{n_id_test} disjoint id_test rows."
        )

    id_test_ds = BenchmarkDataset(extra_id_test, "id_test", task_spec)
    ood_tests: Dict[str, BenchmarkDataset] = {
        "public_test": BenchmarkDataset(test_recs, "public_test", task_spec),
    }

    def _rstats(recs: Sequence[ExampleRecord]) -> Dict[str, float]:
        rs = [r.meta["rating"] for r in recs]
        return {
            "mean_rating": float(np.mean(rs)) if rs else 0.0,
            "median_rating": float(np.median(rs)) if rs else 0.0,
            "max_rating": float(np.max(rs)) if rs else 0.0,
            "frac_rating_gt0": float(np.mean([x > 0 for x in rs])) if rs else 0.0,
            "frac_rating_ge20": float(np.mean([x >= 20 for x in rs])) if rs else 0.0,
        }

    manifest = verify_and_build_manifest(
        train_ds,
        val_ds,
        id_test_ds,
        ood_tests,
        extra_manifest={
            "seed": seed,
            "dataset_repo": "sapientinc/sudoku-extreme",
            "augment": bool(augment),
            "augment_flag": aug_tag,
            "download_full_csv": bool(download_full_csv),
            "rating_stats": {
                "train": _rstats(train_recs),
                "id_val": _rstats(val_recs),
                "id_test": _rstats(extra_id_test),
                "public_test": _rstats(test_recs),
            },
        },
    )
    return BenchmarkSplits(
        task_spec=task_spec,
        train=train_ds,
        id_val=val_ds,
        id_test=id_test_ds,
        ood_tests=ood_tests,
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# External Reasoning Benchmark 2: sapientinc/maze-30x30-hard-1k
# ---------------------------------------------------------------------------
def _maze30_row_to_record(q: str, a: str, rating: int) -> ExampleRecord:
    if len(q) != MAZE30_CELLS or len(a) != MAZE30_CELLS:
        raise ValueError(f"Expected 900-char maze, got {len(q)}/{len(a)}")
    try:
        input_ids = [_MAZE30_CHAR_TO_ID[ch] for ch in q]
        labels = [_MAZE30_CHAR_TO_ID[ch] for ch in a]
    except KeyError as exc:
        raise ValueError(f"Unexpected maze-30x30 character: {exc}") from exc

    if input_ids.count(MAZE30_START) != 1 or input_ids.count(MAZE30_GOAL) != 1:
        raise ValueError("Maze-30x30 missing unique START or GOAL")

    # Verify solution integrity: non-path cells preserved, path only on open cells, 4-connected S->G path
    s_idx = input_ids.index(MAZE30_START)
    g_idx = input_ids.index(MAZE30_GOAL)
    for i in range(MAZE30_CELLS):
        if labels[i] == MAZE30_PATH:
            if input_ids[i] != MAZE30_OPEN:
                raise ValueError(f"Maze-30x30 path cell at {i} overwrites non-open cell {input_ids[i]}")
        elif labels[i] != input_ids[i]:
            raise ValueError(f"Maze-30x30 non-path cell mismatch at {i}: {input_ids[i]} vs {labels[i]}")

    # BFS over {START, PATH, GOAL} to verify connected S->G route
    walkable = {MAZE30_START, MAZE30_PATH, MAZE30_GOAL}
    visited = {s_idx}
    stack = [s_idx]
    reached_goal = False
    while stack:
        cur = stack.pop()
        if cur == g_idx:
            reached_goal = True
            break
        r, c = divmod(cur, MAZE30_SIZE)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < MAZE30_SIZE and 0 <= nc < MAZE30_SIZE:
                nxt = nr * MAZE30_SIZE + nc
                if nxt not in visited and labels[nxt] in walkable:
                    visited.add(nxt)
                    stack.append(nxt)
    if not reached_goal:
        raise ValueError("Maze-30x30 answer path does not connect START to GOAL")

    ex_h = sha256_str("maze30:q:" + q)
    can_h = canonical_d4_hash_maze30(input_ids)
    path_cells = sum(1 for tk in labels if tk == MAZE30_PATH)
    return ExampleRecord(
        input_ids=input_ids,
        labels=labels,
        example_hash=ex_h,
        canonical_hash=can_h,
        difficulty=float(rating),
        meta={
            "grid_size": MAZE30_SIZE,
            "rating": int(rating),
            "path_cells": int(path_cells),
        },
    )


def build_maze30_splits(
    seed: int = 42,
    n_val: int = 100,
    n_id_test: int = 50,
    augment: bool = False,
    use_cache: bool = True,
) -> BenchmarkSplits:
    """Build exact `sapientinc/maze-30x30-hard-1k` splits (ZERO test-set peeking).

    - Downloads & caches full `train.csv` (1,000 mazes) and `test.csv` (1,000 mazes)
      into `data/reasoning_benchmarks/maze30/` (~3.6 MB total!).
    - Carves `id_val` (`n_val`, default 100) and `id_test` (`n_id_test`, default 50)
      strictly from `train.csv` (remaining `850` for training), keeping ALL `1,000`
      public `test.csv` mazes untouched in `ood_tests["public_test"]` (evaluated across
      every depth `T = 1..64` with zero test peeking!).
    - Verifies 0% overlap on BOTH exact hash AND D4 dihedral canonical hash!
    """
    m_dir = REASONING_GRIDS_DIR / "maze30"
    m_dir.mkdir(parents=True, exist_ok=True)
    force_dl = not bool(use_cache)
    tr_csv = _download_file(MAZE30_TRAIN_URL, m_dir / "train.csv", max_bytes=None, force=force_dl)
    te_csv = _download_file(MAZE30_TEST_URL, m_dir / "test.csv", max_bytes=None, force=force_dl)

    def _read_csv(path: Path) -> List[ExampleRecord]:
        out: List[ExampleRecord] = []
        with open(path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                out.append(_maze30_row_to_record(r["question"], r["answer"], int(r["rating"])))
        return out

    all_train = _read_csv(tr_csv)
    all_test = _read_csv(te_csv)

    # Deduplicate test first, then filter any canonical D4 match out of train
    seen_ex: Set[str] = set()
    seen_can: Set[str] = set()
    pub_test_recs: List[ExampleRecord] = []
    dropped_test_self_dup = 0
    for r in all_test:
        if r.example_hash in seen_ex or r.canonical_hash in seen_can:
            dropped_test_self_dup += 1
            continue
        seen_ex.add(r.example_hash)
        seen_can.add(r.canonical_hash)
        pub_test_recs.append(r)

    clean_train: List[ExampleRecord] = []
    dropped_overlap = 0
    for r in all_train:
        if r.example_hash in seen_ex or r.canonical_hash in seen_can:
            dropped_overlap += 1
            continue
        seen_ex.add(r.example_hash)
        seen_can.add(r.canonical_hash)
        clean_train.append(r)

    rng = np.random.default_rng(seed + 41402)
    order = rng.permutation(len(clean_train))
    shuffled = [clean_train[int(i)] for i in order]

    val_recs = shuffled[:n_val]
    id_test_recs = shuffled[n_val : n_val + n_id_test]
    train_recs = shuffled[n_val + n_id_test :]

    aug_tag = "[AUG]" if augment else "[NO-AUG]"
    task_spec = TaskSpec(
        name="maze_30x30",
        task_type="grid_csp",
        vocab_size=MAZE30_VOCAB_SIZE,
        pad_token_id=MAZE30_PAD,
        ignore_index=IGNORE_INDEX,
        is_causal=False,
        max_seq_len=MAZE30_CELLS,
        primary_metric="exact_match",
        metric_names=["loss", "token_acc", "exact_match"],
        supports_cot=False,
        description=(
            f"External Reasoning sapientinc/maze-30x30-hard-1k {aug_tag} "
            f"(ZERO CoT, 900/900 Whole-Maze EM, train={len(train_recs)}, val={len(val_recs)}, "
            f"public_test={len(pub_test_recs)})."
        ),
    )

    train_ds = AugmentedGridDataset(
        train_recs,
        "train",
        task_spec,
        augment_kind="maze30_d4" if augment else None,
        aug_seed=seed,
    )
    val_ds = BenchmarkDataset(val_recs, "id_val", task_spec)
    id_test_ds = BenchmarkDataset(id_test_recs, "id_test", task_spec)
    ood_tests: Dict[str, BenchmarkDataset] = {
        "public_test": BenchmarkDataset(pub_test_recs, "public_test", task_spec),
    }

    manifest = verify_and_build_manifest(
        train_ds,
        val_ds,
        id_test_ds,
        ood_tests,
        extra_manifest={
            "seed": seed,
            "dataset_repo": "sapientinc/maze-30x30-hard-1k",
            "augment": bool(augment),
            "augment_flag": aug_tag,
            "dropped_d4_overlap_from_train": int(dropped_overlap),
            "dropped_d4_self_dup_in_test": int(dropped_test_self_dup),
            "rating_stats": {
                "train_mean": float(np.mean([r.meta["rating"] for r in train_recs])),
                "public_test_mean": float(np.mean([r.meta["rating"] for r in pub_test_recs])),
                "public_test_min": float(np.min([r.meta["rating"] for r in pub_test_recs])),
                "public_test_max": float(np.max([r.meta["rating"] for r in pub_test_recs])),
            },
        },
    )
    return BenchmarkSplits(
        task_spec=task_spec,
        train=train_ds,
        id_val=val_ds,
        id_test=id_test_ds,
        ood_tests=ood_tests,
        manifest=manifest,
    )
