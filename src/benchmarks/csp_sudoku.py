"""Benchmark 3: Constraint Satisfaction — 6x6 Mini-Sudoku (Headline) & 4x4 (Diagnostic-Only).

Pure latent-space constraint satisfaction (ZERO Chain-of-Thought):
- Input: unsolved N x N grid (36 tokens for 6x6; BLANK token for empty cells, digit tokens for clues).
- Output: full solved N x N grid predicted in parallel across all N^2 positions (`is_causal=False`).
- Primary metric: Whole-Grid Exact Match (every cell correct AND constraints valid).

Protocol compliance (docs/EVAL_PROTOCOL.md Sec 2.1.3):
- 6x6 Sudoku (2x3 boxes, 28.2M valid grids) is the mandatory headline benchmark;
  4x4 Sudoku (only 288 valid grids, 2 up to symmetry) is restricted to fast unit/smoke diagnostics.
- Exact deterministic solver (Naked + Hidden Singles propagation + MRV backtracking) verifies:
  (a) Every puzzle has a UNIQUE solution (`num_solutions == 1`),
  (b) ID splits (`train`/`id_val`/`id_test`) are solvable by propagation (`backtracks == 0`),
  (c) OOD-Hard splits strictly require backtracking (`backtracks >= 1`).
- Symmetry deduplication: splits are strictly disjoint under digit relabeling
  (canonical first-appearance digit relabeling of the solved grid).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.benchmarks.base import (
    BenchmarkDataset,
    BenchmarkSplits,
    ExampleRecord,
    sha256_str,
    verify_and_build_manifest,
)
from src.common import IGNORE_INDEX, TaskSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "csp_sudoku"

PAD_ID = 0
BLANK_ID = 1
DIGIT_OFFSET = 2  # digit d in 1..N maps to token DIGIT_OFFSET + (d - 1)


def _geometry(grid_size: int) -> Tuple[int, int, List[Tuple[int, ...]], List[Tuple[int, ...]]]:
    if grid_size == 6:
        box_r, box_c = 2, 3
    elif grid_size == 4:
        box_r, box_c = 2, 2
    else:
        raise ValueError(f"Unsupported grid_size={grid_size}; expected 6 or 4")

    n = grid_size
    units: List[Tuple[int, ...]] = []
    # Rows
    for r in range(n):
        units.append(tuple(r * n + c for c in range(n)))
    # Cols
    for c in range(n):
        units.append(tuple(r * n + c for r in range(n)))
    # Boxes
    for br in range(0, n, box_r):
        for bc in range(0, n, box_c):
            units.append(
                tuple((br + dr) * n + (bc + dc) for dr in range(box_r) for dc in range(box_c))
            )

    peers: List[Tuple[int, ...]] = []
    for idx in range(n * n):
        r, c = divmod(idx, n)
        br, bc = (r // box_r) * box_r, (c // box_c) * box_c
        pset = set()
        for cc in range(n):
            pset.add(r * n + cc)
        for rr in range(n):
            pset.add(rr * n + c)
        for dr in range(box_r):
            for dc in range(box_c):
                pset.add((br + dr) * n + (bc + dc))
        pset.discard(idx)
        peers.append(tuple(sorted(pset)))

    return box_r, box_c, units, peers


_GEOM_CACHE: Dict[int, Tuple[int, int, List[Tuple[int, ...]], List[Tuple[int, ...]]]] = {
    4: _geometry(4),
    6: _geometry(6),
}


def canonical_digit_relabel(grid: Sequence[int]) -> Tuple[int, ...]:
    """Relabel non-zero digits in first-appearance row-major order (symmetry canonicalization)."""
    mapping: Dict[int, int] = {}
    nxt = 1
    out: List[int] = []
    for v in grid:
        if v == 0:
            out.append(0)
        else:
            if v not in mapping:
                mapping[v] = nxt
                nxt += 1
            out.append(mapping[v])
    return tuple(out)


def verify_sudoku_solution(
    puzzle: Sequence[int], candidate: Sequence[int], grid_size: int = 6
) -> bool:
    """Verify candidate satisfies all row/col/box constraints and agrees with puzzle clues."""
    n = grid_size
    if len(puzzle) != n * n or len(candidate) != n * n:
        return False
    for p, c in zip(puzzle, candidate):
        if c < 1 or c > n:
            return False
        if p != 0 and p != c:
            return False
    _, _, units, _ = _GEOM_CACHE[n]
    expected = set(range(1, n + 1))
    for unit in units:
        if {candidate[i] for i in unit} != expected:
            return False
    return True


def solve_sudoku(
    puzzle: Sequence[int],
    grid_size: int = 6,
    max_solutions: int = 2,
) -> Tuple[List[Tuple[int, ...]], int]:
    """Exact deterministic constraint-propagation + MRV backtracking Sudoku solver.

    Applies Naked Singles + Hidden Singles to fixed point before any search branch.
    Returns `(solutions, backtracks)` where `backtracks` counts exact search branch
    decisions required beyond pure singles propagation.
    """
    n = grid_size
    n_cells = n * n
    full_mask = (1 << n) - 1
    _, _, units, peers = _GEOM_CACHE[n]

    grid = [0] * n_cells
    cand = [full_mask] * n_cells

    def _assign(g: List[int], ca: List[int], cell: int, digit: int) -> bool:
        bit = 1 << (digit - 1)
        if not (ca[cell] & bit):
            return False
        g[cell] = digit
        ca[cell] = bit
        for p in peers[cell]:
            if ca[p] & bit:
                ca[p] &= ~bit
                if ca[p] == 0:
                    return False
        return True

    def _propagate(g: List[int], ca: List[int]) -> bool:
        changed = True
        while changed:
            changed = False
            # 1. Naked singles
            for idx in range(n_cells):
                if g[idx] == 0:
                    m = ca[idx]
                    if m == 0:
                        return False
                    if (m & (m - 1)) == 0:
                        d = m.bit_length()
                        if not _assign(g, ca, idx, d):
                            return False
                        changed = True
            # 2. Hidden singles
            for unit in units:
                for d in range(1, n + 1):
                    bit = 1 << (d - 1)
                    spot = -1
                    count = 0
                    already = False
                    for idx in unit:
                        if g[idx] == d:
                            already = True
                            break
                        if g[idx] == 0 and (ca[idx] & bit):
                            spot = idx
                            count += 1
                            if count > 1:
                                break
                    if already:
                        continue
                    if count == 0:
                        return False
                    if count == 1:
                        if not _assign(g, ca, spot, d):
                            return False
                        changed = True
        return True

    # Load initial clues
    for idx, val in enumerate(puzzle):
        if val != 0:
            if not _assign(grid, cand, idx, int(val)):
                return [], 0

    if not _propagate(grid, cand):
        return [], 0

    solutions: List[Tuple[int, ...]] = []
    backtracks = 0

    def _search(g: List[int], ca: List[int]) -> None:
        nonlocal backtracks
        if len(solutions) >= max_solutions:
            return
        # Find unassigned cell with minimum remaining values (deterministic tie-break)
        best_cell = -1
        best_cnt = n + 1
        for idx in range(n_cells):
            if g[idx] == 0:
                cnt = ca[idx].bit_count()
                if cnt == 0:
                    return
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_cell = idx
                    if cnt == 2:
                        break
        if best_cell == -1:
            solutions.append(tuple(g))
            return

        # Branching required -> strictly > 0 backtracks
        m = ca[best_cell]
        for d in range(1, n + 1):
            if m & (1 << (d - 1)):
                backtracks += 1
                g_next = g.copy()
                ca_next = ca.copy()
                if _assign(g_next, ca_next, best_cell, d) and _propagate(g_next, ca_next):
                    _search(g_next, ca_next)
                    if len(solutions) >= max_solutions:
                        return

    _search(grid, cand)
    return solutions, backtracks


def _generate_complete_grid(grid_size: int, rng: np.random.Generator) -> Tuple[int, ...]:
    """Generate a uniformly randomized valid complete N x N Sudoku grid."""
    n = grid_size
    n_cells = n * n
    full_mask = (1 << n) - 1
    _, _, _, peers = _GEOM_CACHE[n]

    grid = [0] * n_cells
    cand = [full_mask] * n_cells

    def _fill(idx: int) -> bool:
        if idx == n_cells:
            return True
        m = cand[idx]
        if m == 0:
            return False
        digits = [d for d in range(1, n + 1) if m & (1 << (d - 1))]
        rng.shuffle(digits)
        for d in digits:
            bit = 1 << (d - 1)
            grid[idx] = d
            removed: List[int] = []
            ok = True
            for p in peers[idx]:
                if grid[p] == 0 and (cand[p] & bit):
                    cand[p] &= ~bit
                    removed.append(p)
                    if cand[p] == 0:
                        ok = False
                        break
            if ok and _fill(idx + 1):
                return True
            for p in removed:
                cand[p] |= bit
            grid[idx] = 0
        return False

    assert _fill(0), "Failed to generate complete Sudoku grid"
    return tuple(grid)


def _dig_puzzle(
    sol: Tuple[int, ...],
    grid_size: int,
    rng: np.random.Generator,
    require_backtracks: int,
    max_backtracks: Optional[int],
    min_clues: int,
    max_clues: int,
) -> Optional[Tuple[Tuple[int, ...], int]]:
    """Dig clues from `sol` to produce a unique-solution puzzle meeting backtrack bounds."""
    n_cells = grid_size * grid_size
    puzzle = list(sol)
    order = rng.permutation(n_cells).tolist()
    clues = n_cells
    last_bt = 0

    for cell in order:
        if clues <= min_clues:
            break
        saved = puzzle[cell]
        puzzle[cell] = 0
        sols, bt = solve_sudoku(puzzle, grid_size=grid_size, max_solutions=2)
        if len(sols) == 1:
            if max_backtracks is not None and bt > max_backtracks:
                # Revert removal if it crossed above allowed difficulty
                puzzle[cell] = saved
            else:
                clues -= 1
                last_bt = bt
                # For easy/medium ID puzzles, stop once within target clue window
                if require_backtracks == 0 and clues <= max_clues and rng.random() < 0.35:
                    break
        else:
            puzzle[cell] = saved

    # Re-verify final puzzle
    sols, bt = solve_sudoku(puzzle, grid_size=grid_size, max_solutions=2)
    if len(sols) != 1 or sols[0] != sol:
        return None
    if bt < require_backtracks:
        return None
    if max_backtracks is not None and bt > max_backtracks:
        return None
    if clues > max_clues:
        return None
    return tuple(puzzle), bt


def _puzzle_to_record(
    puzzle: Sequence[int],
    sol: Sequence[int],
    backtracks: int,
    grid_size: int,
) -> ExampleRecord:
    input_ids = [BLANK_ID if v == 0 else (DIGIT_OFFSET + int(v) - 1) for v in puzzle]
    labels = [DIGIT_OFFSET + int(v) - 1 for v in sol]
    clues = sum(1 for v in puzzle if v != 0)
    ex_h = sha256_str(f"sudoku{grid_size}:puz:" + "".join(map(str, puzzle)))
    canon_sol = canonical_digit_relabel(sol)
    # For 6x6, deduplicate splits strictly by canonical digit-relabeled solved grid!
    # For 4x4 (diagnostic-only, only 288 total grids), deduplicate by canonical puzzle relabeling.
    if grid_size >= 6:
        can_h = sha256_str(f"sudoku{grid_size}:canon_sol:" + "".join(map(str, canon_sol)))
    else:
        canon_puz = canonical_digit_relabel(puzzle)
        can_h = sha256_str(f"sudoku{grid_size}:canon_puz:" + "".join(map(str, canon_puz)))
    return ExampleRecord(
        input_ids=input_ids,
        labels=labels,
        example_hash=ex_h,
        canonical_hash=can_h,
        difficulty=float(backtracks) + (grid_size * grid_size - clues) / 100.0,
        meta={
            "grid_size": grid_size,
            "clues": clues,
            "empty_cells": grid_size * grid_size - clues,
            "backtracks": int(backtracks),
        },
    )


def _generate_sudoku_split(
    n_samples: int,
    grid_size: int,
    rng: np.random.Generator,
    seen_exact: Set[str],
    seen_canon: Set[str],
    require_backtracks: int,
    max_backtracks: Optional[int],
    min_clues: int,
    max_clues: int,
    max_attempts: int = 200000,
) -> List[ExampleRecord]:
    records: List[ExampleRecord] = []
    attempts = 0
    while len(records) < n_samples and attempts < max_attempts:
        attempts += 1
        sol = _generate_complete_grid(grid_size, rng)
        if grid_size >= 6:
            canon_sol = canonical_digit_relabel(sol)
            can_h = sha256_str(f"sudoku{grid_size}:canon_sol:" + "".join(map(str, canon_sol)))
            if can_h in seen_canon:
                continue
        dug = _dig_puzzle(
            sol,
            grid_size=grid_size,
            rng=rng,
            require_backtracks=require_backtracks,
            max_backtracks=max_backtracks,
            min_clues=min_clues,
            max_clues=max_clues,
        )
        if dug is None:
            continue
        puzzle, bt = dug
        rec = _puzzle_to_record(puzzle, sol, bt, grid_size)
        if rec.example_hash in seen_exact or rec.canonical_hash in seen_canon:
            continue
        seen_exact.add(rec.example_hash)
        seen_canon.add(rec.canonical_hash)
        records.append(rec)

    if len(records) < n_samples:
        raise RuntimeError(
            f"Generated only {len(records)}/{n_samples} unique {grid_size}x{grid_size} Sudoku puzzles "
            f"(require_backtracks={require_backtracks}) after {attempts} attempts."
        )
    return records


def build_sudoku_splits(
    seed: int = 42,
    grid_size: int = 6,
    n_train: int = 4000,
    n_val: int = 400,
    n_test: int = 400,
    n_ood_hard: int = 400,
    use_cache: bool = True,
) -> BenchmarkSplits:
    """Build deterministic, unique-solution, symmetry-deduplicated Sudoku CSP splits.

    Default `grid_size=6` (headline CSP benchmark):
    - Train / ID-Val / ID-Test: propagation-solvable unique puzzles (`backtracks == 0`, 13..22 clues).
    - `ood_hard`: minimal-clue unique puzzles certified to require backtracking (`backtracks >= 1`).

    `grid_size=4` is permitted ONLY for fast diagnostic smoke tests (explicitly tagged).
    """
    if grid_size not in (4, 6):
        raise ValueError(f"grid_size must be 6 (headline) or 4 (diagnostic), got {grid_size}")

    vocab_size = DIGIT_OFFSET + grid_size  # 8 for 6x6, 6 for 4x4
    name = "csp_sudoku" if grid_size == 6 else "csp_sudoku_4x4[DIAGNOSTIC-ONLY]"
    task_spec = TaskSpec(
        name=name,
        task_type="grid_csp",
        vocab_size=vocab_size,
        pad_token_id=PAD_ID,
        ignore_index=IGNORE_INDEX,
        is_causal=False,  # Parallel latent constraint propagation across grid
        max_seq_len=grid_size * grid_size,
        primary_metric="exact_match",
        metric_names=["loss", "token_acc", "exact_match"],
        supports_cot=False,
        description=(
            f"{grid_size}x{grid_size} Mini-Sudoku CSP (pure latent grid completion, ZERO CoT). "
            f"ID: backtracks==0; OOD-Hard: certified backtracks>=1 (unique solution, digit-symmetry dedup)."
        ),
    )

    cache_key = f"sudoku{grid_size}_s{seed}_tr{n_train}_v{n_val}_te{n_test}_ood{n_ood_hard}.json"
    cache_path = CACHE_DIR / cache_key

    if use_cache and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        def _load(items: List[Dict]) -> List[ExampleRecord]:
            return [
                ExampleRecord(
                    input_ids=it["input_ids"],
                    labels=it["labels"],
                    example_hash=it["example_hash"],
                    canonical_hash=it["canonical_hash"],
                    difficulty=it["difficulty"],
                    meta=it["meta"],
                )
                for it in items
            ]
        train_recs = _load(raw["train"])
        val_recs = _load(raw["id_val"])
        test_recs = _load(raw["id_test"])
        ood_hard_recs = _load(raw["ood_hard"])
    else:
        seen_exact: Set[str] = set()
        seen_canon: Set[str] = set()
        if grid_size == 6:
            id_min_c, id_max_c = 13, 22
            ood_min_c, ood_max_c = 8, 15
            ood_req_bt = 1
        else:
            id_min_c, id_max_c = 6, 10
            ood_min_c, ood_max_c = 4, 6
            ood_req_bt = 0  # 4x4 rarely requires >0 backtracks with hidden singles

        train_recs = _generate_sudoku_split(
            n_train, grid_size, np.random.default_rng(seed + 17),
            seen_exact, seen_canon, 0, 0, id_min_c, id_max_c,
        )
        val_recs = _generate_sudoku_split(
            n_val, grid_size, np.random.default_rng(seed + 29),
            seen_exact, seen_canon, 0, 0, id_min_c, id_max_c,
        )
        test_recs = _generate_sudoku_split(
            n_test, grid_size, np.random.default_rng(seed + 43),
            seen_exact, seen_canon, 0, 0, id_min_c, id_max_c,
        )
        ood_hard_recs = _generate_sudoku_split(
            n_ood_hard, grid_size, np.random.default_rng(seed + 997),
            seen_exact, seen_canon, ood_req_bt, None, ood_min_c, ood_max_c,
        )

        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            def _dump(recs: List[ExampleRecord]) -> List[Dict]:
                return [
                    {
                        "input_ids": r.input_ids,
                        "labels": r.labels,
                        "example_hash": r.example_hash,
                        "canonical_hash": r.canonical_hash,
                        "difficulty": r.difficulty,
                        "meta": r.meta,
                    }
                    for r in recs
                ]
            payload = {
                "train": _dump(train_recs),
                "id_val": _dump(val_recs),
                "id_test": _dump(test_recs),
                "ood_hard": _dump(ood_hard_recs),
            }
            cache_path.write_text(json.dumps(payload), encoding="utf-8")

    train_ds = BenchmarkDataset(train_recs, "train", task_spec)
    val_ds = BenchmarkDataset(val_recs, "id_val", task_spec)
    test_ds = BenchmarkDataset(test_recs, "id_test", task_spec)
    ood_tests = {"ood_hard": BenchmarkDataset(ood_hard_recs, "ood_hard", task_spec)}

    ood_min_bt = min(r.meta["backtracks"] for r in ood_hard_recs) if ood_hard_recs else 0
    ood_mean_bt = float(np.mean([r.meta["backtracks"] for r in ood_hard_recs])) if ood_hard_recs else 0.0
    id_max_bt = max(r.meta["backtracks"] for r in train_recs) if train_recs else 0

    manifest = verify_and_build_manifest(
        train_ds,
        val_ds,
        test_ds,
        ood_tests,
        extra_manifest={
            "seed": seed,
            "grid_size": grid_size,
            "diagnostic_only": grid_size < 6,
            "id_max_backtracks": id_max_bt,
            "ood_hard_min_backtracks": ood_min_bt,
            "ood_hard_mean_backtracks": ood_mean_bt,
        },
    )
    return BenchmarkSplits(
        task_spec=task_spec,
        train=train_ds,
        id_val=val_ds,
        id_test=test_ds,
        ood_tests=ood_tests,
        manifest=manifest,
    )
