"""Benchmark 2 (v2): 11x11 Braided Cyclic Grid-Maze Shortest-Path Planning (Bellman-Ford Relaxation).

Pure latent-space multi-hop shortest-path planning (ZERO Chain-of-Thought):
- Input: 121-token row-major 11x11 braided maze (`6x6` rooms at even coordinates, zero wasted
  outer border, `p_braid=0.18`, tokens in `{WALL=1, OPEN=2, START=3, GOAL=4}`).
- Output: binary path mask `{OPEN=2 (not on path), ON_PATH=5}` predicted in parallel across
  all interior `OPEN` cells (`WALL, START, GOAL` masked with `IGNORE_INDEX=-100`; zero trivial
  free tokens!), using bidirectional latent reasoning (`is_causal=False`).
- Primary metric: strict Whole-Maze Exact Match (every interior open cell exact).

Protocol compliance (docs/EVAL_PROTOCOL.md Sec 2.1.2 & Consensus #103/#104/#105):
1. Zero Topology Shift Across Splits: ALL splits sample from the IDENTICAL 11x11 `p_braid=0.18`
   maze generator; ONLY `(START, GOAL)` shortest-path distance `d` varies:
   - Train / ID-Val / ID-Test: `d in 4..10` (balanced uniformly)
   - `ood_med`: `d in 12..16` (balanced uniformly, `detour >= 2`)
   - `ood_hard`: `d in 18..26` (balanced uniformly, `detour >= 4`, i.e., `d >= manhattan + 4`)
2. Strict Longer-Alternate-Path Guarantee: Every maze has (a) a verified UNIQUE shortest path
   of exact length `d` AND (b) blocking at least one interior shortest-path cell leaves
   `START -> GOAL` connected (longer cycle `>= d + 2`), guaranteeing Dead-End Pruner == 0.00%
   and OOD Greedy-Manhattan == 0.00% Whole-Maze Exact Match.
3. Zero ID Split Skew: Full D4-deduplicated ID pool (`n_train + n_val + n_test`) is generated
   first and then randomly partitioned into `train / id_val / id_test`.
4. Exact D4 Dihedral Symmetry Dedup: Canonical hash is the minimum over all 8 rotations and
   reflections of `(grid, START, GOAL)` with 0% overlap across all 5 splits.
"""

from __future__ import annotations

import hashlib
from collections import deque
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
CACHE_DIR = PROJECT_ROOT / "data" / "graph"

GRID_SIZE = 11
N_CELLS = GRID_SIZE * GRID_SIZE  # 121

PAD_ID = 0
WALL_ID = 1
OPEN_ID = 2
START_ID = 3
GOAL_ID = 4
ON_PATH_ID = 5
VOCAB_SIZE = 6

# Precompute 4-neighbor adjacency on 11x11 grid
NEIGHBORS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(
        nr * GRID_SIZE + nc
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= (nr := r + dr) < GRID_SIZE and 0 <= (nc := c + dc) < GRID_SIZE
    )
    for r in range(GRID_SIZE)
    for c in range(GRID_SIZE)
)


def _build_d4_perms() -> Tuple[np.ndarray, ...]:
    base = np.arange(N_CELLS, dtype=np.int32).reshape(GRID_SIZE, GRID_SIZE)
    perms = []
    for k in range(4):
        perms.append(np.rot90(base, k).reshape(-1).copy())
        perms.append(np.rot90(np.fliplr(base), k).reshape(-1).copy())
    return tuple(perms)


D4_PERMS: Tuple[np.ndarray, ...] = _build_d4_perms()


def canonical_d4_hash(grid: np.ndarray) -> str:
    """Exact SHA-256 over the lexicographic minimum of all 8 D4 symmetries of `(grid, START, GOAL)`."""
    flat = np.asarray(grid, dtype=np.uint8).reshape(-1)
    best = min(flat[p].tobytes() for p in D4_PERMS)
    return hashlib.sha256(b"maze11_d4:" + best).hexdigest()


def _generate_braided_maze_walls(rng: np.random.Generator, p_braid: float = 0.18) -> np.ndarray:
    """Generate an 11x11 braided cyclic maze (`6x6` rooms at even coordinates, zero outer border)."""
    grid = np.full((GRID_SIZE, GRID_SIZE), WALL_ID, dtype=np.uint8)
    visited = np.zeros((6, 6), dtype=np.bool_)
    sr = int(rng.integers(0, 6))
    sc = int(rng.integers(0, 6))
    visited[sr, sc] = True
    grid[2 * sr, 2 * sc] = OPEN_ID
    stack = [(sr, sc)]

    while stack:
        r, c = stack[-1]
        nbrs = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 6 and 0 <= nc < 6 and not visited[nr, nc]:
                nbrs.append((nr, nc))
        if not nbrs:
            stack.pop()
            continue
        nr, nc = nbrs[int(rng.integers(0, len(nbrs)))]
        visited[nr, nc] = True
        grid[2 * nr, 2 * nc] = OPEN_ID
        grid[r + nr, c + nc] = OPEN_ID
        stack.append((nr, nc))

    # Braid internal room connectors uniformly with probability p_braid
    for r in range(6):
        for c in range(5):
            if grid[2 * r, 2 * c + 1] == WALL_ID and rng.random() < p_braid:
                grid[2 * r, 2 * c + 1] = OPEN_ID
    for r in range(5):
        for c in range(6):
            if grid[2 * r + 1, 2 * c] == WALL_ID and rng.random() < p_braid:
                grid[2 * r + 1, 2 * c] = OPEN_ID

    return grid


def solve_maze_bfs(flat: np.ndarray, start: int) -> Tuple[List[int], List[int], List[int]]:
    """Run exact BFS returning `(dist, num_shortest_paths_capped_at_2, parent)` from `start`."""
    dist = [-1] * N_CELLS
    ways = [0] * N_CELLS
    parent = [-1] * N_CELLS
    dist[start] = 0
    ways[start] = 1
    q = deque([start])
    while q:
        u = q.popleft()
        du = dist[u]
        wu = ways[u]
        for v in NEIGHBORS[u]:
            if flat[v] == WALL_ID:
                continue
            dv = dist[v]
            if dv == -1:
                dist[v] = du + 1
                ways[v] = wu
                parent[v] = u
                q.append(v)
            elif dv == du + 1:
                ways[v] = min(2, ways[v] + wu)
    return dist, ways, parent


def _is_connected_blocking(flat: np.ndarray, start: int, goal: int, blocked: int) -> bool:
    """Return True iff `goal` remains reachable from `start` with interior cell `blocked` removed."""
    seen = bytearray(N_CELLS)
    seen[start] = 1
    seen[blocked] = 1
    q = deque([start])
    while q:
        u = q.popleft()
        for v in NEIGHBORS[u]:
            if not seen[v] and flat[v] != WALL_ID:
                if v == goal:
                    return True
                seen[v] = 1
                q.append(v)
    return False


def dead_end_pruner_exact_match(grid: np.ndarray, path_set: Set[int]) -> bool:
    """Iteratively prune degree<=1 open cells (excluding START/GOAL); True iff remaining == path_set."""
    flat = np.asarray(grid, dtype=np.uint8).reshape(-1)
    alive = flat != WALL_ID
    start = int(np.flatnonzero(flat == START_ID)[0])
    goal = int(np.flatnonzero(flat == GOAL_ID)[0])
    changed = True
    while changed:
        changed = False
        for i in range(N_CELLS):
            if alive[i] and i != start and i != goal:
                deg = sum(1 for nb in NEIGHBORS[i] if alive[nb])
                if deg <= 1:
                    alive[i] = False
                    changed = True
    rem_interior = {i for i in range(N_CELLS) if alive[i] and i != start and i != goal}
    return rem_interior == path_set


def greedy_manhattan_exact_match(grid: np.ndarray, path_set: Set[int]) -> bool:
    """Greedy walk from START choosing unvisited open neighbor minimizing Manhattan dist to GOAL."""
    flat = np.asarray(grid, dtype=np.uint8).reshape(-1)
    start = int(np.flatnonzero(flat == START_ID)[0])
    goal = int(np.flatnonzero(flat == GOAL_ID)[0])
    gr, gc = divmod(goal, GRID_SIZE)
    cur = start
    visited = {start}
    walk: List[int] = []
    for _ in range(N_CELLS):
        if cur == goal:
            return set(walk[:-1]) == path_set
        nbs = [nb for nb in NEIGHBORS[cur] if flat[nb] != WALL_ID and nb not in visited]
        if not nbs:
            return False
        nxt = min(nbs, key=lambda x: abs(x // GRID_SIZE - gr) + abs(x % GRID_SIZE - gc))
        visited.add(nxt)
        walk.append(nxt)
        cur = nxt
    return False


def _sample_maze_instance(
    rng: np.random.Generator,
    target_d: int,
    p_braid: float = 0.18,
    min_detour: int = 0,
    reject_greedy_manhattan: bool = False,
    max_tries: int = 40,
) -> Optional[Tuple[np.ndarray, List[int], int, int, int, int]]:
    """Sample a braided 11x11 maze with unique shortest path of exact length `target_d`
    and verified longer alternate cycle."""
    for _ in range(max_tries):
        grid = _generate_braided_maze_walls(rng, p_braid=p_braid)
        flat = grid.reshape(-1)
        open_cells = np.flatnonzero(flat == OPEN_ID)
        if open_cells.size < 24:
            continue
        starts = rng.choice(open_cells, size=min(6, open_cells.size), replace=False)
        for s in starts:
            s = int(s)
            sr, sc = divmod(s, GRID_SIZE)
            dist, ways, parent = solve_maze_bfs(flat, s)
            cands = []
            for g in open_cells:
                g = int(g)
                if dist[g] == target_d and ways[g] == 1:
                    gr, gc = divmod(g, GRID_SIZE)
                    manh = abs(sr - gr) + abs(sc - gc)
                    if target_d >= manh + min_detour:
                        cands.append((g, manh))
            if not cands:
                continue
            rng.shuffle(cands)
            for g, manh in cands[:4]:
                path: List[int] = []
                cur = parent[g]
                while cur != s and cur != -1:
                    path.append(cur)
                    cur = parent[cur]
                if not path:
                    continue
                # Verify longer alternate cycle exists (blocking >=1 interior path cell keeps connectivity)
                mid = len(path) // 2
                check_order = [path[mid]] + path[:mid] + path[mid + 1 :]
                has_alt = False
                for blk in check_order:
                    if _is_connected_blocking(flat, s, g, blk):
                        has_alt = True
                        break
                if not has_alt:
                    continue

                out_grid = grid.copy()
                out_grid[sr, sc] = START_ID
                out_grid[g // GRID_SIZE, g % GRID_SIZE] = GOAL_ID
                if reject_greedy_manhattan and greedy_manhattan_exact_match(out_grid, set(path)):
                    continue
                return out_grid, path, s, g, target_d, target_d - manh
    return None


def _maze_to_record(
    grid: np.ndarray,
    path: Sequence[int],
    start: int,
    goal: int,
    dist_d: int,
    detour: int,
) -> ExampleRecord:
    flat = grid.reshape(-1)
    input_ids = flat.astype(np.int64).tolist()
    path_set = set(int(p) for p in path)

    # Supervise ONLY interior OPEN cells ({2=NOT_PATH, 5=ON_PATH}); mask WALL/START/GOAL with -100!
    labels: List[int] = []
    n_open = 0
    for i, tok in enumerate(input_ids):
        if tok == OPEN_ID:
            n_open += 1
            labels.append(ON_PATH_ID if i in path_set else OPEN_ID)
        else:
            labels.append(IGNORE_INDEX)

    ex_h = sha256_str("maze11:exact:" + ",".join(map(str, input_ids)))
    can_h = canonical_d4_hash(grid)
    return ExampleRecord(
        input_ids=input_ids,
        labels=labels,
        example_hash=ex_h,
        canonical_hash=can_h,
        difficulty=float(dist_d),
        meta={
            "grid_size": GRID_SIZE,
            "hops": int(dist_d),
            "detour": int(detour),
            "n_open": int(n_open),
            "path_len": int(len(path)),
            "start": int(start),
            "goal": int(goal),
        },
    )


def _generate_pool(
    n_samples: int,
    dist_values: Sequence[int],
    rng: np.random.Generator,
    seen_exact: Set[str],
    seen_d4: Set[str],
    p_braid: float = 0.18,
    min_detour: int = 0,
    reject_greedy_manhattan: bool = False,
) -> List[ExampleRecord]:
    records: List[ExampleRecord] = []
    d_list = list(dist_values)
    idx = 0
    while len(records) < n_samples:
        target_d = d_list[idx % len(d_list)]
        inst = _sample_maze_instance(
            rng,
            target_d=target_d,
            p_braid=p_braid,
            min_detour=min_detour,
            reject_greedy_manhattan=reject_greedy_manhattan,
        )
        if inst is None:
            continue
        grid, path, s, g, td, det = inst
        can_h = canonical_d4_hash(grid)
        if can_h in seen_d4:
            continue
        rec = _maze_to_record(grid, path, s, g, td, det)
        if rec.example_hash in seen_exact:
            continue
        seen_exact.add(rec.example_hash)
        seen_d4.add(can_h)
        records.append(rec)
        idx += 1
    return records


def _save_cache(
    cache_path: Path,
    splits_map: Dict[str, List[ExampleRecord]],
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    for sname, recs in splits_map.items():
        n = len(recs)
        inp = np.asarray([r.input_ids for r in recs], dtype=np.uint8)
        lbl = np.asarray([r.labels for r in recs], dtype=np.int16)
        meta_arr = np.asarray(
            [
                [
                    r.meta["hops"],
                    r.meta["detour"],
                    r.meta["n_open"],
                    r.meta["path_len"],
                    r.meta["start"],
                    r.meta["goal"],
                ]
                for r in recs
            ],
            dtype=np.int32,
        )
        arrays[f"{sname}_inp"] = inp
        arrays[f"{sname}_lbl"] = lbl
        arrays[f"{sname}_meta"] = meta_arr
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(cache_path)


def _load_cache(cache_path: Path, split_names: Sequence[str]) -> Dict[str, List[ExampleRecord]]:
    data = np.load(cache_path)
    out: Dict[str, List[ExampleRecord]] = {}
    for sname in split_names:
        inps = data[f"{sname}_inp"]
        lbls = data[f"{sname}_lbl"]
        metas = data[f"{sname}_meta"]
        recs: List[ExampleRecord] = []
        for i in range(inps.shape[0]):
            grid_flat = inps[i]
            input_ids = grid_flat.astype(np.int64).tolist()
            labels = lbls[i].astype(np.int64).tolist()
            m = metas[i]
            ex_h = sha256_str("maze11:exact:" + ",".join(map(str, input_ids)))
            can_h = canonical_d4_hash(grid_flat)
            recs.append(
                ExampleRecord(
                    input_ids=input_ids,
                    labels=labels,
                    example_hash=ex_h,
                    canonical_hash=can_h,
                    difficulty=float(m[0]),
                    meta={
                        "grid_size": GRID_SIZE,
                        "hops": int(m[0]),
                        "detour": int(m[1]),
                        "n_open": int(m[2]),
                        "path_len": int(m[3]),
                        "start": int(m[4]),
                        "goal": int(m[5]),
                    },
                )
            )
        out[sname] = recs
    return out


def build_graph_splits(
    seed: int = 42,
    n_train: int = 16000,
    n_val: int = 600,
    n_test: int = 600,
    n_ood: int = 600,
    p_braid: float = 0.18,
    train_hops: Sequence[int] = tuple(range(4, 11)),
    ood_med_hops: Sequence[int] = tuple(range(12, 17)),
    ood_hard_hops: Sequence[int] = tuple(range(18, 27)),
    use_cache: bool = True,
) -> BenchmarkSplits:
    """Build deterministic, D4-deduplicated 11x11 Braided Cyclic Maze splits (v2)."""
    task_spec = TaskSpec(
        name="graph_reasoning",
        task_type="grid_csp",
        vocab_size=VOCAB_SIZE,
        pad_token_id=PAD_ID,
        ignore_index=IGNORE_INDEX,
        is_causal=False,  # Parallel bidirectional Bellman-Ford relaxation over 11x11 grid
        max_seq_len=N_CELLS,
        primary_metric="exact_match",
        metric_names=["loss", "token_acc", "exact_match"],
        supports_cot=False,
        description=(
            f"11x11 Braided Cyclic Grid-Maze Shortest-Path Planning (p_braid={p_braid}, "
            f"unique shortest path + longer cycle, interior OPEN supervision only, Whole-Maze Exact Match). "
            f"Train/ID d={min(train_hops)}..{max(train_hops)}, OOD-Med d={min(ood_med_hops)}..{max(ood_med_hops)}, "
            f"OOD-Hard d={min(ood_hard_hops)}..{max(ood_hard_hops)} (detour>=4)."
        ),
    )

    cache_key = (
        f"maze11_v2_s{seed}_pb{int(round(p_braid*100))}_tr{n_train}_v{n_val}_te{n_test}_ood{n_ood}.npz"
    )
    cache_path = CACHE_DIR / cache_key
    split_names = ("train", "id_val", "id_test", "ood_med", "ood_hard")

    if use_cache and cache_path.exists():
        loaded = _load_cache(cache_path, split_names)
        train_recs = loaded["train"]
        val_recs = loaded["id_val"]
        test_recs = loaded["id_test"]
        ood_med_recs = loaded["ood_med"]
        ood_hard_recs = loaded["ood_hard"]
    else:
        seen_exact: Set[str] = set()
        seen_d4: Set[str] = set()

        # Rule 3: Generate FULL D4-deduplicated ID pool FIRST, then randomly partition
        # into train / id_val / id_test -> ZERO ID split skew!
        id_total = n_train + n_val + n_test
        rng_id = np.random.default_rng(seed + 101)
        id_pool = _generate_pool(
            id_total,
            train_hops,
            rng_id,
            seen_exact,
            seen_d4,
            p_braid=p_braid,
            min_detour=0,
            reject_greedy_manhattan=False,
        )
        perm = rng_id.permutation(len(id_pool))
        id_shuffled = [id_pool[int(i)] for i in perm]
        train_recs = id_shuffled[:n_train]
        val_recs = id_shuffled[n_train : n_train + n_val]
        test_recs = id_shuffled[n_train + n_val : n_train + n_val + n_test]

        # OOD splits from the EXACT same braided maze topology, differing only in distance d & detour
        ood_med_recs = _generate_pool(
            n_ood,
            ood_med_hops,
            np.random.default_rng(seed + 503),
            seen_exact,
            seen_d4,
            p_braid=p_braid,
            min_detour=2,
            reject_greedy_manhattan=True,
        )
        ood_hard_recs = _generate_pool(
            n_ood,
            ood_hard_hops,
            np.random.default_rng(seed + 907),
            seen_exact,
            seen_d4,
            p_braid=p_braid,
            min_detour=4,
            reject_greedy_manhattan=True,
        )

        if use_cache:
            _save_cache(
                cache_path,
                {
                    "train": train_recs,
                    "id_val": val_recs,
                    "id_test": test_recs,
                    "ood_med": ood_med_recs,
                    "ood_hard": ood_hard_recs,
                },
            )

    train_ds = BenchmarkDataset(train_recs, "train", task_spec)
    val_ds = BenchmarkDataset(val_recs, "id_val", task_spec)
    test_ds = BenchmarkDataset(test_recs, "id_test", task_spec)
    ood_tests = {
        "ood_med": BenchmarkDataset(ood_med_recs, "ood_med", task_spec),
        "ood_hard": BenchmarkDataset(ood_hard_recs, "ood_hard", task_spec),
    }

    mean_open = {
        "train": float(np.mean([r.meta["n_open"] for r in train_recs])),
        "id_val": float(np.mean([r.meta["n_open"] for r in val_recs])),
        "id_test": float(np.mean([r.meta["n_open"] for r in test_recs])),
        "ood_med": float(np.mean([r.meta["n_open"] for r in ood_med_recs])),
        "ood_hard": float(np.mean([r.meta["n_open"] for r in ood_hard_recs])),
    }
    manifest = verify_and_build_manifest(
        train_ds,
        val_ds,
        test_ds,
        ood_tests,
        extra_manifest={
            "seed": seed,
            "version": "v2_maze11_braided",
            "grid_size": GRID_SIZE,
            "p_braid": p_braid,
            "train_hops": list(train_hops),
            "ood_med_hops": list(ood_med_hops),
            "ood_hard_hops": list(ood_hard_hops),
            "ood_hard_min_detour": 4,
            "mean_open_cells": mean_open,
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
