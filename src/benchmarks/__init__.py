"""Unified registry for all 5 leak-free multi-domain benchmarks."""

from __future__ import annotations

from typing import Any

from src.benchmarks.base import BenchmarkDataset, BenchmarkSplits, make_collate_fn
from src.benchmarks.compositional_math import build_compositional_math_splits
from src.benchmarks.csp_sudoku import build_sudoku_splits
from src.benchmarks.frontier_lm import build_frontier_lm_splits
from src.benchmarks.graph_reasoning import build_graph_splits
from src.benchmarks.language_modeling import build_lm_splits
from src.benchmarks.public_sota_suite import (
    CHOMSKY_TASKS,
    MQAR_CANONICAL_CONFIGS,
    build_chomsky_splits,
    build_mqar_splits,
)
from src.benchmarks.reasoning_grids import build_maze30_splits, build_sudoku_extreme_splits
from src.benchmarks.s5_group import build_s5_splits
from src.benchmarks.sudoku9x9 import build_sudoku9_splits


BENCHMARK_BUILDERS = {
    "s5_group": build_s5_splits,
    "graph_reasoning": build_graph_splits,
    "csp_sudoku": build_sudoku_splits,
    "compositional_math": build_compositional_math_splits,
    "language_modeling": build_lm_splits,
    "sudoku9x9": build_sudoku9_splits,
    "frontier_lm": build_frontier_lm_splits,
    "sudoku_extreme": build_sudoku_extreme_splits,
    "maze_30x30": build_maze30_splits,
    "chomsky": build_chomsky_splits,
    "mqar": build_mqar_splits,
}


def build_benchmark(name: str, **kwargs: Any) -> BenchmarkSplits:
    """Instantiate a benchmark suite by canonical name."""
    if name not in BENCHMARK_BUILDERS:
        raise ValueError(f"Unknown benchmark '{name}'. Available: {list(BENCHMARK_BUILDERS)}")
    return BENCHMARK_BUILDERS[name](**kwargs)


__all__ = [
    "BenchmarkDataset",
    "BenchmarkSplits",
    "make_collate_fn",
    "build_benchmark",
    "build_s5_splits",
    "build_graph_splits",
    "build_sudoku_splits",
    "build_compositional_math_splits",
    "build_lm_splits",
    "build_sudoku9_splits",
    "build_frontier_lm_splits",
    "build_sudoku_extreme_splits",
    "build_maze30_splits",
    "build_chomsky_splits",
    "build_mqar_splits",
    "CHOMSKY_TASKS",
    "MQAR_CANONICAL_CONFIGS",
    "BENCHMARK_BUILDERS",
]
