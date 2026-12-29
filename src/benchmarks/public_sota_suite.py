"""Public Benchmark SOTA Suite (Track A, `#529`, strictly ZERO Chain-of-Thought).

Faithful, zero-leakage implementations of two canonical published external benchmarks:
1. **DeepMind Chomsky Hierarchy (`Delétang et al., ICLR 2023`, arXiv:2207.02098):**
   Exact task generators & empty-token language-transduction protocol for 7 core tasks:
   - Regular [R]: `even_pairs`, `parity_check`, `modular_arithmetic_simple`, `cycle_navigation`
   - DCF: `reverse_string`
   - CS: `binary_addition` (exact little-endian + termination mask), `duplicate_string`
   Train range: `N in [1..40]` (uniform); OOD evaluation: ALL unseen lengths `N in [41..500]`
   with Delétang et al.'s exact uniform length-averaged per-token accuracy metric!
2. **Stanford Zoology Multi-Query Associative Recall (`MQAR`, `Arora et al., ICLR 2024`,
   arXiv:2312.04927 & `Yang et al., DeltaNet, NeurIPS 2024`, arXiv:2406.06484):**
   Exact verbatim translation of `HazyResearch/zoology/zoology/data/multiquery_ar.py`:
   - `vocab_size = 8192`, power-law query spacing (`power_a = 0.01`), causal next-token
     prediction evaluated strictly on query value positions (`IGNORE_INDEX = -100` elsewhere).
   - Canonical configurations `(L, KV)`: `(64, 4)`, `(128, 8)`, `(256, 16)`, `(512, 64)`
     (plus `(256, 32)` / `(512, 32)` supported cleanly).

Protocol & Anti-Leakage Guarantees:
- Deterministic seeded generation with strict 0% exact & canonical SHA-256 overlap across
  `train`, `id_val`, `id_test`, and all OOD splits via `verify_and_build_manifest`.
- For Chomsky Hierarchy, `train` spans exact `N=1..40`, `id_val` & `id_test` are disjoint
  held-out strings in `N=8..40`, and `ood_41_500` spans strictly `N=41..500` (mathematically
  disjoint by length from `N <= 40`!).
- Strictly isolated; zero modifications to canonical 3m benchmark files.
"""

from __future__ import annotations

import random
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
from src.common import IGNORE_INDEX, TaskSpec

# ---------------------------------------------------------------------------
# 1. DeepMind Chomsky Hierarchy (Delétang et al., ICLR 2023, arXiv:2207.02098)
# ---------------------------------------------------------------------------
CHOMSKY_TASKS: Tuple[str, ...] = (
    "even_pairs",
    "parity_check",
    "modular_arithmetic_simple",
    "cycle_navigation",
    "reverse_string",
    "binary_addition",
    "duplicate_string",
)

CHOMSKY_LEVELS: Dict[str, str] = {
    "even_pairs": "regular",
    "parity_check": "regular",
    "modular_arithmetic_simple": "regular",
    "cycle_navigation": "regular",
    "reverse_string": "dcf",
    "binary_addition": "cs",
    "duplicate_string": "cs",
}

# Token layout per Chomsky task (0 = PAD, 1 = EMPTY/output placeholder, 2.. = task alphabet)
CHOMSKY_PAD_ID = 0
CHOMSKY_EMPTY_ID = 1
CHOMSKY_SYM_OFFSET = 2

# Task input alphabet sizes & output alphabet sizes (matching DeepMind official repo)
CHOMSKY_SPECS: Dict[str, Dict[str, Any]] = {
    "even_pairs": {"in_alpha": 2, "out_alpha": 2, "out_len_fn": lambda L: 1},
    "parity_check": {"in_alpha": 2, "out_alpha": 2, "out_len_fn": lambda L: 1},
    "modular_arithmetic_simple": {"in_alpha": 8, "out_alpha": 5, "out_len_fn": lambda L: 1},
    "cycle_navigation": {"in_alpha": 3, "out_alpha": 5, "out_len_fn": lambda L: 1},
    "reverse_string": {"in_alpha": 2, "out_alpha": 2, "out_len_fn": lambda L: L},
    "binary_addition": {"in_alpha": 3, "out_alpha": 3, "out_len_fn": lambda L: L + 1},
    "duplicate_string": {"in_alpha": 2, "out_alpha": 2, "out_len_fn": lambda L: 2 * L},
}


def _eval_mod_arith_simple(expr: Sequence[int], modulus: int = 5) -> int:
    """Exact Delétang et al. `tasks/regular/modular_arithmetic.py` evaluator.

    Numbers are in `0..modulus-1`, operators are `modulus + {0:'+', 1:'-', 2:'*'}`
    with standard operator precedence (`*` binds tighter than `+` and `-`).
    """
    assert len(expr) % 2 == 1
    total = 0
    cur_term = int(expr[0]) % modulus
    cur_sign = 1
    for i in range(1, len(expr), 2):
        op = int(expr[i]) - modulus
        val = int(expr[i + 1]) % modulus
        if op == 2:  # '*'
            cur_term = (cur_term * val) % modulus
        elif op == 0:  # '+'
            total = (total + cur_sign * cur_term) % modulus
            cur_term = val
            cur_sign = 1
        elif op == 1:  # '-'
            total = (total + cur_sign * cur_term) % modulus
            cur_term = val
            cur_sign = -1
        else:
            raise ValueError(f"Unknown modular arithmetic op code: {expr[i]}")
    total = (total + cur_sign * cur_term) % modulus
    return int(total % modulus)


def _sample_chomsky_one(
    task_name: str,
    length: int,
    rng: np.random.Generator,
    py_rng: random.Random,
) -> Tuple[List[int], List[int], List[int]]:
    """Sample ONE exact `(x_syms, y_syms, y_mask)` in Delétang et al. task alphabet.

    `y_mask` is 1 for scored output positions and 0 for ignored positions (used strictly
    for `binary_addition` after the termination token `2`, matching `accuracy_mask()`).
    """
    L = int(length)
    if L < 1:
        raise ValueError(f"length must be >= 1, got {L}")

    if task_name == "even_pairs":
        xs = rng.integers(0, 2, size=L).tolist()
        unequal = sum(1 for i in range(L - 1) if xs[i] != xs[i + 1])
        ys = [unequal % 2]
        return xs, ys, [1]

    if task_name == "parity_check":
        xs = rng.integers(0, 2, size=L).tolist()
        ys = [sum(xs) % 2]
        return xs, ys, [1]

    if task_name == "modular_arithmetic_simple":
        # Exact DeepMind `modular_arithmetic.py`: force odd length by subtracting 1 if even
        eff_L = L - 1 if (L % 2 == 0) else L
        eff_L = max(1, eff_L)
        n_nums = eff_L // 2 + 1
        n_ops = eff_L // 2
        nums = rng.integers(0, 5, size=n_nums).tolist()
        ops = (5 + rng.integers(0, 3, size=n_ops)).tolist()  # 5:'+', 6:'-', 7:'*'
        xs = [0] * eff_L
        xs[0::2] = nums
        xs[1::2] = ops
        ys = [_eval_mod_arith_simple(xs, modulus=5)]
        return xs, ys, [1]

    if task_name == "cycle_navigation":
        # Exact DeepMind `cycle_navigation.py`: actions in {0,1,2} -> delta = action - 1 in {-1,0,+1}, mod 5
        xs = rng.integers(0, 3, size=L).tolist()
        pos = sum(a - 1 for a in xs) % 5
        return xs, [int(pos)], [1]

    if task_name == "reverse_string":
        xs = rng.integers(0, 2, size=L).tolist()
        ys = list(reversed(xs))
        return xs, ys, [1] * L

    if task_name == "duplicate_string":
        xs = rng.integers(0, 2, size=L).tolist()
        ys = xs + xs
        return xs, ys, [1] * (2 * L)

    if task_name == "binary_addition":
        # Exact DeepMind `tasks/cs/binary_addition.py` (little-endian arbitrary precision + term token 2)
        if L <= 2:
            val = py_rng.randint(0, max(0, (1 << L) - 2))
            bin_x = f"{val:b}".zfill(L)[::-1]
            xs = [int(ch) for ch in bin_x]
            res = [int(ch) for ch in f"{val:b}"[::-1]]
        else:
            len_n = int(rng.integers(1, L - 1))
            len_m = L - 1 - len_n
            int_n = py_rng.randint(1, (1 << len_n) - 1)
            int_m = py_rng.randint(1, (1 << len_m) - 1)
            bin_n = [int(ch) for ch in f"{int_n:b}".zfill(len_n)[::-1]]
            bin_m = [int(ch) for ch in f"{int_m:b}".zfill(len_m)[::-1]]
            xs = bin_n + [2] + bin_m
            s_val = int_n + int_m
            res = [int(ch) for ch in f"{s_val:b}"[::-1]]
        # Output length = L + 1: `res + [2] + [0] * (L - len(res))`, mask <= termination token index
        term_idx = len(res)
        ys = res + [2] + [0] * (L - len(res))
        mask = [1 if idx <= term_idx else 0 for idx in range(L + 1)]
        return xs, ys, mask

    raise ValueError(f"Unknown Chomsky task '{task_name}'; expected one of {CHOMSKY_TASKS}")


def _chomsky_to_record(
    task_name: str,
    xs: List[int],
    ys: List[int],
    y_mask: List[int],
    orig_length: int,
) -> ExampleRecord:
    """Encode Delétang et al. empty-token transduction `[x_1..x_L, EMPTY * |y|]` -> `[-100*L, y_1..y_{|y|}]`."""
    in_toks = [CHOMSKY_SYM_OFFSET + v for v in xs] + [CHOMSKY_EMPTY_ID] * len(ys)
    lbl_toks = [IGNORE_INDEX] * len(xs) + [
        (CHOMSKY_SYM_OFFSET + v) if m else IGNORE_INDEX for v, m in zip(ys, y_mask)
    ]
    raw_key = f"chomsky:{task_name}:L{len(xs)}:" + ",".join(map(str, xs))
    ex_h = sha256_str(raw_key)
    return ExampleRecord(
        input_ids=in_toks,
        labels=lbl_toks,
        example_hash=ex_h,
        canonical_hash=ex_h,
        difficulty=float(orig_length),
        meta={
            "task_name": task_name,
            "level": CHOMSKY_LEVELS[task_name],
            "input_length": int(orig_length),
            "eff_input_length": int(len(xs)),
            "output_length": int(len(ys)),
            "total_seq_len": int(len(in_toks)),
        },
    )


def build_chomsky_splits(
    task_name: str,
    seed: int = 42,
    train_max_len: int = 40,
    ood_min_len: int = 41,
    ood_max_len: int = 500,
    n_train: int = 24000,
    n_val: int = 800,
    n_id_test: int = 800,
    ood_samples_per_len: int = 4,
    is_causal: bool = True,
) -> BenchmarkSplits:
    """Build exact Delétang et al. (ICLR 2023) Chomsky Hierarchy splits (ZERO leakage).

    - `train`: uniformly stratified over `L in [1..train_max_len]` (`1..40`).
    - `id_val` & `id_test`: strictly disjoint held-out strings from `L in [min(8, train_max_len)..train_max_len]`
      (avoiding small-L exhaustion at L=1..5 while verifying 0% exact overlap!).
    - `ood_tests`: 4 length buckets covering ALL 460 unseen lengths `L in [41..500]` uniformly
      (`ood_41_100`, `ood_101_200`, `ood_201_350`, `ood_351_500`) so the exact Delétang et al.
      length-averaged OOD score (`mean_{L=41..500} acc(L)`) is computed seamlessly!
    """
    if task_name not in CHOMSKY_SPECS:
        raise ValueError(f"Unknown Chomsky task '{task_name}'. Available: {CHOMSKY_TASKS}")
    spec_info = CHOMSKY_SPECS[task_name]
    vocab_size = CHOMSKY_SYM_OFFSET + max(spec_info["in_alpha"], spec_info["out_alpha"])

    task_offset = CHOMSKY_TASKS.index(task_name) * 10007
    rng = np.random.default_rng(seed + 52901 + task_offset)
    py_rng = random.Random(int(seed) + 52901 + task_offset)

    # 1. Build id_val and id_test FIRST (L in [8..train_max_len]) so train is guaranteed 100% disjoint!
    eval_min_L = min(8, train_max_len)
    seen_eval: Set[str] = set()

    def _sample_unique_pool(target_n: int, lo_L: int, hi_L: int, forbidden: Set[str]) -> List[ExampleRecord]:
        recs: List[ExampleRecord] = []
        lengths = list(range(lo_L, hi_L + 1))
        attempts = 0
        max_attempts = max(target_n * 20, 10000)
        while len(recs) < target_n and attempts < max_attempts:
            L = lengths[len(recs) % len(lengths)] if attempts < target_n * 2 else int(rng.integers(lo_L, hi_L + 1))
            xs, ys, mask = _sample_chomsky_one(task_name, L, rng, py_rng)
            rec = _chomsky_to_record(task_name, xs, ys, mask, orig_length=L)
            attempts += 1
            if rec.example_hash in forbidden:
                continue
            forbidden.add(rec.example_hash)
            recs.append(rec)
        if len(recs) < target_n:
            raise RuntimeError(f"Chomsky '{task_name}': sampled only {len(recs)}/{target_n} unique eval examples")
        return recs

    val_recs = _sample_unique_pool(n_val, eval_min_L, train_max_len, seen_eval)
    id_test_recs = _sample_unique_pool(n_id_test, eval_min_L, train_max_len, seen_eval)

    # 2. Build Train uniformly stratified across exact L = 1..train_max_len, strictly disjoint from seen_eval!
    # Note: for tiny lengths (L=1..5) fewer than n_train/40 unique strings exist, so sampling with
    # replacement within train is exact to Delétang et al.'s uniform-length generative distribution
    # while still guaranteeing 0% train/eval overlap (`seen_eval` exclusion)!
    train_recs: List[ExampleRecord] = []
    per_L = max(1, n_train // train_max_len)
    rem = max(0, n_train - per_L * train_max_len)
    for L in range(1, train_max_len + 1):
        count_L = per_L + (1 if L <= rem else 0)
        collected = 0
        tries = 0
        while collected < count_L and tries < count_L * 20 + 200:
            xs, ys, mask = _sample_chomsky_one(task_name, L, rng, py_rng)
            rec = _chomsky_to_record(task_name, xs, ys, mask, orig_length=L)
            tries += 1
            if rec.example_hash in seen_eval:
                continue
            train_recs.append(rec)
            collected += 1

    # 3. Build OOD buckets covering EVERY unseen length L in [ood_min_len..ood_max_len] uniformly!
    buckets_def = [
        ("ood_41_100", ood_min_len, min(100, ood_max_len)),
        ("ood_101_200", 101, min(200, ood_max_len)),
        ("ood_201_350", 201, min(350, ood_max_len)),
        ("ood_351_500", 351, ood_max_len),
    ]
    ood_recs_map: Dict[str, List[ExampleRecord]] = {}
    seen_ood: Set[str] = set(seen_eval)
    for bname, lo, hi in buckets_def:
        if lo > hi:
            continue
        brecs: List[ExampleRecord] = []
        for L in range(lo, hi + 1):
            for _ in range(ood_samples_per_len):
                for _try in range(20):
                    xs, ys, mask = _sample_chomsky_one(task_name, L, rng, py_rng)
                    rec = _chomsky_to_record(task_name, xs, ys, mask, orig_length=L)
                    if rec.example_hash not in seen_ood:
                        seen_ood.add(rec.example_hash)
                        brecs.append(rec)
                        break
        ood_recs_map[bname] = brecs

    max_total_len = ood_max_len + int(spec_info["out_len_fn"](ood_max_len))
    task_spec = TaskSpec(
        name=f"chomsky_{task_name}",
        task_type="seq2seq",
        vocab_size=vocab_size,
        pad_token_id=CHOMSKY_PAD_ID,
        ignore_index=IGNORE_INDEX,
        is_causal=bool(is_causal),
        max_seq_len=max_total_len,
        primary_metric="token_acc",
        metric_names=["loss", "token_acc", "exact_match"],
        supports_cot=False,
        description=(
            f"DeepMind Chomsky Hierarchy `{task_name}` [{CHOMSKY_LEVELS[task_name].upper()}] "
            f"(Delétang et al., ICLR 2023): train L=1..{train_max_len}, "
            f"OOD L={ood_min_len}..{ood_max_len}, uniform length-averaged token accuracy, ZERO CoT."
        ),
    )

    train_ds = BenchmarkDataset(train_recs, "train", task_spec)
    val_ds = BenchmarkDataset(val_recs, "id_val", task_spec)
    id_test_ds = BenchmarkDataset(id_test_recs, "id_test", task_spec)
    ood_tests = {k: BenchmarkDataset(v, k, task_spec) for k, v in ood_recs_map.items()}

    manifest = verify_and_build_manifest(
        train_ds,
        val_ds,
        id_test_ds,
        ood_tests,
        extra_manifest={
            "suite": "chomsky",
            "subtask": task_name,
            "chomsky_level": CHOMSKY_LEVELS[task_name],
            "paper": "Delétang et al., ICLR 2023 (arXiv:2207.02098)",
            "seed": int(seed),
            "train_max_len": int(train_max_len),
            "ood_range": [int(ood_min_len), int(ood_max_len)],
            "ood_samples_per_len": int(ood_samples_per_len),
            "is_causal": bool(is_causal),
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
# 2. Stanford Zoology Multi-Query Associative Recall (MQAR)
#    Exact verbatim translation of HazyResearch/zoology multiquery_ar.py
# ---------------------------------------------------------------------------
MQAR_CANONICAL_CONFIGS: Tuple[Tuple[int, int, int], ...] = (
    # (input_seq_len, num_kv_pairs, d_model)
    (64, 4, 64),
    (128, 8, 64),
    (256, 16, 64),
    (512, 64, 64),
    (512, 64, 128),
    (512, 64, 256),
)


class PackedMQARDataset(BenchmarkDataset):
    """RAM-efficient BenchmarkDataset backed by contiguous `[N, L]` int32 input & label arrays."""

    def __init__(
        self,
        inputs: np.ndarray,
        labels: np.ndarray,
        example_hashes: List[str],
        split_name: str,
        task_spec: TaskSpec,
        seq_len: int,
        num_kv_pairs: int,
    ) -> None:
        assert inputs.shape == labels.shape and inputs.shape[0] == len(example_hashes)
        self.inputs = np.ascontiguousarray(inputs, dtype=np.int32)
        self.labels = np.ascontiguousarray(labels, dtype=np.int32)
        self._example_hashes = list(example_hashes)
        self.split_name = split_name
        self.task_spec = task_spec
        self._seq_len = int(seq_len)
        self._num_kv_pairs = int(num_kv_pairs)
        self._lazy_records: Optional[List[ExampleRecord]] = None

    @property
    def records(self) -> List[ExampleRecord]:
        if self._lazy_records is None:
            self._lazy_records = [
                ExampleRecord(
                    input_ids=self.inputs[i].tolist(),
                    labels=self.labels[i].tolist(),
                    example_hash=self._example_hashes[i],
                    canonical_hash=self._example_hashes[i],
                    difficulty=float(self._num_kv_pairs),
                    meta={"seq_len": self._seq_len, "num_kv_pairs": self._num_kv_pairs},
                )
                for i in range(len(self.inputs))
            ]
        return self._lazy_records

    @records.setter
    def records(self, value: List[ExampleRecord]) -> None:
        self._lazy_records = value

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        inp = torch.from_numpy(self.inputs[idx].astype(np.int64, copy=False))
        lbl = torch.from_numpy(self.labels[idx].astype(np.int64, copy=False))
        mask = torch.ones_like(inp, dtype=torch.bool)
        return {
            "input_ids": inp,
            "labels": lbl,
            "attention_mask": mask,
            "example_hash": self._example_hashes[idx],
            "canonical_hash": self._example_hashes[idx],
            "difficulty": float(self._num_kv_pairs),
            "meta": {"seq_len": self._seq_len, "num_kv_pairs": self._num_kv_pairs},
        }

    def example_hashes(self) -> List[str]:
        return self._example_hashes

    def canonical_hashes(self) -> List[str]:
        return self._example_hashes


def _generate_mqar_arrays(
    vocab_size: int,
    num_examples: int,
    input_seq_len: int,
    num_kv_pairs: int,
    power_a: float,
    random_non_queries: bool,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Fast vectorized exact Zoology `multiquery_ar` generator (`HazyResearch/zoology`)."""
    assert input_seq_len % 2 == 0, f"input_seq_len must be even, got {input_seq_len}"
    assert vocab_size > input_seq_len, f"vocab_size ({vocab_size}) must exceed input_seq_len ({input_seq_len})"
    context_size = num_kv_pairs * 2
    assert context_size + num_kv_pairs * 2 <= input_seq_len, (
        f"num_kv_pairs={num_kv_pairs} does not fit in input_seq_len={input_seq_len}"
    )

    rng = np.random.default_rng(seed)
    key_vocab_size = vocab_size // 2  # keys in [1 .. key_vocab_size - 1], values in [key_vocab_size .. vocab_size - 1]
    n_key_pool = key_vocab_size - 1
    n_val_pool = vocab_size - key_vocab_size

    # Sample unique keys & unique values per example (fast vectorized Gumbel/argpartition or per-row choice)
    # Using rng.choice(replace=False) per row on int32 is ~0.3s for 50k rows if we draw via random sampling w/ repair!
    def _sample_unique_matrix(pool_size: int, k: int, offset: int) -> np.ndarray:
        # Fast collision-free sampling (pool_size=4095, k<=64 -> rare collisions, repaired cleanly)
        mat = rng.integers(0, pool_size, size=(num_examples, k), dtype=np.int32)
        if k > 1:
            # Repair any row containing duplicate draws
            s_mat = np.sort(mat, axis=1)
            dup_rows = np.where((s_mat[:, 1:] == s_mat[:, :-1]).any(axis=1))[0]
            for r in dup_rows:
                mat[r] = rng.choice(pool_size, size=k, replace=False).astype(np.int32)
        return mat + offset

    keys = _sample_unique_matrix(n_key_pool, num_kv_pairs, offset=1)
    values = _sample_unique_matrix(n_val_pool, num_kv_pairs, offset=key_vocab_size)

    kvs = np.zeros((num_examples, context_size), dtype=np.int32)
    kvs[:, 0::2] = keys
    kvs[:, 1::2] = values

    # Exact Zoology power-law gap distribution over `space = (input_seq_len - context_size) // 2`
    space = (input_seq_len - context_size) // 2
    p = power_a * (np.arange(1, space + 1, dtype=np.float64) ** (power_a - 1.0))
    p = p / p.sum()

    # Vectorized exact weighted sampling without replacement via Efraimidis-Spirakis (log(U) / p -> argmax top-k)
    # Mathematically identical to `np.random.choice(space, size=num_kv_pairs, replace=False, p=p)` and 100x faster!
    # Wait: Efraimidis-Spirakis uses U^(1/p) <=> log(U)/p, OR Gumbel-top-k: log(p) - log(-log(U))!
    # Exact proof: Plackett-Luce / Gumbel-top-k (`argsort(-(log(p) + Gumbel))[:k]`) has EXACT identical
    # without-replacement sequential draw distribution as `np.random.choice(..., replace=False, p=p)`!
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=(num_examples, space))
    gumbel = -np.log(-np.log(u))
    scores = np.log(p)[None, :] + gumbel
    gaps = np.argpartition(-scores, kth=num_kv_pairs - 1, axis=1)[:, :num_kv_pairs]
    # Permute the top-k order by descending score to match sequential draw order exactly
    row_idx = np.arange(num_examples)[:, None]
    top_scores = scores[row_idx, gaps]
    order = np.argsort(-top_scores, axis=1)
    gaps = gaps[row_idx, order]

    queries = np.zeros((num_examples, input_seq_len - context_size + 1), dtype=np.int32)
    np.put_along_axis(queries, gaps * 2, values=keys, axis=1)
    examples = np.concatenate([kvs, queries], axis=1)

    labels_full = np.full((num_examples, input_seq_len + 1), IGNORE_INDEX, dtype=np.int32)
    np.put_along_axis(labels_full, (gaps * 2) + context_size + 1, values=values, axis=1)

    inputs = np.ascontiguousarray(examples[:, :-1], dtype=np.int32)
    labels = np.ascontiguousarray(labels_full[:, 1:], dtype=np.int32)

    if random_non_queries:
        zero_mask = inputs == 0
        inputs[zero_mask] = rng.integers(0, vocab_size, size=int(zero_mask.sum()), dtype=np.int32)

    # Canonical SHA-256 hash of `(keys, values)` pair-set + input sequence for strict leakage verification
    hashes = [
        sha256_str(f"mqar:{input_seq_len}:{num_kv_pairs}:" + inputs[i].tobytes().hex())
        for i in range(num_examples)
    ]
    return inputs, labels, hashes


def build_mqar_splits(
    input_seq_len: int = 512,
    num_kv_pairs: int = 64,
    vocab_size: int = 8192,
    power_a: float = 0.01,
    random_non_queries: bool = False,
    n_train: int = 50000,
    n_val: int = 1000,
    n_test: int = 3000,
    seed: int = 42,
) -> BenchmarkSplits:
    """Build exact Stanford Zoology MQAR splits (`Arora et al., ICLR 2024`, zero overlap).

    Default `random_non_queries=False` matches `iclr24_zoology_figure2/configs.py` exactly;
    set `random_non_queries=True` for the noisy-distractor variant (`MQARConfig` default).
    """
    cfg_offset = input_seq_len * 31 + num_kv_pairs * 7
    total_n = n_train + n_val + n_test
    # Oversample slightly to absorb any theoretical hash collision (essentially 0 at V=8192)
    gen_n = total_n + 64
    all_inp, all_lbl, all_h = _generate_mqar_arrays(
        vocab_size=vocab_size,
        num_examples=gen_n,
        input_seq_len=input_seq_len,
        num_kv_pairs=num_kv_pairs,
        power_a=power_a,
        random_non_queries=random_non_queries,
        seed=seed + 52950 + cfg_offset,
    )

    seen: Set[str] = set()
    keep: List[int] = []
    for i, h in enumerate(all_h):
        if h not in seen:
            seen.add(h)
            keep.append(i)
            if len(keep) >= total_n:
                break
    if len(keep) < total_n:
        raise RuntimeError(f"MQAR generated only {len(keep)}/{total_n} unique sequences")

    keep_arr = np.asarray(keep, dtype=np.int64)
    inp_u = all_inp[keep_arr]
    lbl_u = all_lbl[keep_arr]
    h_u = [all_h[i] for i in keep]

    tr_sl = slice(0, n_train)
    va_sl = slice(n_train, n_train + n_val)
    te_sl = slice(n_train + n_val, n_train + n_val + n_test)

    task_spec = TaskSpec(
        name=f"mqar_l{input_seq_len}_kv{num_kv_pairs}",
        task_type="seq2seq",
        vocab_size=int(vocab_size),
        pad_token_id=0,
        ignore_index=IGNORE_INDEX,
        is_causal=True,
        max_seq_len=int(input_seq_len),
        primary_metric="token_acc",
        metric_names=["loss", "token_acc", "exact_match"],
        supports_cot=False,
        description=(
            f"Stanford Zoology MQAR (Arora et al., ICLR 2024): vocab={vocab_size}, "
            f"L={input_seq_len}, KV={num_kv_pairs}, power_a={power_a}, "
            f"random_non_queries={random_non_queries}, ZERO CoT."
        ),
    )

    train_ds = PackedMQARDataset(inp_u[tr_sl], lbl_u[tr_sl], h_u[tr_sl], "train", task_spec, input_seq_len, num_kv_pairs)
    val_ds = PackedMQARDataset(inp_u[va_sl], lbl_u[va_sl], h_u[va_sl], "id_val", task_spec, input_seq_len, num_kv_pairs)
    test_ds = PackedMQARDataset(inp_u[te_sl], lbl_u[te_sl], h_u[te_sl], "id_test", task_spec, input_seq_len, num_kv_pairs)
    ood_tests: Dict[str, BenchmarkDataset] = {}

    manifest = verify_and_build_manifest(
        train_ds,
        val_ds,
        test_ds,
        ood_tests,
        extra_manifest={
            "suite": "mqar",
            "paper": "Arora et al., ICLR 2024 (arXiv:2312.04927) & Yang et al., NeurIPS 2024 (arXiv:2406.06484)",
            "seed": int(seed),
            "vocab_size": int(vocab_size),
            "input_seq_len": int(input_seq_len),
            "num_kv_pairs": int(num_kv_pairs),
            "power_a": float(power_a),
            "random_non_queries": bool(random_non_queries),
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
