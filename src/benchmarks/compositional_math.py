"""Benchmark 4: Compositional Math — Nested Modular Arithmetic & Multi-Digit Carry Chains.

Supports TWO clean algorithmic sub-tasks, BOTH with strict ZERO-CoT default (`format="latent"`)
AND an opt-in Explicit Chain-of-Thought data view (`format="cot"`) strictly isolated for the
Standard Transformer + Explicit-CoT comparator baseline:

1. `subtask="mod_expr"` (default):
   Nested modular arithmetic expression tree evaluation modulo prime P=97 (`+`, `-`, `*`).
   - Train AST depth: 1..3; ID-Val/Test: depth 3; OOD-Test: depths 4, 5, 6.
   - Balanced residue target distribution over 0..96 (chance = 1.03%).
   - Pure-latent format: `<expr> =` -> single final residue at `=` (`is_causal=True`, 0 CoT tokens).
   - Opt-in CoT format: `<expr> = <bottom-up reduction steps> ; ANS <val> <EOS>`.

2. `subtask="carry_add"`:
   Multi-digit decimal addition with long carry chains (50% uniform + 50% hard carry-ripple chains).
   - Train: 2..4 digits; ID-Val/Test: 4 digits; OOD-Test: 6-digit, 8-digit.
   - Primary metric: Full-Number Exact Match (all K+1 output digits exact).
   - Pure-latent format: aligned MSB->LSB digit-pair tokens `[(0,0), (a_1,b_1), ..., (a_K,b_K)]`
     predicting all K+1 sum digits in parallel (`is_causal=False`, 0 CoT tokens).
   - Opt-in CoT format: autoregressive `a_1..a_K + b_1..b_K = <LSB-to-MSB carry trace> ; ANS s_0..s_K <EOS>`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from src.benchmarks.base import (
    BenchmarkDataset,
    BenchmarkSplits,
    ExampleRecord,
    sha256_str,
    verify_and_build_manifest,
)
from src.common import IGNORE_INDEX, TaskSpec

# ---------------------------------------------------------------------------
# Subtask A: Nested Modular Arithmetic Expression Trees (mod 97)
# ---------------------------------------------------------------------------
MOD_PRIME = 97
MOD_PAD = 0
MOD_BOS = 1
MOD_EOS = 2
MOD_LPAREN = 3
MOD_RPAREN = 4
MOD_PLUS = 5
MOD_MINUS = 6
MOD_MUL = 7
MOD_EQ = 8
MOD_SEMI = 9
MOD_ANS = 10
MOD_NUM_OFFSET = 11
MOD_VOCAB_SIZE = MOD_NUM_OFFSET + MOD_PRIME  # 108

_OP_TOK = {"+": MOD_PLUS, "-": MOD_MINUS, "*": MOD_MUL}


@dataclass
class ExprNode:
    val: int
    depth: int
    op: Optional[str] = None
    left: Optional["ExprNode"] = None
    right: Optional["ExprNode"] = None

    def to_tokens(self) -> List[int]:
        if self.op is None:
            return [MOD_NUM_OFFSET + self.val]
        assert self.left is not None and self.right is not None
        return [MOD_LPAREN] + self.left.to_tokens() + [_OP_TOK[self.op]] + self.right.to_tokens() + [MOD_RPAREN]

    def to_canonical_str(self) -> str:
        if self.op is None:
            return str(self.val)
        assert self.left is not None and self.right is not None
        return f"({self.left.to_canonical_str()}{self.op}{self.right.to_canonical_str()})"

    def cot_steps(self) -> List[List[int]]:
        """Bottom-up post-order evaluation steps for Explicit-CoT comparator only."""
        if self.op is None:
            return []
        assert self.left is not None and self.right is not None
        steps = self.left.cot_steps() + self.right.cot_steps()
        step_toks = [
            MOD_NUM_OFFSET + self.left.val,
            _OP_TOK[self.op],
            MOD_NUM_OFFSET + self.right.val,
            MOD_EQ,
            MOD_NUM_OFFSET + self.val,
        ]
        steps.append(step_toks)
        return steps


def _gen_expr(
    exact_depth: int,
    rng: np.random.Generator,
    max_branch_budget: int = 12,
) -> ExprNode:
    """Generate a random modular arithmetic tree of EXACT nesting depth `exact_depth`
    while keeping total sequence length compact even at depth 6."""
    if exact_depth == 0:
        # Avoid excessive 0s when multiplied, still uniform over 0..96
        v = int(rng.integers(0, MOD_PRIME))
        return ExprNode(val=v, depth=0)

    op = ("+", "-", "*")[int(rng.integers(0, 3))]
    # Ensure at least one child achieves exact_depth - 1; cap sibling depth so tree stays <= ~110 tokens
    if exact_depth == 1:
        dl, dr = 0, 0
    else:
        other_max = min(exact_depth - 1, max(0, max_branch_budget - exact_depth))
        other_d = int(rng.integers(0, other_max + 1)) if other_max > 0 else 0
        if rng.random() < 0.5:
            dl, dr = exact_depth - 1, other_d
        else:
            dl, dr = other_d, exact_depth - 1

    half_budget = max(2, max_branch_budget - 1)
    left = _gen_expr(dl, rng, max_branch_budget=half_budget)
    right = _gen_expr(dr, rng, max_branch_budget=max(1, half_budget // 2))

    if op == "+":
        val = (left.val + right.val) % MOD_PRIME
    elif op == "-":
        val = (left.val - right.val) % MOD_PRIME
    else:
        val = (left.val * right.val) % MOD_PRIME
    return ExprNode(val=val, depth=exact_depth, op=op, left=left, right=right)


def _generate_mod_split(
    n_samples: int,
    depths: Sequence[int],
    rng: np.random.Generator,
    seen_hashes: Set[str],
    fmt: str = "latent",
) -> List[ExampleRecord]:
    records: List[ExampleRecord] = []
    depth_list = list(depths)
    # Keep target distribution balanced (prevent '*' by 0 bias)
    counts = np.zeros(MOD_PRIME, dtype=np.int64)
    max_per_bucket = max(12, int(np.ceil(1.25 * n_samples / MOD_PRIME)) + 4)

    idx = 0
    while len(records) < n_samples:
        d = depth_list[idx % len(depth_list)]
        node = _gen_expr(d, rng, max_branch_budget=10)
        if counts[node.val] >= max_per_bucket and rng.random() < 0.9:
            continue
        cstr = f"mod97:{node.to_canonical_str()}"
        h = sha256_str(cstr)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        counts[node.val] += 1

        prompt = node.to_tokens() + [MOD_EQ]
        if fmt == "latent":
            input_ids = prompt
            labels = [IGNORE_INDEX] * (len(prompt) - 1) + [MOD_NUM_OFFSET + node.val]
            cot_len = 0
        elif fmt == "cot":
            cot_toks: List[int] = []
            for s in node.cot_steps():
                cot_toks.extend(s)
                cot_toks.append(MOD_SEMI)
            cot_toks.extend([MOD_ANS, MOD_NUM_OFFSET + node.val, MOD_EOS])
            full = prompt + cot_toks
            # Autoregressive shifted next-token prediction; supervise CoT + ANS only
            input_ids = full[:-1]
            labels = [IGNORE_INDEX] * (len(prompt) - 1) + full[len(prompt) :]
            cot_len = len(cot_toks)
        else:
            raise ValueError(f"Unknown format='{fmt}'; expected 'latent' or 'cot'")

        records.append(
            ExampleRecord(
                input_ids=input_ids,
                labels=labels,
                example_hash=h,
                canonical_hash=h,
                difficulty=float(d),
                meta={
                    "depth": d,
                    "answer": node.val,
                    "format": fmt,
                    "cot_tokens": cot_len,
                },
            )
        )
        idx += 1
    return records


# ---------------------------------------------------------------------------
# Subtask B: Multi-Digit Carry-Chain Addition (Full-Number Exact Match)
# ---------------------------------------------------------------------------
ADD_PAD = 0
ADD_BOS = 1
ADD_EOS = 2
ADD_PLUS = 3
ADD_EQ = 4
ADD_ANS = 5
ADD_SEMI = 6
ADD_C0 = 7
ADD_C1 = 8
ADD_DIGIT_OFFSET = 10   # 10..19 -> digits 0..9
ADD_PAIR_OFFSET = 20    # 20..119 -> digit pair (a, b) = 20 + 10*a + b
ADD_VOCAB_SIZE = 120


def _sample_add_pair(k_digits: int, rng: np.random.Generator, hard_carry: bool) -> Tuple[int, int, int]:
    """Sample two k-digit non-negative integers `(a, b)` and max carry-chain length."""
    if not hard_carry:
        low = 10 ** (k_digits - 1) if k_digits > 1 else 0
        high = 10 ** k_digits
        a = int(rng.integers(low, high))
        b = int(rng.integers(low, high))
    else:
        # Construct an explicit carry ripple of length L_carry in [max(2, k-2)..k]
        a_digs = rng.integers(0, 10, size=k_digits).tolist()
        b_digs = rng.integers(0, 10, size=k_digits).tolist()
        if k_digits > 1:
            a_digs[0] = int(rng.integers(1, 10))
            b_digs[0] = int(rng.integers(1, 10))
        chain_len = int(rng.integers(max(2, k_digits - 1), k_digits + 1))
        # Trigger position from LSB
        start_lsb = int(rng.integers(0, max(1, k_digits - chain_len + 1)))
        # Trigger carry at start_lsb: a + b >= 10
        p_trig = k_digits - 1 - start_lsb
        da = int(rng.integers(1, 10))
        db = int(rng.integers(10 - da, 10))
        a_digs[p_trig], b_digs[p_trig] = da, db
        # Propagate via a + b == 9 (or >= 9) across chain_len - 1 higher positions
        for offset in range(1, chain_len):
            pos = p_trig - offset
            if pos < 0:
                break
            da = int(rng.integers(0 if pos > 0 else 1, 10))
            db = 9 - da
            if pos == 0 and db == 0:
                da = int(rng.integers(1, 9))
                db = 9 - da
            a_digs[pos], b_digs[pos] = da, db
        a = int("".join(map(str, a_digs)))
        b = int("".join(map(str, b_digs)))

    # Compute exact max carry chain length
    carry = 0
    cur_chain = 0
    max_chain = 0
    aa, bb = a, b
    for _ in range(k_digits):
        s = (aa % 10) + (bb % 10) + carry
        carry = s // 10
        if carry:
            cur_chain += 1
            if cur_chain > max_chain:
                max_chain = cur_chain
        else:
            cur_chain = 0
        aa //= 10
        bb //= 10
    return a, b, max_chain


def _generate_add_split(
    n_samples: int,
    digit_counts: Sequence[int],
    rng: np.random.Generator,
    seen_hashes: Set[str],
    fmt: str = "latent",
) -> List[ExampleRecord]:
    records: List[ExampleRecord] = []
    d_list = list(digit_counts)
    # Weight digit counts proportionally to available pair cardinality (2-digit has only 4095 unordered pairs)
    raw_weights = np.array([min(10.0 ** (2 * k - 1), 1e6) for k in d_list], dtype=np.float64)
    # Keep small digits represented (~5-10% for k=2) without ever exhausting them
    if len(d_list) > 1:
        raw_weights = np.sqrt(raw_weights)
    probs = raw_weights / raw_weights.sum()

    idx = 0
    max_attempts = max(50000, n_samples * 25)
    attempts = 0
    while len(records) < n_samples and attempts < max_attempts:
        attempts += 1
        k = int(rng.choice(d_list, p=probs))
        hard_carry = (idx % 2 == 1)
        a, b, max_chain = _sample_add_pair(k, rng, hard_carry=hard_carry)
        # Canonicalize unordered pair (min(a,b), max(a,b)) so a+b and b+a cannot leak across splits!
        lo, hi = (a, b) if a <= b else (b, a)
        ex_h = sha256_str(f"add:{k}:{a}+{b}")
        can_h = sha256_str(f"add_canon:{k}:{lo}+{hi}")
        if ex_h in seen_hashes or can_h in seen_hashes:
            continue
        seen_hashes.add(ex_h)
        seen_hashes.add(can_h)

        a_str = str(a).zfill(k)
        b_str = str(b).zfill(k)
        s_str = str(a + b).zfill(k + 1)

        if fmt == "latent":
            # Aligned MSB->LSB digit-pair tokens with leading (0, 0) carry overflow slot
            input_ids = [ADD_PAIR_OFFSET + 0] + [
                ADD_PAIR_OFFSET + 10 * int(da) + int(db) for da, db in zip(a_str, b_str)
            ]
            labels = [ADD_DIGIT_OFFSET + int(ds) for ds in s_str]
            cot_len = 0
        elif fmt == "cot":
            prompt = (
                [ADD_DIGIT_OFFSET + int(c) for c in a_str]
                + [ADD_PLUS]
                + [ADD_DIGIT_OFFSET + int(c) for c in b_str]
                + [ADD_EQ]
            )
            cot_toks: List[int] = []
            carry = 0
            for pos in range(k - 1, -1, -1):
                tot = int(a_str[pos]) + int(b_str[pos]) + carry
                dig = tot % 10
                carry = tot // 10
                cot_toks.extend([ADD_DIGIT_OFFSET + dig, ADD_C1 if carry else ADD_C0, ADD_SEMI])
            cot_toks.extend([ADD_ANS] + [ADD_DIGIT_OFFSET + int(c) for c in s_str] + [ADD_EOS])
            full = prompt + cot_toks
            input_ids = full[:-1]
            labels = [IGNORE_INDEX] * (len(prompt) - 1) + full[len(prompt) :]
            cot_len = len(cot_toks)
        else:
            raise ValueError(f"Unknown format='{fmt}'; expected 'latent' or 'cot'")

        records.append(
            ExampleRecord(
                input_ids=input_ids,
                labels=labels,
                example_hash=ex_h,
                canonical_hash=can_h,
                difficulty=float(k) + 0.1 * float(max_chain),
                meta={
                    "digits": k,
                    "a": a,
                    "b": b,
                    "sum": a + b,
                    "max_carry_chain": max_chain,
                    "format": fmt,
                    "cot_tokens": cot_len,
                },
            )
        )
        idx += 1
    return records


def build_compositional_math_splits(
    seed: int = 42,
    subtask: str = "mod_expr",  # "mod_expr" or "carry_add"
    format: str = "latent",     # "latent" (default, ZERO CoT) or "cot" (CoT comparator ONLY)
    n_train: int = 16000,
    n_val: int = 1000,
    n_test: int = 1000,
    n_ood: int = 1000,
) -> BenchmarkSplits:
    """Build deterministic compositional math splits with strict depth/digit OOD separation."""
    if subtask not in ("mod_expr", "carry_add"):
        raise ValueError(f"subtask must be 'mod_expr' or 'carry_add', got '{subtask}'")
    if format not in ("latent", "cot"):
        raise ValueError(f"format must be 'latent' or 'cot', got '{format}'")

    seen_hashes: Set[str] = set()
    tag = "" if format == "latent" else "[EXPLICIT-COT]"

    if subtask == "mod_expr":
        train_depths = (1, 2, 3)
        id_depths = (3,)
        ood_map = {"ood_depth4": (4,), "ood_depth5": (5,), "ood_depth6": (6,)}
        task_spec = TaskSpec(
            name=f"compositional_math{tag}",
            task_type="seq_classification" if format == "latent" else "seq_to_seq",
            vocab_size=MOD_VOCAB_SIZE,
            pad_token_id=MOD_PAD,
            ignore_index=IGNORE_INDEX,
            is_causal=True,
            max_seq_len=256 if format == "cot" else 160,
            primary_metric="exact_match",
            metric_names=["loss", "token_acc", "exact_match"],
            supports_cot=True,
            description=(
                f"Nested modular arithmetic mod {MOD_PRIME} (format={format}). "
                f"Train depth 1..3, ID depth 3, OOD depths 4..6."
            ),
        )
        train_recs = _generate_mod_split(n_train, train_depths, np.random.default_rng(seed + 101), seen_hashes, format)
        val_recs = _generate_mod_split(n_val, id_depths, np.random.default_rng(seed + 202), seen_hashes, format)
        test_recs = _generate_mod_split(n_test, id_depths, np.random.default_rng(seed + 303), seen_hashes, format)
        ood_recs_map = {
            k: _generate_mod_split(n_ood, ds, np.random.default_rng(seed + 700 + i * 53), seen_hashes, format)
            for i, (k, ds) in enumerate(ood_map.items())
        }
        extra = {
            "seed": seed,
            "subtask": subtask,
            "format": format,
            "mod_prime": MOD_PRIME,
            "train_depths": list(train_depths),
            "ood_depths": {k: list(v) for k, v in ood_map.items()},
        }
    else:
        train_digits = (2, 3, 4)
        id_digits = (4,)
        ood_map = {"ood_6digit": (6,), "ood_8digit": (8,)}
        task_spec = TaskSpec(
            name=f"compositional_math_carry_add{tag}",
            task_type="seq_to_seq",
            vocab_size=ADD_VOCAB_SIZE,
            pad_token_id=ADD_PAD,
            ignore_index=IGNORE_INDEX,
            is_causal=(format == "cot"),
            max_seq_len=96 if format == "cot" else 16,
            primary_metric="exact_match",
            metric_names=["loss", "token_acc", "exact_match"],
            supports_cot=True,
            description=(
                f"Multi-digit carry-chain addition (format={format}, Full-Number Exact Match). "
                f"Train 2..4 digits, ID 4 digits, OOD 6 & 8 digits."
            ),
        )
        train_recs = _generate_add_split(n_train, train_digits, np.random.default_rng(seed + 101), seen_hashes, format)
        val_recs = _generate_add_split(n_val, id_digits, np.random.default_rng(seed + 202), seen_hashes, format)
        test_recs = _generate_add_split(n_test, id_digits, np.random.default_rng(seed + 303), seen_hashes, format)
        ood_recs_map = {
            k: _generate_add_split(n_ood, ds, np.random.default_rng(seed + 700 + i * 53), seen_hashes, format)
            for i, (k, ds) in enumerate(ood_map.items())
        }
        extra = {
            "seed": seed,
            "subtask": subtask,
            "format": format,
            "train_digits": list(train_digits),
            "ood_digits": {k: list(v) for k, v in ood_map.items()},
        }

    train_ds = BenchmarkDataset(train_recs, "train", task_spec)
    val_ds = BenchmarkDataset(val_recs, "id_val", task_spec)
    test_ds = BenchmarkDataset(test_recs, "id_test", task_spec)
    ood_tests = {k: BenchmarkDataset(v, k, task_spec) for k, v in ood_recs_map.items()}

    manifest = verify_and_build_manifest(train_ds, val_ds, test_ds, ood_tests, extra_manifest=extra)
    return BenchmarkSplits(
        task_spec=task_spec,
        train=train_ds,
        id_val=val_ds,
        id_test=test_ds,
        ood_tests=ood_tests,
        manifest=manifest,
    )
