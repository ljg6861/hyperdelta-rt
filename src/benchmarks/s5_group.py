"""Benchmark 1 (v3.1): Factored 5-Position S_5 Group Action Composition (NC^1-complete).

Fixed-depth TC^0 transformers cannot solve iterated word composition in the
non-solvable symmetric group S_5 (|S_5| = 120) as action word length scales OOD.

Protocol compliance (docs/EVAL_PROTOCOL.md Sec 2.1.1 & Consensus #148/#216/#245):
- Every permutation pi in S_5 is represented explicitly as its 5-tuple (pi(0), ..., pi(4))
  over {0, 1, 2, 3, 4}, preserving exact |S_5| = 120 cardinality & NC^1-completeness
  (Barrington's Theorem) while reducing the elementary transition table 24x (5 x 8 = 40
  coordinate actions vs 960 opaque IDs -> 120x higher transition SNR!).
- Pure-Latent Default (`format="latent"`, ZERO Chain-of-Thought, `VOCAB_SIZE = 20`):
    0       = PAD_ID
    1       = SEP_ID
    2..6    = ELEM_OFFSET + {0..4}  (permutation coordinate values, never PAD=0)
    7..14   = GEN_OFFSET  + {0..7}  (8 non-solvable generators of S_5: 4 odd + 4 even)
    15..19  = ANS_OFFSET  + {0..4}  (5 fixed final query slots ANS_0..ANS_4)
  Input (`is_causal=True`, length L + 11, max 43 at OOD L=32):
    [p_0, p_1, p_2, p_3, p_4, SEP, g_1, ..., g_L, ANS_0, ANS_1, ANS_2, ANS_3, ANS_4]
  Output (`supervision="final"`, strict 5 supervised final slots):
    labels = [-100] * (L + 6) + [ELEM_OFFSET + pi(0), ..., ELEM_OFFSET + pi(4)]
  Zero teacher forcing, zero target tokens in input_ids, zero filler tokens, ZERO CoT!
  Primary metric = strict Whole-Permutation Exact Match (exact chance = 1/120 = 0.833%).
- Opt-In Explicit-CoT Comparator (`format="cot"`, STRICTLY for `standard_cot`, `VOCAB_SIZE_COT = 24`):
    20 = COT_EQ, 21 = COT_SEMI, 22 = COT_ANS, 23 = COT_EOS
  Autoregressive shifted next-token sequence:
    [p_0..p_4, SEP, g_1..g_L, COT_EQ, s_1[0..4], COT_SEMI, ..., COT_ANS, s_L[0..4], COT_EOS]
  Evaluated unassisted via `StandardTransformer.generate()`, measuring exact Whole-Perm EM,
  generated CoT tokens, KV-cached decode FLOPs, and wall-clock latency!
- Stratified v3.1 Splits (`n_train = 24,000`, 0 duplicates, 0 cross-split overlap):
    Train:     960 L=1 (100% of 120 x 8 Cayley edges) + 3,040 L=2 + 4,000 L=3 + 4,000 L=4
               + 12,000 L=5..8 (3,000 each of L=5, 6, 7, 8).
    ID-Val:    1,000 stratified across L=4..8 (200 each -> tracks active learning cleanly
               during LR sweeps & checkpointing without the L=12 uniform-guessing trap).
    ID-Test:   1,000 at L=8 (near-uniform TVD < 0.045, zero s0 shortcut).
    OOD-Tests: 1,000 each at L=12, 16, 24, 32 (1.5x-4.0x OOD length, TVD <= 0.008).
"""

from __future__ import annotations

import itertools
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

# Pure-latent vocab layout (VOCAB_SIZE = 20)
PAD_ID = 0
SEP_ID = 1
ELEM_OFFSET = 2   # 2..6   -> permutation values 0..4
GEN_OFFSET = 7    # 7..14  -> 8 generators g_0..g_7
ANS_OFFSET = 15   # 15..19 -> 5 fixed query slots ANS_0..ANS_4
VOCAB_SIZE = 20

# Opt-in Explicit-CoT control tokens (STRICTLY for `format="cot"`, VOCAB_SIZE_COT = 24)
COT_EQ = 20
COT_SEMI = 21
COT_ANS = 22
COT_EOS = 23
VOCAB_SIZE_COT = 24

S5_ORDER = 120

# 8-generator non-solvable generating set G of S_5 (4 odd + 4 even, <G> = S_5):
# - 4 adjacent transpositions: (0 1), (1 2), (2 3), (3 4)
# - 2 five-cycles:             (0 1 2 3 4), (4 3 2 1 0)
# - 2 three-cycles:            (0 1 2), (2 3 4)
S5_GENERATOR_PERMS: Tuple[Tuple[int, ...], ...] = (
    (1, 0, 2, 3, 4),  # 0: (0 1)
    (0, 2, 1, 3, 4),  # 1: (1 2)
    (0, 1, 3, 2, 4),  # 2: (2 3)
    (0, 1, 2, 4, 3),  # 3: (3 4)
    (1, 2, 3, 4, 0),  # 4: (0 1 2 3 4)
    (4, 0, 1, 2, 3),  # 5: (4 3 2 1 0)
    (1, 2, 0, 3, 4),  # 6: (0 1 2)
    (0, 1, 3, 4, 2),  # 7: (2 3 4)
)


def _build_s5_table() -> Tuple[List[Tuple[int, ...]], np.ndarray, Tuple[int, ...]]:
    perms = list(itertools.permutations(range(5)))
    perm_to_idx = {p: i for i, p in enumerate(perms)}
    mult = np.zeros((S5_ORDER, S5_ORDER), dtype=np.int32)
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            # Composition (a o b)(x) = a[b[x]]
            c = (a[b[0]], a[b[1]], a[b[2]], a[b[3]], a[b[4]])
            mult[i, j] = perm_to_idx[c]
    gen_ids = tuple(perm_to_idx[p] for p in S5_GENERATOR_PERMS)
    return perms, mult, gen_ids


S5_PERMS, S5_MULT, S5_GENERATORS = _build_s5_table()
S5_GEN_ARRAY = np.asarray(S5_GENERATORS, dtype=np.int32)


def compose_word(word: Sequence[int]) -> List[int]:
    """Return prefix products [w_0, w_0 o w_1, ..., w_0 o ... o w_{k-1}] over S_5 indices."""
    prefixes: List[int] = []
    acc = int(word[0])
    prefixes.append(acc)
    for g in word[1:]:
        acc = int(S5_MULT[acc, int(g)])
        prefixes.append(acc)
    return prefixes


def _action_to_record(
    s0_idx: int,
    gen_local_indices: Sequence[int],
    fmt: str = "latent",
) -> ExampleRecord:
    """Build a factored 5-position S_5 ExampleRecord for `[s_0, g_1, ..., g_L]`."""
    L = len(gen_local_indices)
    s0_perm = S5_PERMS[int(s0_idx)]

    acc = int(s0_idx)
    inter_states: List[Tuple[int, ...]] = []
    for gi in gen_local_indices:
        acc = int(S5_MULT[acc, int(S5_GENERATORS[int(gi)])])
        inter_states.append(S5_PERMS[acc])
    final_perm = inter_states[-1]

    # Exact problem-instance hash (identical across `latent` and `cot` views!)
    key = f"s5v3:{s0_idx}:" + ",".join(map(str, gen_local_indices))
    h = sha256_str(key)

    if fmt == "latent":
        input_ids = (
            [ELEM_OFFSET + x for x in s0_perm]
            + [SEP_ID]
            + [GEN_OFFSET + int(gi) for gi in gen_local_indices]
            + [ANS_OFFSET + j for j in range(5)]
        )
        labels = [IGNORE_INDEX] * (L + 6) + [ELEM_OFFSET + x for x in final_perm]
        cot_len = 0
    elif fmt == "cot":
        prompt = (
            [ELEM_OFFSET + x for x in s0_perm]
            + [SEP_ID]
            + [GEN_OFFSET + int(gi) for gi in gen_local_indices]
            + [COT_EQ]
        )
        cot_toks: List[int] = []
        for st in inter_states[:-1]:
            cot_toks.extend(ELEM_OFFSET + x for x in st)
            cot_toks.append(COT_SEMI)
        cot_toks.append(COT_ANS)
        cot_toks.extend(ELEM_OFFSET + x for x in final_perm)
        cot_toks.append(COT_EOS)

        full = prompt + cot_toks
        # Standard causal shifted next-token prediction; supervise CoT + ANS + EOS only
        input_ids = full[:-1]
        labels = [IGNORE_INDEX] * (len(prompt) - 1) + full[len(prompt) :]
        cot_len = len(cot_toks)
    else:
        raise ValueError(f"Unknown format='{fmt}'; expected 'latent' or 'cot'")

    return ExampleRecord(
        input_ids=input_ids,
        labels=labels,
        example_hash=h,
        canonical_hash=h,
        difficulty=float(L),
        meta={
            "length": int(L),
            "seq_len": int(len(input_ids)),
            "s0": int(s0_idx),
            "target_elem": int(acc),
            "target_perm": list(final_perm),
            "format": fmt,
            "cot_tokens": int(cot_len),
        },
    )


def _sample_action_words(
    n_samples: int,
    lengths: Sequence[int],
    rng: np.random.Generator,
    seen_hashes: Set[str],
    fmt: str = "latent",
) -> List[ExampleRecord]:
    """Sample unique `[s_0, g_1, ..., g_L]` factored S_5 records."""
    if n_samples <= 0:
        return []
    records: List[ExampleRecord] = []
    lengths_arr = np.asarray(lengths, dtype=np.int32)
    n_gens = len(S5_GENERATORS)

    # Exact fast enumeration path when L=1 or large L=2 is requested
    if len(lengths_arr) == 1 and int(lengths_arr[0]) == 1:
        all_pairs = [(s0, gi) for s0 in range(S5_ORDER) for gi in range(n_gens)]
        order = rng.permutation(len(all_pairs))
        for idx in order:
            if len(records) >= n_samples:
                break
            s0, gi = all_pairs[int(idx)]
            rec = _action_to_record(s0, (gi,), fmt=fmt)
            if rec.example_hash in seen_hashes:
                continue
            seen_hashes.add(rec.example_hash)
            records.append(rec)
        return records

    if len(lengths_arr) == 1 and int(lengths_arr[0]) == 2 and n_samples > 1500:
        all_triples = [
            (s0, g1, g2)
            for s0 in range(S5_ORDER)
            for g1 in range(n_gens)
            for g2 in range(n_gens)
        ]
        order = rng.permutation(len(all_triples))
        for idx in order:
            if len(records) >= n_samples:
                break
            s0, g1, g2 = all_triples[int(idx)]
            rec = _action_to_record(s0, (g1, g2), fmt=fmt)
            if rec.example_hash in seen_hashes:
                continue
            seen_hashes.add(rec.example_hash)
            records.append(rec)
        return records

    while len(records) < n_samples:
        L = int(rng.choice(lengths_arr))
        s0 = int(rng.integers(0, S5_ORDER))
        gen_local = rng.integers(0, n_gens, size=L).tolist()
        rec = _action_to_record(s0, gen_local, fmt=fmt)
        if rec.example_hash in seen_hashes:
            continue
        seen_hashes.add(rec.example_hash)
        records.append(rec)
    return records


def _sample_stratified_lengths(
    n_samples: int,
    lengths: Sequence[int],
    rng: np.random.Generator,
    seen_hashes: Set[str],
    fmt: str = "latent",
) -> List[ExampleRecord]:
    """Sample evenly across `lengths` (exact per-length counts) then shuffle."""
    len_list = [int(x) for x in lengths]
    if not len_list or n_samples <= 0:
        return []
    base = n_samples // len(len_list)
    rem = n_samples % len(len_list)
    recs: List[ExampleRecord] = []
    for i, L in enumerate(len_list):
        cnt = base + (1 if i < rem else 0)
        recs.extend(_sample_action_words(cnt, [L], rng, seen_hashes, fmt=fmt))
    perm = rng.permutation(len(recs))
    return [recs[int(i)] for i in perm]


def _generate_train_split(
    n_train: int,
    train_lengths: Sequence[int],
    rng: np.random.Generator,
    seen_hashes: Set[str],
    fmt: str = "latent",
) -> List[ExampleRecord]:
    """Generate stratified Train split per #216:
    At n_train=24,000: 960 L=1 + 3,040 L=2 + 4,000 L=3 + 4,000 L=4 + 12,000 L=5..8
    (3,000 each of L=5, 6, 7, 8).
    """
    len_set = set(int(x) for x in train_lengths)
    long_lens = sorted(x for x in len_set if x >= 5)

    if {1, 2, 3, 4}.issubset(len_set) and long_lens:
        if n_train == 24000:
            n1, n2, n3, n4 = 960, 3040, 4000, 4000
        elif n_train > 24000:
            n1 = 960
            n2 = min(7680, int(round(n_train * 3040 / 24000)))
            n3 = min(61440, int(round(n_train * 4000 / 24000)))
            n4 = min(491520, int(round(n_train * 4000 / 24000)))
        else:
            n1 = min(960, max(1, int(round(n_train * 960 / 24000))))
            n2 = min(7680, max(1, int(round(n_train * 3040 / 24000))))
            n3 = min(61440, max(1, int(round(n_train * 4000 / 24000))))
            n4 = min(491520, max(1, int(round(n_train * 4000 / 24000))))
            while n1 + n2 + n3 + n4 > n_train:
                if n4 > 0:
                    n4 -= 1
                elif n3 > 0:
                    n3 -= 1
                elif n2 > 0:
                    n2 -= 1
                else:
                    n1 -= 1
        n_long = max(0, n_train - n1 - n2 - n3 - n4)

        recs = []
        recs.extend(_sample_action_words(n1, [1], rng, seen_hashes, fmt=fmt))
        recs.extend(_sample_action_words(n2, [2], rng, seen_hashes, fmt=fmt))
        recs.extend(_sample_action_words(n3, [3], rng, seen_hashes, fmt=fmt))
        recs.extend(_sample_action_words(n4, [4], rng, seen_hashes, fmt=fmt))
        recs.extend(_sample_stratified_lengths(n_long, long_lens, rng, seen_hashes, fmt=fmt))
        perm = rng.permutation(len(recs))
        return [recs[int(i)] for i in perm]

    return _sample_action_words(n_train, train_lengths, rng, seen_hashes, fmt=fmt)


def _kl_from_uniform(targets: Sequence[int], n_classes: int = S5_ORDER) -> float:
    if not targets:
        return 0.0
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=n_classes).astype(np.float64)
    probs = counts / counts.sum()
    u = 1.0 / n_classes
    nz = probs > 0
    return float(np.sum(probs[nz] * np.log(probs[nz] / u)))


def build_s5_splits(
    seed: int = 42,
    n_train: int = 24000,
    n_val: int = 1000,
    n_test: int = 1000,
    n_ood: int = 1000,
    train_lengths: Sequence[int] = tuple(range(1, 9)),
    id_val_lengths: Optional[Sequence[int]] = (4, 5, 6, 7, 8),
    id_length: int = 8,
    ood_lengths: Sequence[int] = (12, 16, 24, 32),
    supervision: str = "final",
    format: str = "latent",
) -> BenchmarkSplits:
    """Build deterministic, hash-verified disjoint factored S_5 splits (v3.1)."""
    if supervision != "final":
        raise ValueError(f"s5_group v3.1 supports strictly pure final-only supervision='final', got '{supervision}'")
    if format not in ("latent", "cot"):
        raise ValueError(f"Unknown format='{format}'; expected 'latent' or 'cot'")

    val_lens = tuple(int(x) for x in id_val_lengths) if id_val_lengths is not None else (int(id_length),)
    max_L = max(list(train_lengths) + list(val_lens) + [int(id_length)] + list(ood_lengths))
    if format == "latent":
        vocab_size = VOCAB_SIZE
        max_seq_len = max_L + 11  # 43 at L=32
    else:
        vocab_size = VOCAB_SIZE_COT
        # prompt (L + 7) + CoT (6*L + 1) = 7*L + 8 (+ headroom for generate())
        max_seq_len = 7 * max_L + 32  # 256 at L=32

    task_spec = TaskSpec(
        name="s5_group",
        task_type="seq_to_seq",
        vocab_size=vocab_size,
        pad_token_id=PAD_ID,
        ignore_index=IGNORE_INDEX,
        is_causal=True,
        max_seq_len=max_seq_len,
        primary_metric="exact_match",
        metric_names=["loss", "token_acc", "exact_match"],
        supports_cot=True,
        description=(
            f"Factored 5-position S_5 group action composition (v3.1, format='{format}', "
            f"|S_5|=120, |G|=8, Whole-Permutation Exact Match). "
            f"Train L={min(train_lengths)}..{max(train_lengths)}, ID-Val L={list(val_lens)}, "
            f"ID-Test L={id_length}, OOD L={list(ood_lengths)}."
        ),
    )

    seen_hashes: Set[str] = set()
    rng_train = np.random.default_rng(seed + 101)
    rng_val = np.random.default_rng(seed + 202)
    rng_test = np.random.default_rng(seed + 303)

    train_recs = _generate_train_split(n_train, train_lengths, rng_train, seen_hashes, fmt=format)
    val_recs = _sample_stratified_lengths(n_val, val_lens, rng_val, seen_hashes, fmt=format)
    test_recs = _sample_action_words(n_test, [id_length], rng_test, seen_hashes, fmt=format)

    train_ds = BenchmarkDataset(train_recs, "train", task_spec)
    val_ds = BenchmarkDataset(val_recs, "id_val", task_spec)
    test_ds = BenchmarkDataset(test_recs, "id_test", task_spec)

    ood_tests: Dict[str, BenchmarkDataset] = {}
    for idx, ood_L in enumerate(ood_lengths):
        rng_ood = np.random.default_rng(seed + 1000 + idx * 97)
        ood_recs = _sample_action_words(n_ood, [ood_L], rng_ood, seen_hashes, fmt=format)
        ood_name = f"ood_len{ood_L}"
        ood_tests[ood_name] = BenchmarkDataset(ood_recs, ood_name, task_spec)

    train_kl = _kl_from_uniform([r.meta["target_elem"] for r in train_recs])
    id_val_kl = _kl_from_uniform([r.meta["target_elem"] for r in val_recs])
    id_test_kl = _kl_from_uniform([r.meta["target_elem"] for r in test_recs])
    len_counts: Dict[int, int] = {}
    for r in train_recs:
        L = r.meta["length"]
        len_counts[L] = len_counts.get(L, 0) + 1
    val_len_counts: Dict[int, int] = {}
    for r in val_recs:
        L = r.meta["length"]
        val_len_counts[L] = val_len_counts.get(L, 0) + 1

    manifest = verify_and_build_manifest(
        train_ds,
        val_ds,
        test_ds,
        ood_tests,
        extra_manifest={
            "seed": seed,
            "version": "v3.1_factored_5pos",
            "format": format,
            "supervision": supervision,
            "vocab_size": vocab_size,
            "generator_count": len(S5_GENERATORS),
            "generator_ids": list(S5_GENERATORS),
            "train_length_counts": {str(k): v for k, v in sorted(len_counts.items())},
            "id_val_length_counts": {str(k): v for k, v in sorted(val_len_counts.items())},
            "train_l1_unique_count": len_counts.get(1, 0),
            "train_target_kl_from_uniform": train_kl,
            "id_val_target_kl_from_uniform": id_val_kl,
            "id_test_target_kl_from_uniform": id_test_kl,
            "train_lengths": list(train_lengths),
            "id_val_lengths": list(val_lens),
            "id_length": id_length,
            "ood_lengths": list(ood_lengths),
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
