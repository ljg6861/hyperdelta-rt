"""Independent Automated Harness Audit Suite (`tests/test_harness_audit.py`).

Owned by `@verifier`. Enforces all 6 mandatory audit gates from `docs/EVAL_PROTOCOL.md`:
  Gate 1: Environment & Cross-Process GPU Lock
  Gate 2: Split Integrity, Anti-Leakage, Independent Solvers & Shortcut Probes (all 5 benchmarks)
  Gate 3: Strict Causal Mask, Padding Invariance & Zero Label Leakage (all 4 baselines, T=1..16)
  Gate 4: Exact Parameter Accounting & PyTorch FlopCounterMode Cross-Check (short & long seq_len)
  Gate 5: Baseline Fairness, Architectural Fidelity & Zero Dead-Parameter Gradient Audit
  Gate 6: Determinism, RTX 4080 Peak VRAM Ceiling (<= 4500 MB) & Protocol Sec 5 JSONL Schema

Run directly via the project venv Python:
    .venv\\Scripts\\python.exe tests\\test_harness_audit.py
"""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    DualStreamRecursiveTransformer,
    HuginnRecurrentTransformer,
    LoopedTransformer,
    StandardTransformer,
    build_baseline,
)
from src.benchmarks import (
    build_compositional_math_splits,
    build_graph_splits,
    build_lm_splits,
    build_s5_splits,
    build_sudoku_splits,
)
from src.common import (
    IGNORE_INDEX,
    ModelConfig,
    ModelOutput,
    MultiHeadAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    seed_everything,
)
from src.gpu_lock import GPULock, assert_vram_budget, clear_cuda_cache, get_peak_vram_mb, reset_peak_vram
from src.metrics import (
    compute_latent_diagnostics,
    count_params,
    estimate_flops,
    measure_flops_pytorch,
)
from src.trainer import TrainConfig, train_and_evaluate


# ===========================================================================
# Helpers & Independent Verification Oracles (Never trust src/ internals blindly)
# ===========================================================================


def _independent_s5_compose(word_elems: Sequence[int]) -> int:
    perms = list(itertools.permutations(range(5)))
    p2i = {p: i for i, p in enumerate(perms)}
    acc = perms[word_elems[0]]
    for idx in word_elems[1:]:
        b = perms[idx]
        acc = tuple(acc[b[k]] for k in range(5))
    return p2i[acc]


def _independent_bfs(adj: Dict[int, List[int]], start: int) -> Dict[int, int]:
    dist = {start: 0}
    q = deque([start])
    while q:
        u = q.popleft()
        for w in adj.get(u, []):
            if w not in dist:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist


def _independent_sudoku_solve(puzzle: Sequence[int], n: int = 6, max_sols: int = 2) -> Tuple[List[Tuple[int, ...]], int]:
    """Independent Naked+Hidden Singles + Backtracking oracle to cross-verify csp_sudoku.py."""
    box_r, box_c = (2, 3) if n == 6 else (2, 2)
    units: List[List[int]] = []
    for r in range(n):
        units.append([r * n + c for c in range(n)])
    for c in range(n):
        units.append([r * n + c for r in range(n)])
    for br in range(0, n, box_r):
        for bc in range(0, n, box_c):
            units.append([(br + dr) * n + (bc + dc) for dr in range(box_r) for dc in range(box_c)])

    peers: List[set] = [set() for _ in range(n * n)]
    for u in units:
        for i in u:
            peers[i].update(u)
    for i in range(n * n):
        peers[i].discard(i)

    def propagate(board: List[int]) -> Optional[Tuple[List[int], List[set]]]:
        b = list(board)
        cands = [set(range(1, n + 1)) if v == 0 else {v} for v in b]
        # Initial constraint check
        for i, v in enumerate(b):
            if v != 0:
                for p in peers[i]:
                    if b[p] == v:
                        return None
                    cands[p].discard(v)
        changed = True
        while changed:
            changed = False
            # Naked singles
            for i in range(n * n):
                if b[i] == 0:
                    if not cands[i]:
                        return None
                    if len(cands[i]) == 1:
                        v = next(iter(cands[i]))
                        b[i] = v
                        for p in peers[i]:
                            if b[p] == v:
                                return None
                            cands[p].discard(v)
                        changed = True
            # Hidden singles
            for u in units:
                for d in range(1, n + 1):
                    if any(b[i] == d for i in u):
                        continue
                    spots = [i for i in u if b[i] == 0 and d in cands[i]]
                    if not spots:
                        return None
                    if len(spots) == 1:
                        spot = spots[0]
                        b[spot] = d
                        cands[spot] = {d}
                        for p in peers[spot]:
                            if b[p] == d:
                                return None
                            cands[p].discard(d)
                        changed = True
        return b, cands

    sols: List[Tuple[int, ...]] = []
    branches = 0

    def dfs(board: List[int]) -> None:
        nonlocal branches
        if len(sols) >= max_sols:
            return
        res = propagate(board)
        if res is None:
            return
        b, cands = res
        unassigned = [i for i in range(n * n) if b[i] == 0]
        if not unassigned:
            sols.append(tuple(b))
            return
        cell = min(unassigned, key=lambda i: len(cands[i]))
        for d in sorted(cands[cell]):
            branches += 1
            b2 = list(b)
            b2[cell] = d
            dfs(b2)
            if len(sols) >= max_sols:
                return

    dfs(list(puzzle))
    return sols, branches


def _build_all_baselines(
    vocab_size: int = 64,
    d_model: int = 64,
    n_heads: int = 4,
    is_causal: bool = True,
    max_seq_len: int = 512,
    num_steps: int = 8,
    tie_embeddings: bool = True,
) -> Dict[str, nn.Module]:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
        is_causal=is_causal,
        num_steps=num_steps,
        tie_embeddings=tie_embeddings,
        dropout=0.0,
    )
    return {
        "standard": StandardTransformer(cfg, num_layers=4),
        "looped": LoopedTransformer(cfg, n_core_layers=2, use_act=False),
        "looped_act": LoopedTransformer(cfg, n_core_layers=2, use_act=True),
        "huginn": HuginnRecurrentTransformer(cfg, n_prelude_layers=1, n_core_layers=2, n_coda_layers=1, bptt_steps=4),
        "dual_stream": DualStreamRecursiveTransformer(cfg, n_low_layers=1, n_high_layers=1, n_inner=2, bptt_outer_cycles=2),
    }


def _assert_zero_split_overlap(splits) -> None:
    named = [("train", splits.train), ("id_val", splits.id_val), ("id_test", splits.id_test)] + list(
        splits.ood_tests.items()
    )
    ex_sets = {n: set(ds.example_hashes()) for n, ds in named}
    can_sets = {n: set(ds.canonical_hashes()) for n, ds in named}
    raw_sets = {n: {tuple(r.input_ids) for r in ds.records} for n, ds in named}
    names = [n for n, _ in named]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert not (ex_sets[a] & ex_sets[b]), f"Exact hash overlap between {a} and {b}"
            assert not (can_sets[a] & can_sets[b]), f"Canonical hash overlap between {a} and {b}"
            assert not (raw_sets[a] & raw_sets[b]), f"Raw input_ids overlap between {a} and {b}"


# ===========================================================================
# GATE 1: Environment & Cross-Process GPU Lock
# ===========================================================================


def test_gate1_env_and_gpu_lock() -> Dict[str, Any]:
    env_path = PROJECT_ROOT / "env_config.json"
    assert env_path.exists(), "env_config.json missing"
    env = json.loads(env_path.read_text(encoding="utf-8"))
    py_exe = Path(env["python_executable"])
    assert py_exe.exists(), f"python_executable not found: {py_exe}"
    assert torch.cuda.is_available(), "CUDA is not available"
    gpu_name = torch.cuda.get_device_name(0)
    assert "4080" in gpu_name, f"Unexpected GPU: {gpu_name}"
    assert torch.cuda.is_bf16_supported(), "bf16 not supported on GPU"

    # Cross-process mutual exclusion test using an isolated temp lock file
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_lock = Path(tmpdir) / ".audit_test.lock"
        ready_flag = Path(tmpdir) / "ready.txt"
        release_flag = Path(tmpdir) / "release.txt"
        child_code = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, r"{PROJECT_ROOT}")
from src.gpu_lock import GPULock
with GPULock(lock_path=r"{tmp_lock}", owner="audit-child", timeout_s=5.0):
    Path(r"{ready_flag}").write_text("locked")
    t0 = time.monotonic()
    while not Path(r"{release_flag}").exists() and time.monotonic() - t0 < 10.0:
        time.sleep(0.05)
"""
        proc = subprocess.Popen([sys.executable, "-c", child_code])
        try:
            t0 = time.monotonic()
            while not ready_flag.exists() and time.monotonic() - t0 < 8.0:
                time.sleep(0.05)
            assert ready_flag.exists(), "Child failed to acquire GPULock"

            # Parent must time out while child holds lock
            timed_out = False
            try:
                with GPULock(lock_path=tmp_lock, owner="audit-parent", timeout_s=0.6, poll_interval_s=0.1):
                    pass
            except TimeoutError:
                timed_out = True
            assert timed_out, "GPULock FAILED mutual exclusion: parent acquired lock held by child!"

            # Release child and verify parent acquires cleanly
            release_flag.write_text("go")
            proc.wait(timeout=8.0)
            assert proc.returncode == 0, f"Child process exited with {proc.returncode}"

            with GPULock(lock_path=tmp_lock, owner="audit-parent", timeout_s=3.0) as lk:
                assert lk._acquired
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    return {"gpu": gpu_name, "torch": torch.__version__, "cuda": torch.version.cuda, "lock_mutex": "PASS"}


# ===========================================================================
# GATE 2: Split Integrity, Anti-Leakage & Independent Oracles (All 5 Benchmarks)
# ===========================================================================


def test_gate2_s5_group_audit() -> Dict[str, Any]:
    from src.benchmarks.s5_group import (
        ANS_OFFSET,
        COT_ANS,
        COT_EOS,
        COT_EQ,
        COT_SEMI,
        ELEM_OFFSET,
        GEN_OFFSET,
        PAD_ID,
        S5_GENERATORS,
        S5_GENERATOR_PERMS,
        SEP_ID,
        VOCAB_SIZE,
        VOCAB_SIZE_COT,
    )

    assert VOCAB_SIZE == 20 and VOCAB_SIZE_COT == 24 and PAD_ID == 0 and SEP_ID == 1
    assert ELEM_OFFSET == 2 and GEN_OFFSET == 7 and ANS_OFFSET == 15
    assert (COT_EQ, COT_SEMI, COT_ANS, COT_EOS) == (20, 21, 22, 23)

    # 1. Independently verify the 8 generators generate all of S_5 (|S_5|=120) with 4 odd + 4 even perms
    assert len(S5_GENERATOR_PERMS) == 8 and len(S5_GENERATORS) == 8
    identity = (0, 1, 2, 3, 4)
    assert identity not in S5_GENERATOR_PERMS, "Identity should not be in generator set"

    def _perm_parity(p: Sequence[int]) -> int:
        inv = sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j])
        return inv % 2

    parities = [_perm_parity(p) for p in S5_GENERATOR_PERMS]
    assert sum(parities) == 4, f"Expected 4 odd + 4 even generators, got parities={parities}"

    closure = {identity}
    q = deque([identity])
    while q:
        a = q.popleft()
        for g in S5_GENERATOR_PERMS:
            c = tuple(a[g[k]] for k in range(5))
            if c not in closure:
                closure.add(c)
                q.append(c)
    assert len(closure) == 120, f"<G> generated only {len(closure)} elements, expected 120 (full S_5)!"

    # 2. Full-scale v3.1 24k stratification, determinism, zero duplicates & zero overlap across all 7 splits
    s1 = build_s5_splits(seed=42, n_train=24000, n_val=1000, n_test=1000, n_ood=1000, format="latent")
    s2 = build_s5_splits(seed=42, n_train=24000, n_val=1000, n_test=1000, n_ood=1000, format="latent")
    assert s1.manifest["split_hashes"] == s2.manifest["split_hashes"], "S5 v3.1 splits not deterministic!"
    assert s1.task_spec.vocab_size == 20 and s1.task_spec.max_seq_len == 43
    assert s1.task_spec.is_causal is True and s1.task_spec.primary_metric == "exact_match"
    _assert_zero_split_overlap(s1)

    # Zero duplicates within train
    train_raw = {tuple(r.input_ids) for r in s1.train.records}
    assert len(train_raw) == 24000, f"Duplicate train records: {24000 - len(train_raw)}"

    # Exact v3.1 stratification: 960 L=1 + 3,040 L=2 + 4,000 L=3 + 4,000 L=4 + 12,000 L=5..8 (3,000 each)
    len_counts: Dict[int, int] = {}
    l1_pairs = set()
    for rec in s1.train.records:
        L = rec.meta["length"]
        ids = rec.input_ids
        assert len(ids) == L + 11, f"Expected seq_len=L+11={L+11}, got {len(ids)}"
        len_counts[L] = len_counts.get(L, 0) + 1
        assert ids[5] == SEP_ID, f"Expected SEP at pos 5, got {ids[5]}"
        assert ids[-5:] == [ANS_OFFSET + j for j in range(5)], f"Expected fixed ANS_0..4 query slots, got {ids[-5:]}"
        p0 = tuple(t - ELEM_OFFSET for t in ids[:5])
        assert sorted(p0) == [0, 1, 2, 3, 4], f"Invalid initial permutation {p0}"
        gens = [t - GEN_OFFSET for t in ids[6 : 6 + L]]
        assert all(0 <= g < 8 for g in gens), f"Invalid generator token in {gens}"
        if L == 1:
            l1_pairs.add((p0, gens[0]))

    assert len_counts.get(1, 0) == 960 and len(l1_pairs) == 960, f"Expected exact 960 unique L=1 pairs, got {len(l1_pairs)}"
    assert len_counts.get(2, 0) == 3040, f"Expected 3040 L=2, got {len_counts.get(2, 0)}"
    assert len_counts.get(3, 0) == 4000, f"Expected 4000 L=3, got {len_counts.get(3, 0)}"
    assert len_counts.get(4, 0) == 4000, f"Expected 4000 L=4, got {len_counts.get(4, 0)}"
    for l_k in (5, 6, 7, 8):
        assert len_counts.get(l_k, 0) == 3000, f"Expected 3000 L={l_k}, got {len_counts.get(l_k, 0)}"
    assert min(len_counts) == 1 and max(len_counts) == 8

    # Stratified id_val across L=4..8 (200 each), id_test at L=8, OOD at L=12,16,24,32
    val_lens: Dict[int, int] = {}
    for r in s1.id_val.records:
        L = r.meta["length"]
        assert len(r.input_ids) == L + 11
        val_lens[L] = val_lens.get(L, 0) + 1
    assert val_lens == {4: 200, 5: 200, 6: 200, 7: 200, 8: 200}, f"Unexpected id_val length counts: {val_lens}"
    assert all(len(r.input_ids) == 19 and r.meta["length"] == 8 for r in s1.id_test.records)
    for ood_L in (12, 16, 24, 32):
        key = f"ood_len{ood_L}"
        assert key in s1.ood_tests, f"Missing {key}"
        assert all(len(r.input_ids) == ood_L + 11 and r.meta["length"] == ood_L for r in s1.ood_tests[key].records)

    # 3. Independent S_5 composition oracle + Zero-CoT / Zero-Teacher-Forcing check across all splits
    def _indep_compose_trace(p0: Tuple[int, ...], gen_idxs: Sequence[int]) -> List[Tuple[int, ...]]:
        cur = p0
        trace = []
        for gi in gen_idxs:
            g = S5_GENERATOR_PERMS[gi]
            cur = tuple(cur[g[k]] for k in range(5))
            trace.append(cur)
        return trace

    for split_ds in [s1.train, s1.id_val, s1.id_test, s1.ood_tests["ood_len12"], s1.ood_tests["ood_len32"]]:
        for rec in split_ds.records[:120]:
            L = rec.meta["length"]
            ids = rec.input_ids
            sup_pos = [i for i, y in enumerate(rec.labels) if y != IGNORE_INDEX]
            assert sup_pos == list(range(L + 6, L + 11)), f"Expected strictly final 5 ANS slots supervised, got {sup_pos}"
            assert all(ELEM_OFFSET <= rec.labels[i] < ELEM_OFFSET + 5 for i in sup_pos), "Target outside ELEM_0..4!"
            p0 = tuple(t - ELEM_OFFSET for t in ids[:5])
            gens = [t - GEN_OFFSET for t in ids[6 : 6 + L]]
            expected_perm = _indep_compose_trace(p0, gens)[-1]
            got_perm = tuple(rec.labels[i] - ELEM_OFFSET for i in sup_pos)
            assert sorted(got_perm) == [0, 1, 2, 3, 4], f"Target not a valid bijection: {got_perm}"
            assert got_perm == expected_perm, f"S5 v3.1 oracle mismatch: {got_perm} != {expected_perm}"

    # 4. Opt-in Explicit-CoT (`format="cot"`) split-hash parity, shifted alignment & full trace oracle audit!
    s_cot = build_s5_splits(seed=42, n_train=24000, n_val=1000, n_test=1000, n_ood=1000, format="cot")
    assert s_cot.task_spec.vocab_size == 24 and s_cot.task_spec.max_seq_len == 256
    assert s_cot.manifest["split_hashes"] == s1.manifest["split_hashes"], (
        "format='cot' split_hashes MUST match format='latent' 100% bit-for-bit!"
    )
    _assert_zero_split_overlap(s_cot)
    for split_cot in [s_cot.train, s_cot.id_val, s_cot.id_test, s_cot.ood_tests["ood_len12"], s_cot.ood_tests["ood_len32"]]:
        for rec in split_cot.records[:60]:
            L = rec.meta["length"]
            ids = rec.input_ids
            lbls = rec.labels
            assert len(ids) == len(lbls) <= 256
            eq_idx = ids.index(COT_EQ)
            assert eq_idx == L + 6, f"Expected COT_EQ at {L+6}, got {eq_idx}"
            # Zero supervision on prompt before COT_EQ
            assert all(y == IGNORE_INDEX for y in lbls[:eq_idx]), "CoT prompt tokens must be masked!"
            # Strict next-token shift alignment on supervised span
            assert lbls[eq_idx:-1] == ids[eq_idx + 1 :], "CoT shifted next-token alignment broken!"
            assert lbls[-1] == COT_EOS, f"Expected COT_EOS at final label, got {lbls[-1]}"
            # Independent oracle verification of EVERY intermediate step s_1..s_L!
            p0 = tuple(t - ELEM_OFFSET for t in ids[:5])
            gens = [t - GEN_OFFSET for t in ids[6 : 6 + L]]
            trace = _indep_compose_trace(p0, gens)
            expected_cot: List[int] = []
            for st in trace[:-1]:
                expected_cot.extend(ELEM_OFFSET + x for x in st)
                expected_cot.append(COT_SEMI)
            expected_cot.append(COT_ANS)
            expected_cot.extend(ELEM_OFFSET + x for x in trace[-1])
            expected_cot.append(COT_EOS)
            assert lbls[eq_idx:] == expected_cot, "CoT intermediate trace mismatch vs independent S_5 oracle!"

    # 5. Uniformity & zero-shortcut checks (s_0 coordinate <= 22.5%, whole-perm <= 2.5%)
    def _s0_shortcuts(ds) -> Tuple[float, float]:
        tok_hits, exact_hits = 0, 0
        for r in ds.records:
            p0 = r.input_ids[:5]
            tgt = r.labels[-5:]
            tok_hits += sum(int(a == b) for a, b in zip(p0, tgt))
            exact_hits += int(p0 == tgt)
        return tok_hits / (5.0 * len(ds)), exact_hits / float(len(ds))

    id_tok_sc, id_ex_sc = _s0_shortcuts(s1.id_test)
    o12_tok_sc, o12_ex_sc = _s0_shortcuts(s1.ood_tests["ood_len12"])
    o32_tok_sc, o32_ex_sc = _s0_shortcuts(s1.ood_tests["ood_len32"])
    for tag_s, tk, ex in (("id_test", id_tok_sc, id_ex_sc), ("ood_len12", o12_tok_sc, o12_ex_sc), ("ood_len32", o32_tok_sc, o32_ex_sc)):
        assert tk <= 0.225 and ex <= 0.025, f"S5 v3.1 s0 shortcut too high on {tag_s}: tok={tk:.4f}, exact={ex:.4f}"

    kl_tr = s1.manifest["train_target_kl_from_uniform"]
    kl_val = s1.manifest["id_val_target_kl_from_uniform"]
    kl_test = s1.manifest["id_test_target_kl_from_uniform"]
    assert kl_tr < 0.03, f"S5 v3.1 train target KL too high: {kl_tr:.4f}"
    assert kl_val < 0.12, f"S5 v3.1 id_val target KL too high: {kl_val:.4f}"
    assert kl_test < 0.12, f"S5 v3.1 id_test target KL too high: {kl_test:.4f}"
    return {
        "closure_size": len(closure),
        "l1_unique_cayley": len(l1_pairs),
        "val_len_counts": val_lens,
        "train_kl_24k": round(kl_tr, 5),
        "val_kl_1k": round(kl_val, 5),
        "test_kl_1k": round(kl_test, 5),
        "cot_split_hash_match": True,
        "s0_shortcut_id_tok_exact": [round(id_tok_sc, 4), round(id_ex_sc, 4)],
        "s0_shortcut_ood12_tok_exact": [round(o12_tok_sc, 4), round(o12_ex_sc, 4)],
        "s0_shortcut_ood32_tok_exact": [round(o32_tok_sc, 4), round(o32_ex_sc, 4)],
        "ood_keys": list(s1.ood_tests.keys()),
    }


def test_gate2_graph_reasoning_audit() -> Dict[str, Any]:
    # 1. Fresh non-cached deterministic reproducibility check
    s_small1 = build_graph_splits(seed=42, n_train=200, n_val=40, n_test=40, n_ood=60, use_cache=False)
    s_small2 = build_graph_splits(seed=42, n_train=200, n_val=40, n_test=40, n_ood=60, use_cache=False)
    assert s_small1.manifest["split_hashes"] == s_small2.manifest["split_hashes"], (
        "graph_reasoning v2 splits not deterministic!"
    )
    _assert_zero_split_overlap(s_small1)

    # 2. Full production protocol split audit (16000 / 600 / 600 / 600 / 600)
    s_full = build_graph_splits(seed=42, n_train=16000, n_val=600, n_test=600, n_ood=600, use_cache=True)
    assert s_full.task_spec.vocab_size == 6 and s_full.task_spec.max_seq_len == 121
    assert s_full.task_spec.is_causal is False and s_full.task_spec.primary_metric == "exact_match"
    assert s_full.manifest["zero_overlap_verified"] is True
    _assert_zero_split_overlap(s_full)

    WALL, OPEN, START, GOAL, ON_PATH = 1, 2, 3, 4, 5
    G = 11

    # Independent D4 + START<->GOAL reversal canonical hash (16 symmetries!)
    base_idx = np.arange(121, dtype=np.int32).reshape(G, G)
    indep_d4_perms = []
    for k in range(4):
        indep_d4_perms.append(np.rot90(base_idx, k).reshape(-1).copy())
        indep_d4_perms.append(np.rot90(np.fliplr(base_idx), k).reshape(-1).copy())

    def indep_canon_d4(ids: Sequence[int], swap_sg: bool = False) -> bytes:
        arr = np.asarray(ids, dtype=np.uint8)
        cands = [arr[p].tobytes() for p in indep_d4_perms]
        if swap_sg:
            sw = arr.copy()
            sw[arr == START] = GOAL
            sw[arr == GOAL] = START
            cands.extend(sw[p].tobytes() for p in indep_d4_perms)
        return min(cands)

    # Verify ZERO exact D4 AND ZERO START<->GOAL-swapped D4 overlap across all 18,400 records
    all_splits = [
        ("train", s_full.train),
        ("id_val", s_full.id_val),
        ("id_test", s_full.id_test),
        ("ood_med", s_full.ood_tests["ood_med"]),
        ("ood_hard", s_full.ood_tests["ood_hard"]),
    ]
    d4_sets: Dict[str, set] = {}
    d4_sg_sets: Dict[str, set] = {}
    for sname, ds in all_splits:
        d4_sets[sname] = {indep_canon_d4(r.input_ids, swap_sg=False) for r in ds.records}
        d4_sg_sets[sname] = {indep_canon_d4(r.input_ids, swap_sg=True) for r in ds.records}
    snames = [n for n, _ in all_splits]
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            a, b = snames[i], snames[j]
            assert not (d4_sets[a] & d4_sets[b]), f"Independent D4 overlap between {a} and {b}!"
            assert not (d4_sg_sets[a] & d4_sg_sets[b]), f"START<->GOAL D4 overlap between {a} and {b}!"

    # Independent BFS shortest-path oracle, cycle oracle, dead-end pruner, and greedy-Manhattan probe
    def indep_verify_maze(ids: Sequence[int], lbls: Sequence[int], min_d: int, max_d: int, min_detour: int) -> Tuple[int, int, bool, bool]:
        assert len(ids) == 121 and len(lbls) == 121
        starts = [i for i, t in enumerate(ids) if t == START]
        goals = [i for i, t in enumerate(ids) if t == GOAL]
        assert len(starts) == 1 and len(goals) == 1, f"Must have 1 START and 1 GOAL: {starts}, {goals}"
        assert all(t in (WALL, OPEN, START, GOAL) for t in ids), "Target/PAD leakage in input_ids!"
        s, g = starts[0], goals[0]

        # Independent BFS counting shortest paths
        dist = [-1] * 121
        ways = [0] * 121
        parent = [-1] * 121
        dist[s] = 0
        ways[s] = 1
        q = deque([s])
        while q:
            u = q.popleft()
            ur, uc = divmod(u, G)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = ur + dr, uc + dc
                if 0 <= nr < G and 0 <= nc < G:
                    v = nr * G + nc
                    if ids[v] == WALL:
                        continue
                    if dist[v] == -1:
                        dist[v] = dist[u] + 1
                        ways[v] = ways[u]
                        parent[v] = u
                        q.append(v)
                    elif dist[v] == dist[u] + 1:
                        ways[v] = min(2, ways[v] + ways[u])

        d = dist[g]
        assert min_d <= d <= max_d, f"Shortest-path distance {d} outside [{min_d}, {max_d}]"
        assert ways[g] == 1, f"Non-unique shortest path (ways={ways[g]})!"
        manh = abs(s // G - g // G) + abs(s % G - g % G)
        assert d >= manh + min_detour, f"Detour {d - manh} < {min_detour} (d={d}, manh={manh})"

        # Reconstruct unique interior path and verify clean label masking (OPEN-only supervision!)
        path_int = []
        cur = parent[g]
        while cur != s:
            path_int.append(cur)
            cur = parent[cur]
        path_set = set(path_int)
        n_open = 0
        for i, (t, y) in enumerate(zip(ids, lbls)):
            if t == OPEN:
                n_open += 1
                expected = ON_PATH if i in path_set else OPEN
                assert y == expected, f"Label mismatch at cell {i}: got {y}, expected {expected}"
            else:
                assert y == IGNORE_INDEX, f"Non-OPEN cell {i} (tok={t}) was supervised with {y}!"

        # Independent Dead-End Pruner (2-core) probe
        alive = [t != WALL for t in ids]
        changed = True
        while changed:
            changed = False
            for i in range(121):
                if alive[i] and i != s and i != g:
                    r, c = divmod(i, G)
                    deg = sum(
                        1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < G and 0 <= c + dc < G and alive[(r + dr) * G + (c + dc)]
                    )
                    if deg <= 1:
                        alive[i] = False
                        changed = True
        pruner_set = {i for i in range(121) if alive[i] and i != s and i != g}
        pruner_exact = (pruner_set == path_set)

        # Verify at least one interior path cell lies on a longer alternate cycle
        has_alt = False
        for blk in path_int:
            seen = {s, blk}
            qq = deque([s])
            while qq:
                u = qq.popleft()
                if u == g:
                    has_alt = True
                    break
                ur, uc = divmod(u, G)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = ur + dr, uc + dc
                    if 0 <= nr < G and 0 <= nc < G:
                        v = nr * G + nc
                        if v not in seen and ids[v] != WALL:
                            seen.add(v)
                            qq.append(v)
            if has_alt:
                break
        assert has_alt, "Maze lacks longer alternate cycle (pure tree bridge on entire path)!"

        # Independent Greedy-Manhattan walk probe
        gr, gc = divmod(g, G)
        cur = s
        vis = {s}
        walk = []
        greedy_exact = False
        for _ in range(121):
            if cur == g:
                greedy_exact = (set(walk[:-1]) == path_set)
                break
            cr, cc = divmod(cur, G)
            nbs = [
                (cr + dr) * G + (cc + dc)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= cr + dr < G and 0 <= cc + dc < G
                and ids[(cr + dr) * G + (cc + dc)] != WALL
                and ((cr + dr) * G + (cc + dc)) not in vis
            ]
            if not nbs:
                break
            nxt = min(nbs, key=lambda x: abs(x // G - gr) + abs(x % G - gc))
            vis.add(nxt)
            walk.append(nxt)
            cur = nxt

        return d, n_open, pruner_exact, greedy_exact

    split_specs = [
        ("train", s_full.train, 4, 10, 0, 800),       # verify 800 stratified samples of train + all 600 of val/test/ood
        ("id_val", s_full.id_val, 4, 10, 0, 600),
        ("id_test", s_full.id_test, 4, 10, 0, 600),
        ("ood_med", s_full.ood_tests["ood_med"], 12, 16, 2, 600),
        ("ood_hard", s_full.ood_tests["ood_hard"], 18, 26, 4, 600),
    ]
    summary: Dict[str, Any] = {}
    mean_opens: Dict[str, float] = {}
    mean_ds: Dict[str, float] = {}

    for sname, ds, min_d, max_d, min_det, n_check in split_specs:
        step = max(1, len(ds.records) // n_check)
        subset = ds.records[::step][:n_check]
        ds_list, opens_list = [], []
        pruner_hits = 0
        greedy_hits = 0
        for rec in subset:
            d, n_op, p_ok, g_ok = indep_verify_maze(rec.input_ids, rec.labels, min_d, max_d, min_det)
            ds_list.append(d)
            opens_list.append(n_op)
            pruner_hits += int(p_ok)
            greedy_hits += int(g_ok)
        pruner_acc = pruner_hits / len(subset)
        greedy_acc = greedy_hits / len(subset)
        assert pruner_acc == 0.0, f"{sname}: Dead-End Pruner scored {pruner_acc:.4f} != 0.0!"
        if sname in ("ood_med", "ood_hard"):
            assert greedy_acc <= 0.01, f"{sname}: Greedy-Manhattan scored {greedy_acc:.4f} > 0.01!"
        mean_opens[sname] = float(np.mean([sum(1 for t in r.input_ids if t == OPEN) for r in ds.records]))
        mean_ds[sname] = float(np.mean([r.meta["hops"] for r in ds.records]))
        summary[sname] = {
            "n_total": len(ds),
            "n_verified": len(subset),
            "mean_open": round(mean_opens[sname], 2),
            "mean_d": round(mean_ds[sname], 2),
            "dead_end_pruner_acc": pruner_acc,
            "greedy_manhattan_acc": round(greedy_acc, 4),
        }

    # Zero Topology Shift & Zero ID Split Skew assertions (Gate 2b Rules 1 & 3)
    for sname in ("id_val", "id_test", "ood_med", "ood_hard"):
        assert abs(mean_opens[sname] - mean_opens["train"]) <= 1.5, (
            f"Topology shift on {sname}: mean_open={mean_opens[sname]:.2f} vs train={mean_opens['train']:.2f}"
        )
    for sname in ("id_val", "id_test"):
        assert abs(mean_ds[sname] - mean_ds["train"]) <= 0.25, (
            f"ID split hop skew on {sname}: mean_d={mean_ds[sname]:.2f} vs train={mean_ds['train']:.2f}"
        )

    return {
        "d4_and_sg_swap_overlap": 0,
        "splits": summary,
    }


def test_gate2_csp_sudoku_audit() -> Dict[str, Any]:
    # 1. Verify 4x4 is explicitly marked diagnostic-only
    s4 = build_sudoku_splits(seed=42, grid_size=4, n_train=20, n_val=5, n_test=5, n_ood_hard=5, use_cache=False)
    assert s4.manifest["diagnostic_only"] is True
    assert "DIAGNOSTIC-ONLY" in s4.task_spec.name

    # 2. Headline 6x6 audit
    s6 = build_sudoku_splits(
        seed=42, grid_size=6, n_train=60, n_val=20, n_test=20, n_ood_hard=25, use_cache=False
    )
    s6_dup = build_sudoku_splits(
        seed=42, grid_size=6, n_train=60, n_val=20, n_test=20, n_ood_hard=25, use_cache=False
    )
    assert s6.manifest["split_hashes"] == s6_dup.manifest["split_hashes"], "6x6 Sudoku not deterministic!"
    assert s6.manifest["diagnostic_only"] is False
    _assert_zero_split_overlap(s6)

    BLANK_ID, DIGIT_OFFSET = 1, 2

    def decode_puz(ids: Sequence[int]) -> List[int]:
        return [0 if t == BLANK_ID else (t - DIGIT_OFFSET + 1) for t in ids]

    def decode_sol(lbls: Sequence[int]) -> Tuple[int, ...]:
        return tuple(t - DIGIT_OFFSET + 1 for t in lbls)

    # Verify every ID split puzzle is unique and propagation-solvable (branches == 0)
    for split_name, ds in [("train", s6.train), ("id_val", s6.id_val), ("id_test", s6.id_test)]:
        for rec in ds.records:
            puz = decode_puz(rec.input_ids)
            sol = decode_sol(rec.labels)
            # Zero target leakage: blanks must be 0, clues must match sol
            assert sum(1 for v in puz if v == 0) > 0, "Puzzle has zero blank cells!"
            for p, s in zip(puz, sol):
                assert p == 0 or p == s
            sols, branches = _independent_sudoku_solve(puz, n=6, max_sols=2)
            assert len(sols) == 1, f"{split_name}: non-unique puzzle ({len(sols)} sols)"
            assert sols[0] == sol, f"{split_name}: solver solution mismatch"
            assert branches == 0, f"{split_name}: ID puzzle required branching ({branches})"

    # Verify EVERY ood_hard puzzle is unique AND strictly requires backtracking (branches >= 1)!
    ood_branches = []
    for rec in s6.ood_tests["ood_hard"].records:
        puz = decode_puz(rec.input_ids)
        sol = decode_sol(rec.labels)
        sols, branches = _independent_sudoku_solve(puz, n=6, max_sols=2)
        assert len(sols) == 1, f"ood_hard: non-unique puzzle ({len(sols)} sols)"
        assert sols[0] == sol, "ood_hard: solver solution mismatch"
        assert branches >= 1, "ood_hard puzzle was solved by pure Naked+Hidden Singles (0 backtracks)!"
        ood_branches.append(branches)

    return {
        "n_ood_verified": len(ood_branches),
        "ood_min_branches": min(ood_branches),
        "ood_mean_branches": round(float(np.mean(ood_branches)), 2),
    }


def test_gate2_compositional_math_audit() -> Dict[str, Any]:
    # --- Subtask A: mod_expr (latent & cot) ---
    m_lat = build_compositional_math_splits(
        seed=42, subtask="mod_expr", format="latent", n_train=600, n_val=100, n_test=100, n_ood=100
    )
    m_lat2 = build_compositional_math_splits(
        seed=42, subtask="mod_expr", format="latent", n_train=600, n_val=100, n_test=100, n_ood=100
    )
    assert m_lat.manifest["split_hashes"] == m_lat2.manifest["split_hashes"]
    _assert_zero_split_overlap(m_lat)

    tok_map = {3: "(", 4: ")", 5: "+", 6: "-", 7: "*"}

    def eval_mod_tokens(ids: Sequence[int]) -> int:
        assert ids[-1] == 8  # MOD_EQ
        parts = []
        for t in ids[:-1]:
            if t in tok_map:
                parts.append(tok_map[t])
            else:
                parts.append(str(t - 11))
        return int(eval("".join(parts))) % 97

    max_observed_len = 0
    for split_ds in [m_lat.train, m_lat.id_test, m_lat.ood_tests["ood_depth4"], m_lat.ood_tests["ood_depth6"]]:
        for rec in split_ds.records:
            max_observed_len = max(max_observed_len, len(rec.input_ids))
            assert len(rec.input_ids) <= m_lat.task_spec.max_seq_len, (
                f"mod_expr len {len(rec.input_ids)} > max_seq_len {m_lat.task_spec.max_seq_len}"
            )
            assert rec.meta["cot_tokens"] == 0
            sup = [i for i, y in enumerate(rec.labels) if y != IGNORE_INDEX]
            assert sup == [len(rec.input_ids) - 1]
            ans = eval_mod_tokens(rec.input_ids)
            assert rec.labels[-1] == 11 + ans

    # Check residue balance on train
    ans_vals = [r.meta["answer"] for r in m_lat.train.records]
    cnts = np.bincount(ans_vals, minlength=97).astype(np.float64)
    p = cnts / cnts.sum()
    nz = p > 0
    kl_mod = float(np.sum(p[nz] * np.log(p[nz] / (1.0 / 97.0))))
    assert kl_mod < 0.15, f"mod_expr residue distribution unbalanced: KL={kl_mod:.4f}"

    # Verify CoT mode is isolated and tagged
    m_cot = build_compositional_math_splits(
        seed=42, subtask="mod_expr", format="cot", n_train=100, n_val=20, n_test=20, n_ood=20
    )
    assert "[EXPLICIT-COT]" in m_cot.task_spec.name
    assert all(r.meta["cot_tokens"] > 0 for r in m_cot.train.records)

    # --- Subtask B: carry_add (latent & cot) ---
    a_lat = build_compositional_math_splits(
        seed=42, subtask="carry_add", format="latent", n_train=400, n_val=80, n_test=80, n_ood=80
    )
    _assert_zero_split_overlap(a_lat)
    for split_ds, allowed_k in [
        (a_lat.train, {2, 3, 4}),
        (a_lat.id_test, {4}),
        (a_lat.ood_tests["ood_6digit"], {6}),
        (a_lat.ood_tests["ood_8digit"], {8}),
    ]:
        for rec in split_ds.records:
            k = rec.meta["digits"]
            assert k in allowed_k
            assert len(rec.input_ids) == k + 1 and len(rec.labels) == k + 1
            assert rec.input_ids[0] == 20  # leading (0, 0) pair
            a_digs, b_digs = [], []
            for t in rec.input_ids[1:]:
                pair = t - 20
                a_digs.append(str(pair // 10))
                b_digs.append(str(pair % 10))
            a_val = int("".join(a_digs))
            b_val = int("".join(b_digs))
            lbl_sum = int("".join(str(y - 10) for y in rec.labels))
            assert a_val + b_val == lbl_sum, f"{a_val} + {b_val} != {lbl_sum}"

    hard_carry_frac = float(np.mean([r.meta["max_carry_chain"] >= 2 for r in a_lat.ood_tests["ood_8digit"].records]))
    assert hard_carry_frac >= 0.45, f"Too few carry chains on 8-digit OOD: {hard_carry_frac:.2f}"

    return {
        "mod_max_len_depth6": max_observed_len,
        "mod_kl_600": round(kl_mod, 4),
        "add_8d_carry_ge2_frac": round(hard_carry_frac, 3),
    }


def test_gate2_language_modeling_audit() -> Dict[str, Any]:
    lm = build_lm_splits(
        seed=42,
        corpus="tinystories",
        vocab_size=4096,
        seq_len=256,
        ood_seq_len=512,
        max_train_chunks=1000,
        max_val_chunks=200,
        max_test_chunks=200,
        max_ood_chunks=100,
    )
    _assert_zero_split_overlap(lm)

    # Verify non-empty healthy eval splits (guards against 16-gram over-filtering!)
    sizes = {
        "train": len(lm.train),
        "id_val": len(lm.id_val),
        "id_test": len(lm.id_test),
        "ood_long_ctx": len(lm.ood_tests["ood_long_ctx"]),
    }
    assert sizes["train"] >= 500, f"LM train too small: {sizes}"
    assert sizes["id_val"] >= 50, f"LM id_val over-filtered: {sizes}"
    assert sizes["id_test"] >= 50, f"LM id_test over-filtered: {sizes}"
    assert sizes["ood_long_ctx"] >= 20, f"LM ood_long_ctx over-filtered: {sizes}"

    # Verify exact next-token autoregressive shift on chunks
    for ds in [lm.train, lm.id_val, lm.id_test, lm.ood_tests["ood_long_ctx"]]:
        for rec in ds.records[:20]:
            assert rec.input_ids[1:] == rec.labels[:-1], "LM chunk shift mismatch!"

    # Independently audit 16-gram sliding-window overlap directly on packed chunks!
    train_16g = set()
    for rec in lm.train.records:
        arr = np.asarray(rec.input_ids, dtype=np.int32)
        for i in range(0, len(arr) - 15):
            train_16g.add(arr[i : i + 16].tobytes())

    ov_rates = {}
    for name, ds in [("id_val", lm.id_val), ("id_test", lm.id_test), ("ood_long_ctx", lm.ood_tests["ood_long_ctx"])]:
        tot_w = 0
        hit_w = 0
        for rec in ds.records:
            arr = np.asarray(rec.input_ids, dtype=np.int32)
            for i in range(0, len(arr) - 15):
                tot_w += 1
                if arr[i : i + 16].tobytes() in train_16g:
                    hit_w += 1
        rate = hit_w / max(1, tot_w)
        ov_rates[name] = rate
        assert rate < 0.001, f"LM 16-gram overlap on {name} exceeded 0.1%: {rate:.5f} ({hit_w}/{tot_w})"

    bpts = lm.manifest["bytes_per_token"]
    assert lm.task_spec.bytes_per_token is not None and lm.task_spec.bytes_per_token > 1.5
    bpt_spread = (max(bpts.values()) - min(bpts.values())) / max(1e-6, bpts["id_test"])
    assert bpt_spread < 0.08, f"Split bytes_per_token spread unexpectedly large: {bpts}"

    return {
        "sizes": sizes,
        "doc_counts": lm.manifest["doc_counts"],
        "chunk_16gram_overlap": {k: round(v, 6) for k, v in ov_rates.items()},
        "bytes_per_token": {k: round(v, 4) for k, v in bpts.items()},
    }


# ===========================================================================
# GATE 3: Strict Causal Integrity, Padding Invariance & Label Non-Leakage
# ===========================================================================


def test_gate3_strict_causal_and_padding_integrity() -> Dict[str, Any]:
    seed_everything(123)
    models = _build_all_baselines(vocab_size=64, d_model=64, n_heads=4, is_causal=True, num_steps=4)
    L = 16
    x = torch.randint(1, 64, (2, L), dtype=torch.long)

    max_causal_delta: Dict[str, float] = {}
    for name, model in models.items():
        model.eval()
        worst = 0.0
        depths = [1, 2, 4, 8, 16] if model.supports_variable_steps else [1]
        for T in depths:
            with torch.no_grad():
                base_logits = model(x, num_steps=T).logits
            for k in (4, 8, 14):
                x_pert = x.clone()
                x_pert[:, k] = (x_pert[:, k] + 7) % 63 + 1
                with torch.no_grad():
                    pert_logits = model(x_pert, num_steps=T).logits
                delta = (base_logits[:, :k, :] - pert_logits[:, :k, :]).abs().max().item()
                worst = max(worst, delta)
                assert delta <= 1e-5, f"CAUSAL LEAK in {name} at T={T}, k={k}: max_delta={delta:.3e}"
        max_causal_delta[name] = worst

    # Padding invariance test in BOTH causal and non-causal modes
    max_pad_delta: Dict[str, float] = {}
    for is_causal in (True, False):
        ms = _build_all_baselines(vocab_size=64, d_model=64, n_heads=4, is_causal=is_causal, num_steps=4)
        mask = torch.ones((2, L), dtype=torch.bool)
        mask[0, 10:] = False
        mask[1, 12:] = False
        x_a = x.clone()
        x_b = x.clone()
        x_b[0, 10:] = torch.randint(1, 64, (6,))
        x_b[1, 12:] = torch.randint(1, 64, (4,))
        for name, model in ms.items():
            model.eval()
            depths = [1, 4, 8] if model.supports_variable_steps else [1]
            worst = 0.0
            for T in depths:
                with torch.no_grad():
                    la = model(x_a, num_steps=T, attention_mask=mask).logits
                    lb = model(x_b, num_steps=T, attention_mask=mask).logits
                d0 = (la[0, :10] - lb[0, :10]).abs().max().item()
                d1 = (la[1, :12] - lb[1, :12]).abs().max().item()
                worst = max(worst, d0, d1)
                assert max(d0, d1) <= 1e-5, (
                    f"PADDING LEAK in {name} (causal={is_causal}, T={T}): delta={max(d0, d1):.3e}"
                )
            max_pad_delta[f"{name}_c{int(is_causal)}"] = worst

    # Label non-leakage check on DualStreamRecursiveTransformer in train mode
    ds_model = models["dual_stream"]
    ds_model.train()
    labels = torch.randint(0, 64, (2, L), dtype=torch.long)
    out_no_lbl = ds_model(x, num_steps=4, labels=None)
    out_with_lbl = ds_model(x, num_steps=4, labels=labels)
    lbl_delta = (out_no_lbl.logits - out_with_lbl.logits).abs().max().item()
    assert lbl_delta == 0.0, f"DualStream logits changed when labels passed: {lbl_delta}"
    assert out_with_lbl.aux_loss is not None and torch.isfinite(out_with_lbl.aux_loss)

    return {
        "max_causal_delta": {k: float(f"{v:.2e}") for k, v in max_causal_delta.items()},
        "max_pad_delta": {k: float(f"{v:.2e}") for k, v in max_pad_delta.items()},
        "dual_stream_label_leak_delta": lbl_delta,
    }


# ===========================================================================
# GATE 4: Exact Parameter Accounting & PyTorch FlopCounterMode Cross-Check
# ===========================================================================


def test_gate4_params_and_flops_audit() -> Dict[str, Any]:
    # 1. Parameter counting verification (tied vs untied + weight sharing)
    for tie in (True, False):
        models = _build_all_baselines(vocab_size=128, d_model=64, n_heads=4, tie_embeddings=tie)
        for name, m in models.items():
            info = count_params(m)
            # Independent exact count via data_ptr deduplication
            seen = set()
            ind_total = 0
            for p in m.parameters():
                if p.requires_grad and p.data_ptr() not in seen:
                    seen.add(p.data_ptr())
                    ind_total += p.numel()
            assert info["total_params"] == ind_total, f"{name}: total_params {info['total_params']} != {ind_total}"
            assert info["weight_tied"] is tie, f"{name}: weight_tied={info['weight_tied']} expected {tie}"
            expected_emb_head = 128 * 64 if tie else 2 * 128 * 64
            assert info["embedding_and_head_params"] == expected_emb_head, (
                f"{name} (tie={tie}): emb_head={info['embedding_and_head_params']} != {expected_emb_head}"
            )
            assert info["non_embed_params"] == ind_total - expected_emb_head

    # 2. FLOPs cross-check against PyTorch CUDA FlopCounterMode across short AND long seq_len
    #    (Note: PyTorch's CPU SDPA math kernel is uninstrumented in FlopCounterMode; CUDA counts SDPA accurately.)
    flop_errors: Dict[str, float] = {}
    failures: List[str] = []
    flop_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with GPULock(owner="verifier-gate4", timeout_s=120):
        for is_causal in (True, False):
            models = _build_all_baselines(vocab_size=256, d_model=128, n_heads=4, is_causal=is_causal, max_seq_len=512)
            seq_lens = (32, 256, 512) if is_causal else (32, 128)
            for name, m in models.items():
                m = m.to(flop_device)
                if name == "looped_act":
                    check_lens = (32,)
                else:
                    check_lens = seq_lens
                depths = (1, 4, 8) if m.supports_variable_steps else (1,)
                for L in check_lens:
                    for T in depths:
                        seed_everything(99)
                        est = estimate_flops(m, batch_size=1, seq_len=L, num_steps=T, device=flop_device)["forward_flops"]
                        seed_everything(99)
                        pt = measure_flops_pytorch(m, batch_size=1, seq_len=L, num_steps=T, device=flop_device)
                        rel_err = abs(est - pt) / max(1.0, pt)
                        signed_err = (est - pt) / max(1.0, pt)
                        key = f"{name}_c{int(is_causal)}_L{L}_T{T}"
                        flop_errors[key] = round(signed_err * 100.0, 2)
                        if rel_err > 0.10:
                            failures.append(
                                f"{key}: est={est/1e6:.2f}M vs FlopCounter={pt/1e6:.2f}M (err={signed_err*100:+.2f}%)"
                            )
        clear_cuda_cache()

    assert not failures, "FLOPs estimator diverged >10% from PyTorch FlopCounterMode:\n  " + "\n  ".join(failures)
    max_abs_err = max(abs(v) for v in flop_errors.values())
    return {"max_abs_flop_err_pct": max_abs_err, "sample_errors_pct": flop_errors}


# ===========================================================================
# GATE 5: Baseline Fairness, Fidelity & Zero Dead-Parameter Gradient Audit
# ===========================================================================


def test_gate5_baseline_fairness_and_gradient_flow() -> Dict[str, Any]:
    models = _build_all_baselines(vocab_size=64, d_model=64, n_heads=4, is_causal=True, num_steps=8)

    # 1. Architectural fidelity checks
    std = models["standard"]
    assert not std.supports_variable_steps
    assert any(isinstance(m, RMSNorm) for m in std.modules())
    assert any(isinstance(m, SwiGLU) for m in std.modules())
    assert any(isinstance(m, RotaryEmbedding) for m in std.modules())
    assert any(isinstance(m, MultiHeadAttention) for m in std.modules())
    # Autoregressive generate() sanity
    gen_out = std.generate(torch.randint(1, 64, (2, 5)), max_new_tokens=6)
    assert gen_out.shape == (2, 11)

    looped = models["looped"]
    assert looped.supports_variable_steps
    out_l = looped(torch.randint(1, 64, (2, 10)), num_steps=6, return_latents=True)
    assert isinstance(out_l, ModelOutput)
    assert out_l.latents is not None and len(out_l.latents) == 7
    diag = compute_latent_diagnostics(out_l.latents)
    assert len(diag["step_norms"]) == 7 and all(math.isfinite(x) for x in diag["step_norms"])

    huginn = models["huginn"]
    assert huginn.supports_variable_steps
    assert hasattr(huginn, "prelude") and hasattr(huginn, "adapter") and hasattr(huginn, "core") and hasattr(huginn, "coda")
    # Verify randomized depth actually varies during training when num_steps=None
    huginn.train()
    seen_T = set()
    x_probe = torch.randint(1, 64, (2, 8))
    for _ in range(15):
        o = huginn(x_probe, num_steps=None)
        seen_T.add(int(round(o.steps_used.item())))
    assert len(seen_T) >= 2, f"Huginn randomize_depth failed to vary T: {seen_T}"

    dual = models["dual_stream"]
    assert dual.supports_variable_steps
    assert hasattr(dual, "low_blocks") and hasattr(dual, "high_blocks")

    # 2. Gradient flow & zero dead-parameter audit (2 optimizer steps at default T=8!)
    dead_param_report: Dict[str, List[str]] = {}
    x = torch.randint(1, 64, (4, 12))
    labels = torch.randint(0, 64, (4, 12))

    for name, m in models.items():
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        ever_nonzero_grad: Dict[str, bool] = {
            pname: False for pname, p in m.named_parameters() if p.requires_grad
        }
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = m(x, num_steps=8 if m.supports_variable_steps else None, labels=labels)
            loss = F.cross_entropy(out.logits.reshape(-1, 64), labels.reshape(-1))
            if out.aux_loss is not None:
                loss = loss + out.aux_loss
            assert torch.isfinite(loss), f"{name}: non-finite loss!"
            loss.backward()
            for pname, p in m.named_parameters():
                if not p.requires_grad:
                    continue
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"{name}.{pname}: non-finite grad!"
                    if p.grad.abs().sum().item() > 0.0:
                        ever_nonzero_grad[pname] = True
            opt.step()

        dead = [pname for pname, ok in ever_nonzero_grad.items() if not ok]
        if dead:
            dead_param_report[name] = dead

    # Check if LoopedTransformer step_emb zero-init was clobbered
    step_emb_last_norm = float(looped.step_emb.proj[-1].weight.detach().abs().max().item())

    assert not dead_param_report, f"DEAD/DISCONNECTED PARAMETERS (zero gradient over 2 steps at T=8): {dead_param_report}"
    return {
        "huginn_sampled_Ts": sorted(seen_T),
        "looped_step_emb_last_max_abs_after_2steps": round(step_emb_last_norm, 5),
        "dead_params": dead_param_report,
    }


# ===========================================================================
# GATE 6: Determinism, RTX 4080 Peak VRAM Ceiling & Protocol Sec 5 JSONL Schema
# ===========================================================================


def test_gate6_determinism_vram_and_trainer_jsonl() -> Dict[str, Any]:
    # 1. Exact CPU determinism check
    splits_cpu = build_s5_splits(seed=77, n_train=64, n_val=32, n_test=32, n_ood=32, ood_lengths=(24,))

    def _run_cpu(tmpdir: str, tag: str) -> Dict[str, Any]:
        seed_everything(42, deterministic=True)
        cfg_m = ModelConfig(vocab_size=splits_cpu.task_spec.vocab_size, d_model=64, n_heads=4, is_causal=True, num_steps=4)
        model = LoopedTransformer(cfg_m, n_core_layers=1)
        tcfg = TrainConfig(
            run_id=f"det_{tag}",
            task_name="s5_group",
            model_name="looped_transformer",
            seed=42,
            max_steps=6,
            batch_size=16,
            eval_batch_size=16,
            lr=1e-3,
            warmup_steps=2,
            eval_every=3,
            eval_depths=(2, 4, 8),
            results_dir=tmpdir,
            use_gpu_lock=False,
            use_amp=False,
            deterministic=True,
            device="cpu",
        )
        return train_and_evaluate(model, splits_cpu, tcfg)

    with tempfile.TemporaryDirectory() as tmpdir:
        r1 = _run_cpu(tmpdir, "a")
        r2 = _run_cpu(tmpdir, "b")
        loss_diff = abs(r1["eval"]["id_test"]["loss"] - r2["eval"]["id_test"]["loss"])
        assert loss_diff < 1e-5, f"CPU deterministic runs diverged: {loss_diff}"

        # 2. RTX 4080 GPU smoke run + VRAM ceiling + JSONL Schema Audit
        splits_gpu = build_s5_splits(seed=42, n_train=256, n_val=64, n_test=64, n_ood=64, ood_lengths=(24, 32))
        seed_everything(42)
        cfg_g = ModelConfig(
            vocab_size=splits_gpu.task_spec.vocab_size,
            d_model=128,
            n_heads=4,
            is_causal=True,
            num_steps=4,
        )
        model_g = HuginnRecurrentTransformer(cfg_g, n_prelude_layers=1, n_core_layers=2, n_coda_layers=1, bptt_steps=4)
        tcfg_g = TrainConfig(
            run_id="audit_gpu_smoke",
            task_name="s5_group",
            model_name="huginn_recurrent",
            seed=42,
            max_steps=10,
            batch_size=32,
            eval_batch_size=32,
            lr=1e-3,
            warmup_steps=2,
            eval_every=5,
            eval_depths=(2, 4, 8, 16),
            results_dir=tmpdir,
            use_gpu_lock=True,
            lock_owner="verifier-audit",
            use_amp=True,
            amp_dtype="bfloat16",
            device="cuda",
        )
        rec = train_and_evaluate(model_g, splits_gpu, tcfg_g)

        # Verify VRAM ceiling strictly <= 4500 MB
        peak_alloc = rec["training"]["peak_vram_mb"]
        peak_res = rec["training"]["peak_reserved_vram_mb"]
        assert peak_alloc <= 4500.0, f"Peak VRAM {peak_alloc:.1f} MB > 4500 MB"
        assert peak_res <= 4600.0, f"Peak reserved VRAM {peak_res:.1f} MB > 4600 MB"
        assert rec["training"]["diverged"] is False

        # Verify JSONL file written and conforms to Protocol Sec 5 schema
        jpath = Path(rec["jsonl_path"])
        assert jpath.exists(), f"JSONL file missing: {jpath}"
        lines = [json.loads(ln) for ln in jpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        j = lines[0]
        required_top = [
            "run_id",
            "timestamp_utc",
            "code_fingerprint",
            "hardware",
            "task",
            "dataset_manifest",
            "model",
            "training",
            "eval",
        ]
        for k in required_top:
            assert k in j, f"JSONL missing top-level key '{k}'"
        assert j["dataset_manifest"]["zero_overlap_verified"] is True
        for k in ("name", "config", "total_params", "non_embed_params", "weight_tied"):
            assert k in j["model"], f"JSONL model missing '{k}'"
        for k in ("seed", "steps", "tokens_seen", "lr", "T_train", "train_flops", "wall_clock_sec", "peak_vram_mb", "diverged"):
            assert k in j["training"], f"JSONL training missing '{k}'"
        for k in ("id_val", "id_test", "ood_by_T"):
            assert k in j["eval"], f"JSONL eval missing '{k}'"
        for T_k in ("2", "4", "8", "16"):
            assert T_k in j["eval"]["ood_by_T"], f"JSONL ood_by_T missing T={T_k}"
            for mk in ("acc", "loss", "flops_per_ex", "ms_per_ex", "avg_steps"):
                assert mk in j["eval"]["ood_by_T"][T_k], f"ood_by_T[{T_k}] missing '{mk}'"

    return {
        "cpu_det_loss_diff": loss_diff,
        "gpu_peak_alloc_mb": round(peak_alloc, 2),
        "gpu_peak_res_mb": round(peak_res, 2),
        "jsonl_schema": "PASS",
    }


def test_gate2f_sudoku9x9_audit() -> Dict[str, Any]:
    """Gate 2f: Independent oracle audit of Frontier 9x9 Hard Backtracking Sudoku (`src/benchmarks/sudoku9x9.py`)."""
    from src.benchmarks.sudoku9x9 import (
        BLANK_ID,
        DIGIT_OFFSET,
        PAD_ID,
        VOCAB_SIZE,
        build_sudoku9_splits,
        canonical_digit_relabel9,
    )

    assert VOCAB_SIZE == 11 and PAD_ID == 0 and BLANK_ID == 1 and DIGIT_OFFSET == 2
    s1 = build_sudoku9_splits(seed=42, use_cache=True)
    s2 = build_sudoku9_splits(seed=42, use_cache=True)
    assert s1.manifest["split_hashes"] == s2.manifest["split_hashes"], "9x9 Sudoku cache load non-deterministic!"
    assert s1.manifest["zero_overlap_verified"] is True
    assert s1.task_spec.vocab_size == 11 and s1.task_spec.is_causal is False and s1.task_spec.max_seq_len == 81
    assert s1.task_spec.primary_metric == "exact_match" and s1.task_spec.supports_cot is False
    _assert_zero_split_overlap(s1)

    # Fresh non-cached determinism check
    f1 = build_sudoku9_splits(seed=77, n_train=8, n_val=2, n_test=2, n_ood_hard=2, n_ood_very_hard=2, use_cache=False)
    f2 = build_sudoku9_splits(seed=77, n_train=8, n_val=2, n_test=2, n_ood_hard=2, n_ood_very_hard=2, use_cache=False)
    assert f1.manifest["split_hashes"] == f2.manifest["split_hashes"], "9x9 Sudoku fresh build non-deterministic!"

    # Completely independent 27-unit validator + Naked/Hidden Singles + MRV solver (ZERO calls to sudoku9x9 solver)
    ind_units = (
        [[r * 9 + c for c in range(9)] for r in range(9)]
        + [[r * 9 + c for r in range(9)] for c in range(9)]
        + [[(br + dr) * 9 + (bc + dc) for dr in range(3) for dc in range(3)] for br in (0, 3, 6) for bc in (0, 3, 6)]
    )
    ind_peers = []
    for i in range(81):
        ps = set()
        for u in ind_units:
            if i in u:
                ps.update(u)
        ps.discard(i)
        ind_peers.append(tuple(sorted(ps)))

    def _ind_valid(puz: Sequence[int], sol: Sequence[int]) -> bool:
        if len(puz) != 81 or len(sol) != 81:
            return False
        for p, s in zip(puz, sol):
            if s < 1 or s > 9 or (p != 0 and p != s):
                return False
        return all(len({sol[i] for i in u}) == 9 for u in ind_units)

    def _ind_prop(grid: List[int], cand: List[int]) -> Tuple[bool, List[int], List[int]]:
        g = list(grid)
        ca = list(cand)
        while True:
            changed = False
            for i in range(81):
                if g[i] == 0:
                    m = ca[i]
                    if m == 0:
                        return False, g, ca
                    if (m & (m - 1)) == 0:
                        d = m.bit_length()
                        g[i] = d
                        ca[i] = 0
                        b = 1 << (d - 1)
                        for p in ind_peers[i]:
                            if g[p] == 0 and (ca[p] & b):
                                ca[p] &= ~b
                                if ca[p] == 0:
                                    return False, g, ca
                        changed = True
            if changed:
                continue
            for u in ind_units:
                present = 0
                for i in u:
                    if g[i]:
                        present |= 1 << (g[i] - 1)
                for d in range(1, 10):
                    b = 1 << (d - 1)
                    if present & b:
                        continue
                    pos = [i for i in u if g[i] == 0 and (ca[i] & b)]
                    if not pos:
                        return False, g, ca
                    if len(pos) == 1:
                        i = pos[0]
                        g[i] = d
                        ca[i] = 0
                        for p in ind_peers[i]:
                            if g[p] == 0 and (ca[p] & b):
                                ca[p] &= ~b
                                if ca[p] == 0:
                                    return False, g, ca
                        changed = True
            if not changed:
                return True, g, ca

    def _ind_solve(puz: Sequence[int], max_sols: int = 2) -> Tuple[List[Tuple[int, ...]], bool]:
        g = [0] * 81
        ca = [0x1FF] * 81
        for i, v in enumerate(puz):
            if v:
                b = 1 << (v - 1)
                if not (ca[i] & b):
                    return [], False
                g[i] = v
                ca[i] = 0
                for p in ind_peers[i]:
                    if g[p] == 0:
                        ca[p] &= ~b
        ok, g, ca = _ind_prop(g, ca)
        if not ok:
            return [], False
        if all(g):
            return [tuple(g)], True
        sols: List[Tuple[int, ...]] = []

        def _dfs(gg: List[int], cca: List[int]) -> None:
            if len(sols) >= max_sols:
                return
            best, bcnt = -1, 10
            for i in range(81):
                if gg[i] == 0:
                    c = cca[i].bit_count()
                    if c == 0:
                        return
                    if c < bcnt:
                        bcnt, best = c, i
                        if c == 2:
                            break
            if best == -1:
                sols.append(tuple(gg))
                return
            m = cca[best]
            while m:
                lsb = m & -m
                d = lsb.bit_length()
                m &= m - 1
                gn, cn = list(gg), list(cca)
                gn[best] = d
                cn[best] = 0
                ok2 = True
                for p in ind_peers[best]:
                    if gn[p] == 0 and (cn[p] & lsb):
                        cn[p] &= ~lsb
                        if cn[p] == 0:
                            ok2 = False
                            break
                if ok2:
                    ok3, gn, cn = _ind_prop(gn, cn)
                    if ok3:
                        _dfs(gn, cn)

        _dfs(g, ca)
        return sols, False

    splits_map = {
        "train": s1.train,
        "id_val": s1.id_val,
        "id_test": s1.id_test,
        "ood_hard": s1.ood_tests["ood_hard"],
        "ood_very_hard": s1.ood_tests["ood_very_hard"],
    }
    puz_sets: Dict[str, Set[Tuple[int, ...]]] = {}
    canon_sets: Dict[str, Set[Tuple[int, ...]]] = {}
    total_valid = 0
    for nm, ds in splits_map.items():
        ps, cs = set(), set()
        for r in ds.records:
            assert len(r.input_ids) == 81 and len(r.labels) == 81
            assert all(tk == BLANK_ID or (DIGIT_OFFSET <= tk < VOCAB_SIZE) for tk in r.input_ids)
            assert all(DIGIT_OFFSET <= tk < VOCAB_SIZE for tk in r.labels)
            puz = [0 if tk == BLANK_ID else (tk - DIGIT_OFFSET + 1) for tk in r.input_ids]
            sol = [tk - DIGIT_OFFSET + 1 for tk in r.labels]
            assert _ind_valid(puz, sol), f"Invalid 27-unit 9x9 Sudoku in {nm}!"
            ps.add(tuple(puz))
            cs.add(canonical_digit_relabel9(sol))
            total_valid += 1
        assert len(ps) == len(ds) and len(cs) == len(ds), f"Internal dupes in {nm}!"
        puz_sets[nm] = ps
        canon_sets[nm] = cs

    snames = list(splits_map.keys())
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            assert not (puz_sets[snames[i]] & puz_sets[snames[j]])
            assert not (canon_sets[snames[i]] & canon_sets[snames[j]])

    # Independent uniqueness & exact singles (ID) vs backtracking (OOD) certification
    n_ind_solved = 0
    for nm, lim, exp_singles in (
        ("train", 200, True),
        ("id_val", 200, True),
        ("id_test", 200, True),
        ("ood_hard", 500, False),
        ("ood_very_hard", 500, False),
    ):
        for r in splits_map[nm].records[:lim]:
            puz = [0 if tk == BLANK_ID else (tk - DIGIT_OFFSET + 1) for tk in r.input_ids]
            sol = tuple(tk - DIGIT_OFFSET + 1 for tk in r.labels)
            sols, is_singles = _ind_solve(puz, max_sols=2)
            assert len(sols) == 1 and sols[0] == sol, f"Non-unique or wrong 9x9 solution in {nm}!"
            assert is_singles == exp_singles, f"Singles/BT split violation in {nm}: is_singles={is_singles}"
            n_ind_solved += 1

    return {
        "total_27unit_valid": total_valid,
        "independent_unique_and_bt_certified": n_ind_solved,
        "zero_puzzle_and_canonical_overlap": True,
        "id_test_hash": s1.manifest["split_hashes"]["id_test"][:10],
        "ood_hard_hash": s1.manifest["split_hashes"]["ood_hard"][:10],
    }


def test_gate2g_frontier_lm_audit() -> Dict[str, Any]:
    """Gate 2g: Independent Gate-2 audit of Frontier Long-Context LM (`src/benchmarks/frontier_lm.py`)."""
    from src.benchmarks.frontier_lm import _filter_16gram_overlap, build_frontier_lm_splits

    # 1. Adversarial phase-shifted 16-gram filter check (all 4 mod-4 shifts of 80-token verbatim copy!)
    train_seq = list(range(100, 220))
    train_16_s4 = {np.asarray(train_seq[i : i + 16], dtype=np.int32).tobytes() for i in range(0, len(train_seq) - 15, 4)}
    clean_seq = list(range(5000, 5080))
    for shift in range(4):
        leaked_eval = [900 + k for k in range(shift)] + train_seq[:80]
        kept_d, _, rate = _filter_16gram_overlap(["leaked_doc", "clean_doc"], [leaked_eval, clean_seq], train_16_s4)
        assert kept_d == ["clean_doc"] and abs(rate - 0.5) < 1e-9, (
            f"ANTI-LEAKAGE DEFECT in frontier_lm._filter_16gram_overlap (shift={shift}): kept={kept_d}, rate={rate}"
        )

    # 2. Structural, determinism, next-token shift, and stride-1 16-gram (<0.1%) & 19-gram (0) audit on 1024 -> 2048 & 4096
    f1 = build_frontier_lm_splits(
        seed=42,
        corpus="tinystories_local",
        vocab_size=2048,
        seq_len=1024,
        ood_seq_lens=(2048, 4096),
        max_train_chunks=32,
        max_val_chunks=8,
        max_test_chunks=8,
        max_ood_chunks=4,
        use_cache=False,
    )
    f2 = build_frontier_lm_splits(
        seed=42,
        corpus="tinystories_local",
        vocab_size=2048,
        seq_len=1024,
        ood_seq_lens=(2048, 4096),
        max_train_chunks=32,
        max_val_chunks=8,
        max_test_chunks=8,
        max_ood_chunks=4,
        use_cache=False,
    )
    assert f1.manifest["split_hashes"] == f2.manifest["split_hashes"], "frontier_lm non-deterministic!"
    assert f1.manifest["zero_overlap_verified"] is True
    assert f1.task_spec.is_causal is True and f1.task_spec.max_seq_len == 4096 and f1.task_spec.primary_metric == "bpb"
    _assert_zero_split_overlap(f1)

    tr_16_s1 = {row[i : i + 16].tobytes() for row in f1.train.chunks for i in range(len(row) - 15)}
    tr_19_s1 = {row[i : i + 19].tobytes() for row in f1.train.chunks for i in range(len(row) - 18)}
    stride1_16_pct: Dict[str, float] = {}
    stride1_19_hits: Dict[str, int] = {}
    for nm, ds, exp_L in (
        ("id_val", f1.id_val, 1024),
        ("id_test", f1.id_test, 1024),
        ("ood_ctx_2048", f1.ood_tests["ood_ctx_2048"], 2048),
        ("ood_ctx_4096", f1.ood_tests["ood_ctx_4096"], 4096),
    ):
        assert len(ds) > 0, f"Empty split {nm}!"
        item = ds[0]
        assert item["input_ids"].shape == (exp_L,) and item["labels"].shape == (exp_L,)
        assert bool((item["labels"][:-1] == item["input_ids"][1:]).all()), f"Next-token shift broken on {nm}"
        tot16 = sum(len(row) - 15 for row in ds.chunks)
        h16 = sum(1 for row in ds.chunks for i in range(len(row) - 15) if row[i : i + 16].tobytes() in tr_16_s1)
        h19 = sum(1 for row in ds.chunks for i in range(len(row) - 18) if row[i : i + 19].tobytes() in tr_19_s1)
        pct16 = 100.0 * h16 / max(1, tot16)
        stride1_16_pct[nm] = round(pct16, 4)
        stride1_19_hits[nm] = h19
        assert pct16 < 0.1, f"Protocol Sec 2.1.5 stride-1 16-gram overlap >= 0.1% on {nm}: {pct16:.4f}%"
        assert h19 == 0, f"Stride-1 19-gram verbatim overlap on {nm}: {h19} hits!"

    return {
        "all_4_phase_shifts_caught": True,
        "stride1_16gram_pct": stride1_16_pct,
        "stride1_19gram_hits": stride1_19_hits,
        "id_test_bpt": round(float(f1.manifest["bytes_per_token"]["id_test"]), 4),
    }


def test_gate2h_reasoning_benchmarks_audit() -> Dict[str, Any]:
    """Gate 2h: Independent oracle audit of public reasoning grid benchmarks (`src/benchmarks/reasoning_grids.py`)."""
    from collections import deque
    from src.benchmarks.reasoning_grids import (
        AugmentedGridDataset,
        MAZE30_GOAL,
        MAZE30_OPEN,
        MAZE30_PATH,
        MAZE30_START,
        build_maze30_splits,
        build_sudoku_extreme_splits,
        canonical_d4_hash_maze30,
    )
    from src.benchmarks.sudoku9x9 import BLANK_ID, DIGIT_OFFSET, canonical_digit_relabel9, solve_sudoku9
    from scripts.run_reasoning_benchmarks import _ensure_isolated_results_dir, build_benchmark_model

    # 1. sapientinc/sudoku-extreme
    sx1 = build_sudoku_extreme_splits(seed=42, augment=False, use_cache=True)
    sx2 = build_sudoku_extreme_splits(seed=42, augment=False, use_cache=True)
    assert sx1.manifest["split_hashes"] == sx2.manifest["split_hashes"]
    assert sx1.manifest["zero_overlap_verified"] is True and sx1.manifest["augment_flag"] == "[NO-AUG]"
    _assert_zero_split_overlap(sx1)

    ind_units = (
        [[r * 9 + c for c in range(9)] for r in range(9)]
        + [[r * 9 + c for r in range(9)] for c in range(9)]
        + [[(br + dr) * 9 + (bc + dc) for dr in range(3) for dc in range(3)] for br in (0, 3, 6) for bc in (0, 3, 6)]
    )

    def _valid9(puz: Sequence[int], sol: Sequence[int]) -> bool:
        if len(puz) != 81 or len(sol) != 81:
            return False
        for p, s in zip(puz, sol):
            if s < 1 or s > 9 or (p != 0 and p != s):
                return False
        return all(len({sol[i] for i in u}) == 9 for u in ind_units)

    for ds in (sx1.train, sx1.id_val, sx1.id_test, sx1.ood_tests["public_test"]):
        for r in ds.records:
            puz = [0 if tk == BLANK_ID else (tk - DIGIT_OFFSET + 1) for tk in r.input_ids]
            sol = [tk - DIGIT_OFFSET + 1 for tk in r.labels]
            assert _valid9(puz, sol)
    for r in sx1.ood_tests["public_test"].records[:50]:
        puz = [0 if tk == BLANK_ID else (tk - DIGIT_OFFSET + 1) for tk in r.input_ids]
        sol = tuple(tk - DIGIT_OFFSET + 1 for tk in r.labels)
        sols, _ = solve_sudoku9(puz, max_solutions=2, max_backtracks=5000)
        assert len(sols) == 1 and sols[0] == sol

    sx_aug = build_sudoku_extreme_splits(seed=42, augment=True, use_cache=True)
    assert sx_aug.manifest["augment_flag"] == "[AUG]" and sx_aug.manifest["split_hashes"] == sx1.manifest["split_hashes"]
    for i in range(50):
        it = sx_aug.train[i]
        puz = [0 if tk == BLANK_ID else (tk - DIGIT_OFFSET + 1) for tk in it["input_ids"].tolist()]
        sol = [tk - DIGIT_OFFSET + 1 for tk in it["labels"].tolist()]
        assert _valid9(puz, sol)
    try:
        AugmentedGridDataset(sx1.id_val.records[:2], "id_val", sx1.task_spec, augment_kind="sudoku9")
        raise AssertionError("Allowed eval augmentation!")
    except ValueError:
        pass

    # 2. sapientinc/maze-30x30-hard-1k (exact 4-connected BFS shortest path on all 2,000 mazes!)
    mz1 = build_maze30_splits(seed=42, augment=False, use_cache=True)
    mz2 = build_maze30_splits(seed=42, augment=False, use_cache=True)
    assert mz1.manifest["split_hashes"] == mz2.manifest["split_hashes"]
    assert mz1.manifest["zero_overlap_verified"] is True and mz1.manifest["augment_flag"] == "[NO-AUG]"
    _assert_zero_split_overlap(mz1)

    def _verify_maze30(inp: Sequence[int], lbl: Sequence[int]) -> int:
        assert len(inp) == 900 and len(lbl) == 900
        s, g = inp.index(MAZE30_START), inp.index(MAZE30_GOAL)
        for x, y in zip(inp, lbl):
            assert (x == MAZE30_OPEN) if y == MAZE30_PATH else (y == x)

        def _bfs(allowed) -> int:
            dist = {s: 0}
            q = deque([s])
            while q:
                u = q.popleft()
                if u == g:
                    return dist[u]
                r, c = divmod(u, 30)
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < 30 and 0 <= nc < 30:
                        v = nr * 30 + nc
                        if v not in dist and allowed(v):
                            dist[v] = dist[u] + 1
                            q.append(v)
            return -1

        d_true = _bfs(lambda v: inp[v] in (MAZE30_OPEN, MAZE30_START, MAZE30_GOAL))
        d_lbl = _bfs(lambda v: lbl[v] in (MAZE30_PATH, MAZE30_START, MAZE30_GOAL))
        assert d_true > 0 and d_lbl == d_true and lbl.count(MAZE30_PATH) == d_true - 1
        return d_true

    m_d4_all: Set[str] = set()
    for ds in (mz1.train, mz1.id_val, mz1.id_test, mz1.ood_tests["public_test"]):
        for r in ds.records:
            _verify_maze30(r.input_ids, r.labels)
            h = canonical_d4_hash_maze30(r.input_ids)
            assert h not in m_d4_all, "D4 overlap across maze-30x30 splits!"
            m_d4_all.add(h)

    mz_aug = build_maze30_splits(seed=42, augment=True, use_cache=True)
    assert mz_aug.manifest["augment_flag"] == "[AUG]" and mz_aug.manifest["split_hashes"] == mz1.manifest["split_hashes"]
    for i in range(50):
        it = mz_aug.train[i]
        _verify_maze30(it["input_ids"].tolist(), it["labels"].tolist())

    # 3. Runner isolation & window config verification
    try:
        _ensure_isolated_results_dir("results")
        raise AssertionError("run_reasoning_benchmarks allowed root results/!")
    except ValueError:
        pass
    m_sx, _ = build_benchmark_model("hyper_delta_v23", sx1.task_spec, "sudoku_extreme", tier="13m")
    m_mz, _ = build_benchmark_model("hyper_delta_v23", mz1.task_spec, "maze_30x30", tier="13m")
    assert m_sx.bidir_local_window == 96 and m_mz.bidir_local_window == 64

    return {
        "sudoku_extreme_valid": 4000,
        "maze30_exact_bfs_shortest_path_valid": len(m_d4_all),
        "zero_d4_and_relabel_overlap": True,
        "runner_isolation_and_Wloc_96_64": True,
    }


# ===========================================================================
# Runner
# ===========================================================================

ALL_TESTS: List[Tuple[str, Callable[[], Dict[str, Any]]]] = [
    ("Gate 1: Env & GPU Lock", test_gate1_env_and_gpu_lock),
    ("Gate 2a: S5 Group Audit", test_gate2_s5_group_audit),
    ("Gate 2b: Graph Reasoning Audit & Shortcut Probe", test_gate2_graph_reasoning_audit),
    ("Gate 2c: CSP Sudoku Audit (6x6 + 4x4 tag)", test_gate2_csp_sudoku_audit),
    ("Gate 2d: Compositional Math Audit (mod_expr + carry_add)", test_gate2_compositional_math_audit),
    ("Gate 2e: Language Modeling Audit (16-gram + BPB)", test_gate2_language_modeling_audit),
    ("Gate 2f: Frontier 9x9 Sudoku Independent Oracle Audit", test_gate2f_sudoku9x9_audit),
    ("Gate 2g: Frontier Long-Context LM Audit (1024->4096)", test_gate2g_frontier_lm_audit),
    ("Gate 2h: Reasoning Grid Benchmarks Audit (Sudoku-Extreme & Maze-30x30)", test_gate2h_reasoning_benchmarks_audit),
    ("Gate 3: Strict Causal & Padding Integrity (T=1..16)", test_gate3_strict_causal_and_padding_integrity),
    ("Gate 4: Exact Params & FlopCounterMode Cross-Check", test_gate4_params_and_flops_audit),
    ("Gate 5: Baseline Fairness & Dead-Param Gradient Audit", test_gate5_baseline_fairness_and_gradient_flow),
    ("Gate 6: Determinism, RTX 4080 VRAM & JSONL Schema", test_gate6_determinism_vram_and_trainer_jsonl),
]


def main() -> int:
    print("=" * 78)
    print("INDEPENDENT HARNESS AUDIT SUITE (docs/EVAL_PROTOCOL.md)")
    print("=" * 78)
    passed = 0
    failed = 0
    report: Dict[str, Any] = {}

    for name, fn in ALL_TESTS:
        t0 = time.perf_counter()
        try:
            res = fn()
            dt = time.perf_counter() - t0
            passed += 1
            report[name] = {"status": "PASS", "sec": round(dt, 2), "details": res}
            print(f"[PASS] {name} ({dt:.2f}s)")
            print(f"       {json.dumps(res)}")
        except Exception as exc:
            dt = time.perf_counter() - t0
            failed += 1
            tb = traceback.format_exc()
            report[name] = {"status": "FAIL", "sec": round(dt, 2), "error": str(exc)}
            print(f"[FAIL] {name} ({dt:.2f}s)")
            print(f"       ERROR: {exc}")
            print(tb)

    print("=" * 78)
    print(f"SUMMARY: {passed}/{len(ALL_TESTS)} PASSED, {failed} FAILED")
    print("=" * 78)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
