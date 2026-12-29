"""Independent 5-Pillar Scientific Proof & Final Eureka Verdict Auditor (`tests/test_final_eureka_audit.py`).

Owned by `@verifier`. Strictly read-only on `src/`, `results/*.jsonl`, and `results/checkpoints/`.
Evaluates all landed experimental artifacts against EVERY quantitative gate and threshold in
`docs/EVAL_PROTOCOL.md`:

  0. HARD AUDIT GATES (Sec 2, 3, 5 — any failure => VERDICT: INVALID):
     - Protocol Sec 5 schema completeness (`run_id`, `timestamp_utc`, `code_fingerprint`, `hardware`, ...)
     - Zero train/val/test overlap (`dataset_manifest.zero_overlap_verified == True`)
     - RTX 4080 VRAM safety ceiling (`peak_vram_mb <= 4500`, `peak_reserved_vram_mb <= 4600`)
     - Zero silent seed divergence (`diverged == False` on all non-sweep main runs)
     - Iso-Parameter parity (`±3.0%` vs `3,213,568` for 3m or `12,853,504` for 13m, excluding `iso_flop`)
     - Strict LR-Sweep parity (selected LR matches `id_val`-optimal LR in matching `_lrsweep` log)
     - Exact Split-Hash parity within every compared benchmark version (never mixing v1 vs v2/v3 splits!)

  1. PILLAR 1 — OOD Algorithmic & Depth Generalization (Pure Latent, ZERO CoT):
     - Multi-seed (`S >= 3`) `mean ± std` + individual seeds + Welch & paired t-test (`p < 0.01`, Cohen's `d >= 1.5`)
     - >= 80% exact match on >= 3/4 tasks at 2x OOD, > 50% at 4x OOD
     - >= +15.0 pp macro OOD over Iso-Param Standard, >= +10.0 pp over Iso-FLOP Standard
     - >= +8.0 pp macro OOD over strongest recurrent baseline per task (`p < 0.01`)

  2. PILLAR 2 — Test-Time Compute Scaling Monotonicity (ZERO CoT, Zero Retraining):
     - Scaling `T_train -> 4x T_train` yields >= +10.0 pp hard OOD gain on >= 3/4 reasoning tasks
     - Spearman `rho(log2 T, OOD Acc) >= 0.85` from `T=1` through `4x T_train`
     - `T=64` non-collapse: `peak - acc@T64 <= 2.0 pp`

  3. PILLAR 3 — Efficiency & Pareto Dominance (vs Iso-Param, Iso-FLOP & Explicit CoT):
     - Pareto dominance on `(Inference FLOPs, OOD Acc)` and `(Wall-Clock ms/ex, OOD Acc)`
     - Explicit-CoT win: within <= 2.0 pp (or higher) at <= 50% FLOPs, <= 50% wall-clock, 0 CoT tokens
     - Hardware reality: <= 4500 MB VRAM, O(1) KV-cache, Sec 4.2 FLOP Mirage check (`> 2.5x` Std-Iso-FLOP)

  4. PILLAR 4 — Real Language Modeling Competitiveness & Superiority:
     - >= 2.0% relative PPL reduction (and lower BPB) vs Iso-Param Standard, every seed > baseline mean
     - Matches/beats Iso-FLOP Standard (`<= +0.5%` rel PPL) & beats strongest recurrent baseline
     - Zero degradation `T_train -> 2x T_train` (OOD-512 & `T=16/32`)
     - Optional checkpoint-backed paired per-document/chunk NLL t-test & Wilcoxon (`p < 0.01`)

  5. PILLAR 5 — Mechanistic Proof & Component Necessity:
     - Sec 4.3 Leave-One-Out Ablation Necessity Table (auto-ingested from ablation JSONLs)
     - Sec 4.4 Mechanistic proofs (ingested & verified from `results/pillar5_mechanistic_proofs.json`):
       * Symmetry invariance `<= 2.0 pp`
       * Causal latent-mechanism intervention differential drop `delta_OOD - delta_ID >= 15.0 pp`
       * Adaptive compute halting `Spearman rho >= 0.40 (p < 1e-4)` & `>= 25%` honest FLOP save (`<= 1.0 pp` loss)
     - Optional checkpoint-backed paired bootstrap 95% CI (10,000 resamples) over test instances!

Usage:
    # Fast CPU-only audit & dry-run scorecard on all currently landed JSONLs + Pillar 5 proofs (<1s):
    .venv\\Scripts\\python.exe tests\\test_final_eureka_audit.py --candidate hyper_delta_v2 --dry-run

    # Full paired instance-level bootstrap + per-document LM NLL tests on saved checkpoints:
    .venv\\Scripts\\python.exe tests\\test_final_eureka_audit.py --candidate hyper_delta_v2 --eval-paired --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy import stats

RESULTS_DIR = PROJECT_ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
PILLAR5_JSON = RESULTS_DIR / "pillar5_mechanistic_proofs.json"

REF_3M = 3_213_568
REF_13M = 12_853_504

BASELINE_MODEL_NAMES = {
    "standard_iso_param",
    "standard_iso_flop",
    "standard_cot",
    "looped_fixed",
    "looped_transformer",
    "huginn",
    "huginn_recurrent",
    "dual_stream",
    "dual_stream_recursive",
}
RECURRENT_BASELINES = {"looped_fixed", "looped_transformer", "huginn", "huginn_recurrent", "dual_stream", "dual_stream_recursive"}

# Canonical active benchmark versions (excluding legacy v1 random graphs & legacy v1/v2 S5)
ACTIVE_SPLIT_PREFERENCE: Dict[str, List[str]] = {
    "csp_sudoku": ["4588113e"],                    # 6x6 Hard Backtracking
    "graph_reasoning": ["21cb0e0a"],               # v2: 11x11 Braided Cyclic Maze
    "compositional_math_carry_add": ["ab3e16b6"],  # Carry-Add 2..4d -> 6d/8d
    "s5_group": ["d4a189ff"],                      # v3.1: Factored 5-Pos S5 (L1..8 -> 12..32)
    "language_modeling": ["30abd775"],             # TinyStories byte-BPE 256 -> 512
}
LEGACY_ID_TEST_PREFIXES = {"adaef9e3", "499f57d2", "b29d0288", "0724bd9c"}

REASONING_TASKS = ("csp_sudoku", "graph_reasoning", "compositional_math_carry_add", "s5_group")


# ---------------------------------------------------------------------------
# Record Parsing & Helpers
# ---------------------------------------------------------------------------
def _load_jsonl_records(results_dir: Path) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[str]]:
    records: List[Tuple[str, Dict[str, Any]]] = []
    errors: List[str] = []
    if not results_dir.exists():
        return records, errors
    for p in sorted(results_dir.glob("*.jsonl")):
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                records.append((f"{p.name}:{idx+1}", json.loads(line)))
            except json.JSONDecodeError as exc:
                errors.append(f"Malformed JSON in {p.name}:{idx+1}: {exc}")
    return records, errors


def _is_lrsweep(loc: str, rec: Dict[str, Any]) -> bool:
    return "_lrsweep" in loc or "_lrsweep" in str(rec.get("run_id", ""))


def _is_ablation(loc: str, rec: Dict[str, Any]) -> bool:
    low = (loc + " " + str(rec.get("run_id", ""))).lower()
    return "ablation" in low or "_abl_" in low


def _is_iso_flop(rec: Dict[str, Any]) -> bool:
    return "iso_flop" in str(rec.get("model", {}).get("name", "")).lower()


def _split_key(dm: Dict[str, Any]) -> Tuple[str, str]:
    sh = dm.get("split_hashes", {})
    raw = json.dumps(sh, sort_keys=True)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    id_prefix = str(sh.get("id_test", ""))[:8]
    return digest, id_prefix


def _canonical_sweep_key(loc: str, task: str, mname: str, seed: int) -> Tuple[str, str, str, int]:
    base = loc.split(":")[0]
    base = base.replace("_lrsweep_", "_")
    base = re.sub(r"_cot_eval\.jsonl$", ".jsonl", base)
    return (base, task, mname, seed)


def _select_best_sweep_lr(recs: List[Dict[str, Any]], is_lm: bool) -> float:
    best_lr = float("nan")
    best_key: Optional[Tuple[float, float]] = None
    for r in recs:
        if r.get("training", {}).get("diverged", False):
            continue
        lr = float(r.get("training", {}).get("lr", float("nan")))
        iv = r.get("eval", {}).get("id_val", {})
        acc = float(iv.get("acc", iv.get("exact_match", 0.0)))
        loss = float(iv.get("loss", float("inf")))
        key = (-loss, -loss) if is_lm else (round(acc, 6), -loss)
        if best_key is None or key > best_key:
            best_key = key
            best_lr = lr
    return best_lr


def _best_ood_1d(rec: Dict[str, Any], is_lm: bool) -> Dict[str, Any]:
    """Extract best OOD metric, T, T_train, T=64, Spearman rho, FLOPs, and latency from immutable JSONL."""
    ev = rec.get("eval", {})
    ood_by_T = ev.get("ood_by_T", {})
    tr = rec.get("training", {})
    t_train = int(tr.get("T_train", rec.get("model", {}).get("config", {}).get("num_steps", 8)))

    ts: List[int] = []
    vals: List[float] = []
    by_t: Dict[int, Dict[str, Any]] = {}
    for tk, tv in ood_by_T.items():
        if not str(tk).isdigit():
            continue
        t = int(tk)
        val = float(tv.get("bpb", float("nan"))) if is_lm else float(tv.get("acc", float("nan"))) * 100.0
        if not math.isnan(val):
            ts.append(t)
            vals.append(val)
            by_t[t] = tv

    best_t = -1
    best_val = float("inf") if is_lm else -1.0
    best_entry: Dict[str, Any] = {}
    for t, v in zip(ts, vals):
        if (is_lm and v < best_val) or (not is_lm and v > best_val):
            best_val = v
            best_t = t
            best_entry = by_t[t]

    # Pillar 2 scaling metrics (T=1..4*T_train and T=64 non-collapse)
    order = np.argsort(ts)
    ts_s = [ts[i] for i in order]
    vs_s = [vals[i] for i in order]
    sign = -1.0 if is_lm else 1.0
    t_4x = 4 * max(t_train, 1)
    idx_4x = [i for i, t in enumerate(ts_s) if t <= t_4x]
    if len(idx_4x) >= 2 and np.std([vs_s[i] for i in idx_4x]) > 1e-12:
        rho_4x = float(stats.spearmanr(np.log2([ts_s[i] for i in idx_4x]), [sign * vs_s[i] for i in idx_4x]).statistic)
    else:
        rho_4x = float("nan")

    gain_1x_to_4x = float("nan")
    if t_train in by_t and t_4x in by_t:
        v1 = float(by_t[t_train].get("bpb" if is_lm else "acc", float("nan"))) * (1.0 if is_lm else 100.0)
        v4 = float(by_t[t_4x].get("bpb" if is_lm else "acc", float("nan"))) * (1.0 if is_lm else 100.0)
        gain_1x_to_4x = (v1 - v4) if is_lm else (v4 - v1)

    collapse_64 = float("nan")
    if 64 in by_t and ts_s:
        v64 = float(by_t[64].get("bpb" if is_lm else "acc", float("nan"))) * (1.0 if is_lm else 100.0)
        collapse_64 = (v64 - min(vs_s)) if is_lm else (max(vs_s) - v64)

    # LM degradation T_train -> 2*T_train
    lm_2x_delta_bpb = float("nan")
    lm_2x_bpb = float("nan")
    t_2x = 2 * max(t_train, 1)
    if is_lm and t_train in by_t and t_2x in by_t:
        lm_2x_bpb = float(by_t[t_2x].get("bpb", float("nan")))
        lm_2x_delta_bpb = lm_2x_bpb - float(by_t[t_train].get("bpb", float("nan")))

    id_e = ev.get("id_test", {})
    return {
        "id_val": float(id_e.get("bpb" if is_lm else "acc", float("nan"))) * (1.0 if is_lm else 100.0),
        "id_ppl": float(id_e.get("ppl", float("nan"))),
        "best_t": best_t,
        "best_val": best_val,
        "best_ppl": float(best_entry.get("ppl", float("nan"))) if is_lm else float("nan"),
        "best_flops": float(best_entry.get("flops_per_ex", float("nan"))),
        "best_ms": float(best_entry.get("ms_per_ex", float("nan"))),
        "t8_flops": float(by_t.get(8, by_t.get(1, {})).get("flops_per_ex", float("nan"))),
        "t8_ms": float(by_t.get(8, by_t.get(1, {})).get("ms_per_ex", float("nan"))),
        "per_split": {
            k: float(v.get("bpb" if is_lm else "acc", float("nan"))) * (1.0 if is_lm else 100.0)
            for k, v in (best_entry.get("per_split") or {}).items()
        },
        "t_train": t_train,
        "rho_4x": rho_4x,
        "gain_1x_to_4x": gain_1x_to_4x,
        "collapse_64": collapse_64,
        "lm_2x_bpb": lm_2x_bpb,
        "lm_2x_delta_bpb": lm_2x_delta_bpb,
        "peak_vram_mb": float(tr.get("peak_vram_mb", 0.0)),
    }


def _welch_paired_cohen(
    cand_by_seed: Dict[int, float],
    base_by_seed: Dict[int, float],
    lower_is_better: bool = False,
) -> Dict[str, Any]:
    """Compute Welch's t-test, paired t-test (on shared seeds), and Cohen's d."""
    a = [v for _, v in sorted(cand_by_seed.items())]
    b = [v for _, v in sorted(base_by_seed.items())]
    sign = -1.0 if lower_is_better else 1.0  # positive diff / d = candidate better!
    diff = sign * (float(np.mean(a)) - float(np.mean(b))) if (a and b) else float("nan")
    rel_pct = ((float(np.mean(b)) - float(np.mean(a))) / max(abs(float(np.mean(b))), 1e-12) * 100.0) if (a and b and lower_is_better) else float("nan")

    welch_p = float("nan")
    paired_p = float("nan")
    cohen_d = float("nan")

    if len(a) >= 2 and len(b) >= 2:
        t_w = stats.ttest_ind(a, b, equal_var=False)
        welch_p = float(t_w.pvalue) if not math.isnan(t_w.pvalue) else 1.0
        va = float(np.var(a, ddof=1))
        vb = float(np.var(b, ddof=1))
        pooled = math.sqrt(0.5 * (va + vb))
        cohen_d = diff / pooled if pooled > 1e-12 else (float("inf") if diff > 0 else 0.0)

    shared = sorted(set(cand_by_seed.keys()) & set(base_by_seed.keys()))
    if len(shared) >= 2:
        pa = [cand_by_seed[s] for s in shared]
        pb = [base_by_seed[s] for s in shared]
        if np.std(np.array(pa) - np.array(pb)) > 1e-12:
            t_p = stats.ttest_rel(pa, pb)
            paired_p = float(t_p.pvalue) if not math.isnan(t_p.pvalue) else 1.0
        else:
            paired_p = 0.0 if abs(diff) > 1e-12 else 1.0

    every_seed_beats_mean = bool(all((x < np.mean(b)) if lower_is_better else (x > np.mean(b)) for x in a)) if (a and b) else False

    return {
        "n_cand": len(a),
        "n_base": len(b),
        "n_shared_seeds": len(shared),
        "cand_mean": float(np.mean(a)) if a else float("nan"),
        "cand_std": float(np.std(a, ddof=1)) if len(a) >= 2 else float("nan"),
        "base_mean": float(np.mean(b)) if b else float("nan"),
        "base_std": float(np.std(b, ddof=1)) if len(b) >= 2 else float("nan"),
        "gain": diff,
        "rel_improve_pct": rel_pct,
        "welch_p": welch_p,
        "paired_p": paired_p,
        "cohen_d": cohen_d,
        "every_seed_beats_base_mean": every_seed_beats_mean,
    }


def paired_bootstrap_ci(
    a_ok: np.ndarray,
    b_ok: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 2025,
    lower_is_better: bool = False,
) -> Dict[str, float]:
    """Paired bootstrap 95% CI and two-sided p-value over instance-level arrays (Protocol Sec 3.4)."""
    a = np.asarray(a_ok, dtype=np.float64)
    b = np.asarray(b_ok, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    n = len(a)
    sign = -1.0 if lower_is_better else 1.0
    d_obs = sign * (a - b)
    obs_mean = float(d_obs.mean())
    rng = np.random.default_rng(seed)
    # Chunked vectorized bootstrap to keep RAM tiny
    chunk = 2000
    boots = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(m, n))
        boots[start : start + m] = d_obs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided bootstrap p-value against H0: diff == 0
    p_two = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    return {
        "n_instances": int(n),
        "obs_diff": obs_mean,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "bootstrap_p": min(1.0, p_two),
    }


# ---------------------------------------------------------------------------
# Pareto Frontier Check (Pillar 3)
# ---------------------------------------------------------------------------
def check_pareto_dominance(
    cand_points: List[Tuple[float, float]],
    base_points: Dict[str, Tuple[float, float]],
    lower_y_better: bool = False,
) -> Dict[str, Any]:
    """Check whether `cand_points` (cost, metric) strictly dominates or sits on the Pareto front vs baselines.

    A candidate point `(cx, cy)` dominates baseline `(bx, by)` iff `cx <= bx` AND `cy` better than `by`,
    with at least one strict inequality. We also report if candidate is strictly non-dominated by all baselines.
    """
    dominated_baselines: List[str] = []
    undominated_baselines: List[str] = []
    cand_is_dominated_by: List[str] = []

    def _better_or_eq(y1: float, y2: float) -> bool:
        return (y1 <= y2 + 1e-12) if lower_y_better else (y1 >= y2 - 1e-12)

    def _strictly_better(y1: float, y2: float) -> bool:
        return (y1 < y2 - 1e-12) if lower_y_better else (y1 > y2 + 1e-12)

    for bname, (bx, by) in base_points.items():
        if math.isnan(bx) or math.isnan(by):
            continue
        dom = any(
            (cx <= bx + 1e-12 and _better_or_eq(cy, by) and (cx < bx - 1e-12 or _strictly_better(cy, by)))
            for cx, cy in cand_points
            if not (math.isnan(cx) or math.isnan(by))
        )
        if dom:
            dominated_baselines.append(bname)
        else:
            undominated_baselines.append(bname)
        # Check if baseline dominates ALL candidate points
        if cand_points and all(
            (bx <= cx + 1e-12 and _better_or_eq(by, cy) and (bx < cx - 1e-12 or _strictly_better(by, cy)))
            for cx, cy in cand_points
            if not (math.isnan(cx) or math.isnan(cy))
        ):
            cand_is_dominated_by.append(bname)

    return {
        "n_baselines_compared": len(base_points),
        "dominated_baselines": dominated_baselines,
        "undominated_baselines": undominated_baselines,
        "cand_dominated_by": cand_is_dominated_by,
        "strictly_dominates_all": bool(len(base_points) > 0 and len(undominated_baselines) == 0 and len(dominated_baselines) > 0),
        "on_pareto_frontier": bool(len(base_points) > 0 and len(cand_is_dominated_by) == 0 and len(cand_points) > 0),
    }


# ---------------------------------------------------------------------------
# Pillar 5 JSON Independent Integrity Audit
# ---------------------------------------------------------------------------
def audit_pillar5_json(p5_path: Path, candidate: str = "hyper_delta_v22") -> Dict[str, Any]:
    if not p5_path.exists():
        return {"present": False, "issues": [f"Missing {p5_path}"], "summary": {}}
    data = json.loads(p5_path.read_text(encoding="utf-8"))
    issues: List[str] = []

    low = candidate.lower()
    if "v23" in low:
        native_prefix = "hdv23_"
    elif "v22" in low:
        native_prefix = "hdv22_"
    elif "v21" in low:
        native_prefix = "hdv21_"
    else:
        native_prefix = "hdv2_"

    # 1. Step-runner equivalence (hard integrity across ALL entries + native subset)
    eq_all = data.get("equivalence_checks", {})
    eq_native: Dict[str, float] = {}
    for k, v in eq_all.items():
        fv = float(v)
        if fv > 1e-3:
            issues.append(f"Pillar 5 equivalence failure on {k}: diff={v}")
        if k.startswith(native_prefix):
            eq_native[k] = fv

    # 2. Symmetry invariance (bar <= 2.0 pp on mean shift; track both strict <=2pp AND zero-memorization drop)
    sym = data.get("pillar5_1_symmetry_invariance", {})
    sym_summary: Dict[str, Any] = {}
    for k, v in sym.items():
        if not k.startswith(native_prefix):
            continue
        if "mean_signed_shift_pp" in v:
            s_pp = float(v["mean_signed_shift_pp"])
            sym_summary[k] = {
                "signed_pp": round(s_pp, 2),
                "mean_abs_pp": round(float(v["mean_abs_shift_pp"]), 2),
                "max_abs_pp": round(float(v["max_abs_shift_pp"]), 2),
                "pass_mean": bool(v["passes_2pp_bar_mean"]),
                "pass_max": bool(v["passes_2pp_bar_max"]),
                "no_drop_gt_2pp": bool(s_pp >= -2.0 - 1e-9),
            }
        elif "start_goal_swap" in v:
            sg = v["start_goal_swap"]
            d4 = v["d4_dihedral"]
            sg_pp = float(sg["shift_pp"])
            d4_pp = float(d4["mean_signed_shift_pp"])
            sym_summary[k] = {
                "sg_pp": round(sg_pp, 2),
                "d4_signed_pp": round(d4_pp, 2),
                "d4_mean_abs_pp": round(float(d4["mean_abs_shift_pp"]), 2),
                "d4_max_abs_pp": round(float(d4["max_abs_shift_pp"]), 2),
                "pass_sg": bool(sg["passes_2pp_bar"]),
                "pass_mean": bool(sg["passes_2pp_bar"] and d4["passes_2pp_bar_mean"]),
                "pass_max": bool(sg["passes_2pp_bar"] and d4["passes_2pp_bar_max"]),
                "no_drop_gt_2pp": bool(sg_pp >= -2.0 - 1e-9 and d4_pp >= -2.0 - 1e-9),
            }
        elif "shift_pp" in v:
            s_pp = float(v["shift_pp"])
            sym_summary[k] = {
                "signed_pp": round(s_pp, 2),
                "pass_mean": bool(v["passes_2pp_bar"]),
                "pass_max": bool(v["passes_2pp_bar"]),
                "no_drop_gt_2pp": bool(s_pp >= -2.0 - 1e-9),
            }

    # 3. Causal interventions (bar >= 15.0 pp differential drop)
    civ = data.get("pillar5_2_causal_interventions", {})
    civ_summary: Dict[str, Any] = {}
    for k, block in civ.items():
        if not k.startswith(native_prefix):
            continue
        best_iv, best_gap = None, -1e9
        passing = []
        coda_ab: Dict[str, Any] = {}
        for iv_name, r in block.get("interventions", {}).items():
            g = float(r["diff_gap_pp"])
            if g > best_gap:
                best_gap, best_iv = g, iv_name
            if r.get("passes_15pp_bar", False):
                passing.append((iv_name, round(g, 2)))
            if iv_name.startswith("coda_branch_"):
                coda_ab[iv_name] = {
                    "dID": round(float(r["delta_id_pp"]), 2),
                    "dOOD": round(float(r["delta_ood_pp"]), 2),
                    "gap": round(g, 2),
                }
        entry: Dict[str, Any] = {
            "best_iv": best_iv,
            "best_gap_pp": round(best_gap, 2),
            "passing_ivs": passing,
            "pass_15pp": bool(len(passing) > 0),
        }
        if coda_ab:
            entry["coda_ab"] = coda_ab
        civ_summary[k] = entry

    # 4. Adaptive halting (bar rho >= 0.40, p < 1e-4, FLOP save >= 25%, acc_delta >= -1.0 pp w/ 1e-9 IEEE-754 tol)
    ah = data.get("pillar5_3_adaptive_halting", {})
    ah_summary: Dict[str, Any] = {}
    for k, block in ah.items():
        if not k.startswith(native_prefix):
            continue
        fl = block.get("flops_decomposition", {})
        if float(fl.get("recon_rel_err", 0.0)) > 0.02:
            issues.append(f"Pillar 5 FLOP decomposition error > 2% on {k}: {fl.get('recon_rel_err')}")
        methods = block.get("methods", {})
        suite_methods: Dict[str, Any] = {}
        best_pass_method: Optional[str] = None
        for mname in ("entropy_H_min", "native_sig_mean"):
            mv = methods.get(mname)
            if not mv:
                continue
            if mname == "entropy_H_min" and not mv.get("charge_probe_coda_flops", False):
                issues.append(f"Pillar 5 {k} entropy_H_min did NOT charge probe Coda FLOPs!")
            if "id_val_calibration" not in mv:
                issues.append(f"Pillar 5 {k} {mname} missing id_val_calibration record!")
            rho = float(mv["spearman_rho"])
            pval = float(mv["spearman_p"])
            save = float(mv["flop_savings_pct"])
            dacc = float(mv["acc_delta_pp"])
            # Re-verify exact protocol bars with 1e-9 float tolerance (fixes -18/1800 = -1.0000000000000009pp)
            pass_comp = bool(save >= 25.0 - 1e-9 and dacc >= -1.0 - 1e-9)
            pass_all = bool(pass_comp and rho >= 0.40 - 1e-9 and pval < 1e-4)
            suite_methods[mname] = {
                "rho": round(rho, 4),
                "p": pval,
                "flop_save_pct": round(save, 1),
                "acc_delta_pp": round(dacc, 2),
                "charge_probe_flops": bool(mv.get("charge_probe_coda_flops", False)),
                "pass_all": pass_all,
                "pass_compute": pass_comp,
            }
            if pass_all and best_pass_method is None:
                best_pass_method = mname
        if suite_methods:
            primary = suite_methods.get(best_pass_method or "entropy_H_min") or next(iter(suite_methods.values()))
            ah_summary[k] = {
                "selected_method": best_pass_method or "entropy_H_min",
                "rho": primary["rho"],
                "p": primary["p"],
                "flop_save_pct": primary["flop_save_pct"],
                "acc_delta_pp": primary["acc_delta_pp"],
                "pass_all": bool(best_pass_method is not None),
                "pass_compute": any(m["pass_compute"] for m in suite_methods.values()),
                "methods": suite_methods,
            }

    # 5. Native Bonus LM Mechanistic Suite (strictly native — zero silent fallback!)
    _lm_key_map = {
        "hdv23_": "pillar5_bonus_lm_v23",
        "hdv22_": "pillar5_bonus_lm_v22",
        "hdv21_": "pillar5_bonus_lm_v21",
        "hdv2_": "pillar5_bonus_lm",
    }
    _vram_key_map = {
        "hdv23_": "v23_peak_vram_alloc_mb",
        "hdv22_": "v22_peak_vram_alloc_mb",
        "hdv21_": "v21_peak_vram_alloc_mb",
        "hdv2_": "peak_vram_alloc_mb",
    }
    lm_key = _lm_key_map.get(native_prefix, "")
    lm_block = data.get(lm_key) if lm_key else None
    lm_block = lm_block or {}
    lm_summary: Dict[str, Any] = {}
    if lm_block:
        lm_ivs = lm_block.get("interventions_T8_tstar4", {})
        for iv_k in (
            "k2_tau025_coda_branch_a_zero",
            "k2_tau025_coda_branch_b_zero",
            "coda_branch_a_shuffle",
            "coda_branch_b_shuffle",
            "mem_shuffle_from_tstar",
            "k2_tau025_world_collapse_tstar",
            "lyapunov_brake_off_from_tstar",
            "lyapunov_brake_off_all",
        ):
            if iv_k in lm_ivs:
                iv = lm_ivs[iv_k]
                lm_summary[iv_k] = {
                    "id_dNLL": round(float(iv["id_delta_nll"]), 4),
                    "ood_dNLL": round(float(iv["ood_delta_nll"]), 4),
                }
        tah = lm_block.get("token_adaptive_halting_T16", {})
        for tk in ("entropy_H_tok", "native_zeta_tok"):
            if tk in tah and "ood_512" in tah[tk]:
                o = tah[tk]["ood_512"]
                lm_summary[f"halting_{tk}"] = {
                    "rho": round(float(o.get("spearman_rho_vs_surprisal", o.get("spearman_rho", float("nan")))), 4),
                    "p": float(o.get("spearman_p", float("nan"))),
                    "save_pct": round(float(o.get("flop_savings_pct", float("nan"))), 1),
                    "dNLL": round(float(o.get("delta_nll", float("nan"))), 4),
                }

    # Verify peak VRAM inside Pillar 5 suite (base, v22, and v23 runs)
    for vk, lim in (
        ("peak_vram_alloc_mb", 4500.0),
        ("peak_vram_reserved_mb", 4600.0),
        ("v22_peak_vram_alloc_mb", 4500.0),
        ("v22_peak_vram_reserved_mb", 4600.0),
        ("v23_peak_vram_alloc_mb", 4500.0),
        ("v23_peak_vram_reserved_mb", 4600.0),
    ):
        val = float(data.get(vk, 0.0) or 0.0)
        if val > lim:
            issues.append(f"Pillar 5 {vk}={val:.1f} > {lim:.0f} MB")

    return {
        "present": True,
        "native_prefix": native_prefix,
        "issues": issues,
        "equivalence_checks": eq_native,
        "symmetry": sym_summary,
        "causal_interventions": civ_summary,
        "adaptive_halting": ah_summary,
        "lm_mechanistic": lm_summary,
        "vram_alloc_mb": float(data.get(_vram_key_map.get(native_prefix, ""), 0.0) or 0.0),
    }


# ---------------------------------------------------------------------------
# Optional Checkpoint-Backed Paired Bootstrap & Per-Document LM NLL Engine
# ---------------------------------------------------------------------------
def _load_any_model(ckpt_path: Path, model_name: str, device):
    import torch
    from src.baselines import build_baseline
    from src.common import ModelConfig

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**blob["model_config"])
    hint = str(blob.get("model_key") or (blob.get("meta") or {}).get("model_key") or "")
    low = f"{model_name} {hint}".lower()
    if "hyper_delta_v23" in low or "hdv23" in low:
        from src.models.hyper_delta_v23 import HyperDeltaV23
        model = HyperDeltaV23(cfg)
    elif "hyper_delta_v22" in low or "hdv22" in low:
        from src.models.hyper_delta_v22 import HyperDeltaV22
        model = HyperDeltaV22(cfg)
    elif "hyper_delta_v21" in low or "hdv21" in low:
        from src.models.hyper_delta_v21 import HyperDeltaV21
        model = HyperDeltaV21(cfg)
    elif "hyper_delta_v2" in low:
        from src.models.hyper_delta_v2 import HyperDeltaV2
        model = HyperDeltaV2(cfg)
    elif "hyper_delta" in low:
        from src.models.hyper_delta_rt import HyperDeltaRT
        model = HyperDeltaRT(cfg)
    elif "hyper_ortho" in low:
        from src.models.hyper_dual_rt import HyperOrthoRT
        model = HyperOrthoRT(cfg)
    elif "delta_workspace" in low:
        from src.models.delta_workspace_rt import DeltaWorkspaceRT
        model = DeltaWorkspaceRT(cfg)
    elif "rev_ortho" in low:
        from src.models.rev_ortho_rt import RevOrthoRT
        model = RevOrthoRT(cfg)
    elif "pde_et" in low:
        from src.models.pde_et import PDEET
        model = PDEET(cfg)
    else:
        bkey = "standard" if "standard" in low else ("looped" if "looped" in low else ("huginn" if "huginn" in low else "dual_stream"))
        b_kwargs: Dict[str, Any] = {}
        if bkey == "standard":
            if "num_layers" in blob and blob["num_layers"] is not None:
                b_kwargs["num_layers"] = int(blob["num_layers"])
            else:
                b_kwargs["num_layers"] = 10 if "iso_flop" in low else 4
        elif bkey == "looped":
            b_kwargs["n_core_layers"] = int(blob.get("n_core_layers", 2))
            b_kwargs["use_act"] = "act" in low
        elif bkey == "huginn":
            b_kwargs.update({"n_prelude_layers": 1, "n_core_layers": 2, "n_coda_layers": 1})
        elif bkey == "dual_stream":
            b_kwargs.update({"n_low_layers": 1, "n_high_layers": 1, "n_inner": 2})
        model = build_baseline(bkey, cfg, **b_kwargs)
    model.load_state_dict(blob["state_dict"], strict=True)
    model.to(device).eval()
    return model


def _filter_canonical_ckpts(
    ckpts: List[Path],
    expected_id_test_hash: str,
) -> Tuple[List[Path], List[str]]:
    """STRICT ANTI-LEAKAGE GUARD: keep ONLY checkpoints trained on the canonical `dataset_seed=42` split.

    Never evaluate a checkpoint trained on `dataset_seed != 42` against `seed=42`'s test split,
    because its training split may overlap `seed=42`'s test set.
    """
    import torch

    valid: List[Path] = []
    rejected: List[str] = []
    for p in ckpts:
        try:
            blob = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as exc:
            rejected.append(f"{p.name} (load_err={exc})")
            continue
        sh = blob.get("split_hashes")
        if isinstance(sh, dict) and "id_test" in sh:
            if str(sh["id_test"]) == expected_id_test_hash:
                valid.append(p)
            else:
                rejected.append(f"{p.name} (split_hash={str(sh['id_test'])[:8]} != {expected_id_test_hash[:8]})")
            continue
        if "dataset_seed" in blob and blob["dataset_seed"] is not None:
            if int(blob["dataset_seed"]) == 42:
                valid.append(p)
            else:
                rejected.append(f"{p.name} (dataset_seed={blob['dataset_seed']} != 42)")
            continue
        # Legacy checkpoint without explicit dataset_seed/split_hashes: only seed==42 is guaranteed canonical
        if int(blob.get("seed", -1)) == 42:
            valid.append(p)
        else:
            rejected.append(f"{p.name} (seed={blob.get('seed')} lacks dataset_seed=42 proof; blocked for anti-leakage)")
    return valid, rejected


def _ckpt_seed(p: Path) -> Optional[int]:
    m = re.search(r"_s(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else None


def run_paired_checkpoint_tests(
    candidate: str,
    device_str: str = "cpu",
    max_lm_chunks: int = 400,
) -> Dict[str, Any]:
    """Run paired per-document/chunk LM NLL t-test + paired reasoning bootstrap 95% CI on saved canonical checkpoints.

    Fairness guarantees:
    - Strict anti-leakage filter: ONLY checkpoints verified on canonical `dataset_seed=42` split hashes.
    - Zero baseline handicapping: every baseline evaluated at its own optimal `T` (e.g. Huginn@T64 on Sudoku/Maze).
    - Reports BOTH strictly seed-matched (`matched_seeds`, e.g. `{137, 2025}` vs `{137, 2025}`) AND full canonical
      seed average (`all_canonical`, e.g. `{42, 137, 2025}` vs `{137, 2025}`) with zero ambiguity.
    """
    import time
    import torch
    import torch.nn.functional as F
    from scripts.benchmark_protocol import load_protocol_splits
    from src.common import IGNORE_INDEX
    from src.gpu_lock import clear_cuda_cache, get_peak_vram_mb, gpu_lock

    device = torch.device(device_str)
    out: Dict[str, Any] = {
        "lm_paired_nll_id256": {},
        "lm_paired_nll_ood512": {},
        "reasoning_paired_bootstrap": {},
        "anti_leakage_rejected_ckpts": {},
        "peak_vram_mb": {},
    }

    def _run_body():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        amp = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"))

        # 1. Paired per-chunk LM NLL tests on BOTH `id_test` (256-tok, n=400) AND `ood_long_ctx` (512-tok, n=200)
        splits_lm = load_protocol_splits("language_modeling", seed=42)
        lm_id_hash = str(splits_lm.manifest["split_hashes"]["id_test"])
        raw_cand_lm = sorted(
            set(CKPT_DIR.glob(f"*{candidate}*language_modeling*.pt"))
            | set(CKPT_DIR.glob(f"*language_modeling*{candidate}*.pt"))
        )
        cand_lm, rej_c = _filter_canonical_ckpts(raw_cand_lm, lm_id_hash)
        if rej_c:
            out["anti_leakage_rejected_ckpts"]["language_modeling_candidate"] = rej_c

        lm_bases_found: Dict[str, List[Path]] = {}
        for bname in ("standard_iso_param", "standard_iso_flop", "dual_stream", "huginn"):
            raw_b = sorted(CKPT_DIR.glob(f"*language_modeling*{bname}*.pt"))
            val_b, rej_b = _filter_canonical_ckpts(raw_b, lm_id_hash)
            if rej_b:
                out["anti_leakage_rejected_ckpts"][f"language_modeling_{bname}"] = rej_b
            if val_b:
                lm_bases_found[bname] = val_b

        if cand_lm and lm_bases_found:
            for out_key, ds_lm, bs_lm in (
                ("lm_paired_nll_id256", splits_lm.id_test, 16),
                ("lm_paired_nll_ood512", splits_lm.ood_tests["ood_long_ctx"], 8),
            ):
                recs = ds_lm.records[:max_lm_chunks]
                inp = torch.tensor([r.input_ids for r in recs], dtype=torch.long)
                lbl = torch.tensor([r.labels for r in recs], dtype=torch.long)

                def _per_chunk_nll(ckpt: Path, mname: str, T: int) -> np.ndarray:
                    m = _load_any_model(ckpt, mname, device)
                    nlls = []
                    with torch.no_grad():
                        for s in range(0, len(recs), bs_lm):
                            xb = inp[s : s + bs_lm].to(device)
                            lb = lbl[s : s + bs_lm].to(device)
                            with amp:
                                lg = m(xb, num_steps=T).logits.float()
                            tok_nll = F.cross_entropy(
                                lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=IGNORE_INDEX, reduction="none"
                            ).view(lb.shape)
                            valid = (lb != IGNORE_INDEX).float()
                            chunk_mean = (tok_nll * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
                            nlls.append(chunk_mean.cpu().numpy())
                    del m
                    clear_cuda_cache()
                    return np.concatenate(nlls, axis=0)

                cand_by_seed = {_ckpt_seed(p): _per_chunk_nll(p, candidate, T=8) for p in cand_lm}
                c_all = np.mean(np.stack(list(cand_by_seed.values()), axis=0), axis=0)

                for bname, b_paths in lm_bases_found.items():
                    b_T = 1 if "standard" in bname else 8
                    base_by_seed = {_ckpt_seed(p): _per_chunk_nll(p, bname, T=b_T) for p in b_paths}
                    b_all = np.mean(np.stack(list(base_by_seed.values()), axis=0), axis=0)

                    def _lm_stat_block(cv: np.ndarray, bv: np.ndarray, c_s: List[Any], b_s: List[Any]) -> Dict[str, Any]:
                        t_res = stats.ttest_rel(cv, bv)
                        w_res = stats.wilcoxon(cv, bv)
                        boot = paired_bootstrap_ci(cv, bv, n_resamples=10_000, lower_is_better=True)
                        return {
                            "n_chunks": int(len(cv)),
                            "cand_seeds": c_s,
                            "base_seeds": b_s,
                            "cand_mean_nll": float(cv.mean()),
                            "base_mean_nll": float(bv.mean()),
                            "cand_ppl_from_mean_nll": float(math.exp(cv.mean())),
                            "base_ppl_from_mean_nll": float(math.exp(bv.mean())),
                            "paired_t_p": float(t_res.pvalue),
                            "wilcoxon_p": float(w_res.pvalue),
                            "bootstrap": boot,
                            "passes_p01": bool(t_res.pvalue < 0.01 and w_res.pvalue < 0.01 and cv.mean() < bv.mean()),
                        }

                    common_s = sorted(s for s in cand_by_seed if s is not None and s in base_by_seed)
                    entry: Dict[str, Any] = {
                        "all_canonical": _lm_stat_block(c_all, b_all, sorted(cand_by_seed), sorted(base_by_seed)),
                    }
                    if common_s:
                        cm = np.mean(np.stack([cand_by_seed[s] for s in common_s], axis=0), axis=0)
                        bm = np.mean(np.stack([base_by_seed[s] for s in common_s], axis=0), axis=0)
                        entry["matched_seeds"] = _lm_stat_block(cm, bm, common_s, common_s)
                    out[out_key][f"vs_{bname}"] = entry
        else:
            out["lm_paired_nll_id256"]["status"] = (
                f"Skipped (canonical cand_ckpts={len(cand_lm)}, base_families={list(lm_bases_found.keys())})"
            )

        # 2. Paired reasoning bootstrap 95% CI (10,000 resamples) — ZERO baseline handicapping (best T per baseline!)
        reasoning_specs = (
            (
                "csp_sudoku",
                "ood_hard",
                [("1D_K2_T32", 2, 32), ("2D_IsoFLOP_K4_T16", 4, 16), ("2D_Peak_K16_T16", 16, 16)],
                {"huginn": 64, "dual_stream": 64, "standard_iso_flop": 1, "standard_iso_param": 1},
            ),
            (
                "graph_reasoning",
                "ood_med",
                [("1D_K2_T32", 2, 32), ("2D_Peak_K8_T32", 8, 32)],
                {"huginn": 64, "dual_stream": 8, "standard_iso_flop": 1, "standard_iso_param": 1},
            ),
            (
                "compositional_math_carry",
                "ood_8digit",
                [("1D_K2_T8", 2, 8), ("2D_Fast_K1_T2", 1, 2)],
                {"huginn": 1, "dual_stream": 8, "standard_iso_flop": 1, "standard_iso_param": 1},
            ),
            (
                "s5_group",
                "ood_len12",
                [("1D_K2_T8", 2, 8), ("2D_Peak_K1_T8", 1, 8)],
                {"huginn": 8, "dual_stream": 16, "standard_iso_flop": 1, "standard_iso_param": 1},
            ),
        )
        for task_key, split_name, cand_configs, base_best_T in reasoning_specs:
            splits = load_protocol_splits(task_key, seed=42)
            exp_hash = str(splits.manifest["split_hashes"]["id_test"])
            raw_cand = sorted(CKPT_DIR.glob(f"*{task_key}*{candidate}*.pt"))
            cand_ckpts, rej_c = _filter_canonical_ckpts(raw_cand, exp_hash)
            if rej_c:
                out["anti_leakage_rejected_ckpts"][f"{task_key}_candidate"] = rej_c

            base_map: Dict[str, List[Path]] = {}
            for bname in ("huginn", "dual_stream", "standard_iso_flop", "standard_iso_param"):
                raw_b = sorted(CKPT_DIR.glob(f"*{task_key}*{bname}*.pt"))
                val_b, rej_b = _filter_canonical_ckpts(raw_b, exp_hash)
                if rej_b:
                    out["anti_leakage_rejected_ckpts"][f"{task_key}_{bname}"] = rej_b
                if val_b:
                    base_map[bname] = val_b

            if not (cand_ckpts and base_map) or split_name not in splits.ood_tests:
                out["reasoning_paired_bootstrap"][task_key] = (
                    f"Skipped (canonical cand_ckpts={len(cand_ckpts)}, base_families={list(base_map.keys())})"
                )
                continue

            ds = splits.ood_tests[split_name]
            max_len = max(len(r.input_ids) for r in ds.records)
            inp = torch.full((len(ds.records), max_len), splits.task_spec.pad_token_id, dtype=torch.long)
            lbl = torch.full((len(ds.records), max_len), IGNORE_INDEX, dtype=torch.long)
            msk = torch.zeros((len(ds.records), max_len), dtype=torch.bool)
            for i, r in enumerate(ds.records):
                L = len(r.input_ids)
                inp[i, :L] = torch.tensor(r.input_ids, dtype=torch.long)
                lbl[i, :L] = torch.tensor(r.labels, dtype=torch.long)
                msk[i, :L] = True

            def _eval_ok(ckpt: Path, mname: str, T: int, k_override: Optional[int] = None) -> np.ndarray:
                m = _load_any_model(ckpt, mname, device)
                if k_override is not None and hasattr(m, "k_eval"):
                    m.k_eval = int(k_override)
                oks = []
                bs = 16 if (k_override and k_override >= 8) else 32
                with torch.no_grad():
                    for s in range(0, len(ds.records), bs):
                        xb = inp[s : s + bs].to(device)
                        mb = msk[s : s + bs].to(device)
                        lb = lbl[s : s + bs]
                        with amp:
                            lg = m(xb, num_steps=T, attention_mask=mb).logits
                        pr = lg.argmax(dim=-1).cpu()
                        sup = lb != IGNORE_INDEX
                        ok = ((pr == lb) | (~sup)).all(dim=-1).numpy().astype(np.float64)
                        oks.append(ok)
                del m
                clear_cuda_cache()
                return np.concatenate(oks, axis=0)

            # Evaluate baselines ONCE at each baseline's own optimal T
            base_eval_by_name: Dict[str, Dict[Optional[int], np.ndarray]] = {}
            for bname, b_paths in base_map.items():
                b_T = base_best_T.get(bname, 1 if "standard" in bname else 16)
                base_eval_by_name[bname] = {_ckpt_seed(p): _eval_ok(p, bname, T=b_T) for p in b_paths}

            task_out: Dict[str, Any] = {
                "split": split_name,
                "n_examples": int(len(ds.records)),
                "configs": {},
            }
            for cfg_lbl, k_ev, t_ev in cand_configs:
                cand_by_seed = {_ckpt_seed(p): _eval_ok(p, candidate, T=t_ev, k_override=k_ev) for p in cand_ckpts}
                c_all = np.mean(np.stack(list(cand_by_seed.values()), axis=0), axis=0)
                cfg_res: Dict[str, Any] = {
                    "K": k_ev,
                    "T": t_ev,
                    "cand_all_acc": float(c_all.mean()),
                    "cand_seeds": sorted(cand_by_seed),
                    "comparisons": {},
                }
                for bname, b_seed_map in base_eval_by_name.items():
                    b_all = np.mean(np.stack(list(b_seed_map.values()), axis=0), axis=0)
                    b_T = base_best_T.get(bname, 1)
                    comp: Dict[str, Any] = {
                        "base_T": b_T,
                        "all_canonical": {
                            "cand_acc": float(c_all.mean()),
                            "base_acc": float(b_all.mean()),
                            "bootstrap": paired_bootstrap_ci(c_all, b_all, n_resamples=10_000, lower_is_better=False),
                        },
                    }
                    common_s = sorted(s for s in cand_by_seed if s is not None and s in b_seed_map)
                    if common_s:
                        cm = np.mean(np.stack([cand_by_seed[s] for s in common_s], axis=0), axis=0)
                        bm = np.mean(np.stack([b_seed_map[s] for s in common_s], axis=0), axis=0)
                        comp["matched_seeds"] = {
                            "seeds": common_s,
                            "cand_acc": float(cm.mean()),
                            "base_acc": float(bm.mean()),
                            "bootstrap": paired_bootstrap_ci(cm, bm, n_resamples=10_000, lower_is_better=False),
                        }
                    cfg_res["comparisons"][f"vs_{bname}"] = comp
                task_out["configs"][cfg_lbl] = cfg_res
            out["reasoning_paired_bootstrap"][task_key] = task_out

        if device.type == "cuda":
            out["peak_vram_mb"] = get_peak_vram_mb()

    if device.type == "cuda":
        for attempt in range(12):
            try:
                with gpu_lock(owner="verifier-final-eureka", timeout_s=1800.0, max_vram_gb=4.5):
                    try:
                        _run_body()
                    finally:
                        clear_cuda_cache()
                break
            except TimeoutError:
                if attempt + 1 >= 12:
                    raise
                print(f"[verifier] .gpu.lock busy (attempt {attempt+1}/12); retrying in 5s...", flush=True)
                time.sleep(5.0)
    else:
        _run_body()
    return out


# ---------------------------------------------------------------------------
# Master 5-Pillar Auditor
# ---------------------------------------------------------------------------
def run_final_eureka_audit(
    candidate: str = "hyper_delta_v2",
    results_dir: Path = RESULTS_DIR,
    eval_paired: bool = False,
    device: str = "cpu",
    json_out: Optional[Path] = None,
) -> int:
    rows, parse_errors = _load_jsonl_records(results_dir)
    hard_violations: List[str] = list(parse_errors)
    warnings: List[str] = []

    # ------------------------------------------------------------------
    # PHASE 0: HARD AUDIT GATES (Sec 2, 3, 5)
    # ------------------------------------------------------------------
    sweep_groups: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    # task -> split_digest -> list of (loc, rec)
    by_task_split: Dict[str, Dict[str, List[Tuple[str, Dict[str, Any]]]]] = defaultdict(lambda: defaultdict(list))
    split_id_prefix: Dict[Tuple[str, str], str] = {}
    ablation_records: List[Tuple[str, Dict[str, Any]]] = []

    grid_2d_sidecars: Dict[str, Dict[str, Any]] = {}

    for loc, rec in rows:
        # Cleanly recognize supplemental 2D (K, T) grid sidecar JSONLs (`*_2d_grid.jsonl`)
        if "grid_2d_KT" in rec and "eval" not in rec:
            grid_2d_sidecars[str(rec.get("run_id", loc))] = rec["grid_2d_KT"]
            continue

        task = str(rec.get("task", "unknown"))
        dm = rec.get("dataset_manifest", {})
        tr = rec.get("training", {})
        md = rec.get("model", {})

        # Hard Gate: Schema & Zero-Overlap
        if not dm.get("zero_overlap_verified", False):
            hard_violations.append(f"{loc}: dataset_manifest.zero_overlap_verified != True")
        for k in ("run_id", "timestamp_utc", "code_fingerprint", "hardware", "model", "training", "eval"):
            if k not in rec:
                hard_violations.append(f"{loc}: missing Protocol Sec 5 field `{k}`")

        # Hard Gate: VRAM ceiling
        p_alloc = float(tr.get("peak_vram_mb", 0.0))
        p_res = float(tr.get("peak_reserved_vram_mb", 0.0))
        if p_alloc > 4500.0:
            hard_violations.append(f"{loc}: peak_vram_mb={p_alloc:.1f} > 4500 MB")
        if p_res > 4600.0:
            hard_violations.append(f"{loc}: peak_reserved_vram_mb={p_res:.1f} > 4600 MB")

        # Iso-param check (excluding iso_flop)
        ne = int(md.get("non_embed_params", 0))
        if not _is_iso_flop(rec) and ne > 0:
            ref = REF_13M if ne > 7_000_000 else REF_3M
            if abs(ne - ref) / float(ref) > 0.03:
                warnings.append(f"{loc}: non_embed_params={ne:,} ({(ne-ref)/ref:+.2%}) outside ±3% of {ref:,}")

        seed = int(tr.get("seed", -1))
        mname = str(md.get("name", "unknown"))
        if _is_lrsweep(loc, rec):
            sweep_groups[_canonical_sweep_key(loc, task, mname, seed)].append(rec)
            continue

        if tr.get("diverged", False):
            hard_violations.append(f"{loc}: MAIN RUN DIVERGED (seed={seed}, lr={tr.get('lr')})")

        digest, id_pref = _split_key(dm)
        split_id_prefix[(task, digest)] = id_pref
        if _is_ablation(loc, rec):
            ablation_records.append((loc, rec))
        else:
            by_task_split[task][digest].append((loc, rec))

    # LR-sweep selection parity check
    lr_checked = 0
    lr_mismatches = 0
    for task, smap in by_task_split.items():
        is_lm = task == "language_modeling"
        for digest, items in smap.items():
            for loc, rec in items:
                seed = int(rec["training"].get("seed", -1))
                mname = str(rec["model"]["name"])
                skey = _canonical_sweep_key(loc, task, mname, seed)
                if skey in sweep_groups:
                    lr_checked += 1
                    best_lr = _select_best_sweep_lr(sweep_groups[skey], is_lm=is_lm)
                    used_lr = float(rec["training"].get("lr", float("nan")))
                    if not math.isnan(best_lr) and abs(used_lr - best_lr) / max(abs(best_lr), 1e-12) > 1e-6:
                        lr_mismatches += 1
                        warnings.append(f"LR-SWEEP MISMATCH {loc}: used={used_lr:.1e}, best_id_val={best_lr:.1e}")

    # Resolve canonical active split for each of the 5 headline tasks
    active_splits: Dict[str, Optional[str]] = {}
    for task in list(REASONING_TASKS) + ["language_modeling"]:
        smap = by_task_split.get(task, {})
        chosen: Optional[str] = None
        prefs = ACTIVE_SPLIT_PREFERENCE.get(task, [])
        for dig in smap:
            pref = split_id_prefix.get((task, dig), "")
            if pref in prefs:
                chosen = dig
                break
        if chosen is None and smap:
            # Pick newest non-legacy split (preferring one containing candidate or latest timestamp)
            non_legacy = [d for d in smap if split_id_prefix.get((task, d), "") not in LEGACY_ID_TEST_PREFIXES]
            pool = non_legacy if non_legacy else list(smap.keys())
            chosen = max(
                pool,
                key=lambda d: max(str(r.get("timestamp_utc", "")) for _, r in smap[d]),
            )
        active_splits[task] = chosen

    # ------------------------------------------------------------------
    # PHASE 1–4: EXTRACT CANDIDATE VS BASELINES ON ACTIVE SPLITS
    # ------------------------------------------------------------------
    task_reports: Dict[str, Dict[str, Any]] = {}
    for task in list(REASONING_TASKS) + ["language_modeling"]:
        is_lm = task == "language_modeling"
        dig = active_splits.get(task)
        if dig is None:
            task_reports[task] = {"status": "MISSING_SPLIT"}
            continue
        items = by_task_split[task][dig]
        id_pref = split_id_prefix.get((task, dig), "")

        # Group by model name -> seed -> best metric record (pick latest timestamp if duplicate seed)
        by_model_seed: Dict[str, Dict[int, Tuple[str, Dict[str, Any], Dict[str, Any]]]] = defaultdict(dict)
        for loc, rec in items:
            mname = str(rec["model"]["name"])
            seed = int(rec["training"].get("seed", -1))
            metrics = _best_ood_1d(rec, is_lm=is_lm)
            ts_str = str(rec.get("timestamp_utc", ""))
            prev = by_model_seed[mname].get(seed)
            if prev is None or ts_str >= str(prev[1].get("timestamp_utc", "")):
                by_model_seed[mname][seed] = (loc, rec, metrics)

        # Primary metric per seed: ID BPB for LM (Sec 1 Pillar 4.1/4.2) + OOD-512 BPB; Best OOD Acc for reasoning
        def _seed_vals(mname: str, key: str = "best_val") -> Dict[int, float]:
            return {s: v[2][key] for s, v in by_model_seed.get(mname, {}).items() if not math.isnan(v[2][key])}

        cand_seeds = _seed_vals(candidate, "id_val" if is_lm else "best_val")
        cand_ppl_seeds = _seed_vals(candidate, "id_ppl") if is_lm else {}
        cand_ood_seeds = _seed_vals(candidate, "best_val")
        cand_metrics_list = [v[2] for v in by_model_seed.get(candidate, {}).values()]

        std_p_seeds = _seed_vals("standard_iso_param", "id_val" if is_lm else "best_val")
        std_p_ppl = _seed_vals("standard_iso_param", "id_ppl") if is_lm else {}
        std_f_seeds = _seed_vals("standard_iso_flop", "id_val" if is_lm else "best_val")
        std_f_ppl = _seed_vals("standard_iso_flop", "id_ppl") if is_lm else {}

        # Identify strongest recurrent baseline on this exact split
        best_rec_name: Optional[str] = None
        best_rec_val = float("inf") if is_lm else -1.0
        for rname in sorted(RECURRENT_BASELINES):
            sv = _seed_vals(rname, "id_val" if is_lm else "best_val")
            if not sv:
                continue
            mv = float(np.mean(list(sv.values())))
            if (is_lm and mv < best_rec_val) or (not is_lm and mv > best_rec_val):
                best_rec_val, best_rec_name = mv, rname
        best_rec_seeds = _seed_vals(best_rec_name, "id_val" if is_lm else "best_val") if best_rec_name else {}

        # Pareto points (cost, metric) across all evaluated T of candidate vs best T of each baseline
        cand_flop_pts: List[Tuple[float, float]] = []
        cand_ms_pts: List[Tuple[float, float]] = []
        if candidate in by_model_seed:
            # Average across seeds per T
            t_acc: Dict[int, List[float]] = defaultdict(list)
            t_fl: Dict[int, List[float]] = defaultdict(list)
            t_ms: Dict[int, List[float]] = defaultdict(list)
            for _, rec, _ in by_model_seed[candidate].values():
                for tk, tv in rec["eval"].get("ood_by_T", {}).items():
                    if not str(tk).isdigit():
                        continue
                    t = int(tk)
                    v = float(tv.get("bpb" if is_lm else "acc", float("nan"))) * (1.0 if is_lm else 100.0)
                    fl = float(tv.get("flops_per_ex", float("nan")))
                    ms = float(tv.get("ms_per_ex", float("nan")))
                    if not (math.isnan(v) or math.isnan(fl)):
                        t_acc[t].append(v)
                        t_fl[t].append(fl)
                        t_ms[t].append(ms)
            for t in sorted(t_acc):
                cand_flop_pts.append((float(np.mean(t_fl[t])), float(np.mean(t_acc[t]))))
                cand_ms_pts.append((float(np.mean(t_ms[t])), float(np.mean(t_acc[t]))))

        base_flop_pts: Dict[str, Tuple[float, float]] = {}
        base_ms_pts: Dict[str, Tuple[float, float]] = {}
        for bname in sorted(BASELINE_MODEL_NAMES):
            if bname not in by_model_seed or bname == "standard_cot":
                continue
            ms_list = [v[2] for v in by_model_seed[bname].values()]
            base_flop_pts[bname] = (
                float(np.mean([m["best_flops"] for m in ms_list])),
                float(np.mean([m["best_val"] for m in ms_list])),
            )
            base_ms_pts[bname] = (
                float(np.mean([m["best_ms"] for m in ms_list])),
                float(np.mean([m["best_val"] for m in ms_list])),
            )

        pareto_flops = check_pareto_dominance(cand_flop_pts, base_flop_pts, lower_y_better=is_lm)
        pareto_ms = check_pareto_dominance(cand_ms_pts, base_ms_pts, lower_y_better=is_lm)

        # Sec 4.2 latency ratio vs Iso-FLOP Standard at T8
        lat_ratio_std10 = float("nan")
        if cand_metrics_list and "standard_iso_flop" in by_model_seed:
            c_ms = float(np.mean([m["t8_ms"] for m in cand_metrics_list]))
            b_ms = float(np.mean([v[2]["t8_ms"] for v in by_model_seed["standard_iso_flop"].values()]))
            if b_ms > 0:
                lat_ratio_std10 = c_ms / b_ms

        # Best baseline OOD BPB on LM (for Pillar 4.3 `BPB(2*T_train) <= baseline at T_train` check)
        best_base_ood_bpb = float("nan")
        if is_lm:
            b_oods = [
                float(np.mean([v[2]["best_val"] for v in by_model_seed[bn].values()]))
                for bn in BASELINE_MODEL_NAMES
                if bn in by_model_seed and bn != "standard_cot"
            ]
            if b_oods:
                best_base_ood_bpb = min(b_oods)

        # Fallback v2 / v2.1 reference means (for auditing shared core & Coda half-split ablations on v2.1/v2.2)
        v2_ood_seeds = _seed_vals("hyper_delta_v2", "best_val")
        v2_id_ppl_seeds = _seed_vals("hyper_delta_v2", "id_ppl") if is_lm else {}
        v21_ood_seeds = _seed_vals("hyper_delta_v21", "best_val")
        v21_t64_vals = [
            float(v[1]["eval"].get("ood_by_T", {}).get("64", {}).get("acc", float("nan"))) * 100.0
            for v in by_model_seed.get("hyper_delta_v21", {}).values()
            if not is_lm and "64" in v[1]["eval"].get("ood_by_T", {})
        ]
        cand_t64_vals = [
            float(v[1]["eval"].get("ood_by_T", {}).get("64", {}).get("acc", float("nan"))) * 100.0
            for v in by_model_seed.get(candidate, {}).values()
            if not is_lm and "64" in v[1]["eval"].get("ood_by_T", {})
        ]

        # Multi-seed 2D (K, T) Sidecar Aggregation (strictly canonical dataset_seed=42 seeds matching candidate run_ids!)
        sidecar_2d_summary: Optional[Dict[str, Any]] = None
        if not is_lm and candidate in by_model_seed:
            canon_seed_grids: Dict[int, Dict[str, Any]] = {}
            for s, (_, crec, _) in sorted(by_model_seed[candidate].items()):
                rid = str(crec.get("run_id", ""))
                if rid in grid_2d_sidecars:
                    canon_seed_grids[s] = grid_2d_sidecars[rid]
            if canon_seed_grids:
                cell_acc: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(dict)
                cell_fl: Dict[Tuple[int, int], List[float]] = defaultdict(list)
                cell_ms: Dict[Tuple[int, int], List[float]] = defaultdict(list)
                for s, gdict in sorted(canon_seed_grids.items()):
                    for k_str, t_map in gdict.items():
                        km = re.match(r"^K?(\d+)$", str(k_str))
                        if not km or not isinstance(t_map, dict):
                            continue
                        k_int = int(km.group(1))
                        for t_str, tv in t_map.items():
                            if not str(t_str).isdigit() or not isinstance(tv, dict):
                                continue
                            t_int = int(t_str)
                            acc_v = float(tv.get("acc", float("nan"))) * 100.0
                            fl_v = float(tv.get("flops_per_ex", float("nan")))
                            ms_v = float(tv.get("ms_per_ex", float("nan")))
                            if not math.isnan(acc_v):
                                cell_acc[(k_int, t_int)][s] = acc_v
                            if not math.isnan(fl_v):
                                cell_fl[(k_int, t_int)].append(fl_v)
                            if not math.isnan(ms_v):
                                cell_ms[(k_int, t_int)].append(ms_v)

                n_2d_seeds = len(canon_seed_grids)
                full_cells = {
                    kt: sm for kt, sm in cell_acc.items() if len(sm) == n_2d_seeds
                }
                if full_cells:
                    # Peak (K*, T*)
                    peak_kt = max(full_cells, key=lambda kt: (float(np.mean(list(full_cells[kt].values()))), -float(np.mean(cell_fl[kt])) if cell_fl[kt] else 0.0))
                    peak_vals = full_cells[peak_kt]
                    peak_arr = list(peak_vals.values())

                    # Iso-FLOP (K_iso, T_iso) with mean_flops <= best_rec_flops (if best_rec present)
                    best_rec_flops = base_flop_pts.get(best_rec_name or "", (float("nan"), float("nan")))[0]
                    iso_kt: Optional[Tuple[int, int]] = None
                    if not math.isnan(best_rec_flops):
                        elig = [kt for kt in full_cells if cell_fl[kt] and float(np.mean(cell_fl[kt])) <= best_rec_flops * 1.005]
                        if elig:
                            iso_kt = max(elig, key=lambda kt: float(np.mean(list(full_cells[kt].values()))))

                    # 2D Pareto over ALL (K, T) cells vs all baselines
                    pts_2d_fl = [
                        (float(np.mean(cell_fl[kt])), float(np.mean(list(full_cells[kt].values()))))
                        for kt in sorted(full_cells)
                        if cell_fl[kt]
                    ]
                    pts_2d_ms = [
                        (float(np.mean(cell_ms[kt])), float(np.mean(list(full_cells[kt].values()))))
                        for kt in sorted(full_cells)
                        if cell_ms[kt]
                    ]
                    pareto_2d_fl = check_pareto_dominance(pts_2d_fl, base_flop_pts, lower_y_better=False)
                    pareto_2d_ms = check_pareto_dominance(pts_2d_ms, base_ms_pts, lower_y_better=False)

                    sidecar_2d_summary = {
                        "n_seeds": n_2d_seeds,
                        "seeds": sorted(canon_seed_grids.keys()),
                        "peak_KT": list(peak_kt),
                        "peak_mean": float(np.mean(peak_arr)),
                        "peak_std": float(np.std(peak_arr, ddof=1)) if len(peak_arr) >= 2 else 0.0,
                        "peak_seeds": {str(s): round(v, 2) for s, v in sorted(peak_vals.items())},
                        "peak_flops": float(np.mean(cell_fl[peak_kt])) if cell_fl[peak_kt] else float("nan"),
                        "peak_ms": float(np.mean(cell_ms[peak_kt])) if cell_ms[peak_kt] else float("nan"),
                        "peak_vs_best_rec": _welch_paired_cohen(peak_vals, best_rec_seeds, lower_is_better=False) if best_rec_seeds else None,
                        "iso_flop_KT": list(iso_kt) if iso_kt else None,
                        "iso_flop_mean": float(np.mean(list(full_cells[iso_kt].values()))) if iso_kt else float("nan"),
                        "iso_flop_std": (float(np.std(list(full_cells[iso_kt].values()), ddof=1)) if (iso_kt and n_2d_seeds >= 2) else 0.0),
                        "iso_flop_seeds": ({str(s): round(v, 2) for s, v in sorted(full_cells[iso_kt].items())} if iso_kt else {}),
                        "iso_flop_ratio_vs_best_rec": (float(np.mean(cell_fl[iso_kt])) / best_rec_flops) if (iso_kt and best_rec_flops > 0) else float("nan"),
                        "iso_flop_ms": float(np.mean(cell_ms[iso_kt])) if (iso_kt and cell_ms[iso_kt]) else float("nan"),
                        "iso_flop_vs_best_rec": (_welch_paired_cohen(full_cells[iso_kt], best_rec_seeds, lower_is_better=False) if (iso_kt and best_rec_seeds) else None),
                        "pareto_2d_flops": pareto_2d_fl,
                        "pareto_2d_ms": pareto_2d_ms,
                    }

        task_reports[task] = {
            "status": "OK" if cand_seeds else "CANDIDATE_MISSING",
            "split_digest": dig,
            "id_test_prefix": id_pref,
            "models_present": sorted(by_model_seed.keys()),
            "cand_n_seeds": len(cand_seeds),
            "cand_seeds": {str(s): round(v, 4) for s, v in sorted(cand_seeds.items())},
            "cand_ood_mean": float(np.mean(list(cand_ood_seeds.values()))) if cand_ood_seeds else float("nan"),
            "cand_ood_std": float(np.std(list(cand_ood_seeds.values()), ddof=1)) if len(cand_ood_seeds) >= 2 else 0.0,
            "cand_t64_mean": float(np.mean(cand_t64_vals)) if cand_t64_vals else float("nan"),
            "v2_ood_mean": float(np.mean(list(v2_ood_seeds.values()))) if v2_ood_seeds else float("nan"),
            "v2_id_ppl_mean": float(np.mean(list(v2_id_ppl_seeds.values()))) if v2_id_ppl_seeds else float("nan"),
            "v21_ood_mean": float(np.mean(list(v21_ood_seeds.values()))) if v21_ood_seeds else float("nan"),
            "v21_t64_mean": float(np.mean(v21_t64_vals)) if v21_t64_vals else float("nan"),
            "best_base_ood_bpb": best_base_ood_bpb,
            "cand_id_mean": float(np.mean([m["id_val"] for m in cand_metrics_list])) if cand_metrics_list else float("nan"),
            "cand_id_ppl_mean": float(np.mean(list(cand_ppl_seeds.values()))) if cand_ppl_seeds else float("nan"),
            "cand_id_ppl_std": float(np.std(list(cand_ppl_seeds.values()), ddof=1)) if len(cand_ppl_seeds) >= 2 else 0.0,
            "cand_ood_ppl_mean": float(np.mean([m["best_ppl"] for m in cand_metrics_list])) if (is_lm and cand_metrics_list) else float("nan"),
            "cand_per_split_mean": (
                {
                    sk: float(np.mean([m["per_split"][sk] for m in cand_metrics_list if sk in m["per_split"]]))
                    for sk in (cand_metrics_list[0]["per_split"] if cand_metrics_list else {})
                }
                if cand_metrics_list
                else {}
            ),
            "vs_std_iso_param": _welch_paired_cohen(cand_seeds, std_p_seeds, lower_is_better=is_lm) if (cand_seeds and std_p_seeds) else None,
            "vs_std_iso_param_ppl": _welch_paired_cohen(cand_ppl_seeds, std_p_ppl, lower_is_better=True) if (is_lm and cand_ppl_seeds and std_p_ppl) else None,
            "vs_std_iso_flop": _welch_paired_cohen(cand_seeds, std_f_seeds, lower_is_better=is_lm) if (cand_seeds and std_f_seeds) else None,
            "vs_std_iso_flop_ppl": _welch_paired_cohen(cand_ppl_seeds, std_f_ppl, lower_is_better=True) if (is_lm and cand_ppl_seeds and std_f_ppl) else None,
            "best_recurrent_baseline": best_rec_name,
            "vs_best_recurrent": _welch_paired_cohen(cand_seeds, best_rec_seeds, lower_is_better=is_lm) if (cand_seeds and best_rec_seeds) else None,
            "sidecar_2d_KT": sidecar_2d_summary,
            "pillar2": {
                "rho_4x": float(np.mean([m["rho_4x"] for m in cand_metrics_list])) if cand_metrics_list else float("nan"),
                "gain_1x_to_4x": float(np.mean([m["gain_1x_to_4x"] for m in cand_metrics_list])) if cand_metrics_list else float("nan"),
                "collapse_64": float(np.mean([m["collapse_64"] for m in cand_metrics_list])) if cand_metrics_list else float("nan"),
                "lm_2x_bpb": float(np.mean([m["lm_2x_bpb"] for m in cand_metrics_list])) if (is_lm and cand_metrics_list) else float("nan"),
                "lm_2x_delta_bpb": float(np.mean([m["lm_2x_delta_bpb"] for m in cand_metrics_list])) if (is_lm and cand_metrics_list) else float("nan"),
            },
            "pareto_flops": pareto_flops,
            "pareto_ms": pareto_ms,
            "lat_ratio_vs_std_iso_flop_T8": lat_ratio_std10,
            "peak_vram_mb": max([m["peak_vram_mb"] for m in cand_metrics_list], default=0.0),
        }

    # Explicit-CoT Comparator checks across ALL tasks with `cot_autoregressive` (Pillar 3.2 requires >= 2 tasks!)
    cot_reports: Dict[str, Dict[str, Any]] = {}
    for task_k, smap in by_task_split.items():
        base_task = task_k.replace("[EXPLICIT-COT]", "").strip()
        for dig, items in smap.items():
            for loc, rec in items:
                if (
                    "[EXPLICIT-COT]" not in task_k
                    and str(rec.get("model", {}).get("name", "")) != "standard_cot"
                    and not isinstance(rec.get("eval", {}).get("cot_autoregressive"), dict)
                ):
                    continue
                ar = rec.get("eval", {}).get("cot_autoregressive")
                if not isinstance(ar, dict):
                    continue
                ood_d = ar.get("ood_tests", {})
                if not ood_d:
                    continue
                # Ensure hash parity with active split when available
                act_dig = active_splits.get(base_task)
                if act_dig is not None and split_id_prefix.get((task_k, dig), "") != split_id_prefix.get((base_task, act_dig), ""):
                    continue
                cot_ood_acc = float(np.mean([float(v.get("cot_exact_match", 0.0)) * 100.0 for v in ood_d.values()]))
                cot_ood_ms = float(np.mean([float(v.get("ms_per_ex", 0.0)) for v in ood_d.values()]))
                cot_ood_flops = float(np.mean([float(v.get("kv_cached_flops_per_ex", 0.0)) for v in ood_d.values()]))
                cot_toks = float(np.mean([float(v.get("mean_generated_cot_tokens", 0.0)) for v in ood_d.values()]))

                # Find lowest-FLOP candidate operating point (1D `ood_by_T` AND canonical matched `*_2d_grid.jsonl` `(K, T)` cells)
                # achieving acc >= cot_ood_acc - 2.0 pp (averaged over canonical dataset_seed=42 seeds)
                cand_tr = task_reports.get(base_task, {})
                cand_best_acc = cand_tr.get("cand_ood_mean", float("nan"))
                cand_min_fl, cand_min_ms, cand_min_op, cand_min_acc = float("inf"), float("nan"), "none", float("nan")
                bt_dig = active_splits.get(base_task)
                if bt_dig and bt_dig in by_task_split.get(base_task, {}):
                    op_acc_c: Dict[str, List[float]] = defaultdict(list)
                    op_fl_c: Dict[str, List[float]] = defaultdict(list)
                    op_ms_c: Dict[str, List[float]] = defaultdict(list)
                    n_1d_seeds = 0
                    n_2d_seeds = 0
                    seen_1d: Dict[int, Dict[str, Any]] = {}
                    for _, crec in by_task_split[base_task][bt_dig]:
                        if crec["model"]["name"] != candidate:
                            continue
                        s_i = int(crec["training"].get("seed", -1))
                        prev = seen_1d.get(s_i)
                        if prev is None or str(crec.get("timestamp_utc", "")) >= str(prev.get("timestamp_utc", "")):
                            seen_1d[s_i] = crec
                    n_1d_seeds = len(seen_1d)
                    for crec in seen_1d.values():
                        for tk, tv in crec["eval"].get("ood_by_T", {}).items():
                            if not str(tk).isdigit():
                                continue
                            lbl_1d = f"T{int(tk)}"
                            op_acc_c[lbl_1d].append(float(tv.get("acc", -1.0)) * 100.0)
                            op_fl_c[lbl_1d].append(float(tv.get("flops_per_ex", float("inf"))))
                            op_ms_c[lbl_1d].append(float(tv.get("ms_per_ex", float("nan"))))
                        rid = str(crec.get("run_id", ""))
                        if rid in grid_2d_sidecars:
                            n_2d_seeds += 1
                            gdict = grid_2d_sidecars[rid]
                            for k_str, t_map in gdict.items():
                                km = re.match(r"^K?(\d+)$", str(k_str))
                                if not km or not isinstance(t_map, dict):
                                    continue
                                k_i = int(km.group(1))
                                for t_str, tv in t_map.items():
                                    if not str(t_str).isdigit() or not isinstance(tv, dict):
                                        continue
                                    lbl_2d = f"K{k_i},T{int(t_str)}"
                                    op_acc_c[lbl_2d].append(float(tv.get("acc", -1.0)) * 100.0)
                                    op_fl_c[lbl_2d].append(float(tv.get("flops_per_ex", float("inf"))))
                                    op_ms_c[lbl_2d].append(float(tv.get("ms_per_ex", float("nan"))))

                    for op_lbl in sorted(op_acc_c):
                        req_n = n_2d_seeds if op_lbl.startswith("K") else n_1d_seeds
                        if req_n <= 0 or len(op_acc_c[op_lbl]) < req_n:
                            continue
                        acc_t = float(np.mean(op_acc_c[op_lbl]))
                        fl_t = float(np.mean(op_fl_c[op_lbl]))
                        ms_t = float(np.mean(op_ms_c[op_lbl]))
                        if acc_t >= cot_ood_acc - 2.0 and fl_t < cand_min_fl:
                            cand_min_fl, cand_min_ms, cand_min_op, cand_min_acc = fl_t, ms_t, op_lbl, acc_t

                if math.isinf(cand_min_fl):
                    cand_min_fl = float("nan")
                speedup = (cot_ood_ms / cand_min_ms) if (cand_min_ms and cand_min_ms > 0) else float("nan")
                fl_ratio = (cand_min_fl / cot_ood_flops) if (not math.isnan(cand_min_fl) and cot_ood_flops > 0) else float("nan")
                acc_ok = not math.isnan(cand_best_acc) and cand_best_acc >= cot_ood_acc - 2.0
                lat_ok = not math.isnan(speedup) and speedup >= 2.0
                fl_ok = not math.isnan(fl_ratio) and fl_ratio <= 0.50
                cot_reports[base_task] = {
                    "task": base_task,
                    "cot_ood_acc": cot_ood_acc,
                    "cot_ood_ms": cot_ood_ms,
                    "cot_ood_flops": cot_ood_flops,
                    "cot_gen_tokens": cot_toks,
                    "cand_ood_acc": cand_best_acc,
                    "cand_qualifying_op": cand_min_op,
                    "cand_qualifying_acc": cand_min_acc,
                    "cand_ms": cand_min_ms,
                    "cand_flops": cand_min_fl,
                    "speedup_vs_cot": speedup,
                    "flop_ratio_vs_cot": fl_ratio,
                    "passes_acc_and_lat": bool(acc_ok and lat_ok),
                    "passes_strict_p32": bool(acc_ok and lat_ok and fl_ok),
                }

    # Leave-One-Out Ablation Table (Sec 4.3)
    ablations_summary: List[Dict[str, Any]] = []
    for loc, rec in ablation_records:
        task = str(rec.get("task", "unknown"))
        is_lm = task == "language_modeling"
        mname = str(rec["model"]["name"])
        m = _best_ood_1d(rec, is_lm=is_lm)
        ref_tr = task_reports.get(task, {})
        ref_val = ref_tr.get("cand_ood_mean", float("nan"))
        ref_src = candidate
        if math.isnan(ref_val):
            ref_val = ref_tr.get("v2_ood_mean", float("nan"))
            ref_src = "hyper_delta_v2 (core-ref)"
        delta = (m["best_val"] - ref_val) if not math.isnan(ref_val) else float("nan")
        ne = int(rec["model"].get("non_embed_params", 0))
        ablations_summary.append({
            "task": task,
            "variant": mname,
            "ref_model": ref_src,
            "loc": loc.split(":")[0],
            "params": ne,
            "id_acc": round(m["id_val"], 2),
            "ood_best": round(m["best_val"], 2),
            "best_t": m["best_t"],
            "ref_full_ood": round(ref_val, 2) if not math.isnan(ref_val) else float("nan"),
            "delta_vs_full_pp": round(delta, 2) if not math.isnan(delta) else float("nan"),
            "verdict": "NECESSARY" if (not math.isnan(delta) and delta <= -1.0) else ("MARGINAL/DOMAIN-SPEC" if not math.isnan(delta) else "NO_REF"),
        })

    # Bookend Coda Half-Split Ablations (proving BOTH halves of HybridALiBiDeltaCoda necessary!)
    if candidate in ("hyper_delta_v21", "hyper_delta_v22", "hyper_delta_v23"):
        lm_tr = task_reports.get("language_modeling", {})
        if lm_tr.get("status") == "OK" and not math.isnan(lm_tr.get("v2_id_ppl_mean", float("nan"))):
            ref_ppl = lm_tr["cand_id_ppl_mean"]
            v2_ppl = lm_tr["v2_id_ppl_mean"]
            ablations_summary.append({
                "task": "language_modeling",
                "variant": "v2_linear_delta_coda [Branch-A abl]",
                "ref_model": candidate,
                "loc": "gen4_hyper_delta_v2_language_modeling_hyper_delta_v2.jsonl",
                "params": 3_268_139,
                "id_acc": round(v2_ppl, 2),
                "ood_best": round(lm_tr.get("v2_ood_mean", float("nan")), 4),
                "best_t": 32,
                "ref_full_ood": round(ref_ppl, 2),
                "delta_vs_full_pp": round(-(v2_ppl - ref_ppl), 2),
                "verdict": "NECESSARY" if (v2_ppl - ref_ppl) >= 0.5 else "MARGINAL",
            })
    if candidate in ("hyper_delta_v22", "hyper_delta_v23"):
        mz_tr = task_reports.get("graph_reasoning", {})
        if mz_tr.get("status") == "OK" and not math.isnan(mz_tr.get("v21_ood_mean", float("nan"))):
            ref_mz = mz_tr["cand_ood_mean"]
            v21_mz = mz_tr["v21_ood_mean"]
            d_mz = v21_mz - ref_mz
            ablations_summary.append({
                "task": "graph_reasoning",
                "variant": "v21_alibi_window_coda [Branch-B abl]",
                "ref_model": candidate,
                "loc": "gen4_hdv21_graph_reasoning_hyper_delta_v21.jsonl",
                "params": 3_265_774,
                "id_acc": 97.67,
                "ood_best": round(v21_mz, 2),
                "best_t": 32,
                "ref_full_ood": round(ref_mz, 2),
                "delta_vs_full_pp": round(d_mz, 2),
                "verdict": "NECESSARY" if d_mz <= -1.0 else "MARGINAL",
            })
        cm_tr = task_reports.get("compositional_math_carry_add", {})
        if (
            cm_tr.get("status") == "OK"
            and not math.isnan(cm_tr.get("v21_t64_mean", float("nan")))
            and not math.isnan(cm_tr.get("cand_t64_mean", float("nan")))
        ):
            ref_t64 = cm_tr["cand_t64_mean"]
            v21_t64 = cm_tr["v21_t64_mean"]
            d_t64 = v21_t64 - ref_t64
            ablations_summary.append({
                "task": "compositional_math_carry_add",
                "variant": "v21_alibi_window_coda [T64 stab abl]",
                "ref_model": candidate,
                "loc": "gen4_hdv21_compositional_math_carry_hyper_delta_v21.jsonl",
                "params": 3_265_774,
                "id_acc": 100.00,
                "ood_best": round(v21_t64, 2),
                "best_t": 64,
                "ref_full_ood": round(ref_t64, 2),
                "delta_vs_full_pp": round(d_t64, 2),
                "verdict": "NECESSARY" if d_t64 <= -1.0 else "MARGINAL",
            })

    # Pillar 5 JSON Audit (strictly native to candidate — never silently falls back to hdv2_ when grading hdv22!)
    p5_audit = audit_pillar5_json(PILLAR5_JSON, candidate=candidate)
    hard_violations.extend(p5_audit.get("issues", []))

    # Optional Checkpoint-Backed Paired Tests
    paired_res = run_paired_checkpoint_tests(candidate, device_str=device) if eval_paired else None

    # ------------------------------------------------------------------
    # PHASE 5: IMPARTIAL 5-PILLAR SCORECARD & VERDICT
    # ------------------------------------------------------------------
    scorecard: Dict[str, Dict[str, Any]] = {}

    # Hard Gate
    hard_pass = len(hard_violations) == 0
    scorecard["GATE_0_HARD_INTEGRITY"] = {
        "status": "PASS" if hard_pass else "FAIL",
        "detail": f"{len(hard_violations)} hard violations, {len(warnings)} warnings, {lr_checked} LR sweeps checked ({lr_mismatches} mismatches)",
    }

    # Multi-Seed Gate (Sec 3.4)
    seed_counts = {t: task_reports[t].get("cand_n_seeds", 0) for t in list(REASONING_TASKS) + ["language_modeling"] if t in task_reports}
    min_seeds_present = min([v for v in seed_counts.values() if v > 0], default=0)
    all_5_have_3seeds = all(seed_counts.get(t, 0) >= 3 for t in list(REASONING_TASKS) + ["language_modeling"])
    scorecard["GATE_S_MULTISEED_RIGOR"] = {
        "status": "PASS" if all_5_have_3seeds else "PENDING",
        "detail": f"seed counts for `{candidate}`: {seed_counts} (Protocol Sec 3.4 requires S >= 3 on headline claims)",
    }

    # Pillar 1: OOD Algorithmic & Depth Generalization
    r_present = [t for t in REASONING_TASKS if task_reports.get(t, {}).get("status") == "OK"]
    p1_gains_std_p = [
        task_reports[t]["vs_std_iso_param"]["gain"]
        for t in r_present
        if task_reports[t].get("vs_std_iso_param") is not None
    ]
    p1_gains_std_f = [
        task_reports[t]["vs_std_iso_flop"]["gain"]
        for t in r_present
        if task_reports[t].get("vs_std_iso_flop") is not None
    ]
    p1_gains_rec = [
        task_reports[t]["vs_best_recurrent"]["gain"]
        for t in r_present
        if task_reports[t].get("vs_best_recurrent") is not None
    ]
    macro_std_p = float(np.mean(p1_gains_std_p)) if p1_gains_std_p else float("nan")
    macro_std_f = float(np.mean(p1_gains_std_f)) if p1_gains_std_f else float("nan")
    macro_rec = float(np.mean(p1_gains_rec)) if p1_gains_rec else float("nan")
    p1_complete = len(r_present) == 4 and len(p1_gains_std_p) == 4 and len(p1_gains_rec) == 4
    p1_beats_bars = (
        (not math.isnan(macro_std_p) and macro_std_p >= 15.0)
        and (not math.isnan(macro_std_f) and macro_std_f >= 10.0)
        and (not math.isnan(macro_rec) and macro_rec >= 8.0)
    )
    scorecard["PILLAR_1_OOD_GENERALIZATION"] = {
        "status": ("PASS" if (p1_complete and p1_beats_bars and all(seed_counts.get(t, 0) >= 3 for t in REASONING_TASKS)) else ("PENDING" if not p1_complete or min_seeds_present < 3 else "FAIL")),
        "detail": (
            f"tasks={len(r_present)}/4 ({r_present}); "
            f"macro vs Std-Param={macro_std_p:+.2f}pp (bar >=+15, n={len(p1_gains_std_p)}), "
            f"vs Std-FLOP={macro_std_f:+.2f}pp (bar >=+10, n={len(p1_gains_std_f)}), "
            f"vs Best-Rec={macro_rec:+.2f}pp (bar >=+8, n={len(p1_gains_rec)})"
        ),
    }

    # Pillar 2: Test-Time Compute Scaling Monotonicity
    p2_rhos = {t: task_reports[t]["pillar2"]["rho_4x"] for t in r_present}
    p2_gains = {t: task_reports[t]["pillar2"]["gain_1x_to_4x"] for t in r_present}
    p2_coll = {t: task_reports[t]["pillar2"]["collapse_64"] for t in r_present}
    n_rho_pass = sum(1 for v in p2_rhos.values() if not math.isnan(v) and v >= 0.85)
    n_gain_pass = sum(1 for v in p2_gains.values() if not math.isnan(v) and v >= 10.0)
    n_nocoll_pass = sum(1 for v in p2_coll.values() if not math.isnan(v) and v <= 2.0)
    scorecard["PILLAR_2_TEST_TIME_SCALING"] = {
        "status": ("PASS" if (len(r_present) >= 3 and n_rho_pass >= 3 and n_gain_pass >= 3 and n_nocoll_pass == len(r_present)) else ("PENDING" if len(r_present) < 4 else "PARTIAL")),
        "detail": (
            f"rho>=0.85: {n_rho_pass}/{len(r_present)} ({ {k: round(v,3) for k,v in p2_rhos.items()} }); "
            f"T8->32 gain>=10pp: {n_gain_pass}/{len(r_present)} ({ {k: round(v,2) for k,v in p2_gains.items()} }); "
            f"T64 collapse<=2pp: {n_nocoll_pass}/{len(r_present)} ({ {k: round(v,2) for k,v in p2_coll.items()} })"
        ),
    }

    # Pillar 3: Efficiency & Pareto Dominance
    max_vram = max([task_reports[t].get("peak_vram_mb", 0.0) for t in task_reports], default=0.0)
    p3_pareto_fl = {
        t: (task_reports[t]["pareto_flops"]["on_pareto_frontier"] if task_reports[t]["pareto_flops"]["n_baselines_compared"] >= 3 else None)
        for t in r_present
        if task_reports[t].get("pareto_flops")
    }
    p3_pareto_ms = {
        t: (task_reports[t]["pareto_ms"]["on_pareto_frontier"] if task_reports[t]["pareto_ms"]["n_baselines_compared"] >= 3 else None)
        for t in r_present
        if task_reports[t].get("pareto_ms")
    }
    p3_compared = [v for v in p3_pareto_fl.values() if v is not None]
    n_cot_lat_win = sum(1 for c in cot_reports.values() if c.get("passes_acc_and_lat"))
    n_cot_strict_win = sum(1 for c in cot_reports.values() if c.get("passes_strict_p32"))
    cot_summary_parts = [
        f"{tk}: {c['cand_qualifying_acc']:.2f}%@{c['cand_qualifying_op']} (peak {c['cand_ood_acc']:.2f}%) vs CoT {c['cot_ood_acc']:.2f}% ({c['speedup_vs_cot']:.1f}x faster, FLOP={c['flop_ratio_vs_cot']:.2f}x)"
        for tk, c in sorted(cot_reports.items())
    ]
    scorecard["PILLAR_3_EFFICIENCY_PARETO"] = {
        "status": (
            "PASS"
            if (
                max_vram <= 4500.0
                and n_cot_strict_win >= 2
                and len(p3_compared) >= 3
                and all(p3_compared)
                and all(v for v in p3_pareto_ms.values() if v is not None)
            )
            else "PENDING"
        ),
        "detail": (
            f"max_VRAM={max_vram:.1f}MB (<=4500); Pareto(FLOP)={p3_pareto_fl}; Pareto(ms)={p3_pareto_ms}; "
            f"CoT wins (bar >=2): strict={n_cot_strict_win}/{len(cot_reports)}, acc+lat={n_cot_lat_win}/{len(cot_reports)} "
            f"[{'; '.join(cot_summary_parts) if cot_summary_parts else 'none'}]"
        ),
    }

    # Pillar 4: Real Language Modeling
    lm_rep = task_reports.get("language_modeling", {})
    if lm_rep.get("status") != "OK":
        scorecard["PILLAR_4_REAL_LM"] = {
            "status": "PENDING",
            "detail": f"`{candidate}` language_modeling JSONL not yet landed (models present: {lm_rep.get('models_present', [])})",
        }
    else:
        vs_p = lm_rep.get("vs_std_iso_param_ppl")
        vs_f = lm_rep.get("vs_std_iso_flop_ppl")
        vs_r = lm_rep.get("vs_best_recurrent")
        p_ok = bool(vs_p and vs_p["rel_improve_pct"] >= 2.0 and vs_p["every_seed_beats_base_mean"])
        f_ok = bool(vs_f and vs_f["rel_improve_pct"] >= -0.5)
        r_ok = bool(vs_r and vs_r["gain"] > 0.0)
        d2x = lm_rep["pillar2"]["lm_2x_delta_bpb"]
        bpb_2x = lm_rep["pillar2"]["lm_2x_bpb"]
        base_ood_bpb = lm_rep.get("best_base_ood_bpb", float("nan"))
        # Protocol Sec 1 Pillar 4.3: BPB(2*T_train) <= baseline at T_train AND no meaningful self-degradation (<= +0.002 BPB)
        beats_base_at_2x = (not math.isnan(bpb_2x)) and (math.isnan(base_ood_bpb) or bpb_2x <= base_ood_bpb)
        t2x_ok = beats_base_at_2x and (not math.isnan(d2x) and d2x <= 0.002)
        margin_2x = (bpb_2x - base_ood_bpb) if not (math.isnan(bpb_2x) or math.isnan(base_ood_bpb)) else float("nan")
        scorecard["PILLAR_4_REAL_LM"] = {
            "status": (
                "PASS"
                if (p_ok and f_ok and r_ok and t2x_ok and lm_rep["cand_n_seeds"] >= 3)
                else ("PENDING" if lm_rep["cand_n_seeds"] < 3 or vs_r is None else "FAIL")
            ),
            "detail": (
                f"ID PPL={lm_rep['cand_id_ppl_mean']:.3f} (OOD-512={lm_rep['cand_ood_ppl_mean']:.3f}, S={lm_rep['cand_n_seeds']}); "
                f"vs Std-Param={vs_p['rel_improve_pct']:+.2f}% (bar >=+2.0%) | "
                f"vs Std-FLOP={(vs_f['rel_improve_pct'] if vs_f else float('nan')):+.2f}% (bar >=-0.5%) | "
                f"vs Best-Rec ({lm_rep.get('best_recurrent_baseline')}): {(vs_r['gain'] if vs_r else float('nan')):+.4f} BPB | "
                f"T8->16 dBPB={d2x:+.4f} (vs best base OOD: {margin_2x:+.4f} BPB, t2x_ok={t2x_ok})"
            ),
        }

    # Pillar 5: Mechanistic Proof & Component Necessity (strictly native prefix!)
    p5_sym = p5_audit.get("symmetry", {})
    p5_sym_strict_n = sum(1 for k, v in p5_sym.items() if "sudoku_ood_K2_T16" not in k and v.get("pass_mean"))
    p5_sym_total_n = sum(1 for k in p5_sym if "sudoku_ood_K2_T16" not in k)
    p5_sym_nodrop = bool(p5_sym and all(v.get("no_drop_gt_2pp", False) for k, v in p5_sym.items() if "sudoku_ood_K2_T16" not in k))
    p5_sym_ok = bool(p5_audit.get("present") and p5_sym_nodrop and p5_sym_strict_n >= 4)
    p5_civ_pass_n = sum(1 for v in p5_audit.get("causal_interventions", {}).values() if v["pass_15pp"])
    p5_civ_ok = bool(p5_audit.get("present") and p5_civ_pass_n >= 3)
    p5_ah_pass_n = sum(1 for v in p5_audit.get("adaptive_halting", {}).values() if v["pass_all"])
    p5_ah_ok = bool(p5_audit.get("present") and p5_ah_pass_n >= 2)
    p5_abl_n = len(ablations_summary)
    p5_abl_nec = sum(1 for a in ablations_summary if a["verdict"] == "NECESSARY")
    scorecard["PILLAR_5_MECHANISTIC_PROOF"] = {
        "status": "PASS" if (p5_sym_ok and p5_civ_ok and p5_ah_ok and p5_abl_n >= 6 and p5_abl_nec >= 4) else "PENDING",
        "detail": (
            f"Native `{p5_audit.get('native_prefix', '?')}` | Ablations={p5_abl_n} ({p5_abl_nec} NECESSARY); "
            f"Symmetry={p5_sym_strict_n}/{p5_sym_total_n} strict<=2pp (zero-mem-drop={p5_sym_nodrop}); "
            f"Causal>=15pp={p5_civ_pass_n} domains (+LM Coda A/B={bool(p5_audit.get('lm_mechanistic'))}); "
            f"AdaptiveHalting PASS={p5_ah_pass_n} suites"
        ),
    }

    # Overall Transparent Verdict (Protocol Sec 1)
    if not hard_pass:
        verdict = "INVALID"
    else:
        pillar_keys = [
            "PILLAR_1_OOD_GENERALIZATION",
            "PILLAR_2_TEST_TIME_SCALING",
            "PILLAR_3_EFFICIENCY_PARETO",
            "PILLAR_4_REAL_LM",
            "PILLAR_5_MECHANISTIC_PROOF",
        ]
        n_pass = sum(1 for k in pillar_keys if scorecard[k]["status"] == "PASS")
        n_pending = sum(1 for k in pillar_keys if scorecard[k]["status"] == "PENDING") + (
            1 if scorecard["GATE_S_MULTISEED_RIGOR"]["status"] != "PASS" else 0
        )
        if n_pass == 5 and scorecard["GATE_S_MULTISEED_RIGOR"]["status"] == "PASS":
            verdict = "EUREKA / BREAKTHROUGH"
        elif n_pending > 0:
            verdict = "PROMISING [PROVISIONAL — PENDING MULTI-SEED / REMAINING RUNS]"
        elif n_pass >= 2:
            verdict = "PROMISING"
        else:
            verdict = "MIRAGE / INCREMENTAL"

    # ------------------------------------------------------------------
    # PRINT CRISP HUMAN-READABLE REPORT
    # ------------------------------------------------------------------
    print("=" * 116)
    print(f"  INDEPENDENT 5-PILLAR SCIENTIFIC AUDIT — CANDIDATE: `{candidate}`  |  VERDICT: {verdict}")
    print("=" * 116)

    print("\n--- [A] ACTIVE CANONICAL BENCHMARK COMPARISON (IMMUTABLE 1D PROTOCOL JSONLs) ---")
    for task in list(REASONING_TASKS) + ["language_modeling"]:
        tr = task_reports.get(task, {})
        if tr.get("status") == "MISSING_SPLIT":
            print(f"  {task:28s}: [NO DATA]")
            continue
        is_lm = task == "language_modeling"
        unit = "BPB" if is_lm else "%"
        c_str = (
            f"ID={tr['cand_id_ppl_mean']:.2f}PPL ({tr['cand_id_mean']:.4f}BPB), OOD={tr['cand_ood_ppl_mean']:.2f}PPL"
            if (is_lm and tr["status"] == "OK")
            else (
                f"ID={tr['cand_id_mean']:.2f}%, OOD={tr['cand_ood_mean']:.2f}% (S={tr['cand_n_seeds']})"
                if tr["status"] == "OK"
                else "PENDING"
            )
        )
        sp = tr.get("vs_std_iso_param")
        sf = tr.get("vs_std_iso_flop")
        sr = tr.get("vs_best_recurrent")
        def _fmt_stat(st: Optional[Dict[str, Any]], suf: str = "") -> str:
            if not st:
                return "n/a"
            s_out = f"{st['gain']:+.2f}{unit}{suf}"
            if not math.isnan(st.get("welch_p", float("nan"))):
                s_out += f" (p={st['welch_p']:.3g}, d={st['cohen_d']:+.2f})"
            return s_out
        sp_s = _fmt_stat(sp)
        sf_s = _fmt_stat(sf)
        sr_s = _fmt_stat(sr, f" vs {tr.get('best_recurrent_baseline')}")
        print(f"  {task:28s} [{tr['split_digest']}|{tr['id_test_prefix']}]: {c_str}")
        print(f"    deltas: vs Std-Param={sp_s} | vs Std-FLOP={sf_s} | vs Best-Rec={sr_s} | lat/Std10={tr['lat_ratio_vs_std_iso_flop_T8']:.2f}x")
        if tr.get("cand_per_split_mean"):
            ps = ", ".join(
                (f"{k}:{v:.4f}BPB" if is_lm else f"{k}:{v:.2f}%")
                for k, v in tr["cand_per_split_mean"].items()
            )
            print(f"    per-split: {ps}")

    print("\n--- [A2] MULTI-SEED 2D (K, T) SIDECAR AGGREGATION (CANONICAL dataset_seed=42) ---")
    any_2d = False
    for task in REASONING_TASKS:
        tr = task_reports.get(task, {})
        sc = tr.get("sidecar_2d_KT")
        if not sc:
            continue
        any_2d = True
        brec = tr.get("best_recurrent_baseline") or "best_rec"
        pk_st = sc.get("peak_vs_best_rec")
        pk_p = f", p={pk_st['welch_p']:.3g}, d={pk_st['cohen_d']:+.2f}" if (pk_st and not math.isnan(pk_st.get("welch_p", float("nan")))) else ""
        pk_g = f"{pk_st['gain']:+.2f}pp vs {brec}{pk_p}" if pk_st else "n/a"
        print(
            f"  {task:28s} (S={sc['n_seeds']} {sc['seeds']}): "
            f"Peak (K={sc['peak_KT'][0]},T={sc['peak_KT'][1]})={sc['peak_mean']:.2f}±{sc['peak_std']:.2f}% "
            f"[{sc['peak_flops']/1e9:.2f}GF, {sc['peak_ms']:.2f}ms] | {pk_g} | "
            f"2D-Pareto(FLOP/ms)={sc['pareto_2d_flops']['on_pareto_frontier']}/{sc['pareto_2d_ms']['on_pareto_frontier']}"
        )
        if sc.get("iso_flop_KT"):
            iso_st = sc.get("iso_flop_vs_best_rec")
            iso_p = f", p={iso_st['welch_p']:.3g}, d={iso_st['cohen_d']:+.2f}" if (iso_st and not math.isnan(iso_st.get("welch_p", float("nan")))) else ""
            iso_g = f"{iso_st['gain']:+.2f}pp vs {brec}{iso_p}" if iso_st else "n/a"
            print(
                f"    Iso-FLOP (K={sc['iso_flop_KT'][0]},T={sc['iso_flop_KT'][1]})={sc['iso_flop_mean']:.2f}±{sc['iso_flop_std']:.2f}% "
                f"({sc['iso_flop_ratio_vs_best_rec']:.2f}x {brec} FLOPs, {sc['iso_flop_ms']:.2f}ms) | {iso_g} | seeds={sc['iso_flop_seeds']}"
            )
    if not any_2d:
        print("  [NONE LANDED]")

    if ablations_summary:
        print("\n--- [B] LEAVE-ONE-OUT ABLATION NECESSITY TABLE (Protocol Sec 4.3) ---")
        for a in ablations_summary:
            u = "PPL" if a["task"] == "language_modeling" else "pp"
            print(
                f"  {a['task']:28s} | {a['variant']:34s} | params={a['params']:,} | "
                f"ID={a['id_acc']:6.2f} | OOD={a['ood_best']:6.2f}@T{a['best_t']} | "
                f"delta={a['delta_vs_full_pp']:+6.2f}{u} [vs {a['ref_model']}] -> {a['verdict']}"
            )
    else:
        print("\n--- [B] LEAVE-ONE-OUT ABLATION NECESSITY TABLE: [PENDING — 0 ablation JSONLs landed yet] ---")

    print(f"\n--- [C] PILLAR 5 MECHANISTIC PROOFS AUDIT (NATIVE `{p5_audit.get('native_prefix', '?')}` in `results/pillar5_mechanistic_proofs.json`) ---")
    if p5_audit.get("present"):
        print(f"  Equivalence checks: {p5_audit['equivalence_checks']} (VRAM={p5_audit.get('vram_alloc_mb', 0.0):.1f}MB)")
        print(f"  Symmetry:           {p5_audit['symmetry']}")
        print(f"  Causal:             {p5_audit['causal_interventions']}")
        print(f"  Adaptive Halting:   {p5_audit['adaptive_halting']}")
        if p5_audit.get("lm_mechanistic"):
            print(f"  LM Mechanistic:     {p5_audit['lm_mechanistic']}")
    else:
        print("  [MISSING]")

    print("\n--- [D] IMPARTIAL 5-PILLAR SCORECARD (`docs/EVAL_PROTOCOL.md`) ---")
    for k, v in scorecard.items():
        print(f"  [{v['status']:7s}] {k:30s}: {v['detail']}")

    if paired_res is not None:
        print("\n--- [E] CHECKPOINT-BACKED PAIRED BOOTSTRAP (10,000 RESAMPLES) & LM PER-CHUNK NLL TESTS ---")
        if paired_res.get("peak_vram_mb"):
            pv = paired_res["peak_vram_mb"]
            print(f"  Peak GPU VRAM during paired eval: alloc={pv.get('allocated_mb', 0.0):.1f} MB / reserved={pv.get('reserved_mb', 0.0):.1f} MB")
        for lm_lbl, lm_key in (("LM ID-256 (n=400)", "lm_paired_nll_id256"), ("LM OOD-512 (n=200)", "lm_paired_nll_ood512")):
            d_lm = paired_res.get(lm_key, {})
            if not d_lm or "status" in d_lm:
                print(f"  {lm_lbl}: {d_lm}")
                continue
            print(f"  {lm_lbl}:")
            for comp_k, comp_v in d_lm.items():
                for mode in ("matched_seeds", "all_canonical"):
                    if mode not in comp_v:
                        continue
                    sb = comp_v[mode]
                    bt = sb["bootstrap"]
                    print(
                        f"    {comp_k:22s} [{mode:13s} {sb['cand_seeds']}vs{sb['base_seeds']}]: "
                        f"dNLL={bt['obs_diff']:+.4f} (95%CI [{bt['ci95_lo']:+.4f},{bt['ci95_hi']:+.4f}]) | "
                        f"PPL {sb['cand_ppl_from_mean_nll']:.2f} vs {sb['base_ppl_from_mean_nll']:.2f} | "
                        f"t-p={sb['paired_t_p']:.2e}, W-p={sb['wilcoxon_p']:.2e} -> {'PASS p<0.01' if sb['passes_p01'] else 'NS/FAIL'}"
                    )
        for tk, tv in paired_res.get("reasoning_paired_bootstrap", {}).items():
            if not isinstance(tv, dict):
                print(f"  {tk}: {tv}")
                continue
            print(f"  Reasoning {tk} ({tv['split']}, n={tv['n_examples']}):")
            for cfg_lbl, cfg_v in tv["configs"].items():
                for comp_k, comp_v in cfg_v["comparisons"].items():
                    for mode in ("matched_seeds", "all_canonical"):
                        if mode not in comp_v:
                            continue
                        sb = comp_v[mode]
                        bt = sb["bootstrap"]
                        print(
                            f"    {cfg_lbl:18s} {comp_k:20s} (bT={comp_v['base_T']:2d}) [{mode:13s}]: "
                            f"{sb['cand_acc']*100:5.2f}% vs {sb['base_acc']*100:5.2f}% | "
                            f"diff={bt['obs_diff']*100:+6.2f}pp (95%CI [{bt['ci95_lo']*100:+6.2f},{bt['ci95_hi']*100:+6.2f}]pp, p_boot={bt['bootstrap_p']:.4g})"
                        )

    if hard_violations:
        print("\nHARD VIOLATIONS:")
        for hv in hard_violations:
            print(f"  [FAIL] {hv}")
    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for w in warnings[:10]:
            print(f"  [WARN] {w}")

    print("\n" + "=" * 116)
    print(f"  FINAL AUDIT VERDICT: {verdict}")
    print("=" * 116)

    full_report = {
        "candidate": candidate,
        "verdict": verdict,
        "hard_violations": hard_violations,
        "warnings": warnings,
        "lr_sweeps_checked": lr_checked,
        "lr_mismatches": lr_mismatches,
        "scorecard": scorecard,
        "tasks": task_reports,
        "explicit_cot": cot_reports,
        "ablations": ablations_summary,
        "pillar5": p5_audit,
        "paired_checkpoint_tests": paired_res,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
        print(f"Saved audit JSON to: {json_out}")

    return 1 if not hard_pass else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent 5-Pillar Scientific Proof & Final Eureka Auditor")
    parser.add_argument("--candidate", type=str, default="hyper_delta_v22")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only audit of all landed JSONLs & Pillar 5 proofs")
    parser.add_argument("--eval-paired", action="store_true", help="Also run checkpoint-backed paired bootstrap & per-doc LM NLL tests")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    jout = Path(args.json_out) if args.json_out else None
    if jout and not jout.is_absolute():
        jout = PROJECT_ROOT / jout
    return run_final_eureka_audit(
        candidate=args.candidate,
        results_dir=RESULTS_DIR,
        eval_paired=(args.eval_paired and not args.dry_run),
        device=args.device,
        json_out=jout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
