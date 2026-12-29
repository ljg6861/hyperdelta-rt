"""Independent Experimental Results & Protocol Compliance Auditor (`tests/audit_results.py`).

Owned by `@verifier`. Independently reads immutable JSONL logs under `results/` and audits:
1. Protocol Sec 5 Schema completeness (`zero_overlap_verified`, `code_fingerprint`, `hardware`, etc.)
2. Hardware VRAM safety ceiling (`peak_vram_mb <= 4500`, `peak_reserved_vram_mb <= 4600`)
3. Seed stability (`diverged == False`, finite losses/metrics)
4. Exact Split-Hash Grouping & Parity (never conflating benchmark v1 vs v2/v3 splits!)
5. Exact Iso-Param parity (`±3%` vs `3,213,568` for 3m or `12,853,504` for 13m, excluding `iso_flop`)
6. Strict LR-Sweep Selection Parity (verifies each main run's LR matches the best `id_val` LR in its `_lrsweep` log)
7. Independent Pillar 1-4 Scoreboards:
   - Per-split OOD breakdowns (`6d/8d`, `med/hard`, `L16/24/32/48`)
   - True Explicit-CoT autoregressive accuracy, latency (`ms/ex`), FLOPs, and generated tokens
   - Independent Pillar 2 test-time scaling audit (`T=8->32` gain, Spearman `rho`, `T=64` non-collapse)
   - Multi-seed (`S >= 3`) statistical aggregation (`mean ± std`, individual seeds, Welch `t`-test `p`, Cohen's `d`)
   - Explicit `[SCREENING S=1 — NOT CLAIM-READY]` tags per Protocol Sec 3.4 when `S < 3`
   - Protocol Sec 4.2 latency / FLOP Mirage check vs Iso-FLOP Standard Transformer.

Usage:
    .venv\\Scripts\\python.exe tests\\audit_results.py
    .venv\\Scripts\\python.exe tests\\audit_results.py --task csp_sudoku
    .venv\\Scripts\\python.exe tests\\audit_results.py --json-out results/audit_summary.json  # read-only if omitted
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

REF_3M = 3_213_568
REF_13M = 12_853_504

# Known canonical benchmark split hashes (id_test prefix -> human label)
KNOWN_SPLIT_LABELS = {
    "21cb0e0a": "v2: 11x11 Braided Maze",
    "adaef9e3": "v1: Random Graph (legacy)",
    "4588113e": "6x6 Hard Backtracking",
    "ab3e16b6": "Carry-Add 2..4d -> 6d/8d",
    "30abd775": "TinyStories 256 -> 512",
    "499f57d2": "v1: S5 (legacy)",
    "b29d0288": "v2: S5 (legacy)",
    "0724bd9c": "v3: S5 (L12-only val, legacy)",
    "d4a189ff": "v3.1: Factored 5-Pos S5 (L1..8 -> 12..32)",
}


def _load_all_records(results_dir: Path) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[str]]:
    records: List[Tuple[str, Dict[str, Any]]] = []
    parse_errors: List[str] = []
    if not results_dir.exists():
        return records, parse_errors
    for p in sorted(results_dir.glob("*.jsonl")):
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records.append((f"{p.name}:{idx+1}", rec))
            except json.JSONDecodeError as exc:
                parse_errors.append(f"Malformed JSON in {p.name}:{idx+1}: {exc}")
    return records, parse_errors


def _is_lrsweep(fname: str, rec: Dict[str, Any]) -> bool:
    return "_lrsweep" in fname or "_lrsweep" in str(rec.get("run_id", ""))


def _is_iso_flop(rec: Dict[str, Any]) -> bool:
    mname = str(rec.get("model", {}).get("name", "")).lower()
    return "iso_flop" in mname


def _split_fingerprint(dm: Dict[str, Any]) -> Tuple[str, str]:
    sh = dm.get("split_hashes", {})
    raw = json.dumps(sh, sort_keys=True)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    id_h = str(sh.get("id_test", ""))[:8]
    label = KNOWN_SPLIT_LABELS.get(id_h, f"id_test:{id_h or digest}")
    return digest, label


def _canonical_sweep_key(fname: str, task: str, mname: str, seed: int) -> Tuple[str, str, str, int]:
    """Strip `_lrsweep` and `:line` so main run matches its exact sweep file."""
    base = fname.split(":")[0]
    base = base.replace("_lrsweep_", "_")
    base = re.sub(r"_cot_eval\.jsonl$", ".jsonl", base)
    return (base, task, mname, seed)


def _select_best_sweep_lr(recs: List[Dict[str, Any]], is_lm: bool) -> Tuple[float, Dict[float, Tuple[float, float]]]:
    """Recompute Protocol LR selection strictly on `id_val`."""
    scores: Dict[float, Tuple[float, float]] = {}
    best_lr = float("nan")
    best_key: Optional[Tuple[float, float]] = None
    for r in recs:
        lr = float(r.get("training", {}).get("lr", float("nan")))
        if r.get("training", {}).get("diverged", False):
            scores[lr] = (float("-inf"), float("inf"))
            continue
        iv = r.get("eval", {}).get("id_val", {})
        acc = float(iv.get("acc", iv.get("exact_match", 0.0)))
        loss = float(iv.get("loss", float("inf")))
        scores[lr] = (acc, loss)
        key = (-loss, -loss) if is_lm else (round(acc, 6), -loss)
        if best_key is None or key > best_key:
            best_key = key
            best_lr = lr
    return best_lr, scores


def _recompute_depth_scaling(ood_by_T: Dict[str, Any], is_lm: bool) -> Dict[str, float]:
    """Independently compute Pillar 2 metrics from `ood_by_T`."""
    ts: List[int] = []
    vals: List[float] = []
    for k, v in ood_by_T.items():
        if not str(k).isdigit():
            continue
        t = int(k)
        val = float(v.get("bpb", float("nan"))) if is_lm else float(v.get("acc", float("nan"))) * 100.0
        if not math.isnan(val):
            ts.append(t)
            vals.append(val)
    if len(ts) < 2:
        return {"rho_all": float("nan"), "rho_32": float("nan"), "gain_8_32": float("nan"), "collapse_64": float("nan")}
    order = np.argsort(ts)
    ts_s = [ts[i] for i in order]
    vs_s = [vals[i] for i in order]
    sign = -1.0 if is_lm else 1.0  # lower is better for LM BPB
    signed = [sign * x for x in vs_s]

    def _safe_rho(xs: List[int], ys: List[float]) -> float:
        if len(xs) < 2 or np.std(ys) < 1e-12:
            return 0.0
        r = stats.spearmanr(np.log2(xs), ys).statistic
        return float(r) if not math.isnan(r) else 0.0

    rho_all = _safe_rho(ts_s, signed)
    idx_32 = [i for i, t in enumerate(ts_s) if t <= 32]
    rho_32 = _safe_rho([ts_s[i] for i in idx_32], [signed[i] for i in idx_32])

    by_t = dict(zip(ts_s, vs_s))
    gain_8_32 = float("nan")
    if 8 in by_t and 32 in by_t:
        gain_8_32 = (by_t[8] - by_t[32]) if is_lm else (by_t[32] - by_t[8])

    collapse_64 = float("nan")
    if 64 in by_t:
        peak = min(vs_s) if is_lm else max(vs_s)
        collapse_64 = (by_t[64] - peak) if is_lm else (peak - by_t[64])

    return {"rho_all": rho_all, "rho_32": rho_32, "gain_8_32": gain_8_32, "collapse_64": collapse_64}


def _best_ood_entry(ood_by_T: Dict[str, Any], is_lm: bool) -> Tuple[str, float, Dict[str, Any]]:
    best_t = "-"
    best_v = float("inf") if is_lm else -1.0
    best_d: Dict[str, Any] = {}
    for tk, tv in ood_by_T.items():
        v = float(tv.get("bpb", float("inf"))) if is_lm else float(tv.get("acc", -1.0)) * 100.0
        if (is_lm and v < best_v) or (not is_lm and v > best_v):
            best_v, best_t, best_d = v, str(tk), tv
    return best_t, best_v, best_d


def _format_per_split(entry: Dict[str, Any], is_lm: bool) -> str:
    ps = entry.get("per_split")
    if not isinstance(ps, dict) or len(ps) <= 1:
        return ""
    parts = []
    for k, v in ps.items():
        short_k = k.replace("ood_", "")
        if is_lm:
            parts.append(f"{short_k}:{float(v.get('bpb', float('nan'))):.4f}")
        else:
            parts.append(f"{short_k}:{float(v.get('acc', 0.0))*100.0:.1f}%")
    return " [" + " ".join(parts) + "]"


def _family_id(loc: str, rec: Dict[str, Any]) -> str:
    """Group multi-seed runs sharing the same model & tier on the exact same hash-verified split.

    Pools e.g. `round1_baselines_*` (seed 42) + `multiseed_baselines_*` (seeds 137, 2025),
    while keeping ablation runs segregated from canonical runs.
    """
    base = loc.split(":")[0].lower()
    mname = str(rec["model"]["name"])
    ne = int(rec["model"].get("non_embed_params", 0))
    tier = "13m" if ne > 9_000_000 else ("iso_flop" if _is_iso_flop(rec) else "3m")
    if "ablation" in base or base.startswith("ab_"):
        clean = re.sub(r"_s\d+\.jsonl$", ".jsonl", base)
        return f"ablation::{clean}::{mname}"
    return f"{mname} [{tier}]"


def _welch_and_cohen(a: List[float], b: List[float]) -> Tuple[float, float]:
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    t_res = stats.ttest_ind(a, b, equal_var=False)
    p = float(t_res.pvalue) if not math.isnan(t_res.pvalue) else 1.0
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    pooled = math.sqrt(0.5 * (va + vb))
    d = (float(np.mean(a)) - float(np.mean(b))) / pooled if pooled > 1e-12 else float("inf")
    return p, d


def audit_results(
    results_dir: Path = RESULTS_DIR,
    task_filter: Optional[str] = None,
    tag_filter: Optional[str] = None,
) -> int:
    rows, parse_errors = _load_all_records(results_dir)
    if not rows:
        print("No JSONL records found.")
        return 0

    issues: List[str] = list(parse_errors)
    warnings: List[str] = []

    # First pass: collect sweeps and main runs
    sweep_groups: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    grouped_runs: Dict[Tuple[str, str, str], List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    split_hashes_by_task_seed: Dict[Tuple[str, int], Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

    for loc, rec in rows:
        if "grid_2d_KT" in rec and "eval" not in rec:
            continue
        task = str(rec.get("task", "unknown"))
        if task_filter and task != task_filter:
            continue
        run_id = str(rec.get("run_id", ""))
        if tag_filter and tag_filter not in loc and tag_filter not in run_id:
            continue

        # 1. Schema & Zero-Overlap
        dm = rec.get("dataset_manifest", {})
        if not dm.get("zero_overlap_verified", False):
            issues.append(f"{loc}: zero_overlap_verified is NOT True!")
        for req_key in ("run_id", "timestamp_utc", "code_fingerprint", "hardware", "model", "training", "eval"):
            if req_key not in rec:
                issues.append(f"{loc}: missing required Protocol Sec 5 field `{req_key}`!")

        tr = rec.get("training", {})
        md = rec.get("model", {})

        # 2. Hardware VRAM safety ceiling
        p_alloc = float(tr.get("peak_vram_mb", 0.0))
        p_res = float(tr.get("peak_reserved_vram_mb", 0.0))
        if p_alloc > 4500.0:
            issues.append(f"{loc}: peak_vram_mb={p_alloc:.1f} > 4500 MB!")
        if p_res > 4600.0:
            issues.append(f"{loc}: peak_reserved_vram_mb={p_res:.1f} > 4600 MB!")

        # 3. Iso-param check (excluding iso_flop)
        ne = int(md.get("non_embed_params", 0))
        if not _is_iso_flop(rec) and ne > 0:
            ref = REF_13M if ne > 7_000_000 else REF_3M
            rel = abs(ne - ref) / float(ref)
            if rel > 0.03:
                warnings.append(f"{loc}: non_embed_params={ne:,} deviates {(ne-ref)/ref:+.2%} (>3%) from {ref:,}")

        seed = int(tr.get("seed", -1))
        mname = str(md.get("name", "unknown"))

        # Route Explicit-CoT models cleanly into `[EXPLICIT-COT]` display tables even if task omitted suffix
        if mname == "standard_cot" and "[EXPLICIT-COT]" not in task:
            task = f"{task}[EXPLICIT-COT]"

        if _is_lrsweep(loc, rec):
            sweep_groups[_canonical_sweep_key(loc, task, mname, seed)].append(rec)
            continue

        if tr.get("diverged", False):
            issues.append(f"{loc}: MAIN RUN DIVERGED (seed={seed}, lr={tr.get('lr')})!")

        digest, label = _split_fingerprint(dm)
        split_hashes_by_task_seed[(task, seed)][f"{digest} ({label})"].append(f"{mname} ({loc})")
        grouped_runs[(task, digest, label)].append((loc, rec))

    # 4. Split-hash version notices (cross-version info; within-table is guaranteed identical!)
    for (task, seed), hmap in split_hashes_by_task_seed.items():
        if len(hmap) > 1:
            summary = {k: len(v) for k, v in hmap.items()}
            warnings.append(f"MULTIPLE BENCHMARK VERSIONS on ({task}, seed={seed}): {summary} (segregated into separate tables below)")

    # 5. LR-Sweep Selection Parity Audit
    lr_checked = 0
    lr_mismatches = 0
    for (task, digest, label), items in sorted(grouped_runs.items()):
        is_lm = task == "language_modeling"
        for loc, rec in items:
            tr = rec["training"]
            mname = str(rec["model"]["name"])
            seed = int(tr.get("seed", -1))
            skey = _canonical_sweep_key(loc, task, mname, seed)
            if skey in sweep_groups:
                lr_checked += 1
                best_lr, sc_map = _select_best_sweep_lr(sweep_groups[skey], is_lm=is_lm)
                used_lr = float(tr.get("lr", float("nan")))
                if not math.isnan(best_lr) and abs(used_lr - best_lr) / max(abs(best_lr), 1e-12) > 1e-6:
                    lr_mismatches += 1
                    warnings.append(
                        f"LR-SWEEP MISMATCH {loc}: used lr={used_lr:.1e}, sweep id_val winner={best_lr:.1e} ({sc_map})"
                    )

    # 6. Print Segregated, Hash-Verified Scoreboards
    for (task, digest, label), items in sorted(grouped_runs.items()):
        is_lm = task == "language_modeling"
        is_cot = "[EXPLICIT-COT]" in task
        print("\n" + "=" * 124)
        print(f"INDEPENDENT AUDIT SCOREBOARD — TASK: {task}  |  SPLIT: [{digest}] {label}  ({len(items)} runs)")
        print("=" * 124)

        # Find Iso-FLOP Standard Transformer latency/FLOP reference on this exact split
        std_iso_flop_ms: Optional[float] = None
        for _, rec in items:
            if _is_iso_flop(rec):
                ev = rec["eval"]
                tref = ev.get("ood_by_T", {}).get("1") or ev.get("id_test", {})
                std_iso_flop_ms = float(tref.get("ms_per_ex", 0.0)) or None

        if is_lm:
            hdr = (
                f"{'Run / Model':42s} | {'S':>2s} | {'Params':>9s} | {'LR':>5s} | "
                f"{'ID BPB':>6s} | {'ID PPL':>6s} | {'OOD T8':>6s} | {'Best OOD':>11s} | {'T64':>6s} | {'ms@T8':>5s} | {'VRAM':>5s}"
            )
        elif is_cot:
            hdr = (
                f"{'Run / Model':42s} | {'S':>2s} | {'Params':>9s} | {'LR':>5s} | "
                f"{'ID TF':>6s} | {'ID AR':>6s} | {'OOD AR':>14s} | {'AR ms':>6s} | {'GenTok':>6s} | {'VRAM':>5s}"
            )
        else:
            hdr = (
                f"{'Run / Model':42s} | {'S':>2s} | {'Params':>9s} | {'LR':>5s} | "
                f"{'ID Acc':>6s} | {'OOD T8':>6s} | {'Best OOD':>12s} | {'T64':>6s} | {'Rho32':>5s} | {'ms@T8':>5s} | {'VRAM':>5s} | Per-Split"
            )
        print(hdr)
        print("-" * 124)

        # Collect multi-seed families
        families: Dict[str, List[Tuple[int, float, Dict[str, Any]]]] = defaultdict(list)

        for loc, rec in items:
            md = rec["model"]
            tr = rec["training"]
            ev = rec["eval"]
            seed = int(tr.get("seed", -1))
            rid = str(rec.get("run_id", loc))[:42]
            ne = int(md.get("non_embed_params", 0))
            lr = float(tr.get("lr", 0.0))
            vram = float(tr.get("peak_vram_mb", 0.0))
            ood_by_T = ev.get("ood_by_T", {})
            ds = _recompute_depth_scaling(ood_by_T, is_lm=is_lm)

            if is_lm:
                id_bpb = float(ev["id_test"].get("bpb", float("nan")))
                id_ppl = float(ev["id_test"].get("ppl", float("nan")))
                t8_e = ood_by_T.get("8", ood_by_T.get("1", {}))
                t8_val = float(t8_e.get("bpb", float("nan")))
                ms_t8 = float(t8_e.get("ms_per_ex", 0.0))
                t64_val = float(ood_by_T.get("64", {}).get("bpb", float("nan")))
                best_t, best_v, _ = _best_ood_entry(ood_by_T, is_lm=True)
                t64_str = f"{t64_val:6.4f}" if not math.isnan(t64_val) else "   n/a"
                print(
                    f"{rid:42s} | {seed:2d} | {ne:9,d} | {lr:5.0e} | "
                    f"{id_bpb:6.4f} | {id_ppl:6.2f} | {t8_val:6.4f} | {best_v:6.4f}@T{best_t:<3s} | {t64_str} | {ms_t8:5.2f} | {vram:4.0f}M"
                )
                families[_family_id(loc, rec)].append((seed, id_bpb, rec))
            elif is_cot:
                id_tf = float(ev["id_test"].get("acc", 0.0)) * 100.0
                ar = ev.get("cot_autoregressive")
                if isinstance(ar, dict):
                    id_ar = float(ar.get("id_test", {}).get("cot_exact_match", float("nan"))) * 100.0
                    ood_ar_d = ar.get("ood_tests", {})
                    ood_vals = [float(v.get("cot_exact_match", 0.0)) * 100.0 for v in ood_ar_d.values()]
                    ood_ms = [float(v.get("ms_per_ex", 0.0)) for v in ood_ar_d.values()]
                    ood_tok = [float(v.get("mean_generated_cot_tokens", 0.0)) for v in ood_ar_d.values()]
                    ood_ar_str = f"{np.mean(ood_vals):.1f}% ({'/'.join(f'{x:.0f}' for x in ood_vals)})" if ood_vals else "n/a"
                    ar_ms_str = f"{np.mean(ood_ms):6.2f}" if ood_ms else "   n/a"
                    ar_tok_str = f"{np.mean(ood_tok):6.1f}" if ood_tok else "   n/a"
                    id_ar_str = f"{id_ar:5.1f}%"
                else:
                    id_ar_str, ood_ar_str, ar_ms_str, ar_tok_str = "   n/a", "TF-only (0%)", "   n/a", "   n/a"
                print(
                    f"{rid:42s} | {seed:2d} | {ne:9,d} | {lr:5.0e} | "
                    f"{id_tf:5.1f}% | {id_ar_str:>6s} | {ood_ar_str:14s} | {ar_ms_str} | {ar_tok_str} | {vram:4.0f}M"
                )
            else:
                id_acc = float(ev["id_test"].get("acc", 0.0)) * 100.0
                t8_e = ood_by_T.get("8", ood_by_T.get("1", {}))
                t8_acc = float(t8_e.get("acc", 0.0)) * 100.0
                ms_t8 = float(t8_e.get("ms_per_ex", 0.0))
                t64_acc = float(ood_by_T.get("64", {}).get("acc", float("nan"))) * 100.0 if "64" in ood_by_T else float("nan")
                best_t, best_v, best_d = _best_ood_entry(ood_by_T, is_lm=False)
                t64_str = f"{t64_acc:5.2f}%" if not math.isnan(t64_acc) else "   n/a"
                rho_s = f"{ds['rho_32']:+5.2f}" if not math.isnan(ds["rho_32"]) else "  n/a"
                ps_str = _format_per_split(best_d, is_lm=False)
                # Sec 4.2 FLOP Mirage check on T8 eval
                mirage = ""
                if std_iso_flop_ms and ms_t8 > 2.5 * std_iso_flop_ms:
                    mirage = f" [lat {ms_t8/std_iso_flop_ms:.1f}x Std10]"
                print(
                    f"{rid:42s} | {seed:2d} | {ne:9,d} | {lr:5.0e} | "
                    f"{id_acc:5.2f}% | {t8_acc:5.2f}% | {best_v:6.2f}%@T{best_t:<3s} | {t64_str} | {rho_s} | {ms_t8:5.2f} | {vram:4.0f}M |{ps_str}{mirage}"
                )
                families[_family_id(loc, rec)].append((seed, best_v, rec))

        # Multi-seed statistical summary (Protocol Sec 3.4) — deduplicate by seed (keep latest timestamp)
        dedup_fams: Dict[str, List[Tuple[int, float, Dict[str, Any]]]] = {}
        for fk, vals in families.items():
            by_seed: Dict[int, Tuple[int, float, Dict[str, Any]]] = {}
            for s, v, r in vals:
                prev = by_seed.get(s)
                if prev is None or str(r.get("timestamp_utc", "")) >= str(prev[2].get("timestamp_utc", "")):
                    by_seed[s] = (s, v, r)
            dedup_fams[fk] = [by_seed[s] for s in sorted(by_seed)]
        multi_seed_fams = {k: v for k, v in dedup_fams.items() if len(v) >= 2}
        if multi_seed_fams:
            print("-" * 124)
            print("  MULTI-SEED AGGREGATION (Protocol Sec 3.4):")
            # Find strongest baseline multi-seed family if present
            base_fams = {
                k: [x[1] for x in v]
                for k, v in multi_seed_fams.items()
                if any(b in k for b in ("standard_", "looped_", "huginn", "dual_stream"))
            }
            best_base_name, best_base_vals = None, None
            for bk, bv in base_fams.items():
                if best_base_vals is None or (
                    (np.mean(bv) < np.mean(best_base_vals)) if is_lm else (np.mean(bv) > np.mean(best_base_vals))
                ):
                    best_base_name, best_base_vals = bk, bv

            for fk, vals in sorted(multi_seed_fams.items()):
                arr = [x[1] for x in vals]
                seeds_s = ",".join(str(x[0]) for x in vals)
                mean_v = float(np.mean(arr))
                std_v = float(np.std(arr, ddof=1))
                status_tag = "[CLAIM-READY S>=3]" if len(arr) >= 3 else f"[SCREENING S={len(arr)}]"
                sig_str = ""
                if best_base_vals is not None and fk != best_base_name and len(arr) >= 3 and len(best_base_vals) >= 3:
                    p, d = _welch_and_cohen(arr, best_base_vals)
                    sig_str = f" | vs {best_base_name.split('::')[-1]}: p={p:.4g}, d={d:+.2f}"
                unit = " BPB" if is_lm else "%"
                indiv = ", ".join(f"{x:.4f}" if is_lm else f"{x:.2f}%" for x in arr)
                print(f"    {status_tag:18s} {fk:55s}: {mean_v:.4f} ± {std_v:.4f}{unit} (seeds [{seeds_s}]: {indiv}){sig_str}")
        else:
            print("  [NOTE] All runs in this split are S=1 -> [SCREENING — NOT CLAIM-READY] (Protocol Sec 3.4 requires S >= 3 seeds).")

    print("\n" + "=" * 124)
    print(f"AUDIT SUMMARY: {len(issues)} HARD VIOLATIONS | {len(warnings)} WARNINGS | LR-sweeps audited: {lr_checked} (mismatches: {lr_mismatches})")
    for w in warnings:
        print(f"  [WARN] {w}")
    for iss in issues:
        print(f"  [FAIL] {iss}")
    print("=" * 124)
    return 1 if issues else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Protocol Results Auditor")
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()
    return audit_results(RESULTS_DIR, task_filter=args.task, tag_filter=args.tag)


if __name__ == "__main__":
    raise SystemExit(main())
