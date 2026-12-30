#!/usr/bin/env python3
"""Summarize isolated BabyLM v2 zero-shot or full evaluation results & project Top-3 standing."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Dict, Optional, Tuple

GLUE_METRICS: Dict[str, str] = {
    "boolq": "accuracy",
    "mnli": "accuracy",
    "mrpc": "f1",
    "multirc": "accuracy",
    "qqp": "f1",
    "rte": "accuracy",
    "wsc": "accuracy",
}

LIVE_BENCHMARKS = [
    ("#1 LX-Bind-RGVG-58M (rewrites)", 54.99, 52.78, 68.21, 2.60),
    ("#2 Dense 58M (pure official)", 53.68, 51.18, 68.63, 0.00),
    ("#3 BabySteps (pure official)", 53.59, 50.78, 70.44, 7.67),
    ("#4 Qiushi-Frontier", 53.15, 50.50, 69.05, 8.20),
    ("#13 RecGPT-10M", 52.40, 50.03, 66.64, 6.92),
    ("Run #1 HyperDelta v2.3 (52.6M)", None, 49.88, None, 0.28),
]


def parse_avg(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("### AVERAGE") and i + 1 < len(lines):
            try:
                return float(lines[i + 1].strip())
            except ValueError:
                return None
    return None


def parse_ft(path: Path, metric: str) -> Optional[float]:
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        k, _, v = line.partition(":")
        if k.strip() == metric:
            try:
                val = float(v.strip())
                return val * 100.0 if val <= 1.0 else val
            except ValueError:
                return None
    return None


def parse_reading(path: Path) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not path.exists():
        return None, None, None
    rt = None
    spr = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"(-?\d+(?:\.\d+)?)", line)
        if not m:
            continue
        low = line.lower()
        if "eye tracking" in low:
            rt = float(m.group(1))
        elif "self-paced reading" in low:
            spr = float(m.group(1))
    avg = round((rt + spr) / 2.0, 2) if (rt is not None and spr is not None) else None
    return avg, rt, spr


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize isolated BabyLM v2 eval outputs")
    ap.add_argument("--raw-dir", type=Path, required=True, help="Isolated raw results dir (<eval_results>/<tag>/raw)")
    ap.add_argument("--model-stem", type=str, required=True, help="Path(hf_export_dir).stem")
    ap.add_argument("--run-tag", type=str, required=True)
    ap.add_argument("--eval-t", type=str, default="default")
    ap.add_argument("--mode", type=str, choices=("zeroshot", "full"), default="zeroshot")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    root = args.raw_dir / args.model_stem / "main"
    zs = root / "zero_shot" / "causal"
    ft = root / "finetune"

    blimp = parse_avg(zs / "blimp" / "blimp_filtered" / "best_temperature_report.txt")
    blimp_supp = parse_avg(zs / "blimp" / "supplement_filtered" / "best_temperature_report.txt")
    ewok = parse_avg(zs / "ewok" / "ewok_filtered" / "best_temperature_report.txt")
    et = parse_avg(zs / "entity_tracking" / "entity_tracking" / "best_temperature_report.txt")
    comps = parse_avg(zs / "comps" / "comps" / "best_temperature_report.txt")
    gp_par = parse_avg(zs / "global_piqa_parallel" / "global_piqa_parallel" / "best_temperature_report.txt")
    gp_non = parse_avg(zs / "global_piqa_nonparallel" / "global_piqa_nonparallel" / "best_temperature_report.txt")
    gpiqa = round((gp_par + gp_non) / 2.0, 2) if (gp_par is not None and gp_non is not None) else None

    reading_avg, reading_rt, reading_spr = parse_reading(zs / "reading" / "report.txt")

    zs_dict = {
        "blimp": round(blimp, 2) if blimp is not None else None,
        "blimp_supplement": round(blimp_supp, 2) if blimp_supp is not None else None,
        "ewok": round(ewok, 2) if ewok is not None else None,
        "entity_tracking": round(et, 2) if et is not None else None,
        "comps": round(comps, 2) if comps is not None else None,
        "global_piqa": gpiqa,
    }
    zs_vals = [v for v in zs_dict.values() if v is not None]
    zs6_mean = round(sum(zs_vals) / 6.0, 2) if len(zs_vals) == 6 else None

    glue_sub = {t: (round(v, 2) if (v := parse_ft(ft / t / "results.txt", m)) is not None else None) for t, m in GLUE_METRICS.items()}
    glue_vals = [v for v in glue_sub.values() if v is not None]
    glue_avg = round(sum(glue_vals) / 7.0, 2) if len(glue_vals) == 7 else None

    nlp_avg = round((sum(zs_vals) + glue_avg) / 7.0, 2) if (len(zs_vals) == 6 and glue_avg is not None) else None

    projections = {}
    if zs6_mean is not None:
        for assumed_glue in (66.0, 68.0, 69.0, 70.0):
            projections[f"glue_{assumed_glue:.0f}"] = round((sum(zs_vals) + assumed_glue) / 7.0, 2)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "run_tag": args.run_tag,
        "model_stem": args.model_stem,
        "eval_T": args.eval_t,
        "mode": args.mode,
        "zeroshot_done": len(zs_vals),
        "zeroshot_6_mean": zs6_mean,
        "glue_done": len(glue_vals),
        "glue_avg": glue_avg,
        "nlp_average": nlp_avg,
        "projected_nlp_average": projections,
        "tasks": {**zs_dict, "glue": glue_avg},
        "global_piqa_subtasks": {"parallel": gp_par, "nonparallel": gp_non},
        "glue_subtasks": glue_sub,
        "reading": {"average": reading_avg, "eye_tracking": reading_rt, "spr": reading_spr},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _f(v: Optional[float]) -> str:
        return f"{v:6.2f}" if v is not None else "   N/A"

    print("\n======================================================================")
    print(f"BABYLM 2026 STRICT-SMALL ISOLATED V2 EVAL SUMMARY [{args.run_tag}] (T={args.eval_t})")
    print("======================================================================")
    print(f"  BLiMP            : {_f(zs_dict['blimp'])}  (Run #1: 74.50 | #2 Dense: 71.83 | #1 LX-Bind: 73.36)")
    print(f"  BLiMP Supplement : {_f(zs_dict['blimp_supplement'])}  (Run #1: 61.43 | #2 Dense: 65.10 | #1 LX-Bind: 64.49)")
    print(f"  EWoK             : {_f(zs_dict['ewok'])}  (Run #1: 54.17 | #2 Dense: 52.15 | #1 LX-Bind: 52.92)")
    print(f"  Entity Tracking  : {_f(zs_dict['entity_tracking'])}  (Run #1: 19.14 | #2 Dense: 23.99 | #1 LX-Bind: 28.22)")
    print(f"  COMPS            : {_f(zs_dict['comps'])}  (Run #1: 52.88 | #2 Dense: 53.94 | #1 LX-Bind: 56.22)")
    print(f"  GlobalPIQA       : {_f(zs_dict['global_piqa'])}  (par={_f(gp_par).strip()}, nonpar={_f(gp_non).strip()} | Run #1: 37.15 | #2: 40.09)")
    print("  --------------------------------------------------------------------")
    print(f"  6-Task ZS Mean   : {_f(zs6_mean)}  (Run #1: 49.88 | #3: 50.78 | #2: 51.18 | #1: 52.78)")
    print(f"  Reading          : {_f(reading_avg)}  (EyeTrack={_f(reading_rt).strip()}, SPR={_f(reading_spr).strip()} | Run #1: 0.28 | #3: 7.67)")
    if glue_vals:
        sub_str = " | ".join(f"{k.upper()}={v:.2f}" for k, v in glue_sub.items() if v is not None)
        print(f"  (Super)GLUE ({len(glue_vals)}/7): {_f(glue_avg)}  [{sub_str}]")
    if nlp_avg is not None:
        print("  ====================================================================")
        print(f"  OFFICIAL 7-TASK NLP AVERAGE: {nlp_avg:.2f}")
        print(f"    vs #3 BabySteps (53.59): {nlp_avg - 53.59:+.2f}")
        print(f"    vs #2 Dense 58M (53.68): {nlp_avg - 53.68:+.2f}")
        print(f"    vs #1 LX-Bind   (54.99): {nlp_avg - 54.99:+.2f}")
    elif projections:
        proj_str = " | ".join(f"if GLUE={k.split('_')[1]}->{v:.2f}" for k, v in projections.items())
        print(f"  Projected NLP Avg: {proj_str}")
    print(f"  Saved summary JSON -> {args.out_json}")
    print("======================================================================\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
