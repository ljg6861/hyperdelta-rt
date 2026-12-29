"""Standardized Round 1 Baseline Scoreboard Runner (`docs/EVAL_PROTOCOL.md`).

Supports all 4 baseline families across all 5 benchmark domains under identical
parameter/FLOP/LR-sweep/seed protocols:
- `standard_iso_param`  (L=4,  ~3.214M non-embed)
- `standard_iso_flop`   (L=10, ~8.034M non-embed, matched FLOP tier at T=8)
- `standard_cot`        (L=4,  Explicit CoT on `compositional_math` & `compositional_math_carry`)
- `looped_fixed`        (2-block weight-tied + sinusoidal step emb, ~3.215M non-embed)
- `looped_act`          (2-block weight-tied + causal token-wise ACT, ~3.215M non-embed)
- `huginn`              (1P+2R+1C + concat adapter + rand depth + T-BPTT, ~3.249M non-embed)
- `dual_stream`         (HRM/TRM nested z_L/z_H + deep supervision, ~3.215M non-embed)

Examples:
    # Verify exact parameter & FLOP parity without training:
    python scripts/run_baselines.py --task s5_group --model all --dry-run

    # Run 3-point LR sweep on id_val then full multi-seed evaluation:
    python scripts/run_baselines.py --task s5_group --model huginn --lr-sweep --seeds 42,137,2025
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from scripts.benchmark_protocol import (
    BASELINE_KEYS,
    DEFAULT_T_EVAL,
    DEFAULT_T_TRAIN,
    LR_GRID,
    TASK_PROTOCOLS,
    build_baseline_model,
    evaluate_cot_autoregressive,
    load_protocol_splits,
    make_protocol_train_config,
)
from src.baselines.standard_transformer import StandardTransformer
from src.common import seed_everything
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.metrics import estimate_flops
from src.trainer import _val_selection_score, train_and_evaluate


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def run_dry_check(tasks: Sequence[str], models: Sequence[str], tier: str, T_train: int) -> None:
    """Print exact parameter parity and T=8 FLOPs table without running training."""
    print(f"\n{'='*96}")
    print(f"  DRY-RUN PARITY CHECK (tier={tier}, T_train={T_train})")
    print(f"{'='*96}")
    for task in tasks:
        proto = TASK_PROTOCOLS[task]
        # Build lightweight spec via minimal sample count for instant dry-run
        small_ov = {}
        if proto["builder"] == "s5_group":
            small_ov = {"n_train": 64, "n_val": 16, "n_test": 16, "n_ood": 16}
        elif proto["builder"] == "graph_reasoning":
            small_ov = {"n_train": 32, "n_val": 16, "n_test": 16, "n_ood": 16, "use_cache": False}
        elif proto["builder"] == "csp_sudoku":
            small_ov = {"grid_size": 6, "n_train": 16, "n_val": 8, "n_test": 8, "n_ood_hard": 8, "use_cache": False}
        elif proto["builder"] == "compositional_math":
            small_ov = {"n_train": 64, "n_val": 16, "n_test": 16, "n_ood": 16}
        elif proto["builder"] == "language_modeling":
            small_ov = {"max_train_chunks": 32, "max_val_chunks": 8, "max_test_chunks": 8, "max_ood_chunks": 8}

        print(f"\nTask: {task}")
        for mkey in models:
            if mkey == "standard_cot" and not proto.get("supports_cot", False):
                print(f"  [SKIP] {mkey:20s} (task '{task}' does not use Explicit-CoT)")
                continue
            fmt_ov = "cot" if mkey == "standard_cot" else None
            splits = load_protocol_splits(task, seed=42, format_override=fmt_ov, dataset_overrides=small_ov)
            model, meta = build_baseline_model(mkey, splits.task_spec, tier=tier, T_train=T_train)
            rep_len = min(256, max(16, int(np.mean([len(r.input_ids) for r in splits.train.records[:32]]))))
            fl = estimate_flops(
                model,
                batch_size=1,
                seq_len=rep_len,
                num_steps=T_train if model.supports_variable_steps else None,
                device=torch.device("cpu"),
            )
            tag_iso = "ISO-PARAM" if meta["is_iso_param"] else "ISO-FLOP "
            print(
                f"  [OK]   {mkey:20s} [{tag_iso}] total={meta['total_params']:9,d} "
                f"non_emb={meta['non_embed_params']:9,d} ({meta['rel_diff_vs_ref']:+6.2%}) "
                f"L={rep_len:3d} fwd={fl['forward_flops_per_example']/1e6:8.2f} MFLOPs"
            )


def _train_with_lock_retry(model, splits, tcfg, max_retries: int = 24) -> Dict[str, Any]:
    """Retry cleanly if cross-process GPULock times out during heavy multi-agent contention."""
    for attempt in range(max_retries):
        try:
            return train_and_evaluate(model, splits, tcfg)
        except TimeoutError as exc:
            if attempt + 1 >= max_retries:
                raise
            print(
                f"[run_baselines] GPU lock wait timed out (attempt {attempt + 1}/{max_retries}): {exc}. Re-queuing...",
                flush=True,
            )
            time.sleep(2.0)
    raise RuntimeError("Unreachable")


def run_task_model(
    task: str,
    model_key: str,
    tier: str,
    seeds: Sequence[int],
    lr_sweep: bool,
    lr_grid: Sequence[float],
    fixed_lr: float,
    steps_override: int | None,
    sweep_steps: int | None,
    T_train: int,
    eval_depths: Sequence[int],
    tag: str,
    results_dir: str,
    cot_eval_examples: int = 200,
    dataset_seed: int | None = None,
    save_ckpt: bool = False,
) -> Dict[str, Any]:
    """Run optional LR sweep (strictly on id_val) followed by seeded training + OOD evaluation."""
    proto = TASK_PROTOCOLS[task]
    if model_key == "standard_cot" and not proto.get("supports_cot", False):
        return {"skipped": True, "reason": f"{task} does not support CoT"}

    fmt_ov = "cot" if model_key == "standard_cot" else None
    chosen_lr = float(fixed_lr)
    sweep_results: List[Dict[str, Any]] = []

    # 1. Protocol Sec 3.3 Learning Rate Sweep (strictly on id_val, seed=seeds[0])
    if lr_sweep:
        sweep_seed = int(seeds[0])
        ds_seed_sw = sweep_seed if dataset_seed is None else int(dataset_seed)
        splits_sw = load_protocol_splits(task, seed=ds_seed_sw, format_override=fmt_ov)
        best_score = -1e18
        sw_steps = sweep_steps if sweep_steps is not None else (steps_override or min(600, int(proto["max_steps"])))
        for cand_lr in lr_grid:
            seed_everything(sweep_seed)
            model_sw, _ = build_baseline_model(model_key, splits_sw.task_spec, tier=tier, T_train=T_train)
            tcfg = make_protocol_train_config(
                task_name=task,
                model_name=model_key,
                seed=sweep_seed,
                lr=cand_lr,
                steps_override=sw_steps,
                eval_depths=(T_train,),
                T_train=T_train,
                tag=f"{tag}_lrsweep",
                results_dir=results_dir,
                lock_owner="bench-eng-sweep",
                verbose=True,
            )
            rec = _train_with_lock_retry(model_sw, splits_sw, tcfg)
            val_m = rec["eval"]["id_val"]
            sc = _val_selection_score(val_m, splits_sw.task_spec.primary_metric)
            sweep_results.append({"lr": cand_lr, "id_val": val_m, "score": sc, "diverged": rec["training"]["diverged"]})
            if not rec["training"]["diverged"] and sc > best_score:
                best_score = sc
                chosen_lr = float(cand_lr)
        print(f"[{task} | {model_key}] LR sweep selected lr={chosen_lr:.1e} (strictly on id_val)")

    # 2. Full Seeded Runs at locked `chosen_lr`
    run_records: List[Dict[str, Any]] = []
    ckpt_dir = (Path(results_dir) if Path(results_dir).is_absolute() else PROJECT_ROOT / results_dir) / "checkpoints"
    if save_ckpt:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        seed = int(seed)
        ds_seed = seed if dataset_seed is None else int(dataset_seed)
        splits = load_protocol_splits(task, seed=ds_seed, format_override=fmt_ov)
        id_prefix = str(splits.manifest.get("split_hashes", {}).get("id_test", ""))[:8]
        print(
            f"[{task} | {model_key}] seed={seed} dataset_seed={ds_seed} id_test_hash={id_prefix} lr={chosen_lr:.0e}",
            flush=True,
        )
        seed_everything(seed)
        model, meta = build_baseline_model(model_key, splits.task_spec, tier=tier, T_train=T_train)
        tcfg = make_protocol_train_config(
            task_name=task,
            model_name=model_key,
            seed=seed,
            lr=chosen_lr,
            steps_override=steps_override,
            eval_depths=eval_depths,
            T_train=T_train,
            tag=tag,
            results_dir=results_dir,
            lock_owner="bench-eng-baseline",
            verbose=True,
        )
        rec = _train_with_lock_retry(model, splits, tcfg)
        rec["baseline_meta"] = meta

        if save_ckpt and not rec["training"]["diverged"]:
            ckpt_path = ckpt_dir / f"{tag}_{task}_{model_key}_lr{chosen_lr:.0e}_s{seed}.pt"
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "model_config": rec["model"]["config"],
                    "model_key": model_key,
                    "tier": tier,
                    "num_layers": getattr(model, "num_layers", None),
                    "meta": meta,
                    "chosen_lr": chosen_lr,
                    "seed": seed,
                    "dataset_seed": ds_seed,
                    "split_hashes": splits.manifest["split_hashes"],
                    "task": task,
                },
                ckpt_path,
            )
            print(f"  [CKPT SAVED] {ckpt_path.name}", flush=True)

        # Autoregressive Explicit-CoT evaluation (exact final answer + decode FLOPs & latency)
        if model_key == "standard_cot" and isinstance(model, StandardTransformer):
            subtask = str(proto["dataset_kwargs"].get("subtask", proto["builder"]))
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cot_max_new = 256 if subtask == "s5_group" else 128
            for attempt in range(8):
                try:
                    with gpu_lock(owner="bench-eng-cot-eval"):
                        model = model.to(dev)
                        cot_id = evaluate_cot_autoregressive(
                            model, splits.id_test, subtask, dev, max_examples=cot_eval_examples, max_new_tokens=cot_max_new
                        )
                        cot_ood = {
                            k: evaluate_cot_autoregressive(
                                model, ds, subtask, dev, max_examples=cot_eval_examples, max_new_tokens=cot_max_new
                            )
                            for k, ds in splits.ood_tests.items()
                        }
                        clear_cuda_cache()
                    break
                except TimeoutError as exc:
                    if attempt + 1 >= 8:
                        raise
                    print(f"[run_baselines] CoT eval GPU lock timed out ({attempt + 1}/8): {exc}. Re-queuing...", flush=True)
                    time.sleep(2.0)
            rec["eval"]["cot_autoregressive"] = {"id_test": cot_id, "ood_tests": cot_ood}
            # Append updated record with CoT decode metrics
            cot_path = Path(rec["jsonl_path"]).with_name(f"{tag}_{task}_{model_key}_cot_eval.jsonl")
            with open(cot_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        run_records.append(rec)

    return {
        "task": task,
        "model": model_key,
        "tier": tier,
        "chosen_lr": chosen_lr,
        "lr_sweep": sweep_results,
        "seeds": list(seeds),
        "records": run_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardized Round 1 Baseline Scoreboard Runner")
    parser.add_argument(
        "--task",
        type=str,
        default="s5_group",
        help=f"Task name or 'all'. Available: {list(TASK_PROTOCOLS)}",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        help=f"Baseline key or 'all'. Available: {list(BASELINE_KEYS)}",
    )
    parser.add_argument("--tier", type=str, default="3m", choices=["3m", "13m"])
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate when --lr-sweep is off")
    parser.add_argument("--lr-sweep", action="store_true", help="Run 3-point LR sweep on id_val first")
    parser.add_argument("--lr-grid", type=str, default=",".join(str(x) for x in LR_GRID))
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated random seeds")
    parser.add_argument("--dataset-seed", type=int, default=None, help="Fixed canonical dataset split seed (defaults to train seed)")
    parser.add_argument("--save-ckpt", action="store_true", help="Save trained checkpoints to results/checkpoints/")
    parser.add_argument("--steps", type=int, default=None, help="Override training max_steps")
    parser.add_argument("--sweep-steps", type=int, default=None, help="Steps per candidate during --lr-sweep")
    parser.add_argument("--T-train", type=int, default=DEFAULT_T_TRAIN)
    parser.add_argument("--eval-T", type=str, default=",".join(str(x) for x in DEFAULT_T_EVAL))
    parser.add_argument("--tag", type=str, default="round1_baselines")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--cot-eval-examples", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true", help="Verify param/FLOP parity without training")
    args = parser.parse_args()

    tasks = list(TASK_PROTOCOLS.keys()) if args.task == "all" else [t.strip() for t in args.task.split(",")]
    models = list(BASELINE_KEYS) if args.model == "all" else [m.strip() for m in args.model.split(",")]
    seeds = _parse_int_list(args.seeds)
    eval_depths = _parse_int_list(args.eval_T)
    lr_grid = _parse_float_list(args.lr_grid)

    if args.dry_run:
        run_dry_check(tasks, models, tier=args.tier, T_train=args.T_train)
        return

    all_summaries: List[Dict[str, Any]] = []
    for task in tasks:
        for mkey in models:
            res = run_task_model(
                task=task,
                model_key=mkey,
                tier=args.tier,
                seeds=seeds,
                lr_sweep=args.lr_sweep,
                lr_grid=lr_grid,
                fixed_lr=args.lr,
                steps_override=args.steps,
                sweep_steps=args.sweep_steps,
                T_train=args.T_train,
                eval_depths=eval_depths,
                tag=args.tag,
                results_dir=args.results_dir,
                cot_eval_examples=args.cot_eval_examples,
                dataset_seed=args.dataset_seed,
                save_ckpt=args.save_ckpt,
            )
            all_summaries.append(res)

    print(f"\nCompleted {len(all_summaries)} baseline task/model entries under tag='{args.tag}'.")


if __name__ == "__main__":
    main()
