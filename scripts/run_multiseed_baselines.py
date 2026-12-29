"""Standalone Multi-Seed Baseline Runner (`S=3` Statistical Proof & Paired Checkpoints).

Owned by `@architect-a`. Imports `scripts/benchmark_protocol.py` and `src/baselines/`
strictly READ-ONLY without modifying any `@bench-eng` or shared harness files.

Runs `seeds = [137, 2025]` (or custom `--seeds`) for the 4 headline baselines
(`standard_iso_param`, `standard_iso_flop`, `huginn`, `dual_stream`) at each
baseline's exact `seed=42` `id_val`-locked optimal LR read directly from
`results/round1_baselines_<task>_<model>.jsonl`, using fixed canonical `dataset_seed=42`
so every seed shares the exact active split hash (`4588113e`, `ab3e16b6`, `30abd775`)
for `tests/test_final_eureka_audit.py` and `--eval-paired` matched checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.benchmark_protocol import (
    DEFAULT_T_EVAL,
    DEFAULT_T_TRAIN,
    TASK_PROTOCOLS,
    build_baseline_model,
    load_protocol_splits,
    make_protocol_train_config,
)
from src.common import seed_everything
from src.gpu_lock import clear_cuda_cache
from src.trainer import train_and_evaluate

HEADLINE_BASELINES: Tuple[str, ...] = (
    "standard_iso_param",
    "standard_iso_flop",
    "huginn",
    "dual_stream",
)

EXPECTED_ID_TEST_PREFIX: Dict[str, str] = {
    "csp_sudoku": "4588113e",
    "compositional_math_carry": "ab3e16b6",
    "language_modeling": "30abd775",
    "graph_reasoning": "21cb0e0a",
}


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _select_best_sweep_lr(sweep_path: Path, is_lm: bool) -> Optional[float]:
    if not sweep_path.exists():
        return None
    best_lr: Optional[float] = None
    best_key: Optional[Tuple[float, float]] = None
    for line in sweep_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("training", {}).get("diverged", False):
            continue
        lr = float(r["training"]["lr"])
        iv = r["eval"]["id_val"]
        acc = float(iv.get("acc", iv.get("exact_match", 0.0)))
        loss = float(iv.get("loss", float("inf")))
        key = (-loss, -loss) if is_lm else (round(acc, 6), -loss)
        if best_key is None or key > best_key:
            best_key = key
            best_lr = lr
    return best_lr


def resolve_locked_lr(
    task: str,
    model_key: str,
    results_dir: Path,
    ref_tag: str = "round1_baselines",
) -> Tuple[float, str]:
    """Read exact seed=42 id_val-locked LR and id_test hash prefix from disk."""
    ref_path = results_dir / f"{ref_tag}_{task}_{model_key}.jsonl"
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing seed=42 baseline reference JSONL: {ref_path}")
    lines = [ln.strip() for ln in ref_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty reference JSONL: {ref_path}")
    rec = json.loads(lines[-1])
    locked_lr = float(rec["training"]["lr"])
    ref_id_prefix = str(rec.get("dataset_manifest", {}).get("split_hashes", {}).get("id_test", ""))[:8]

    # Cross-check against matching lrsweep log if present
    sweep_path = results_dir / f"{ref_tag}_lrsweep_{task}_{model_key}.jsonl"
    sweep_lr = _select_best_sweep_lr(sweep_path, is_lm=(task == "language_modeling"))
    if sweep_lr is not None and abs(locked_lr - sweep_lr) / max(abs(sweep_lr), 1e-12) > 1e-6:
        raise AssertionError(
            f"LR mismatch for ({task}, {model_key}): ref={locked_lr:.1e} vs sweep best={sweep_lr:.1e}"
        )
    return locked_lr, ref_id_prefix


def _already_completed(jsonl_path: Path, ckpt_path: Path, run_id: str) -> bool:
    if not (jsonl_path.exists() and ckpt_path.exists()):
        return False
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("run_id") == run_id and not d.get("training", {}).get("diverged", True):
            return True
    return False


def _train_with_lock_retry(model, splits, tcfg, max_retries: int = 24) -> Dict[str, Any]:
    """Retry cleanly if cross-process GPULock times out during heavy swarm contention."""
    for attempt in range(max_retries):
        try:
            return train_and_evaluate(model, splits, tcfg)
        except TimeoutError as exc:
            if attempt + 1 >= max_retries:
                raise
            print(
                f"[multiseed_baselines] GPULock timeout (attempt {attempt + 1}/{max_retries}): {exc}. Re-queuing...",
                flush=True,
            )
            time.sleep(5.0)
    raise RuntimeError("Unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Seed Baseline Runner (Fixed seed=42 Split + Checkpoints)")
    parser.add_argument(
        "--tasks",
        type=str,
        default="csp_sudoku,compositional_math_carry,language_modeling",
        help="Comma-separated tasks in execution order",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(HEADLINE_BASELINES),
        help="Comma-separated baseline keys",
    )
    parser.add_argument("--seeds", type=str, default="137,2025", help="Comma-separated training/init seeds")
    parser.add_argument("--dataset-seed", type=int, default=42, help="Fixed canonical dataset split seed")
    parser.add_argument("--tier", type=str, default="3m", choices=["3m", "13m"])
    parser.add_argument("--T-train", type=int, default=DEFAULT_T_TRAIN)
    parser.add_argument("--eval-T", type=str, default=",".join(str(x) for x in DEFAULT_T_EVAL))
    parser.add_argument("--tag", type=str, default="multiseed_baselines")
    parser.add_argument("--ref-tag", type=str, default="round1_baselines")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--lock-owner", type=str, default="architect-a-msbase")
    parser.add_argument("--dry-run", action="store_true", help="Verify split hashes, locked LRs, and models without GPU")
    args = parser.parse_args()

    tasks = _parse_str_list(args.tasks)
    models = _parse_str_list(args.models)
    seeds = _parse_int_list(args.seeds)
    eval_depths = _parse_int_list(args.eval_T)

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pre-verify ALL requested tasks' locked LRs and canonical seed=42 split hashes BEFORE training
    print(f"\n{'='*100}", flush=True)
    print(
        f"  MULTISEED BASELINES PRE-FLIGHT (tasks={tasks}, models={models}, seeds={seeds}, "
        f"dataset_seed={args.dataset_seed}, tag={args.tag})",
        flush=True,
    )
    print(f"{'='*100}", flush=True)

    plan: List[Tuple[str, Any, List[Tuple[str, float]]]] = []
    for task in tasks:
        if task not in TASK_PROTOCOLS:
            raise ValueError(f"Unknown task '{task}'")
        splits = load_protocol_splits(task, seed=args.dataset_seed)
        got_id_prefix = str(splits.manifest["split_hashes"]["id_test"])[:8]
        exp_prefix = EXPECTED_ID_TEST_PREFIX.get(task)
        if exp_prefix is not None and got_id_prefix != exp_prefix:
            raise AssertionError(
                f"Split hash mismatch for {task}: got id_test={got_id_prefix}, expected={exp_prefix}!"
            )

        task_models: List[Tuple[str, float]] = []
        print(f"\nTask: {task:26s} | id_test_hash={got_id_prefix} [VERIFIED] | train_n={len(splits.train)}", flush=True)
        for mkey in models:
            locked_lr, ref_prefix = resolve_locked_lr(task, mkey, results_dir, ref_tag=args.ref_tag)
            if ref_prefix and ref_prefix != got_id_prefix:
                raise AssertionError(
                    f"Reference JSONL hash mismatch for ({task}, {mkey}): ref={ref_prefix} vs live={got_id_prefix}"
                )
            model_chk, meta_chk = build_baseline_model(mkey, splits.task_spec, tier=args.tier, T_train=args.T_train)
            print(
                f"  [OK] {mkey:20s} locked_lr={locked_lr:.0e} non_emb={meta_chk['non_embed_params']:9,d} "
                f"({meta_chk['rel_diff_vs_ref']:+6.2%}) var_steps={model_chk.supports_variable_steps}",
                flush=True,
            )
            del model_chk
            task_models.append((mkey, locked_lr))
        plan.append((task, splits, task_models))

    if args.dry_run:
        print("\nDRY-RUN PRE-FLIGHT 100% PASSED!", flush=True)
        return

    # Execute queued training runs
    completed_summary: List[Dict[str, Any]] = []
    for task, splits, task_models in plan:
        is_lm = splits.task_spec.primary_metric == "bpb"
        for mkey, locked_lr in task_models:
            for seed in seeds:
                tcfg = make_protocol_train_config(
                    task_name=task,
                    model_name=mkey,
                    seed=seed,
                    lr=locked_lr,
                    eval_depths=eval_depths,
                    T_train=args.T_train,
                    tag=args.tag,
                    results_dir=str(results_dir),
                    lock_owner=args.lock_owner,
                    verbose=True,
                )
                jsonl_path = results_dir / tcfg.jsonl_name
                ckpt_path = ckpt_dir / f"{args.tag}_{task}_{mkey}_lr{locked_lr:.0e}_s{seed}.pt"

                if _already_completed(jsonl_path, ckpt_path, tcfg.run_id):
                    print(f"[SKIP] Already completed: {tcfg.run_id} ({ckpt_path.name})", flush=True)
                    continue

                print(f"\n>>> STARTING {tcfg.run_id} (dataset_seed={args.dataset_seed}) <<<", flush=True)
                seed_everything(seed)
                model, meta = build_baseline_model(mkey, splits.task_spec, tier=args.tier, T_train=args.T_train)
                rec = _train_with_lock_retry(model, splits, tcfg)
                clear_cuda_cache()

                if not rec["training"]["diverged"]:
                    torch.save(
                        {
                            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "model_config": rec["model"]["config"],
                            "model_key": mkey,
                            "tier": args.tier,
                            "num_layers": getattr(model, "num_layers", None),
                            "meta": meta,
                            "chosen_lr": locked_lr,
                            "seed": seed,
                            "dataset_seed": args.dataset_seed,
                            "task": task,
                        },
                        ckpt_path,
                    )
                    print(f"  [CKPT SAVED] {ckpt_path.name}", flush=True)
                else:
                    print(f"  [WARN] Run diverged: {tcfg.run_id} (checkpoint not saved)", flush=True)

                id_t = rec["eval"]["id_test"]
                ood = rec["eval"]["ood_by_T"]
                if is_lm:
                    t_key = "8" if "8" in ood else "1"
                    ood_m = ood.get(t_key, {})
                    print(
                        f"  [DONE {tcfg.run_id}] ID PPL={id_t['ppl']:.3f} BPB={id_t.get('bpb', float('nan')):.4f} | "
                        f"OOD@T{t_key} PPL={ood_m.get('ppl', float('nan')):.3f} BPB={ood_m.get('bpb', float('nan')):.4f} | "
                        f"VRAM={rec['training']['peak_vram_mb']:.1f}/{rec['training']['peak_reserved_vram_mb']:.0f}MB | "
                        f"wall={rec['training']['wall_clock_sec']:.1f}s",
                        flush=True,
                    )
                else:
                    best_t = max(ood, key=lambda k: ood[k].get("acc", -1.0)) if ood else "1"
                    best_acc = ood.get(best_t, {}).get("acc", 0.0) * 100.0
                    t64_acc = ood.get("64", ood.get("1", {})).get("acc", 0.0) * 100.0
                    print(
                        f"  [DONE {tcfg.run_id}] ID Acc={id_t['acc']*100:.2f}% | "
                        f"Best OOD={best_acc:.2f}%@T{best_t} | T64={t64_acc:.2f}% | "
                        f"VRAM={rec['training']['peak_vram_mb']:.1f}/{rec['training']['peak_reserved_vram_mb']:.0f}MB | "
                        f"wall={rec['training']['wall_clock_sec']:.1f}s",
                        flush=True,
                    )
                completed_summary.append({"run_id": tcfg.run_id, "ckpt": str(ckpt_path)})
                del model
                clear_cuda_cache()

    print(f"\nFinished multiseed_baselines batch ({len(completed_summary)} new runs completed).", flush=True)


if __name__ == "__main__":
    main()
