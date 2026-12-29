"""Standardized Round 1/2/3 Experiment Runner for Track C: DeltaWorkspace-RT (`src/models/delta_workspace_rt.py`).

Strictly conforms to `scripts/benchmark_protocol.py` and `docs/EVAL_PROTOCOL.md`:
- Imports `load_protocol_splits`, `make_protocol_train_config`, `assert_iso_param`,
  `LR_GRID=(3e-4, 1e-3, 3e-3)`, `DEFAULT_T_EVAL=(1, 2, 4, 8, 16, 32, 64)`, `TIER_SPECS`.
- Keeps `TrainConfig.T_train=None` (with `model.config.num_steps=T_train` and
  `randomize_depth=True`) during training for exact randomized-horizon parity with Huginn / Tracks A & B.
- Sets consistent causal workspace block granularity: `ws_block_size=8` on short causal tasks
  (`s5_group`, `compositional_math`) and `ws_block_size=32` on `language_modeling` (bidirectional tasks
  use the full surprise-routed global workspace).
- Logs Protocol Sec 5 JSONL records to `results/round1_track_c_*.jsonl` (via `--tag`).
- Supports full `delta_workspace_rt` plus all 5 iso-parameter leave-one-out ablations
  (`positive_beta_only`, `no_workspace`, `no_surprise_routing`, `no_delta_scan`, `no_qk_norm`).

Examples:
    # Dry-run parity check across all 6 tasks (CPU-only, zero GPU):
    python scripts/run_track_c.py --task all --dry-run

    # Dry-run all 5 leave-one-out ablations:
    python scripts/run_track_c.py --task s5_group --variant all_ablations --dry-run

    # Round 1 screening run (3-point LR sweep on id_val -> full protocol run):
    python scripts/run_track_c.py --task s5_group --lr-sweep --sweep-steps 600 --seeds 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from scripts.benchmark_protocol import (
    DEFAULT_T_EVAL,
    DEFAULT_T_TRAIN,
    LR_GRID,
    TASK_PROTOCOLS,
    TIER_SPECS,
    assert_iso_param,
    load_protocol_splits,
    make_protocol_train_config,
)
from src.common import ModelConfig, TaskSpec, seed_everything
from src.metrics import estimate_flops
from src.models.delta_workspace_rt import DeltaWorkspaceRT
from src.trainer import _val_selection_score, train_and_evaluate

VARIANT_EXTRAS: Dict[str, Dict[str, Any]] = {
    "delta_workspace_rt": {},
    "delta_product_h2": {"n_householder": 2},
    "positive_beta_only": {"beta_max": 1.0},
    "no_workspace": {"use_workspace": False},
    "no_surprise_routing": {"use_surprise_routing": False},
    "no_delta_scan": {"use_delta_scan": False},
    "no_qk_norm": {"use_qk_norm": False},
    "no_bidir_local": {"use_bidir_local_attn": False},
}

# Short causal reasoning tasks use ws_block_size=8 for consistent Train->OOD block granularity;
# long causal LM uses ws_block_size=32 (bidirectional tasks do not use block-prefix folding).
SHORT_CAUSAL_TASKS = frozenset({"s5_group", "compositional_math", "compositional_math_carry"})


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def resolve_ws_block_size(task_name: str, override: Optional[int] = None) -> int:
    if override is not None:
        return int(override)
    if task_name in SHORT_CAUSAL_TASKS:
        return 8
    return 32


def build_track_c_model(
    task_name: str,
    task_spec: TaskSpec,
    tier: str = "3m",
    T_train: int = DEFAULT_T_TRAIN,
    variant: str = "delta_workspace_rt",
    dropout: float = 0.0,
    randomize_depth: bool = True,
    ws_block_size_override: Optional[int] = None,
    adaptive_halt_tau: Optional[float] = None,
    extra_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[DeltaWorkspaceRT, Dict[str, Any]]:
    """Instantiate an iso-parameter DeltaWorkspace-RT model (or ablation) for `task_spec`."""
    if tier not in TIER_SPECS:
        raise ValueError(f"Unknown tier '{tier}'. Available: {list(TIER_SPECS)}")
    if variant not in VARIANT_EXTRAS:
        raise ValueError(f"Unknown variant '{variant}'. Available: {list(VARIANT_EXTRAS)}")

    t = TIER_SPECS[tier]
    ws_blk = resolve_ws_block_size(task_name, ws_block_size_override)

    extra: Dict[str, Any] = dict(VARIANT_EXTRAS[variant])
    extra["randomize_depth"] = bool(randomize_depth)
    extra["ws_block_size"] = int(ws_blk)
    extra["chunk_size"] = 64
    extra["compensate_ablation_params"] = True
    if adaptive_halt_tau is not None:
        extra["adaptive_halt_tau"] = float(adaptive_halt_tau)
    if extra_overrides:
        extra.update(extra_overrides)

    cfg = ModelConfig(
        vocab_size=task_spec.vocab_size,
        d_model=t["d_model"],
        n_heads=t["n_heads"],
        d_ff=t["d_ff"],
        max_seq_len=max(256, task_spec.max_seq_len),
        dropout=dropout,
        is_causal=task_spec.is_causal,
        tie_embeddings=True,
        pad_token_id=task_spec.pad_token_id,
        num_steps=int(T_train),
        extra=extra,
    )
    model = DeltaWorkspaceRT(cfg)
    pinfo = assert_iso_param(model, tier=tier, tol=0.03)
    meta = {
        "model_key": variant,
        "tier": tier,
        "is_iso_param": True,
        "m_slots": model.m_slots,
        "d_w": model.d_w,
        "core_d_ff": model.core_d_ff,
        "chunk_size": model.chunk_size,
        "ws_block_size": model.ws_block_size,
        "n_householder": model.n_householder,
        "surprise_loss_weight": model.surprise_loss_weight,
        "beta_max": model.beta_max,
        "randomize_depth": model.randomize_depth,
        "total_params": pinfo["total_params"],
        "non_embed_params": pinfo["non_embed_params"],
        "rel_diff_vs_ref": pinfo["rel_diff_vs_ref"],
    }
    return model, meta


def make_track_c_train_config(
    task_name: str,
    variant: str,
    seed: int,
    lr: float,
    steps_override: Optional[int],
    eval_depths: Sequence[int],
    T_train: int,
    randomize_depth: bool,
    tag: str,
    results_dir: str,
    lock_owner: str,
    verbose: bool = True,
):
    """Build TrainConfig via benchmark_protocol with `T_train=None` when randomized depth is on."""
    tcfg = make_protocol_train_config(
        task_name=task_name,
        model_name=variant,
        seed=seed,
        lr=lr,
        steps_override=steps_override,
        eval_depths=eval_depths,
        T_train=T_train,
        tag=tag,
        results_dir=results_dir,
        lock_owner=lock_owner,
        verbose=verbose,
    )
    # Keep T_train=None so DeltaWorkspaceRT samples randomized LogNormal-Poisson horizon centered at
    # model.config.num_steps=T_train (matching Huginn / Track A / Track B parity!), while id_val/id_test eval at T_train.
    if randomize_depth:
        tcfg.T_train = None
    return tcfg


def run_dry_check(
    tasks: Sequence[str],
    variants: Sequence[str],
    tier: str,
    T_train: int,
    randomize_depth: bool,
    ws_block_size_override: Optional[int],
) -> None:
    """Verify iso-param compliance, TrainConfig parity, ws_block_size, and T=8 FLOPs on CPU."""
    print(f"\n{'='*106}")
    print(
        f"  TRACK C (DeltaWorkspace-RT) DRY-RUN PARITY CHECK "
        f"(tier={tier}, T_train={T_train}, rand_depth={randomize_depth})"
    )
    print(f"{'='*106}")
    for task in tasks:
        proto = TASK_PROTOCOLS[task]
        small_ov: Dict[str, Any] = {}
        if proto["builder"] == "s5_group":
            small_ov = {"n_train": 64, "n_val": 16, "n_test": 16, "n_ood": 16}
        elif proto["builder"] == "graph_reasoning":
            small_ov = {"n_train": 32, "n_val": 16, "n_test": 16, "n_ood": 16}
        elif proto["builder"] == "csp_sudoku":
            small_ov = {
                "grid_size": 6,
                "n_train": 16,
                "n_val": 8,
                "n_test": 8,
                "n_ood_hard": 8,
                "use_cache": False,
            }
        elif proto["builder"] == "compositional_math":
            small_ov = {"n_train": 64, "n_val": 16, "n_test": 16, "n_ood": 16}
        elif proto["builder"] == "language_modeling":
            small_ov = {
                "max_train_chunks": 32,
                "max_val_chunks": 8,
                "max_test_chunks": 8,
                "max_ood_chunks": 8,
            }

        splits = load_protocol_splits(task, seed=42, dataset_overrides=small_ov)
        rep_len = min(256, max(16, int(np.mean([len(r.input_ids) for r in splits.train.records[:32]]))))
        print(
            f"\nTask: {task:25s} (causal={splits.task_spec.is_causal}, V={splits.task_spec.vocab_size}, "
            f"max_L={splits.task_spec.max_seq_len}, rep_L={rep_len})"
        )
        for var in variants:
            model, meta = build_track_c_model(
                task_name=task,
                task_spec=splits.task_spec,
                tier=tier,
                T_train=T_train,
                variant=var,
                randomize_depth=randomize_depth,
                ws_block_size_override=ws_block_size_override,
            )
            tcfg = make_track_c_train_config(
                task_name=task,
                variant=var,
                seed=42,
                lr=1e-3,
                steps_override=None,
                eval_depths=DEFAULT_T_EVAL,
                T_train=T_train,
                randomize_depth=randomize_depth,
                tag="round1_track_c",
                results_dir="results",
                lock_owner="architect-c-dry",
                verbose=False,
            )
            assert (tcfg.T_train is None) == randomize_depth, "TrainConfig.T_train parity mismatch!"
            fl = estimate_flops(
                model,
                batch_size=1,
                seq_len=rep_len,
                num_steps=T_train,
                device=torch.device("cpu"),
            )
            print(
                f"  [OK] {var:20s} total={meta['total_params']:9,d} "
                f"non_emb={meta['non_embed_params']:9,d} ({meta['rel_diff_vs_ref']:+6.2%}) "
                f"ws_blk={meta['ws_block_size']:2d} d_w={meta['d_w']:3d} "
                f"fwd@T{T_train}={fl['forward_flops_per_example']/1e6:8.2f} MFLOPs "
                f"T_cfg={tcfg.T_train} jsonl={tcfg.jsonl_name}"
            )
    print("\nALL TRACK C DRY-RUN PARITY CHECKS PASSED!")


def run_task_variant(
    task: str,
    variant: str,
    tier: str,
    seeds: Sequence[int],
    lr_sweep: bool,
    lr_grid: Sequence[float],
    fixed_lr: float,
    steps_override: Optional[int],
    sweep_steps: int,
    T_train: int,
    randomize_depth: bool,
    eval_depths: Sequence[int],
    ws_block_size_override: Optional[int],
    adaptive_halt_tau: Optional[float],
    tag: str,
    results_dir: str,
    save_ckpt: bool = False,
) -> Dict[str, Any]:
    """Run optional 3-point LR sweep on id_val followed by seeded full training & OOD eval."""
    chosen_lr = float(fixed_lr)
    sweep_results: List[Dict[str, Any]] = []

    if lr_sweep:
        sweep_seed = int(seeds[0])
        splits_sw = load_protocol_splits(task, seed=sweep_seed)
        best_score = -1e18
        for cand_lr in lr_grid:
            seed_everything(sweep_seed)
            model_sw, _ = build_track_c_model(
                task_name=task,
                task_spec=splits_sw.task_spec,
                tier=tier,
                T_train=T_train,
                variant=variant,
                randomize_depth=randomize_depth,
                ws_block_size_override=ws_block_size_override,
                adaptive_halt_tau=adaptive_halt_tau,
            )
            tcfg = make_track_c_train_config(
                task_name=task,
                variant=variant,
                seed=sweep_seed,
                lr=cand_lr,
                steps_override=sweep_steps,
                eval_depths=(T_train,),
                T_train=T_train,
                randomize_depth=randomize_depth,
                tag=f"{tag}_lrsweep",
                results_dir=results_dir,
                lock_owner="architect-c-sweep",
                verbose=True,
            )
            rec = train_and_evaluate(model_sw, splits_sw, tcfg)
            val_m = rec["eval"]["id_val"]
            sc = _val_selection_score(val_m, splits_sw.task_spec.primary_metric)
            sweep_results.append(
                {"lr": cand_lr, "id_val": val_m, "score": sc, "diverged": rec["training"]["diverged"]}
            )
            if not rec["training"]["diverged"] and sc > best_score:
                best_score = sc
                chosen_lr = float(cand_lr)
        print(f"[{task} | {variant}] LR sweep selected lr={chosen_lr:.1e} (strictly on id_val)")

    run_records: List[Dict[str, Any]] = []
    for seed in seeds:
        seed = int(seed)
        splits = load_protocol_splits(task, seed=seed)
        seed_everything(seed)
        model, meta = build_track_c_model(
            task_name=task,
            task_spec=splits.task_spec,
            tier=tier,
            T_train=T_train,
            variant=variant,
            randomize_depth=randomize_depth,
            ws_block_size_override=ws_block_size_override,
            adaptive_halt_tau=adaptive_halt_tau,
        )
        tcfg = make_track_c_train_config(
            task_name=task,
            variant=variant,
            seed=seed,
            lr=chosen_lr,
            steps_override=steps_override,
            eval_depths=eval_depths,
            T_train=T_train,
            randomize_depth=randomize_depth,
            tag=tag,
            results_dir=results_dir,
            lock_owner="architect-c-run",
            verbose=True,
        )
        rec = train_and_evaluate(model, splits, tcfg)
        rec["track_c_meta"] = meta

        if save_ckpt and not rec["training"]["diverged"]:
            ckpt_dir = Path(results_dir)
            if not ckpt_dir.is_absolute():
                ckpt_dir = PROJECT_ROOT / ckpt_dir
            ckpt_dir = ckpt_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"{tag}_{task}_{variant}_lr{chosen_lr:.0e}_s{seed}.pt"
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "model_config": rec["model"]["config"],
                    "meta": meta,
                    "chosen_lr": chosen_lr,
                    "seed": seed,
                    "task": task,
                },
                ckpt_path,
            )
            rec["checkpoint_path"] = str(ckpt_path)

        # Print concise per-seed summary line
        id_t = rec["eval"]["id_test"]
        ood = rec["eval"]["ood_by_T"]
        t8 = ood.get(str(T_train), {})
        t64 = ood.get("64", {})
        if splits.task_spec.primary_metric == "bpb":
            best_t = min(ood, key=lambda k: ood[k].get("bpb", 1e9)) if ood else str(T_train)
            print(
                f"  [SUMMARY {task} | {variant} | s={seed} | lr={chosen_lr:.1e}] "
                f"ID PPL={id_t['ppl']:.2f} BPB={id_t.get('bpb', float('nan')):.4f} | "
                f"OOD@T{T_train} BPB={t8.get('bpb', float('nan')):.4f} | "
                f"best@T{best_t}={ood.get(best_t, {}).get('bpb', float('nan')):.4f} | "
                f"T64={t64.get('bpb', float('nan')):.4f} | VRAM={rec['training']['peak_vram_mb']:.1f}MB"
            )
        else:
            best_t = max(ood, key=lambda k: ood[k].get("acc", -1.0)) if ood else str(T_train)
            print(
                f"  [SUMMARY {task} | {variant} | s={seed} | lr={chosen_lr:.1e}] "
                f"ID Acc={id_t['acc']*100:.2f}% | "
                f"OOD@T{T_train}={t8.get('acc', 0.0)*100:.2f}% | "
                f"best@T{best_t}={ood.get(best_t, {}).get('acc', 0.0)*100:.2f}% | "
                f"T64={t64.get('acc', 0.0)*100:.2f}% | VRAM={rec['training']['peak_vram_mb']:.1f}MB"
            )

        run_records.append(rec)

    return {
        "task": task,
        "variant": variant,
        "tier": tier,
        "chosen_lr": chosen_lr,
        "lr_sweep": sweep_results,
        "seeds": list(seeds),
        "records": run_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardized Track C (DeltaWorkspace-RT) Experiment Runner")
    parser.add_argument(
        "--task",
        type=str,
        default="s5_group",
        help=f"Task name, comma list, or 'all'. Available: {list(TASK_PROTOCOLS)}",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="delta_workspace_rt",
        help=f"Variant name, comma list, or 'all_ablations'. Available: {list(VARIANT_EXTRAS)}",
    )
    parser.add_argument("--tier", type=str, default="3m", choices=["3m", "13m"])
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate when --lr-sweep is off")
    parser.add_argument("--lr-sweep", action="store_true", help="Run 3-point LR sweep strictly on id_val")
    parser.add_argument("--lr-grid", type=str, default=",".join(str(x) for x in LR_GRID))
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated random seeds")
    parser.add_argument("--steps", type=int, default=None, help="Override protocol max_steps")
    parser.add_argument("--sweep-steps", type=int, default=600, help="Steps per candidate during --lr-sweep")
    parser.add_argument("--T-train", type=int, default=DEFAULT_T_TRAIN)
    parser.add_argument(
        "--fixed-train-depth",
        action="store_true",
        help="Disable randomized training horizon (default: randomized LogNormal-Poisson centered at T-train)",
    )
    parser.add_argument("--eval-T", type=str, default=",".join(str(x) for x in DEFAULT_T_EVAL))
    parser.add_argument(
        "--ws-block-size",
        type=int,
        default=None,
        help="Override causal workspace block size (default: 8 for s5_group/compositional_math, 32 otherwise)",
    )
    parser.add_argument(
        "--adaptive-halt-tau",
        type=float,
        default=None,
        help="Optional eval-time intrinsic surprise-convergence halting threshold tau",
    )
    parser.add_argument("--tag", type=str, default="round1_track_c")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--save-ckpt", action="store_true", help="Save best-on-id_val checkpoints for diagnostics")
    parser.add_argument("--dry-run", action="store_true", help="Verify iso-param & protocol parity on CPU")
    args = parser.parse_args()

    tasks = (
        list(TASK_PROTOCOLS.keys())
        if args.task == "all"
        else [t.strip() for t in args.task.split(",") if t.strip()]
    )
    if args.variant == "all_ablations":
        variants = list(VARIANT_EXTRAS.keys())
    else:
        variants = [v.strip() for v in args.variant.split(",") if v.strip()]

    seeds = _parse_int_list(args.seeds)
    eval_depths = _parse_int_list(args.eval_T)
    lr_grid = _parse_float_list(args.lr_grid)
    randomize_depth = not args.fixed_train_depth

    if args.dry_run:
        run_dry_check(
            tasks,
            variants,
            tier=args.tier,
            T_train=args.T_train,
            randomize_depth=randomize_depth,
            ws_block_size_override=args.ws_block_size,
        )
        return

    all_summaries: List[Dict[str, Any]] = []
    for task in tasks:
        for var in variants:
            res = run_task_variant(
                task=task,
                variant=var,
                tier=args.tier,
                seeds=seeds,
                lr_sweep=args.lr_sweep,
                lr_grid=lr_grid,
                fixed_lr=args.lr,
                steps_override=args.steps,
                sweep_steps=args.sweep_steps,
                T_train=args.T_train,
                randomize_depth=randomize_depth,
                eval_depths=eval_depths,
                ws_block_size_override=args.ws_block_size,
                adaptive_halt_tau=args.adaptive_halt_tau,
                tag=args.tag,
                results_dir=args.results_dir,
                save_ckpt=args.save_ckpt,
            )
            all_summaries.append(res)

    print(f"\nCompleted {len(all_summaries)} Track C (DeltaWorkspace-RT) task/variant runs under tag='{args.tag}'.")


if __name__ == "__main__":
    main()
