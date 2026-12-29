"""Standardized Protocol Runner for Section 8.11 Flagship `HyperDelta-RT v2.3` (`src/models/hyper_delta_v23.py`).

Strictly conforms to `scripts/benchmark_protocol.py` and `docs/EVAL_PROTOCOL.md`:
- Unified train/eval defaults (ZERO task hacks): `k_train=2`, `k_eval=2` universally,
  `tau_w_eval=0.25` when `is_causal` else `0.04` (with full 2D `(K, T)` eval via `--eval-K`).
- Laws #6 & #7 active by default (`use_spectral_gate_init=True`, `use_coda_branch_norm=True`,
  `use_lyapunov_brake=True`, `lyapunov_eps=0.15`), plus clean 1-flag iso-param ablations for all
  3 new v2.3 mechanisms AND all 14 existing v2.2 ablations (18 total variants!).
- Canonical `--dataset-seed 42` default + `"dataset_seed"` & `"split_hashes"` saved in every `.pt`
  checkpoint + automatic `.gpu.lock` retry.
- Logs Protocol Sec 5 JSONL records to `results/gen4_hdv23_*.jsonl` (or custom `--tag` / `--results-dir`).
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
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.metrics import estimate_flops
from src.models.hyper_delta_v23 import HyperDeltaV23
from src.trainer import _val_selection_score, evaluate_split, train_and_evaluate

VARIANT_EXTRAS: Dict[str, Dict[str, Any]] = {
    "hyper_delta_v23": {},
    # Section 8.11 (Laws #6 & #7) 1-flag ablations
    "no_spectral_gate_init": {"use_spectral_gate_init": False},
    "no_coda_branch_norm": {"use_coda_branch_norm": False},
    "no_lyapunov_brake": {"use_lyapunov_brake": False},
    # All 14 inherited v2.2 1-flag iso-param ablations
    "alibi_window_coda": {"coda_mode": "alibi_window"},
    "linear_delta_coda": {"coda_mode": "linear_delta"},
    "rope_coda": {"coda_mode": "std_rope"},
    "num_worlds_1": {"num_worlds": 1},
    "positive_beta_only": {"beta_max": 1.0},
    "no_workspace": {"use_workspace": False},
    "no_surprise_routing": {"use_surprise_routing": False},
    "no_delta_scan": {"use_delta_scan": False},
    "no_shifted_windows": {"use_shifted_windows": False},
    "no_softcap": {"logit_softcap": None},
    "no_traj_jsd": {"use_traj_jsd": False},
    "mean_logits_sel": {"selection_mode": "mean_logits"},
    "delta_product_h2": {"n_householder": 2},
    "no_bookend_alibi": {"use_bookend_alibi": False},
}

SHORT_CAUSAL_TASKS = frozenset({"s5_group", "compositional_math", "compositional_math_carry"})


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def resolve_ws_block_size(task_name: str, override: Optional[int] = None) -> int:
    if override is not None:
        return int(override)
    return 8 if task_name in SHORT_CAUSAL_TASKS else 32


def build_hyper_delta_v23_model(
    task_name: str,
    task_spec: TaskSpec,
    tier: str = "3m",
    T_train: int = DEFAULT_T_TRAIN,
    variant: str = "hyper_delta_v23",
    dropout: float = 0.0,
    randomize_depth: bool = True,
    k_train: Optional[int] = None,
    k_eval: Optional[int] = None,
    ws_block_size_override: Optional[int] = None,
    extra_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[HyperDeltaV23, Dict[str, Any]]:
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

    if variant != "num_worlds_1":
        if k_train is not None:
            extra["k_train"] = int(k_train)
        if k_eval is not None:
            extra["k_eval"] = int(k_eval)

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
    model = HyperDeltaV23(cfg)
    pinfo = assert_iso_param(model, tier=tier, tol=0.03)
    meta = {
        "model_key": variant,
        "tier": tier,
        "is_iso_param": True,
        "k_train": model.k_train,
        "k_eval": model.k_eval,
        "tau_w_eval": model.tau_w_eval,
        "core_d_ff": model.core_d_ff,
        "d_w": model.d_w,
        "m_slots": model.m_slots,
        "ws_block_size": model.ws_block_size,
        "bookend_window": model.bookend_window,
        "coda_mode": model.coda_mode,
        "use_spectral_gate_init": model.use_spectral_gate_init,
        "use_coda_branch_norm": model.use_coda_branch_norm,
        "use_lyapunov_brake": model.use_lyapunov_brake,
        "lyapunov_eps": model.lyapunov_eps,
        "lyapunov_power": model.lyapunov_power,
        "use_shifted_windows": model.use_shifted_windows,
        "logit_softcap": model.logit_softcap,
        "use_traj_jsd": model.use_traj_jsd,
        "n_householder": model.n_householder,
        "selection_mode": model.selection_mode,
        "total_params": pinfo["total_params"],
        "non_embed_params": pinfo["non_embed_params"],
        "rel_diff_vs_ref": pinfo["rel_diff_vs_ref"],
    }
    return model, meta


def make_hyper_delta_v23_train_config(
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
    if randomize_depth:
        tcfg.T_train = None
    return tcfg


def run_dry_check(
    tasks: Sequence[str],
    variants: Sequence[str],
    tier: str,
    T_train: int,
    randomize_depth: bool,
    k_train: Optional[int],
    k_eval: Optional[int],
    ws_block_size_override: Optional[int],
) -> None:
    print(f"\n{'='*122}")
    print(
        f"  FLAGSHIP HYPERDELTA-RT v2.3 DRY-RUN PARITY CHECK "
        f"(tier={tier}, T_train={T_train}, rand_depth={randomize_depth})"
    )
    print(f"{'='*122}")
    for task in tasks:
        proto = TASK_PROTOCOLS[task]
        small_ov: Dict[str, Any] = {}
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

        splits = load_protocol_splits(task, seed=42, dataset_overrides=small_ov)
        rep_len = min(256, max(16, int(np.mean([len(r.input_ids) for r in splits.train.records[:32]]))))
        print(
            f"\nTask: {task:25s} (causal={splits.task_spec.is_causal}, V={splits.task_spec.vocab_size}, "
            f"max_L={splits.task_spec.max_seq_len}, rep_L={rep_len})"
        )
        for var in variants:
            model, meta = build_hyper_delta_v23_model(
                task_name=task,
                task_spec=splits.task_spec,
                tier=tier,
                T_train=T_train,
                variant=var,
                randomize_depth=randomize_depth,
                k_train=k_train,
                k_eval=k_eval,
                ws_block_size_override=ws_block_size_override,
            )
            tcfg = make_hyper_delta_v23_train_config(
                task_name=task,
                variant=var,
                seed=42,
                lr=1e-3,
                steps_override=None,
                eval_depths=DEFAULT_T_EVAL,
                T_train=T_train,
                randomize_depth=randomize_depth,
                tag="gen4_hdv23",
                results_dir="results",
                lock_owner="architect-c-hdv23-dry",
                verbose=False,
            )
            assert (tcfg.T_train is None) == randomize_depth
            fl = estimate_flops(model, batch_size=1, seq_len=rep_len, num_steps=T_train, device=torch.device("cpu"))
            print(
                f"  [OK] {var:22s} total={meta['total_params']:9,d} "
                f"non_emb={meta['non_embed_params']:9,d} ({meta['rel_diff_vs_ref']:+6.2%}) "
                f"spec={int(meta['use_spectral_gate_init'])} normA={int(meta['use_coda_branch_norm'])} "
                f"lyap={int(meta['use_lyapunov_brake'])} "
                f"fwd@T{T_train}={fl['forward_flops_per_example']/1e6:8.2f} MF"
            )
    print("\nALL HYPERDELTA-RT v2.3 DRY-RUN PARITY CHECKS PASSED!")


def _call_with_lock_retry(fn, label: str, max_retries: int = 24):
    """Cleanly retry if .gpu.lock times out during multi-agent GPU queue contention."""
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except TimeoutError as exc:
            if attempt >= max_retries:
                raise
            print(f"[gpu_lock retry {attempt}/{max_retries} for {label}] {exc}; re-queuing in 5s...", flush=True)
            time.sleep(5.0)


def run_2d_kt_eval(
    model: HyperDeltaV23,
    splits,
    k_grid: Sequence[int],
    t_grid: Sequence[int],
    batch_size: int,
    lock_owner: str = "architect-c-hdv23-2d",
) -> Dict[str, Any]:
    """Evaluate trained HyperDelta-RT v2.3 across 2D `(K, T)` Pareto grid under GPULock."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid_res: Dict[str, Any] = {}
    orig_k_eval = model.k_eval

    def _inner() -> None:
        model.to(device).eval()
        for k_val in k_grid:
            if k_val > 1 and not model.has_branch_gen:
                continue
            k_key = f"K{k_val}"
            grid_res[k_key] = {}
            model.k_eval = int(k_val)
            bs_eff = max(4, batch_size // max(1, k_val // 2)) if splits.task_spec.max_seq_len >= 256 else batch_size
            for t_val in t_grid:
                per_split = {}
                for ood_name, ood_ds in splits.ood_tests.items():
                    per_split[ood_name] = evaluate_split(
                        model,
                        ood_ds,
                        batch_size=bs_eff,
                        device=device,
                        num_steps=int(t_val),
                        use_amp=True,
                        amp_dtype=torch.bfloat16,
                        pad_token_id=splits.task_spec.pad_token_id,
                        bytes_per_token=splits.task_spec.bytes_per_token,
                    )
                macro_acc = float(np.mean([r["acc"] for r in per_split.values()]))
                macro_fl = float(np.mean([r["flops_per_ex"] for r in per_split.values()]))
                macro_ms = float(np.mean([r["ms_per_ex"] for r in per_split.values()]))
                entry: Dict[str, Any] = {
                    "acc": macro_acc,
                    "flops_per_ex": macro_fl,
                    "ms_per_ex": macro_ms,
                    "per_split": per_split,
                }
                if splits.task_spec.primary_metric == "bpb":
                    macro_bpb = float(np.mean([r.get("bpb", float("nan")) for r in per_split.values()]))
                    macro_ppl = float(np.mean([r["ppl"] for r in per_split.values()]))
                    entry["bpb"] = macro_bpb
                    entry["ppl"] = macro_ppl
                    print(
                        f"  [2D Grid K={k_val}, T={t_val:2d}] OOD PPL={macro_ppl:6.3f} BPB={macro_bpb:.4f} | "
                        f"{macro_fl/1e9:6.3f} GF/ex | {macro_ms:6.3f} ms/ex"
                    )
                else:
                    print(
                        f"  [2D Grid K={k_val}, T={t_val:2d}] OOD Acc={macro_acc*100:6.2f}% | "
                        f"{macro_fl/1e9:6.3f} GF/ex | {macro_ms:6.3f} ms/ex"
                    )
                grid_res[k_key][str(t_val)] = entry
        model.k_eval = orig_k_eval

    if device.type == "cuda":
        def _locked():
            with gpu_lock(owner=lock_owner, timeout_s=1800.0, max_vram_gb=4.5):
                try:
                    _inner()
                finally:
                    clear_cuda_cache()
        _call_with_lock_retry(_locked, label=f"2d_eval({lock_owner})")
    else:
        _inner()
    return grid_res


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
    k_train: Optional[int],
    k_eval: Optional[int],
    eval_K: Optional[Sequence[int]],
    eval_2d_T: Optional[Sequence[int]],
    ws_block_size_override: Optional[int],
    tag: str,
    results_dir: str,
    save_ckpt: bool = False,
    dataset_seed: int = 42,
) -> Dict[str, Any]:
    chosen_lr = float(fixed_lr)
    sweep_results: List[Dict[str, Any]] = []

    if lr_sweep:
        sweep_seed = int(seeds[0])
        splits_sw = load_protocol_splits(task, seed=int(dataset_seed))
        best_score = -1e18
        for cand_lr in lr_grid:
            seed_everything(sweep_seed)
            model_sw, _ = build_hyper_delta_v23_model(
                task_name=task,
                task_spec=splits_sw.task_spec,
                tier=tier,
                T_train=T_train,
                variant=variant,
                randomize_depth=randomize_depth,
                k_train=k_train,
                k_eval=k_eval,
                ws_block_size_override=ws_block_size_override,
            )
            tcfg = make_hyper_delta_v23_train_config(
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
                lock_owner="architect-c-hdv23-sweep",
                verbose=True,
            )
            rec = _call_with_lock_retry(
                lambda: train_and_evaluate(model_sw, splits_sw, tcfg),
                label=f"lrsweep({task},{variant},lr={cand_lr:.0e})",
            )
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
        splits = load_protocol_splits(task, seed=int(dataset_seed))
        seed_everything(seed)
        model, meta = build_hyper_delta_v23_model(
            task_name=task,
            task_spec=splits.task_spec,
            tier=tier,
            T_train=T_train,
            variant=variant,
            randomize_depth=randomize_depth,
            k_train=k_train,
            k_eval=k_eval,
            ws_block_size_override=ws_block_size_override,
        )
        tcfg = make_hyper_delta_v23_train_config(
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
            lock_owner="architect-c-hdv23-run",
            verbose=True,
        )
        rec = _call_with_lock_retry(
            lambda: train_and_evaluate(model, splits, tcfg),
            label=f"train({task},{variant},s={seed})",
        )
        rec["hyper_delta_v23_meta"] = meta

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
                    "model_key": variant,
                    "tier": tier,
                    "meta": meta,
                    "chosen_lr": chosen_lr,
                    "seed": seed,
                    "dataset_seed": int(dataset_seed),
                    "split_hashes": dict(splits.manifest.get("split_hashes", {})),
                    "task": task,
                },
                ckpt_path,
            )
            rec["checkpoint_path"] = str(ckpt_path)

        if eval_K and not rec["training"]["diverged"]:
            t_grid = eval_2d_T if eval_2d_T else (8, 16, 32, 64)
            grid_res = run_2d_kt_eval(
                model, splits, k_grid=eval_K, t_grid=t_grid, batch_size=int(tcfg.eval_batch_size)
            )
            rec["eval"]["grid_2d_KT"] = grid_res
            grid_path = Path(rec["jsonl_path"]).with_name(f"{tag}_{task}_{variant}_2d_grid.jsonl")
            with open(grid_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": rec["run_id"], "grid_2d_KT": grid_res}) + "\n")

        id_t = rec["eval"]["id_test"]
        ood = rec["eval"]["ood_by_T"]
        t8 = ood.get(str(T_train), {})
        t64 = ood.get("64", {})
        if splits.task_spec.primary_metric == "bpb":
            best_t = min(ood, key=lambda k: ood[k].get("bpb", 1e9)) if ood else str(T_train)
            print(
                f"  [SUMMARY {task} | {variant} | s={seed} | lr={chosen_lr:.1e}] "
                f"ID PPL={id_t['ppl']:.3f} BPB={id_t.get('bpb', float('nan')):.4f} | "
                f"OOD@T{T_train} PPL={t8.get('ppl', float('nan')):.3f} BPB={t8.get('bpb', float('nan')):.4f} | "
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
    parser = argparse.ArgumentParser(description="Standardized Runner for Flagship HyperDelta-RT v2.3")
    parser.add_argument("--task", type=str, default="graph_reasoning")
    parser.add_argument("--variant", type=str, default="hyper_delta_v23")
    parser.add_argument("--tier", type=str, default="3m", choices=["3m", "13m"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-sweep", action="store_true")
    parser.add_argument("--lr-grid", type=str, default=",".join(str(x) for x in LR_GRID))
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--dataset-seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sweep-steps", type=int, default=600)
    parser.add_argument("--T-train", type=int, default=DEFAULT_T_TRAIN)
    parser.add_argument("--fixed-train-depth", action="store_true")
    parser.add_argument("--eval-T", type=str, default=",".join(str(x) for x in DEFAULT_T_EVAL))
    parser.add_argument("--k-train", type=int, default=None)
    parser.add_argument("--k-eval", type=int, default=None)
    parser.add_argument("--eval-K", type=str, default=None)
    parser.add_argument("--eval-2d-T", type=str, default="8,16,32,64")
    parser.add_argument("--ws-block-size", type=int, default=None)
    parser.add_argument("--tag", type=str, default="gen4_hdv23")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tasks = list(TASK_PROTOCOLS.keys()) if args.task == "all" else [t.strip() for t in args.task.split(",") if t.strip()]
    variants = (
        list(VARIANT_EXTRAS.keys())
        if args.variant == "all_ablations"
        else [v.strip() for v in args.variant.split(",") if v.strip()]
    )

    seeds = _parse_int_list(args.seeds)
    eval_depths = _parse_int_list(args.eval_T)
    lr_grid = _parse_float_list(args.lr_grid)
    eval_K = _parse_int_list(args.eval_K) if args.eval_K else None
    eval_2d_T = _parse_int_list(args.eval_2d_T) if args.eval_2d_T else None
    randomize_depth = not args.fixed_train_depth

    if args.dry_run:
        run_dry_check(
            tasks,
            variants,
            tier=args.tier,
            T_train=args.T_train,
            randomize_depth=randomize_depth,
            k_train=args.k_train,
            k_eval=args.k_eval,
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
                k_train=args.k_train,
                k_eval=args.k_eval,
                eval_K=eval_K,
                eval_2d_T=eval_2d_T,
                ws_block_size_override=args.ws_block_size,
                tag=args.tag,
                results_dir=args.results_dir,
                save_ckpt=args.save_ckpt,
                dataset_seed=args.dataset_seed,
            )
            all_summaries.append(res)

    print(f"\nCompleted {len(all_summaries)} HyperDelta-RT v2.3 task/variant runs under tag='{args.tag}'.")


if __name__ == "__main__":
    main()
