"""Track D Gen-3 v3.1 (`HyperOrtho-RT`) Protocol-Locked Experiment Runner.

Imports all shared protocol constants (`TASK_PROTOCOLS`, `TIER_CONFIGS`, `LR_GRID`,
`DEFAULT_T_EVAL`, `load_protocol_splits`, `make_train_config`) directly from
`scripts/benchmark_protocol.py`.

Supports:
  - Full Gen-3 v3.1 `HyperOrtho-RT` (`1P(704) + 1R_Symp(800, full-channel gamma) + 1C(704)`,
    floored Golden-Angle branch perturbation `sigma_branch >= 0.40`, pure zero-label `H_{T=2.5}`
    entropy selection `lambda_kappa=0.0, aux_loss=None`).
  - All 5 iso-param leave-one-out ablations (`single_world`, `no_block_rot`, `no_anchor_kv`,
    `head_gate`, `mean_logits_sel`) plus `--variant all_ablations`.
  - Optional 2D `(K, T)` Pareto evaluation via `--eval-K 1,2,4,8`.
  - Randomized training depth (`T_train=None` -> LogNormal-Poisson centered on `config.num_steps=8`).
  - Strict `GPULock` serialization and `<= 4500 MB` VRAM enforcement.
  - Default tag `gen3_v31_track_d` (preserving all prior v1/v2/v3.0 results untouched!).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark_protocol import (
    DEFAULT_T_EVAL,
    LR_GRID,
    TASK_PROTOCOLS,
    TIER_SPECS,
    load_protocol_splits,
    make_protocol_train_config,
)
from src.baselines.standard_transformer import StandardTransformer
from src.common import ModelConfig, TaskSpec, seed_everything
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.metrics import count_params, estimate_flops
from src.models.hyper_dual_rt import HyperOrthoRT
from src.trainer import TrainConfig, evaluate_split, train_and_evaluate

ALL_TASKS = list(TASK_PROTOCOLS.keys())

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "hyper_ortho_rt": {},
    "single_world": {"num_worlds": 1},
    "no_block_rot": {"use_block_rot": False},
    "no_anchor_kv": {"use_anchor_kv": False},
    "head_gate": {"use_full_channel_gate": False},
    "mean_logits_sel": {"selection_mode": "mean_logits"},
    "no_coda": {"n_coda_layers": 0},
}

VARIANT_ALIASES: Dict[str, str] = {
    "full": "hyper_ortho_rt",
    "hyper_dual_4w": "hyper_ortho_rt",
    "hyper_ortho": "hyper_ortho_rt",
    "num_worlds_1": "single_world",
    "entropy_only_sel": "hyper_ortho_rt",
}

ABLATION_VARIANTS: List[str] = [
    "single_world",
    "no_block_rot",
    "no_anchor_kv",
    "head_gate",
    "mean_logits_sel",
]


def _resolve_variant(v: str) -> str:
    key = v.strip().lower()
    key = VARIANT_ALIASES.get(key, key)
    if key not in VARIANT_SPECS:
        raise ValueError(f"Unknown Track D variant '{v}'. Valid: {sorted(VARIANT_SPECS.keys())}")
    return key


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _val_selection_score(val_metrics: Dict[str, Any], primary_metric: str) -> float:
    if primary_metric == "bpb":
        return -float(val_metrics.get("bpb", val_metrics.get("loss", 1e9)))
    if primary_metric == "exact_match":
        return float(val_metrics.get("exact_match", 0.0)) - 1e-4 * float(val_metrics.get("loss", 0.0))
    return float(val_metrics.get("acc", 0.0)) - 1e-4 * float(val_metrics.get("loss", 0.0))


def build_track_d_model(
    task_spec: TaskSpec,
    tier: str = "3m",
    T_train: int = 8,
    variant: str = "hyper_ortho_rt",
    randomize_depth: bool = True,
    k_train: Optional[int] = None,
    k_eval: Optional[int] = None,
    extra_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[HyperOrthoRT, Dict[str, Any]]:
    """Build iso-param Track D Gen-3 v3.1 `HyperOrthoRT` and verify ±3% budget vs Std-4L."""
    if tier not in TIER_SPECS:
        raise ValueError(f"Unknown tier '{tier}'; expected one of {list(TIER_SPECS.keys())}")
    tc = TIER_SPECS[tier]
    var_key = _resolve_variant(variant)

    extra: Dict[str, Any] = dict(VARIANT_SPECS[var_key])
    extra["randomize_depth"] = bool(randomize_depth)
    if k_train is not None and var_key != "single_world":
        extra["k_train"] = int(k_train)
    if k_eval is not None and var_key != "single_world":
        extra["k_eval"] = int(k_eval)
    if extra_overrides:
        extra.update(extra_overrides)

    cfg = ModelConfig(
        vocab_size=task_spec.vocab_size,
        d_model=tc["d_model"],
        n_heads=tc["n_heads"],
        d_ff=tc["d_ff"],
        max_seq_len=max(256, task_spec.max_seq_len),
        dropout=0.0,
        is_causal=task_spec.is_causal,
        pad_token_id=task_spec.pad_token_id,
        num_steps=int(T_train),
        extra=extra,
    )
    model = HyperOrthoRT(cfg)

    ref_non_emb = int(tc["ref_non_embed_params"])
    p_info = count_params(model)
    rel_diff = (p_info["non_embed_params"] - ref_non_emb) / float(ref_non_emb)
    if abs(rel_diff) > 0.03:
        raise ValueError(
            f"[Track D {var_key} @ {tier}] non_embed={p_info['non_embed_params']:,} vs ref={ref_non_emb:,} "
            f"({rel_diff*100:+.2f}%) exceeds ±3% iso-param budget!"
        )

    p_pre = sum(p.numel() for p in model.prelude.parameters()) + sum(p.numel() for p in model.prelude_norm.parameters())
    p_core = sum(p.numel() for p in model.core_layers.parameters())
    meta = {
        "model_key": var_key,
        "tier": tier,
        "non_embed_params": p_info["non_embed_params"],
        "total_params": p_info["total_params"],
        "ref_non_embed_params": ref_non_emb,
        "rel_diff_vs_ref": rel_diff,
        "prelude_param_share": float(p_pre) / float(p_info["non_embed_params"]),
        "core_param_share": float(p_core) / float(p_info["non_embed_params"]),
        "k_train": model.k_train,
        "k_eval": model.k_eval,
        "d_ff_core": model.d_ff_core,
        "n_core_layers": model.n_core_layers,
        "n_coda_layers": model.n_coda_layers,
        "use_full_channel_gate": model.use_full_channel_gate,
    }
    return model, meta


def make_track_d_train_config(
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
) -> TrainConfig:
    tcfg = make_protocol_train_config(
        task_name=task_name,
        model_name=_resolve_variant(variant),
        seed=seed,
        lr=lr,
        steps_override=steps_override,
        eval_depths=eval_depths,
        T_train=int(T_train),
        tag=tag,
        results_dir=results_dir,
        lock_owner=lock_owner,
        verbose=verbose,
    )
    tcfg.T_train = None if randomize_depth else int(T_train)
    tcfg.max_vram_mb = 4500.0
    tcfg.max_reserved_vram_mb = 4600.0
    return tcfg


def run_dry_checks(
    tasks: Sequence[str],
    variants: Sequence[str],
    tier: str,
    T_train: int,
    randomize_depth: bool,
    tag: str,
    k_train: Optional[int],
    k_eval: Optional[int],
) -> None:
    print(f"\n{'='*112}")
    print(f"  TRACK D GEN-3 v3.1 (HyperOrtho-RT) DRY-RUN PARITY CHECK (tier={tier}, T_train={T_train}, rand_depth={randomize_depth})")
    print(f"{'='*112}")
    for task in tasks:
        proto = TASK_PROTOCOLS[task]
        small_ov: Dict[str, Any] = {}
        if proto["builder"] == "s5_group":
            small_ov = {"n_train": 64, "n_val": 16, "n_test": 16, "n_ood": 16}
        elif proto["builder"] == "graph_reasoning":
            small_ov = {"n_train": 32, "n_val": 16, "n_test": 16, "n_ood": 16}
        elif proto["builder"] == "csp_sudoku":
            small_ov = {"grid_size": 6, "n_train": 16, "n_val": 8, "n_test": 8, "n_ood_hard": 8, "use_cache": False}
        elif proto["builder"] == "compositional_math":
            small_ov = {"n_train": 64, "n_val": 16, "n_test": 16, "n_ood": 16}
        elif proto["builder"] == "language_modeling":
            small_ov = {"max_train_chunks": 32, "max_val_chunks": 8, "max_test_chunks": 8, "max_ood_chunks": 8}

        splits = load_protocol_splits(task, seed=42, dataset_overrides=small_ov)
        rep_len = min(256, max(16, int(np.mean([len(r.input_ids) for r in splits.train.records[:32]]))))
        ke_task = k_eval if k_eval is not None else (1 if task == "language_modeling" else 2)
        print(
            f"\nTask: {task:25s} (causal={splits.task_spec.is_causal}, V={splits.task_spec.vocab_size}, "
            f"max_L={splits.task_spec.max_seq_len}, rep_L={rep_len})"
        )
        for var in variants:
            model, meta = build_track_d_model(
                splits.task_spec,
                tier=tier,
                T_train=T_train,
                variant=var,
                randomize_depth=randomize_depth,
                k_train=k_train,
                k_eval=ke_task,
            )
            tcfg = make_track_d_train_config(
                task_name=task,
                variant=var,
                seed=42,
                lr=1e-3,
                steps_override=None,
                eval_depths=DEFAULT_T_EVAL,
                T_train=T_train,
                randomize_depth=randomize_depth,
                tag=tag,
                results_dir="results",
                lock_owner="architect-d-dry",
                verbose=False,
            )
            assert (tcfg.T_train is None) == randomize_depth
            fl = estimate_flops(model, batch_size=1, seq_len=rep_len, num_steps=T_train, device=torch.device("cpu"))
            print(
                f"  [OK] {meta['model_key']:18s} non_emb={meta['non_embed_params']:9,d} ({meta['rel_diff_vs_ref']:+6.2%}) "
                f"pre={meta['prelude_param_share']*100:4.1f}% core={meta['core_param_share']*100:4.1f}% "
                f"K_tr/ev={meta['k_train']}/{meta['k_eval']} d_ff_c={meta['d_ff_core']} "
                f"fwd@T{T_train}={fl['forward_flops_per_example']/1e6:8.2f} MF T_cfg={tcfg.T_train} jsonl={tcfg.jsonl_name}"
            )
    print("\nALL TRACK D GEN-3 v3.1 DRY-RUN PARITY CHECKS PASSED!")


def run_2d_kt_eval(
    model: HyperOrthoRT,
    splits,
    k_grid: Sequence[int],
    t_grid: Sequence[int],
    batch_size: int,
    lock_owner: str = "architect-d-2d-eval",
) -> Dict[str, Any]:
    """Evaluate trained model across 2D `(K, T)` test-time compute Pareto grid under GPULock."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid_res: Dict[str, Any] = {}
    orig_k_eval = model.k_eval

    def _run_inner() -> None:
        model.to(device).eval()
        for k_val in k_grid:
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
                grid_res[k_key][str(t_val)] = {
                    "acc": macro_acc,
                    "flops_per_ex": macro_fl,
                    "ms_per_ex": macro_ms,
                    "per_split": per_split,
                }
                print(
                    f"  [2D Grid K={k_val}, T={t_val:2d}] OOD Acc={macro_acc*100:6.2f}% | "
                    f"{macro_fl/1e9:6.3f} GF/ex | {macro_ms:6.3f} ms/ex"
                )
        model.k_eval = orig_k_eval

    if device.type == "cuda":
        with gpu_lock(owner=lock_owner, max_vram_gb=4.5):
            try:
                _run_inner()
            finally:
                clear_cuda_cache()
    else:
        _run_inner()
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
    tag: str,
    results_dir: str,
    save_ckpt: bool = False,
    save_final_ckpt: bool = False,
) -> Dict[str, Any]:
    var_key = _resolve_variant(variant)
    ke_task = k_eval if k_eval is not None else (1 if task == "language_modeling" else 2)
    chosen_lr = float(fixed_lr)
    sweep_results: List[Dict[str, Any]] = []

    if lr_sweep:
        sweep_seed = int(seeds[0])
        splits_sw = load_protocol_splits(task, seed=sweep_seed)
        best_score = -1e18
        for cand_lr in lr_grid:
            seed_everything(sweep_seed)
            model_sw, _ = build_track_d_model(
                splits_sw.task_spec,
                tier=tier,
                T_train=T_train,
                variant=var_key,
                randomize_depth=randomize_depth,
                k_train=k_train,
                k_eval=ke_task,
            )
            tcfg = make_track_d_train_config(
                task_name=task,
                variant=var_key,
                seed=sweep_seed,
                lr=cand_lr,
                steps_override=sweep_steps,
                eval_depths=(T_train,),
                T_train=T_train,
                randomize_depth=randomize_depth,
                tag=f"{tag}_lrsweep",
                results_dir=results_dir,
                lock_owner="architect-d-sweep",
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
        print(f"[{task} | {var_key}] LR sweep selected lr={chosen_lr:.1e} (strictly on id_val)")

    run_records: List[Dict[str, Any]] = []
    for seed in seeds:
        seed = int(seed)
        splits = load_protocol_splits(task, seed=seed)
        seed_everything(seed)
        model, meta = build_track_d_model(
            splits.task_spec,
            tier=tier,
            T_train=T_train,
            variant=var_key,
            randomize_depth=randomize_depth,
            k_train=k_train,
            k_eval=ke_task,
        )
        tcfg = make_track_d_train_config(
            task_name=task,
            variant=var_key,
            seed=seed,
            lr=chosen_lr,
            steps_override=steps_override,
            eval_depths=eval_depths,
            T_train=T_train,
            randomize_depth=randomize_depth,
            tag=tag,
            results_dir=results_dir,
            lock_owner="architect-d-run",
            verbose=True,
        )
        final_sd_holder: Dict[str, Any] = {}
        orig_load_sd = None
        if save_final_ckpt:
            orig_load_sd = model.load_state_dict

            def _capture_before_restore(state_dict, *a, **kw):
                if not final_sd_holder:
                    final_sd_holder["sd"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                return orig_load_sd(state_dict, *a, **kw)

            model.load_state_dict = _capture_before_restore  # type: ignore[method-assign]
        try:
            rec = train_and_evaluate(model, splits, tcfg)
        finally:
            if orig_load_sd is not None:
                model.load_state_dict = orig_load_sd  # type: ignore[method-assign]
        rec["track_d_meta"] = meta

        if save_ckpt and not rec["training"]["diverged"]:
            ckpt_dir = Path(results_dir)
            if not ckpt_dir.is_absolute():
                ckpt_dir = PROJECT_ROOT / ckpt_dir
            ckpt_dir = ckpt_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"{tag}_{task}_{var_key}_lr{chosen_lr:.0e}_s{seed}.pt"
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
            if save_final_ckpt:
                final_sd = final_sd_holder.get("sd") or {k: v.detach().cpu() for k, v in model.state_dict().items()}
                final_path = ckpt_dir / f"{tag}_{task}_{var_key}_lr{chosen_lr:.0e}_s{seed}_final.pt"
                torch.save(
                    {
                        "state_dict": final_sd,
                        "model_config": rec["model"]["config"],
                        "meta": meta,
                        "chosen_lr": chosen_lr,
                        "seed": seed,
                        "task": task,
                    },
                    final_path,
                )
                rec["final_checkpoint_path"] = str(final_path)

        if eval_K and var_key != "single_world" and not rec["training"]["diverged"]:
            t_2d = [t for t in eval_depths if t >= 4] or list(eval_depths)
            grid_2d = run_2d_kt_eval(
                model,
                splits,
                k_grid=eval_K,
                t_grid=t_2d,
                batch_size=int(TASK_PROTOCOLS[task]["eval_batch_size"]),
            )
            rec["eval_2d_kt"] = grid_2d
            out_dir = Path(results_dir)
            if not out_dir.is_absolute():
                out_dir = PROJECT_ROOT / out_dir
            grid_path = out_dir / f"{tag}_{task}_{var_key}_2d_kt_s{seed}.json"
            grid_path.write_text(json.dumps(grid_2d, indent=2), encoding="utf-8")

        id_t = rec["eval"]["id_test"]
        ood = rec["eval"]["ood_by_T"]
        t8 = ood.get(str(T_train), {})
        t64 = ood.get("64", {})
        if splits.task_spec.primary_metric == "bpb":
            best_t = min(ood, key=lambda k: ood[k].get("bpb", 1e9)) if ood else str(T_train)
            print(
                f"  [SUMMARY {task} | {var_key} | s={seed} | lr={chosen_lr:.1e}] "
                f"ID PPL={id_t['ppl']:.2f} BPB={id_t.get('bpb', float('nan')):.4f} | "
                f"OOD@T{T_train} BPB={t8.get('bpb', float('nan')):.4f} | "
                f"best@T{best_t} BPB={ood.get(best_t, {}).get('bpb', float('nan')):.4f} | "
                f"VRAM={rec['training']['peak_vram_mb']:.1f}MB"
            )
        else:
            best_t = max(ood, key=lambda k: ood[k].get("acc", -1.0)) if ood else str(T_train)
            print(
                f"  [SUMMARY {task} | {var_key} | s={seed} | lr={chosen_lr:.1e}] "
                f"ID Acc={id_t['acc']*100:.2f}% | OOD@T{T_train}={t8.get('acc', 0.0)*100:.2f}% | "
                f"best@T{best_t}={ood.get(best_t, {}).get('acc', 0.0)*100:.2f}% | "
                f"T64={t64.get('acc', 0.0)*100:.2f}% | VRAM={rec['training']['peak_vram_mb']:.1f}MB"
            )
        run_records.append(rec)

    return {"task": task, "variant": var_key, "chosen_lr": chosen_lr, "lr_sweep": sweep_results, "runs": run_records}


def main() -> None:
    parser = argparse.ArgumentParser(description="Track D Gen-3 v3.1 (HyperOrtho-RT) Protocol Runner")
    parser.add_argument("--task", type=str, default="all", help="Task name, comma-separated list, or 'all'")
    parser.add_argument(
        "--variant",
        type=str,
        default="hyper_ortho_rt",
        help="Variant name, comma-separated list, or 'all_ablations'",
    )
    parser.add_argument("--tier", type=str, default="3m", choices=list(TIER_SPECS.keys()))
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-sweep", action="store_true")
    parser.add_argument("--lr-grid", type=str, default=",".join(str(x) for x in LR_GRID))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sweep-steps", type=int, default=600)
    parser.add_argument("--T-train", type=int, default=8)
    parser.add_argument("--fixed-depth", action="store_true", help="Disable LogNormal-Poisson randomized depth")
    parser.add_argument("--eval-T", type=str, default=",".join(str(x) for x in DEFAULT_T_EVAL))
    parser.add_argument("--k-train", type=int, default=None, help="Override K_train (default: 2)")
    parser.add_argument("--k-eval", type=int, default=None, help="Override K_eval (default: 1 on LM, 2 otherwise)")
    parser.add_argument("--eval-K", type=str, default=None, help="Optional comma-separated K list for 2D (K,T) Pareto eval")
    parser.add_argument("--tag", type=str, default="gen3_v31_track_d")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--save-final-ckpt", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.task.strip().lower() == "all":
        tasks = list(ALL_TASKS)
    else:
        tasks = [t.strip() for t in args.task.split(",") if t.strip()]
        for t in tasks:
            if t not in TASK_PROTOCOLS:
                raise ValueError(f"Unknown task '{t}'; valid: {ALL_TASKS}")

    v_raw = args.variant.strip().lower()
    if v_raw == "all_ablations":
        variants = ["hyper_ortho_rt"] + list(ABLATION_VARIANTS)
    else:
        variants = [_resolve_variant(v) for v in args.variant.split(",") if v.strip()]

    randomize_depth = not args.fixed_depth
    if args.dry_run:
        run_dry_checks(
            tasks=tasks,
            variants=variants,
            tier=args.tier,
            T_train=args.T_train,
            randomize_depth=randomize_depth,
            tag=args.tag,
            k_train=args.k_train,
            k_eval=args.k_eval,
        )
        return

    seeds = _parse_int_list(args.seeds)
    eval_depths = _parse_int_list(args.eval_T)
    lr_grid = _parse_float_list(args.lr_grid)
    eval_K = _parse_int_list(args.eval_K) if args.eval_K else None

    all_out: List[Dict[str, Any]] = []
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
                tag=args.tag,
                results_dir=args.results_dir,
                save_ckpt=args.save_ckpt,
                save_final_ckpt=args.save_final_ckpt,
            )
            all_out.append(res)

    print(f"\nCompleted {len(all_out)} Track D Gen-3 v3.1 (HyperOrtho-RT) task/variant runs under tag='{args.tag}'.")


if __name__ == "__main__":
    main()
