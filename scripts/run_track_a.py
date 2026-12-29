"""Standardized Round 1 Experiment Runner for Track A (`RevOrtho-RT`).

Strictly aligned with `scripts/benchmark_protocol.py` and `docs/EVAL_PROTOCOL.md`:
- Imports `load_protocol_splits`, `make_protocol_train_config`, `assert_iso_param`,
  `LR_GRID=(3e-4, 1e-3, 3e-3)`, `DEFAULT_T_TRAIN=8`, `DEFAULT_T_EVAL=(1,2,4,8,16,32,64)`.
- Keeps `TrainConfig.T_train=None` during training so `RevOrthoRT` runs randomized
  LogNormal-Poisson horizon centered at `config.num_steps=8` (matching Huginn parity),
  while evaluating `id_val`/`id_test` at `T=8` and sweeping OOD across `eval_depths`.
- Supports full `RevOrtho-RT` and all Protocol Sec 4.3 iso-parameter ablation variants.
- Logs Protocol Sec 5 JSONL records to `results/round1_track_a_*.jsonl`.

Examples:
    # Verify exact iso-parameter parity across all 6 tasks without GPU training:
    .venv\\Scripts\\python.exe scripts\\run_track_a.py --task all --dry-run

    # Run Round 1 screening (3-point LR sweep on id_val + full training + T=1..64 OOD sweep):
    .venv\\Scripts\\python.exe scripts\\run_track_a.py --task s5_group --lr-sweep --sweep-steps 600 --seeds 42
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
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.metrics import compute_latent_diagnostics, estimate_flops
from src.models.rev_ortho_rt import RevOrthoRT
from src.trainer import _val_selection_score, train_and_evaluate
from src.benchmarks.base import make_collate_fn

VARIANT_KWARGS: Dict[str, Dict[str, Any]] = {
    "full": {
        "coupling_mode": "spherical_gated",
        "use_ortho": True,
        "use_reversible": True,
        "truncated_bptt_k": None,
        "use_anchor_kv": True,
        "use_vel_loss": True,
        "randomize_depth": True,
    },
    "pure_lie": {
        "coupling_mode": "pure_lie",
        "use_ortho": True,
        "use_reversible": True,
        "truncated_bptt_k": None,
        "use_anchor_kv": True,
        "use_vel_loss": True,
        "randomize_depth": True,
        "iso_param_ablation": True,
    },
    "no_ortho": {
        "coupling_mode": "spherical_gated",
        "use_ortho": False,
        "use_reversible": True,
        "truncated_bptt_k": None,
        "use_anchor_kv": True,
        "use_vel_loss": True,
        "randomize_depth": True,
        "iso_param_ablation": True,
    },
    "tbptt_k4": {
        "coupling_mode": "spherical_gated",
        "use_ortho": True,
        "use_reversible": True,
        "truncated_bptt_k": 4,
        "use_anchor_kv": True,
        "use_vel_loss": True,
        "randomize_depth": True,
    },
    "no_anchor_kv": {
        "coupling_mode": "spherical_gated",
        "use_ortho": True,
        "use_reversible": True,
        "truncated_bptt_k": None,
        "use_anchor_kv": False,
        "use_vel_loss": True,
        "randomize_depth": True,
        "iso_param_ablation": True,
    },
    "no_vel_loss": {
        "coupling_mode": "spherical_gated",
        "use_ortho": True,
        "use_reversible": True,
        "truncated_bptt_k": None,
        "use_anchor_kv": True,
        "use_vel_loss": False,
        "randomize_depth": True,
    },
    "fixed_depth_no_vel": {
        "coupling_mode": "spherical_gated",
        "use_ortho": True,
        "use_reversible": True,
        "truncated_bptt_k": None,
        "use_anchor_kv": True,
        "use_vel_loss": False,
        "randomize_depth": False,
    },
}


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def build_track_a_model(
    task_spec: TaskSpec,
    tier: str = "3m",
    T_train: int = DEFAULT_T_TRAIN,
    variant: str = "full",
    dropout: float = 0.0,
    adaptive_halt_tau: Optional[float] = None,
    checkpoint_every: int = 16,
) -> Tuple[RevOrthoRT, Dict[str, Any]]:
    """Construct an iso-parameter verified RevOrtho-RT model for `task_spec`."""
    if tier not in TIER_SPECS:
        raise ValueError(f"Unknown tier '{tier}'. Available: {list(TIER_SPECS)}")
    if variant not in VARIANT_KWARGS:
        raise ValueError(f"Unknown variant '{variant}'. Available: {list(VARIANT_KWARGS)}")

    t = TIER_SPECS[tier]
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
    )
    kw = dict(VARIANT_KWARGS[variant])
    kw["checkpoint_every"] = int(checkpoint_every)
    if adaptive_halt_tau is not None:
        kw["adaptive_halt_tau"] = float(adaptive_halt_tau)

    model = RevOrthoRT(cfg, **kw)
    pinfo = assert_iso_param(model, tier=tier, tol=0.03)
    meta = {
        "model_key": "rev_ortho_rt" if variant == "full" else f"rev_ortho_rt_{variant}",
        "variant": variant,
        "tier": tier,
        "is_iso_param": True,
        "total_params": pinfo["total_params"],
        "non_embed_params": pinfo["non_embed_params"],
        "rel_diff_vs_ref": pinfo["rel_diff_vs_ref"],
        "randomize_depth": model.randomize_depth,
        "checkpoint_every": model.checkpoint_every,
    }
    return model, meta


def run_dry_check(
    tasks: Sequence[str],
    variants: Sequence[str],
    tier: str,
    T_train: int,
    adaptive_halt_tau: Optional[float],
) -> None:
    """Verify exact iso-parameter parity, TrainConfig T_train=None, and FLOPs across all tasks."""
    print(f"\n{'='*98}")
    print(f"  TRACK A (RevOrtho-RT) DRY-RUN PARITY CHECK (tier={tier}, T_train={T_train})")
    print(f"{'='*98}")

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
        print(f"\nTask: {task} (vocab={splits.task_spec.vocab_size}, causal={splits.task_spec.is_causal}, rep_L={rep_len})")

        for variant in variants:
            model, meta = build_track_a_model(
                splits.task_spec,
                tier=tier,
                T_train=T_train,
                variant=variant,
                adaptive_halt_tau=adaptive_halt_tau,
            )
            tcfg = make_protocol_train_config(
                task_name=task,
                model_name=meta["model_key"],
                seed=42,
                lr=1e-3,
                T_train=T_train,
                tag="gen2_track_a",
                lock_owner="architect-a",
                verbose=False,
            )
            tcfg.T_train = None if model.randomize_depth else int(T_train)

            fl = estimate_flops(
                model,
                batch_size=1,
                seq_len=rep_len,
                num_steps=T_train,
                device=torch.device("cpu"),
            )
            print(
                f"  [OK] {meta['model_key']:28s} [ISO-PARAM] total={meta['total_params']:9,d} "
                f"non_emb={meta['non_embed_params']:9,d} ({meta['rel_diff_vs_ref']:+6.2%}) "
                f"cfg.T_train={str(tcfg.T_train):4s} fwd@T{T_train}={fl['forward_flops_per_example']/1e6:8.2f} MFLOPs "
                f"-> {tcfg.jsonl_name}"
            )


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
    eval_depths: Sequence[int],
    tag: str,
    results_dir: str,
    adaptive_halt_tau: Optional[float],
    checkpoint_every: int,
) -> Dict[str, Any]:
    """Run standardized 3-point LR sweep on id_val + seeded full protocol runs."""
    model_name = "rev_ortho_rt" if variant == "full" else f"rev_ortho_rt_{variant}"
    chosen_lr = float(fixed_lr)
    sweep_results: List[Dict[str, Any]] = []

    # 1. Protocol Sec 3.3 LR Sweep (strictly on id_val, seed=seeds[0])
    if lr_sweep:
        sweep_seed = int(seeds[0])
        splits_sw = load_protocol_splits(task, seed=sweep_seed)
        best_score = -1e18
        for cand_lr in lr_grid:
            seed_everything(sweep_seed)
            model_sw, _ = build_track_a_model(
                splits_sw.task_spec,
                tier=tier,
                T_train=T_train,
                variant=variant,
                adaptive_halt_tau=adaptive_halt_tau,
                checkpoint_every=checkpoint_every,
            )
            tcfg = make_protocol_train_config(
                task_name=task,
                model_name=model_name,
                seed=sweep_seed,
                lr=cand_lr,
                steps_override=sweep_steps,
                eval_depths=(T_train,),
                T_train=T_train,
                tag=f"{tag}_lrsweep",
                results_dir=results_dir,
                lock_owner="architect-a-sweep",
                verbose=True,
            )
            # CRITICAL: Keep T_train=None so randomized LogNormal-Poisson horizon runs during training!
            tcfg.T_train = None if model_sw.randomize_depth else int(T_train)

            rec = train_and_evaluate(model_sw, splits_sw, tcfg)
            val_m = rec["eval"]["id_val"]
            sc = _val_selection_score(val_m, splits_sw.task_spec.primary_metric)
            sweep_results.append(
                {
                    "lr": cand_lr,
                    "id_val": val_m,
                    "score": sc,
                    "diverged": rec["training"]["diverged"],
                }
            )
            if not rec["training"]["diverged"] and sc > best_score:
                best_score = sc
                chosen_lr = float(cand_lr)
        print(f"[{task} | {model_name}] LR sweep selected lr={chosen_lr:.1e} (strictly on id_val)")

    # 2. Full Seeded Runs at locked `chosen_lr`
    run_records: List[Dict[str, Any]] = []
    for seed in seeds:
        seed = int(seed)
        splits = load_protocol_splits(task, seed=seed)
        seed_everything(seed)
        model, meta = build_track_a_model(
            splits.task_spec,
            tier=tier,
            T_train=T_train,
            variant=variant,
            adaptive_halt_tau=adaptive_halt_tau,
            checkpoint_every=checkpoint_every,
        )
        tcfg = make_protocol_train_config(
            task_name=task,
            model_name=model_name,
            seed=seed,
            lr=chosen_lr,
            steps_override=steps_override,
            eval_depths=eval_depths,
            T_train=T_train,
            tag=tag,
            results_dir=results_dir,
            lock_owner="architect-a",
            verbose=True,
        )
        # CRITICAL: Keep T_train=None so randomized LogNormal-Poisson horizon runs during training!
        tcfg.T_train = None if model.randomize_depth else int(T_train)

        rec = train_and_evaluate(model, splits, tcfg)
        rec["track_a_meta"] = meta

        # Save best-on-id_val checkpoint + run compact T=64 mechanistic trajectory diagnostic (norm/erank/velocity/logit-lens)
        ckpt_dir = Path(results_dir)
        if not ckpt_dir.is_absolute():
            ckpt_dir = PROJECT_ROOT / ckpt_dir
        ckpt_dir = ckpt_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{tag}_{task}_{model_name}_s{seed}.pt"
        torch.save(
            {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta, "lr": chosen_lr},
            ckpt_path,
        )

        # Compact T=64 latent trajectory & velocity diagnostic on first batch of id_test and primary ood split
        diag_summary: Dict[str, Any] = {"ckpt_path": str(ckpt_path)}
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        collate = make_collate_fn(
            pad_token_id=splits.task_spec.pad_token_id, ignore_index=splits.task_spec.ignore_index
        )
        probe_splits = [("id_test", splits.id_test)]
        if splits.ood_tests:
            first_ood_name = next(iter(splits.ood_tests))
            probe_splits.append((first_ood_name, splits.ood_tests[first_ood_name]))

        with gpu_lock(owner="architect-a-diag"):
            model = model.to(dev)
            model.eval()
            is_lm = splits.task_spec.task_type == "lm"
            with torch.no_grad():
                for sname, ds in probe_splits:
                    max_probe = 16 if (is_lm or splits.task_spec.vocab_size > 1024 or splits.task_spec.max_seq_len > 256) else 64
                    n_probe = min(max_probe, len(ds))
                    batch = collate([ds[i] for i in range(n_probe)])
                    inp = batch["input_ids"].to(dev)
                    lbl = batch["labels"].to(dev)
                    am = batch["attention_mask"].to(dev)
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
                    ):
                        out64 = model(inp, num_steps=64, return_latents=True, attention_mask=am)
                    ld = compute_latent_diagnostics(out64.latents or [])
                    # Recover step velocities kappa from halt_probs (sigmoid((tau - kappa)/temp))
                    hp = out64.halt_probs.detach().float().clamp(1e-6, 1.0 - 1e-6)
                    tau_ref = model.adaptive_halt_tau if model.adaptive_halt_tau is not None else model.default_halt_tau
                    kappas = tau_ref - model.halt_temp * torch.log(hp / (1.0 - hp))  # [B, L, 64]
                    k_mean = kappas.mean(dim=(0, 1))  # [64]

                    # Logit-lens Wrong->Right vs Right->Wrong from T=1 and T=8 to T=64
                    valid = lbl != splits.task_spec.ignore_index
                    has_tgt = valid.any(dim=-1)

                    def _row_ok(logits_t: torch.Tensor) -> torch.Tensor:
                        preds = logits_t.argmax(dim=-1)
                        corr = (preds == lbl) & valid
                        return (corr | (~valid)).all(dim=-1) & has_tgt

                    def _tok_ok_and_ppl(logits_t: torch.Tensor) -> Tuple[torch.Tensor, float]:
                        preds = logits_t.argmax(dim=-1)
                        corr = (preds == lbl) & valid
                        loss_t = torch.nn.functional.cross_entropy(
                            logits_t.float().reshape(-1, logits_t.shape[-1]),
                            lbl.reshape(-1),
                            ignore_index=splits.task_spec.ignore_index,
                        ).item()
                        return corr, float(np.exp(min(loss_t, 20.0)))

                    with torch.amp.autocast(
                        device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
                    ):
                        logits_1 = model.readout_from_latent(out64.latents[1], attention_mask=am)
                        logits_8 = model.readout_from_latent(out64.latents[8], attention_mask=am)
                        logits_64 = out64.logits

                    if is_lm:
                        ok_1, ppl_1 = _tok_ok_and_ppl(logits_1)
                        ok_8, ppl_8 = _tok_ok_and_ppl(logits_8)
                        ok_64, ppl_64 = _tok_ok_and_ppl(logits_64)
                        w2r_1_64 = int((valid & (~ok_1) & ok_64).sum().item())
                        r2w_1_64 = int((valid & ok_1 & (~ok_64)).sum().item())
                        w2r_8_64 = int((valid & (~ok_8) & ok_64).sum().item())
                        r2w_8_64 = int((valid & ok_8 & (~ok_64)).sum().item())
                        extra_ll = {
                            "tok_w2r_1_to_64": w2r_1_64,
                            "tok_r2w_1_to_64": r2w_1_64,
                            "tok_w2r_8_to_64": w2r_8_64,
                            "tok_r2w_8_to_64": r2w_8_64,
                            "n_valid_toks": int(valid.sum().item()),
                            "probe_ppl_t1": round(ppl_1, 3),
                            "probe_ppl_t8": round(ppl_8, 3),
                            "probe_ppl_t64": round(ppl_64, 3),
                        }
                    else:
                        ok_1 = _row_ok(logits_1)
                        ok_8 = _row_ok(logits_8)
                        ok_64 = _row_ok(logits_64)
                        extra_ll = {
                            "w2r_1_to_64": int(((~ok_1) & ok_64).sum().item()),
                            "r2w_1_to_64": int((ok_1 & (~ok_64)).sum().item()),
                            "w2r_8_to_64": int(((~ok_8) & ok_64).sum().item()),
                            "r2w_8_to_64": int((ok_8 & (~ok_64)).sum().item()),
                        }

                    diag_summary[sname] = {
                        "norm_ratio_64": round(ld["norm_ratio_last_to_first"], 4),
                        "max_merged_norm": round(ld["max_norm"], 3),
                        "min_erank": round(ld["min_effective_rank"], 2),
                        "u_norm_init": round(out64.metrics.get("u_norm_init", 0.0), 2),
                        "u_norm_final": round(out64.metrics.get("u_norm_final", 0.0), 2),
                        "v_norm_init": round(out64.metrics.get("v_norm_init", 0.0), 2),
                        "v_norm_final": round(out64.metrics.get("v_norm_final", 0.0), 2),
                        "kappa_t1": round(float(k_mean[0].item()), 4),
                        "kappa_t8": round(float(k_mean[7].item()), 4),
                        "kappa_t16": round(float(k_mean[15].item()), 4),
                        "kappa_t64": round(float(k_mean[63].item()), 4),
                        **extra_ll,
                        "n_probe": n_probe,
                    }
                    del out64, logits_1, logits_8, logits_64, inp, lbl, am
                    clear_cuda_cache()
            clear_cuda_cache()

        rec["track_a_diagnostics"] = diag_summary
        print(f"[{task} | {model_name} | s{seed}] T=64 Diagnostics: {diag_summary}")
        run_records.append(rec)

    return {
        "task": task,
        "variant": variant,
        "model": model_name,
        "tier": tier,
        "chosen_lr": chosen_lr,
        "lr_sweep": sweep_results,
        "seeds": list(seeds),
        "records": run_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardized Round 1 Runner for Track A (RevOrtho-RT)")
    parser.add_argument(
        "--task",
        type=str,
        default="s5_group",
        help=f"Task name, comma-list, or 'all'. Available: {list(TASK_PROTOCOLS)}",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="full",
        help=f"Variant name, comma-list, or 'all'. Available: {list(VARIANT_KWARGS)}",
    )
    parser.add_argument("--tier", type=str, default="3m", choices=["3m", "13m"])
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate when --lr-sweep is off")
    parser.add_argument("--lr-sweep", action="store_true", help="Run 3-point LR sweep on id_val first")
    parser.add_argument("--lr-grid", type=str, default=",".join(str(x) for x in LR_GRID))
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated random seeds")
    parser.add_argument("--steps", type=int, default=None, help="Override full training max_steps")
    parser.add_argument("--sweep-steps", type=int, default=600, help="Steps per candidate during --lr-sweep")
    parser.add_argument("--T-train", type=int, default=DEFAULT_T_TRAIN)
    parser.add_argument("--eval-T", type=str, default=",".join(str(x) for x in DEFAULT_T_EVAL))
    parser.add_argument("--tag", type=str, default="gen2_track_a")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--adaptive-halt-tau", type=float, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    parser.add_argument("--save-ckpt", action="store_true", help="Save best-on-id_val checkpoint (always saved)")
    parser.add_argument("--dry-run", action="store_true", help="Verify iso-param parity & FLOPs without training")
    args = parser.parse_args()

    tasks = list(TASK_PROTOCOLS.keys()) if args.task == "all" else [t.strip() for t in args.task.split(",") if t.strip()]
    variants = (
        list(VARIANT_KWARGS.keys())
        if args.variant == "all"
        else [v.strip() for v in args.variant.split(",") if v.strip()]
    )
    seeds = _parse_int_list(args.seeds)
    eval_depths = _parse_int_list(args.eval_T)
    lr_grid = _parse_float_list(args.lr_grid)

    if args.dry_run:
        run_dry_check(
            tasks=tasks,
            variants=variants,
            tier=args.tier,
            T_train=args.T_train,
            adaptive_halt_tau=args.adaptive_halt_tau,
        )
        return

    all_summaries: List[Dict[str, Any]] = []
    for task in tasks:
        for variant in variants:
            res = run_task_variant(
                task=task,
                variant=variant,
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
                adaptive_halt_tau=args.adaptive_halt_tau,
                checkpoint_every=args.checkpoint_every,
            )
            all_summaries.append(res)

    print(f"\nCompleted {len(all_summaries)} Track A task/variant entries under tag='{args.tag}'.")


if __name__ == "__main__":
    main()
