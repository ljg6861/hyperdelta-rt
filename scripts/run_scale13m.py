"""Crown-Jewel 4x Scale-Up Runner (`13m` tier, ~12.85M-13.05M non-embed params).

Evaluates `standard_iso_param (13m)`, `huginn (13m)`, and `hyper_delta_v22 (13m)` under
100% identical protocol conditions on:
  1. `csp_sudoku` (`id_test = 4588113e`, + 2D `(K=1..16 x T=8..64)` X-Ray on `hyper_delta_v22`)
  2. `language_modeling` (`id_test = 30abd775`, ID-256 & OOD-512, native `K=2, tau=0.25`)

CRITICAL ISOLATION & SAFETY:
- ALL JSONLs are written strictly to `results/scale13m/` (and checkpoints to
  `results/scale13m/checkpoints/`), keeping `results/*.jsonl` 100% pure `3m`.
- Enforces identical effective batch size & token budget across ALL 3 `13m` models per task
  (e.g., if microbatch is halved with `grad_accum_steps` doubled to stay <= 3600 MB alloc,
  every model on that task uses that exact same microbatch/accum configuration).
- Includes `--smoke-vram` worst-case `T=16` training + `T=64` / `(K=16,T=64)` eval VRAM audit.
- Clean automatic `.gpu.lock` retry for multi-agent GPU sharing.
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
    build_baseline_model,
    load_protocol_splits,
    make_protocol_train_config,
)
from scripts.run_hyper_delta_v22 import build_hyper_delta_v22_model
from src.common import BaseModel, TaskSpec, seed_everything
from src.gpu_lock import clear_cuda_cache, get_peak_vram_mb, gpu_lock, reset_peak_vram
from src.metrics import estimate_flops
from src.models.hyper_delta_v22 import HyperDeltaV22
from src.trainer import _val_selection_score, evaluate_split, train_and_evaluate

CANONICAL_ID_HASHES: Dict[str, str] = {
    "csp_sudoku": "4588113e",
    "language_modeling": "30abd775",
}

DEFAULT_MODELS: Tuple[str, ...] = ("standard_iso_param", "huginn", "hyper_delta_v22")
DEFAULT_TASKS: Tuple[str, ...] = ("csp_sudoku", "language_modeling")
DEFAULT_RESULTS_DIR = "results/scale13m"


def _parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _call_with_lock_retry(fn, label: str, max_retries: int = 24):
    """Cleanly retry on `.gpu.lock` TimeoutError during multi-agent GPU sharing."""
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except TimeoutError as exc:
            if attempt >= max_retries:
                raise
            print(
                f"[scale13m gpu_lock retry {attempt}/{max_retries} for {label}] {exc}; re-queuing in 5s...",
                flush=True,
            )
            time.sleep(5.0)
    raise RuntimeError("Unreachable")


def build_13m_model(
    task_name: str,
    model_key: str,
    task_spec: TaskSpec,
    T_train: int = DEFAULT_T_TRAIN,
) -> Tuple[BaseModel, Dict[str, Any]]:
    if model_key == "hyper_delta_v22":
        return build_hyper_delta_v22_model(
            task_name=task_name,
            task_spec=task_spec,
            tier="13m",
            T_train=T_train,
            variant="hyper_delta_v22",
            randomize_depth=True,
        )
    if model_key in ("standard_iso_param", "huginn"):
        return build_baseline_model(
            model_key=model_key,
            task_spec=task_spec,
            tier="13m",
            T_train=T_train,
        )
    raise ValueError(f"Unsupported 13m model_key '{model_key}'. Choose from {DEFAULT_MODELS}.")


def make_13m_train_config(
    task_name: str,
    model_key: str,
    seed: int,
    lr: float,
    steps_override: Optional[int],
    eval_depths: Sequence[int],
    T_train: int,
    tag: str,
    results_dir: str,
    batch_size_override: Optional[int],
    grad_accum_override: Optional[int],
    eval_batch_size_override: Optional[int],
    lock_owner: str,
    force_fixed_T_train: Optional[int] = None,
    verbose: bool = True,
):
    tcfg = make_protocol_train_config(
        task_name=task_name,
        model_name=model_key,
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
    # Match exact randomized-depth protocol for both Huginn and HyperDelta-RT v2.2
    if force_fixed_T_train is not None:
        tcfg.T_train = int(force_fixed_T_train) if model_key != "standard_iso_param" else int(T_train)
    elif model_key in ("huginn", "hyper_delta_v22"):
        tcfg.T_train = None

    if batch_size_override is not None:
        tcfg.batch_size = int(batch_size_override)
    if grad_accum_override is not None:
        tcfg.grad_accum_steps = int(grad_accum_override)
    if eval_batch_size_override is not None:
        tcfg.eval_batch_size = int(eval_batch_size_override)
    elif batch_size_override is not None:
        tcfg.eval_batch_size = int(batch_size_override)

    # Sanity-check effective batch size parity against protocol
    proto = TASK_PROTOCOLS[task_name]
    proto_eff = int(proto["batch_size"]) * int(proto["grad_accum_steps"])
    actual_eff = int(tcfg.batch_size) * int(tcfg.grad_accum_steps)
    if actual_eff != proto_eff:
        raise ValueError(
            f"[{task_name} | {model_key}] Effective batch size mismatch: "
            f"bs({tcfg.batch_size}) * accum({tcfg.grad_accum_steps}) = {actual_eff} != protocol {proto_eff}"
        )
    return tcfg


def _verify_canonical_hash(task_name: str, splits, dataset_seed: int) -> str:
    id_hash = str(splits.manifest.get("split_hashes", {}).get("id_test", ""))
    if dataset_seed == 42 and task_name in CANONICAL_ID_HASHES:
        exp = CANONICAL_ID_HASHES[task_name]
        if not id_hash.startswith(exp):
            raise AssertionError(
                f"[{task_name}] id_test hash mismatch: got {id_hash[:12]}, expected prefix {exp}"
            )
    return id_hash[:8]


def run_dry_check(tasks: Sequence[str], models: Sequence[str], T_train: int) -> None:
    print(f"\n{'='*110}")
    print(f"  13M SCALE-UP DRY-RUN PARITY CHECK (ref_non_embed={TIER_SPECS['13m']['ref_non_embed_params']:,})")
    print(f"{'='*110}")
    for task in tasks:
        proto = TASK_PROTOCOLS[task]
        small_ov: Dict[str, Any] = {}
        if proto["builder"] == "csp_sudoku":
            small_ov = {"grid_size": 6, "n_train": 16, "n_val": 8, "n_test": 8, "n_ood_hard": 8, "use_cache": False}
        elif proto["builder"] == "language_modeling":
            small_ov = {"max_train_chunks": 32, "max_val_chunks": 8, "max_test_chunks": 8, "max_ood_chunks": 8}
        splits = load_protocol_splits(task, seed=42, dataset_overrides=small_ov)
        rep_len = min(256, max(16, int(np.mean([len(r.input_ids) for r in splits.train.records[:32]]))))
        print(f"\nTask: {task:22s} (causal={splits.task_spec.is_causal}, V={splits.task_spec.vocab_size}, rep_L={rep_len})")
        for mkey in models:
            model, meta = build_13m_model(task, mkey, splits.task_spec, T_train=T_train)
            fl = estimate_flops(
                model,
                batch_size=1,
                seq_len=rep_len,
                num_steps=T_train if model.supports_variable_steps else None,
                device=torch.device("cpu"),
            )
            print(
                f"  [OK] {mkey:20s} total={meta['total_params']:10,d} "
                f"non_emb={meta['non_embed_params']:10,d} ({meta['rel_diff_vs_ref']:+6.2%}) "
                f"fwd@T{T_train}={fl['forward_flops_per_example']/1e9:7.3f} GF"
            )
    print("\nALL 13M DRY-RUN PARITY CHECKS PASSED!")


def run_smoke_vram(
    tasks: Sequence[str],
    models: Sequence[str],
    sudoku_bs: int,
    sudoku_accum: int,
    lm_bs: int,
    lm_accum: int,
    T_train: int = DEFAULT_T_TRAIN,
    dataset_seed: int = 42,
    vram_target_alloc_mb: float = 3600.0,
    vram_target_res_mb: float = 4200.0,
) -> Dict[str, Tuple[int, int]]:
    """5-step worst-case (T=16 train + T=64 / K=16 eval) GPU bf16 VRAM audit under ONE outer GPULock.

    Automatically tests progressively smaller microbatches (keeping effective batch size identical)
    until ALL 3 models on a task stay strictly <= vram_target_alloc_mb / vram_target_res_mb.
    Returns `{task: (chosen_bs, chosen_accum)}`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA required for --smoke-vram"
    tmp_dir = str(PROJECT_ROOT / DEFAULT_RESULTS_DIR / "_smoke_tmp")

    # Preload splits on CPU BEFORE acquiring .gpu.lock so the GPU lock is only held for ~25s total!
    loaded_splits = {}
    for task in tasks:
        sp = load_protocol_splits(task, seed=dataset_seed)
        h8 = _verify_canonical_hash(task, sp, dataset_seed)
        loaded_splits[task] = (sp, h8)

    chosen_cfg: Dict[str, Tuple[int, int]] = {}

    def _run_all_under_single_lock() -> None:
        with gpu_lock(owner="architect-c-13m-smoke", timeout_s=1800.0, max_vram_gb=4.5):
            try:
                print(f"\n{'='*110}")
                print(
                    f"  13M WORST-CASE VRAM SMOKE AUDIT (SINGLE LOCK, T_train_worst=16, 5 steps, "
                    f"target <= {vram_target_alloc_mb:.0f}/{vram_target_res_mb:.0f} MB)"
                )
                print(f"{'='*110}", flush=True)

                for task in tasks:
                    splits, h8 = loaded_splits[task]
                    if task == "csp_sudoku":
                        candidates = [(sudoku_bs, sudoku_accum)]
                        if sudoku_bs > 32:
                            candidates.append((sudoku_bs // 2, sudoku_accum * 2))
                        if sudoku_bs > 16:
                            candidates.append((16, (sudoku_bs * sudoku_accum) // 16))
                    else:
                        candidates = [(lm_bs, lm_accum)]
                        if lm_bs > 8:
                            candidates.append((lm_bs // 2, lm_accum * 2))
                        if lm_bs > 4:
                            candidates.append((4, (lm_bs * lm_accum) // 4))

                    locked_pair: Optional[Tuple[int, int]] = None
                    for bs, acc in candidates:
                        print(f"\nTask: {task} (id_test={h8}, trying bs={bs}, accum={acc}, eff_bs={bs*acc})", flush=True)
                        all_ok = True
                        for mkey in models:
                            seed_everything(42)
                            model, _ = build_13m_model(task, mkey, splits.task_spec, T_train=T_train)
                            worst_T = 16 if mkey in ("huginn", "hyper_delta_v22") else T_train
                            eval_T_smoke = (64,) if mkey != "standard_iso_param" else (1,)
                            tcfg = make_13m_train_config(
                                task_name=task,
                                model_key=mkey,
                                seed=42,
                                lr=1e-3,
                                steps_override=5,
                                eval_depths=eval_T_smoke,
                                T_train=T_train,
                                tag="smoke13m",
                                results_dir=tmp_dir,
                                batch_size_override=bs,
                                grad_accum_override=acc,
                                eval_batch_size_override=bs,
                                lock_owner="architect-c-13m-smoke",
                                force_fixed_T_train=worst_T,
                                verbose=False,
                            )
                            # Already holding outer gpu_lock; disable inner re-acquisition!
                            tcfg.use_gpu_lock = False
                            t0 = time.perf_counter()
                            try:
                                rec = train_and_evaluate(model, splits, tcfg)
                                dt = time.perf_counter() - t0
                                alloc_mb = rec["training"]["peak_vram_mb"]
                                res_mb = rec["training"]["peak_reserved_vram_mb"]
                                div = rec["training"]["diverged"]
                                ok = (alloc_mb <= vram_target_alloc_mb) and (res_mb <= vram_target_res_mb) and (not div)
                                status = "PASS" if ok else "OVER_TARGET"
                                print(
                                    f"  [{status:11s}] {mkey:20s} (worst_T={worst_T:2d}) "
                                    f"alloc={alloc_mb:6.1f} MB | res={res_mb:6.1f} MB | div={div} | {dt:.1f}s",
                                    flush=True,
                                )
                                if not ok:
                                    all_ok = False
                            except (RuntimeError, AssertionError) as exc:
                                dt = time.perf_counter() - t0
                                print(f"  [OVER/ERR   ] {mkey:20s} ({exc}) | {dt:.1f}s", flush=True)
                                all_ok = False
                                clear_cuda_cache()

                            # Also verify worst-case 2D (K=16, T=64) eval VRAM for HyperDelta-RT v2.2 on Sudoku
                            if all_ok and task == "csp_sudoku" and isinstance(model, HyperDeltaV22):
                                clear_cuda_cache()
                                reset_peak_vram()
                                model.to(device).eval()
                                orig_k = model.k_eval
                                model.k_eval = 16
                                bs_2d = max(4, min(bs, 16))
                                r2d = evaluate_split(
                                    model,
                                    splits.ood_tests["ood_hard"],
                                    batch_size=bs_2d,
                                    device=device,
                                    num_steps=64,
                                    use_amp=True,
                                    amp_dtype=torch.bfloat16,
                                    pad_token_id=splits.task_spec.pad_token_id,
                                )
                                model.k_eval = orig_k
                                pv = get_peak_vram_mb()
                                clear_cuda_cache()
                                ok_2d = (pv["allocated_mb"] <= vram_target_alloc_mb) and (
                                    pv["reserved_mb"] <= vram_target_res_mb
                                )
                                print(
                                    f"  [2D K=16,T=64] hyper_delta_v22 (bs_eval={bs_2d}) "
                                    f"alloc={pv['allocated_mb']:6.1f} MB | res={pv['reserved_mb']:6.1f} MB | "
                                    f"{r2d['ms_per_ex']:.2f} ms/ex | ok={ok_2d}",
                                    flush=True,
                                )
                                if not ok_2d:
                                    all_ok = False

                            del model
                            clear_cuda_cache()
                            if not all_ok:
                                break

                        if all_ok:
                            locked_pair = (bs, acc)
                            print(f"  --> LOCKED IDENTICAL 13m CONFIG FOR {task}: bs={bs}, accum={acc} (eff_bs={bs*acc})", flush=True)
                            break

                    if locked_pair is None:
                        raise RuntimeError(f"Could not find safe 13m microbatch for {task} under {vram_target_alloc_mb} MB!")
                    chosen_cfg[task] = locked_pair
            finally:
                clear_cuda_cache()

    _call_with_lock_retry(_run_all_under_single_lock, label="smoke13m_all")

    # Clean up smoke temp folder so results/scale13m stays 100% pure
    smoke_path = Path(tmp_dir)
    if smoke_path.exists():
        for p in smoke_path.glob("*"):
            p.unlink()
        smoke_path.rmdir()
    print(f"\n13M VRAM SMOKE AUDIT COMPLETE! Locked configs: {chosen_cfg}", flush=True)
    return chosen_cfg


def run_2d_kt_eval_13m(
    model: HyperDeltaV22,
    splits,
    k_grid: Sequence[int],
    t_grid: Sequence[int],
    base_eval_bs: int,
    lock_owner: str = "architect-c-13m-2d",
) -> Dict[str, Any]:
    """Evaluate 13m HyperDelta-RT v2.2 across 2D (K, T) Pareto grid under GPULock."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid_res: Dict[str, Any] = {}
    orig_k_eval = model.k_eval

    def _inner() -> None:
        model.to(device).eval()
        for k_val in k_grid:
            k_key = f"K{k_val}"
            grid_res[k_key] = {}
            model.k_eval = int(k_val)
            # Keep peak eval VRAM super safe across K=1..16 at d=512
            if k_val >= 16:
                bs_eff = max(4, min(base_eval_bs, 16))
            elif k_val >= 8:
                bs_eff = max(4, min(base_eval_bs, 24))
            else:
                bs_eff = base_eval_bs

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
                    f"  [13m 2D K={k_val:2d}, T={t_val:2d}] OOD Acc={macro_acc*100:6.2f}% | "
                    f"{macro_fl/1e9:7.2f} GF/ex | {macro_ms:6.2f} ms/ex",
                    flush=True,
                )
        model.k_eval = orig_k_eval

    def _locked():
        with gpu_lock(owner=lock_owner, timeout_s=1800.0, max_vram_gb=4.5):
            try:
                _inner()
            finally:
                clear_cuda_cache()

    _call_with_lock_retry(_locked, label=f"2d_eval_13m({lock_owner})")
    return grid_res


def run_task_model_13m(
    task: str,
    model_key: str,
    seed: int,
    dataset_seed: int,
    lr_sweep: bool,
    lr_grid: Sequence[float],
    fixed_lr: float,
    steps_override: Optional[int],
    sweep_steps: int,
    T_train: int,
    eval_depths: Sequence[int],
    batch_size_override: Optional[int],
    grad_accum_override: Optional[int],
    eval_batch_size_override: Optional[int],
    tag: str,
    results_dir: str,
    save_ckpt: bool,
    eval_2d_sudoku: bool,
    eval_K: Sequence[int],
    eval_2d_T: Sequence[int],
) -> Dict[str, Any]:
    splits = load_protocol_splits(task, seed=dataset_seed)
    h8 = _verify_canonical_hash(task, splits, dataset_seed)
    chosen_lr = float(fixed_lr)
    sweep_results: List[Dict[str, Any]] = []

    if lr_sweep:
        best_score = -1e18
        for cand_lr in lr_grid:
            seed_everything(seed)
            model_sw, _ = build_13m_model(task, model_key, splits.task_spec, T_train=T_train)
            tcfg = make_13m_train_config(
                task_name=task,
                model_key=model_key,
                seed=seed,
                lr=cand_lr,
                steps_override=sweep_steps,
                eval_depths=(T_train,) if model_key != "standard_iso_param" else (1,),
                T_train=T_train,
                tag=f"{tag}_lrsweep",
                results_dir=results_dir,
                batch_size_override=batch_size_override,
                grad_accum_override=grad_accum_override,
                eval_batch_size_override=eval_batch_size_override,
                lock_owner=f"architect-c-13m-sw-{model_key}",
                verbose=True,
            )
            rec = _call_with_lock_retry(
                lambda: train_and_evaluate(model_sw, splits, tcfg),
                label=f"13m_lrsweep({task},{model_key},lr={cand_lr:.0e})",
            )
            val_m = rec["eval"]["id_val"]
            sc = _val_selection_score(val_m, splits.task_spec.primary_metric)
            sweep_results.append(
                {
                    "lr": cand_lr,
                    "id_val": val_m,
                    "score": sc,
                    "diverged": rec["training"]["diverged"],
                    "peak_vram_mb": rec["training"]["peak_vram_mb"],
                }
            )
            if not rec["training"]["diverged"] and sc > best_score:
                best_score = sc
                chosen_lr = float(cand_lr)
        print(
            f"[13m | {task} | {model_key} | id_test={h8}] LR sweep selected lr={chosen_lr:.1e} (strictly on id_val)",
            flush=True,
        )

    seed_everything(seed)
    model, meta = build_13m_model(task, model_key, splits.task_spec, T_train=T_train)
    eff_eval_depths = eval_depths if model.supports_variable_steps else (1,)
    tcfg = make_13m_train_config(
        task_name=task,
        model_key=model_key,
        seed=seed,
        lr=chosen_lr,
        steps_override=steps_override,
        eval_depths=eff_eval_depths,
        T_train=T_train,
        tag=tag,
        results_dir=results_dir,
        batch_size_override=batch_size_override,
        grad_accum_override=grad_accum_override,
        eval_batch_size_override=eval_batch_size_override,
        lock_owner=f"architect-c-13m-{model_key}",
        verbose=True,
    )
    rec = _call_with_lock_retry(
        lambda: train_and_evaluate(model, splits, tcfg),
        label=f"13m_train({task},{model_key},s={seed})",
    )
    rec["scale13m_meta"] = meta

    if save_ckpt and not rec["training"]["diverged"]:
        ckpt_dir = Path(results_dir)
        if not ckpt_dir.is_absolute():
            ckpt_dir = PROJECT_ROOT / ckpt_dir
        ckpt_dir = ckpt_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{tag}_{task}_{model_key}_lr{chosen_lr:.0e}_s{seed}.pt"
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_config": rec["model"]["config"],
                "model_key": model_key,
                "tier": "13m",
                "num_layers": getattr(model, "num_layers", None),
                "meta": meta,
                "chosen_lr": chosen_lr,
                "seed": seed,
                "dataset_seed": dataset_seed,
                "split_hashes": dict(splits.manifest.get("split_hashes", {})),
                "task": task,
            },
            ckpt_path,
        )
        rec["checkpoint_path"] = str(ckpt_path)
        print(f"  [13m CKPT SAVED] {ckpt_path}", flush=True)

    if eval_2d_sudoku and task == "csp_sudoku" and isinstance(model, HyperDeltaV22) and not rec["training"]["diverged"]:
        grid_res = run_2d_kt_eval_13m(
            model,
            splits,
            k_grid=eval_K,
            t_grid=eval_2d_T,
            base_eval_bs=int(tcfg.eval_batch_size),
            lock_owner="architect-c-13m-hdv22-2d",
        )
        rec["eval"]["grid_2d_KT"] = grid_res
        grid_path = Path(rec["jsonl_path"]).with_name(f"{tag}_{task}_{model_key}_2d_grid.jsonl")
        with open(grid_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": rec["run_id"], "grid_2d_KT": grid_res}) + "\n")

    id_t = rec["eval"]["id_test"]
    ood = rec["eval"]["ood_by_T"]
    vram_a = rec["training"]["peak_vram_mb"]
    vram_r = rec["training"]["peak_reserved_vram_mb"]
    if splits.task_spec.primary_metric == "bpb":
        t_ref = str(T_train) if str(T_train) in ood else "1"
        t_ref_m = ood.get(t_ref, {})
        t16_m = ood.get("16", t_ref_m)
        t64_m = ood.get("64", t_ref_m)
        print(
            f"  [13M SUMMARY {task} | {model_key:18s} | lr={chosen_lr:.0e} | {meta['non_embed_params']/1e6:.2f}M] "
            f"ID-256 PPL={id_t['ppl']:.3f} (BPB={id_t.get('bpb', float('nan')):.4f}) | "
            f"OOD-512@T{t_ref} PPL={t_ref_m.get('ppl', float('nan')):.3f} (BPB={t_ref_m.get('bpb', float('nan')):.4f}) | "
            f"T16={t16_m.get('ppl', float('nan')):.3f} | T64={t64_m.get('ppl', float('nan')):.3f} | "
            f"VRAM={vram_a:.1f}/{vram_r:.1f}MB",
            flush=True,
        )
    else:
        t_ref = str(T_train) if str(T_train) in ood else "1"
        t_ref_m = ood.get(t_ref, {})
        best_t = max(ood, key=lambda k: ood[k].get("acc", -1.0)) if ood else t_ref
        t64_m = ood.get("64", t_ref_m)
        print(
            f"  [13M SUMMARY {task} | {model_key:18s} | lr={chosen_lr:.0e} | {meta['non_embed_params']/1e6:.2f}M] "
            f"ID={id_t['acc']*100:.2f}% | OOD@T{t_ref}={t_ref_m.get('acc', 0.0)*100:.2f}% | "
            f"Best@T{best_t}={ood.get(best_t, {}).get('acc', 0.0)*100:.2f}% | "
            f"T64={t64_m.get('acc', 0.0)*100:.2f}% | VRAM={vram_a:.1f}/{vram_r:.1f}MB",
            flush=True,
        )

    return {
        "task": task,
        "model_key": model_key,
        "tier": "13m",
        "chosen_lr": chosen_lr,
        "lr_sweep": sweep_results,
        "record": rec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="13m Tier 4x Scale-Up Runner (strictly isolated to results/scale13m/)")
    parser.add_argument("--tasks", type=str, default=",".join(DEFAULT_TASKS))
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-seed", type=int, default=42)
    parser.add_argument("--lr-sweep", action="store_true")
    parser.add_argument("--lr-grid", type=str, default=",".join(str(x) for x in LR_GRID))
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sweep-steps", type=int, default=600)
    parser.add_argument("--T-train", type=int, default=DEFAULT_T_TRAIN)
    parser.add_argument("--eval-T", type=str, default=",".join(str(x) for x in DEFAULT_T_EVAL))
    parser.add_argument("--sudoku-bs", type=int, default=64)
    parser.add_argument("--sudoku-accum", type=int, default=1)
    parser.add_argument("--lm-bs", type=int, default=16)
    parser.add_argument("--lm-accum", type=int, default=2)
    parser.add_argument("--eval-bs-override", type=int, default=None)
    parser.add_argument("--tag", type=str, default="scale13m")
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--eval-2d-sudoku", action="store_true")
    parser.add_argument("--eval-K", type=str, default="1,2,4,8,16")
    parser.add_argument("--eval-2d-T", type=str, default="8,16,32,64")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-vram", action="store_true")
    parser.add_argument("--auto-vram", action="store_true")
    args = parser.parse_args()

    # Enforce strict output isolation: NEVER write 13m results into root `results/`!
    res_norm = Path(args.results_dir).as_posix().rstrip("/")
    if res_norm in ("results", "./results") or res_norm.endswith("/results"):
        raise ValueError(
            f"Refusing to write 13m runs into root '{args.results_dir}'. "
            f"Use an isolated subdirectory such as '{DEFAULT_RESULTS_DIR}'!"
        )

    tasks = _parse_str_list(args.tasks)
    models = _parse_str_list(args.models)
    eval_depths = _parse_int_list(args.eval_T)
    lr_grid = _parse_float_list(args.lr_grid)
    eval_K = _parse_int_list(args.eval_K)
    eval_2d_T = _parse_int_list(args.eval_2d_T)

    if args.dry_run:
        run_dry_check(tasks, models, T_train=args.T_train)
        return

    task_bs_map: Dict[str, Tuple[int, int]] = {
        "csp_sudoku": (args.sudoku_bs, args.sudoku_accum),
        "language_modeling": (args.lm_bs, args.lm_accum),
    }

    if args.smoke_vram or args.auto_vram:
        task_bs_map.update(
            run_smoke_vram(
                tasks=tasks,
                models=models,
                sudoku_bs=args.sudoku_bs,
                sudoku_accum=args.sudoku_accum,
                lm_bs=args.lm_bs,
                lm_accum=args.lm_accum,
                T_train=args.T_train,
                dataset_seed=args.dataset_seed,
            )
        )
        if args.smoke_vram:
            return

    for task in tasks:
        bs, acc = task_bs_map[task]
        for mkey in models:
            run_task_model_13m(
                task=task,
                model_key=mkey,
                seed=args.seed,
                dataset_seed=args.dataset_seed,
                lr_sweep=args.lr_sweep,
                lr_grid=lr_grid,
                fixed_lr=args.lr,
                steps_override=args.steps,
                sweep_steps=args.sweep_steps,
                T_train=args.T_train,
                eval_depths=eval_depths,
                batch_size_override=bs,
                grad_accum_override=acc,
                eval_batch_size_override=args.eval_bs_override,
                tag=args.tag,
                results_dir=args.results_dir,
                save_ckpt=args.save_ckpt,
                eval_2d_sudoku=args.eval_2d_sudoku,
                eval_K=eval_K,
                eval_2d_T=eval_2d_T,
            )

    print(f"\nCompleted 13m scale-up runs under '{args.results_dir}'!", flush=True)


if __name__ == "__main__":
    main()
