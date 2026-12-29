"""External Reasoning Benchmarks Runner (HRM/TRM Leaderboards) (`#414`: Sudoku-Extreme & Maze-30x30).

Strictly isolated to `results/reasoning_benchmarks/` and `results/reasoning_benchmarks/checkpoints/`.
Supports:
- `sudoku_extreme` (`sapientinc/sudoku-extreme`, 9x9, `N=81`, `bidir_local_window=96`)
- `maze_30x30` (`sapientinc/maze-30x30-hard-1k`, 30x30, `N=900`, `bidir_local_window=64`)
- Models: `hyper_delta_v23`, `standard_iso_param`, `huginn`, `dual_stream` across `3m`, `13m`, `50m`.
- Transparent `[AUG]` (`--augment`) vs `[NO-AUG]` (default) reporting in JSONLs & run IDs.
- Full 2D `(K, T)` scaling X-Ray + rating-stratified Sudoku-Extreme breakdown + 27-unit validity.

Examples:
    # CPU dry-run parity check across models & tiers:
    python scripts/run_reasoning_benchmarks.py --task all --model all --tier 3m --dry-run

    # Colab A100 80GB run on Sudoku-Extreme-1k [AUG] with HyperDelta-RT v2.3 (13m):
    python scripts/run_reasoning_benchmarks.py --task sudoku_extreme --model hyper_delta_v23 \
        --tier 13m --n-train 1000 --n-test 2000 --augment --steps 10000 --bs 128 \
        --lr 3e-4 --eval-2d --save-ckpt
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.benchmark_protocol import DEFAULT_T_EVAL, DEFAULT_T_TRAIN, TIER_SPECS
from src.baselines import (
    DualStreamRecursiveTransformer,
    HuginnRecurrentTransformer,
    StandardTransformer,
)
from src.benchmarks.base import BenchmarkDataset, BenchmarkSplits, make_collate_fn
from src.benchmarks.reasoning_grids import build_maze30_splits, build_sudoku_extreme_splits
from src.benchmarks.sudoku9x9 import BLANK_ID as S9_BLANK_ID, DIGIT_OFFSET as S9_DIGIT_OFFSET, verify_sudoku9_solution
from src.common import IGNORE_INDEX, BaseModel, ModelConfig, TaskSpec, seed_everything
from src.gpu_lock import assert_vram_budget, clear_cuda_cache, get_peak_vram_mb, gpu_lock, reset_peak_vram
from src.metrics import compute_depth_scaling_summary, count_params, estimate_flops
from src.models.hyper_delta_v23 import HyperDeltaV23
from src.trainer import (
    TrainConfig,
    _build_adamw,
    _val_selection_score,
    compute_src_fingerprint,
    evaluate_split,
    train_and_evaluate,
)

BENCHMARK_MODELS: Tuple[str, ...] = (
    "hyper_delta_v23",
    "standard_iso_param",
    "huginn",
    "dual_stream",
)

# TRM-parity 7m tier spec (d=384, H=8 -> even bidir h_delta=4, d_ff=1024; exact ~7.08M ref)
TRM_7M_SPEC: Dict[str, int] = {
    "d_model": 384,
    "n_heads": 8,
    "d_ff": 1024,
    "ref_non_embed_params": 7_081_344,
    "huginn_d_ff": 992,
    "dual_d_ff": 2240,
}

# Section 8.12 50m tier specs alongside 3m, 7m, and 13m
FRONTIER_50M_SPEC: Dict[str, int] = {
    "d_model": 1024,
    "n_heads": 16,
    "d_ff": 2752,
    "ref_non_embed_params": 50_603_008,
    "std12_d_model": 576,
    "std12_n_heads": 9,
    "std12_d_ff": 1664,
    "huginn_d_ff": 2624,
    "dual_d_ff": 6016,
    "hd_core_d_ff": 2496,
    "hd_ws_dim": 768,
    "hd_ws_heads": 12,
    "hd_ws_slots": 32,
}

HD_V23_TIER_ARGS: Dict[str, Dict[str, int]] = {
    "3m": {"d_w": 192, "n_ws_heads": 4, "m_slots": 16},
    "7m": {"d_w": 288, "n_ws_heads": 6, "m_slots": 20},
    "13m": {"d_w": 384, "n_ws_heads": 6, "m_slots": 24},
    "50m": {"d_w": 768, "n_ws_heads": 12, "m_slots": 32},
}

TASK_GRID_2D_HW: Dict[str, Tuple[int, int]] = {
    "sudoku_extreme": (9, 9),
    "maze_30x30": (30, 30),
}


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _ensure_isolated_results_dir(results_dir: str) -> Path:
    p = Path(results_dir)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    root_res = (PROJECT_ROOT / "results").resolve()
    if p.resolve() == root_res:
        raise ValueError(
            "run_reasoning_benchmarks.py refuses to write directly into root `results/`; "
            "use `results/reasoning_benchmarks` (strict isolation)."
        )
    p.mkdir(parents=True, exist_ok=True)
    return p


def build_benchmark_model(
    model_key: str,
    task_spec: TaskSpec,
    task: str,
    tier: str = "13m",
    T_train: int = DEFAULT_T_TRAIN,
    grad_ckpt: bool = True,
    grid_2d: bool = False,
) -> Tuple[BaseModel, Dict[str, Any]]:
    """Construct iso-param model for `sudoku_extreme` or `maze_30x30` at `3m`/`7m`/`13m`/`50m`."""
    if tier in ("3m", "13m"):
        t = TIER_SPECS[tier]
        d_model, n_heads, d_ff = t["d_model"], t["n_heads"], t["d_ff"]
        ref_params = t["ref_non_embed_params"]
        huginn_d_ff = t["huginn_d_ff"]
        dual_d_ff = t["dual_d_ff"]
        std_layers = 4
        std_d, std_h, std_ff = d_model, n_heads, d_ff
    elif tier == "7m":
        t = TRM_7M_SPEC
        d_model, n_heads, d_ff = t["d_model"], t["n_heads"], t["d_ff"]
        ref_params = t["ref_non_embed_params"]
        huginn_d_ff = t["huginn_d_ff"]
        dual_d_ff = t["dual_d_ff"]
        std_layers = 4
        std_d, std_h, std_ff = d_model, n_heads, d_ff
    elif tier == "50m":
        t = FRONTIER_50M_SPEC
        d_model, n_heads, d_ff = t["d_model"], t["n_heads"], t["d_ff"]
        ref_params = t["ref_non_embed_params"]
        huginn_d_ff = t["huginn_d_ff"]
        dual_d_ff = t["dual_d_ff"]
        std_layers = 12
        std_d, std_h, std_ff = t["std12_d_model"], t["std12_n_heads"], t["std12_d_ff"]
    else:
        raise ValueError(f"Unsupported tier '{tier}'; expected 3m, 7m, 13m, or 50m")

    max_len = max(256, task_spec.max_seq_len)

    def _cfg(dm: int, nh: int, ff: int) -> ModelConfig:
        return ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=dm,
            n_heads=nh,
            d_ff=ff,
            max_seq_len=max_len,
            dropout=0.0,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=T_train,
        )

    if model_key == "standard_iso_param":
        model: BaseModel = StandardTransformer(_cfg(std_d, std_h, std_ff), num_layers=std_layers)
    elif model_key == "huginn":
        model = HuginnRecurrentTransformer(
            _cfg(d_model, n_heads, huginn_d_ff),
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            bptt_steps=min(4, T_train),
            randomize_depth=True,
            min_train_steps=1,
            max_train_steps=max(4, 2 * T_train),
        )
    elif model_key == "dual_stream":
        model = DualStreamRecursiveTransformer(
            _cfg(d_model, n_heads, dual_d_ff),
            n_low_layers=1,
            n_high_layers=1,
            n_inner=2,
            bptt_outer_cycles=2,
            deep_sup_weight=0.25,
        )
    elif model_key == "hyper_delta_v23":
        hd = HD_V23_TIER_ARGS[tier]
        # Exact #414 / Section 8.12 window settings: W_loc=96 for 9x9 Sudoku, W_loc=64 for 30x30 Maze
        bidir_loc_w = 96 if task == "sudoku_extreme" else 64
        book_w = 256
        extra: Dict[str, Any] = {
            "m_slots": hd["m_slots"],
            "d_w": hd["d_w"],
            "n_ws_heads": hd["n_ws_heads"],
            "d_ff_w": 2 * hd["d_w"],
            "bookend_window": book_w,
            "bidir_local_window": bidir_loc_w,
            "ws_block_size": 32,
            "chunk_size": 64,
            "randomize_depth": True,
            "max_train_steps": 16 if grad_ckpt else 12,
            "gradient_checkpointing": bool(grad_ckpt),
            "compensate_ablation_params": True,
        }
        if grid_2d:
            extra["grid_2d_hw"] = list(TASK_GRID_2D_HW[task])
        cfg = _cfg(d_model, n_heads, d_ff)
        cfg.extra = extra
        model = HyperDeltaV23(cfg)
    else:
        raise ValueError(f"Unknown model_key '{model_key}'; expected one of {BENCHMARK_MODELS}")

    pinfo = count_params(model)
    rel_diff = (pinfo["non_embed_params"] - ref_params) / float(ref_params)
    if abs(rel_diff) > 0.03:
        raise AssertionError(
            f"{model_key} ({tier}) non_embed={pinfo['non_embed_params']:,} exceeds ±3% vs {ref_params:,} ({rel_diff:+.2%})"
        )
    meta = {
        "model_key": model_key,
        "tier": tier,
        "grid_2d_hw": list(TASK_GRID_2D_HW[task]) if (grid_2d and model_key == "hyper_delta_v23") else None,
        "total_params": pinfo["total_params"],
        "non_embed_params": pinfo["non_embed_params"],
        "rel_diff_vs_ref": rel_diff,
    }
    return model, meta


class ModelEMA:
    """FP32 exponential moving average shadow weights (TRM-style EMA=0.999 with warmup ramp)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        for k, v in model.state_dict().items():
            if not v.is_floating_point():
                self.shadow[k].copy_(v.detach())
            else:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, blob: Dict[str, Any], device: torch.device) -> None:
        self.decay = float(blob.get("decay", self.decay))
        self.num_updates = int(blob.get("num_updates", 0))
        for k, v in blob["shadow"].items():
            if k in self.shadow:
                self.shadow[k] = v.to(device=device, dtype=self.shadow[k].dtype).clone()

    @contextmanager
    def apply_shadow(self, model: nn.Module) -> Iterator[None]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        try:
            with torch.no_grad():
                sd = model.state_dict()
                for k, v in sd.items():
                    if k in self.shadow:
                        v.copy_(self.shadow[k].to(device=v.device, dtype=v.dtype))
            yield
        finally:
            with torch.no_grad():
                sd = model.state_dict()
                for k, v in backup.items():
                    sd[k].copy_(v)


def _compute_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int, schedule: str, min_lr_ratio: float = 0.05) -> float:
    if step <= warmup_steps:
        return base_lr * float(step) / float(max(1, warmup_steps))
    if schedule == "constant":
        return base_lr
    if schedule == "wsd":
        # Warmup-Stable-Decay: hold peak LR through 80% of training so grokking never stalls, then cosine cool down
        stable_end = int(0.80 * max_steps)
        if step <= stable_end:
            return base_lr
        prog = float(step - stable_end) / float(max(1, max_steps - stable_end))
        prog = min(1.0, max(0.0, prog))
        return base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))
    # Standard cosine decay
    prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))


def train_benchmark_enhanced(
    model: BaseModel,
    splits: BenchmarkSplits,
    run_id: str,
    task: str,
    model_key: str,
    tier: str,
    meta: Dict[str, Any],
    seed: int,
    dataset_seed: int,
    augment: bool,
    max_steps: int,
    batch_size: int,
    eval_batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    warmup_steps: int,
    lr_schedule: str,
    ema_decay: float,
    deep_sup_cycles: int,
    cycle_steps: int,
    step_per_cycle: bool,
    T_train: int,
    eval_depths: Sequence[int],
    eval_every: int,
    results_dir: Path,
    jsonl_name: str,
    ckpt_dir: Optional[Path],
    resume_path: Optional[Path],
    reset_opt: bool,
    num_workers: int,
    use_gpu_lock: bool,
    max_vram_mb: float,
) -> Dict[str, Any]:
    """TRM-parity pure-latent training loop (EMA, detached carry-forward N_sup deep supervision, WSD LR, resume).

    100% pure latent reasoning (ZERO CoT tokens) and STRICTLY `id_val`-only checkpoint selection (zero test peeking).
    """
    seed_everything(seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if is_cuda else torch.float32
    use_amp = bool(is_cuda)
    is_hd_v23 = isinstance(model, HyperDeltaV23)
    use_deep_sup = bool(deep_sup_cycles > 1 and is_hd_v23)

    if use_deep_sup and cycle_steps < 1:
        raise ValueError(f"cycle_steps must be >= 1, got {cycle_steps}")
    if use_deep_sup and step_per_cycle and grad_accum > 1:
        raise ValueError("--step-per-cycle requires --grad-accum 1")

    collate_fn = make_collate_fn(splits.task_spec.pad_token_id)
    dl_kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": True,
        "drop_last": len(splits.train) >= batch_size,
        "collate_fn": collate_fn,
        "num_workers": int(num_workers),
        "pin_memory": bool(is_cuda),
    }
    if int(num_workers) > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 2
        dl_kwargs["worker_init_fn"] = _bench_worker_init_fn
    train_loader = DataLoader(splits.train, **dl_kwargs)
    pad_id = splits.task_spec.pad_token_id

    val_T = max(int(T_train), int(deep_sup_cycles * cycle_steps)) if use_deep_sup else int(T_train)

    def _eval_ds(ds: BenchmarkDataset, n_steps: Optional[int]) -> Dict[str, Any]:
        return evaluate_split(
            model,
            ds,
            batch_size=eval_batch_size,
            device=device,
            num_steps=n_steps if model.supports_variable_steps else None,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            pad_token_id=pad_id,
            bytes_per_token=splits.task_spec.bytes_per_token,
        )

    def _run_core() -> Dict[str, Any]:
        t_start = time.perf_counter()
        if is_cuda:
            clear_cuda_cache()
            reset_peak_vram()
        model.to(device)
        opt = _build_adamw(model, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
        ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

        start_step = 0
        best_val_score = -float("inf")
        best_val_metrics: Dict[str, float] = {}
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_step = 0
        progress_log = results_dir / f"{run_id}_progress.jsonl"
        latest_ckpt_path = (ckpt_dir / f"{run_id}_latest.pt") if ckpt_dir is not None else None
        best_ckpt_path = (ckpt_dir / f"{run_id}_best.pt") if ckpt_dir is not None else None

        if resume_path is not None and resume_path.exists():
            blob = torch.load(resume_path, map_location="cpu", weights_only=False)
            if reset_opt:
                # Fresh stage resume (e.g. bs=64 -> 512, lr=5e-4 -> 1e-3): start BOTH model & EMA from best weights,
                # reset optimizer + step=0 so warmup + WSD plateau/cooldown run cleanly for full --steps!
                init_sd = blob["state_dict"]
                model.load_state_dict(init_sd, strict=True)
                if ema is not None:
                    ema.shadow = {k: v.to(device=device, dtype=torch.float32).clone() for k, v in init_sd.items()}
                    # Prevent early warmup noise from overwriting already-converged EMA weights
                    ema.num_updates = max(5000, int((blob.get("ema_state_dict") or {}).get("num_updates", 5000)))
                start_step = 0
                best_step = 0
                best_state = {k: v.detach().cpu().clone() for k, v in init_sd.items()}
                # Anchor best_val_score strictly on id_val at the current val_T so best_state can never regress
                vm0 = _eval_ds(splits.id_val, val_T)
                best_val_score = _val_selection_score(vm0, splits.task_spec.primary_metric)
                best_val_metrics = vm0
                print(
                    f"  [RESUMED --reset-opt] {resume_path.name} -> fresh {max_steps}-step stage "
                    f"(init id_val EM={vm0['exact_match']*100:.2f}%, loss={vm0['loss']:.4f} @ T={val_T}; "
                    f"prev step={blob.get('step', '?')})",
                    flush=True,
                )
            else:
                raw_sd = blob.get("raw_state_dict") or blob["state_dict"]
                model.load_state_dict(raw_sd, strict=True)
                if "optimizer_state_dict" in blob:
                    opt.load_state_dict(blob["optimizer_state_dict"])
                if ema is not None and "ema_state_dict" in blob and blob["ema_state_dict"] is not None:
                    ema.load_state_dict(blob["ema_state_dict"], device=device)
                elif ema is not None and "state_dict" in blob:
                    ema.shadow = {k: v.to(device=device, dtype=torch.float32).clone() for k, v in blob["state_dict"].items()}
                start_step = int(blob.get("step", 0))
                best_val_score = float(blob.get("best_val_score", -float("inf")))
                best_step = int(blob.get("best_step", start_step))
                sibling_best = resume_path.with_name(resume_path.name.replace("_latest.pt", "_best.pt"))
                if resume_path.name.endswith("_latest.pt") and sibling_best.exists():
                    bblob = torch.load(sibling_best, map_location="cpu", weights_only=False)
                    best_state = {k: v.detach().cpu().clone() for k, v in bblob["state_dict"].items()}
                    if "best_val_score" in bblob:
                        best_val_score = max(best_val_score, float(bblob["best_val_score"]))
                elif "state_dict" in blob:
                    best_state = {k: v.detach().cpu().clone() for k, v in blob["state_dict"].items()}
                print(
                    f"  [RESUMED] {resume_path.name} at step={start_step}/{max_steps} "
                    f"(best_val_score={best_val_score:.4f} @ step {best_step})",
                    flush=True,
                )

        def _save_snapshot(target_path: Path, cur_step: int, use_best: bool = False) -> None:
            if use_best and best_state is not None:
                eval_sd = best_state
            elif ema is not None:
                eval_sd = {k: v.detach().cpu().to(model.state_dict()[k].dtype) for k, v in ema.shadow.items()}
            else:
                eval_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            payload = {
                "state_dict": eval_sd,
                "raw_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": opt.state_dict(),
                "ema_state_dict": ema.state_dict() if ema is not None else None,
                "step": int(cur_step),
                "best_step": int(best_step),
                "best_val_score": float(best_val_score),
                "model_config": asdict(model.config),
                "model_key": model_key,
                "tier": tier,
                "num_layers": getattr(model, "num_layers", None),
                "augment": bool(augment),
                "grid_2d_hw": meta.get("grid_2d_hw"),
                "ema_decay": float(ema_decay),
                "deep_sup_cycles": int(deep_sup_cycles),
                "cycle_steps": int(cycle_steps),
                "chosen_lr": float(lr),
                "seed": int(seed),
                "dataset_seed": int(dataset_seed),
                "split_hashes": splits.manifest["split_hashes"],
                "task": task,
            }
            tmp = target_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            tmp.replace(target_path)

        data_iter = iter(train_loader)

        def _next_batch() -> Dict[str, Any]:
            nonlocal data_iter
            try:
                return next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                return next(data_iter)

        diverged = False
        loss_history: List[Dict[str, Any]] = []
        vram_checked = False
        cur_step = start_step
        t_window = time.perf_counter()
        steps_in_window = 0

        while cur_step < max_steps:
            model.train()
            if use_deep_sup and step_per_cycle:
                # Exact TRM per-cycle optimizer step mode: 1 batch drives N_sup progressive refinement steps
                batch = _next_batch()
                inp = batch["input_ids"].to(device, non_blocking=True)
                lbl = batch["labels"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                carry = None
                for cyc in range(deep_sup_cycles):
                    if cur_step >= max_steps:
                        break
                    cur_step += 1
                    steps_in_window += 1
                    cur_lr = _compute_lr(cur_step, max_steps, lr, warmup_steps, lr_schedule)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        out = model(
                            inp,
                            num_steps=cycle_steps,
                            attention_mask=mask,
                            carry_state=carry,
                            return_carry_state=True,
                            step_offset=cyc * cycle_steps,
                        )
                        loss = F.cross_entropy(
                            out.logits.reshape(-1, out.logits.size(-1)),
                            lbl.reshape(-1),
                            ignore_index=IGNORE_INDEX,
                        )
                    loss_val = float(loss.detach().item())
                    if not math.isfinite(loss_val):
                        diverged = True
                        break
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if ema is not None:
                        ema.update(model)
                    carry = out.metrics["carry_state"]
                    if not vram_checked and is_cuda and cur_step >= start_step + 4:
                        assert_vram_budget(max_allocated_mb=max_vram_mb, max_reserved_mb=max_vram_mb + 1024.0)
                        vram_checked = True
                    if cur_step % eval_every == 0 or cur_step == max_steps:
                        if ema is not None:
                            with ema.apply_shadow(model):
                                vm = _eval_ds(splits.id_val, val_T)
                        else:
                            vm = _eval_ds(splits.id_val, val_T)
                        sc = _val_selection_score(vm, splits.task_spec.primary_metric)
                        improved = sc > best_val_score
                        if improved:
                            best_val_score = sc
                            best_val_metrics = vm
                            best_step = cur_step
                            if ema is not None:
                                best_state = {k: v.detach().cpu().to(model.state_dict()[k].dtype).clone() for k, v in ema.shadow.items()}
                            else:
                                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            if best_ckpt_path is not None:
                                _save_snapshot(best_ckpt_path, cur_step, use_best=True)
                        if latest_ckpt_path is not None:
                            _save_snapshot(latest_ckpt_path, cur_step, use_best=False)
                        dt_w = max(1e-6, time.perf_counter() - t_window)
                        sps = steps_in_window / dt_w
                        t_window = time.perf_counter()
                        steps_in_window = 0
                        vram_mb = get_peak_vram_mb()["allocated_mb"] if is_cuda else 0.0
                        entry = {
                            "step": cur_step,
                            "lr": cur_lr,
                            "train_loss": loss_val,
                            "id_val_loss": vm["loss"],
                            "id_val_em": vm["exact_match"],
                            "id_val_tok": vm["token_acc"],
                            "best_id_val_em": best_val_metrics.get("exact_match", vm["exact_match"]),
                            "vram_mb": round(vram_mb, 1),
                            "steps_per_sec": round(sps, 2),
                            "elapsed_s": round(time.perf_counter() - t_start, 1),
                        }
                        loss_history.append(entry)
                        with open(progress_log, "a", encoding="utf-8") as pf:
                            pf.write(json.dumps(entry) + "\n")
                        print(
                            f"[{run_id}] step={cur_step}/{max_steps} lr={cur_lr:.2e} tr_loss={loss_val:.4f} "
                            f"val_loss={vm['loss']:.4f} val_em={vm['exact_match']*100:.2f}% val_tok={vm['token_acc']*100:.2f}% "
                            f"best_em={best_val_metrics.get('exact_match', 0.0)*100:.2f}%@{best_step} "
                            f"({sps:.2f} st/s, {vram_mb:.0f}MB){' *BEST*' if improved else ''}",
                            flush=True,
                        )
                        model.train()
                if diverged:
                    break
                continue

            # Standard multi-cycle gradient-averaged deep supervision (1 optimizer step averaging all N_sup depths)
            cur_step += 1
            steps_in_window += 1
            cur_lr = _compute_lr(cur_step, max_steps, lr, warmup_steps, lr_schedule)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            accum_loss = 0.0
            for _ in range(grad_accum):
                batch = _next_batch()
                inp = batch["input_ids"].to(device, non_blocking=True)
                lbl = batch["labels"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                if use_deep_sup:
                    carry = None
                    for cyc in range(deep_sup_cycles):
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            out = model(
                                inp,
                                num_steps=cycle_steps,
                                attention_mask=mask,
                                carry_state=carry,
                                return_carry_state=True,
                                step_offset=cyc * cycle_steps,
                            )
                            loss_c = F.cross_entropy(
                                out.logits.reshape(-1, out.logits.size(-1)),
                                lbl.reshape(-1),
                                ignore_index=IGNORE_INDEX,
                            )
                            scaled = loss_c / float(deep_sup_cycles * grad_accum)
                        lv = float(loss_c.detach().item())
                        if not math.isfinite(lv):
                            diverged = True
                            break
                        scaled.backward()
                        accum_loss += lv / float(deep_sup_cycles * grad_accum)
                        carry = out.metrics["carry_state"]
                    if diverged:
                        break
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        t_arg = None if model_key in ("huginn", "hyper_delta_v23") else T_train
                        out = model(inp, num_steps=t_arg, attention_mask=mask)
                        loss_c = F.cross_entropy(
                            out.logits.reshape(-1, out.logits.size(-1)),
                            lbl.reshape(-1),
                            ignore_index=IGNORE_INDEX,
                        )
                        if out.aux_loss is not None:
                            loss_c = loss_c + out.aux_loss
                        scaled = loss_c / float(grad_accum)
                    lv = float(loss_c.detach().item())
                    if not math.isfinite(lv):
                        diverged = True
                        break
                    scaled.backward()
                    accum_loss += lv / float(grad_accum)

            if diverged:
                print(f"[{run_id}] DIVERGED at step={cur_step}", flush=True)
                break

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)

            if not vram_checked and is_cuda and cur_step >= start_step + 4:
                assert_vram_budget(max_allocated_mb=max_vram_mb, max_reserved_mb=max_vram_mb + 1024.0)
                vram_checked = True

            if cur_step % eval_every == 0 or cur_step == max_steps:
                if ema is not None:
                    with ema.apply_shadow(model):
                        vm = _eval_ds(splits.id_val, val_T)
                else:
                    vm = _eval_ds(splits.id_val, val_T)
                sc = _val_selection_score(vm, splits.task_spec.primary_metric)
                improved = sc > best_val_score
                if improved:
                    best_val_score = sc
                    best_val_metrics = vm
                    best_step = cur_step
                    if ema is not None:
                        best_state = {k: v.detach().cpu().to(model.state_dict()[k].dtype).clone() for k, v in ema.shadow.items()}
                    else:
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if best_ckpt_path is not None:
                        _save_snapshot(best_ckpt_path, cur_step, use_best=True)
                if latest_ckpt_path is not None:
                    _save_snapshot(latest_ckpt_path, cur_step, use_best=False)
                dt_w = max(1e-6, time.perf_counter() - t_window)
                sps = steps_in_window / dt_w
                t_window = time.perf_counter()
                steps_in_window = 0
                vram_mb = get_peak_vram_mb()["allocated_mb"] if is_cuda else 0.0
                entry = {
                    "step": cur_step,
                    "lr": cur_lr,
                    "train_loss": accum_loss,
                    "id_val_loss": vm["loss"],
                    "id_val_em": vm["exact_match"],
                    "id_val_tok": vm["token_acc"],
                    "best_id_val_em": best_val_metrics.get("exact_match", vm["exact_match"]),
                    "vram_mb": round(vram_mb, 1),
                    "steps_per_sec": round(sps, 2),
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                }
                loss_history.append(entry)
                with open(progress_log, "a", encoding="utf-8") as pf:
                    pf.write(json.dumps(entry) + "\n")
                print(
                    f"[{run_id}] step={cur_step}/{max_steps} lr={cur_lr:.2e} tr_loss={accum_loss:.4f} "
                    f"val_loss={vm['loss']:.4f} val_em={vm['exact_match']*100:.2f}% val_tok={vm['token_acc']*100:.2f}% "
                    f"best_em={best_val_metrics.get('exact_match', 0.0)*100:.2f}%@{best_step} "
                    f"({sps:.2f} st/s, {vram_mb:.0f}MB){' *BEST*' if improved else ''}",
                    flush=True,
                )

        # Load id_val-selected best EMA weights for final evaluation (ZERO test-set peeking!)
        if best_state is not None and not diverged:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
        elif ema is not None and not diverged:
            with torch.no_grad():
                sd = model.state_dict()
                for k, v in sd.items():
                    if k in ema.shadow:
                        v.copy_(ema.shadow[k].to(device=v.device, dtype=v.dtype))

        train_sec = time.perf_counter() - t_start
        vram_stats = get_peak_vram_mb() if is_cuda else {"allocated_mb": 0.0, "reserved_mb": 0.0}
        if is_cuda and not diverged:
            assert_vram_budget(max_allocated_mb=max_vram_mb, max_reserved_mb=max_vram_mb + 1024.0)

        # Final Protocol Sec 5 Evaluation across id_val, id_test, and ood_by_T (public_test)
        id_val_eval = _eval_ds(splits.id_val, val_T)
        id_test_eval = _eval_ds(splits.id_test, val_T)

        depths_to_eval = list(eval_depths) if model.supports_variable_steps else [1]
        ood_by_T: Dict[str, Any] = {}
        ood_acc_by_T: Dict[int, float] = {}
        rep_seq_len = int(splits.task_spec.max_seq_len)
        for T_ev in depths_to_eval:
            per_split: Dict[str, Any] = {}
            t_ev0 = time.perf_counter()
            n_ex_tot = 0
            for oname, ods in splits.ood_tests.items():
                om = _eval_ds(ods, T_ev)
                per_split[oname] = om
                n_ex_tot += len(ods)
            if is_cuda:
                torch.cuda.synchronize(device)
            ms_per_ex = (time.perf_counter() - t_ev0) * 1000.0 / max(1, n_ex_tot)
            macro_acc = float(np.mean([v["exact_match"] for v in per_split.values()]))
            macro_loss = float(np.mean([v["loss"] for v in per_split.values()]))
            fl = float(
                estimate_flops(
                    model,
                    batch_size=1,
                    seq_len=rep_seq_len,
                    num_steps=T_ev if model.supports_variable_steps else None,
                    device=device,
                )["forward_flops_per_example"]
            )
            ood_by_T[str(T_ev)] = {
                "acc": macro_acc,
                "loss": macro_loss,
                "flops_per_ex": fl,
                "ms_per_ex": ms_per_ex,
                "per_split": per_split,
            }
            ood_acc_by_T[int(T_ev)] = macro_acc
            print(
                f"  [FINAL EVAL {run_id} | T={T_ev:3d}] public_test EM={macro_acc*100:6.2f}% "
                f"| loss={macro_loss:.4f} | {fl/1e9:7.2f} GF | {ms_per_ex:6.2f} ms/ex",
                flush=True,
            )

        scaling = compute_depth_scaling_summary(
            list(ood_acc_by_T.keys()), list(ood_acc_by_T.values())
        )
        pinfo = count_params(model)
        record: Dict[str, Any] = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "code_fingerprint": compute_src_fingerprint(),
            "hardware": {
                "device": torch.cuda.get_device_name(0) if is_cuda else "cpu",
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "amp_dtype": "bfloat16" if use_amp else "float32",
            },
            "task": splits.task_spec.name,
            "model": {
                "name": model_key,
                "config": asdict(model.config),
                "total_params": pinfo["total_params"],
                "non_embed_params": pinfo["non_embed_params"],
                "supports_variable_steps": bool(model.supports_variable_steps),
            },
            "training": {
                "seed": int(seed),
                "max_steps": int(max_steps),
                "steps_completed": int(cur_step),
                "batch_size": int(batch_size),
                "grad_accum_steps": int(grad_accum),
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "lr_schedule": lr_schedule,
                "ema_decay": float(ema_decay),
                "deep_sup_cycles": int(deep_sup_cycles),
                "cycle_steps": int(cycle_steps),
                "step_per_cycle": bool(step_per_cycle),
                "T_train": int(val_T),
                "best_val_step": int(best_step),
                "diverged": bool(diverged),
                "train_wall_sec": float(train_sec),
                "peak_vram_mb": float(vram_stats["allocated_mb"]),
                "peak_reserved_vram_mb": float(vram_stats["reserved_mb"]),
                "loss_history": loss_history[-30:],
            },
            "dataset_manifest": splits.manifest,
            "eval": {
                "id_val": id_val_eval,
                "id_test": id_test_eval,
                "ood_by_T": ood_by_T,
                "depth_scaling": scaling,
            },
            "bench_meta": {
                **meta,
                "augment": bool(augment),
                "augment_flag": "[AUG]" if augment else "[NO-AUG]",
                "dataset_seed": int(dataset_seed),
                "ema_decay": float(ema_decay),
                "deep_sup_cycles": int(deep_sup_cycles),
                "cycle_steps": int(cycle_steps),
                "lr_schedule": lr_schedule,
                "resumed_from": resume_path.name if resume_path is not None else None,
                "reset_opt": bool(reset_opt),
            },
        }
        out_jsonl = results_dir / jsonl_name
        with open(out_jsonl, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(record) + "\n")
        record["jsonl_path"] = str(out_jsonl)
        return record

    if use_gpu_lock and is_cuda:
        with gpu_lock(owner=f"bench-{run_id}", timeout_s=7200.0, max_vram_gb=max_vram_mb / 1024.0):
            try:
                return _run_core()
            finally:
                clear_cuda_cache()
    return _run_core()


def _estimate_flops_kt(
    model: BaseModel,
    seq_len: int,
    num_steps: Optional[int],
    num_worlds: int,
    device: torch.device,
) -> float:
    """Estimate exact single-example forward FLOPs at `(K=num_worlds, T=num_steps)`."""
    is_hd = isinstance(model, HyperDeltaV23)
    orig_k = getattr(model, "k_eval", None)
    if is_hd:
        model.k_eval = int(num_worlds)
    try:
        return float(
            estimate_flops(
                model,
                batch_size=1,
                seq_len=seq_len,
                num_steps=num_steps if model.supports_variable_steps else None,
                device=device,
            )["forward_flops_per_example"]
        )
    finally:
        if is_hd and orig_k is not None:
            model.k_eval = orig_k


def _bench_worker_init_fn(worker_id: int) -> None:
    """Ensure forked Linux DataLoader workers get independent symmetry-augmentation RNG streams."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_rng"):
        base_seed = int(info.seed) % (2**32 - 1)
        info.dataset._rng = np.random.default_rng(base_seed + 10007 * (worker_id + 1))


def _slice_carry_state(
    carry: Dict[str, Any], keep_mask: torch.Tensor, B_cur: int, K: int
) -> Dict[str, Any]:
    """Slice batched `[B_cur * K, ...]` HyperDeltaV23 carry_state down to active examples only."""
    keep_idx = keep_mask.nonzero(as_tuple=False).squeeze(-1)
    B_new = int(keep_idx.numel())

    def _sel(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if t.ndim < 3 or t.size(0) != B_cur * K:
            return t
        tail = t.shape[1:]
        return t.view(B_cur, K, *tail).index_select(0, keep_idx).reshape(B_new * K, *tail).contiguous()

    return {
        "h": _sel(carry["h"]),
        "W_state": _sel(carry["W_state"]),
        "W0_step": _sel(carry["W0_step"]),
        "next_step_offset": int(carry["next_step_offset"]),
    }


@torch.no_grad()
def evaluate_sudoku_adaptive_halt(
    model: HyperDeltaV23,
    dataset: BenchmarkDataset,
    device: torch.device,
    eval_K: Sequence[int],
    dT: int = 16,
    T_max: int = 256,
    halt_prob: float = 0.98,
    batch_size: int = 64,
) -> List[Dict[str, Any]]:
    """Purely unsupervised confidence+convergence adaptive halting over `carry_state` chunks.

    ZERO Sudoku-rule knowledge and ZERO label peeking: steps in exact `dT` carry-forward chunks
    up to `T_max`, locking and pruning any puzzle whose `argmax` board is unchanged across 2
    consecutive checks AND `min_cell_prob >= halt_prob`. Counts 100% of executed chunk FLOPs.
    """
    if dT < 1 or T_max < dT:
        raise ValueError(f"Invalid adaptive halting params: dT={dT}, T_max={T_max}")
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(dataset.task_spec.pad_token_id),
    )
    is_cuda = device.type == "cuda"
    results: List[Dict[str, Any]] = []

    for k in eval_K:
        k_int = int(k)
        exact_hits = 0
        valid_hits = 0
        n_tot = 0
        all_halt_T: List[int] = []
        strata_stats: Dict[str, List[float]] = {
            "r0": [0.0, 0.0, 0.0],     # [hits, count, sum_T]
            "r1_19": [0.0, 0.0, 0.0],
            "r20p": [0.0, 0.0, 0.0],
        }
        # Exact honest FLOPs per executed dT-step chunk (includes Prelude + dT Core + Coda + LMHead!)
        fl_per_chunk = _estimate_flops_kt(model, seq_len=81, num_steps=dT, num_worlds=k_int, device=device)

        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for batch in loader:
            inp_full = batch["input_ids"].to(device)
            lbl_full = batch["labels"]
            B = int(inp_full.size(0))

            final_preds = torch.empty((B, inp_full.size(1)), dtype=torch.long, device=device)
            halt_T = torch.zeros((B,), dtype=torch.long, device=device)
            active_orig = torch.arange(B, device=device)
            inp_act = inp_full
            carry: Optional[Dict[str, Any]] = None
            prev_preds: Optional[torch.Tensor] = None
            step_offset = 0

            while active_orig.numel() > 0 and step_offset < T_max:
                cur_dT = min(dT, T_max - step_offset)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                    out = model(
                        inp_act,
                        num_steps=cur_dT,
                        num_worlds=k_int,
                        carry_state=carry,
                        return_carry_state=True,
                        step_offset=step_offset,
                    )
                probs = F.softmax(out.logits.float(), dim=-1)
                max_prob, cur_preds = probs.max(dim=-1)
                min_cell_prob = max_prob.min(dim=-1).values
                step_offset += cur_dT

                if step_offset >= T_max:
                    halt_mask = torch.ones((active_orig.numel(),), dtype=torch.bool, device=device)
                elif prev_preds is not None:
                    unchanged = (cur_preds == prev_preds).all(dim=-1)
                    halt_mask = unchanged & (min_cell_prob >= float(halt_prob))
                else:
                    halt_mask = torch.zeros((active_orig.numel(),), dtype=torch.bool, device=device)

                if halt_mask.any():
                    done_orig = active_orig[halt_mask]
                    final_preds[done_orig] = cur_preds[halt_mask]
                    halt_T[done_orig] = step_offset

                keep_mask = ~halt_mask
                if not keep_mask.any():
                    break

                B_cur = int(active_orig.numel())
                active_orig = active_orig[keep_mask]
                inp_act = inp_act[keep_mask]
                prev_preds = cur_preds[keep_mask]
                carry = _slice_carry_state(out.metrics["carry_state"], keep_mask, B_cur=B_cur, K=k_int)

            preds_np = final_preds.cpu().numpy()
            tgts_np = lbl_full.numpy()
            inps_np = batch["input_ids"].numpy()
            ht_np = halt_T.cpu().numpy()
            metas = batch["meta"]

            for i in range(B):
                ex = bool(np.array_equal(preds_np[i], tgts_np[i]))
                puz_d = [0 if int(tk) == S9_BLANK_ID else (int(tk) - S9_DIGIT_OFFSET + 1) for tk in inps_np[i]]
                pred_d = [0 if int(tk) < S9_DIGIT_OFFSET else (int(tk) - S9_DIGIT_OFFSET + 1) for tk in preds_np[i]]
                val_ok = verify_sudoku9_solution(puz_d, pred_d)
                ti = int(ht_np[i])
                exact_hits += int(ex)
                valid_hits += int(val_ok)
                n_tot += 1
                all_halt_T.append(ti)
                rt = int(metas[i].get("rating", 0))
                bkey = "r0" if rt == 0 else ("r1_19" if rt < 20 else "r20p")
                strata_stats[bkey][0] += float(ex)
                strata_stats[bkey][1] += 1.0
                strata_stats[bkey][2] += float(ti)

        if is_cuda:
            torch.cuda.synchronize(device)
        ms_ex = (time.perf_counter() - t0) * 1000.0 / max(1, n_tot)
        t_arr = np.asarray(all_halt_T, dtype=np.float64)
        avg_T = float(t_arr.mean()) if t_arr.size else 0.0
        avg_chunks = float(np.ceil(t_arr / float(dT)).mean()) if t_arr.size else 0.0
        avg_flops = avg_chunks * fl_per_chunk

        entry = {
            "K": k_int,
            "T_max": int(T_max),
            "dT": int(dT),
            "halt_prob": float(halt_prob),
            "exact_match": float(exact_hits / max(1, n_tot)),
            "valid_27unit_rate": float(valid_hits / max(1, n_tot)),
            "n_examples": int(n_tot),
            "avg_T": round(avg_T, 2),
            "median_T": round(float(np.median(t_arr)), 1) if t_arr.size else 0.0,
            "p90_T": round(float(np.percentile(t_arr, 90)), 1) if t_arr.size else 0.0,
            "avg_flops_per_ex": float(avg_flops),
            "ms_per_ex": float(ms_ex),
            "rating_strata": {
                sk: {
                    "exact_match": float(v[0] / max(1.0, v[1])),
                    "avg_T": round(float(v[2] / max(1.0, v[1])), 2),
                    "n": int(v[1]),
                }
                for sk, v in strata_stats.items()
            },
        }
        results.append(entry)
        rs = entry["rating_strata"]
        print(
            f"  [ADAPTIVE HALT K={k_int:2d} Tmax={T_max} dT={dT} p>={halt_prob:.2f}] "
            f"EM={entry['exact_match']*100:6.2f}% | valid27={entry['valid_27unit_rate']*100:6.2f}% | "
            f"avg_T={avg_T:5.1f} (r0={rs['r0']['avg_T']:4.1f} [{rs['r0']['exact_match']*100:4.1f}%], "
            f"r1-19={rs['r1_19']['avg_T']:4.1f} [{rs['r1_19']['exact_match']*100:4.1f}%], "
            f"r20+={rs['r20p']['avg_T']:4.1f} [{rs['r20p']['exact_match']*100:4.1f}%]) | "
            f"{avg_flops/1e9:6.1f} GF | {ms_ex:6.2f} ms/ex",
            flush=True,
        )
    return results


@torch.no_grad()
def evaluate_sudoku_extreme_diagnostics(
    model: BaseModel,
    dataset: BenchmarkDataset,
    device: torch.device,
    eval_K: Sequence[int],
    eval_T: Sequence[int],
    batch_size: int = 64,
    eval_adaptive_halt: bool = False,
    halt_chunk: int = 16,
    halt_tmax: int = 256,
    halt_prob: float = 0.98,
) -> Dict[str, Any]:
    """Evaluate 2D (K, T) exact match, 27-unit validity, and rating strata on public_test."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(dataset.task_spec.pad_token_id),
    )
    is_cuda = device.type == "cuda"
    is_hd = isinstance(model, HyperDeltaV23)
    ks = list(eval_K) if is_hd else [1]
    ts = list(eval_T) if model.supports_variable_steps else [1]

    grid: List[Dict[str, Any]] = []
    for k in ks:
        for t in ts:
            exact_hits = 0
            valid_hits = 0
            n_tot = 0
            strata_hits = {"r0": [0, 0], "r1_19": [0, 0], "r20p": [0, 0]}

            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for batch in loader:
                inp = batch["input_ids"].to(device)
                lbl = batch["labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                    if is_hd:
                        out = model(inp, num_steps=t, num_worlds=k)
                    elif model.supports_variable_steps:
                        out = model(inp, num_steps=t)
                    else:
                        out = model(inp)
                preds = out.logits.argmax(dim=-1).cpu().numpy()
                tgts = lbl.cpu().numpy()
                inps = inp.cpu().numpy()
                metas = batch["meta"]
                for i in range(len(preds)):
                    ex = bool(np.array_equal(preds[i], tgts[i]))
                    puz_d = [0 if int(tk) == S9_BLANK_ID else (int(tk) - S9_DIGIT_OFFSET + 1) for tk in inps[i]]
                    pred_d = [0 if int(tk) < S9_DIGIT_OFFSET else (int(tk) - S9_DIGIT_OFFSET + 1) for tk in preds[i]]
                    val_ok = verify_sudoku9_solution(puz_d, pred_d)
                    exact_hits += int(ex)
                    valid_hits += int(val_ok)
                    n_tot += 1
                    rt = int(metas[i].get("rating", 0))
                    bkey = "r0" if rt == 0 else ("r1_19" if rt < 20 else "r20p")
                    strata_hits[bkey][0] += int(ex)
                    strata_hits[bkey][1] += 1
            if is_cuda:
                torch.cuda.synchronize(device)
            ms_ex = (time.perf_counter() - t0) * 1000.0 / max(1, n_tot)
            fl = _estimate_flops_kt(model, seq_len=81, num_steps=t, num_worlds=k, device=device)
            grid.append(
                {
                    "K": int(k),
                    "T": int(t),
                    "exact_match": float(exact_hits / max(1, n_tot)),
                    "valid_27unit_rate": float(valid_hits / max(1, n_tot)),
                    "n_examples": int(n_tot),
                    "flops_per_ex": float(fl),
                    "ms_per_ex": float(ms_ex),
                    "rating_strata": {
                        sk: {
                            "exact_match": float(c[0] / max(1, c[1])),
                            "n": int(c[1]),
                        }
                        for sk, c in strata_hits.items()
                    },
                }
            )
    out_diag: Dict[str, Any] = {"grid_2d": grid}
    if eval_adaptive_halt and is_hd:
        out_diag["adaptive_halt"] = evaluate_sudoku_adaptive_halt(
            model,
            dataset,
            device,
            eval_K=ks,
            dT=halt_chunk,
            T_max=halt_tmax,
            halt_prob=halt_prob,
            batch_size=batch_size,
        )
    return out_diag


@torch.no_grad()
def evaluate_maze30_diagnostics(
    model: BaseModel,
    dataset: BenchmarkDataset,
    device: torch.device,
    eval_K: Sequence[int],
    eval_T: Sequence[int],
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate 2D (K, T) whole-maze exact match & token acc on 30x30 public_test."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(dataset.task_spec.pad_token_id),
    )
    is_cuda = device.type == "cuda"
    is_hd = isinstance(model, HyperDeltaV23)
    ks = list(eval_K) if is_hd else [1]
    ts = list(eval_T) if model.supports_variable_steps else [1]

    grid: List[Dict[str, Any]] = []
    for k in ks:
        for t in ts:
            exact_hits = 0
            tok_hits = 0
            tok_tot = 0
            n_tot = 0
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for batch in loader:
                inp = batch["input_ids"].to(device)
                lbl = batch["labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                    if is_hd:
                        out = model(inp, num_steps=t, num_worlds=k)
                    elif model.supports_variable_steps:
                        out = model(inp, num_steps=t)
                    else:
                        out = model(inp)
                preds = out.logits.argmax(dim=-1)
                eq = preds == lbl
                exact_hits += int(eq.all(dim=-1).sum().item())
                tok_hits += int(eq.sum().item())
                tok_tot += int(lbl.numel())
                n_tot += int(lbl.size(0))
            if is_cuda:
                torch.cuda.synchronize(device)
            ms_ex = (time.perf_counter() - t0) * 1000.0 / max(1, n_tot)
            fl = _estimate_flops_kt(model, seq_len=900, num_steps=t, num_worlds=k, device=device)
            grid.append(
                {
                    "K": int(k),
                    "T": int(t),
                    "exact_match": float(exact_hits / max(1, n_tot)),
                    "token_acc": float(tok_hits / max(1, tok_tot)),
                    "n_examples": int(n_tot),
                    "flops_per_ex": float(fl),
                    "ms_per_ex": float(ms_ex),
                }
            )
    out_diag: Dict[str, Any] = {"grid_2d": grid}
    if eval_adaptive_halt and is_hd:
        out_diag["adaptive_halt"] = evaluate_sudoku_adaptive_halt(
            model,
            dataset,
            device,
            eval_K=ks,
            dT=halt_chunk,
            T_max=halt_tmax,
            halt_prob=halt_prob,
            batch_size=batch_size,
        )
    return out_diag


def load_benchmark_splits(task: str, args: argparse.Namespace) -> BenchmarkSplits:
    if task == "sudoku_extreme":
        return build_sudoku_extreme_splits(
            seed=args.dataset_seed,
            n_train=args.n_train,
            n_val=args.n_val,
            n_test=args.n_test,
            augment=args.augment,
            download_full_csv=args.download_full_csv,
        )
    if task == "maze_30x30":
        return build_maze30_splits(
            seed=args.dataset_seed,
            n_val=args.maze_n_val,
            n_id_test=args.maze_n_id_test,
            augment=args.augment,
        )
    raise ValueError(f"Unknown reasoning benchmark task '{task}'; expected 'sudoku_extreme' or 'maze_30x30'")


def main() -> None:
    parser = argparse.ArgumentParser(description="External Reasoning Benchmarks Runner (HRM/TRM Leaderboards)")
    parser.add_argument("--task", type=str, default="sudoku_extreme", help="sudoku_extreme, maze_30x30, or all")
    parser.add_argument("--model", type=str, default="hyper_delta_v23", help="Model key(s) or 'all'")
    parser.add_argument("--tier", type=str, default="13m", choices=["3m", "7m", "13m", "50m"])
    parser.add_argument("--augment", action="store_true", help="Enable train-only symmetry augmentation [AUG]")
    parser.add_argument("--grid-2d", action="store_true", help="Enable 0-param 2D alternating Row/Col scan on HyperDeltaV23")
    parser.add_argument("--ema", type=float, default=0.0, help="EMA weight shadow decay (e.g. 0.999; 0 disables)")
    parser.add_argument("--deep-sup-cycles", type=int, default=1, help="TRM-style iterative latent deep supervision cycles N_sup")
    parser.add_argument("--cycle-steps", type=int, default=4, help="Recurrent steps T_cycle per deep supervision cycle")
    parser.add_argument("--step-per-cycle", action="store_true", help="Take 1 optimizer step per supervision cycle (exact TRM cadence)")
    parser.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "wsd", "constant"])
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=0, help="LR warmup steps (0 = auto min(300, steps//10))")
    parser.add_argument("--eval-every", type=int, default=0, help="Periodic id_val eval & checkpoint interval (0 = auto)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume training from")
    parser.add_argument("--reset-opt", action="store_true", help="With --resume: start fresh optimizer/schedule from loaded weights")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes (0 local Windows, 4 on Colab Linux)")
    parser.add_argument("--eval-adaptive-halt", action="store_true", help="Run purely unsupervised confidence+convergence adaptive halting eval on Sudoku")
    parser.add_argument("--halt-chunk", type=int, default=16, help="Step chunk dT for adaptive halting carry_state checks")
    parser.add_argument("--halt-tmax", type=int, default=256, help="Maximum recurrent depth T_max for adaptive halting")
    parser.add_argument("--halt-prob", type=float, default=0.98, help="Minimum cell probability threshold for unsupervised halting")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; load --resume checkpoint and run 2D + adaptive-halt eval only")
    parser.add_argument("--use-gpu-lock", action="store_true", help="Serialize GPU access via src/gpu_lock.py (required on local RTX 4080)")
    parser.add_argument("--n-train", type=int, default=1000, help="sudoku_extreme train size (default 1000 = HRM/TRM 1k)")
    parser.add_argument("--n-val", type=int, default=500, help="sudoku_extreme val size (strictly from train.csv)")
    parser.add_argument("--n-test", type=int, default=2000, help="sudoku_extreme public test.csv eval size")
    parser.add_argument("--download-full-csv", action="store_true", help="Download full 718MB/79MB sudoku-extreme CSVs")
    parser.add_argument("--maze-n-val", type=int, default=100)
    parser.add_argument("--maze-n-id-test", type=int, default=50)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--dataset-seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-sweep", action="store_true")
    parser.add_argument("--lr-grid", type=str, default="3e-4,1e-3,3e-3")
    parser.add_argument("--sweep-steps", type=int, default=600)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--eval-bs", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--T-train", type=int, default=DEFAULT_T_TRAIN)
    parser.add_argument("--eval-T", type=str, default=",".join(str(x) for x in DEFAULT_T_EVAL))
    parser.add_argument("--eval-2d", action="store_true")
    parser.add_argument("--eval-K", type=str, default="1,2,4,8,16")
    parser.add_argument("--eval-2d-T", type=str, default="8,16,32,64")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--max-vram-mb", type=float, default=90000.0, help="VRAM guard (Colab A100/G4 default 90GB)")
    parser.add_argument("--tag", type=str, default="bench")
    parser.add_argument("--results-dir", type=str, default="results/reasoning_benchmarks")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tasks = ["sudoku_extreme", "maze_30x30"] if args.task == "all" else [t.strip() for t in args.task.split(",")]
    models = list(BENCHMARK_MODELS) if args.model == "all" else [m.strip() for m in args.model.split(",")]
    seeds = _parse_int_list(args.seeds)
    eval_depths = _parse_int_list(args.eval_T)
    lr_grid = _parse_float_list(args.lr_grid)
    eval_K = _parse_int_list(args.eval_K)
    eval_2d_T = _parse_int_list(args.eval_2d_T)
    aug_slug = "aug" if args.augment else "noaug"

    res_dir = _ensure_isolated_results_dir(args.results_dir)
    ckpt_dir = res_dir / "checkpoints"
    if args.save_ckpt:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print(f"\n{'='*96}")
        print(f"  EXTERNAL REASONING BENCHMARK DRY-RUN (tier={args.tier}, augment={args.augment} [{aug_slug.upper()}])")
        print(f"{'='*96}")
        for task in tasks:
            splits = load_benchmark_splits(task, args)
            L = splits.task_spec.max_seq_len
            print(
                f"\nTask: {task} | sizes={splits.manifest['split_sizes']} | "
                f"zero_overlap={splits.manifest['zero_overlap_verified']} | "
                f"public_test={splits.manifest['split_hashes']['public_test'][:10]}"
            )
            for mkey in models:
                model, meta = build_benchmark_model(
                    mkey,
                    splits.task_spec,
                    task=task,
                    tier=args.tier,
                    T_train=args.T_train,
                    grad_ckpt=not args.no_grad_ckpt,
                    grid_2d=args.grid_2d,
                )
                fl = estimate_flops(
                    model,
                    batch_size=1,
                    seq_len=L,
                    num_steps=args.T_train if model.supports_variable_steps else None,
                    device=torch.device("cpu"),
                )["forward_flops_per_example"]
                g2_tag = f" grid_2d={meta['grid_2d_hw']}" if meta.get("grid_2d_hw") else ""
                print(
                    f"  [OK] {mkey:20s} non_emb={meta['non_embed_params']:11,d} "
                    f"({meta['rel_diff_vs_ref']:+6.2%}) L={L:3d} fwd={fl/1e9:7.2f} GF{g2_tag}"
                )
        print("\nEXTERNAL REASONING BENCHMARK DRY-RUN 100% PASSED!")
        return

    use_enhanced = bool(
        args.deep_sup_cycles > 1
        or args.ema > 0.0
        or args.resume is not None
        or args.lr_schedule != "cosine"
        or abs(args.weight_decay - 0.01) > 1e-12
        or args.eval_every > 0
        or args.num_workers > 0
        or args.use_gpu_lock
    )

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for task in tasks:
        splits = load_benchmark_splits(task, args)
        for mkey in models:
            chosen_lr = float(args.lr)
            if args.lr_sweep:
                best_sc = -1e18
                for cand_lr in lr_grid:
                    seed_everything(seeds[0])
                    m_sw, _ = build_benchmark_model(
                        mkey,
                        splits.task_spec,
                        task=task,
                        tier=args.tier,
                        T_train=args.T_train,
                        grad_ckpt=not args.no_grad_ckpt,
                        grid_2d=args.grid_2d,
                    )
                    tcfg_sw = TrainConfig(
                        run_id=f"{args.tag}_{aug_slug}_lrsweep_{task}_{args.tier}_{mkey}_lr{cand_lr:.0e}_s{seeds[0]}",
                        task_name=task,
                        model_name=mkey,
                        seed=seeds[0],
                        max_steps=args.sweep_steps,
                        batch_size=args.bs,
                        eval_batch_size=args.eval_bs,
                        grad_accum_steps=args.grad_accum,
                        lr=cand_lr,
                        weight_decay=args.weight_decay,
                        warmup_steps=min(150, max(10, args.sweep_steps // 10)),
                        eval_every=max(50, args.sweep_steps // 4),
                        eval_depths=(args.T_train,),
                        T_train=None if mkey in ("huginn", "hyper_delta_v23") else args.T_train,
                        results_dir=str(res_dir),
                        jsonl_name=f"{args.tag}_{aug_slug}_lrsweep_{task}_{args.tier}_{mkey}.jsonl",
                        use_gpu_lock=args.use_gpu_lock,
                        max_vram_mb=args.max_vram_mb,
                        max_reserved_vram_mb=args.max_vram_mb + 1024.0,
                        verbose=True,
                    )
                    rec_sw = train_and_evaluate(m_sw, splits, tcfg_sw)
                    sc = _val_selection_score(rec_sw["eval"]["id_val"], splits.task_spec.primary_metric)
                    if not rec_sw["training"]["diverged"] and sc > best_sc:
                        best_sc = sc
                        chosen_lr = float(cand_lr)
                    del m_sw
                    clear_cuda_cache()
                print(f"[{task} | {mkey} | {aug_slug}] LR sweep selected lr={chosen_lr:.1e}", flush=True)

            for seed in seeds:
                seed_everything(seed)
                model, meta = build_benchmark_model(
                    mkey,
                    splits.task_spec,
                    task=task,
                    tier=args.tier,
                    T_train=args.T_train,
                    grad_ckpt=not args.no_grad_ckpt,
                    grid_2d=args.grid_2d,
                )
                run_id = f"{args.tag}_{aug_slug}_{task}_{args.tier}_{mkey}_lr{chosen_lr:.0e}_s{seed}"
                warmup = args.warmup_steps if args.warmup_steps > 0 else min(500, max(1, args.steps // 10))
                eval_ev = args.eval_every if args.eval_every > 0 else max(1, min(args.steps, max(250, args.steps // 10)))
                if args.eval_only:
                    if not args.resume:
                        raise ValueError("--eval-only requires --resume <ckpt.pt>")
                    blob = torch.load(Path(args.resume), map_location="cpu", weights_only=False)
                    model.load_state_dict(blob["state_dict"], strict=True)
                    rec = {"training": {"diverged": False}, "model": {"config": asdict(model.config)}}
                    print(f"  [EVAL-ONLY LOADED] {Path(args.resume).name}", flush=True)
                elif use_enhanced:
                    rec = train_benchmark_enhanced(
                        model=model,
                        splits=splits,
                        run_id=run_id,
                        task=task,
                        model_key=mkey,
                        tier=args.tier,
                        meta=meta,
                        seed=seed,
                        dataset_seed=args.dataset_seed,
                        augment=args.augment,
                        max_steps=args.steps,
                        batch_size=args.bs,
                        eval_batch_size=args.eval_bs,
                        grad_accum=args.grad_accum,
                        lr=chosen_lr,
                        weight_decay=args.weight_decay,
                        warmup_steps=warmup,
                        lr_schedule=args.lr_schedule,
                        ema_decay=args.ema,
                        deep_sup_cycles=args.deep_sup_cycles,
                        cycle_steps=args.cycle_steps,
                        step_per_cycle=args.step_per_cycle,
                        T_train=args.T_train,
                        eval_depths=eval_depths,
                        eval_every=eval_ev,
                        results_dir=res_dir,
                        jsonl_name=f"{args.tag}_{aug_slug}_{task}_{args.tier}_{mkey}.jsonl",
                        ckpt_dir=ckpt_dir if args.save_ckpt else None,
                        resume_path=Path(args.resume) if args.resume else None,
                        reset_opt=bool(args.reset_opt),
                        num_workers=int(args.num_workers),
                        use_gpu_lock=args.use_gpu_lock,
                        max_vram_mb=args.max_vram_mb,
                    )
                else:
                    tcfg = TrainConfig(
                        run_id=run_id,
                        task_name=task,
                        model_name=mkey,
                        seed=seed,
                        max_steps=args.steps,
                        batch_size=args.bs,
                        eval_batch_size=args.eval_bs,
                        grad_accum_steps=args.grad_accum,
                        lr=chosen_lr,
                        warmup_steps=min(300, max(1, args.steps // 10)),
                        eval_every=eval_ev,
                        eval_depths=tuple(eval_depths),
                        T_train=None if mkey in ("huginn", "hyper_delta_v23") else args.T_train,
                        results_dir=str(res_dir),
                        jsonl_name=f"{args.tag}_{aug_slug}_{task}_{args.tier}_{mkey}.jsonl",
                        use_gpu_lock=False,
                        max_vram_mb=args.max_vram_mb,
                        max_reserved_vram_mb=args.max_vram_mb + 2048.0,
                        verbose=True,
                    )
                    rec = train_and_evaluate(model, splits, tcfg)
                    rec["bench_meta"] = {
                        **meta,
                        "augment": bool(args.augment),
                        "augment_flag": "[AUG]" if args.augment else "[NO-AUG]",
                        "dataset_seed": int(args.dataset_seed),
                    }

                if args.save_ckpt and (not args.eval_only) and not rec["training"]["diverged"]:
                    ckpt_path = ckpt_dir / f"{run_id}.pt"
                    torch.save(
                        {
                            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "model_config": rec["model"]["config"],
                            "model_key": mkey,
                            "tier": args.tier,
                            "num_layers": getattr(model, "num_layers", None),
                            "augment": bool(args.augment),
                            "grid_2d_hw": meta.get("grid_2d_hw"),
                            "ema_decay": float(args.ema),
                            "deep_sup_cycles": int(args.deep_sup_cycles),
                            "cycle_steps": int(args.cycle_steps),
                            "chosen_lr": chosen_lr,
                            "seed": seed,
                            "dataset_seed": int(args.dataset_seed),
                            "split_hashes": splits.manifest["split_hashes"],
                            "task": task,
                        },
                        ckpt_path,
                    )
                    print(f"  [CKPT SAVED] {ckpt_path.name}", flush=True)

                if (args.eval_2d or args.eval_adaptive_halt) and not rec["training"]["diverged"]:
                    def _run_2d_eval() -> Dict[str, Any]:
                        model.to(dev)
                        pub_ds = splits.ood_tests["public_test"]
                        if task == "sudoku_extreme":
                            if args.eval_2d:
                                return evaluate_sudoku_extreme_diagnostics(
                                    model,
                                    pub_ds,
                                    dev,
                                    eval_K=eval_K,
                                    eval_T=eval_2d_T,
                                    batch_size=args.eval_bs,
                                    eval_adaptive_halt=bool(args.eval_adaptive_halt),
                                    halt_chunk=int(args.halt_chunk),
                                    halt_tmax=int(args.halt_tmax),
                                    halt_prob=float(args.halt_prob),
                                )
                            return {
                                "grid_2d": [],
                                "adaptive_halt": evaluate_sudoku_adaptive_halt(
                                    model,
                                    pub_ds,
                                    dev,
                                    eval_K=eval_K if isinstance(model, HyperDeltaV23) else [1],
                                    dT=int(args.halt_chunk),
                                    T_max=int(args.halt_tmax),
                                    halt_prob=float(args.halt_prob),
                                    batch_size=args.eval_bs,
                                ),
                            }
                        ks_m = [k for k in eval_K if k <= 8] or [1, 2, 4]
                        return evaluate_maze30_diagnostics(
                            model, pub_ds, dev, eval_K=ks_m, eval_T=eval_2d_T, batch_size=min(32, args.eval_bs)
                        )

                    if args.use_gpu_lock and dev.type == "cuda":
                        with gpu_lock(owner=f"bench-2d-{run_id}", timeout_s=7200.0, max_vram_gb=args.max_vram_mb / 1024.0):
                            diag = _run_2d_eval()
                    else:
                        diag = _run_2d_eval()
                    sidecar = res_dir / f"{args.tag}_{aug_slug}_{task}_{args.tier}_{mkey}_2d_grid.jsonl"
                    with open(sidecar, "a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {
                                    "run_id": run_id,
                                    "task": task,
                                    "tier": args.tier,
                                    "model": mkey,
                                    "seed": seed,
                                    "dataset_seed": int(args.dataset_seed),
                                    "augment": bool(args.augment),
                                    "augment_flag": "[AUG]" if args.augment else "[NO-AUG]",
                                    "grid_2d_hw": meta.get("grid_2d_hw"),
                                    "ema_decay": float(args.ema),
                                    "deep_sup_cycles": int(args.deep_sup_cycles),
                                    "cycle_steps": int(args.cycle_steps),
                                    "split_hashes": splits.manifest["split_hashes"],
                                    **diag,
                                }
                            )
                            + "\n"
                        )
                    print(f"  [2D SAVED] {sidecar.name}", flush=True)

                del model
                clear_cuda_cache()


if __name__ == "__main__":
    main()
