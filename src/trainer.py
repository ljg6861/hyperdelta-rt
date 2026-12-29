"""Unified bf16 AMP training, OOD depth-scaling evaluation, and Protocol Sec 5 JSONL logging.

Supports standard Transformers, recurrent baselines, and novel architectures through the
shared `BaseModel` / `ModelOutput` interface, with:
- Cross-process GPU locking (`src/gpu_lock.py`) and hard VRAM budget assertions (<= 4500 MB)
- AdamW (with proper no-decay on norms/biases), linear warmup + cosine LR schedule, grad clipping
- Strict `id_val`-only checkpoint selection (zero peeking on `id_test` or `ood_tests`)
- Automatic OOD depth-scaling evaluation across `T_test in [2, 4, 8, 16, 32]` (or custom)
- Multi-seed execution helper and Protocol Sec 5 compliant JSONL records in `results/`
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.benchmarks.base import BenchmarkDataset, BenchmarkSplits, make_collate_fn
from src.common import IGNORE_INDEX, BaseModel, ModelOutput, seed_everything
from src.gpu_lock import (
    assert_vram_budget,
    clear_cuda_cache,
    get_peak_vram_mb,
    gpu_lock,
    reset_peak_vram,
)
from src.metrics import (
    compute_depth_scaling_summary,
    count_params,
    estimate_flops,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def compute_src_fingerprint() -> str:
    """Compute deterministic SHA-256 fingerprint across all Python files under `src/`."""
    src_dir = PROJECT_ROOT / "src"
    h = hashlib.sha256()
    for p in sorted(src_dir.rglob("*.py")):
        rel = p.relative_to(PROJECT_ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


@dataclass
class TrainConfig:
    run_id: str = "run"
    task_name: str = "s5_group"
    model_name: str = "standard_transformer"
    seed: int = 42
    max_steps: int = 1000
    batch_size: int = 64
    eval_batch_size: int = 64
    grad_accum_steps: int = 1
    lr: float = 1e-3
    min_lr_ratio: float = 0.05
    warmup_steps: int = 100
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    T_train: Optional[int] = None
    eval_every: int = 200
    eval_depths: Tuple[int, ...] = (2, 4, 8, 16, 32)
    results_dir: str = "results"
    jsonl_name: Optional[str] = None
    use_gpu_lock: bool = True
    lock_owner: str = "trainer"
    max_vram_mb: float = 4500.0
    max_reserved_vram_mb: float = 4600.0
    select_best_on_val: bool = True
    deterministic: bool = False
    device: Optional[str] = None
    verbose: bool = False


def _resolve_amp_dtype(name: str) -> torch.dtype:
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    if name in ("float16", "fp16"):
        return torch.float16
    return torch.float32


def _build_adamw(model: nn.Module, lr: float, weight_decay: float, betas: Tuple[float, float]) -> torch.optim.Optimizer:
    """AdamW with weight decay applied only to >= 2D weight tensors (excluding norms/biases/embeddings)."""
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    emb_ptrs = {m.weight.data_ptr() for m in model.modules() if isinstance(m, nn.Embedding)}
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if p.ndim < 2 or ptr in emb_ptrs or "norm" in name.lower() or "bias" in name.lower():
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def _cosine_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, max_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate_split(
    model: BaseModel,
    dataset: BenchmarkDataset,
    batch_size: int,
    device: torch.device,
    num_steps: Optional[int] = None,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    pad_token_id: int = 0,
    bytes_per_token: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate a model on a full BenchmarkDataset split at fixed inference depth `num_steps`."""
    was_training = model.training
    model.eval()

    collate = make_collate_fn(pad_token_id=pad_token_id, ignore_index=IGNORE_INDEX)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)

    total_loss_sum = 0.0
    total_valid_toks = 0
    total_correct_toks = 0
    total_exact = 0
    total_examples = 0
    steps_sum = 0.0
    steps_count = 0
    seq_lens: List[int] = []
    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        seq_lens.append(int(input_ids.size(1)))

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and is_cuda):
            out: ModelOutput = model(
                input_ids,
                num_steps=num_steps,
                return_latents=False,
                attention_mask=attention_mask,
            )

        logits = out.logits.float()
        vocab = logits.size(-1)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, vocab),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        valid = labels != IGNORE_INDEX
        preds = logits.argmax(dim=-1)
        correct = (preds == labels) & valid

        n_valid = int(valid.sum().item())
        has_target = valid.any(dim=-1)
        row_exact = ((correct | (~valid)).all(dim=-1) & has_target).sum().item()

        total_loss_sum += float(loss_sum.item())
        total_valid_toks += n_valid
        total_correct_toks += int(correct.sum().item())
        total_exact += int(row_exact)
        total_examples += int(has_target.sum().item())

        if out.steps_used is not None:
            steps_sum += float(out.steps_used.detach().float().mean().item()) * input_ids.size(0)
            steps_count += int(input_ids.size(0))

    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    mean_loss = total_loss_sum / max(1, total_valid_toks)
    token_acc = total_correct_toks / max(1, total_valid_toks)
    exact_match = total_exact / max(1, total_examples)
    ppl = math.exp(min(mean_loss, 20.0))
    bpt = mean_loss / math.log(2.0)
    avg_steps = steps_sum / max(1, steps_count) if steps_count > 0 else float(num_steps or 1)
    ms_per_ex = (elapsed_s * 1000.0) / max(1, total_examples)

    # Exact FLOPs per example at median/mean sequence length of this split
    rep_seq_len = int(round(float(np.mean(seq_lens)))) if seq_lens else 16
    flop_info = estimate_flops(model, batch_size=1, seq_len=rep_seq_len, num_steps=num_steps, device=device)

    if was_training:
        model.train()

    res: Dict[str, Any] = {
        "loss": float(mean_loss),
        "token_acc": float(token_acc),
        "exact_match": float(exact_match),
        "acc": float(exact_match),
        "ppl": float(ppl),
        "bpt": float(bpt),
        "avg_steps": float(avg_steps),
        "flops_per_ex": float(flop_info["forward_flops_per_example"]),
        "ms_per_ex": float(ms_per_ex),
        "n_examples": int(total_examples),
        "finite": bool(math.isfinite(mean_loss)),
    }
    if bytes_per_token is not None and bytes_per_token > 0:
        res["bpb"] = float(bpt / bytes_per_token)
    return res


def _val_selection_score(metrics: Dict[str, Any], primary_metric: str) -> float:
    """Higher is always better for checkpoint selection on `id_val`."""
    if primary_metric in ("ppl", "bpb", "loss"):
        val = metrics.get(primary_metric, metrics["loss"])
        return -float(val) if math.isfinite(val) else -1e9
    acc = float(metrics.get(primary_metric, metrics["exact_match"]))
    # Break exact_match ties with negative loss
    loss = float(metrics.get("loss", 10.0))
    return acc - 1e-4 * min(loss, 100.0)


def _train_and_eval_inner(
    model: BaseModel,
    splits: BenchmarkSplits,
    cfg: TrainConfig,
) -> Dict[str, Any]:
    seed_everything(cfg.seed, deterministic=cfg.deterministic)

    if cfg.device is not None:
        device = torch.device(cfg.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    amp_dtype = _resolve_amp_dtype(cfg.amp_dtype)
    use_amp = bool(cfg.use_amp and is_cuda and amp_dtype in (torch.bfloat16, torch.float16))
    use_scaler = bool(use_amp and amp_dtype == torch.float16)

    model = model.to(device)
    pinfo = count_params(model)
    task_spec = splits.task_spec

    collate = make_collate_fn(pad_token_id=task_spec.pad_token_id, ignore_index=task_spec.ignore_index)
    gen = torch.Generator()
    gen.manual_seed(cfg.seed + 7919)
    train_loader = DataLoader(
        splits.train,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=collate,
        generator=gen,
    )

    optimizer = _build_adamw(model, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if is_cuda:
        clear_cuda_cache()
        reset_peak_vram()

    # Estimate per-step training FLOPs using representative train seq len
    sample_lens = [len(splits.train.records[i].input_ids) for i in range(min(256, len(splits.train)))]
    rep_train_len = int(round(float(np.mean(sample_lens)))) if sample_lens else 32
    t_train_eff = cfg.T_train if cfg.T_train is not None else int(model.config.num_steps)
    step_flop_est = estimate_flops(
        model,
        batch_size=cfg.batch_size * cfg.grad_accum_steps,
        seq_len=rep_train_len,
        num_steps=t_train_eff if model.supports_variable_steps else None,
        device=device,
        include_backward_est=True,
    )

    train_model: nn.Module = model
    if os.environ.get("LRT_COMPILE") == "1" and is_cuda:
        try:
            # Raise Dynamo cache limit above max_train_steps (16) so randomized depths stay compiled
            # without silent fallback to eager; keep raw `model` untouched for eval/ckpt/FLOPs.
            torch._dynamo.config.cache_size_limit = max(
                64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
            )
            train_model = torch.compile(model, mode="default")
        except Exception as exc:
            if cfg.verbose:
                print(f"[{cfg.run_id}] LRT_COMPILE=1 fallback to eager ({exc})", flush=True)
            train_model = model

    best_val_score = -1e18
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_step = 0
    diverged = False
    tokens_seen = 0
    history: List[Dict[str, Any]] = []

    train_iter = iter(train_loader)
    t_start = time.perf_counter()

    model.train()
    for step in range(1, cfg.max_steps + 1):
        lr_now = _cosine_lr(step - 1, cfg.max_steps, cfg.lr, cfg.warmup_steps, cfg.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_aux_val = 0.0

        for _ in range(cfg.grad_accum_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            tokens_seen += int(attention_mask.sum().item())

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out: ModelOutput = train_model(
                    input_ids,
                    num_steps=cfg.T_train,
                    return_latents=False,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                ce_loss = F.cross_entropy(
                    out.logits.float().reshape(-1, out.logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=task_spec.ignore_index,
                )
                loss = ce_loss
                if out.aux_loss is not None:
                    loss = loss + out.aux_loss
                    step_aux_val += float(out.aux_loss.detach().item()) / cfg.grad_accum_steps

            loss_scaled = loss / cfg.grad_accum_steps
            if not torch.isfinite(loss_scaled):
                diverged = True
                break

            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            step_loss_val += float(ce_loss.detach().item()) / cfg.grad_accum_steps

        if diverged:
            break

        if use_scaler:
            scaler.unscale_(optimizer)
        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        # Periodic validation strictly on `id_val` (ZERO test-set peeking!)
        if cfg.eval_every > 0 and (step % cfg.eval_every == 0 or step == cfg.max_steps):
            val_metrics = evaluate_split(
                model,
                splits.id_val,
                batch_size=cfg.eval_batch_size,
                device=device,
                num_steps=t_train_eff if model.supports_variable_steps else None,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                pad_token_id=task_spec.pad_token_id,
                bytes_per_token=task_spec.bytes_per_token,
            )
            history.append(
                {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": step_loss_val,
                    "train_aux_loss": step_aux_val,
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_metrics["acc"],
                    "val_ppl": val_metrics["ppl"],
                }
            )
            score = _val_selection_score(val_metrics, task_spec.primary_metric)
            if cfg.select_best_on_val and score > best_val_score:
                best_val_score = score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if cfg.verbose:
                print(
                    f"[{cfg.run_id}] step={step}/{cfg.max_steps} lr={lr_now:.2e} "
                    f"tr_loss={step_loss_val:.4f} val_loss={val_metrics['loss']:.4f} "
                    f"val_acc={val_metrics['acc']:.4f}"
                )

    if is_cuda:
        torch.cuda.synchronize(device)
    wall_clock_sec = time.perf_counter() - t_start

    # Restore best-on-id_val weights before final evaluation
    if cfg.select_best_on_val and best_state is not None and not diverged:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Final evaluation on id_val, id_test, and OOD splits across `eval_depths`
    eval_T_default = t_train_eff if model.supports_variable_steps else None
    id_val_final = evaluate_split(
        model,
        splits.id_val,
        batch_size=cfg.eval_batch_size,
        device=device,
        num_steps=eval_T_default,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        pad_token_id=task_spec.pad_token_id,
        bytes_per_token=task_spec.bytes_per_token,
    )
    id_test_final = evaluate_split(
        model,
        splits.id_test,
        batch_size=cfg.eval_batch_size,
        device=device,
        num_steps=eval_T_default,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        pad_token_id=task_spec.pad_token_id,
        bytes_per_token=task_spec.bytes_per_token,
    )

    ood_by_split_and_T: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in splits.ood_tests}
    ood_by_T: Dict[str, Dict[str, Any]] = {}

    depths_to_eval = list(cfg.eval_depths) if model.supports_variable_steps else [1]
    for T_eval in depths_to_eval:
        t_key = str(T_eval)
        t_arg = T_eval if model.supports_variable_steps else None
        per_split_res: List[Dict[str, Any]] = []
        for ood_name, ood_ds in splits.ood_tests.items():
            res = evaluate_split(
                model,
                ood_ds,
                batch_size=cfg.eval_batch_size,
                device=device,
                num_steps=t_arg,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                pad_token_id=task_spec.pad_token_id,
                bytes_per_token=task_spec.bytes_per_token,
            )
            ood_by_split_and_T[ood_name][t_key] = res
            per_split_res.append(res)

        if per_split_res:
            macro_acc = float(np.mean([r["acc"] for r in per_split_res]))
            macro_loss = float(np.mean([r["loss"] for r in per_split_res]))
            macro_flops = float(np.mean([r["flops_per_ex"] for r in per_split_res]))
            macro_ms = float(np.mean([r["ms_per_ex"] for r in per_split_res]))
            macro_steps = float(np.mean([r["avg_steps"] for r in per_split_res]))
            entry: Dict[str, Any] = {
                "acc": macro_acc,
                "loss": macro_loss,
                "flops_per_ex": macro_flops,
                "ms_per_ex": macro_ms,
                "avg_steps": macro_steps,
                "per_split": {
                    name: ood_by_split_and_T[name][t_key] for name in splits.ood_tests
                },
            }
            if "bpb" in per_split_res[0]:
                entry["bpb"] = float(np.mean([r["bpb"] for r in per_split_res]))
                entry["ppl"] = float(np.mean([r["ppl"] for r in per_split_res]))
            ood_by_T[t_key] = entry

    # Summarize depth-scaling monotonicity if recurrent
    scaling_summary: Dict[str, float] = {}
    if model.supports_variable_steps and len(depths_to_eval) >= 2 and ood_by_T:
        scores_for_rho = [
            -ood_by_T[str(t)]["bpb"] if task_spec.primary_metric == "bpb" else ood_by_T[str(t)]["acc"]
            for t in depths_to_eval
        ]
        scaling_summary = compute_depth_scaling_summary(depths_to_eval, scores_for_rho)

    vram_stats = get_peak_vram_mb() if is_cuda else {"allocated_mb": 0.0, "reserved_mb": 0.0}
    if is_cuda:
        max_vram_env = os.environ.get("LRT_MAX_VRAM_MB")
        eff_max_vram = float(max_vram_env) if max_vram_env else cfg.max_vram_mb
        eff_max_res = (eff_max_vram + 2048.0) if max_vram_env else cfg.max_reserved_vram_mb
        assert_vram_budget(
            max_allocated_mb=eff_max_vram,
            max_reserved_mb=eff_max_res,
        )

    train_flops_total = float(step_flop_est["train_step_flops_est"]) * float(cfg.max_steps)

    # Assemble Protocol Sec 5 compliant record
    hw_info = {
        "gpu": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda if is_cuda else None,
        "dtype": cfg.amp_dtype if use_amp else "float32",
    }
    record: Dict[str, Any] = {
        "run_id": cfg.run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "code_fingerprint": compute_src_fingerprint(),
        "hardware": hw_info,
        "task": task_spec.name,
        "dataset_manifest": splits.manifest,
        "model": {
            "name": cfg.model_name,
            "class": model.__class__.__name__,
            "config": asdict(model.config),
            "total_params": pinfo["total_params"],
            "non_embed_params": pinfo["non_embed_params"],
            "weight_tied": pinfo["weight_tied"],
        },
        "training": {
            "seed": cfg.seed,
            "steps": cfg.max_steps,
            "best_val_step": best_step,
            "tokens_seen": tokens_seen,
            "lr": cfg.lr,
            "batch_size": cfg.batch_size * cfg.grad_accum_steps,
            "T_train": t_train_eff,
            "train_flops": train_flops_total,
            "wall_clock_sec": wall_clock_sec,
            "peak_vram_mb": vram_stats["allocated_mb"],
            "peak_reserved_vram_mb": vram_stats["reserved_mb"],
            "diverged": diverged,
        },
        "eval": {
            "id_val": id_val_final,
            "id_test": id_test_final,
            "ood_by_T": ood_by_T,
            "depth_scaling_summary": scaling_summary,
        },
        "history": history,
    }

    # Write JSONL record cleanly
    out_dir = Path(cfg.results_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = cfg.jsonl_name or f"{task_spec.name}_{cfg.model_name}.jsonl"
    # Sanitize brackets if any (e.g., [AUX-PREFIX-SUP])
    safe_fname = "".join(c if (c.isalnum() or c in "._-") else "_" for c in fname)
    jsonl_path = out_dir / safe_fname
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    record["jsonl_path"] = str(jsonl_path)
    return record


def train_and_evaluate(
    model: BaseModel,
    splits: BenchmarkSplits,
    cfg: TrainConfig,
) -> Dict[str, Any]:
    """Train and evaluate a model with automatic cross-process GPU locking & VRAM cleanup."""
    use_cuda = (cfg.device is None and torch.cuda.is_available()) or (
        cfg.device is not None and cfg.device.startswith("cuda")
    )
    if cfg.use_gpu_lock and use_cuda:
        with gpu_lock(owner=cfg.lock_owner, max_vram_gb=cfg.max_vram_mb / 1024.0):
            try:
                return _train_and_eval_inner(model, splits, cfg)
            finally:
                clear_cuda_cache()
    else:
        try:
            return _train_and_eval_inner(model, splits, cfg)
        finally:
            if use_cuda:
                clear_cuda_cache()


def run_multi_seed(
    model_factory: Callable[[int], BaseModel],
    splits_factory: Callable[[int], BenchmarkSplits],
    base_cfg: TrainConfig,
    seeds: Sequence[int] = (42, 137, 2025),
) -> Dict[str, Any]:
    """Execute multi-seed runs and aggregate mean ± sample std per Protocol Sec 3.4."""
    records: List[Dict[str, Any]] = []
    for seed in seeds:
        cfg = copy.deepcopy(base_cfg)
        cfg.seed = int(seed)
        cfg.run_id = f"{base_cfg.run_id}_s{seed}"
        splits = splits_factory(int(seed))
        model = model_factory(int(seed))
        rec = train_and_evaluate(model, splits, cfg)
        records.append(rec)

    id_accs = [r["eval"]["id_test"]["acc"] for r in records]
    id_losses = [r["eval"]["id_test"]["loss"] for r in records]
    ddof = 1 if len(records) > 1 else 0
    summary = {
        "seeds": list(seeds),
        "n_seeds": len(records),
        "id_test_acc_mean": float(np.mean(id_accs)),
        "id_test_acc_std": float(np.std(id_accs, ddof=ddof)),
        "id_test_loss_mean": float(np.mean(id_losses)),
        "id_test_loss_std": float(np.std(id_losses, ddof=ddof)),
        "any_diverged": any(r["training"]["diverged"] for r in records),
        "records": records,
    }
    return summary
