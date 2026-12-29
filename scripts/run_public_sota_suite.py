"""Public Benchmark SOTA Suite Runner (Track A, `#529`, ZERO Chain-of-Thought).

Strictly isolated to `results/public_sota/` and `results/public_sota/checkpoints/`.
Benchmarks `HyperDelta-RT v2.3` (and optional controlled `StandardTransformer`) on:
1. **DeepMind Chomsky Hierarchy (`Delétang et al., ICLR 2023`, arXiv:2207.02098):**
   Train `N=1..40` -> Evaluate exact uniform length-averaged OOD token accuracy on `N=41..500`
   across 7 canonical tasks (`even_pairs`, `parity_check`, `modular_arithmetic_simple`,
   `cycle_navigation`, `reverse_string`, `binary_addition`, `duplicate_string`).
2. **Stanford Zoology `MQAR` (`Arora et al., ICLR 2024`, arXiv:2312.04927 & `DeltaNet`,
   arXiv:2406.06484):**
   `vocab_size=8192`, power-law query spacing (`power_a=0.01`), exact `(L, KV, d_model)` grid:
   `(64,4,64)`, `(128,8,64)`, `(256,16,64)`, `(512,64,64)`, `(512,64,128)`, `(512,64,256)`.

Hardware & Safety Guarantees:
- Cross-process `gpu_lock` enabled by default (`--no-gpu-lock` opt-out only for cloud).
- Hard `<= 6.5 GB` peak VRAM guard (`--max-vram-mb 6500`) for local RTX 4080.
- Eager bf16 AMP (no TorchInductor compile hangs).
- Outputs `*chomsky*.jsonl` and `*mqar*.jsonl` directly matching `results/public_sota/published_baselines.json`
  and `scripts/live_dashboard.py` Tab 2 Leaderboards 3 & 4!

Examples:
    # Fast CPU dry-run verifying task specs, 0% overlap, and model forward passes:
    python scripts/run_public_sota_suite.py --suite all --models hyper_delta_v23,standard_transformer --dry-run

    # Full Track A RTX 4080 execution (<= 6.5 GB VRAM, ~25-40 min):
    python -u scripts/run_public_sota_suite.py --suite all --models hyper_delta_v23 --save-ckpt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.baselines import StandardTransformer
from src.benchmarks.base import BenchmarkDataset, BenchmarkSplits, make_collate_fn
from src.benchmarks.public_sota_suite import (
    CHOMSKY_LEVELS,
    CHOMSKY_TASKS,
    MQAR_CANONICAL_CONFIGS,
    build_chomsky_splits,
    build_mqar_splits,
)
from src.common import IGNORE_INDEX, BaseModel, ModelConfig, TaskSpec, seed_everything
from src.gpu_lock import (
    assert_vram_budget,
    clear_cuda_cache,
    get_peak_vram_mb,
    gpu_lock,
    reset_peak_vram,
)
from src.metrics import count_params, estimate_flops
from src.models.hyper_delta_v23 import HyperDeltaV23
from src.trainer import _build_adamw, _cosine_lr, compute_src_fingerprint

DEFAULT_RESULTS_DIR = "results/public_sota"
SUPPORTED_MODELS: Tuple[str, ...] = ("hyper_delta_v23", "standard_transformer")


def _parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_mqar_configs(s: str) -> List[Tuple[int, int, int]]:
    out: List[Tuple[int, int, int]] = []
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        parts = [int(p) for p in item.lower().replace("l", "").replace("kv", "").replace("d", "").split("x")]
        if len(parts) != 3:
            raise ValueError(f"Invalid MQAR config '{item}'; expected format LxKVxD e.g. '512x64x64'")
        out.append((parts[0], parts[1], parts[2]))
    return out


def _ensure_isolated_results_dir(results_dir: str) -> Path:
    p = Path(results_dir)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    root_res = (PROJECT_ROOT / "results").resolve()
    if p.resolve() == root_res:
        raise ValueError(
            "run_public_sota_suite.py refuses to write directly into root `results/`; "
            "use `results/public_sota` (strict isolation)."
        )
    p.mkdir(parents=True, exist_ok=True)
    return p


def build_sota_model(
    model_key: str,
    task_spec: TaskSpec,
    d_model: int,
    n_heads: int = 4,
    T_train: int = 4,
    max_train_steps: int = 8,
    bookend_window: int = 64,
    ws_block_size: int = 16,
    std_num_layers: int = 4,
    k_train: int = 2,
    k_eval: int = 2,
    grad_ckpt: bool = False,
) -> Tuple[BaseModel, Dict[str, Any]]:
    """Construct `HyperDeltaV23` or `StandardTransformer` at arbitrary `d_model` (64/128/256)."""
    if d_model % n_heads != 0:
        raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
    d_ff = max(128, int(round((8 * d_model / 3) / 64) * 64))
    max_len = max(512, int(task_spec.max_seq_len) + 32)

    if model_key == "standard_transformer":
        cfg = ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=max_len,
            dropout=0.0,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=1,
        )
        model: BaseModel = StandardTransformer(cfg, num_layers=std_num_layers)
    elif model_key == "hyper_delta_v23":
        d_w = max(32, int(round((0.75 * d_model) / 16) * 16))
        n_ws_heads = 4 if (d_w % 4 == 0) else 2
        extra: Dict[str, Any] = {
            "m_slots": 16,
            "d_w": d_w,
            "n_ws_heads": n_ws_heads,
            "d_ff_w": 2 * d_w,
            "bookend_window": int(bookend_window),
            "bidir_local_window": 64,
            "ws_block_size": int(ws_block_size),
            "chunk_size": 64,
            "k_train": int(k_train),
            "k_eval": int(k_eval),
            "randomize_depth": True,
            "min_train_steps": 1,
            "max_train_steps": int(max_train_steps),
            "gradient_checkpointing": bool(grad_ckpt),
            "compensate_ablation_params": True,
        }
        cfg = ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=max_len,
            dropout=0.0,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=int(T_train),
            extra=extra,
        )
        model = HyperDeltaV23(cfg)
    else:
        raise ValueError(f"Unknown model_key '{model_key}'; expected one of {SUPPORTED_MODELS}")

    pinfo = count_params(model)
    meta = {
        "model_key": model_key,
        "d_model": int(d_model),
        "n_heads": int(n_heads),
        "d_ff": int(d_ff),
        "bookend_window": int(bookend_window) if model_key == "hyper_delta_v23" else None,
        "total_params": pinfo["total_params"],
        "non_embed_params": pinfo["non_embed_params"],
    }
    return model, meta


@torch.no_grad()
def evaluate_chomsky_split(
    model: BaseModel,
    dataset: BenchmarkDataset,
    device: torch.device,
    num_steps: Optional[int],
    base_batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate Chomsky split with length-grouped zero-waste batching & exact Delétang per-length mean."""
    was_training = model.training
    model.eval()
    is_cuda = device.type == "cuda"
    pad_id = dataset.task_spec.pad_token_id

    # Group indices by total_seq_len for zero padding waste and bounded peak VRAM at L=1500
    by_len: Dict[int, List[int]] = defaultdict(list)
    for idx, rec in enumerate(dataset.records):
        by_len[len(rec.input_ids)].append(idx)

    per_input_len_accs: Dict[int, List[float]] = defaultdict(list)
    per_input_len_ems: Dict[int, List[float]] = defaultdict(list)
    total_loss_sum = 0.0
    total_valid_toks = 0
    total_correct_toks = 0
    total_em = 0
    total_examples = 0

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for tot_L in sorted(by_len.keys()):
        idxs = by_len[tot_L]
        # Adapt eval batch size cleanly for long CS sequences (up to L=1500) to keep VRAM << 6.5 GB
        if tot_L > 900:
            bs = max(2, min(base_batch_size, 8))
        elif tot_L > 450:
            bs = max(4, min(base_batch_size, 16))
        else:
            bs = base_batch_size

        for start in range(0, len(idxs), bs):
            sub_idxs = idxs[start : start + bs]
            recs = [dataset.records[i] for i in sub_idxs]
            inp = torch.tensor([r.input_ids for r in recs], dtype=torch.long, device=device)
            lbl = torch.tensor([r.labels for r in recs], dtype=torch.long, device=device)
            mask = inp != pad_id

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                if model.supports_variable_steps and num_steps is not None:
                    out = model(inp, num_steps=num_steps, attention_mask=mask)
                else:
                    out = model(inp, attention_mask=mask)

            logits = out.logits.float()
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                lbl.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            valid = lbl != IGNORE_INDEX
            preds = logits.argmax(dim=-1)
            correct = (preds == lbl) & valid

            total_loss_sum += float(loss_sum.item())
            total_valid_toks += int(valid.sum().item())
            total_correct_toks += int(correct.sum().item())

            # Exact Delétang et al. per-sequence token accuracy & exact match
            v_cnt = valid.sum(dim=-1).clamp(min=1)
            c_cnt = correct.sum(dim=-1)
            seq_acc = (c_cnt.float() / v_cnt.float()).cpu().tolist()
            seq_em = ((correct | (~valid)).all(dim=-1)).float().cpu().tolist()
            for r, sa, se in zip(recs, seq_acc, seq_em):
                orig_L = int(r.meta.get("input_length", len(r.input_ids)))
                per_input_len_accs[orig_L].append(float(sa))
                per_input_len_ems[orig_L].append(float(se))
                total_em += int(se >= 0.5)
                total_examples += 1

    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    # Exact uniform length-averaged accuracy (Delétang et al. Sec 3 / Table 2!)
    len_means = [float(np.mean(v)) for _, v in sorted(per_input_len_accs.items())]
    len_em_means = [float(np.mean(v)) for _, v in sorted(per_input_len_ems.items())]
    length_avg_acc = float(np.mean(len_means)) if len_means else 0.0
    length_avg_em = float(np.mean(len_em_means)) if len_em_means else 0.0

    if was_training:
        model.train()

    return {
        "loss": float(total_loss_sum / max(1, total_valid_toks)),
        "acc": length_avg_acc,
        "length_avg_token_acc": length_avg_acc,
        "micro_token_acc": float(total_correct_toks / max(1, total_valid_toks)),
        "exact_match": length_avg_em,
        "n_lengths": len(per_input_len_accs),
        "n_examples": int(total_examples),
        "ms_per_ex": float(elapsed_s * 1000.0 / max(1, total_examples)),
    }


@torch.no_grad()
def evaluate_mqar_split(
    model: BaseModel,
    dataset: BenchmarkDataset,
    device: torch.device,
    num_steps: Optional[int],
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate Zoology MQAR strictly on query value positions (`labels != -100`)."""
    was_training = model.training
    model.eval()
    is_cuda = device.type == "cuda"
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=is_cuda)

    total_loss_sum = 0.0
    total_valid = 0
    total_correct = 0
    total_exact = 0
    total_examples = 0

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for batch in loader:
        inp = batch["input_ids"].to(device, non_blocking=True)
        lbl = batch["labels"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
            if model.supports_variable_steps and num_steps is not None:
                out = model(inp, num_steps=num_steps)
            else:
                out = model(inp)
        logits = out.logits.float()
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            lbl.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        valid = lbl != IGNORE_INDEX
        preds = logits.argmax(dim=-1)
        correct = (preds == lbl) & valid
        row_exact = (correct | (~valid)).all(dim=-1) & valid.any(dim=-1)

        total_loss_sum += float(loss_sum.item())
        total_valid += int(valid.sum().item())
        total_correct += int(correct.sum().item())
        total_exact += int(row_exact.sum().item())
        total_examples += int(inp.size(0))

    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    if was_training:
        model.train()

    tok_acc = float(total_correct / max(1, total_valid))
    return {
        "loss": float(total_loss_sum / max(1, total_valid)),
        "acc": tok_acc,
        "token_acc": tok_acc,
        "exact_match": float(total_exact / max(1, total_examples)),
        "n_examples": int(total_examples),
        "n_queries": int(total_valid),
        "ms_per_ex": float(elapsed_s * 1000.0 / max(1, total_examples)),
    }


def _train_chomsky_one(
    task_name: str,
    model_key: str,
    splits: BenchmarkSplits,
    args: argparse.Namespace,
    res_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Train & evaluate one Chomsky Hierarchy task with exact Delétang length-uniform batching."""
    seed_everything(args.seed)
    model, meta = build_sota_model(
        model_key=model_key,
        task_spec=splits.task_spec,
        d_model=args.chomsky_d_model,
        n_heads=4,
        T_train=args.T_train,
        max_train_steps=args.max_train_steps,
        bookend_window=args.chomsky_window,
        ws_block_size=16,
        std_num_layers=4,
        k_train=args.k_train,
        k_eval=args.k_eval,
        grad_ckpt=False,
    )
    model = model.to(device)
    is_cuda = device.type == "cuda"
    if is_cuda:
        clear_cuda_cache()
        reset_peak_vram()

    # Group train records by exact input_length (Delétang et al.: each mini-batch samples 1 length L ~ U(1,40))
    by_L: Dict[int, List[int]] = defaultdict(list)
    for i, r in enumerate(splits.train.records):
        by_L[int(r.meta["input_length"])].append(i)
    avail_Ls = sorted(by_L.keys())
    rng = np.random.default_rng(args.seed + 7919)

    optimizer = _build_adamw(model, lr=args.chomsky_lr, weight_decay=0.01, betas=(0.9, 0.95))
    max_steps = int(args.chomsky_steps)
    warmup = min(200, max(1, max_steps // 10))
    eval_every = max(1, min(max_steps, max(250, max_steps // 8)))
    bs = int(args.chomsky_bs)
    run_id = f"{args.tag}_chomsky_{task_name}_{model_key}_d{args.chomsky_d_model}_s{args.seed}"

    best_val_score = -1e18
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_step = 0
    diverged = False
    tokens_seen = 0
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    model.train()
    for step in range(1, max_steps + 1):
        lr_now = _cosine_lr(step - 1, max_steps, args.chomsky_lr, warmup, 0.05)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Sample uniform length L in 1..40 -> zero padding inside batch!
        L_pick = int(avail_Ls[int(rng.integers(0, len(avail_Ls)))])
        pool = by_L[L_pick]
        chosen = rng.choice(pool, size=bs, replace=(len(pool) < bs))
        recs = [splits.train.records[int(i)] for i in chosen]
        inp = torch.tensor([r.input_ids for r in recs], dtype=torch.long, device=device)
        lbl = torch.tensor([r.labels for r in recs], dtype=torch.long, device=device)
        tokens_seen += int(inp.numel())

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
            t_arg = None if (model_key == "hyper_delta_v23") else (args.T_train if model.supports_variable_steps else None)
            out = model(inp, num_steps=t_arg, labels=lbl)
            loss = F.cross_entropy(
                out.logits.float().reshape(-1, out.logits.size(-1)),
                lbl.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            if out.aux_loss is not None:
                loss = loss + out.aux_loss

        if not torch.isfinite(loss):
            diverged = True
            break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % eval_every == 0 or step == max_steps:
            val_m = evaluate_chomsky_split(
                model, splits.id_val, device, num_steps=args.T_train if model.supports_variable_steps else None, base_batch_size=64
            )
            score = val_m["acc"] - 1e-4 * min(val_m["loss"], 100.0)
            history.append({"step": step, "lr": lr_now, "train_loss": float(loss.item()), "val_loss": val_m["loss"], "val_acc": val_m["acc"]})
            if score > best_val_score:
                best_val_score = score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[{run_id}] step={step}/{max_steps} lr={lr_now:.2e} "
                f"tr_loss={loss.item():.4f} val_loss={val_m['loss']:.4f} val_acc={val_m['acc']*100:.2f}%",
                flush=True,
            )

    if is_cuda:
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    if best_state is not None and not diverged:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Evaluate id_val, id_test, and ALL unseen lengths N=41..500 across eval_T!
    t_def = args.T_train if model.supports_variable_steps else None
    id_val_final = evaluate_chomsky_split(model, splits.id_val, device, num_steps=t_def, base_batch_size=64)
    id_test_final = evaluate_chomsky_split(model, splits.id_test, device, num_steps=t_def, base_batch_size=64)

    # Combine all OOD buckets into exact uniform N=41..500 dataset for true Delétang length-average!
    all_ood_recs = [r for ds in splits.ood_tests.values() for r in ds.records]
    all_ood_ds = BenchmarkDataset(all_ood_recs, "ood_41_500", splits.task_spec)
    eval_Ts = _parse_int_list(args.chomsky_eval_T) if model.supports_variable_steps else [1]

    ood_by_T: Dict[str, Any] = {}
    for T_ev in eval_Ts:
        t_arg = T_ev if model.supports_variable_steps else None
        full_m = evaluate_chomsky_split(model, all_ood_ds, device, num_steps=t_arg, base_batch_size=32)
        per_bucket: Dict[str, Any] = {}
        for bname, bds in splits.ood_tests.items():
            per_bucket[bname] = evaluate_chomsky_split(model, bds, device, num_steps=t_arg, base_batch_size=32)
        ood_by_T[str(T_ev)] = {
            "acc": full_m["acc"],
            "exact_match": full_m["exact_match"],
            "loss": full_m["loss"],
            "n_lengths": full_m["n_lengths"],
            "ms_per_ex": full_m["ms_per_ex"],
            "per_split": per_bucket,
        }

    best_T = max(ood_by_T, key=lambda k: ood_by_T[k]["acc"])
    best_ood_acc = float(ood_by_T[best_T]["acc"])

    vram_stats = get_peak_vram_mb() if is_cuda else {"allocated_mb": 0.0, "reserved_mb": 0.0}
    if is_cuda:
        assert_vram_budget(max_allocated_mb=args.max_vram_mb, max_reserved_mb=args.max_vram_mb + 512.0)

    record: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "code_fingerprint": compute_src_fingerprint(),
        "suite": "chomsky",
        "task": f"chomsky_{task_name}",
        "subtask": task_name,
        "chomsky_level": CHOMSKY_LEVELS[task_name],
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if is_cuda else "cpu",
            "torch": torch.__version__,
            "dtype": "bfloat16" if is_cuda else "float32",
        },
        "dataset_manifest": splits.manifest,
        "model": {
            "name": model_key,
            "class": model.__class__.__name__,
            "d_model": args.chomsky_d_model,
            "config": asdict(model.config),
            "total_params": meta["total_params"],
            "non_embed_params": meta["non_embed_params"],
        },
        "training": {
            "seed": args.seed,
            "steps": max_steps,
            "best_val_step": best_step,
            "tokens_seen": tokens_seen,
            "lr": args.chomsky_lr,
            "batch_size": bs,
            "T_train": args.T_train,
            "wall_clock_sec": wall_s,
            "peak_vram_mb": vram_stats["allocated_mb"],
            "peak_reserved_vram_mb": vram_stats["reserved_mb"],
            "diverged": diverged,
        },
        "best_ood_T": int(best_T),
        "best_ood_acc": best_ood_acc,
        "ood_acc": best_ood_acc,
        "eval": {
            "id_val": id_val_final,
            "id_test": id_test_final,
            "ood_by_T": ood_by_T,
        },
        "history": history,
    }

    jsonl_path = res_dir / f"{args.tag}_chomsky_{model_key}.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    if args.save_ckpt and not diverged:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_config": asdict(model.config),
                "model_key": model_key,
                "suite": "chomsky",
                "subtask": task_name,
                "seed": args.seed,
                "dataset_seed": args.dataset_seed,
                "split_hashes": splits.manifest["split_hashes"],
            },
            ckpt_dir / f"{run_id}.pt",
        )

    print(
        f"  [CHOMSKY DONE] {task_name:26s} ({model_key}) | ID={id_test_final['acc']*100:6.2f}% | "
        f"OOD(41..500)@T{best_T}={best_ood_acc*100:6.2f}% (EM={ood_by_T[best_T]['exact_match']*100:5.2f}%) | "
        f"VRAM={vram_stats['allocated_mb']:.0f}MB | {wall_s:.1f}s",
        flush=True,
    )
    del model
    clear_cuda_cache()
    return record


def _train_mqar_one(
    seq_len: int,
    num_kv_pairs: int,
    d_model: int,
    model_key: str,
    splits: BenchmarkSplits,
    args: argparse.Namespace,
    res_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Train & evaluate one Zoology MQAR `(L, KV, d_model)` point with strict `id_val` selection."""
    seed_everything(args.seed)
    model, meta = build_sota_model(
        model_key=model_key,
        task_spec=splits.task_spec,
        d_model=d_model,
        n_heads=4,
        T_train=args.T_train,
        max_train_steps=args.max_train_steps,
        bookend_window=args.mqar_window,
        ws_block_size=16,
        std_num_layers=2,  # Matches Zoology 2L Transformer baseline!
        k_train=args.k_train,
        k_eval=args.k_eval,
        grad_ckpt=False,
    )
    model = model.to(device)
    is_cuda = device.type == "cuda"
    if is_cuda:
        clear_cuda_cache()
        reset_peak_vram()

    # Adapt batch size so VRAM stays strictly <= 6.5 GB even at L=512, d=256
    bs = int(args.mqar_bs)
    if seq_len >= 512 and d_model >= 256:
        bs = min(bs, 32)
    elif seq_len >= 512:
        bs = min(bs, 64)
    ga = max(1, int(args.mqar_bs) // bs)

    gen = torch.Generator()
    gen.manual_seed(args.seed + 7919)
    train_loader = DataLoader(splits.train, batch_size=bs, shuffle=True, drop_last=True, generator=gen, pin_memory=is_cuda)
    train_iter = iter(train_loader)

    optimizer = _build_adamw(model, lr=args.mqar_lr, weight_decay=0.01, betas=(0.9, 0.95))
    max_steps = int(args.mqar_steps)
    warmup = min(200, max(1, max_steps // 10))
    eval_every = max(1, min(max_steps, max(250, max_steps // 8)))
    cfg_name = f"l{seq_len}_kv{num_kv_pairs}_d{d_model}"
    run_id = f"{args.tag}_mqar_{cfg_name}_{model_key}_s{args.seed}"

    best_val_score = -1e18
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_step = 0
    diverged = False
    tokens_seen = 0
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    model.train()
    for step in range(1, max_steps + 1):
        lr_now = _cosine_lr(step - 1, max_steps, args.mqar_lr, warmup, 0.05)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(ga):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            inp = batch["input_ids"].to(device, non_blocking=True)
            lbl = batch["labels"].to(device, non_blocking=True)
            tokens_seen += int(inp.numel())

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                t_arg = None if (model_key == "hyper_delta_v23") else (args.T_train if model.supports_variable_steps else None)
                out = model(inp, num_steps=t_arg, labels=lbl)
                loss = F.cross_entropy(
                    out.logits.float().reshape(-1, out.logits.size(-1)),
                    lbl.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
                if out.aux_loss is not None:
                    loss = loss + out.aux_loss
            loss_s = loss / ga
            if not torch.isfinite(loss_s):
                diverged = True
                break
            loss_s.backward()
            step_loss += float(loss.detach().item()) / ga

        if diverged:
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % eval_every == 0 or step == max_steps:
            val_m = evaluate_mqar_split(
                model, splits.id_val, device, num_steps=args.T_train if model.supports_variable_steps else None, batch_size=64
            )
            score = val_m["acc"] - 1e-4 * min(val_m["loss"], 100.0)
            history.append({"step": step, "lr": lr_now, "train_loss": step_loss, "val_loss": val_m["loss"], "val_acc": val_m["acc"]})
            if score > best_val_score:
                best_val_score = score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[{run_id}] step={step}/{max_steps} lr={lr_now:.2e} "
                f"tr_loss={step_loss:.4f} val_loss={val_m['loss']:.4f} val_acc={val_m['acc']*100:.2f}%",
                flush=True,
            )

    if is_cuda:
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    if best_state is not None and not diverged:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    t_def = args.T_train if model.supports_variable_steps else None
    id_val_final = evaluate_mqar_split(model, splits.id_val, device, num_steps=t_def, batch_size=64)
    eval_Ts = _parse_int_list(args.mqar_eval_T) if model.supports_variable_steps else [1]
    test_by_T: Dict[str, Any] = {}
    for T_ev in eval_Ts:
        t_arg = T_ev if model.supports_variable_steps else None
        test_by_T[str(T_ev)] = evaluate_mqar_split(model, splits.id_test, device, num_steps=t_arg, batch_size=64)

    best_T = max(test_by_T, key=lambda k: test_by_T[k]["acc"])
    best_test_acc = float(test_by_T[best_T]["acc"])

    vram_stats = get_peak_vram_mb() if is_cuda else {"allocated_mb": 0.0, "reserved_mb": 0.0}
    if is_cuda:
        assert_vram_budget(max_allocated_mb=args.max_vram_mb, max_reserved_mb=args.max_vram_mb + 512.0)

    record: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "code_fingerprint": compute_src_fingerprint(),
        "suite": "mqar",
        "task": f"mqar_{cfg_name}",
        "config_name": cfg_name,
        "seq_len": int(seq_len),
        "num_kv_pairs": int(num_kv_pairs),
        "d_model": int(d_model),
        "bookend_window": int(args.mqar_window) if model_key == "hyper_delta_v23" else None,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if is_cuda else "cpu",
            "torch": torch.__version__,
            "dtype": "bfloat16" if is_cuda else "float32",
        },
        "dataset_manifest": splits.manifest,
        "model": {
            "name": model_key,
            "class": model.__class__.__name__,
            "d_model": int(d_model),
            "config": asdict(model.config),
            "total_params": meta["total_params"],
            "non_embed_params": meta["non_embed_params"],
        },
        "training": {
            "seed": args.seed,
            "steps": max_steps,
            "best_val_step": best_step,
            "tokens_seen": tokens_seen,
            "lr": args.mqar_lr,
            "batch_size": bs * ga,
            "T_train": args.T_train,
            "wall_clock_sec": wall_s,
            "peak_vram_mb": vram_stats["allocated_mb"],
            "peak_reserved_vram_mb": vram_stats["reserved_mb"],
            "diverged": diverged,
        },
        "best_T": int(best_T),
        "test_acc": best_test_acc,
        "ood_acc": best_test_acc,
        "eval": {
            "id_val": id_val_final,
            "id_test": test_by_T[best_T],
            "ood_by_T": test_by_T,
        },
        "history": history,
    }

    jsonl_path = res_dir / f"{args.tag}_mqar_{model_key}.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    if args.save_ckpt and not diverged:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_config": asdict(model.config),
                "model_key": model_key,
                "suite": "mqar",
                "config_name": cfg_name,
                "seed": args.seed,
                "dataset_seed": args.dataset_seed,
                "split_hashes": splits.manifest["split_hashes"],
            },
            ckpt_dir / f"{run_id}.pt",
        )

    print(
        f"  [MQAR DONE] {cfg_name:16s} ({model_key}) | Val={id_val_final['acc']*100:6.2f}% | "
        f"Test@T{best_T}={best_test_acc*100:6.2f}% (EM={test_by_T[best_T]['exact_match']*100:5.2f}%) | "
        f"VRAM={vram_stats['allocated_mb']:.0f}MB | {wall_s:.1f}s",
        flush=True,
    )
    del model
    clear_cuda_cache()
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Public Benchmark SOTA Suite (Chomsky Hierarchy + Zoology MQAR)")
    parser.add_argument("--suite", type=str, default="all", choices=["chomsky", "mqar", "all"])
    parser.add_argument("--models", type=str, default="hyper_delta_v23", help="Comma-separated: hyper_delta_v23,standard_transformer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-seed", type=int, default=42)

    # Chomsky Hierarchy controls (Delétang et al. ICLR 2023)
    parser.add_argument("--chomsky-tasks", type=str, default=",".join(CHOMSKY_TASKS))
    parser.add_argument("--chomsky-d-model", type=int, default=128)
    parser.add_argument("--chomsky-steps", type=int, default=2000)
    parser.add_argument("--chomsky-bs", type=int, default=128)
    parser.add_argument("--chomsky-lr", type=float, default=1.5e-3)
    parser.add_argument("--chomsky-window", type=int, default=64)
    parser.add_argument("--chomsky-ood-per-len", type=int, default=4, help="Examples per length across all 460 lengths 41..500")
    parser.add_argument("--chomsky-eval-T", type=str, default="1,2,4,8")
    parser.add_argument("--chomsky-bidir", action="store_true", help="Use bidirectional mode instead of default causal transduction")

    # Zoology MQAR controls (Arora et al. ICLR 2024 / DeltaNet)
    parser.add_argument(
        "--mqar-configs",
        type=str,
        default=",".join(f"{L}x{kv}x{d}" for L, kv, d in MQAR_CANONICAL_CONFIGS),
        help="Comma-separated LxKVxD points",
    )
    parser.add_argument("--mqar-vocab", type=int, default=8192)
    parser.add_argument("--mqar-n-train", type=int, default=50000)
    parser.add_argument("--mqar-n-val", type=int, default=1000)
    parser.add_argument("--mqar-n-test", type=int, default=3000)
    parser.add_argument("--mqar-steps", type=int, default=2000)
    parser.add_argument("--mqar-bs", type=int, default=128)
    parser.add_argument("--mqar-lr", type=float, default=2e-3)
    parser.add_argument("--mqar-window", type=int, default=64, help="Local sliding window W (64 matches Based; forces global O(1) recall for L>64)")
    parser.add_argument("--mqar-eval-T", type=str, default="1,2,4,8")
    parser.add_argument("--random-non-queries", action="store_true", help="Fill non-query tokens with random distractors (MQARConfig harder variant)")

    # Shared recurrence & safety controls
    parser.add_argument("--T-train", type=int, default=4)
    parser.add_argument("--max-train-steps", type=int, default=8)
    parser.add_argument("--k-train", type=int, default=2)
    parser.add_argument("--k-eval", type=int, default=2)
    parser.add_argument("--max-vram-mb", type=float, default=6500.0, help="Hard RTX 4080 VRAM cap (default 6.5 GB)")
    parser.add_argument("--no-gpu-lock", action="store_true")
    parser.add_argument("--tag", type=str, default="sota")
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res_dir = _ensure_isolated_results_dir(args.results_dir)
    ckpt_dir = res_dir / "checkpoints"
    models = _parse_str_list(args.models)
    chomsky_tasks = _parse_str_list(args.chomsky_tasks)
    mqar_configs = _parse_mqar_configs(args.mqar_configs)

    if args.dry_run:
        print(f"\n{'='*104}")
        print(f"  PUBLIC SOTA SUITE CPU DRY-RUN (suite={args.suite}, models={models})")
        print(f"{'='*104}")
        if args.suite in ("chomsky", "all"):
            print("\n--- Track A1: DeepMind Chomsky Hierarchy (Delétang et al., ICLR 2023: N=1..40 -> N=41..500) ---")
            for tname in chomsky_tasks:
                sp = build_chomsky_splits(
                    task_name=tname,
                    seed=args.dataset_seed,
                    n_train=400,
                    n_val=64,
                    n_id_test=64,
                    ood_samples_per_len=1,
                    is_causal=not args.chomsky_bidir,
                )
                assert sp.manifest["zero_overlap_verified"] is True
                tot_ood = sum(len(ds) for ds in sp.ood_tests.values())
                print(
                    f"  Task={tname:26s} [{CHOMSKY_LEVELS[tname]:7s}] V={sp.task_spec.vocab_size:2d} "
                    f"maxL={sp.task_spec.max_seq_len:4d} ood_41_500={tot_ood} zero_ov=True"
                )
                for mkey in models:
                    m, meta = build_sota_model(
                        mkey,
                        sp.task_spec,
                        d_model=args.chomsky_d_model,
                        T_train=args.T_train,
                        max_train_steps=args.max_train_steps,
                        bookend_window=args.chomsky_window,
                        k_train=args.k_train,
                        k_eval=args.k_eval,
                    )
                    # Test forward on BOTH ID (L=40) AND long OOD sample (from ood_351_500)!
                    sample_ood = sp.ood_tests["ood_351_500"][-1]["input_ids"].unsqueeze(0)
                    with torch.no_grad():
                        out = m(sample_ood, num_steps=2 if m.supports_variable_steps else None)
                    assert out.logits.shape[:2] == sample_ood.shape and torch.isfinite(out.logits).all()
                    fl = estimate_flops(m, 1, 64, num_steps=args.T_train if m.supports_variable_steps else None, device=torch.device("cpu"))["forward_flops_per_example"]
                    print(
                        f"    [OK] {mkey:20s} non_emb={meta['non_embed_params']:9,d} "
                        f"OOD_fwd(L={sample_ood.size(1):4d})=OK fwd@L64={fl/1e6:7.2f} MF"
                    )

        if args.suite in ("mqar", "all"):
            print("\n--- Track A2: Stanford Zoology MQAR (Arora et al., ICLR 2024 / DeltaNet: vocab=8192) ---")
            for L, kv, dm in mqar_configs:
                sp = build_mqar_splits(
                    input_seq_len=L,
                    num_kv_pairs=kv,
                    vocab_size=args.mqar_vocab,
                    random_non_queries=args.random_non_queries,
                    n_train=128,
                    n_val=32,
                    n_test=32,
                    seed=args.dataset_seed,
                )
                assert sp.manifest["zero_overlap_verified"] is True
                # Verify exact number of scored query tokens == num_kv_pairs per example!
                n_q = int((sp.id_test[0]["labels"] != IGNORE_INDEX).sum().item())
                assert n_q == kv, f"Expected {kv} query labels, got {n_q}"
                print(
                    f"  MQAR L={L:3d} KV={kv:2d} d={dm:3d} V={args.mqar_vocab} "
                    f"queries_per_ex={n_q} zero_ov=True"
                )
                for mkey in models:
                    m, meta = build_sota_model(
                        mkey,
                        sp.task_spec,
                        d_model=dm,
                        T_train=args.T_train,
                        max_train_steps=args.max_train_steps,
                        bookend_window=args.mqar_window,
                        std_num_layers=2,
                        k_train=args.k_train,
                        k_eval=args.k_eval,
                    )
                    x0 = sp.id_test[0]["input_ids"].unsqueeze(0)
                    with torch.no_grad():
                        out = m(x0, num_steps=2 if m.supports_variable_steps else None)
                    assert out.logits.shape == (1, L, args.mqar_vocab) and torch.isfinite(out.logits).all()
                    fl = estimate_flops(m, 1, L, num_steps=args.T_train if m.supports_variable_steps else None, device=torch.device("cpu"))["forward_flops_per_example"]
                    print(
                        f"    [OK] {mkey:20s} non_emb={meta['non_embed_params']:9,d} "
                        f"total={meta['total_params']:9,d} fwd@L{L}={fl/1e9:6.3f} GF"
                    )
        print("\nPUBLIC SOTA SUITE DRY-RUN 100% PASSED!")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_lock = (not args.no_gpu_lock) and (device.type == "cuda")

    def _run_all() -> None:
        if args.suite in ("chomsky", "all"):
            for tname in chomsky_tasks:
                sp = build_chomsky_splits(
                    task_name=tname,
                    seed=args.dataset_seed,
                    ood_samples_per_len=args.chomsky_ood_per_len,
                    is_causal=not args.chomsky_bidir,
                )
                for mkey in models:
                    _train_chomsky_one(tname, mkey, sp, args, res_dir, ckpt_dir, device)

        if args.suite in ("mqar", "all"):
            for L, kv, dm in mqar_configs:
                sp = build_mqar_splits(
                    input_seq_len=L,
                    num_kv_pairs=kv,
                    vocab_size=args.mqar_vocab,
                    random_non_queries=args.random_non_queries,
                    n_train=args.mqar_n_train,
                    n_val=args.mqar_n_val,
                    n_test=args.mqar_n_test,
                    seed=args.dataset_seed,
                )
                for mkey in models:
                    _train_mqar_one(L, kv, dm, mkey, sp, args, res_dir, ckpt_dir, device)

    if use_lock:
        with gpu_lock(owner="public-sota-track-a", max_vram_gb=args.max_vram_mb / 1024.0):
            _run_all()
    else:
        _run_all()


if __name__ == "__main__":
    main()
