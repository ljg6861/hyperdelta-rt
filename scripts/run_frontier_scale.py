"""Frontier 50M & 125M Scale-Up Runner for Colab 96 GB Blackwell G4 / 80 GB H100 (Section 8.12).

Evaluates `HyperDelta-RT v2.3` against exact ±3% iso-parameter GPT-class `StandardTransformer (12L)`,
`StandardTransformer (4L ref)`, `StandardTransformer (10L iso-FLOP)`, and `Huginn (1P+2C+1C)` across:
  1. `sudoku9x9`: Real 9x9 Hard Backtracking Sudoku (`81` cells, `3x3` boxes, `V=11`, ZERO CoT,
     `id_test` bt==0, `ood_hard` bt>=1, `ood_very_hard` bt>=2) + full 2D `(K=1..16 x T=8..64)` X-Ray.
  2. `frontier_lm`: Long-Context Real LM (`fineweb_edu` / `wikitext103` / `tinystories_local`,
     `seq_len=1024 -> 2048 & 4096` OOD, 0% doc/16-gram overlap, exact PPL & BPB + exact KV-cache MB).

CRITICAL ISOLATION & SECTION 8.12 OPTIMIZATIONS:
- Strictly writes ALL JSONLs to `results/frontier/` and checkpoints to `results/frontier/checkpoints/`
  (refuses writing into root `results/`, keeping `results/*.jsonl` 100% pure `3m`).
- Applies `@theorist`'s 3 zero-param Section 8.12 scaling catches on `HyperDelta-RT v2.3`:
  (1) `n_ws_heads = 12` (`50m`) / `18` (`125m`) -> exact `dh_w = 64` FlashAttention TensorCore alignment,
  (2) `bidir_local_window = 96` on `sudoku9x9` -> 100.0% 1-hop visibility across all 27 9x9 units,
  (3) `bookend_window = 512, ws_block_size = 64` on `frontier_lm` -> `3.60 / 5.44 MB` O(1) KV-cache!
- Supports `--compile` (`torch.compile(mode="default", dynamic=False)` on training forward ONLY while
  keeping `raw_model` clean for `estimate_flops`, `evaluate_split`, and `state_dict` checkpoints!) and
  `--no-grad-ckpt` (with `max_train_steps=12` cap for +33% speedup on 96 GB G4 Blackwell).
- RAM-safe for `PackedLMDataset` (never materializes `train.records` Python lists on 100M-token corpora).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.baselines import HuginnRecurrentTransformer, StandardTransformer
from src.benchmarks.base import BenchmarkSplits, make_collate_fn
from src.benchmarks.frontier_lm import PackedLMDataset, build_frontier_lm_splits
from src.benchmarks.sudoku9x9 import build_sudoku9_splits
from src.common import BaseModel, ModelConfig, ModelOutput, TaskSpec, seed_everything
from src.gpu_lock import (
    assert_vram_budget,
    clear_cuda_cache,
    get_peak_vram_mb,
    gpu_lock,
    reset_peak_vram,
)
from src.metrics import compute_depth_scaling_summary, count_params, estimate_flops
from src.models.hyper_delta_v22 import HyperDeltaV22
from src.models.hyper_delta_v23 import HyperDeltaV23
from src.trainer import (
    _build_adamw,
    _cosine_lr,
    _val_selection_score,
    compute_src_fingerprint,
    evaluate_split,
)

DEFAULT_RESULTS_DIR = "results/frontier"

FRONTIER_TIERS: Dict[str, Dict[str, Any]] = {
    "50m": {
        "ref_non_embed_params": 50_603_008,
        "d_model": 1024,
        "n_heads": 16,           # head_dim = 64, divisible by 4 (bidir safe)
        "d_ff": 2752,            # 4L Std = 50,603,008 non-embed
        "d_w": 768,              # 0.75 * 1024
        "n_ws_heads": 12,        # exact dh_w = 64 FlashAttention TensorCore alignment!
        "m_slots": 32,
        "bookend_window_lm": 512,
        "ws_block_size_lm": 64,
        "bidir_local_window_sud": 96,  # 100.0% 1-hop 27-unit 9x9 Sudoku coverage
        "iso_flop_layers": 10,
        "huginn_d_ff": 2624,     # 50.94M (+0.67%)
        "deep_std": {            # GPT-class 12L iso-param: 50.44M (-0.31%), dh = 64
            "num_layers": 12,
            "d_model": 576,
            "n_heads": 9,
            "d_ff": 1664,
        },
        "lm_default_bs": 32,
        "lm_default_accum": 2,
        "lm_default_eval_bs": 4,
        "lm_default_lr_grid": (1.5e-4, 3e-4, 6e-4),
        "lm_default_token_budget": 200_000_000,
        "sud_default_bs": 128,
        "sud_default_accum": 1,
        "sud_default_eval_bs": 64,
        "sud_default_lr_grid": (3e-4, 1e-3, 3e-3),
        "sud_default_steps": 10_000,
    },
    "125m": {
        "ref_non_embed_params": 123_876_864,
        "d_model": 1536,
        "n_heads": 24,           # head_dim = 64, divisible by 4 (bidir safe)
        "d_ff": 4672,            # 4L Std = 123,876,864 non-embed
        "d_w": 1152,             # 0.75 * 1536
        "n_ws_heads": 18,        # exact dh_w = 64 FlashAttention TensorCore alignment!
        "m_slots": 48,
        "bookend_window_lm": 512,
        "ws_block_size_lm": 64,
        "bidir_local_window_sud": 96,
        "iso_flop_layers": 10,
        "huginn_d_ff": 4480,     # 124.47M (+0.48%)
        "deep_std": {            # GPT-class 12L iso-param: 125.26M (+1.12%), dh = 64
            "num_layers": 12,
            "d_model": 896,
            "n_heads": 14,
            "d_ff": 2688,
        },
        "lm_default_bs": 16,
        "lm_default_accum": 4,
        "lm_default_eval_bs": 2,
        "lm_default_lr_grid": (1e-4, 2e-4, 4e-4),
        "lm_default_token_budget": 300_000_000,
        "sud_default_bs": 128,
        "sud_default_accum": 1,
        "sud_default_eval_bs": 32,
        "sud_default_lr_grid": (1.5e-4, 3e-4, 1e-3),
        "sud_default_steps": 12_000,
    },
}

SUPPORTED_MODELS: Tuple[str, ...] = (
    "standard_iso_param",
    "standard_4l_ref",
    "standard_iso_flop",
    "huginn",
    "hyper_delta_v23",
    "hyper_delta_v22",
)


def _parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def compute_kv_cache_mb_table(
    model_key: str,
    tier: str,
    T_eval_ref: int = 8,
    seq_lens: Sequence[int] = (1024, 2048, 4096, 8192, 16384),
) -> Dict[str, Any]:
    """Exact bf16 streaming KV-cache + recurrent state footprint (MB / sequence)."""
    spec = FRONTIER_TIERS[tier]
    d = spec["d_model"]
    H = spec["n_heads"]
    d_w = spec["d_w"]
    m_slots = spec["m_slots"]
    W = spec["bookend_window_lm"]
    Cw = spec["ws_block_size_lm"]
    dp = spec["deep_std"]
    mib = float(1024 ** 2)

    if model_key in ("hyper_delta_v23", "hyper_delta_v22"):
        dh = d // H
        out: Dict[str, Any] = {"scaling": "O(1)_in_N_and_T", "bookend_window": W, "ws_block_size": Cw}
        for K in (1, 2):
            pre_kv = 2 * (W - 1) * d * 2
            core_delta_M = K * H * dh * dh * 4
            core_ws = K * (2 * (Cw - 1) * d_w + m_slots * d_w) * 2
            coda_conv = K * 2 * d * 2
            coda_kv_a = K * 2 * (W - 1) * (d // 2) * 2
            coda_delta_b = K * (H // 2) * dh * dh * 4
            tot_mb = (pre_kv + core_delta_M + core_ws + coda_conv + coda_kv_a + coda_delta_b) / mib
            out[f"K{K}_any_N_any_T_mb"] = round(tot_mb, 3)
        return out

    table: Dict[str, float] = {}
    for N in seq_lens:
        if model_key == "standard_iso_param":
            b = 2 * dp["num_layers"] * N * dp["d_model"] * 2
        elif model_key == "standard_4l_ref":
            b = 2 * 4 * N * d * 2
        elif model_key == "standard_iso_flop":
            b = 2 * spec["iso_flop_layers"] * N * d * 2
        elif model_key == "huginn":
            b = 2 * (1 + 2 * T_eval_ref + 1) * N * d * 2
        else:
            b = 0
        table[f"N{N}_mb"] = round(b / mib, 3)
    scaling = f"O(T*N)_at_T{T_eval_ref}" if model_key == "huginn" else "O(N)"
    return {"scaling": scaling, **table}


def build_frontier_model(
    task: str,
    model_key: str,
    task_spec: TaskSpec,
    tier: str = "50m",
    T_train: int = 8,
    gradient_checkpointing: bool = True,
    max_train_steps: Optional[int] = None,
    dropout: float = 0.0,
) -> Tuple[BaseModel, Dict[str, Any]]:
    """Construct exact Section 8.12 ±3% iso-param (or iso-FLOP) model for `50m` or `125m`."""
    if tier not in FRONTIER_TIERS:
        raise ValueError(f"Unknown frontier tier '{tier}'. Choose from {list(FRONTIER_TIERS)}")
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model_key '{model_key}'. Choose from {SUPPORTED_MODELS}")

    spec = FRONTIER_TIERS[tier]
    d = spec["d_model"]
    H = spec["n_heads"]
    d_ff = spec["d_ff"]
    max_seq = max(4096, task_spec.max_seq_len) if task == "frontier_lm" else max(256, task_spec.max_seq_len)
    eff_max_t = int(max_train_steps) if max_train_steps is not None else (12 if not gradient_checkpointing else 2 * T_train)

    is_iso_param = True
    if model_key == "standard_iso_param":
        dp = spec["deep_std"]
        cfg = ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=dp["d_model"],
            n_heads=dp["n_heads"],
            d_ff=dp["d_ff"],
            max_seq_len=max_seq,
            dropout=dropout,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=1,
        )
        model: BaseModel = StandardTransformer(cfg, num_layers=dp["num_layers"])
    elif model_key == "standard_4l_ref":
        cfg = ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=d,
            n_heads=H,
            d_ff=d_ff,
            max_seq_len=max_seq,
            dropout=dropout,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=1,
        )
        model = StandardTransformer(cfg, num_layers=4)
    elif model_key == "standard_iso_flop":
        cfg = ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=d,
            n_heads=H,
            d_ff=d_ff,
            max_seq_len=max_seq,
            dropout=dropout,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=1,
        )
        model = StandardTransformer(cfg, num_layers=spec["iso_flop_layers"])
        is_iso_param = False
    elif model_key == "huginn":
        cfg = ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=d,
            n_heads=H,
            d_ff=spec["huginn_d_ff"],
            max_seq_len=max_seq,
            dropout=dropout,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=T_train,
        )
        model = HuginnRecurrentTransformer(
            cfg,
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            bptt_steps=min(4, T_train),
            randomize_depth=True,
            min_train_steps=1,
            max_train_steps=eff_max_t,
        )
    elif model_key in ("hyper_delta_v23", "hyper_delta_v22"):
        if task == "frontier_lm":
            bookend_win = spec["bookend_window_lm"]
            ws_blk = spec["ws_block_size_lm"]
            bidir_loc = 64
        else:
            bookend_win = 256
            ws_blk = 32
            bidir_loc = spec["bidir_local_window_sud"]

        extra: Dict[str, Any] = {
            "m_slots": spec["m_slots"],
            "d_w": spec["d_w"],
            "n_ws_heads": spec["n_ws_heads"],  # exact dh_w = 64 TensorCore alignment
            "d_ff_w": 2 * spec["d_w"],
            "bookend_window": bookend_win,
            "ws_block_size": ws_blk,
            "bidir_local_window": bidir_loc,
            "chunk_size": 64,
            "randomize_depth": True,
            "max_train_steps": eff_max_t,
            "gradient_checkpointing": bool(gradient_checkpointing),
            "compensate_ablation_params": True,
        }
        cfg = ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=d,
            n_heads=H,
            d_ff=d_ff,
            max_seq_len=max_seq,
            dropout=dropout,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=T_train,
            extra=extra,
        )
        cls = HyperDeltaV23 if model_key == "hyper_delta_v23" else HyperDeltaV22
        model = cls(cfg)
    else:
        raise ValueError(f"Unhandled model_key '{model_key}'")

    pinfo = count_params(model)
    ref = spec["ref_non_embed_params"]
    rel_diff = (pinfo["non_embed_params"] - ref) / float(ref)
    if is_iso_param and abs(rel_diff) > 0.03:
        raise AssertionError(
            f"[{tier} | {model_key}] non_embed_params={pinfo['non_embed_params']:,} violates ±3% "
            f"vs ref={ref:,} ({rel_diff:+.2%})"
        )

    meta: Dict[str, Any] = {
        "model_key": model_key,
        "tier": tier,
        "is_iso_param": is_iso_param,
        "total_params": pinfo["total_params"],
        "non_embed_params": pinfo["non_embed_params"],
        "ref_non_embed_params": ref,
        "rel_diff_vs_ref": rel_diff,
        "gradient_checkpointing": bool(gradient_checkpointing),
        "max_train_steps": eff_max_t,
        "kv_cache_mb_bf16": compute_kv_cache_mb_table(model_key, tier, T_eval_ref=T_train),
    }
    if isinstance(model, (HyperDeltaV22, HyperDeltaV23)):
        meta.update(
            {
                "k_train": model.k_train,
                "k_eval": model.k_eval,
                "tau_w_eval": model.tau_w_eval,
                "core_d_ff": model.core_d_ff,
                "d_w": model.d_w,
                "n_ws_heads": model.n_ws_heads,
                "dh_w": model.d_w // model.n_ws_heads,
                "m_slots": model.m_slots,
                "bookend_window": model.bookend_window,
                "ws_block_size": model.ws_block_size,
                "bidir_local_window": model.bidir_local_window,
            }
        )
    return model, meta


def load_frontier_splits(
    task: str,
    dataset_seed: int,
    corpus: str,
    tokenizer_mode: str,
    vocab_size: int,
    seq_len: int,
    ood_seq_lens: Sequence[int],
    max_train_chunks: int,
    max_val_chunks: int,
    max_test_chunks: int,
    max_ood_chunks: int,
    target_raw_mb: float,
    dry_run: bool = False,
) -> BenchmarkSplits:
    if task == "sudoku9x9":
        if dry_run:
            # Use full cached 12k split if already on disk (<0.5s!), else fast tiny split
            full_cache = (
                PROJECT_ROOT
                / "data"
                / "sudoku9x9"
                / f"sudoku9_v1_s{dataset_seed}_tr10000_va500_te500_oh500_ovh500.npz"
            )
            if full_cache.exists():
                return build_sudoku9_splits(seed=dataset_seed, use_cache=True)
            return build_sudoku9_splits(
                seed=dataset_seed,
                n_train=32,
                n_val=8,
                n_test=8,
                n_ood_hard=8,
                n_ood_very_hard=8,
                use_cache=False,
            )
        return build_sudoku9_splits(seed=dataset_seed, use_cache=True)

    if task == "frontier_lm":
        if dry_run:
            return build_frontier_lm_splits(
                seed=dataset_seed,
                corpus=corpus,
                tokenizer_mode=tokenizer_mode,
                vocab_size=min(vocab_size, 4096) if corpus == "tinystories_local" else vocab_size,
                seq_len=seq_len,
                ood_seq_lens=ood_seq_lens,
                max_train_chunks=min(max_train_chunks, 64),
                max_val_chunks=min(max_val_chunks, 8),
                max_test_chunks=min(max_test_chunks, 8),
                max_ood_chunks=min(max_ood_chunks, 4),
                target_raw_mb=min(target_raw_mb, 32.0),
                use_cache=False,
            )
        return build_frontier_lm_splits(
            seed=dataset_seed,
            corpus=corpus,
            tokenizer_mode=tokenizer_mode,
            vocab_size=vocab_size,
            seq_len=seq_len,
            ood_seq_lens=ood_seq_lens,
            max_train_chunks=max_train_chunks,
            max_val_chunks=max_val_chunks,
            max_test_chunks=max_test_chunks,
            max_ood_chunks=max_ood_chunks,
            target_raw_mb=target_raw_mb,
            use_cache=True,
        )
    raise ValueError(f"Unknown frontier task '{task}'. Choose from ('sudoku9x9', 'frontier_lm').")


def _rep_train_seq_len(splits: BenchmarkSplits) -> int:
    """RAM-safe representative sequence length (never materializes PackedLMDataset.records!)."""
    if isinstance(splits.train, PackedLMDataset):
        return max(16, int(splits.train._seq_len))
    n = min(128, len(splits.train))
    if n == 0:
        return int(splits.task_spec.max_seq_len)
    return int(round(float(np.mean([len(splits.train.records[i].input_ids) for i in range(n)]))))


def _split_bpt(splits: BenchmarkSplits, split_name: str) -> Optional[float]:
    bpt_map = splits.manifest.get("bytes_per_token", {})
    if isinstance(bpt_map, dict) and split_name in bpt_map:
        return float(bpt_map[split_name])
    return splits.task_spec.bytes_per_token


def train_and_eval_frontier(
    raw_model: BaseModel,
    splits: BenchmarkSplits,
    run_id: str,
    task: str,
    model_key: str,
    seed: int,
    lr: float,
    max_steps: int,
    batch_size: int,
    grad_accum_steps: int,
    eval_batch_size: int,
    warmup_steps: int,
    eval_every: int,
    weight_decay: float,
    grad_clip: float,
    T_train: int,
    eval_depths: Sequence[int],
    results_dir: str,
    jsonl_name: str,
    compile_model: bool = False,
    max_vram_gb: float = 88.0,
    use_gpu_lock: bool = False,
    lock_owner: str = "frontier-g4",
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Protocol Sec 5 compliant Frontier trainer with safe torch.compile & PackedLMDataset RAM hygiene."""

    def _inner() -> Dict[str, Any]:
        seed_everything(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_cuda = device.type == "cuda"
        if is_cuda:
            torch.set_float32_matmul_precision("high")

        raw_model.to(device)
        pinfo = count_params(raw_model)
        task_spec = splits.task_spec
        t_train_eff = int(T_train) if raw_model.supports_variable_steps else 1
        fwd_t_arg = None if (raw_model.supports_variable_steps and getattr(raw_model, "randomize_depth", False)) else (
            t_train_eff if raw_model.supports_variable_steps else None
        )

        # Estimate per-step training FLOPs on uncompiled raw_model BEFORE torch.compile!
        rep_len = _rep_train_seq_len(splits)
        step_flop_est = estimate_flops(
            raw_model,
            batch_size=batch_size * grad_accum_steps,
            seq_len=rep_len,
            num_steps=t_train_eff if raw_model.supports_variable_steps else None,
            device=device,
            include_backward_est=True,
        )

        train_model: nn.Module = raw_model
        if compile_model and is_cuda:
            # Section 8.12: mode="default", dynamic=False (NOT reduce-overhead with randomize_depth=True!)
            # Raise Dynamo cache limit above max_train_steps so all randomized T draws stay compiled!
            torch._dynamo.config.cache_size_limit = max(32, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
            train_model = torch.compile(raw_model, mode="default", dynamic=False)

        collate = make_collate_fn(pad_token_id=task_spec.pad_token_id, ignore_index=task_spec.ignore_index)
        gen = torch.Generator()
        gen.manual_seed(seed + 7919)
        train_loader = DataLoader(
            splits.train,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            collate_fn=collate,
            generator=gen,
            num_workers=0,
            pin_memory=is_cuda,
        )

        optimizer = _build_adamw(raw_model, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

        if is_cuda:
            clear_cuda_cache()
            reset_peak_vram()

        best_val_score = -1e18
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_step = 0
        diverged = False
        tokens_seen = 0
        history: List[Dict[str, Any]] = []

        train_iter = iter(train_loader)
        t_start = time.perf_counter()
        t_log = t_start
        toks_since_log = 0

        raw_model.train()
        for step in range(1, max_steps + 1):
            lr_now = _cosine_lr(step - 1, max_steps, lr, warmup_steps, 0.05)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_aux_val = 0.0

            for _ in range(grad_accum_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    batch = next(train_iter)

                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                n_toks = int(attention_mask.sum().item())
                tokens_seen += n_toks
                toks_since_log += n_toks

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                    out: ModelOutput = train_model(
                        input_ids,
                        num_steps=fwd_t_arg,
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
                        step_aux_val += float(out.aux_loss.detach().item()) / grad_accum_steps

                loss_scaled = loss / grad_accum_steps
                if not torch.isfinite(loss_scaled):
                    diverged = True
                    break
                loss_scaled.backward()
                step_loss_val += float(ce_loss.detach().item()) / grad_accum_steps

            if diverged:
                break

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
            optimizer.step()

            if eval_every > 0 and (step % eval_every == 0 or step == max_steps):
                if is_cuda:
                    torch.cuda.synchronize(device)
                dt_log = max(1e-6, time.perf_counter() - t_log)
                tok_s = toks_since_log / dt_log
                t_log = time.perf_counter()
                toks_since_log = 0

                val_metrics = evaluate_split(
                    raw_model,
                    splits.id_val,
                    batch_size=eval_batch_size,
                    device=device,
                    num_steps=t_train_eff if raw_model.supports_variable_steps else None,
                    use_amp=True,
                    amp_dtype=torch.bfloat16,
                    pad_token_id=task_spec.pad_token_id,
                    bytes_per_token=_split_bpt(splits, "id_val"),
                )
                raw_model.train()
                history.append(
                    {
                        "step": step,
                        "lr": lr_now,
                        "tokens_seen": tokens_seen,
                        "tok_per_sec": tok_s,
                        "train_loss": step_loss_val,
                        "train_aux_loss": step_aux_val,
                        "val_loss": val_metrics["loss"],
                        "val_acc": val_metrics["acc"],
                        "val_ppl": val_metrics["ppl"],
                        "val_bpb": val_metrics.get("bpb"),
                    }
                )
                sc = _val_selection_score(val_metrics, task_spec.primary_metric)
                if sc > best_val_score:
                    best_val_score = sc
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

                metric_str = (
                    f"val_ppl={val_metrics['ppl']:.3f} val_bpb={val_metrics.get('bpb', float('nan')):.4f}"
                    if task_spec.primary_metric == "bpb"
                    else f"val_em={val_metrics['acc']*100:.2f}%"
                )
                print(
                    f"[{run_id}] step={step}/{max_steps} ({tokens_seen/1e6:.1f}M tok, {tok_s/1e3:.1f}k tok/s) "
                    f"lr={lr_now:.2e} tr_loss={step_loss_val:.4f} val_loss={val_metrics['loss']:.4f} {metric_str}",
                    flush=True,
                )

        if is_cuda:
            torch.cuda.synchronize(device)
        wall_clock_sec = time.perf_counter() - t_start

        if best_state is not None and not diverged:
            raw_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        eval_T_default = t_train_eff if raw_model.supports_variable_steps else None
        id_val_final = evaluate_split(
            raw_model,
            splits.id_val,
            batch_size=eval_batch_size,
            device=device,
            num_steps=eval_T_default,
            use_amp=True,
            amp_dtype=torch.bfloat16,
            pad_token_id=task_spec.pad_token_id,
            bytes_per_token=_split_bpt(splits, "id_val"),
        )
        id_test_final = evaluate_split(
            raw_model,
            splits.id_test,
            batch_size=eval_batch_size,
            device=device,
            num_steps=eval_T_default,
            use_amp=True,
            amp_dtype=torch.bfloat16,
            pad_token_id=task_spec.pad_token_id,
            bytes_per_token=_split_bpt(splits, "id_test"),
        )

        # Evaluate OOD splits across `eval_depths` (shrinking eval_bs cleanly on 4096-tok OOD!)
        depths_to_eval = tuple(eval_depths) if raw_model.supports_variable_steps else (1,)
        ood_by_T: Dict[str, Dict[str, Any]] = {}
        depths_list: List[int] = []
        scores_list: List[float] = []
        higher_is_better = task_spec.primary_metric not in ("ppl", "bpb", "loss")

        for T_ev in depths_to_eval:
            per_split: Dict[str, Any] = {}
            for ood_name, ood_ds in splits.ood_tests.items():
                ood_len = int(ood_ds._seq_len) if isinstance(ood_ds, PackedLMDataset) else task_spec.max_seq_len
                if task == "frontier_lm" and ood_len >= 4096:
                    bs_ood = max(1, min(eval_batch_size, 2))
                elif task == "frontier_lm" and ood_len >= 2048:
                    bs_ood = max(1, min(eval_batch_size, 4))
                else:
                    bs_ood = eval_batch_size
                per_split[ood_name] = evaluate_split(
                    raw_model,
                    ood_ds,
                    batch_size=bs_ood,
                    device=device,
                    num_steps=int(T_ev) if raw_model.supports_variable_steps else None,
                    use_amp=True,
                    amp_dtype=torch.bfloat16,
                    pad_token_id=task_spec.pad_token_id,
                    bytes_per_token=_split_bpt(splits, ood_name),
                )
            macro_acc = float(np.mean([r["acc"] for r in per_split.values()]))
            macro_loss = float(np.mean([r["loss"] for r in per_split.values()]))
            macro_fl = float(np.mean([r["flops_per_ex"] for r in per_split.values()]))
            macro_ms = float(np.mean([r["ms_per_ex"] for r in per_split.values()]))
            entry: Dict[str, Any] = {
                "acc": macro_acc,
                "loss": macro_loss,
                "flops_per_ex": macro_fl,
                "ms_per_ex": macro_ms,
                "avg_steps": float(np.mean([r["avg_steps"] for r in per_split.values()])),
                "per_split": per_split,
            }
            if task_spec.primary_metric == "bpb":
                macro_bpb = float(np.mean([r.get("bpb", float("nan")) for r in per_split.values()]))
                macro_ppl = float(np.mean([r["ppl"] for r in per_split.values()]))
                entry["bpb"] = macro_bpb
                entry["ppl"] = macro_ppl
                scores_list.append(-macro_bpb)
            else:
                scores_list.append(macro_acc)
            depths_list.append(int(T_ev))
            ood_by_T[str(T_ev)] = entry

        depth_summary = compute_depth_scaling_summary(depths_list, scores_list)

        vram_stats = get_peak_vram_mb() if is_cuda else {"allocated_mb": 0.0, "reserved_mb": 0.0}
        if is_cuda:
            assert_vram_budget(
                max_allocated_mb=max_vram_gb * 1024.0,
                max_reserved_mb=(max_vram_gb + 4.0) * 1024.0,
            )

        record: Dict[str, Any] = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "code_fingerprint": compute_src_fingerprint(),
            "task": task,
            "dataset_manifest": splits.manifest,
            "hardware": {
                "gpu": torch.cuda.get_device_name(0) if is_cuda else "cpu",
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "dtype": "bfloat16",
                "compiled": bool(compile_model and is_cuda),
            },
            "model": {
                "name": model_key,
                "class": raw_model.__class__.__name__,
                "config": {
                    k: v
                    for k, v in raw_model.config.__dict__.items()
                    if not k.startswith("_")
                },
                **pinfo,
            },
            "frontier_meta": meta or {},
            "training": {
                "seed": seed,
                "steps": max_steps,
                "best_val_step": best_step,
                "tokens_seen": int(tokens_seen),
                "lr": lr,
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum_steps,
                "T_train": fwd_t_arg,
                "train_flops": float(step_flop_est.get("train_step_flops_est", 0.0) * max_steps),
                "wall_clock_sec": float(wall_clock_sec),
                "peak_vram_mb": float(vram_stats["allocated_mb"]),
                "peak_reserved_vram_mb": float(vram_stats["reserved_mb"]),
                "diverged": bool(diverged),
            },
            "eval": {
                "id_val": id_val_final,
                "id_test": id_test_final,
                "ood_by_T": ood_by_T,
                "depth_scaling_summary": depth_summary,
            },
            "history": history,
        }

        out_dir = Path(results_dir)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / jsonl_name
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        record["jsonl_path"] = str(jsonl_path)
        return record

    if use_gpu_lock and torch.cuda.is_available():
        with gpu_lock(owner=lock_owner, max_vram_gb=max_vram_gb):
            try:
                return _inner()
            finally:
                clear_cuda_cache()
    else:
        try:
            return _inner()
        finally:
            if torch.cuda.is_available():
                clear_cuda_cache()


def run_2d_sudoku9_eval(
    model: BaseModel,
    splits: BenchmarkSplits,
    k_grid: Sequence[int],
    t_grid: Sequence[int],
    base_eval_bs: int,
) -> Dict[str, Any]:
    """Evaluate Frontier 9x9 Sudoku HyperDelta-RT across 2D (K, T) grid on BOTH ood_hard & ood_very_hard."""
    assert isinstance(model, (HyperDeltaV22, HyperDeltaV23))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    orig_k = model.k_eval
    grid_res: Dict[str, Any] = {}

    for k_val in k_grid:
        k_key = f"K{k_val}"
        grid_res[k_key] = {}
        model.k_eval = int(k_val)
        bs_eff = max(4, base_eval_bs // max(1, k_val // 4))
        for t_val in t_grid:
            per_split: Dict[str, Any] = {}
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
            sp_str = " | ".join(f"{k}={v['acc']*100:5.2f}%" for k, v in per_split.items())
            print(
                f"  [Frontier 9x9 2D K={k_val:2d}, T={t_val:2d}] Macro={macro_acc*100:6.2f}% ({sp_str}) | "
                f"{macro_fl/1e9:7.2f} GF/ex | {macro_ms:6.2f} ms/ex",
                flush=True,
            )

    model.k_eval = orig_k
    if torch.cuda.is_available():
        clear_cuda_cache()
    return grid_res


def run_dry_check(
    task: str,
    models: Sequence[str],
    tiers: Sequence[str],
    splits: BenchmarkSplits,
    T_train: int,
    gradient_checkpointing: bool,
) -> None:
    rep_len = _rep_train_seq_len(splits)
    print(f"\n{'='*122}")
    print(
        f"  FRONTIER SCALE-UP DRY-RUN PARITY CHECK "
        f"(task={task}, causal={splits.task_spec.is_causal}, V={splits.task_spec.vocab_size}, "
        f"rep_L={rep_len}, ood={list(splits.ood_tests.keys())})"
    )
    print(f"{'='*122}")
    for tier in tiers:
        ref = FRONTIER_TIERS[tier]["ref_non_embed_params"]
        print(f"\nTier: {tier.upper()} (ref_non_embed = {ref:,}, strict ±3% iso-param bar)")
        for mkey in models:
            model, meta = build_frontier_model(
                task=task,
                model_key=mkey,
                task_spec=splits.task_spec,
                tier=tier,
                T_train=T_train,
                gradient_checkpointing=gradient_checkpointing,
            )
            # Measure CPU FLOPs at compact L=min(rep_len, 128) so CPU dry-run stays instant (<5s)
            fl_len = min(rep_len, 128) if task == "frontier_lm" else rep_len
            fl = estimate_flops(
                model,
                batch_size=1,
                seq_len=fl_len,
                num_steps=T_train if model.supports_variable_steps else None,
                device=torch.device("cpu"),
            )
            kv = meta["kv_cache_mb_bf16"]
            kv_str = (
                f"KV(O(1) K1/K2)={kv['K1_any_N_any_T_mb']:.2f}/{kv['K2_any_N_any_T_mb']:.2f}MB"
                if kv["scaling"] == "O(1)_in_N_and_T"
                else f"KV(4K/16K)={kv['N4096_mb']:.1f}/{kv['N16384_mb']:.1f}MB"
            )
            iso_tag = "ISO-PARAM" if meta["is_iso_param"] else "ISO-FLOP "
            extra_str = ""
            if isinstance(model, (HyperDeltaV22, HyperDeltaV23)):
                extra_str = f"dh_w={meta['dh_w']} W={meta['bookend_window']} Wloc={meta['bidir_local_window']} Cw={meta['ws_block_size']}"
            print(
                f"  [OK] {mkey:18s} [{iso_tag}] non_emb={meta['non_embed_params']:11,d} "
                f"({meta['rel_diff_vs_ref']:+6.2%}) total={meta['total_params']:11,d} | "
                f"fwd@L{fl_len}={fl['forward_flops_per_example']/1e9:7.2f}GF | {kv_str} | {extra_str}"
            )
    print("\nALL FRONTIER SCALE-UP DRY-RUN PARITY CHECKS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier 50M / 125M Colab G4 Scale-Up Runner (Section 8.12)")
    parser.add_argument("--task", type=str, default="sudoku9x9", choices=["sudoku9x9", "frontier_lm"])
    parser.add_argument("--tier", type=str, default="50m", help="Single tier ('50m','125m') or comma list for --dry-run")
    parser.add_argument(
        "--models",
        type=str,
        default="standard_iso_param,huginn,hyper_delta_v23",
        help=f"Comma-separated subset of {SUPPORTED_MODELS}",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-seed", type=int, default=42)

    # Frontier LM corpus controls
    parser.add_argument(
        "--corpus",
        type=str,
        default="fineweb_edu",
        choices=["fineweb_edu", "wikitext103", "tinystories_local"],
    )
    parser.add_argument("--tokenizer-mode", type=str, default="bpe", choices=["bpe", "gpt2"])
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--ood-seq-lens", type=str, default="2048,4096")
    parser.add_argument("--max-train-chunks", type=int, default=96000)
    parser.add_argument("--max-val-chunks", type=int, default=256)
    parser.add_argument("--max-test-chunks", type=int, default=256)
    parser.add_argument("--max-ood-chunks", type=int, default=128)
    parser.add_argument("--target-raw-mb", type=float, default=450.0)

    # Optimization & training budget
    parser.add_argument("--lr-sweep", action="store_true")
    parser.add_argument("--lr-grid", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sweep-steps", type=int, default=600)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--token-budget", type=int, default=None, help="Override LM total token budget (auto-computes max-steps)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--T-train", type=int, default=8)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--eval-T", type=str, default=None)

    # 9x9 Sudoku 2D X-Ray controls
    parser.add_argument("--eval-2d-sudoku", action="store_true")
    parser.add_argument("--eval-K", type=str, default="1,2,4,8,16")
    parser.add_argument("--eval-2d-T", type=str, default="8,16,32,64")

    # Hardware / acceleration / isolation
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(mode='default', dynamic=False)")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable grad ckpt (caps max_train_steps=12 for +33% G4 speedup)")
    parser.add_argument("--max-vram-gb", type=float, default=88.0)
    parser.add_argument("--use-gpu-lock", action="store_true")
    parser.add_argument("--tag", type=str, default="frontier")
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Enforce strict output isolation: NEVER write frontier runs into root `results/`!
    res_norm = Path(args.results_dir).as_posix().rstrip("/")
    if res_norm in ("results", "./results") or res_norm.endswith("/results"):
        raise ValueError(
            f"Refusing to write Frontier runs into root '{args.results_dir}'. "
            f"Use an isolated subdirectory such as '{DEFAULT_RESULTS_DIR}'!"
        )

    tiers = _parse_str_list(args.tier)
    models = _parse_str_list(args.models)
    ood_seq_lens = _parse_int_list(args.ood_seq_lens)
    grad_ckpt = not args.no_grad_ckpt

    splits = load_frontier_splits(
        task=args.task,
        dataset_seed=args.dataset_seed,
        corpus=args.corpus,
        tokenizer_mode=args.tokenizer_mode,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        ood_seq_lens=ood_seq_lens,
        max_train_chunks=args.max_train_chunks,
        max_val_chunks=args.max_val_chunks,
        max_test_chunks=args.max_test_chunks,
        max_ood_chunks=args.max_ood_chunks,
        target_raw_mb=args.target_raw_mb,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        run_dry_check(
            task=args.task,
            models=models,
            tiers=tiers,
            splits=splits,
            T_train=args.T_train,
            gradient_checkpointing=grad_ckpt,
        )
        return

    if len(tiers) != 1:
        raise ValueError("Specify a single --tier ('50m' or '125m') for training runs.")
    tier = tiers[0]
    spec = FRONTIER_TIERS[tier]

    if args.task == "frontier_lm":
        bs = args.batch_size if args.batch_size is not None else spec["lm_default_bs"]
        ga = args.grad_accum if args.grad_accum is not None else spec["lm_default_accum"]
        ev_bs = args.eval_batch_size if args.eval_batch_size is not None else spec["lm_default_eval_bs"]
        lr_grid = _parse_float_list(args.lr_grid) if args.lr_grid else list(spec["lm_default_lr_grid"])
        default_lr = float(lr_grid[len(lr_grid) // 2])
        wd = args.weight_decay if args.weight_decay is not None else 0.05
        eval_depths = _parse_int_list(args.eval_T) if args.eval_T else [1, 2, 4, 8, 16]
        if args.max_steps is not None:
            max_steps = int(args.max_steps)
        else:
            tok_budget = int(args.token_budget) if args.token_budget is not None else int(spec["lm_default_token_budget"])
            max_steps = max(1, math.ceil(tok_budget / float(bs * ga * args.seq_len)))
    else:
        bs = args.batch_size if args.batch_size is not None else spec["sud_default_bs"]
        ga = args.grad_accum if args.grad_accum is not None else spec["sud_default_accum"]
        ev_bs = args.eval_batch_size if args.eval_batch_size is not None else spec["sud_default_eval_bs"]
        lr_grid = _parse_float_list(args.lr_grid) if args.lr_grid else list(spec["sud_default_lr_grid"])
        default_lr = float(lr_grid[len(lr_grid) // 2])
        wd = args.weight_decay if args.weight_decay is not None else 0.01
        eval_depths = _parse_int_list(args.eval_T) if args.eval_T else [1, 2, 4, 8, 16, 32, 64]
        max_steps = int(args.max_steps) if args.max_steps is not None else int(spec["sud_default_steps"])

    eval_K = _parse_int_list(args.eval_K)
    eval_2d_T = _parse_int_list(args.eval_2d_T)
    tag_full = f"{args.tag}_{tier}"

    for mkey in models:
        chosen_lr = float(args.lr) if args.lr is not None else default_lr
        if args.lr_sweep:
            best_sc = -1e18
            sw_steps = min(int(args.sweep_steps), max_steps)
            sw_eval_every = max(50, sw_steps // 4)
            sw_warmup = min(int(args.warmup_steps), max(10, sw_steps // 6))
            for cand_lr in lr_grid:
                seed_everything(args.seed)
                model_sw, meta_sw = build_frontier_model(
                    task=args.task,
                    model_key=mkey,
                    task_spec=splits.task_spec,
                    tier=tier,
                    T_train=args.T_train,
                    gradient_checkpointing=grad_ckpt,
                    max_train_steps=args.max_train_steps,
                )
                rec_sw = train_and_eval_frontier(
                    raw_model=model_sw,
                    splits=splits,
                    run_id=f"{tag_full}_lrsweep_{args.task}_{mkey}_lr{cand_lr:.1e}_s{args.seed}",
                    task=args.task,
                    model_key=mkey,
                    seed=args.seed,
                    lr=cand_lr,
                    max_steps=sw_steps,
                    batch_size=bs,
                    grad_accum_steps=ga,
                    eval_batch_size=ev_bs,
                    warmup_steps=sw_warmup,
                    eval_every=sw_eval_every,
                    weight_decay=wd,
                    grad_clip=1.0,
                    T_train=args.T_train,
                    eval_depths=(args.T_train,) if model_sw.supports_variable_steps else (1,),
                    results_dir=args.results_dir,
                    jsonl_name=f"{tag_full}_lrsweep_{args.task}_{mkey}.jsonl",
                    compile_model=args.compile,
                    max_vram_gb=args.max_vram_gb,
                    use_gpu_lock=args.use_gpu_lock,
                    lock_owner=f"frontier-{tier}-sw-{mkey}",
                    meta=meta_sw,
                )
                sc = _val_selection_score(rec_sw["eval"]["id_val"], splits.task_spec.primary_metric)
                if not rec_sw["training"]["diverged"] and sc > best_sc:
                    best_sc = sc
                    chosen_lr = float(cand_lr)
                del model_sw
                clear_cuda_cache()
            print(f"[{tag_full} | {args.task} | {mkey}] LR sweep selected lr={chosen_lr:.2e} (strictly on id_val)", flush=True)

        seed_everything(args.seed)
        model, meta = build_frontier_model(
            task=args.task,
            model_key=mkey,
            task_spec=splits.task_spec,
            tier=tier,
            T_train=args.T_train,
            gradient_checkpointing=grad_ckpt,
            max_train_steps=args.max_train_steps,
        )
        run_id = f"{tag_full}_{args.task}_{mkey}_lr{chosen_lr:.1e}_s{args.seed}"
        rec = train_and_eval_frontier(
            raw_model=model,
            splits=splits,
            run_id=run_id,
            task=args.task,
            model_key=mkey,
            seed=args.seed,
            lr=chosen_lr,
            max_steps=max_steps,
            batch_size=bs,
            grad_accum_steps=ga,
            eval_batch_size=ev_bs,
            warmup_steps=min(int(args.warmup_steps), max(10, max_steps // 10)),
            eval_every=min(int(args.eval_every), max(50, max_steps // 5)),
            weight_decay=wd,
            grad_clip=1.0,
            T_train=args.T_train,
            eval_depths=eval_depths,
            results_dir=args.results_dir,
            jsonl_name=f"{tag_full}_{args.task}_{mkey}.jsonl",
            compile_model=args.compile,
            max_vram_gb=args.max_vram_gb,
            use_gpu_lock=args.use_gpu_lock,
            lock_owner=f"frontier-{tier}-{mkey}",
            meta=meta,
        )

        if args.save_ckpt and not rec["training"]["diverged"]:
            ckpt_dir = Path(args.results_dir)
            if not ckpt_dir.is_absolute():
                ckpt_dir = PROJECT_ROOT / ckpt_dir
            ckpt_dir = ckpt_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"{run_id}.pt"
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "model_config": rec["model"]["config"],
                    "model_key": mkey,
                    "tier": tier,
                    "num_layers": getattr(model, "num_layers", None),
                    "meta": meta,
                    "chosen_lr": chosen_lr,
                    "seed": args.seed,
                    "dataset_seed": args.dataset_seed,
                    "split_hashes": dict(splits.manifest.get("split_hashes", {})),
                    "task": args.task,
                },
                ckpt_path,
            )
            print(f"  [FRONTIER CKPT SAVED] {ckpt_path}", flush=True)

        if args.eval_2d_sudoku and args.task == "sudoku9x9" and isinstance(model, (HyperDeltaV22, HyperDeltaV23)) and not rec["training"]["diverged"]:
            grid_res = run_2d_sudoku9_eval(model, splits, k_grid=eval_K, t_grid=eval_2d_T, base_eval_bs=ev_bs)
            grid_path = Path(rec["jsonl_path"]).with_name(f"{tag_full}_{args.task}_{mkey}_2d_grid.jsonl")
            with open(grid_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": run_id, "grid_2d_KT": grid_res}) + "\n")

        # Print crisp Frontier summary line
        id_t = rec["eval"]["id_test"]
        ood = rec["eval"]["ood_by_T"]
        vram_g = rec["training"]["peak_vram_mb"] / 1024.0
        if splits.task_spec.primary_metric == "bpb":
            t_ref = str(args.T_train) if str(args.T_train) in ood else "1"
            ps = ood.get(t_ref, {}).get("per_split", {})
            ood_str = " | ".join(
                f"{k}: PPL={v['ppl']:.2f} (BPB={v.get('bpb', float('nan')):.4f}, {v['ms_per_ex']:.1f}ms)"
                for k, v in ps.items()
            )
            print(
                f"  [FRONTIER SUMMARY {tier} | {mkey:18s} | {meta['non_embed_params']/1e6:.2f}M | lr={chosen_lr:.1e}] "
                f"ID-{args.seq_len}: PPL={id_t['ppl']:.2f} (BPB={id_t.get('bpb', float('nan')):.4f}) | "
                f"{ood_str} | PeakVRAM={vram_g:.2f}GB",
                flush=True,
            )
        else:
            t_ref = str(args.T_train) if str(args.T_train) in ood else "1"
            best_t = max(ood, key=lambda k: ood[k].get("acc", -1.0)) if ood else t_ref
            ps = ood.get(best_t, {}).get("per_split", {})
            sp_str = " | ".join(f"{k}={v['acc']*100:.2f}%" for k, v in ps.items())
            print(
                f"  [FRONTIER SUMMARY {tier} | {mkey:18s} | {meta['non_embed_params']/1e6:.2f}M | lr={chosen_lr:.1e}] "
                f"ID={id_t['acc']*100:.2f}% | Best@T{best_t}={ood.get(best_t, {}).get('acc', 0.0)*100:.2f}% ({sp_str}) | "
                f"PeakVRAM={vram_g:.2f}GB",
                flush=True,
            )

        del model
        clear_cuda_cache()

    print(f"\nCompleted Frontier {tier} {args.task} runs under '{args.results_dir}'!", flush=True)


if __name__ == "__main__":
    main()
