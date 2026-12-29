"""Final Zero-Label 25K-Pool Consolidation Distillation for Latent AlphaZero RSI.

Starts from an audited self-play checkpoint (default: `round3_best.pt`, 87.10% N=2k / 89.05% N=10k)
and runs a single smooth, low-LR cosine consolidation pass (zero warm-restart shock, zero new human
labels, zero new self-play) over the already-verified cumulative zero-label pool (original 1,000
+ Rounds 1..5 mathematically verified self-play puzzles = 24,948 puzzles).

Leak-Free Selection:
  - Selects the best EMA checkpoint strictly by smooth cross-entropy loss (`id_val_loss`) on the
    held-out `id_val` (`N=500`) split ONLY — zero test peeking!
  - Re-verifies 100% 27-unit mathematical validity and 0 exact/canonical isomorphism overlap
    against every protected evaluation split (`id_val`, `id_test`, `public_test_2k`, `public_test_10k`).
  - Evaluates the selected checkpoint with purely unsupervised adaptive halting (ZERO rules at test
    time!) on BOTH canonical `N=2,000` (`1587f058e1df`) and Official `N=10,000` (`e364f44834c2`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.benchmarks.base import BenchmarkDataset, ExampleRecord, make_collate_fn
from src.benchmarks.reasoning_grids import AugmentedGridDataset, build_sudoku_extreme_splits
from src.common import IGNORE_INDEX, TaskSpec, seed_everything
from src.gpu_lock import assert_vram_budget, clear_cuda_cache, get_peak_vram_mb, reset_peak_vram
from src.models.hyper_delta_v23 import HyperDeltaV23
from src.trainer import _build_adamw
from scripts.run_reasoning_benchmarks import ModelEMA
from scripts.run_latent_alphazero_rsi import (
    TRM_TARGET_PCT,
    _append_summary,
    _assert_isolated,
    _aug_worker_init_fn,
    _ds_hash,
    _init_distributed,
    _load_or_build_official_10k_dataset,
    _load_v23_checkpoint,
    _load_verified_selfplay_records,
    _rel_str,
    evaluate_fast_fixed,
    evaluate_sudoku_adaptive_halt_dist,
)


def _collect_eval_canon_hashes(splits_2k, ds_10k: BenchmarkDataset) -> Set[str]:
    hashes: Set[str] = set()
    for ds in (
        splits_2k.id_val,
        splits_2k.id_test,
        splits_2k.ood_tests["public_test"],
        ds_10k,
    ):
        for r in ds.records:
            hashes.add(r.canonical_hash)
    return hashes


def distill_consolidation(
    model: HyperDeltaV23,
    train_records: List[ExampleRecord],
    id_val_ds: BenchmarkDataset,
    task_spec: TaskSpec,
    device: torch.device,
    round_idx: int,
    max_steps: int,
    batch_size: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    weight_decay: float,
    ema_decay: float,
    deep_sup_cycles: int,
    cycle_steps: int,
    eval_every: int,
    max_vram_mb: float,
    seed: int,
    best_ckpt_path: Path,
    mirror_ckpt_path: Optional[Path],
    progress_jsonl: Path,
    eval_bs: int = 64,
    num_workers: int = 4,
    rank: int = 0,
    world_size: int = 1,
) -> Dict[str, Any]:
    """Smooth low-LR consolidation distillation selecting strictly by `id_val_loss`."""
    is_main = rank == 0
    seed_everything(seed + 1000 * round_idx + 17 * rank)
    is_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if is_cuda else torch.float32

    if is_main:
        progress_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if progress_jsonl.exists():
            progress_jsonl.unlink()

    train_ds = AugmentedGridDataset(
        train_records,
        "train",
        task_spec,
        augment_kind="sudoku9",
        aug_seed=seed + 1000 * round_idx + 17 * rank,
    )
    sampler: Optional[DistributedSampler] = None
    if world_size > 1:
        sampler = DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed + 1000 * round_idx,
            drop_last=len(train_ds) >= batch_size * world_size,
        )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=len(train_ds) >= batch_size * max(1, world_size),
        num_workers=int(num_workers),
        pin_memory=is_cuda,
        persistent_workers=bool(num_workers > 0),
        worker_init_fn=_aug_worker_init_fn if num_workers > 0 else None,
        collate_fn=make_collate_fn(task_spec.pad_token_id),
    )

    raw_model = model
    ddp_model: nn.Module = raw_model
    if world_size > 1:
        if is_cuda:
            ddp_model = DDP(
                raw_model,
                device_ids=[device.index],
                output_device=device.index,
                find_unused_parameters=True,
            )
        else:
            ddp_model = DDP(raw_model, find_unused_parameters=True)

    ema = ModelEMA(raw_model, decay=ema_decay) if ema_decay > 0.0 else None
    opt = _build_adamw(raw_model, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    # Step-0 id_val anchor (strictly id_val_loss primary selection!)
    init_val = evaluate_fast_fixed(
        raw_model,
        id_val_ds,
        device,
        K=2,
        T=deep_sup_cycles * cycle_steps,
        batch_size=eval_bs,
        rank=rank,
        world_size=world_size,
    )
    best_val_loss = float(init_val["loss"])
    best_val_em = float(init_val["exact_match"])
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    if is_main:
        print(
            f"  [CONSOLIDATION R{round_idx}] Step-0 id_val anchor: loss={best_val_loss:.4f} | "
            f"EM={best_val_em*100:.2f}% | pool={len(train_records):,} verified puzzles | "
            f"eff_bs={batch_size * world_size} ({world_size}x{batch_size}) | selection=id_val_loss",
            flush=True,
        )

    def _save_best(step_i: int) -> None:
        if not is_main:
            return
        best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "round": int(round_idx),
            "stage": "consolidation_25k_pool",
            "selection_metric": "id_val_loss",
            "step": int(step_i),
            "best_val_em": float(best_val_em),
            "best_val_loss": float(best_val_loss),
            "verified_pool_size": len(train_records),
            "ema_decay": float(ema_decay),
            "world_size": int(world_size),
            "eff_batch_size": int(batch_size * world_size),
            "model_config": asdict(raw_model.config),
            "model_state_dict": best_state,
        }
        tmp = best_ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(best_ckpt_path)
        if mirror_ckpt_path is not None and mirror_ckpt_path != best_ckpt_path:
            shutil.copy2(best_ckpt_path, mirror_ckpt_path)

    _save_best(0)

    epoch = 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    it = iter(loader)

    def _next_batch():
        nonlocal it, epoch
        try:
            return next(it)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            it = iter(loader)
            return next(it)

    if is_cuda:
        reset_peak_vram()
    t_start = time.perf_counter()
    t_win = t_start
    win_steps = 0
    cur_step = 0
    diverged = False
    vram_checked = False
    ddp_model.train()

    while cur_step < max_steps:
        batch = _next_batch()
        inp = batch["input_ids"].to(device, non_blocking=True)
        lbl = batch["labels"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)

        carry = None
        for cyc in range(deep_sup_cycles):
            if cur_step >= max_steps:
                break
            cur_step += 1
            win_steps += 1

            # Smooth linear warmup -> cosine decay down to min_lr
            if warmup_steps > 0 and cur_step <= warmup_steps:
                cur_lr = min_lr + (lr - min_lr) * (cur_step / float(warmup_steps))
            else:
                prog = min(1.0, (cur_step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
                cur_lr = min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=is_cuda):
                out = ddp_model(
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

            lv = float(loss_c.detach().item())
            bad_local = int(not math.isfinite(lv))
            if world_size > 1:
                bad_t = torch.tensor([bad_local], dtype=torch.int32, device=device)
                dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
                bad_local = int(bad_t.item())
            if bad_local:
                diverged = True
                break

            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(raw_model)
            carry = out.metrics["carry_state"]

            if not vram_checked and is_cuda and cur_step >= 8:
                assert_vram_budget(max_allocated_mb=max_vram_mb, max_reserved_mb=max_vram_mb + 2048.0)
                vram_checked = True

            if cur_step % eval_every == 0 or cur_step == max_steps:
                if ema is not None:
                    with ema.apply_shadow(raw_model):
                        vm = evaluate_fast_fixed(
                            raw_model,
                            id_val_ds,
                            device,
                            K=2,
                            T=deep_sup_cycles * cycle_steps,
                            batch_size=eval_bs,
                            rank=rank,
                            world_size=world_size,
                        )
                else:
                    vm = evaluate_fast_fixed(
                        raw_model,
                        id_val_ds,
                        device,
                        K=2,
                        T=deep_sup_cycles * cycle_steps,
                        batch_size=eval_bs,
                        rank=rank,
                        world_size=world_size,
                    )
                ddp_model.train()

                # Strictly smooth id_val_loss primary selection (EM tiebreak)
                improved = (vm["loss"] < best_val_loss) or (
                    vm["loss"] == best_val_loss and vm["exact_match"] > best_val_em
                )
                if improved:
                    best_val_loss = float(vm["loss"])
                    best_val_em = float(vm["exact_match"])
                    best_step = cur_step
                    if is_main:
                        if ema is not None:
                            best_state = {
                                k: v.detach().cpu().to(raw_model.state_dict()[k].dtype).clone()
                                for k, v in ema.shadow.items()
                            }
                        else:
                            best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                        _save_best(cur_step)

                dt_w = max(1e-6, time.perf_counter() - t_win)
                sps = win_steps / dt_w
                t_win = time.perf_counter()
                win_steps = 0
                vram_mb = get_peak_vram_mb()["allocated_mb"] if is_cuda else 0.0
                if is_main:
                    row = {
                        "round": int(round_idx),
                        "stage": "consolidation_25k_pool",
                        "step": int(cur_step),
                        "lr": cur_lr,
                        "train_loss": lv,
                        "id_val_em": vm["exact_match"],
                        "id_val_loss": vm["loss"],
                        "id_val_tok": vm["token_acc"],
                        "best_id_val_em": best_val_em,
                        "best_id_val_loss": best_val_loss,
                        "vram_mb": round(vram_mb, 1),
                        "steps_per_sec": round(sps, 2),
                        "world_size": int(world_size),
                    }
                    with open(progress_jsonl, "a", encoding="utf-8") as pf:
                        pf.write(json.dumps(row) + "\n")
                    print(
                        f"  [DISTILL R{round_idx}] step={cur_step:5d}/{max_steps} lr={cur_lr:.2e} "
                        f"tr_loss={lv:.4f} val_loss={vm['loss']:.4f} val_em={vm['exact_match']*100:5.2f}% "
                        f"best_loss={best_val_loss:.4f} (EM={best_val_em*100:5.2f}%)@{best_step} "
                        f"({sps:.2f} st/s, {vram_mb:.0f}MB){' *BEST*' if improved else ''}",
                        flush=True,
                    )
        if diverged:
            if is_main:
                print(f"  [CONSOLIDATION R{round_idx}] DIVERGED at step={cur_step}!", flush=True)
            break

    # Load strictly id_val_loss-best EMA weights into raw_model & broadcast to all ranks
    if is_main:
        raw_model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    if world_size > 1:
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)
        for b in raw_model.buffers():
            dist.broadcast(b.data, src=0)
        dist.barrier()
    raw_model.eval()
    vram_peak = get_peak_vram_mb()["allocated_mb"] if is_cuda else 0.0
    return {
        "steps_completed": int(cur_step),
        "best_step": int(best_step),
        "selection_metric": "id_val_loss",
        "init_id_val_em": float(init_val["exact_match"]),
        "init_id_val_loss": float(init_val["loss"]),
        "best_id_val_em": float(best_val_em),
        "best_id_val_loss": float(best_val_loss),
        "diverged": bool(diverged),
        "train_wall_sec": round(time.perf_counter() - t_start, 1),
        "peak_vram_mb": round(vram_peak, 1),
        "world_size": int(world_size),
        "eff_batch_size": int(batch_size * world_size),
        "best_ckpt": _rel_str(best_ckpt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Final 25k-pool Zero-Label Consolidation Distillation")
    parser.add_argument(
        "--init-ckpt",
        type=str,
        default="results/reasoning_benchmarks/latent_alphazero_rsi/round3_best.pt",
    )
    parser.add_argument(
        "--pool-files",
        type=str,
        default=",".join(
            f"results/reasoning_benchmarks/latent_alphazero_rsi/round{i}_verified_selfplay.json" for i in range(1, 6)
        ),
    )
    parser.add_argument("--rsi-dir", type=str, default="results/reasoning_benchmarks/latent_alphazero_rsi")
    parser.add_argument(
        "--summary-jsonl",
        type=str,
        default="results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl",
    )
    parser.add_argument("--round-idx", type=int, default=6)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-bs", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--min-lr", type=float, default=1.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--deep-sup-cycles", type=int, default=8)
    parser.add_argument("--cycle-steps", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--search-Tmax", type=int, default=256)
    parser.add_argument("--search-dT", type=int, default=16)
    parser.add_argument("--halt-prob", type=float, default=0.98)
    parser.add_argument("--eval-K", type=str, default="2,4,8,16")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--max-vram-mb", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rank, local_rank, world_size, device, is_dist = _init_distributed(force_cpu=bool(args.dry_run))
    is_main = rank == 0

    try:
        rsi_dir = Path(args.rsi_dir)
        if not rsi_dir.is_absolute():
            rsi_dir = PROJECT_ROOT / rsi_dir
        summary_jsonl = Path(args.summary_jsonl)
        if not summary_jsonl.is_absolute():
            summary_jsonl = PROJECT_ROOT / summary_jsonl
        _assert_isolated(rsi_dir)
        _assert_isolated(summary_jsonl)

        init_ckpt = Path(args.init_ckpt)
        if not init_ckpt.is_absolute():
            init_ckpt = PROJECT_ROOT / init_ckpt
        if not init_ckpt.exists():
            raise FileNotFoundError(f"Init checkpoint not found: {init_ckpt}")

        pool_files: List[Path] = []
        for s in args.pool_files.split(","):
            s = s.strip()
            if not s:
                continue
            p = Path(s) if Path(s).is_absolute() else PROJECT_ROOT / s
            if not p.exists():
                raise FileNotFoundError(f"Verified self-play pool file not found: {p}")
            pool_files.append(p)

        eval_K = [int(x.strip()) for x in args.eval_K.split(",") if x.strip()]

        if not is_main and is_dist:
            dist.barrier()
        splits_2k = build_sudoku_extreme_splits(
            seed=args.seed, n_train=1000, n_val=500, n_test=2000, augment=False, download_full_csv=False, use_cache=True
        )
        h2k = _ds_hash(splits_2k.ood_tests["public_test"])
        assert h2k.startswith("1587f058e1df"), f"Unexpected canonical N=2k hash: {h2k}"
        ds_10k, h10k = _load_or_build_official_10k_dataset(splits_2k.task_spec, seed=args.seed)
        assert h10k.startswith("e364f44834c2"), f"Unexpected official N=10k hash: {h10k}"
        if is_main and is_dist:
            dist.barrier()

        eval_canon_sol_hashes = _collect_eval_canon_hashes(splits_2k, ds_10k)
        cum_train_records: List[ExampleRecord] = list(splits_2k.train.records)
        seen_train_canon_sols: Set[str] = {r.canonical_hash for r in cum_train_records}

        sp_recs, _, total_queried = _load_verified_selfplay_records(
            pool_files, eval_canon_sol_hashes, seen_train_canon_sols
        )
        cum_train_records.extend(sp_recs)

        if is_main:
            print("=" * 80)
            print(
                f"FINAL ZERO-LABEL CONSOLIDATION (Round {args.round_idx} | pool={len(cum_train_records):,} "
                f"[1,000 base + {len(sp_recs):,} verified self-play from {len(pool_files)} rounds] | "
                f"world_size={world_size})"
            )
            print("=" * 80, flush=True)

        model, ck = _load_v23_checkpoint(init_ckpt, device, grad_ckpt=bool(args.grad_ckpt))
        if is_main:
            print(
                f"[INIT] Loaded {init_ckpt.name} (round={ck.get('round')}, step={ck.get('step')}, "
                f"val_em={ck.get('best_val_em')}, val_loss={ck.get('best_val_loss')})",
                flush=True,
            )

        if args.dry_run:
            mini_val = BenchmarkDataset(splits_2k.id_val.records[:4], "id_val", splits_2k.task_spec)
            tmp_dir = rsi_dir / "_consolidation_dry_tmp"
            try:
                stats = distill_consolidation(
                    model,
                    cum_train_records[:16],
                    mini_val,
                    splits_2k.task_spec,
                    device=device,
                    round_idx=args.round_idx,
                    max_steps=2,
                    batch_size=2,
                    lr=args.lr,
                    min_lr=args.min_lr,
                    warmup_steps=1,
                    weight_decay=args.weight_decay,
                    ema_decay=args.ema,
                    deep_sup_cycles=2,
                    cycle_steps=2,
                    eval_every=2,
                    max_vram_mb=10000.0,
                    seed=args.seed,
                    best_ckpt_path=tmp_dir / "consolidation_best.pt",
                    mirror_ckpt_path=None,
                    progress_jsonl=tmp_dir / "round6_progress.jsonl",
                    eval_bs=2,
                    num_workers=0,
                    rank=rank,
                    world_size=world_size,
                )
                print(
                    f"[DRY-RUN PASS] Verified all {len(cum_train_records):,} zero-label puzzles (0 eval overlap, "
                    f"100% 27-unit valid) & 2-step consolidation OK (best_loss={stats['best_id_val_loss']:.4f})!"
                )
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            return

        max_vram_mb = float(args.max_vram_mb)
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            total_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0 * 1024.0)
            if max_vram_mb <= 0.0:
                max_vram_mb = 10000.0 if total_mb <= 18500.0 else round(0.85 * total_mb, 0)
            if is_main:
                print(
                    f"[GPU] {world_size}x {torch.cuda.get_device_name(device)} ({total_mb:.0f} MB/GPU) | "
                    f"VRAM budget <= {max_vram_mb:.0f} MB/GPU | eff_bs={args.batch_size * world_size} | "
                    f"lr={args.lr:.2e}->{args.min_lr:.2e} (warmup={args.warmup_steps})",
                    flush=True,
                )

        best_ckpt_path = rsi_dir / "consolidation_best.pt"
        mirror_ckpt_path = rsi_dir / f"round{args.round_idx}_best.pt"
        progress_jsonl = rsi_dir / f"round{args.round_idx}_progress.jsonl"

        clear_cuda_cache()
        dist_stats = distill_consolidation(
            model,
            cum_train_records,
            splits_2k.id_val,
            splits_2k.task_spec,
            device=device,
            round_idx=args.round_idx,
            max_steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            ema_decay=args.ema,
            deep_sup_cycles=args.deep_sup_cycles,
            cycle_steps=args.cycle_steps,
            eval_every=args.eval_every,
            max_vram_mb=max_vram_mb,
            seed=args.seed,
            best_ckpt_path=best_ckpt_path,
            mirror_ckpt_path=mirror_ckpt_path,
            progress_jsonl=progress_jsonl,
            eval_bs=args.eval_bs,
            num_workers=args.num_workers,
            rank=rank,
            world_size=world_size,
        )

        # Pure unsupervised held-out eval on Canonical N=2,000 (`1587f058e1df`)
        pub_2k = splits_2k.ood_tests["public_test"]
        if is_main:
            print("\n" + "-" * 80)
            print(f"[CONSOLIDATION R{args.round_idx}] STEP D1: Pure Unsupervised Eval on Canonical N=2,000 (`1587f058e1df`)")
            print("-" * 80, flush=True)
        clear_cuda_cache()
        e2k_fast = evaluate_fast_fixed(
            model, pub_2k, device, K=2, T=32, batch_size=args.eval_bs, rank=rank, world_size=world_size
        )
        e2k_ah = evaluate_sudoku_adaptive_halt_dist(
            model,
            pub_2k,
            device,
            eval_K=eval_K,
            dT=args.search_dT,
            T_max=args.search_Tmax,
            halt_prob=args.halt_prob,
            batch_size=args.eval_bs,
            rank=rank,
            world_size=world_size,
        )
        e2k_k16 = max(e2k_ah, key=lambda x: x["K"])

        # Pure unsupervised held-out eval on Official N=10,000 (`e364f44834c2`)
        if is_main:
            print("\n" + "=" * 80)
            print(f"[CONSOLIDATION R{args.round_idx}] STEP D2: Pure Unsupervised Eval on Official N=10,000 (`e364f44834c2`)")
            print("=" * 80, flush=True)
        clear_cuda_cache()
        e10k_fast = evaluate_fast_fixed(
            model, ds_10k, device, K=2, T=32, batch_size=args.eval_bs, rank=rank, world_size=world_size
        )
        e10k_ah = evaluate_sudoku_adaptive_halt_dist(
            model,
            ds_10k,
            device,
            eval_K=eval_K,
            dT=args.search_dT,
            T_max=args.search_Tmax,
            halt_prob=args.halt_prob,
            batch_size=args.eval_bs,
            rank=rank,
            world_size=world_size,
        )
        e10k_k16 = max(e10k_ah, key=lambda x: x["K"])

        if is_main:
            rec: Dict[str, Any] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "round": int(args.round_idx),
                "stage": "consolidation_25k_pool",
                "init_ckpt": _rel_str(init_ckpt),
                "best_ckpt": _rel_str(best_ckpt_path),
                "selection_metric": "id_val_loss",
                "verified_pool_size": len(cum_train_records),
                "unlabeled_queried": 0,
                "unlabeled_solved": 0,
                "total_prior_unlabeled_queried": int(total_queried),
                "id_val_em": float(dist_stats["best_id_val_em"]),
                "id_val_loss": float(dist_stats["best_id_val_loss"]),
                "fast_k2_t32_em": float(e2k_fast["exact_match"]),
                "deep_k16_em": float(e2k_k16["exact_match"]),
                "deep_avg_T": float(e2k_k16["avg_T"]),
                "eval_10k_fast_k2_t32_em": float(e10k_fast["exact_match"]),
                "eval_10k_em": float(e10k_k16["exact_match"]),
                "eval_10k_avg_T": float(e10k_k16["avg_T"]),
                "delta_vs_round0_2k_pp": round((e2k_k16["exact_match"] - 0.737) * 100.0, 2),
                "delta_vs_round0_pp": round((e10k_k16["exact_match"] - 0.7498) * 100.0, 2),
                "gap_vs_trm_pp": round(e10k_k16["exact_match"] * 100.0 - TRM_TARGET_PCT, 2),
                "distillation": dist_stats,
                "eval_2k": {
                    "split_hash": h2k,
                    "fast_k2_t32": e2k_fast,
                    "adaptive_halt": e2k_ah,
                    "adaptive_k16": e2k_k16,
                },
                "eval_10k": {
                    "split_hash": h10k,
                    "fast_k2_t32": e10k_fast,
                    "adaptive_halt": e10k_ah,
                    "adaptive_k16": e10k_k16,
                },
            }
            _append_summary(summary_jsonl, rec)
            print(
                f"\n[CONSOLIDATION COMPLETE] id_val_loss={dist_stats['best_id_val_loss']:.4f} "
                f"(EM={dist_stats['best_id_val_em']*100:.2f}% @ step {dist_stats['best_step']}) | "
                f"N=2k Fast={e2k_fast['exact_match']*100:.2f}% Deep(K16)={e2k_k16['exact_match']*100:.2f}% "
                f"(avg_T={e2k_k16['avg_T']}) | "
                f"N=10k Fast={e10k_fast['exact_match']*100:.2f}% Deep(K16)={e10k_k16['exact_match']*100:.2f}% "
                f"(avg_T={e10k_k16['avg_T']}) | vs R0(74.98%)={rec['delta_vs_round0_pp']:+.2f} pp | "
                f"vs TRM(87.4%)={rec['gap_vs_trm_pp']:+.2f} pp",
                flush=True,
            )
    finally:
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
