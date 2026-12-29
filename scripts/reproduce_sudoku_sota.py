"""One-Command Turnkey Reproduction: 7.20M HyperDelta-RT v2.3 on Sudoku-Extreme (Zero-CoT + Latent AlphaZero RSI).

End-to-end pipeline from raw `sapientinc/sudoku-extreme` download to an officially benchmarked
89%+ pure latent-space (ZERO Chain-of-Thought, ZERO test-time rules) 7.20M HyperDelta-RT v2.3 model:

  Stage 1 — Dataset Download & Anti-Leakage Verification:
      Auto-downloads `sapientinc/sudoku-extreme`, constructs canonical splits (`train_1k`,
      `id_val` N=500, `public_test` N=2,000 [`1587f058e1df`], official full-CSV N=10,000
      [`e364f44834c2`]), and builds/verifies the 30,000-puzzle zero-label self-play pool
      (`train.csv` rows >= 7,001, `answer` column NEVER read, 0 exact & 0 D4+digit overlap
      against all protected splits AND all 422,786 rows of `test_full.csv`).

  Stage 2 — Round 0 Base Supervised Training (`1,000` Labeled Puzzles + `[AUG]`):
      Trains the exact 7.20M `HyperDeltaV23` model (`7,203,628` total / `7,199,404` non-embed
      params, 2D 9x9 RoPE, `N_sup=8x4` step-per-cycle, `EMA=0.999`, `lr=1e-3`, `10,000` steps)
      with strict `id_val`-only checkpoint selection (~73.7% N=2k / ~75.0% N=10k).

  Stage 3 — Latent AlphaZero Bounded RSI (`--preset fast`: Rounds 1..3; `--preset full`: Rounds 1..5):
      Pure zero-human-label self-improvement: deep latent adaptive search (`K=16, T_max=256`) on
      disjoint 6,000-puzzle unlabeled slices -> deterministic 27-unit Sudoku verifier filter
      (training self-play ONLY) -> fast-weight distillation (`EMA=0.999`, `id_val`-only selection)
      -> pure unsupervised held-out evaluation (ZERO rules at test time!).

  Stage 4 — Final Zero-Label Consolidation Pass (`--preset full` only):
      Smooth low-LR (`1.5e-4 -> 1.0e-5`, 10,000 steps, `id_val_loss` selection) consolidation over
      the full verified zero-label pool (~25k puzzles) + official pure-unsupervised `N=10,000` eval.

  Stage 5 — Official Side-by-Side Scoreboard & JSON Artifact:
      Prints a transparent side-by-side scoreboard (`Round 0 [1,000 labeled]` vs `Post-RSI
      [UNLABELED SELF-PLAY RSI]` vs `HRM 27M 55.0%` vs `TRM 7M 87.4%`) and writes
      `repro_summary.json` into `--out-dir`.

Examples:
    # Ultra-fast ~20-sec end-to-end CPU verification of all 5 stages (0 GPU VRAM):
    python scripts/reproduce_sudoku_sota.py --smoke-test

    # One-command full reproduction (auto-detects 1 or N GPUs):
    python scripts/reproduce_sudoku_sota.py --gpus auto --preset fast   # ~3h, ~89%
    python scripts/reproduce_sudoku_sota.py --gpus auto --preset full   # ~3.8h, 90%+

    # Resume cleanly after an interruption:
    python scripts/reproduce_sudoku_sota.py --gpus auto --preset full --resume
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.common import ModelConfig, TaskSpec, seed_everything
from src.metrics import count_params
from src.models.hyper_delta_v23 import HyperDeltaV23

DEFAULT_OUT_DIR = "results/reasoning_benchmarks/repro_run"
HRM_27M_TARGET_PCT = 55.0
TRM_7M_TARGET_PCT = 87.4
EXPECTED_7M_TOTAL_PARAMS = 7_203_628
EXPECTED_7M_NON_EMBED_PARAMS = 7_199_404

PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "description": "Round 0 base + 3 RSI rounds (~18k unlabeled queried -> ~15k verified, target ~89% N=10k)",
        "rsi_rounds": 3,
        "puzzles_per_round": 6000,
        "pool_size": 30000,
        "base_steps": 10000,
        "base_lr": 1e-3,
        "rsi_distill_steps": 5000,
        "rsi_lr_1gpu": 3e-4,
        "rsi_lr_multi": 4e-4,
        "run_consolidation": False,
        "consolidation_steps": 0,
        "eta_hours_1gpu": 5.5,
        "eta_hours_2gpu": 3.0,
    },
    "full": {
        "description": "Round 0 base + 5 RSI rounds (~30k unlabeled queried) + 10k-step low-LR consolidation (target 90%+)",
        "rsi_rounds": 5,
        "puzzles_per_round": 6000,
        "pool_size": 30000,
        "base_steps": 10000,
        "base_lr": 1e-3,
        "rsi_distill_steps": 5000,
        "rsi_lr_1gpu": 3e-4,
        "rsi_lr_multi": 4e-4,
        "run_consolidation": True,
        "consolidation_steps": 10000,
        "consolidation_lr": 1.5e-4,
        "consolidation_min_lr": 1.0e-5,
        "consolidation_warmup": 300,
        "eta_hours_1gpu": 7.2,
        "eta_hours_2gpu": 3.8,
    },
}


def _assert_safe_out_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    root_res = (PROJECT_ROOT / "results").resolve()
    if resolved == root_res or resolved.parent == root_res and resolved.name in ("", "."):
        raise ValueError(
            f"Refusing to write directly into root results/: {resolved}. "
            f"Use a dedicated subdirectory such as '{DEFAULT_OUT_DIR}'."
        )


def _fmt_dur(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def _now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _banner(stage_idx: int, total_stages: int, title: str, detail: str = "") -> None:
    print("\n" + "=" * 84)
    print(f"[{_now_str()}] [STAGE {stage_idx}/{total_stages}] {title}")
    if detail:
        print(f"  {detail}")
    print("=" * 84, flush=True)


def build_sudoku_7m_model(task_spec: TaskSpec, grad_ckpt: bool = False) -> Tuple[HyperDeltaV23, Dict[str, Any]]:
    """Construct the exact 7.20M HyperDelta-RT v2.3 architecture used for Sudoku-Extreme SOTA."""
    cfg = ModelConfig(
        vocab_size=task_spec.vocab_size,
        d_model=384,
        n_heads=8,
        d_ff=1024,
        max_seq_len=max(256, int(task_spec.max_seq_len)),
        dropout=0.0,
        is_causal=task_spec.is_causal,
        rope_base=10000.0,
        norm_eps=1e-6,
        tie_embeddings=True,
        pad_token_id=task_spec.pad_token_id,
        num_steps=8,
        extra={
            "m_slots": 20,
            "d_w": 288,
            "n_ws_heads": 6,
            "d_ff_w": 576,
            "bookend_window": 256,
            "bidir_local_window": 96,
            "ws_block_size": 32,
            "chunk_size": 64,
            "randomize_depth": True,
            "max_train_steps": 12 if not grad_ckpt else 16,
            "gradient_checkpointing": bool(grad_ckpt),
            "compensate_ablation_params": True,
            "grid_2d_hw": [9, 9],
        },
    )
    model = HyperDeltaV23(cfg)
    pinfo = count_params(model)
    return model, pinfo


def _resolve_gpu_count(gpus_arg: str) -> int:
    raw = str(gpus_arg).strip().lower()
    if raw == "auto":
        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    val = int(raw)
    if val < 0:
        raise ValueError(f"--gpus must be 'auto' or >= 0, got {gpus_arg}")
    if val > 0 and not torch.cuda.is_available():
        raise RuntimeError(f"--gpus {val} requested, but CUDA is not available.")
    if val > 0 and val > torch.cuda.device_count():
        raise RuntimeError(f"--gpus {val} requested, but only {torch.cuda.device_count()} CUDA GPU(s) visible.")
    return val


def _detect_pcie_nccl_p2p_disable(mode: str, n_gpus: int) -> bool:
    """Auto-guard PCIe multi-GPU topologies (e.g. dual RTX 3090 over PHB) against slow/stalled NCCL P2P."""
    m = str(mode).strip().lower()
    if m == "1":
        return True
    if m == "0" or n_gpus <= 1 or os.name == "nt":
        return False
    # Inspect `nvidia-smi topo -m`: disable P2P when GPUs lack NVLink (`NV`) and traverse PCIe/PHB/NODE/SYS
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        gpu_rows = [ln for ln in out.splitlines() if ln.strip().startswith("GPU")]
        has_nvlink = any("NV" in ln for ln in gpu_rows)
        has_pcie_hop = any(tok in ln for ln in gpu_rows for tok in ("PHB", "NODE", "SYS", "PIX"))
        return bool(has_pcie_hop and not has_nvlink)
    except Exception:
        return False


def _build_launch_cmd(script_path: Path, script_args: Sequence[str], n_gpus: int) -> List[str]:
    if n_gpus > 1:
        torchrun_bin = shutil.which("torchrun")
        if torchrun_bin:
            return [torchrun_bin, "--standalone", f"--nproc_per_node={n_gpus}", str(script_path), *script_args]
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={n_gpus}",
            str(script_path),
            *script_args,
        ]
    return [sys.executable, "-u", str(script_path), *script_args]


def _build_subprocess_env(n_gpus: int, nccl_p2p_disable: bool) -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("LRT_COMPILE", "0")
    env["PYTHONUNBUFFERED"] = "1"
    if n_gpus > 1 and nccl_p2p_disable:
        env["NCCL_P2P_DISABLE"] = "1"
    return env


def _run_subprocess(cmd: Sequence[str], env: Dict[str, str], label: str) -> float:
    print(f"  [EXEC] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(list(cmd), cwd=str(PROJECT_ROOT), env=env)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage '{label}' failed with exit code {proc.returncode} after {_fmt_dur(elapsed)}.")
    print(f"  [OK] {label} finished in {_fmt_dur(elapsed)}.", flush=True)
    return elapsed


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def _select_best_rsi_round(summary_rows: List[Dict[str, Any]], rsi_dir: Path, max_round: int) -> Tuple[int, Path, float]:
    """Select the strictly `id_val`-best RSI round (zero test-set peeking!)."""
    best_r = 0
    best_val = -1.0
    best_ckpt = rsi_dir / "round1_best.pt"
    for row in summary_rows:
        st = str(row.get("stage", ""))
        if not st.startswith("round_") or st == "round_0_anchor":
            continue
        r = int(row.get("round", 0))
        if r < 1 or r > max_round:
            continue
        v = float(row.get("id_val_em", -1.0))
        cand_ckpt = rsi_dir / f"round{r}_best.pt"
        if cand_ckpt.exists() and v >= best_val:
            best_val = v
            best_r = r
            best_ckpt = cand_ckpt
    if best_r == 0 or not best_ckpt.exists():
        raise FileNotFoundError(f"Could not find a completed RSI round checkpoint in {rsi_dir}")
    return best_r, best_ckpt, best_val


def _run_base_train_worker(args: argparse.Namespace) -> None:
    """Internal worker for Stage 2: Round 0 base supervised training on 1,000 labeled puzzles + [AUG]."""
    from scripts.run_latent_alphazero_rsi import (
        _cleanup_distributed,
        _ds_hash,
        _init_distributed,
        build_sudoku_extreme_splits,
        distill_round,
    )

    rank, _, world_size, device, is_dist = _init_distributed(force_cpu=bool(args.smoke_test))
    is_main = rank == 0
    try:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
        if is_dist:
            torch.distributed.barrier()

        if not is_main and is_dist:
            torch.distributed.barrier()
        splits_2k = build_sudoku_extreme_splits(
            seed=args.seed,
            n_train=1000,
            n_val=500,
            n_test=2000,
            augment=False,
            download_full_csv=False,
            use_cache=True,
        )
        if is_main and is_dist:
            torch.distributed.barrier()

        h_tr = _ds_hash(splits_2k.train)
        h_val = _ds_hash(splits_2k.id_val)
        h_2k = _ds_hash(splits_2k.ood_tests["public_test"])
        assert h_2k.startswith("1587f058e1df"), f"Unexpected canonical N=2k hash: {h_2k}"

        seed_everything(args.seed)
        model, pinfo = build_sudoku_7m_model(splits_2k.task_spec, grad_ckpt=bool(args.grad_ckpt))
        model = model.to(device)
        assert pinfo["total_params"] == EXPECTED_7M_TOTAL_PARAMS, (
            f"Expected {EXPECTED_7M_TOTAL_PARAMS:,} total params, got {pinfo['total_params']:,}"
        )
        assert pinfo["non_embed_params"] == EXPECTED_7M_NON_EMBED_PARAMS, (
            f"Expected {EXPECTED_7M_NON_EMBED_PARAMS:,} non-embed params, got {pinfo['non_embed_params']:,}"
        )

        max_vram_mb = float(args.max_vram_mb)
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            total_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0 * 1024.0)
            if max_vram_mb <= 0.0:
                max_vram_mb = 10000.0 if total_mb <= 18500.0 else round(0.85 * total_mb, 0)

        if is_main:
            print(
                f"  [BASE MODEL] HyperDelta-RT v2.3 | total={pinfo['total_params']:,} | "
                f"non_embed={pinfo['non_embed_params']:,} | grid_2d=(9,9) | world_size={world_size} | "
                f"train_hash={h_tr[:12]} | id_val_hash={h_val[:12]}",
                flush=True,
            )

        base_ckpt = out_dir / "round0_base_best.pt"
        base_prog = out_dir / "round0_base_progress.jsonl"
        dist_stats = distill_round(
            model,
            list(splits_2k.train.records),
            splits_2k.id_val,
            splits_2k.task_spec,
            device=device,
            round_idx=0,
            max_steps=int(args.base_steps),
            batch_size=int(args.batch_size),
            lr=float(args.base_lr),
            min_lr_ratio=0.05,
            warmup_steps=min(500, max(1, int(args.base_steps) // 10)),
            weight_decay=0.1,
            ema_decay=0.999,
            deep_sup_cycles=8,
            cycle_steps=4,
            eval_every=int(args.eval_every),
            max_vram_mb=max_vram_mb if max_vram_mb > 0 else 10000.0,
            seed=args.seed,
            best_ckpt_path=base_ckpt,
            progress_jsonl=base_prog,
            eval_bs=int(args.eval_bs),
            num_workers=int(args.num_workers),
            rank=rank,
            world_size=world_size,
        )
        if is_main:
            meta = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "stage": "round0_base_train",
                "total_params": int(pinfo["total_params"]),
                "non_embed_params": int(pinfo["non_embed_params"]),
                "train_hash": h_tr,
                "id_val_hash": h_val,
                "public_test_2k_hash": h_2k,
                "base_ckpt": str(base_ckpt),
                "distillation": dist_stats,
            }
            (out_dir / "stage2_base_done.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"  [BASE COMPLETE] id_val={dist_stats['best_id_val_em']*100:.2f}% "
                f"(loss={dist_stats['best_id_val_loss']:.4f} @ step {dist_stats['best_step']}) -> {base_ckpt}",
                flush=True,
            )
    finally:
        _cleanup_distributed(is_dist)


def _format_scoreboard(
    summary_rows: List[Dict[str, Any]],
    preset: str,
    pool_audit: Dict[str, Any],
    total_elapsed_s: float,
    is_smoke: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Render publication-grade side-by-side scoreboard with honest regime disclosure."""
    r0_row = next((r for r in summary_rows if r.get("stage") == "round_0_anchor"), None)
    rsi_rows = [r for r in summary_rows if str(r.get("stage", "")).startswith("round_") and r.get("round", 0) >= 1]
    cons_row = next((r for r in summary_rows if r.get("stage") == "consolidation_25k_pool"), None)
    f10_row = next((r for r in summary_rows if r.get("stage") == "final_10k"), None)

    r0_fast_2k = float(r0_row["fast_k2_t32_em"]) * 100.0 if r0_row else 0.0
    r0_deep_2k = float(r0_row["deep_k16_em"]) * 100.0 if r0_row else 0.0
    r0_avg_t = float(r0_row["deep_avg_T"]) if r0_row else 0.0

    # Best post-RSI N=2,000 and Official N=10,000 numbers strictly from measured rows
    post_2k_row = cons_row if cons_row is not None else (rsi_rows[-1] if rsi_rows else r0_row)
    post_10k_row = cons_row if cons_row is not None else f10_row

    post_fast_2k = float(post_2k_row["fast_k2_t32_em"]) * 100.0 if post_2k_row else 0.0
    post_deep_2k = float(post_2k_row["deep_k16_em"]) * 100.0 if post_2k_row else 0.0
    post_avg_t_2k = float(post_2k_row["deep_avg_T"]) if post_2k_row else 0.0
    pool_final = int(post_2k_row.get("verified_pool_size", 1000)) if post_2k_row else 1000
    n_selfplay_added = max(0, pool_final - 1000)

    post_10k_deep = float(post_10k_row["eval_10k_em"]) * 100.0 if post_10k_row and "eval_10k_em" in post_10k_row else None
    post_10k_fast = None
    if post_10k_row is not None:
        if "eval_10k_fast_k2_t32_em" in post_10k_row:
            post_10k_fast = float(post_10k_row["eval_10k_fast_k2_t32_em"]) * 100.0
        elif "fast_k2_t32_em" in post_10k_row and post_10k_row.get("stage") == "final_10k":
            post_10k_fast = float(post_10k_row["fast_k2_t32_em"]) * 100.0
    post_10k_avg_t = None
    if post_10k_row is not None:
        if "eval_10k_avg_T" in post_10k_row:
            post_10k_avg_t = float(post_10k_row["eval_10k_avg_T"])
        elif "deep_avg_T" in post_10k_row:
            post_10k_avg_t = float(post_10k_row["deep_avg_T"])

    lines: List[str] = []
    lines.append("")
    lines.append("=" * 92)
    tag = "SMOKE-TEST SCOREBOARD (TINY CPU CONFIG)" if is_smoke else "OFFICIAL SUDOKU-EXTREME REPRODUCTION SCOREBOARD"
    lines.append(f"  {tag}  |  preset={preset}  |  wall={_fmt_dur(total_elapsed_s)}")
    lines.append("=" * 92)
    lines.append(
        f"  {'Model / Stage':<46} | {'Regime':<16} | {'Fast 32T':>8} | {'Deep K16':>8} | {'avg_T':>6}"
    )
    lines.append("-" * 92)
    lines.append(
        f"  {'HRM (27M, 3.75x larger) [published]':<46} | {'1k labeled':<16} | {'--':>8} | "
        f"{HRM_27M_TARGET_PCT:7.2f}% | {'--':>6}"
    )
    lines.append(
        f"  {'TRM (7M, full 422k test.csv) [published]':<46} | {'1k labeled':<16} | {'--':>8} | "
        f"{TRM_7M_TARGET_PCT:7.2f}% | {'--':>6}"
    )
    lines.append("-" * 92)
    lines.append(
        f"  {'HyperDelta-RT v2.3 (7.20M) Round 0 [N=2,000]':<46} | {'1k labeled':<16} | "
        f"{r0_fast_2k:7.2f}% | {r0_deep_2k:7.2f}% | {r0_avg_t:6.1f}"
    )
    lines.append(
        f"  {'HyperDelta-RT v2.3 (7.20M) Post-RSI [N=2,000]':<46} | {'UNLABELED RSI':<16} | "
        f"{post_fast_2k:7.2f}% | {post_deep_2k:7.2f}% | {post_avg_t_2k:6.1f}"
    )
    if post_10k_deep is not None:
        f10_fast_s = f"{post_10k_fast:7.2f}%" if post_10k_fast is not None else "      --"
        f10_t_s = f"{post_10k_avg_t:6.1f}" if post_10k_avg_t is not None else "    --"
        lines.append(
            f"  {'HyperDelta-RT v2.3 (7.20M) Post-RSI [N=10,000]':<46} | {'UNLABELED RSI':<16} | "
            f"{f10_fast_s:>8} | {post_10k_deep:7.2f}% | {f10_t_s:>6}"
        )
    lines.append("-" * 92)
    lines.append(
        f"  Self-Play Gain (N=2,000):  Fast {r0_fast_2k:.2f}% -> {post_fast_2k:.2f}% "
        f"({post_fast_2k - r0_fast_2k:+.2f} pp)  |  "
        f"Deep {r0_deep_2k:.2f}% -> {post_deep_2k:.2f}% ({post_deep_2k - r0_deep_2k:+.2f} pp)"
    )
    if post_10k_deep is not None:
        lines.append(
            f"  Official N=10,000 vs Baselines:  "
            f"vs HRM 27M ({HRM_27M_TARGET_PCT:.1f}%): {post_10k_deep - HRM_27M_TARGET_PCT:+.2f} pp  |  "
            f"vs TRM 7M ({TRM_7M_TARGET_PCT:.1f}%): {post_10k_deep - TRM_7M_TARGET_PCT:+.2f} pp"
        )
    lines.append(
        f"  Anti-Leakage Audit: pool={pool_audit.get('n_pool', 0):,} (hash={str(pool_audit.get('pool_hash', ''))[:12]}), "
        f"answer_column_read={pool_audit.get('answer_column_read')}, "
        f"exact_overlap=0, d4_digit_overlap=0 vs protected splits + "
        f"{pool_audit.get('n_test_full_rows_excluded', 0):,} test_full.csv rows"
    )
    lines.append("  [REGIME DISCLOSURE] Post-RSI uses [UNLABELED SELF-PLAY RSI]: 1,000 human-labeled puzzles +")
    lines.append(
        f"    +{n_selfplay_added:,} zero-human-label self-play puzzles filtered by deterministic 27-unit Sudoku"
    )
    lines.append("    rules during training ONLY. All held-out evaluations (N=2,000 & N=10,000) use pure")
    lines.append("    unsupervised adaptive halting (ZERO rules at test time, ZERO Chain-of-Thought).")
    lines.append("=" * 92)

    summary_obj: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "smoke_test": bool(is_smoke),
        "wall_sec": round(total_elapsed_s, 1),
        "model_params": {
            "total_params": EXPECTED_7M_TOTAL_PARAMS,
            "non_embed_params": EXPECTED_7M_NON_EMBED_PARAMS,
        },
        "regime_disclosure": {
            "round0_regime": "1,000 human-labeled puzzles + D4/digit symmetry augmentation ([AUG])",
            "post_rsi_regime": (
                f"[UNLABELED SELF-PLAY RSI] 1,000 human-labeled puzzles + {n_selfplay_added:,} zero-label "
                "self-play puzzles verified by deterministic 27-unit Sudoku rules during training ONLY; "
                "pure unsupervised adaptive halting at held-out eval (ZERO rules at test time, ZERO CoT)"
            ),
            "published_references": {
                "hrm_27m_pct": HRM_27M_TARGET_PCT,
                "trm_7m_1k_labeled_422k_test_pct": TRM_7M_TARGET_PCT,
            },
        },
        "pool_audit": pool_audit,
        "round0_n2k": {
            "fast_k2_t32_pct": round(r0_fast_2k, 2),
            "deep_k16_pct": round(r0_deep_2k, 2),
            "avg_T": round(r0_avg_t, 2),
        },
        "post_rsi_n2k": {
            "fast_k2_t32_pct": round(post_fast_2k, 2),
            "deep_k16_pct": round(post_deep_2k, 2),
            "avg_T": round(post_avg_t_2k, 2),
            "verified_pool_size": pool_final,
        },
        "post_rsi_official_10k": {
            "fast_k2_t32_pct": round(post_10k_fast, 2) if post_10k_fast is not None else None,
            "deep_k16_pct": round(post_10k_deep, 2) if post_10k_deep is not None else None,
            "avg_T": round(post_10k_avg_t, 2) if post_10k_avg_t is not None else None,
            "gap_vs_hrm_pp": round(post_10k_deep - HRM_27M_TARGET_PCT, 2) if post_10k_deep is not None else None,
            "gap_vs_trm_pp": round(post_10k_deep - TRM_7M_TARGET_PCT, 2) if post_10k_deep is not None else None,
        },
        "rounds_logged": len(summary_rows),
    }
    return "\n".join(lines), summary_obj


def _run_smoke_test(args: argparse.Namespace) -> None:
    """Ultra-fast (~20s) end-to-end CPU smoke test exercising all 5 pipeline stages cleanly."""
    from src.benchmarks.base import BenchmarkDataset
    from scripts.run_latent_alphazero_rsi import (
        _append_summary,
        _ds_hash,
        _load_or_build_official_10k_dataset,
        build_or_load_unlabeled_pool_15k,
        build_sudoku_extreme_splits,
        distill_round,
        evaluate_fast_fixed,
        evaluate_sudoku_adaptive_halt_dist,
        run_self_play_generation,
    )
    from scripts.run_rsi_consolidation import distill_consolidation

    t_all = time.perf_counter()
    device = torch.device("cpu")
    use_temp = args.out_dir == DEFAULT_OUT_DIR
    smoke_root = Path(tempfile.mkdtemp(prefix="hyperdelta_repro_smoke_")) if use_temp else Path(args.out_dir)
    if not smoke_root.is_absolute():
        smoke_root = PROJECT_ROOT / smoke_root
    if not use_temp:
        _assert_safe_out_dir(smoke_root)
    smoke_root.mkdir(parents=True, exist_ok=True)
    rsi_dir = smoke_root / "rsi"
    rsi_dir.mkdir(parents=True, exist_ok=True)
    summary_jsonl = smoke_root / "rsi_summary.jsonl"

    try:
        # Stage 1: Dataset + Split Hash + 30k Zero-Label Pool Verification
        _banner(1, 5, "Dataset & Anti-Leakage Verification (CPU Smoke-Test)")
        splits_2k = build_sudoku_extreme_splits(
            seed=args.seed, n_train=1000, n_val=500, n_test=2000, augment=False, download_full_csv=False, use_cache=True
        )
        h_tr = _ds_hash(splits_2k.train)
        h_val = _ds_hash(splits_2k.id_val)
        h_2k = _ds_hash(splits_2k.ood_tests["public_test"])
        assert h_tr.startswith("789230c25b1f"), f"Bad train_1k hash: {h_tr}"
        assert h_val.startswith("fed62223b59b"), f"Bad id_val hash: {h_val}"
        assert h_2k.startswith("1587f058e1df"), f"Bad public_test_2k hash: {h_2k}"
        ds_10k, h_10k = _load_or_build_official_10k_dataset(splits_2k.task_spec, seed=args.seed)
        assert h_10k.startswith("e364f44834c2"), f"Bad official_10k hash: {h_10k}"
        pool, pool_audit, eval_canon_sols = build_or_load_unlabeled_pool_15k(
            splits_2k, ds_10k, n_pool=int(PRESETS[args.preset]["pool_size"]), seed=args.seed
        )
        assert pool_audit.get("answer_column_read") is False
        assert int(pool_audit.get("exact_overlap_vs_all_protected", -1)) == 0
        assert int(pool_audit.get("d4_digit_overlap_vs_all_protected", -1)) == 0
        print(
            f"  [VERIFIED] train_1k={h_tr[:12]} | id_val={h_val[:12]} | N=2k={h_2k[:12]} | "
            f"N=10k={h_10k[:12]} | pool={len(pool):,} (hash={pool_audit['pool_hash'][:12]}, overlap=0)",
            flush=True,
        )

        # Stage 2: Exact 7.20M Model Construction + 2-Step Base Supervised Train
        _banner(2, 5, "Round 0 Base Supervised Training (7.20M Exact Architecture, 2-step CPU smoke)")
        seed_everything(args.seed)
        model, pinfo = build_sudoku_7m_model(splits_2k.task_spec, grad_ckpt=False)
        assert pinfo["total_params"] == EXPECTED_7M_TOTAL_PARAMS
        assert pinfo["non_embed_params"] == EXPECTED_7M_NON_EMBED_PARAMS
        print(
            f"  [MODEL] Exact 7.20M verified: total={pinfo['total_params']:,}, "
            f"non_embed={pinfo['non_embed_params']:,}",
            flush=True,
        )
        mini_val = BenchmarkDataset(splits_2k.id_val.records[:4], "id_val", splits_2k.task_spec)
        mini_2k = BenchmarkDataset(splits_2k.ood_tests["public_test"].records[:4], "public_test", splits_2k.task_spec)
        mini_10k = BenchmarkDataset(ds_10k.records[:4], "public_test", splits_2k.task_spec)

        base_ckpt = smoke_root / "round0_base_best.pt"
        base_stats = distill_round(
            model,
            list(splits_2k.train.records[:8]),
            mini_val,
            splits_2k.task_spec,
            device=device,
            round_idx=0,
            max_steps=2,
            batch_size=4,
            lr=1e-3,
            min_lr_ratio=0.05,
            warmup_steps=1,
            weight_decay=0.1,
            ema_decay=0.999,
            deep_sup_cycles=2,
            cycle_steps=2,
            eval_every=2,
            max_vram_mb=10000.0,
            seed=args.seed,
            best_ckpt_path=base_ckpt,
            progress_jsonl=smoke_root / "round0_base_progress.jsonl",
            eval_bs=4,
            num_workers=0,
        )
        assert base_ckpt.exists() and base_stats["steps_completed"] == 2
        r0_fast = evaluate_fast_fixed(model, mini_2k, device, K=2, T=8, batch_size=4)
        r0_ah = evaluate_sudoku_adaptive_halt_dist(model, mini_2k, device, eval_K=[2], dT=16, T_max=32, batch_size=4)
        _append_summary(
            summary_jsonl,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "round": 0,
                "stage": "round_0_anchor",
                "verified_pool_size": 1000,
                "id_val_em": base_stats["best_id_val_em"],
                "fast_k2_t32_em": r0_fast["exact_match"],
                "deep_k16_em": r0_ah[-1]["exact_match"],
                "deep_avg_T": r0_ah[-1]["avg_T"],
            },
        )

        # Stage 3: Unlabeled Self-Play + 27-Unit Verifier Filter + Fast-Weight Distillation
        _banner(3, 5, "Latent AlphaZero RSI — Self-Play + 27-Unit Filter + Distillation (CPU smoke)")
        seen_tr_sols = {r.canonical_hash for r in splits_2k.train.records[:8]}
        sp_recs, sp_stats = run_self_play_generation(
            model,
            pool[:4],
            eval_canon_sol_hashes=eval_canon_sols,
            existing_train_canon_sols=seen_tr_sols,
            device=device,
            search_K=2,
            search_T_max=32,
            search_dT=16,
            batch_size=4,
        )
        (rsi_dir / "round1_verified_selfplay.json").write_text(json.dumps(sp_stats, indent=2), encoding="utf-8")
        r1_ckpt = rsi_dir / "round1_best.pt"
        r1_stats = distill_round(
            model,
            list(splits_2k.train.records[:8]) + sp_recs,
            mini_val,
            splits_2k.task_spec,
            device=device,
            round_idx=1,
            max_steps=2,
            batch_size=4,
            lr=3e-4,
            min_lr_ratio=0.067,
            warmup_steps=1,
            weight_decay=0.1,
            ema_decay=0.999,
            deep_sup_cycles=2,
            cycle_steps=2,
            eval_every=2,
            max_vram_mb=10000.0,
            seed=args.seed,
            best_ckpt_path=r1_ckpt,
            progress_jsonl=rsi_dir / "round1_progress.jsonl",
            eval_bs=4,
            num_workers=0,
        )
        assert r1_ckpt.exists() and r1_stats["steps_completed"] == 2
        r1_fast = evaluate_fast_fixed(model, mini_2k, device, K=2, T=8, batch_size=4)
        r1_ah = evaluate_sudoku_adaptive_halt_dist(model, mini_2k, device, eval_K=[2], dT=16, T_max=32, batch_size=4)
        _append_summary(
            summary_jsonl,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "round": 1,
                "stage": "round_1",
                "unlabeled_queried": 4,
                "unlabeled_solved": len(sp_recs),
                "verified_pool_size": 1000 + len(sp_recs),
                "id_val_em": r1_stats["best_id_val_em"],
                "fast_k2_t32_em": r1_fast["exact_match"],
                "deep_k16_em": r1_ah[-1]["exact_match"],
                "deep_avg_T": r1_ah[-1]["avg_T"],
            },
        )

        # Stage 4: Smooth Low-LR Consolidation (`id_val_loss` selection) + Mini N=10k Eval
        _banner(4, 5, "Final Zero-Label Consolidation Distillation + Official Eval (CPU smoke)")
        cons_ckpt = rsi_dir / "consolidation_best.pt"
        cons_stats = distill_consolidation(
            model,
            list(splits_2k.train.records[:8]) + sp_recs,
            mini_val,
            splits_2k.task_spec,
            device=device,
            round_idx=6,
            max_steps=2,
            batch_size=4,
            lr=1.5e-4,
            min_lr=1.0e-5,
            warmup_steps=1,
            weight_decay=0.1,
            ema_decay=0.999,
            deep_sup_cycles=2,
            cycle_steps=2,
            eval_every=2,
            max_vram_mb=10000.0,
            seed=args.seed,
            best_ckpt_path=cons_ckpt,
            mirror_ckpt_path=None,
            progress_jsonl=rsi_dir / "round6_progress.jsonl",
            eval_bs=4,
            num_workers=0,
        )
        assert cons_ckpt.exists() and cons_stats["steps_completed"] == 2
        c_fast_2k = evaluate_fast_fixed(model, mini_2k, device, K=2, T=8, batch_size=4)
        c_ah_2k = evaluate_sudoku_adaptive_halt_dist(model, mini_2k, device, eval_K=[2], dT=16, T_max=32, batch_size=4)
        c_fast_10k = evaluate_fast_fixed(model, mini_10k, device, K=2, T=8, batch_size=4)
        c_ah_10k = evaluate_sudoku_adaptive_halt_dist(model, mini_10k, device, eval_K=[2], dT=16, T_max=32, batch_size=4)
        _append_summary(
            summary_jsonl,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "round": 6,
                "stage": "consolidation_25k_pool",
                "verified_pool_size": 1000 + len(sp_recs),
                "id_val_em": cons_stats["best_id_val_em"],
                "id_val_loss": cons_stats["best_id_val_loss"],
                "fast_k2_t32_em": c_fast_2k["exact_match"],
                "deep_k16_em": c_ah_2k[-1]["exact_match"],
                "deep_avg_T": c_ah_2k[-1]["avg_T"],
                "eval_10k_fast_k2_t32_em": c_fast_10k["exact_match"],
                "eval_10k_em": c_ah_10k[-1]["exact_match"],
                "eval_10k_avg_T": c_ah_10k[-1]["avg_T"],
            },
        )

        # Stage 5: Scoreboard & Summary Verification
        _banner(5, 5, "Final Scoreboard & Summary Artifact (CPU smoke)")
        elapsed = time.perf_counter() - t_all
        rows = _read_jsonl(summary_jsonl)
        board_str, summary_obj = _format_scoreboard(rows, args.preset, pool_audit, elapsed, is_smoke=True)
        print(board_str, flush=True)
        out_summary = smoke_root / "repro_summary.json"
        out_summary.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
        assert out_summary.exists() and len(rows) == 3
        print(f"\n[SMOKE-TEST PASS] All 5 stages verified end-to-end on CPU in {_fmt_dur(elapsed)}!", flush=True)
    finally:
        if use_temp:
            shutil.rmtree(smoke_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-Command Turnkey Reproduction: 7.20M HyperDelta-RT v2.3 on Sudoku-Extreme (Zero-CoT + RSI)"
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="auto",
        help="Number of GPUs to use ('auto' detects all visible CUDA GPUs; 0 forces CPU).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=("fast", "full"),
        default="fast",
        help=(
            "'fast': Round 0 base + 3 RSI rounds (~3h on 2x3090, ~89%% N=10k); "
            "'full': Round 0 base + 5 RSI rounds + 10k-step low-LR consolidation (~3.8h on 2x3090, 90%%+)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for checkpoints, logs, and repro_summary.json (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume cleanly from completed stages/rounds already present inside --out-dir.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Ultra-fast (~20s) end-to-end CPU dry-run exercising all 5 stages (0 GPU VRAM).",
    )
    parser.add_argument(
        "--init-base-ckpt",
        type=str,
        default="",
        help="Optional pre-trained Round 0 base checkpoint (skips Stage 2 base training if provided).",
    )
    parser.add_argument(
        "--nccl-p2p-disable",
        type=str,
        choices=("auto", "0", "1"),
        default="auto",
        help="PCIe multi-GPU NCCL P2P guard ('auto' sets NCCL_P2P_DISABLE=1 on non-NVLink PCIe hosts).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Per-GPU training batch size (default: 64).")
    parser.add_argument("--eval-bs", type=int, default=64, help="Per-GPU evaluation/self-play batch size (default: 64).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers per GPU (default: 4).")
    parser.add_argument("--eval-every", type=int, default=500, help="id_val evaluation cadence in steps (default: 500).")
    parser.add_argument("--base-steps", type=int, default=0, help="Override Stage 2 base training steps (0 = preset).")
    parser.add_argument("--base-lr", type=float, default=0.0, help="Override Stage 2 base LR (0 = preset 1e-3).")
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing for <=12 GB GPUs.")
    parser.add_argument("--max-vram-mb", type=float, default=0.0, help="Per-GPU VRAM budget in MB (0 = auto).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--_stage", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    # Internal torchrun worker entry point for Stage 2
    if args._stage == "base_train":
        _run_base_train_worker(args)
        return

    # Ultra-fast CPU smoke-test mode
    if args.smoke_test:
        _run_smoke_test(args)
        return

    preset_cfg = PRESETS[args.preset]
    base_steps = int(args.base_steps) if args.base_steps > 0 else int(preset_cfg["base_steps"])
    base_lr = float(args.base_lr) if args.base_lr > 0 else float(preset_cfg["base_lr"])
    n_gpus = _resolve_gpu_count(args.gpus)
    if n_gpus == 0:
        raise RuntimeError(
            "No CUDA GPU detected for full training. Pass --smoke-test for CPU verification, "
            "or run on a CUDA GPU machine."
        )

    nccl_disable = _detect_pcie_nccl_p2p_disable(args.nccl_p2p_disable, n_gpus)
    sub_env = _build_subprocess_env(n_gpus, nccl_disable)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    _assert_safe_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rsi_dir = out_dir / "rsi"
    rsi_dir.mkdir(parents=True, exist_ok=True)
    summary_jsonl = out_dir / "rsi_summary.jsonl"

    # Match per-GPU eval batch size safely to VRAM (e.g. 32 on 16 GB GPU, 64 on >=24 GB GPU)
    eval_bs = int(args.eval_bs)
    if torch.cuda.is_available():
        gpu0_mb = torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0)
        if gpu0_mb <= 18500.0 and eval_bs > 32:
            eval_bs = 32

    num_workers = 0 if os.name == "nt" else int(args.num_workers)
    eta_h = preset_cfg["eta_hours_2gpu"] if n_gpus >= 2 else preset_cfg["eta_hours_1gpu"]
    total_stages = 5 if preset_cfg["run_consolidation"] else 4

    print("=" * 84)
    print("HYPERDELTA-RT v2.3 — ONE-COMMAND SUDOKU-EXTREME SOTA REPRODUCTION")
    print("=" * 84)
    print(f"  Preset      : {args.preset} ({preset_cfg['description']})")
    print(f"  Hardware    : {n_gpus}x {torch.cuda.get_device_name(0)} (NCCL_P2P_DISABLE={int(nccl_disable)}, LRT_COMPILE={sub_env['LRT_COMPILE']})")
    print(f"  Output Dir  : {out_dir}")
    print(f"  Est. Runtime: ~{eta_h:.1f} hours ({total_stages} stages) | resume={args.resume}")
    print("=" * 84, flush=True)

    t_pipeline = time.perf_counter()
    rsi_script = PROJECT_ROOT / "scripts" / "run_latent_alphazero_rsi.py"
    cons_script = PROJECT_ROOT / "scripts" / "run_rsi_consolidation.py"

    # -------------------------------------------------------------------------
    # STAGE 1: Dataset Download & 30k Zero-Label Anti-Leakage Pool Audit
    # -------------------------------------------------------------------------
    _banner(
        1,
        total_stages,
        "Dataset Download & Zero-Label Anti-Leakage Pool Verification",
        f"sapientinc/sudoku-extreme + {preset_cfg['pool_size']:,}-puzzle zero-label pool (0 overlap vs 422,786 test_full.csv)",
    )
    _run_subprocess(
        [
            sys.executable,
            "-u",
            str(rsi_script),
            "--pool-size",
            str(preset_cfg["pool_size"]),
            "--build-pool-only",
            "--seed",
            str(args.seed),
        ],
        env=sub_env,
        label="Stage 1: Data & Anti-Leakage Pool",
    )

    from scripts.run_latent_alphazero_rsi import _default_pool_path

    pool_json_path = _default_pool_path(int(preset_cfg["pool_size"]))
    pool_audit = json.loads(pool_json_path.read_text(encoding="utf-8"))["audit"]
    assert pool_audit.get("answer_column_read") is False, "Pool audit failed: answer_column_read must be False!"
    assert int(pool_audit.get("exact_overlap_vs_all_protected", -1)) == 0, "Pool audit failed: exact overlap != 0!"
    assert int(pool_audit.get("d4_digit_overlap_vs_all_protected", -1)) == 0, "Pool audit failed: D4 overlap != 0!"

    # -------------------------------------------------------------------------
    # STAGE 2: Round 0 Base Supervised Training (1,000 Labeled Puzzles + [AUG])
    # -------------------------------------------------------------------------
    base_ckpt = out_dir / "round0_base_best.pt"
    base_done_marker = out_dir / "stage2_base_done.json"
    _banner(
        2,
        total_stages,
        "Round 0 Base Supervised Training (7.20M HyperDelta-RT v2.3, 1,000 Labeled + [AUG])",
        f"steps={base_steps:,} | eff_bs={args.batch_size * n_gpus} ({n_gpus}x{args.batch_size}) | lr={base_lr:.1e} | EMA=0.999",
    )
    if args.init_base_ckpt:
        src_ckpt = Path(args.init_base_ckpt)
        if not src_ckpt.is_absolute():
            src_ckpt = PROJECT_ROOT / src_ckpt
        if not src_ckpt.exists():
            raise FileNotFoundError(f"--init-base-ckpt not found: {src_ckpt}")
        base_ckpt = src_ckpt
        print(f"  [SKIP] Using provided --init-base-ckpt: {base_ckpt}", flush=True)
    elif args.resume and base_ckpt.exists() and base_done_marker.exists():
        print(f"  [RESUME] Stage 2 already complete -> {base_ckpt}", flush=True)
    else:
        base_args = [
            "--_stage",
            "base_train",
            "--out-dir",
            str(out_dir),
            "--base-steps",
            str(base_steps),
            "--base-lr",
            str(base_lr),
            "--batch-size",
            str(args.batch_size),
            "--eval-bs",
            str(eval_bs),
            "--eval-every",
            str(args.eval_every),
            "--num-workers",
            str(num_workers),
            "--max-vram-mb",
            str(args.max_vram_mb),
            "--seed",
            str(args.seed),
        ]
        if args.grad_ckpt:
            base_args.append("--grad-ckpt")
        _run_subprocess(
            _build_launch_cmd(Path(__file__).resolve(), base_args, n_gpus),
            env=sub_env,
            label="Stage 2: Round 0 Base Supervised Training",
        )

    # -------------------------------------------------------------------------
    # STAGE 3: Latent AlphaZero Bounded RSI (Rounds 1..3 or 1..5)
    # -------------------------------------------------------------------------
    target_rounds = int(preset_cfg["rsi_rounds"])
    rsi_lr = float(preset_cfg["rsi_lr_multi"] if n_gpus >= 2 else preset_cfg["rsi_lr_1gpu"])
    _banner(
        3,
        total_stages,
        f"Latent AlphaZero Bounded RSI (Rounds 1..{target_rounds}, ZERO Human Labels)",
        f"{preset_cfg['puzzles_per_round']:,} unlabeled/round | {preset_cfg['rsi_distill_steps']:,} distill steps/round | "
        f"eff_bs={args.batch_size * n_gpus} | lr={rsi_lr:.1e}",
    )

    completed_rounds = 0
    if args.resume:
        for r in range(1, target_rounds + 1):
            if (rsi_dir / f"round{r}_best.pt").exists() and (rsi_dir / f"round{r}_verified_selfplay.json").exists():
                completed_rounds = r
            else:
                break

    existing_rows = _read_jsonl(summary_jsonl)
    has_final_10k = any(r.get("stage") == "final_10k" for r in existing_rows)

    if args.resume and completed_rounds >= target_rounds and has_final_10k:
        print(f"  [RESUME] Stage 3 already complete through Round {completed_rounds} + Official N=10,000.", flush=True)
    else:
        rsi_args: List[str] = [
            "--anchor-ckpt",
            str(base_ckpt),
            "--rsi-dir",
            str(rsi_dir),
            "--summary-jsonl",
            str(summary_jsonl),
            "--pool-size",
            str(preset_cfg["pool_size"]),
            "--rounds",
            str(target_rounds),
            "--puzzles-per-round",
            str(preset_cfg["puzzles_per_round"]),
            "--distill-steps",
            str(preset_cfg["rsi_distill_steps"]),
            "--distill-bs",
            str(args.batch_size),
            "--distill-lr",
            str(rsi_lr),
            "--eval-bs",
            str(eval_bs),
            "--eval-every",
            str(args.eval_every),
            "--num-workers",
            str(num_workers),
            "--ema",
            "0.999",
            "--max-vram-mb",
            str(args.max_vram_mb),
            "--seed",
            str(args.seed),
        ]
        if args.grad_ckpt:
            rsi_args.append("--grad-ckpt")
        else:
            rsi_args.append("--no-grad-ckpt")
        if args.resume and completed_rounds >= 1 and completed_rounds < target_rounds:
            pool_csv = ",".join(
                str(rsi_dir / f"round{i}_verified_selfplay.json") for i in range(1, completed_rounds + 1)
            )
            rsi_args.extend(
                [
                    "--resume-round",
                    str(completed_rounds + 1),
                    "--resume-ckpt",
                    str(rsi_dir / f"round{completed_rounds}_best.pt"),
                    "--resume-pool",
                    pool_csv,
                ]
            )
            existing_stages = {str(r.get("stage", "")) for r in existing_rows}
            if f"round_{completed_rounds}" not in existing_stages:
                rsi_args.append("--eval-resume-first")
            print(f"  [RESUME] Continuing RSI from Round {completed_rounds + 1}/{target_rounds}...", flush=True)

        _run_subprocess(
            _build_launch_cmd(rsi_script, rsi_args, n_gpus),
            env=sub_env,
            label=f"Stage 3: Latent AlphaZero RSI (Rounds 1..{target_rounds})",
        )

    # -------------------------------------------------------------------------
    # STAGE 4: Final Zero-Label Consolidation Pass (`--preset full` only)
    # -------------------------------------------------------------------------
    if preset_cfg["run_consolidation"]:
        _banner(
            4,
            total_stages,
            "Final Zero-Label Consolidation Distillation (Full Verified Pool, Smooth Low LR)",
            f"steps={preset_cfg['consolidation_steps']:,} | lr={preset_cfg['consolidation_lr']:.1e}->"
            f"{preset_cfg['consolidation_min_lr']:.1e} | selection=id_val_loss",
        )
        rows_now = _read_jsonl(summary_jsonl)
        cons_done = (rsi_dir / "consolidation_best.pt").exists() and any(
            r.get("stage") == "consolidation_25k_pool" for r in rows_now
        )
        if args.resume and cons_done:
            print(f"  [RESUME] Stage 4 consolidation already complete -> {rsi_dir / 'consolidation_best.pt'}", flush=True)
        else:
            best_r, best_ckpt, best_val = _select_best_rsi_round(rows_now, rsi_dir, target_rounds)
            pool_csv = ",".join(
                str(rsi_dir / f"round{i}_verified_selfplay.json")
                for i in range(1, target_rounds + 1)
                if (rsi_dir / f"round{i}_verified_selfplay.json").exists()
            )
            print(
                f"  [SELECT] Initializing consolidation from id_val-best Round {best_r} "
                f"(id_val={best_val*100:.2f}%, ckpt={best_ckpt.name})",
                flush=True,
            )
            cons_args: List[str] = [
                "--init-ckpt",
                str(best_ckpt),
                "--pool-files",
                pool_csv,
                "--rsi-dir",
                str(rsi_dir),
                "--summary-jsonl",
                str(summary_jsonl),
                "--round-idx",
                str(target_rounds + 1),
                "--steps",
                str(preset_cfg["consolidation_steps"]),
                "--batch-size",
                str(args.batch_size),
                "--eval-bs",
                str(eval_bs),
                "--lr",
                str(preset_cfg["consolidation_lr"]),
                "--min-lr",
                str(preset_cfg["consolidation_min_lr"]),
                "--warmup-steps",
                str(preset_cfg["consolidation_warmup"]),
                "--eval-every",
                str(args.eval_every),
                "--num-workers",
                str(num_workers),
                "--max-vram-mb",
                str(args.max_vram_mb),
                "--seed",
                str(args.seed),
            ]
            if args.grad_ckpt:
                cons_args.append("--grad-ckpt")
            _run_subprocess(
                _build_launch_cmd(cons_script, cons_args, n_gpus),
                env=sub_env,
                label="Stage 4: Final Zero-Label Consolidation",
            )

    # -------------------------------------------------------------------------
    # FINAL STAGE: Official Side-by-Side Scoreboard & repro_summary.json
    # -------------------------------------------------------------------------
    _banner(total_stages, total_stages, "Final Official Scoreboard & Reproduction Summary")
    total_elapsed = time.perf_counter() - t_pipeline
    final_rows = _read_jsonl(summary_jsonl)
    board_str, summary_obj = _format_scoreboard(final_rows, args.preset, pool_audit, total_elapsed, is_smoke=False)
    print(board_str, flush=True)
    repro_summary_path = out_dir / "repro_summary.json"
    repro_summary_path.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    print(f"\n[REPRODUCTION COMPLETE] Saved summary -> {repro_summary_path}", flush=True)


if __name__ == "__main__":
    main()
