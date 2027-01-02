#!/usr/bin/env python3
"""Safe Google Colab H100/A100/G4 Launcher & Minimal Code Packager for StateBench.

Hard Guardrails Enforced by Code:
  1. Allowed Colab GPU tiers ONLY: `H100`, `A100`, `G4` (explicitly rejects `L4` / `T4`).
  2. Dry-run `--plan` by default — NEVER allocates a Colab VM unless `--execute` is passed.
  3. Minimal POSIX code bundle (`< 500 KB`): packs ONLY `src/`, `experiments/babylm_v2/train_v2.py`,
     and `experiments/statebench/` (strictly excluding `vendor/`, `sources/`, `__pycache__/`,
     `.venv/`, checkpoints, `.pt`, `.safetensors`, secrets, and `.gpu.lock*`).
  4. On-VM data generation & HF caching: clones `allenai/state-bench`, caches pinned HF
     `allenai/state-bench@ceb0bbf5e992d2012432a82ef28a76c44ce908ef` + `allenai/Olmo-3-1025-7B`
     tokenizer ONLY (never 7B weights), and generates leak-free splits (`verify_zero_leakage == 0`)
     directly on the Colab VM so zero multi-GB uploads occur over home broadband.
  5. Mandatory Teardown (`try ... finally`): `--execute` ALWAYS executes `colab stop -s <session>`
     and verifies `colab usage` reports `Usage rate: 0.00/hr` and `Active assignments: 0`.

Examples (zero billing):
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe experiments/statebench/colab_h100_launcher.py --plan --preset phase2_multiseed
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe experiments/statebench/colab_h100_launcher.py --plan --preset phase3_multiformat --pack-out /tmp/sb_code.tar.gz
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_COLAB_GPUS: Tuple[str, ...] = ("H100", "A100", "G4")
FORBIDDEN_COLAB_GPUS: Tuple[str, ...] = ("L4", "T4")
SINGLE_SHAPE_GPUS: Tuple[str, ...] = ("H100", "G4")
COLAB_PUBLIC_API_BASE = "https://colaboratory.googleapis.com/v1beta"
VALID_PRESETS: Tuple[str, ...] = (
    "phase2_multiseed",
    "phase3_multiformat",
    "phase2_v264_c2b_49M",
    "phase3_v264_c2b_49M",
    "phase2_v265_c2b_49M",
    "phase3_v265_c2b_49M",
)

OFFICIAL_HF_REV = "ceb0bbf5e992d2012432a82ef28a76c44ce908ef"
OFFICIAL_STATEBENCH_GIT = "https://github.com/allenai/state-bench.git"

# Minimal code-only inclusion list (keeps upload < 500 KB)
MINIMAL_INCLUDE_PATHS: Tuple[str, ...] = (
    "src/__init__.py",
    "src/common.py",
    "src/metrics.py",
    "src/gpu_lock.py",
    "src/models/delta_workspace_rt.py",
    "src/models/hyper_delta_rt.py",
    "src/models/hyper_delta_v2.py",
    "src/models/hyper_delta_v21.py",
    "src/models/hyper_delta_v22.py",
    "src/models/hyper_delta_v23.py",
    "src/models/hyper_delta_v24.py",
    "src/models/hyper_delta_v25.py",
    "src/models/hyper_delta_v26.py",
    "src/kernels",
    "experiments/babylm_v2/train_v2.py",
    "experiments/babylm_v2/hf_export_v2.py",
    "experiments/babylm_v2/data/__init__.py",
    "experiments/babylm_v2/data/curriculum_dataset.py",
    "experiments/babylm_v2/models",
    "experiments/statebench",
    "scripts/reproduce_statebench_sota.py",
)

EXCLUDE_DIR_NAMES = {
    "vendor",
    "sources",
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".venv",
    "checkpoints",
    "runs",
    "data",
}

EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".pt", ".pth", ".safetensors", ".bin", ".npy", ".tar", ".gz", ".zip")
EXCLUDE_FILE_NAMES = {".gpu.lock", ".gpu.lock.info", "env_config.json", ".env"}


def validate_gpu_tier(gpu: str) -> str:
    """Enforce hard Colab GPU guardrail: H100 / A100 / G4 ONLY (NEVER L4/T4)."""
    g = str(gpu).strip().upper()
    if g in FORBIDDEN_COLAB_GPUS or g not in ALLOWED_COLAB_GPUS:
        raise ValueError(
            f"Disallowed Colab GPU tier {gpu!r}. Policy permits ONLY {ALLOWED_COLAB_GPUS} (NEVER L4/T4)."
        )
    return g


def resolve_high_mem(gpu: str, *, no_high_mem: bool = False) -> bool:
    """Omit --high-mem / SHAPE_HIGHMEM automatically for single-shape GPUs (H100, G4).

    Verified via official `GET /v1beta/runtimespecs`: H100 and G4 offer SHAPE_STANDARD only,
    while A100 offers both SHAPE_HIGHMEM and SHAPE_STANDARD (controllable via --no-high-mem).
    """
    g = validate_gpu_tier(gpu)
    if g in SINGLE_SHAPE_GPUS:
        return False
    return not bool(no_high_mem)


def parse_gpu_fallback(gpu: str, gpu_fallback: Optional[str] = None) -> List[str]:
    """Parse & validate ordered GPU tier list (strictly rejecting L4/T4 before any API call)."""
    raw = [x.strip() for x in gpu_fallback.split(",") if x.strip()] if gpu_fallback else [gpu]
    if not raw:
        raise ValueError("At least one allowed Colab GPU tier (H100, A100, G4) must be specified.")
    out: List[str] = []
    for item in raw:
        g = validate_gpu_tier(item)
        if g not in out:
            out.append(g)
    return out


def resolve_quota_project(explicit: Optional[str] = None) -> Optional[str]:
    """Read GCP quota project strictly from CLI flag or env vars (never hardcoded in repo)."""
    for val in (explicit, os.getenv("COLAB_QUOTA_PROJECT"), os.getenv("GOOGLE_CLOUD_QUOTA_PROJECT")):
        if val and str(val).strip():
            return str(val).strip()
    return None


def resolve_colab_cli(explicit_path: Optional[str] = None) -> Path:
    """Locate `.venv/Scripts/colab.exe` (Windows) or `.venv/bin/colab` (Linux/macOS)."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Explicit colab CLI not found: {p}")

    candidates = [
        REPO_ROOT / ".venv" / "Scripts" / "colab.exe",
        REPO_ROOT / ".venv" / "bin" / "colab",
        Path(sys.executable).parent / "colab.exe",
        Path(sys.executable).parent / "colab",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def _should_skip(rel_parts: Sequence[str], path: Path) -> bool:
    if path.name in EXCLUDE_FILE_NAMES:
        return True
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    if any(part in EXCLUDE_DIR_NAMES for part in rel_parts):
        return True
    return False


def collect_minimal_bundle_files(repo_root: Path = REPO_ROOT) -> List[Tuple[Path, str]]:
    """Collect sorted `(abs_path, posix_arcname)` pairs for minimal StateBench code upload."""
    items: List[Tuple[Path, str]] = []
    seen: set[str] = set()

    for rel in MINIMAL_INCLUDE_PATHS:
        target = repo_root / rel
        if not target.exists():
            continue
        if target.is_file():
            rel_path = target.relative_to(repo_root)
            # Explicitly whitelisted source files (e.g. experiments/babylm_v2/data/curriculum_dataset.py)
            # only check filename/suffix guards, not directory-walk exclusions.
            if target.name in EXCLUDE_FILE_NAMES or target.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            arc = rel_path.as_posix()
            if arc not in seen:
                seen.add(arc)
                items.append((target, arc))
            continue

        for root, dirs, files in os.walk(target):
            root_path = Path(root)
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIR_NAMES)
            for fname in sorted(files):
                fpath = root_path / fname
                rel_path = fpath.relative_to(repo_root)
                if _should_skip(rel_path.parts, fpath):
                    continue
                arc = rel_path.as_posix()
                if arc not in seen:
                    seen.add(arc)
                    items.append((fpath, arc))

    items.sort(key=lambda x: x[1])
    return items


def pack_minimal_bundle(out_path: Path, repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Create and verify a POSIX-normalized minimal code tarball (strictly excluding vendor/data/ckpts)."""
    t0 = time.perf_counter()
    files = collect_minimal_bundle_files(repo_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.tar.gz")

    raw_bytes = 0
    with tarfile.open(tmp_path, mode="w:gz", compresslevel=6) as tf:
        for abs_path, arcname in files:
            raw_bytes += abs_path.stat().st_size
            info = tf.gettarinfo(str(abs_path), arcname=arcname)
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            with abs_path.open("rb") as fh:
                tf.addfile(info, fh)
    tmp_path.replace(out_path)
    verify_minimal_bundle(out_path)

    return {
        "out_path": str(out_path),
        "n_files": len(files),
        "raw_kb": round(raw_bytes / 1024.0, 2),
        "gz_kb": round(out_path.stat().st_size / 1024.0, 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "files": [arc for _, arc in files],
    }


def verify_minimal_bundle(bundle_path: Path) -> None:
    """Assert POSIX paths, required StateBench modules, and zero vendor/sources/secrets/weight leaks."""
    with tarfile.open(bundle_path, mode="r:gz") as tf:
        names = tf.getnames()
    assert len(names) >= 15, f"Bundle unexpectedly small: {len(names)} files"
    for n in names:
        assert "\\" not in n, f"Non-POSIX backslash in archive path: {n}"
        parts = set(n.split("/"))
        for bad_dir in ("vendor", "sources", ".venv", ".git", "__pycache__", "checkpoints"):
            assert bad_dir not in parts, f"Forbidden directory {bad_dir!r} leaked into bundle: {n}"
        assert not n.endswith(EXCLUDE_SUFFIXES), f"Forbidden binary/weight file leaked into bundle: {n}"
        assert Path(n).name not in EXCLUDE_FILE_NAMES, f"Forbidden secret/lock file leaked into bundle: {n}"

    required = (
        "src/common.py",
        "src/models/hyper_delta_v26.py",
        "experiments/statebench/kernels/triton_h_deltascan_v26.py",
        "experiments/statebench/baselines.py",
        "experiments/statebench/data_pipeline.py",
        "experiments/statebench/evaluator.py",
        "experiments/statebench/train_statebench.py",
        "experiments/babylm_v2/train_v2.py",
        "experiments/babylm_v2/hf_export_v2.py",
        "experiments/babylm_v2/data/curriculum_dataset.py",
    )
    for req in required:
        assert req in names, f"Required file missing from minimal bundle: {req}"


def build_remote_bootstrap_cmd(
    *,
    preset: str,
    run_name: str,
    seed: int = 42,
    arch: str = "hyperdelta_v26",
    attn_mode: str = "pure_delta",
    thinking_steps: int = 4,
    total_steps: Optional[int] = None,
    eval_max_per_bucket: int = 64,
    prelude_dw_conv: bool = False,
    n_householder: int = 1,
    b1_bias_init: Optional[float] = None,
    householder_layers: Optional[str] = None,
    extra_train_args: str = "",
) -> Dict[str, str]:
    """Generate clean, copy-pasteable remote Colab shell commands for bootstrap, data, train, and eval."""
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {VALID_PRESETS}.")

    is_phase3 = preset in ("phase3_multiformat", "phase3_v264_c2b_49M", "phase3_v265_c2b_49M")
    is_v265_c2b = preset in ("phase2_v265_c2b_49M", "phase3_v265_c2b_49M")
    is_v264_c2b = preset in ("phase2_v264_c2b_49M", "phase3_v264_c2b_49M") or is_v265_c2b
    eff_prelude_dw_conv = bool(prelude_dw_conv or is_v265_c2b)
    eff_total_steps = (
        int(total_steps)
        if total_steps is not None
        else (
            20000
            if preset in ("phase3_v264_c2b_49M", "phase3_v265_c2b_49M")
            else (15000 if preset in ("phase2_v264_c2b_49M", "phase2_v265_c2b_49M") else 5000)
        )
    )

    vm_root = "/content/lrt"
    vendor_dir = f"{vm_root}/experiments/statebench/vendor/state-bench"
    cache_root = "/content/sb_cache"
    tok_dir = f"{cache_root}/olmo3_tokenizer"
    data_mode = "phase3_multiformat" if is_phase3 else "phase2_formal"
    data_dir = f"/content/sb_data/{data_mode}"
    run_dir = f"/content/sb_runs/{run_name}"

    env_prefix = (
        f"export PYTHONPATH={vm_root} "
        f"HF_HUB_CACHE={cache_root}/hub HF_DATASETS_CACHE={cache_root}/datasets "
        f"LRT_TRITON_SCAN=1 LRT_COMPILE=0 LRT_NO_GPU_LOCK=1 PYTHONUNBUFFERED=1"
    )

    bootstrap_cmd = (
        f"set -euo pipefail; mkdir -p {vm_root} {cache_root}/hub {cache_root}/datasets {data_dir} {run_dir}; "
        f"tar -xzf /content/statebench_code.tar.gz -C {vm_root}; "
        f"if [ ! -d {vendor_dir}/.git ]; then git clone --depth 1 {OFFICIAL_STATEBENCH_GIT} {vendor_dir}; fi; "
        f"pip install -q orjson pydantic pyyaml tqdm einops hatchling editables 'datasets>=4.0' 'transformers>=4.57'; "
        f"pip install -q --no-build-isolation --no-deps -e {vendor_dir}; "
        f"nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader; "
        f"python3 -c \"import torch, triton; assert torch.cuda.is_available(); "
        f"print('VM_READY:', torch.cuda.get_device_name(0), 'torch', torch.__version__, 'triton', triton.__version__)\""
    )

    # Fast on-VM HF cache + tokenizer ONLY (no 7B weights!) + leak-free split generation & memmap build
    if is_phase3:
        train_per_w = 16000
        val_per_w = 128
        train_memmap = f"{data_dir}/memmap/train_all_formats"
        val_memmap = f"{data_dir}/memmap/val_all_formats"
        val_jsonl = f"{data_dir}/rendered/val_all_formats.jsonl"
        max_seq_len = 6144
        eval_configs = (
            "integer-code-modular--periodic integer-code-modular--solvable "
            "integer-code-modular--aperiodic integer-code-modular--r-trivial "
            "people-in-rooms--periodic spreadsheet-cells-modular--periodic "
            "cube-painting--periodic status-lights--periodic"
        )
    else:
        train_per_w = 32000
        val_per_w = 256
        train_memmap = f"{data_dir}/memmap/train_all_4_tiers"
        val_memmap = f"{data_dir}/memmap/val_all_4_tiers"
        val_jsonl = f"{data_dir}/rendered/val_all_4_tiers.jsonl"
        max_seq_len = 4096
        eval_configs = (
            "integer-code-modular--periodic integer-code-modular--aperiodic "
            "integer-code-modular--solvable integer-code-modular--r-trivial"
        )

    data_gen_cmd = (
        f"set -euo pipefail; {env_prefix}; "
        f"python3 -c \""
        f"from pathlib import Path; "
        f"from transformers import AutoTokenizer; "
        f"from experiments.statebench.data_pipeline import ("
        f"SplitBuildConfig, build_leak_free_splits, build_tokenized_memmap, "
        f"load_official_test_semantic_ids); "
        f"tok = AutoTokenizer.from_pretrained('allenai/Olmo-3-1025-7B', use_fast=True); "
        f"tok.save_pretrained('{tok_dir}'); "
        f"test_ids = load_official_test_semantic_ids(cache_path='{data_dir}/semantics/test_ids.json', "
        f"hf_cache_dir='{cache_root}/datasets', revision='{OFFICIAL_HF_REV}'); "
        f"cfg = SplitBuildConfig(output_dir=Path('{data_dir}'), mode='{data_mode}', seed=13, "
        f"train_samples_per_width={train_per_w}, val_samples_per_width={val_per_w}); "
        f"m = build_leak_free_splits(cfg, test_ids=test_ids, run_verification=True); "
        f"assert m['leakage_report']['passed'] and all(v == 0 for v in m['leakage_report']['overlaps'].values()); "
        f"build_tokenized_memmap(sorted(m['train_files'].values()), '{train_memmap}', tok); "
        f"build_tokenized_memmap(sorted(m['val_files'].values()), '{val_memmap}', tok); "
        f"print('DATA_READY zero_leakage=PASS', m['leakage_report']['overlaps'])\"; "
        f"cat {data_dir}/rendered/*/val.jsonl > {val_jsonl}"
    )

    if is_v264_c2b:
        # Audited HyperDelta-RT v2.6.4/v2.6.5 C2e (48.97M <= 50M, d=512, d_emb=256, H=4, dh=128, 1+6+1, long_overwrite)
        curriculum = "0.10:400,0.25:900,0.45:1800,1.0:999999" if is_phase3 else "0.15:220,0.35:450,0.60:900,1.0:999999"
        warmup = 400 if is_phase3 else 300
        mtb, gacc = (12288, 2)
        eval_every = 1000 if is_phase3 else 500
        save_every = 5000
        t_probs_flag = " --t-sample-probs 0.05,0.15,0.35,0.45" if int(thinking_steps) == 4 else ""
        pre_dw_flag = " --prelude-dw-conv" if eff_prelude_dw_conv else ""
        nhh_flag = f" --n-householder {int(n_householder)}" if int(n_householder) > 1 else ""
        b1_flag = f" --b1-bias-init {float(b1_bias_init)}" if b1_bias_init is not None else ""
        hl_flag = (
            f" --householder-layers {str(householder_layers).strip()}"
            if (householder_layers is not None and str(householder_layers).strip())
            else ""
        )
        train_cmd = (
            f"set -euo pipefail; {env_prefix} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; "
            f"python3 {vm_root}/experiments/statebench/train_statebench.py "
            f"--arch hyperdelta_v26 --attn-mode pure_delta "
            f"--banach-contraction --no-dw-conv{pre_dw_flag}{nhh_flag}{b1_flag}{hl_flag} --delta-gate-init long_overwrite "
            f"--n-layers 8 --n-prelude-layers 1 --n-core-layers 6 --n-coda-layers 1 "
            f"--thinking-steps {thinking_steps} --train-t-mode weighted_sample{t_probs_flag} "
            f"--target-params 49000000 --vocab-size 100352 --d-emb 256 --d-model 512 --n-heads 4 --beta-max 2.0 "
            f"--train-memmap {train_memmap} --val-memmap {val_memmap} --val-jsonl {val_jsonl} --val-mc-limit 256 "
            f"--tokenizer {tok_dir} --max-seq-len {max_seq_len} "
            f"--loss-mode completion_only --optimizer adamw --lr 1e-3 --weight-decay 0.01 --embed-wd 0.01 "
            f"--z-loss-weight 0.0 --min-lr-ratio 0.1 --warmup-steps {warmup} --grad-clip 1.0 "
            f"--ema 0.998 --lr-gated-ema "
            f"--self-distill-teacher ema --self-distill-weight 0.12 --self-distill-temp 2.0 "
            f"--self-distill-topk 64 --self-distill-start-frac 0.15 --self-distill-anneal-start 0.70 "
            f"--self-distill-ema-sync 50 --self-distill-teacher-T {thinking_steps} "
            f"--length-curriculum '{curriculum}' "
            f"--total-steps {eff_total_steps} --max-tokens-per-batch {mtb} --grad-accum {gacc} --max-batch-size 64 "
            f"--eval-every {eval_every} --save-every {save_every} --log-every 50 --seed {seed} --dtype bfloat16 "
            f"--output-dir {run_dir} {extra_train_args}".strip()
        )
    else:
        arch_flags = f"--arch {arch}"
        if arch == "hyperdelta_v26":
            pre_dw_flag = " --prelude-dw-conv" if eff_prelude_dw_conv else ""
            nhh_flag = f" --n-householder {int(n_householder)}" if int(n_householder) > 1 else ""
            b1_flag = f" --b1-bias-init {float(b1_bias_init)}" if b1_bias_init is not None else ""
            hl_flag = (
                f" --householder-layers {str(householder_layers).strip()}"
                if (householder_layers is not None and str(householder_layers).strip())
                else ""
            )
            arch_flags += (
                f" --attn-mode {attn_mode}{pre_dw_flag}{nhh_flag}{b1_flag}{hl_flag} --n-layers 12 --thinking-steps {thinking_steps} "
                f"--train-t-mode weighted_sample"
            )
        else:
            arch_flags += " --n-layers 12"

        train_cmd = (
            f"set -euo pipefail; {env_prefix} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; "
            f"python3 {vm_root}/experiments/statebench/train_statebench.py "
            f"{arch_flags} --target-params 38000000 --vocab-size 100352 --d-emb 0 --d-model 256 --n-heads 4 "
            f"--train-memmap {train_memmap} --val-memmap {val_memmap} --val-jsonl {val_jsonl} --val-mc-limit 256 "
            f"--tokenizer {tok_dir} --max-seq-len {max_seq_len} "
            f"--loss-mode completion_only --optimizer adamw --lr 1e-3 --weight-decay 0.01 --embed-wd 0.01 "
            f"--z-loss-weight 0.0 --min-lr-ratio 0.1 --warmup-steps 200 --grad-clip 1.0 --ema 0.0 "
            f"--length-curriculum '0.20:220,0.45:450,0.70:900,1.0:999999' "
            f"--total-steps {eff_total_steps} --max-tokens-per-batch 24576 --max-batch-size 64 "
            f"--eval-every 500 --save-every 1000 --log-every 50 --seed {seed} --dtype bfloat16 "
            f"--output-dir {run_dir} {extra_train_args}".strip()
        )

    use_ema_eval = "True" if is_v264_c2b else "False"
    eval_cmd = (
        f"set -euo pipefail; {env_prefix}; "
        f"for cfg in {eval_configs}; do "
        f"python3 -c \""
        f"import json, torch; from pathlib import Path; from datasets import load_dataset; "
        f"from experiments.statebench.evaluator import ("
        f"EvalConfig, assign_log2_bucket, compare_against_official_baselines, "
        f"evaluate_records, load_statebench_checkpoint); "
        f"ck = Path('{run_dir}/last.pt'); "
        f"m, tok = load_statebench_checkpoint(ck, device='cuda', dtype=torch.bfloat16, tokenizer_name='{tok_dir}'); "
        f"raw_ck = torch.load(ck, map_location='cpu', weights_only=False); "
        f"(m.load_state_dict(raw_ck['ema_state_dict'], strict=True) "
        f"if ({use_ema_eval} and isinstance(raw_ck, dict) and raw_ck.get('ema_state_dict')) else None); "
        f"ds = load_dataset('allenai/state-bench', '$cfg', revision='{OFFICIAL_HF_REV}', "
        f"cache_dir='{cache_root}/datasets'); "
        f"by_b = {{}}; "
        f"[by_b.setdefault(assign_log2_bucket(int(r['num_assignments'])), []).append(dict(r)) "
        f"for sp in sorted(ds.keys()) for r in ds[sp]]; "
        f"long_bkts = {{'[1024, 2048)','[2048, 4096)','[4096, 8192)','[8192, 16384)','[16384, 32768)','[32768, 65536)'}}; "
        f"recs = [r for b in sorted(by_b) for r in by_b[b][:(32 if b in long_bkts else {eval_max_per_bucket})]]; "
        f"rep = evaluate_records(m, tok, recs, config=EvalConfig(joiner='\\n', eval_mc=True, "
        f"eval_generative=True, chunk_size=2048, num_steps={thinking_steps}, include_per_example=True), "
        f"device='cuda', dtype=torch.bfloat16, model_name='{run_name}'); "
        f"rep['eval_config'] = {{'hf_config': '$cfg', 'num_steps': {thinking_steps}, 'use_ema': {use_ema_eval}}}; "
        f"rep['official_comparison'] = compare_against_official_baselines(rep, mode='direct_trained'); "
        f"Path('{run_dir}/eval_${{cfg}}.json').write_text(json.dumps(rep, indent=2) + '\\n'); "
        f"print('$cfg DONE overall_mc=', rep['overall'].get('mc_acc_pct'), 'gen_em=', rep['overall'].get('gen_em_pct'))\"; "
        f"done; "
        f"tar -czf /content/{run_name}_results.tar.gz -C /content/sb_runs {run_name}/train_log.jsonl "
        f"{run_name}/summary.json $(cd /content/sb_runs && ls {run_name}/eval_*.json)"
    )

    return {
        "bootstrap_cmd": bootstrap_cmd,
        "data_gen_cmd": data_gen_cmd,
        "train_cmd": train_cmd,
        "eval_cmd": eval_cmd,
        "remote_results_tar": f"/content/{run_name}_results.tar.gz",
    }


class ColabV1BetaError(RuntimeError):
    """Error returned by the official Google Colab Public API (`colaboratory.googleapis.com/v1beta`)."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, body: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class ColabV1BetaClient:
    """Official Google Colab Public API (`colaboratory.googleapis.com/v1beta`) LRO client.

    Safety & Quota Guardrails:
      - Reads GCP quota project strictly from `quota_project` arg / env var (zero hardcoded IDs).
      - Uses existing `colab-cli` OAuth2 credentials (`X-Goog-User-Project` header).
      - Strictly enforces ALLOWED_COLAB_GPUS (`H100`, `A100`, `G4` ONLY — never `L4`/`T4`).
      - ZERO blind retry loops on `POST /v1beta/runtimes` (respects strict `2/min · 8/4hr · 20/day` quota!).
    """

    def __init__(
        self,
        quota_project: str,
        *,
        base_url: str = COLAB_PUBLIC_API_BASE,
        request_fn: Optional[Callable[..., Any]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not quota_project or not str(quota_project).strip():
            raise ValueError(
                "Colab v1beta Public API requires a GCP quota project via --quota-project "
                "or COLAB_QUOTA_PROJECT / GOOGLE_CLOUD_QUOTA_PROJECT env var."
            )
        self.quota_project = str(quota_project).strip()
        self.base_url = base_url.rstrip("/")
        self._request_fn = request_fn
        self._sleep = sleep_fn
        self._creds = None

    def _headers(self) -> Dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Goog-User-Project": self.quota_project,
            "X-Colab-Client-Agent": "colab-cli",
        }

    def _get_request_fn(self) -> Callable[..., Any]:
        if self._request_fn is not None:
            return self._request_fn
        if self._creds is None:
            from colab_cli.auth import get_credentials
            from colab_cli.common import state

            self._creds = get_credentials(state.client_oauth_config, provider=state.auth_provider)
        return self._creds.request

    def _call(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: float = 65.0,
    ) -> Tuple[int, Dict[str, Any], str]:
        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        req_fn = self._get_request_fn()
        kwargs: Dict[str, Any] = {"headers": self._headers(), "timeout": timeout}
        if params:
            kwargs["params"] = params
        if json_body is not None:
            kwargs["json"] = json_body
        resp = req_fn(method, url, **kwargs)
        status = int(getattr(resp, "status_code", 0))
        text = str(getattr(resp, "text", "") or "")
        data: Dict[str, Any] = {}
        if text.strip():
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    data = parsed
            except ValueError:
                pass
        return status, data, text

    def list_runtime_specs(self) -> List[Dict[str, Any]]:
        """Read-only `GET /v1beta/runtimespecs` (zero allocation, zero quota cost)."""
        status, data, text = self._call("GET", "/runtimespecs", timeout=20.0)
        if status != 200:
            raise ColabV1BetaError(
                f"GET /v1beta/runtimespecs failed (HTTP {status}): {text[:300]}",
                status_code=status,
                body=text,
            )
        specs = data.get("runtimeSpecs") or []
        return [s for s in specs if isinstance(s, dict)]

    def list_runtimes(self) -> List[Dict[str, Any]]:
        """Read-only `GET /v1beta/runtimes` (zero allocation, zero quota cost)."""
        status, data, text = self._call("GET", "/runtimes", timeout=20.0)
        if status != 200:
            raise ColabV1BetaError(
                f"GET /v1beta/runtimes failed (HTTP {status}): {text[:300]}",
                status_code=status,
                body=text,
            )
        runtimes = data.get("runtimes") or []
        return [r for r in runtimes if isinstance(r, dict)]

    def get_runtime(self, runtime_name: str) -> Dict[str, Any]:
        """Read-only `GET /v1beta/{runtime_name}` (fallback `list_runtimes()`) to refresh proxy tokens."""
        clean_name = runtime_name.lstrip("/")
        if not clean_name.startswith("runtimes/"):
            clean_name = f"runtimes/{clean_name}"
        status, data, text = self._call("GET", f"/{clean_name}", timeout=20.0)
        if status == 200 and isinstance(data, dict) and isinstance(data.get("connectionInfo"), dict):
            return data
        # Fallback to matching in GET /v1beta/runtimes (still read-only with X-Goog-User-Project)
        for rt in self.list_runtimes():
            rname = str(rt.get("name") or "").lstrip("/")
            if rname == clean_name and isinstance(rt.get("connectionInfo"), dict):
                return rt
        raise ColabV1BetaError(
            f"GET /v1beta/{clean_name} failed to return connectionInfo (HTTP {status}): {text[:300]}",
            status_code=status,
            body=text,
        )

    def delete_runtime(self, runtime_name: str) -> None:
        """Delete a runtime assignment via `DELETE /v1beta/{runtime_name}` (idempotent on 404)."""
        clean_name = runtime_name.lstrip("/")
        if not clean_name.startswith("runtimes/"):
            clean_name = f"runtimes/{clean_name}"
        status, _, text = self._call("DELETE", f"/{clean_name}", timeout=30.0)
        if status not in (200, 202, 204, 404):
            raise ColabV1BetaError(
                f"DELETE /v1beta/{clean_name} failed (HTTP {status}): {text[:300]}",
                status_code=status,
                body=text,
            )

    def _wait_operation(
        self,
        op: Dict[str, Any],
        *,
        wait_timeout_s: float = 300.0,
        poll_interval_s: float = 5.0,
    ) -> Dict[str, Any]:
        """Wait for a v1beta Long-Running Operation (`:wait` with bounded GET fallback)."""
        deadline = time.monotonic() + max(5.0, float(wait_timeout_s))
        cur = dict(op)
        op_name = str(cur.get("name") or "").lstrip("/")
        use_wait_rpc = True

        while not cur.get("done"):
            if not op_name:
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise ColabV1BetaError(
                    f"Operation {op_name} timed out after {wait_timeout_s:.0f}s before completing."
                )

            if use_wait_rpc:
                wait_slice = max(5, min(60, int(rem)))
                st, data, text = self._call(
                    "POST",
                    f"/{op_name}:wait",
                    json_body={"timeout": f"{wait_slice}s"},
                    timeout=wait_slice + 15.0,
                )
                if st == 200 and data:
                    cur = data
                    if cur.get("done"):
                        break
                    continue
                if st in (400, 404, 405, 501):
                    # Fall back to standard AIP-151 GET operation polling if :wait is unsupported.
                    use_wait_rpc = False
                else:
                    raise ColabV1BetaError(
                        f"POST /v1beta/{op_name}:wait failed (HTTP {st}): {text[:300]}",
                        status_code=st,
                        body=text,
                    )

            self._sleep(min(float(poll_interval_s), max(0.5, deadline - time.monotonic())))
            st, data, text = self._call("GET", f"/{op_name}", timeout=25.0)
            if st != 200:
                raise ColabV1BetaError(
                    f"GET /v1beta/{op_name} failed (HTTP {st}): {text[:300]}",
                    status_code=st,
                    body=text,
                )
            cur = data

        if cur.get("error"):
            err = cur["error"]
            raise ColabV1BetaError(
                f"Operation {op_name} failed: {json.dumps(err)[:400]}",
                status_code=err.get("code") if isinstance(err, dict) else None,
                body=json.dumps(err),
            )

        runtime = cur.get("response") if isinstance(cur.get("response"), dict) else cur
        if not isinstance(runtime, dict) or "connectionInfo" not in runtime:
            raise ColabV1BetaError(
                f"Operation {op_name} completed without Runtime connectionInfo: {json.dumps(cur)[:400]}"
            )
        return runtime

    def create_runtime(
        self,
        gpu: str,
        *,
        high_mem: bool = False,
        wait_timeout_s: float = 300.0,
        poll_interval_s: float = 5.0,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Single non-retried `POST /v1beta/runtimes?requestId=<uuid4>` + clean async LRO wait."""
        g = validate_gpu_tier(gpu)
        eff_hm = resolve_high_mem(g, no_high_mem=not high_mem)
        shape = "SHAPE_HIGHMEM" if eff_hm else "SHAPE_STANDARD"
        req_id = request_id or str(uuid.uuid4())
        body = {
            "runtimeSpec": {
                "variant": "VARIANT_GPU",
                "accelerator": g,
                "shape": shape,
            }
        }
        status, data, text = self._call(
            "POST",
            "/runtimes",
            params={"requestId": req_id},
            json_body=body,
            timeout=65.0,
        )
        if status not in (200, 201, 202):
            raise ColabV1BetaError(
                f"POST /v1beta/runtimes ({g}/{shape}) failed (HTTP {status}): {text[:400]}",
                status_code=status,
                body=text,
            )

        # Direct Runtime response (rare) vs standard AIP-151 Operation LRO
        if "connectionInfo" in data and not str(data.get("name", "")).startswith("operations/"):
            return data
        return self._wait_operation(data, wait_timeout_s=wait_timeout_s, poll_interval_s=poll_interval_s)

    def create_runtime_with_fallback(
        self,
        tiers: Sequence[str],
        *,
        no_high_mem: bool = False,
        wait_timeout_s: float = 300.0,
        poll_interval_s: float = 5.0,
    ) -> Tuple[str, str, Dict[str, Any]]:
        """Try ordered ALLOWED GPU tiers with AT MOST 1 CreateRuntime call per tier (zero retry loops)."""
        validated = [validate_gpu_tier(t) for t in tiers]
        if not validated:
            raise ValueError("Empty GPU fallback list.")
        errors: List[str] = []
        for g in validated:
            eff_hm = resolve_high_mem(g, no_high_mem=no_high_mem)
            shape = "SHAPE_HIGHMEM" if eff_hm else "SHAPE_STANDARD"
            try:
                rt = self.create_runtime(
                    g,
                    high_mem=eff_hm,
                    wait_timeout_s=wait_timeout_s,
                    poll_interval_s=poll_interval_s,
                )
                return g, shape, rt
            except ColabV1BetaError as exc:
                errors.append(f"{g}/{shape}: {exc}")
        raise ColabV1BetaError(
            "All requested Colab v1beta tiers failed (at most 1 attempt each, zero retries):\n  - "
            + "\n  - ".join(errors)
        )


def register_runtime_in_colab_cli(
    session_name: str,
    runtime: Dict[str, Any],
    *,
    gpu: str,
    shape: str,
    store: Any = None,
) -> Dict[str, str]:
    """Register a v1beta Runtime's `connectionInfo` in `colab_cli.state.StateStore` for ssh/upload/download."""
    ci = runtime.get("connectionInfo") or {}
    url = str(ci.get("url") or "")
    token = str(ci.get("token") or "")
    rt_name = str(runtime.get("name") or "")
    endpoint = str(ci.get("endpoint") or rt_name.removeprefix("runtimes/"))
    if not (url and token and endpoint):
        raise ColabV1BetaError(f"Runtime missing url/token/endpoint in connectionInfo: {runtime}")

    expires_at: Optional[datetime] = None
    exp_raw = ci.get("expireTime")
    if isinstance(exp_raw, str) and exp_raw.strip():
        try:
            expires_at = datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
        except ValueError:
            expires_at = None

    from colab_cli.state import SessionState, StateStore

    target_store = store if store is not None else StateStore()
    machine_shape = "HIGH_RAM" if shape == "SHAPE_HIGHMEM" else "STANDARD"
    s = SessionState(
        name=session_name,
        token=token,
        url=url,
        endpoint=endpoint,
        token_expires_at=expires_at,
        variant="GPU",
        accelerator=validate_gpu_tier(gpu),
        machine_shape=machine_shape,
    )
    target_store.add(s)
    return {"name": session_name, "endpoint": endpoint, "runtime_name": rt_name or f"runtimes/{endpoint}"}


def unregister_runtime_from_colab_cli(session_name: str, *, store: Any = None) -> None:
    """Remove session entry from `colab_cli` StateStore cleanly (never raises)."""
    try:
        from colab_cli.state import StateStore

        target_store = store if store is not None else StateStore()
        target_store.remove(session_name)
    except Exception:
        pass


def check_colab_usage(colab_cli: Path) -> Tuple[bool, str]:
    """Query `colab usage` and verify billing is strictly `0.00/hr` with `Active assignments: 0`."""
    proc = subprocess.run([str(colab_cli), "usage"], capture_output=True, text=True, check=False)
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    zero_rate = bool(re.search(r"Usage rate:\s*0\.00/hr", out))
    zero_active = bool(re.search(r"Active assignments:\s*0\b", out))
    return (proc.returncode == 0 and zero_rate and zero_active), out.strip()


def print_execution_plan(
    *,
    colab_cli: Path,
    session_name: str,
    gpu_tiers: Sequence[str],
    no_high_mem: bool,
    quota_project: Optional[str],
    api_mode: str,
    bundle_path: Path,
    local_results_dir: Path,
    cmds: Dict[str, str],
) -> None:
    """Print the exact dry-run lifecycle plan with zero cloud side effects."""
    use_v1beta = (api_mode == "v1beta") or (api_mode == "auto" and bool(quota_project))
    primary_gpu = gpu_tiers[0]
    hm_flag = " --high-mem" if resolve_high_mem(primary_gpu, no_high_mem=no_high_mem) else ""
    cli = str(colab_cli)
    print("\n================ COLAB H100/A100/G4 EXECUTION PLAN (DRY-RUN) ================")
    print(f"Policy Check: GPUs={list(gpu_tiers)} strictly inside ALLOWED {ALLOWED_COLAB_GPUS} (L4/T4 blocked)")
    print(f"API Mode:     {'v1beta Public API (LRO async wait, <=1 call/tier)' if use_v1beta else 'legacy colab-cli'}")
    print(f"Quota Proj:   {'<from env/flag>' if quota_project else '<unset — pass --quota-project or COLAB_QUOTA_PROJECT>'}")
    print(f"Session:      {session_name}")
    print(f"Code Bundle:  {bundle_path}")
    print(f"Local Output: {local_results_dir}")
    print("\n[Step 1] Allocate Colab Runtime:")
    if use_v1beta:
        tier_specs = [
            f"{g}/{'SHAPE_HIGHMEM' if resolve_high_mem(g, no_high_mem=no_high_mem) else 'SHAPE_STANDARD'}"
            for g in gpu_tiers
        ]
        print(f"  POST {COLAB_PUBLIC_API_BASE}/runtimes?requestId=<uuid4>  # ordered fallback: {' -> '.join(tier_specs)}")
        print("  POST /v1beta/{op}:wait (fallback GET /v1beta/{op}) -> register connectionInfo in colab_cli StateStore")
    else:
        print(f"  {cli} new -s {session_name} --gpu {primary_gpu}{hm_flag}")
    print("\n[Step 2] Upload Minimal Code Bundle (<500 KB, zero vendor/data/ckpts):")
    print(f"  {cli} upload \"{bundle_path}\" /content/statebench_code.tar.gz -s {session_name}")
    print("\n[Step 3] Bootstrap VM + Clone Official state-bench:")
    print(f"  {cli} ssh -s {session_name} -- {shlex.quote(cmds['bootstrap_cmd'])}")
    print("\n[Step 4] Fast On-VM HF Cache + Olmo-3 Tokenizer (0 weights) + Leak-Free Split & Memmap:")
    print(f"  {cli} ssh -s {session_name} -- {shlex.quote(cmds['data_gen_cmd'])}")
    print("\n[Step 5] Run Controlled StateBench Training:")
    print(f"  {cli} ssh -s {session_name} -- {shlex.quote(cmds['train_cmd'])}")
    print("\n[Step 6] Run Official HF StateBench Evaluation + Pack Compact Results:")
    print(f"  {cli} ssh -s {session_name} -- {shlex.quote(cmds['eval_cmd'])}")
    print("\n[Step 7] Download Compact Results Archive:")
    local_tar = local_results_dir / Path(cmds["remote_results_tar"]).name
    print(f"  {cli} download {cmds['remote_results_tar']} \"{local_tar}\" -s {session_name}")
    print("\n[Step 8] MANDATORY Teardown & 0.00 CU/hr Billing Verification:")
    if use_v1beta:
        print(f"  DELETE {COLAB_PUBLIC_API_BASE}/{{runtime.name}} && assert GET /v1beta/runtimes == []")
    else:
        print(f"  {cli} stop -s {session_name}")
    print(f"  {cli} usage   # MUST confirm: Usage rate: 0.00/hr & Active assignments: 0")
    print("=============================================================================\n")


def execute_colab_run(
    *,
    colab_cli: Path,
    session_name: str,
    gpu_tiers: Sequence[str],
    no_high_mem: bool,
    bundle_path: Path,
    local_results_dir: Path,
    cmds: Dict[str, str],
    quota_project: Optional[str] = None,
    api_mode: str = "auto",
    wait_timeout_s: float = 300.0,
    v1beta_client: Optional[ColabV1BetaClient] = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
    store: Any = None,
) -> Dict[str, Any]:
    """Execute end-to-end Colab run with guaranteed `try ... finally` teardown to `0.00 CU/hr`."""
    validated_tiers = [validate_gpu_tier(t) for t in gpu_tiers]
    use_v1beta = (api_mode == "v1beta") or (api_mode == "auto" and (bool(quota_project) or v1beta_client is not None))
    if use_v1beta and v1beta_client is None:
        if not quota_project:
            raise ValueError("--api-mode v1beta requires --quota-project or COLAB_QUOTA_PROJECT env var.")
        v1beta_client = ColabV1BetaClient(quota_project)

    cli = str(colab_cli)
    local_results_dir.mkdir(parents=True, exist_ok=True)
    local_tar = local_results_dir / Path(cmds["remote_results_tar"]).name

    runtime_name: Optional[str] = None
    allocated_gpu: Optional[str] = None
    allocated_shape: Optional[str] = None
    pre_existing_runtimes: set[str] = set()
    session_created = False

    try:
        if use_v1beta:
            assert v1beta_client is not None
            pre_existing_runtimes = {str(r.get("name") or "") for r in v1beta_client.list_runtimes() if r.get("name")}
            allocated_gpu, allocated_shape, rt = v1beta_client.create_runtime_with_fallback(
                validated_tiers,
                no_high_mem=no_high_mem,
                wait_timeout_s=wait_timeout_s,
            )
            reg = register_runtime_in_colab_cli(
                session_name, rt, gpu=allocated_gpu, shape=allocated_shape, store=store
            )
            runtime_name = reg["runtime_name"]
            session_created = True
            print(
                f"[colab_h100_launcher] Allocated via v1beta: {allocated_gpu}/{allocated_shape} "
                f"({runtime_name}) -> registered as session {session_name!r}",
                flush=True,
            )
        else:
            allocated_gpu = validated_tiers[0]
            eff_hm = resolve_high_mem(allocated_gpu, no_high_mem=no_high_mem)
            allocated_shape = "SHAPE_HIGHMEM" if eff_hm else "SHAPE_STANDARD"
            new_cmd = [cli, "new", "-s", session_name, "--gpu", allocated_gpu]
            if eff_hm:
                new_cmd.append("--high-mem")
            subprocess_run(new_cmd, check=True)
            session_created = True

        def _refresh_v1beta_session() -> None:
            if use_v1beta and v1beta_client is not None and runtime_name and allocated_gpu and allocated_shape:
                fresh_rt = v1beta_client.get_runtime(runtime_name)
                register_runtime_in_colab_cli(
                    session_name, fresh_rt, gpu=allocated_gpu, shape=allocated_shape, store=store
                )

        subprocess_run(
            [cli, "upload", str(bundle_path), "/content/statebench_code.tar.gz", "-s", session_name],
            check=True,
        )
        for stage in ("bootstrap_cmd", "data_gen_cmd", "train_cmd", "eval_cmd"):
            _refresh_v1beta_session()
            print(f"[colab_h100_launcher] Running {stage} on {session_name} ({allocated_gpu})...", flush=True)
            subprocess_run([cli, "ssh", "-s", session_name, "--", cmds[stage]], check=True)

        _refresh_v1beta_session()
        subprocess_run(
            [cli, "download", cmds["remote_results_tar"], str(local_tar), "-s", session_name],
            check=True,
        )
        if local_tar.is_file():
            with tarfile.open(local_tar, mode="r:gz") as tf:
                tf.extractall(path=local_results_dir.parent)
        print(f"[colab_h100_launcher] Results downloaded & extracted into {local_results_dir}", flush=True)
        return {
            "api_mode": "v1beta" if use_v1beta else "legacy",
            "gpu": allocated_gpu,
            "shape": allocated_shape,
            "runtime_name": runtime_name,
        }
    finally:
        if use_v1beta and v1beta_client is not None:
            unregister_runtime_from_colab_cli(session_name, store=store)
            if runtime_name:
                print(f"[colab_h100_launcher] Deleting v1beta runtime {runtime_name}...", flush=True)
                try:
                    v1beta_client.delete_runtime(runtime_name)
                except Exception as del_err:
                    print(f"[colab_h100_launcher] WARNING delete_runtime error: {del_err}", file=sys.stderr, flush=True)
            # Sweep any newly created runtime (e.g., if creation completed right after LRO wait timeout)
            try:
                remaining = v1beta_client.list_runtimes()
                for rem_rt in remaining:
                    rname = str(rem_rt.get("name") or "")
                    if rname and rname not in pre_existing_runtimes:
                        print(f"[colab_h100_launcher] Sweeping remaining runtime {rname}...", flush=True)
                        v1beta_client.delete_runtime(rname)
                remaining_after = v1beta_client.list_runtimes()
                if remaining_after:
                    print(
                        f"[colab_h100_launcher] WARNING: {len(remaining_after)} v1beta runtime(s) still listed!",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as list_err:
                print(f"[colab_h100_launcher] WARNING list_runtimes verify error: {list_err}", file=sys.stderr, flush=True)
        elif session_created:
            print(f"[colab_h100_launcher] Stopping Colab session {session_name}...", flush=True)
            subprocess_run([cli, "stop", "-s", session_name], check=False)

        if subprocess_run is subprocess.run:
            ok_zero, usage_out = check_colab_usage(colab_cli)
            print(f"[colab_h100_launcher] Post-teardown colab usage:\n{usage_out}", flush=True)
            if not ok_zero:
                print(
                    "[colab_h100_launcher] WARNING: Active Colab billing detected! Running `colab stop --all`...",
                    file=sys.stderr,
                    flush=True,
                )
                subprocess_run([cli, "stop", "--all"], check=False)
                ok_zero2, usage_out2 = check_colab_usage(colab_cli)
                print(f"[colab_h100_launcher] After stop --all:\n{usage_out2}", flush=True)
                if not ok_zero2:
                    raise RuntimeError("Colab usage is STILL non-zero after `colab stop --all`!")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Safe Google Colab H100/A100/G4 StateBench launcher (v1beta LRO + minimal code packager)."
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Dry-run mode (default): pack/verify & print exact plan.")
    mode.add_argument(
        "--specs",
        action="store_true",
        help="Read-only v1beta check: GET /v1beta/runtimespecs + GET /v1beta/runtimes + colab usage (0 quota cost).",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="ACTUALLY allocate a Colab GPU runtime, run job, download results, and teardown to 0.00 CU/hr.",
    )
    p.add_argument("--preset", choices=VALID_PRESETS, default="phase2_v264_c2b_49M")
    p.add_argument("--session", type=str, default="sb-h100-run")
    p.add_argument("--run-name", type=str, default=None, help="Run name (auto-defaults cleanly per preset).")
    p.add_argument("--gpu", type=str, default="H100", help="Allowed ONLY: H100, A100, G4 (L4/T4 rejected).")
    p.add_argument(
        "--gpu-fallback",
        type=str,
        default=None,
        help="Optional comma-separated ordered fallback tiers (e.g. 'H100,G4,A100'; L4/T4 strictly blocked; <=1 attempt/tier).",
    )
    p.add_argument(
        "--quota-project",
        type=str,
        default=None,
        help="GCP quota project for colaboratory.googleapis.com/v1beta (defaults to COLAB_QUOTA_PROJECT / GOOGLE_CLOUD_QUOTA_PROJECT env).",
    )
    p.add_argument(
        "--api-mode",
        choices=("auto", "v1beta", "legacy"),
        default="auto",
        help="auto uses v1beta whenever quota project is provided; legacy uses colab-cli.",
    )
    p.add_argument("--wait-timeout-s", type=float, default=300.0, help="Max seconds to wait on v1beta CreateRuntime LRO.")
    p.add_argument("--no-high-mem", action="store_true", help="Omit --high-mem / SHAPE_HIGHMEM (always omitted on H100/G4).")
    p.add_argument("--arch", type=str, default="hyperdelta_v26")
    p.add_argument("--attn-mode", type=str, default="pure_delta")
    p.add_argument("--thinking-steps", type=int, default=4)
    p.add_argument("--total-steps", type=int, default=None, help="Training steps (preset default: 15000 p2_v264 / 20000 p3_v264 / 5000 legacy).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-max-per-bucket", type=int, default=64)
    p.add_argument("--prelude-dw-conv", action="store_true", help="v2.6.5: Pass --prelude-dw-conv (automatically enabled for *_v265_* presets).")
    p.add_argument("--n-householder", type=int, default=1, help="v2.7: Chained Householder reflections per token (e.g. 2 for rank-2 DeltaProduct).")
    p.add_argument("--b1-bias-init", type=float, default=None, help="v2.7.1: Sparse residual beta bias init for sub-steps j>=1 (e.g. -2.5).")
    p.add_argument("--householder-layers", type=str, default=None, help="v2.7.1: Comma-separated global layer indices [0..L-1] using --n-householder (e.g. '4,5,6,7,8,9').")
    p.add_argument("--extra-train-args", type=str, default="")
    p.add_argument("--colab-cli", type=str, default=None, help="Optional explicit path to colab CLI.")
    p.add_argument(
        "--pack-out",
        type=str,
        default=None,
        help="Optional output path for minimal code tarball (if omitted in --plan, verifies in a temp dir & cleans up).",
    )
    p.add_argument("--check-usage", action="store_true", help="Also run read-only `colab usage` check.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    colab_cli = resolve_colab_cli(args.colab_cli)
    quota_project = resolve_quota_project(args.quota_project)

    if args.specs:
        if not quota_project:
            print(
                "[ERROR] --specs requires --quota-project or COLAB_QUOTA_PROJECT / GOOGLE_CLOUD_QUOTA_PROJECT env var.",
                file=sys.stderr,
            )
            return 2
        client = ColabV1BetaClient(quota_project)
        specs = client.list_runtime_specs()
        runtimes = client.list_runtimes()
        allowed_specs = [
            s for s in specs
            if (s.get("key") or {}).get("variant") == "VARIANT_GPU"
            and str((s.get("key") or {}).get("accelerator", "")).upper() in ALLOWED_COLAB_GPUS
        ]
        print(f"[V1BETA SPECS] total={len(specs)} | allowed_gpu_tiers={len(allowed_specs)} (L4/T4 excluded by policy):")
        for s in allowed_specs:
            k = s.get("key") or {}
            print(f"  - {k.get('accelerator'):4s} / {k.get('shape'):14s} | eligible={s.get('eligible')}")
        print(f"[V1BETA RUNTIMES] active={len(runtimes)}")
        for rt in runtimes:
            print(f"  - {rt.get('name')} | spec={rt.get('runtimeSpec')}")
        if colab_cli.is_file():
            ok_zero, usage_out = check_colab_usage(colab_cli)
            print(f"[USAGE CHECK] zero_billing={ok_zero}\n{usage_out}")
            if not ok_zero:
                return 2
        return 0

    gpu_tiers = parse_gpu_fallback(args.gpu, args.gpu_fallback)
    default_names = {
        "phase2_v264_c2b_49M": f"colab_p2e_v264_c2b_49M_dh128_242_s{args.seed}",
        "phase3_v264_c2b_49M": f"colab_p3_v264_c2b_49M_dh128_242_s{args.seed}",
        "phase2_v265_c2b_49M": f"colab_p2_v265_c2b_49M_dh128_161_s{args.seed}",
        "phase3_v265_c2b_49M": f"colab_p3_v265_c2b_49M_dh128_161_s{args.seed}",
        "phase3_multiformat": f"colab_p3_v263_s{args.seed}",
        "phase2_multiseed": f"colab_p2_v263_s{args.seed}",
    }
    run_name = args.run_name or default_names[args.preset]

    cmds = build_remote_bootstrap_cmd(
        preset=args.preset,
        run_name=run_name,
        seed=args.seed,
        arch=args.arch,
        attn_mode=args.attn_mode,
        thinking_steps=args.thinking_steps,
        total_steps=args.total_steps,
        eval_max_per_bucket=args.eval_max_per_bucket,
        prelude_dw_conv=bool(args.prelude_dw_conv),
        n_householder=int(args.n_householder),
        b1_bias_init=args.b1_bias_init,
        householder_layers=args.householder_layers,
        extra_train_args=args.extra_train_args,
    )
    local_results_dir = REPO_ROOT / "results" / "statebench" / "runs" / run_name

    if args.execute:
        with tempfile.TemporaryDirectory(prefix="sb_colab_") as td:
            bundle_path = Path(args.pack_out) if args.pack_out else (Path(td) / "statebench_code.tar.gz")
            stats = pack_minimal_bundle(bundle_path)
            print(
                f"[PACK PASS] {stats['out_path']} | files={stats['n_files']} | "
                f"raw={stats['raw_kb']:.1f} KB -> gz={stats['gz_kb']:.1f} KB ({stats['elapsed_s']:.2f}s)"
            )
            execute_colab_run(
                colab_cli=colab_cli,
                session_name=args.session,
                gpu_tiers=gpu_tiers,
                no_high_mem=args.no_high_mem,
                bundle_path=bundle_path,
                local_results_dir=local_results_dir,
                cmds=cmds,
                quota_project=quota_project,
                api_mode=args.api_mode,
                wait_timeout_s=args.wait_timeout_s,
            )
        return 0

    # Default: zero-billing --plan dry-run
    if args.pack_out:
        bundle_path = Path(args.pack_out)
        stats = pack_minimal_bundle(bundle_path)
        print(
            f"[PACK PASS] {stats['out_path']} | files={stats['n_files']} | "
            f"raw={stats['raw_kb']:.1f} KB -> gz={stats['gz_kb']:.1f} KB ({stats['elapsed_s']:.2f}s)"
        )
        print_execution_plan(
            colab_cli=colab_cli,
            session_name=args.session,
            gpu_tiers=gpu_tiers,
            no_high_mem=args.no_high_mem,
            quota_project=quota_project,
            api_mode=args.api_mode,
            bundle_path=bundle_path,
            local_results_dir=local_results_dir,
            cmds=cmds,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="sb_colab_plan_") as td:
            bundle_path = Path(td) / "statebench_code.tar.gz"
            stats = pack_minimal_bundle(bundle_path)
            print(
                f"[PACK PASS] verified in temp dir | files={stats['n_files']} | "
                f"raw={stats['raw_kb']:.1f} KB -> gz={stats['gz_kb']:.1f} KB ({stats['elapsed_s']:.2f}s)"
            )
            print_execution_plan(
                colab_cli=colab_cli,
                session_name=args.session,
                gpu_tiers=gpu_tiers,
                no_high_mem=args.no_high_mem,
                quota_project=quota_project,
                api_mode=args.api_mode,
                bundle_path=Path("<auto_temp>/statebench_code.tar.gz"),
                local_results_dir=local_results_dir,
                cmds=cmds,
            )

    if args.check_usage and colab_cli.is_file():
        ok_zero, usage_out = check_colab_usage(colab_cli)
        print(f"[USAGE CHECK] zero_billing={ok_zero}\n{usage_out}")
        if not ok_zero:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
