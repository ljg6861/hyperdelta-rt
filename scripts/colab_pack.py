"""Colab G4/H100 Repo Packager & Remote Bootstrap Helper (`#397`).

Bundles `src/`, `scripts/`, `tests/`, `docs/EVAL_PROTOCOL.md`, and cached `data/`
(`csp_sudoku`, `lm`, `graph`, `sudoku9x9`) into a clean POSIX-path `colab_bundle.tar.gz`
(strictly excluding `.venv/`, `results/checkpoints/`, `__pycache__/`, `.gpu.lock*`,
and temporary files) for single-command upload to Google Colab via `colab upload`.

Examples:
    python scripts/colab_pack.py
    python scripts/colab_pack.py --include-results --out colab_bundle.tar.gz --verify
"""

from __future__ import annotations

import argparse
import os
import tarfile
import time
from pathlib import Path
from typing import Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_INCLUDE_PATHS: Tuple[str, ...] = (
    "src",
    "scripts",
    "tests",
    "docs/EVAL_PROTOCOL.md",
    "data/csp_sudoku",
    "data/lm",
    "data/graph",
    "data/sudoku9x9",
    "data/reasoning_benchmarks/maze30",
)

EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".venv",
    "checkpoints",
}

EXCLUDE_FILE_SUFFIXES = (".pyc", ".pyo", ".pt", ".pth", ".tmp")
EXCLUDE_FILE_NAMES = {".gpu.lock", ".gpu.lock.info", "colab_bundle.tar.gz"}

REMOTE_BOOTSTRAP_CMD = (
    "mkdir -p /content/lrt && cd /content/lrt && "
    "tar -xzf /content/colab_bundle.tar.gz && "
    "pip install -q einops tokenizers scipy matplotlib pytest datasets && "
    "python3 -c \"import torch; "
    "print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), "
    "'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', "
    "'BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)\" && "
    "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader"
)


def _should_skip_file(path: Path) -> bool:
    if path.name in EXCLUDE_FILE_NAMES:
        return True
    if path.suffix.lower() in EXCLUDE_FILE_SUFFIXES:
        return True
    if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
        return True
    return False


def collect_bundle_files(
    project_root: Path,
    include_results: bool = False,
    include_scale13m: bool = False,
) -> List[Tuple[Path, str]]:
    """Return sorted list of `(abs_path, posix_arcname)` pairs to pack."""
    items: List[Tuple[Path, str]] = []
    seen_arcs: set[str] = set()

    targets = list(DEFAULT_INCLUDE_PATHS)
    if include_results:
        targets.append("results")

    for rel in targets:
        target = project_root / rel
        if not target.exists():
            continue
        if target.is_file():
            if _should_skip_file(target):
                continue
            arc = target.relative_to(project_root).as_posix()
            if arc not in seen_arcs:
                seen_arcs.add(arc)
                items.append((target, arc))
            continue

        for root, dirs, files in os.walk(target):
            root_path = Path(root)
            # Prune excluded directories in-place
            pruned = []
            for d in sorted(dirs):
                if d in EXCLUDE_DIR_NAMES:
                    continue
                if rel == "results" and d == "scale13m" and not include_scale13m:
                    continue
                pruned.append(d)
            dirs[:] = pruned

            for fname in sorted(files):
                fpath = root_path / fname
                if _should_skip_file(fpath):
                    continue
                if rel == "results" and fpath.suffix.lower() not in (".jsonl", ".json"):
                    continue
                arc = fpath.relative_to(project_root).as_posix()
                if arc not in seen_arcs:
                    seen_arcs.add(arc)
                    items.append((fpath, arc))

    items.sort(key=lambda x: x[1])
    return items


def build_bundle(
    out_path: Path,
    include_results: bool = False,
    include_scale13m: bool = False,
    compresslevel: int = 6,
) -> dict:
    """Create POSIX-normalized gzipped tar archive at `out_path`."""
    t0 = time.perf_counter()
    files = collect_bundle_files(
        PROJECT_ROOT,
        include_results=include_results,
        include_scale13m=include_scale13m,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.tar.gz")

    raw_bytes = 0
    with tarfile.open(tmp_path, mode="w:gz", compresslevel=compresslevel) as tf:
        for abs_path, arcname in files:
            raw_bytes += abs_path.stat().st_size
            info = tf.gettarinfo(str(abs_path), arcname=arcname)
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            with open(abs_path, "rb") as fh:
                tf.addfile(info, fh)
    tmp_path.replace(out_path)
    gz_bytes = out_path.stat().st_size
    elapsed = time.perf_counter() - t0

    return {
        "out_path": str(out_path),
        "n_files": len(files),
        "raw_mb": raw_bytes / (1024.0 * 1024.0),
        "gz_mb": gz_bytes / (1024.0 * 1024.0),
        "elapsed_s": elapsed,
    }


def verify_bundle(bundle_path: Path) -> None:
    """Verify tarball integrity: no Windows backslashes, no checkpoints/.venv/.pt leaks."""
    with tarfile.open(bundle_path, mode="r:gz") as tf:
        names = tf.getnames()
    assert len(names) > 20, f"Bundle suspiciously small ({len(names)} files)"
    for n in names:
        assert "\\" not in n, f"Non-POSIX backslash in arcname: {n}"
        assert "/checkpoints/" not in f"/{n}/", f"Checkpoint leaked into bundle: {n}"
        assert not n.endswith(".pt"), f"Model weight .pt leaked into bundle: {n}"
        assert not n.startswith(".venv/"), f".venv leaked into bundle: {n}"
        assert "__pycache__" not in n, f"__pycache__ leaked into bundle: {n}"
    for req in (
        "src/common.py",
        "src/trainer.py",
        "src/benchmarks/sudoku9x9.py",
        "src/benchmarks/frontier_lm.py",
        "src/benchmarks/reasoning_grids.py",
        "scripts/run_reasoning_benchmarks.py",
        "src/models/hyper_delta_v23.py",
        "docs/EVAL_PROTOCOL.md",
    ):
        assert req in names, f"Required file missing from bundle: {req}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack repo & cached data for Colab G4/H100")
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROJECT_ROOT / "colab_bundle.tar.gz"),
        help="Destination archive path",
    )
    parser.add_argument(
        "--include-results",
        action="store_true",
        help="Include lightweight results/*.jsonl (strictly excluding checkpoints/*.pt)",
    )
    parser.add_argument(
        "--include-scale13m",
        action="store_true",
        help="Include results/scale13m/*.jsonl when --include-results is set",
    )
    parser.add_argument("--compresslevel", type=int, default=6)
    parser.add_argument("--verify", action="store_true", help="Run integrity check after packing")
    args = parser.parse_args()

    out_path = Path(args.out)
    stats = build_bundle(
        out_path,
        include_results=args.include_results,
        include_scale13m=args.include_scale13m,
        compresslevel=args.compresslevel,
    )
    if args.verify:
        verify_bundle(out_path)
        print("[VERIFY PASS] Archive POSIX paths, required files, and zero checkpoint/venv leaks confirmed.")

    print(
        f"[PACKED] {stats['out_path']} | files={stats['n_files']} | "
        f"raw={stats['raw_mb']:.2f} MB -> gz={stats['gz_mb']:.2f} MB ({stats['elapsed_s']:.2f}s)"
    )
    print("\n--- Colab Remote Upload & Bootstrap Commands ---")
    print(f'1. Upload:    .venv\\Scripts\\colab.exe upload "{stats["out_path"]}" /content/colab_bundle.tar.gz -s <SESSION>')
    print(f'2. Bootstrap: .venv\\Scripts\\colab.exe ssh -s <SESSION> -- "{REMOTE_BOOTSTRAP_CMD}"')


if __name__ == "__main__":
    main()
