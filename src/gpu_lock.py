"""Cross-process GPU lock and VRAM safety utilities for Windows & POSIX.

Ensures parallel swarm workers never collide on GPU VRAM during training or
benchmarking. Uses OS-level file locking (msvcrt on Windows, fcntl on POSIX)
so locks are automatically released by the OS even if a worker crashes.
"""

from __future__ import annotations

import gc
import json
import os
import socket
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCK_PATH = PROJECT_ROOT / ".gpu.lock"
DEFAULT_MAX_VRAM_GB = 4.5


@dataclass
class GPUMemoryInfo:
    device_name: str
    total_mb: float
    free_mb: float
    used_mb: float
    torch_allocated_mb: float
    torch_reserved_mb: float
    torch_peak_mb: float


def get_gpu_memory_info(device: int = 0) -> Optional[GPUMemoryInfo]:
    """Query current GPU VRAM state via PyTorch without spawning subprocesses."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    free_b, total_b = torch.cuda.mem_get_info(device)
    used_b = total_b - free_b
    mib = 1024.0 * 1024.0
    return GPUMemoryInfo(
        device_name=torch.cuda.get_device_name(device),
        total_mb=total_b / mib,
        free_mb=free_b / mib,
        used_mb=used_b / mib,
        torch_allocated_mb=torch.cuda.memory_allocated(device) / mib,
        torch_reserved_mb=torch.cuda.memory_reserved(device) / mib,
        torch_peak_mb=torch.cuda.max_memory_allocated(device) / mib,
    )


def clear_cuda_cache() -> None:
    """Release cached PyTorch CUDA memory cleanly."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        pass


def reset_peak_vram(device: int = 0) -> None:
    """Reset PyTorch's peak memory tracker."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
    except ImportError:
        pass


def get_peak_vram_mb(device: int = 0) -> Dict[str, float]:
    """Return peak CUDA allocated and reserved memory in MiB."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
            mib = 1024.0 * 1024.0
            return {
                "allocated_mb": torch.cuda.max_memory_allocated(device) / mib,
                "reserved_mb": torch.cuda.max_memory_reserved(device) / mib,
            }
    except ImportError:
        pass
    return {"allocated_mb": 0.0, "reserved_mb": 0.0}


def get_peak_vram_gb(device: int = 0) -> float:
    """Return peak CUDA memory allocated by PyTorch in GiB."""
    return get_peak_vram_mb(device)["allocated_mb"] / 1024.0


def assert_vram_budget(
    max_allocated_mb: float = 4500.0,
    max_reserved_mb: float = 4600.0,
    device: int = 0,
) -> Dict[str, float]:
    """Verify PyTorch peak allocated & reserved VRAM stayed within Protocol Sec 4.5."""
    stats = get_peak_vram_mb(device)
    if stats["allocated_mb"] > max_allocated_mb:
        raise RuntimeError(
            f"Peak allocated VRAM {stats['allocated_mb']:.1f} MiB exceeded limit {max_allocated_mb:.1f} MiB"
        )
    if stats["reserved_mb"] > max_reserved_mb:
        raise RuntimeError(
            f"Peak reserved VRAM {stats['reserved_mb']:.1f} MiB exceeded limit {max_reserved_mb:.1f} MiB"
        )
    return stats


class GPULock:
    """Cross-process exclusive file lock for GPU serialization.

    Usage:
        with GPULock(owner="bench-eng", timeout_s=600):
            train(...)
    """

    def __init__(
        self,
        lock_path: Optional[os.PathLike | str] = None,
        owner: str = "unknown",
        timeout_s: float = 1800.0,
        poll_interval_s: float = 0.25,
        max_vram_gb: Optional[float] = DEFAULT_MAX_VRAM_GB,
        enforce_process_fraction: bool = False,
    ) -> None:
        self.lock_path = Path(lock_path) if lock_path else DEFAULT_LOCK_PATH
        self.info_path = self.lock_path.with_suffix(self.lock_path.suffix + ".info")
        self.owner = owner
        self.timeout_s = float(timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.max_vram_gb = max_vram_gb
        self.enforce_process_fraction = enforce_process_fraction
        self._fh = None
        self._acquired = False

    def _try_lock_handle(self, fh) -> bool:
        if os.name == "nt":
            import msvcrt
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                return False
        else:
            import fcntl
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False

    def _unlock_handle(self, fh) -> None:
        if os.name == "nt":
            import msvcrt
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass

    def _write_info(self) -> None:
        payload = {
            "pid": os.getpid(),
            "owner": self.owner,
            "host": socket.gethostname(),
            "acquired_at": time.time(),
            "acquired_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        try:
            self.info_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _clear_info(self) -> None:
        try:
            if self.info_path.exists():
                self.info_path.unlink()
        except OSError:
            pass

    def holder_info(self) -> Optional[Dict]:
        try:
            if self.info_path.exists():
                return json.loads(self.info_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return None

    def acquire(self) -> "GPULock":
        if os.environ.get("LRT_NO_GPU_LOCK") == "1":
            # Opt-in multi-process GPU sharing for high-VRAM cloud GPUs (e.g., 80GB Colab A100).
            # Default (unset / "0") preserves strict cross-process file serialization.
            self._acquired = False
            return self
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure at least 1 byte exists for msvcrt byte-range locking
        if not self.lock_path.exists():
            try:
                with open(self.lock_path, "wb") as f:
                    f.write(b"\0")
            except OSError:
                pass

        deadline = time.monotonic() + self.timeout_s
        while True:
            fh = open(self.lock_path, "r+b")
            # Guarantee size >= 1 byte
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\0")
                fh.flush()
            if self._try_lock_handle(fh):
                self._fh = fh
                self._acquired = True
                self._write_info()
                clear_cuda_cache()
                reset_peak_vram()
                if self.enforce_process_fraction and self.max_vram_gb is not None:
                    self._set_cuda_fraction(self.max_vram_gb)
                return self
            fh.close()
            if time.monotonic() >= deadline:
                holder = self.holder_info()
                raise TimeoutError(
                    f"Timed out after {self.timeout_s:.1f}s waiting for GPU lock "
                    f"at {self.lock_path}. Current holder: {holder}"
                )
            time.sleep(self.poll_interval_s)

    @staticmethod
    def _set_cuda_fraction(max_vram_gb: float) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                _, total_b = torch.cuda.mem_get_info(0)
                frac = min(0.95, max(0.05, (max_vram_gb * (1024.0 ** 3)) / total_b))
                torch.cuda.set_per_process_memory_fraction(frac, 0)
        except Exception:
            pass

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            clear_cuda_cache()
            self._clear_info()
            if self._fh is not None:
                self._unlock_handle(self._fh)
                self._fh.close()
        finally:
            self._fh = None
            self._acquired = False

    def __enter__(self) -> "GPULock":
        return self.acquire()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


@contextmanager
def gpu_lock(
    owner: str = "worker",
    timeout_s: float = 1800.0,
    max_vram_gb: Optional[float] = DEFAULT_MAX_VRAM_GB,
    lock_path: Optional[os.PathLike | str] = None,
) -> Iterator[GPULock]:
    """Convenience context manager around GPULock."""
    lock = GPULock(
        lock_path=lock_path,
        owner=owner,
        timeout_s=timeout_s,
        max_vram_gb=max_vram_gb,
    )
    with lock:
        yield lock
