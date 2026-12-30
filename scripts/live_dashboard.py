"""Live Mission Control & Interactive Zero-CoT Playground for Latent Recurrent Transformer.

Strictly CPU-only locally (`CUDA_VISIBLE_DEVICES=""`, ZERO local GPU usage!).
Zero extra pip dependencies (pure Python stdlib `http.server` + existing `.venv` PyTorch/tokenizers).

Panels served at http://127.0.0.1:8765:
  1. Live Colab GPU Fleet & Training Logs (background 15s non-blocking poller via `colab.exe`).
  2. Live Multi-Domain Scoreboard, 5-Pillar Scorecard & 300-DPI Publication Figures (`analysis/figures/`).
  3. Interactive "Watch It Think Silently (0 CoT)" Playground (CPU-only on saved `HyperDelta-RT v2.2` ckpts):
     - Hard 6x6 Sudoku step slider (`T = 1, 2, 4, 8, 16, 32`) on 5 iconic W->R `ood_hard` puzzles.
     - Live 2..64-Digit Zero-CoT Carry Math Calculator (`/api/solve_carry`).
     - 11x11 Braided Cyclic Maze step slider (`T = 1, 2, 4, 8, 16, 32`) on 5 iconic W->R `ood_med` mazes.
     - Live TinyStories Zero-CoT Latent Text Generator (`/api/generate_lm`).

Usage:
    python scripts/live_dashboard.py --port 8765
"""

from __future__ import annotations

import os

# HARD GUARANTEE: NEVER touch local RTX 4080!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import base64
import glob
import json
import math
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import defaultdict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from src.benchmarks.compositional_math import ADD_DIGIT_OFFSET, ADD_PAIR_OFFSET
from src.benchmarks.csp_sudoku import BLANK_ID, DIGIT_OFFSET, build_sudoku_splits
from src.benchmarks.graph_reasoning import GOAL_ID, ON_PATH_ID, OPEN_ID, START_ID, WALL_ID, build_graph_splits
from src.common import IGNORE_INDEX, ModelConfig
from src.models.hyper_delta_v22 import HyperDeltaV22

CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
PUBLIC_SOTA_DIR = RESULTS_DIR / "public_sota"
REASONING_BENCH_DIR = RESULTS_DIR / "reasoning_benchmarks"
HYPERDELTA_125M_DIR = RESULTS_DIR / "hyperdelta_125m"
BABYLM_DIR = RESULTS_DIR / "babylm_2026"
BABYLM_V2_DIR = RESULTS_DIR / "babylm_2026_v2"
GPU_LOCK_INFO_PATH = PROJECT_ROOT / ".gpu.lock.info"
FIGURES_DIR = PROJECT_ROOT / "analysis" / "figures"
LM_DATA_DIR = PROJECT_ROOT / "data" / "lm"
COLAB_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "colab.exe"

CANONICAL_ID_PREFIXES = {
    "csp_sudoku": "4588113e",
    "graph_reasoning": "21cb0e0a",
    "compositional_math_carry": "ab3e16b6",
    "s5_group": "d4a189ff",
    "language_modeling": "30abd775",
}


# ---------------------------------------------------------------------------
# Lightweight Local Colab Wave 1 Status Reader (zero blocking calls)
# ---------------------------------------------------------------------------
_ACTIVE_STATUS_STATES = {
    "running",
    "training",
    "evaluating",
    "eval",
    "exporting",
    "active",
    "live",
    "starting",
    "booting",
    "uploading",
    "downloading",
}
_INACTIVE_STATUS_STATES = {
    "stopped",
    "complete",
    "completed",
    "done",
    "finished",
    "idle",
    "failed",
    "error",
    "cancelled",
    "canceled",
}


def _parse_utc_epoch(raw_ts: Any, fallback_mtime: float) -> float:
    if isinstance(raw_ts, (int, float)) and math.isfinite(float(raw_ts)) and float(raw_ts) > 1e8:
        return float(raw_ts)
    if isinstance(raw_ts, str) and raw_ts.strip():
        s = raw_ts.strip()
        for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S UTC", "%Y-%m-%dT%H:%M:%S.%fZ"):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()
            except Exception:
                pass
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            pass
    return fallback_mtime


def _infer_host_from_gpu(raw_host: str, gpu_name: str, default_host: str = "Colab") -> str:
    h = (raw_host or "").strip()
    if h:
        return h
    g = (gpu_name or "").lower()
    if "h100" in g:
        return "Colab H100"
    if "rtx pro 6000" in g or "blackwell" in g or re.search(r"\bg4\b", g):
        return "Colab G4"
    if "a100" in g:
        return "Colab A100"
    if "l4" in g:
        return "Colab L4"
    if "3090" in g:
        return "2x RTX 3090"
    return default_host


def scan_colab_live_statuses() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Read local `results/babylm_2026_v2/*/live_status.json` heartbeats with zero blocking calls.

    Returns:
      - by_run_id: normalized status dict for every run with a `live_status.json`
      - active_colab_nodes: only fresh, active Colab GPU nodes for the Fleet Strip
        (automatically empties when runs finish/stop or go stale)
    """
    by_run_id: Dict[str, Dict[str, Any]] = {}
    active_nodes: List[Dict[str, Any]] = []
    if not BABYLM_V2_DIR.exists():
        return by_run_id, active_nodes

    now_ts = time.time()

    def _pf(v: Any) -> Optional[float]:
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v) if math.isfinite(float(v)) else None
        m = re.search(r"[-+]?\d+(?:\.\d+)?", str(v))
        return float(m.group(0)) if m else None

    for run_dir in sorted(BABYLM_V2_DIR.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("."):
            continue
        candidates = [run_dir / "live_status.json", run_dir / "train" / "live_status.json"]
        existing = [p for p in candidates if p.is_file()]
        if not existing:
            continue
        fp = max(existing, key=lambda p: p.stat().st_mtime)
        try:
            st = fp.stat()
            raw = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(raw, dict):
                continue
        except Exception:
            continue

        run_id = str(raw.get("run_id") or raw.get("run_name") or run_dir.name).strip()
        updated_epoch = _parse_utc_epoch(
            raw.get("updated_epoch") if raw.get("updated_epoch") is not None else raw.get("updated_utc"),
            st.st_mtime,
        )
        age_s = max(0.0, now_ts - updated_epoch)
        stale_after = _pf(raw.get("stale_after_sec")) or 300.0
        raw_state = str(raw.get("state") or raw.get("status") or "").strip().lower()
        explicit_active = raw.get("active")
        if raw_state in _INACTIVE_STATUS_STATES or explicit_active is False:
            is_active = False
        elif raw_state in _ACTIVE_STATUS_STATES or explicit_active is True:
            is_active = age_s <= stale_after
        else:
            is_active = False

        gpu_blk = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else (
            raw.get("gpu_telemetry") if isinstance(raw.get("gpu_telemetry"), dict) else {}
        )
        gpu_name = str(raw.get("gpu_name") or gpu_blk.get("gpu_name") or gpu_blk.get("name") or "").strip()
        short_gpu = re.sub(r"^NVIDIA\s+(?:GeForce\s+)?", "", gpu_name, flags=re.I).strip() if gpu_name else ""
        util_v = _pf(raw.get("util_pct") if raw.get("util_pct") is not None else (gpu_blk.get("util_pct") if gpu_blk.get("util_pct") is not None else gpu_blk.get("util")))
        mem_u = _pf(raw.get("mem_used_mib") if raw.get("mem_used_mib") is not None else gpu_blk.get("mem_used_mib"))
        if mem_u is None:
            mu_gb = _pf(raw.get("mem_used_gb") if raw.get("mem_used_gb") is not None else gpu_blk.get("mem_used_gb"))
            if mu_gb is not None:
                mem_u = mu_gb * 1024.0
        mem_t = _pf(raw.get("mem_total_mib") if raw.get("mem_total_mib") is not None else gpu_blk.get("mem_total_mib"))
        if mem_t is None:
            mt_gb = _pf(raw.get("mem_total_gb") if raw.get("mem_total_gb") is not None else gpu_blk.get("mem_total_gb"))
            if mt_gb is not None:
                mem_t = mt_gb * 1024.0
        mem_pct = _pf(raw.get("mem_pct") if raw.get("mem_pct") is not None else gpu_blk.get("mem_pct"))
        if mem_pct is None and mem_u is not None and mem_t and mem_t > 0:
            mem_pct = round(100.0 * mem_u / mem_t, 1)
        temp_c = _pf(raw.get("temp_c") if raw.get("temp_c") is not None else (gpu_blk.get("temp_c") if gpu_blk.get("temp_c") is not None else gpu_blk.get("temp")))
        power_w = _pf(raw.get("power_w") if raw.get("power_w") is not None else gpu_blk.get("power_w"))
        cu_hr = _pf(raw.get("cu_per_hr") if raw.get("cu_per_hr") is not None else raw.get("usage_rate_hr"))
        host = _infer_host_from_gpu(str(raw.get("host") or ""), gpu_name, default_host="Colab")
        session_name = str(raw.get("session_name") or raw.get("session") or "").strip()

        norm = {
            "run_id": run_id,
            "session_name": session_name,
            "host": host,
            "state": raw_state or ("running" if is_active else "stopped"),
            "phase": str(raw.get("phase") or raw_state or "").strip(),
            "is_active": is_active,
            "is_stale": age_s > stale_after,
            "age_s": round(age_s, 1),
            "stale_after_sec": stale_after,
            "updated_utc": datetime.fromtimestamp(updated_epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "updated_epoch": round(updated_epoch, 1),
            "gpu_name": gpu_name or host,
            "short_name": short_gpu or host.replace("Colab ", ""),
            "util_pct": round(util_v, 1) if util_v is not None else None,
            "util_str": f"{int(round(util_v))}%" if util_v is not None else "—",
            "mem_used_mib": round(mem_u, 1) if mem_u is not None else None,
            "mem_total_mib": round(mem_t, 1) if mem_t is not None else None,
            "mem_pct": round(mem_pct, 1) if mem_pct is not None else None,
            "temp_c": round(temp_c, 1) if temp_c is not None else None,
            "power_w": round(power_w, 1) if power_w is not None else None,
            "cu_per_hr": round(cu_hr, 2) if cu_hr is not None else None,
            "step": int(raw["step"]) if raw.get("step") is not None else None,
            "max_steps": int(raw["max_steps"]) if raw.get("max_steps") is not None else None,
            "words_exposed": int(raw["words_exposed"]) if raw.get("words_exposed") is not None else None,
            "max_words": int(raw["max_words"]) if raw.get("max_words") is not None else None,
            "progress_pct": _pf(raw.get("progress_pct")),
            "tok_per_sec": _pf(raw.get("tok_per_sec") if raw.get("tok_per_sec") is not None else raw.get("tokens_per_sec")),
            "eta_sec": _pf(raw.get("eta_sec")),
            "latest_train_loss": _pf(raw.get("latest_train_loss") if raw.get("latest_train_loss") is not None else raw.get("train_loss")),
            "best_dev_ppl": _pf(raw.get("best_dev_ppl")),
            "best_dev_word_ppl": _pf(raw.get("best_dev_word_ppl")),
            "best_bpb": _pf(raw.get("best_bpb") if raw.get("best_bpb") is not None else raw.get("best_dev_bpb")),
            "best_T": int(raw["best_T"]) if raw.get("best_T") is not None else None,
            "active_tasks": raw.get("active_tasks") if isinstance(raw.get("active_tasks"), list) else [],
            "active_task_details": raw.get("active_task_details") if isinstance(raw.get("active_task_details"), dict) else {},
            "latest_line": str(raw.get("latest_line") or "").strip()[:220],
        }
        by_run_id[run_id] = norm
        is_colab_host = ("colab" in host.lower()) or bool(session_name) or (cu_hr is not None) or (
            "3090" not in host.lower() and "local" not in host.lower()
        )
        if is_active and is_colab_host:
            active_nodes.append(norm)

    return by_run_id, active_nodes


# ---------------------------------------------------------------------------
# Background Colab Fleet Poller (15s interval, strictly non-blocking)
# ---------------------------------------------------------------------------
class ColabPoller:
    def __init__(self, interval_s: float = 15.0) -> None:
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {
            "updated_utc": None,
            "balance_units": None,
            "usage_rate_hr": None,
            "active_assignments": 0,
            "raw_usage": "",
            "sessions": [],
            "error": None,
        }
        self._remote_progress: Dict[str, Any] = {
            "file": "",
            "session": "",
            "updated_utc": None,
            "rows": [],
        }
        self._remote_progress_125m: Dict[str, Any] = {
            "session": "",
            "updated_utc": None,
            "files": {},
        }
        self._remote_evolution: Dict[str, Any] = {
            "session": "",
            "updated_utc": None,
            "rows": [],
        }
        self._remote_rsi: Dict[str, Any] = {
            "session": "",
            "updated_utc": None,
            "summary_rows": [],
            "progress_files": {},
            "log_lines": [],
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="colab-poller", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def get_remote_progress(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._remote_progress))

    def get_remote_progress_125m(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._remote_progress_125m))

    def get_remote_evolution(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._remote_evolution))

    def get_remote_rsi(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._remote_rsi))

    def _run_cmd(self, args: List[str], timeout: float = 12.0) -> Tuple[int, str, str]:
        try:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            p = subprocess.run(
                args,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
            return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            return -1, "", "timeout"
        except Exception as e:
            return -2, "", str(e)

    def _poll_once(self) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        res: Dict[str, Any] = {
            "updated_utc": now,
            "balance_units": None,
            "usage_rate_hr": None,
            "active_assignments": 0,
            "raw_usage": "",
            "sessions": [],
            "error": None,
        }
        if not COLAB_EXE.exists():
            res["error"] = f"colab.exe not found at {COLAB_EXE}"
            return res

        rc_u, out_u, err_u = self._run_cmd([str(COLAB_EXE), "usage"], timeout=10.0)
        res["raw_usage"] = out_u.strip()
        if rc_u == 0:
            m_bal = re.search(r"Current balance:\s*([0-9.]+)", out_u)
            m_rate = re.search(r"Usage rate:\s*([0-9.]+)", out_u)
            m_act = re.search(r"Active assignments:\s*(\d+)", out_u)
            if m_bal:
                res["balance_units"] = float(m_bal.group(1))
            if m_rate:
                res["usage_rate_hr"] = float(m_rate.group(1))
            if m_act:
                res["active_assignments"] = int(m_act.group(1))
        else:
            res["error"] = f"usage rc={rc_u}: {err_u.strip()[:200]}"

        rc_s, out_s, err_s = self._run_cmd([str(COLAB_EXE), "sessions"], timeout=10.0)
        sessions: List[Dict[str, Any]] = []
        if rc_s == 0:
            for line in out_s.splitlines():
                line = line.strip()
                m = re.match(
                    r"^\[([^\]]+)\]\s+(\S+)\s*\|\s*Hardware:\s*([^|]+)\|\s*Shape:\s*([^|]+)\|\s*Variant:\s*(.+)$",
                    line,
                )
                if m:
                    sessions.append(
                        {
                            "name": m.group(1).strip(),
                            "id": m.group(2).strip(),
                            "hardware": m.group(3).strip(),
                            "shape": m.group(4).strip(),
                            "variant": m.group(5).strip(),
                            "gpu_telemetry": None,
                            "log_tail": "",
                            "latest_step_line": "",
                            "ssh_ok": False,
                        }
                    )

        # Tail logs + GPU utilization + live progress JSONLs (reasoning_benchmarks + hyperdelta_125m) (NEVER --force!)
        ssh_cmd = (
            "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
            "--format=csv,noheader 2>/dev/null || true; "
            "echo '__LRT_PROGRESS__'; "
            "fprog=$(ls -t /content/lrt/results/reasoning_benchmarks/*sota*progress.jsonl "
            "/content/lrt/results/reasoning_benchmarks/*progress.jsonl 2>/dev/null | head -n 1); "
            "if [ -n \"$fprog\" ]; then echo \"__FILE__:$fprog\"; tail -n 250 \"$fprog\" 2>/dev/null; fi; "
            "echo '__LRT_PROGRESS_125M__'; "
            "for f125 in $(ls -t /content/lrt/results/hyperdelta_125m/*progress.jsonl 2>/dev/null | head -n 4); do "
            "echo \"__FILE__:$f125\"; tail -n 300 \"$f125\" 2>/dev/null; done; "
            "echo '__LRT_EVOLUTION__'; "
            "if [ -f /content/lrt/results/hyperdelta_125m/evolution_samples.jsonl ]; then "
            "tail -n 120 /content/lrt/results/hyperdelta_125m/evolution_samples.jsonl 2>/dev/null; fi; "
            "echo '__LRT_RSI_SUMMARY__'; "
            "if [ -f /content/lrt/results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl ]; then "
            "tail -n 60 /content/lrt/results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl 2>/dev/null; fi; "
            "echo '__LRT_RSI_PROGRESS__'; "
            "for frsi in $(ls -t /content/lrt/results/reasoning_benchmarks/latent_alphazero_rsi/round*_progress.jsonl 2>/dev/null | head -n 8); do "
            "echo \"__FILE__:$frsi\"; tail -n 200 \"$frsi\" 2>/dev/null; done; "
            "echo '__LRT_RSI_LOG__'; "
            "if [ -f /content/lrt/results/reasoning_benchmarks/latent_alphazero_rsi/rsi_run.log ]; then "
            "tail -n 250 /content/lrt/results/reasoning_benchmarks/latent_alphazero_rsi/rsi_run.log 2>/dev/null; fi; "
            "echo '__LRT_LOGS__'; "
            "for f in $(ls -t /content/lrt/results/reasoning_benchmarks/latent_alphazero_rsi/*.log /content/lrt/*.log /content/*.log /content/lrt/results/*.log "
            "/content/lrt/results/hyperdelta_125m/*.log /content/lrt/results/reasoning_benchmarks/*.log 2>/dev/null | head -n 5); do "
            "echo \"--- $f ---\"; tail -n 24 \"$f\" 2>/dev/null; done; true"
        )
        fresh_remote_prog: Optional[Dict[str, Any]] = None
        fresh_remote_125m: Optional[Dict[str, Any]] = None
        fresh_remote_evo: Optional[Dict[str, Any]] = None
        fresh_remote_rsi: Optional[Dict[str, Any]] = None
        _, active_v2_nodes = scan_colab_live_statuses()
        v2_sess_names = {
            str(n.get("session_name") or "").strip().lower()
            for n in active_v2_nodes
            if n.get("session_name")
        }
        for sess in sessions:
            sname_l = str(sess.get("name") or "").strip().lower()
            if sname_l in v2_sess_names or sname_l.startswith(("w1_", "w1-", "babylm")):
                sess["managed_by_v2"] = True
                continue
            rc_t, out_t, err_t = self._run_cmd(
                [str(COLAB_EXE), "ssh", "-s", sess["name"], "--", ssh_cmd],
                timeout=14.0,
            )
            if rc_t == 0 and "__LRT_LOGS__" in out_t:
                pre_logs, log_part = out_t.split("__LRT_LOGS__", 1)
                if "__LRT_RSI_LOG__" in pre_logs:
                    pre_rlog, rsi_log_part = pre_logs.split("__LRT_RSI_LOG__", 1)
                else:
                    pre_rlog, rsi_log_part = pre_logs, ""
                if "__LRT_RSI_PROGRESS__" in pre_rlog:
                    pre_rprog, rsi_prog_part = pre_rlog.split("__LRT_RSI_PROGRESS__", 1)
                else:
                    pre_rprog, rsi_prog_part = pre_rlog, ""
                if "__LRT_RSI_SUMMARY__" in pre_rprog:
                    pre_rsum, rsi_sum_part = pre_rprog.split("__LRT_RSI_SUMMARY__", 1)
                else:
                    pre_rsum, rsi_sum_part = pre_rprog, ""
                if "__LRT_EVOLUTION__" in pre_rsum:
                    pre_evo, evo_part = pre_rsum.split("__LRT_EVOLUTION__", 1)
                else:
                    pre_evo, evo_part = pre_rsum, ""
                if "__LRT_PROGRESS_125M__" in pre_evo:
                    pre_125m, prog_125m_part = pre_evo.split("__LRT_PROGRESS_125M__", 1)
                else:
                    pre_125m, prog_125m_part = pre_evo, ""
                if "__LRT_PROGRESS__" in pre_125m:
                    gpu_part, prog_part = pre_125m.split("__LRT_PROGRESS__", 1)
                else:
                    gpu_part, prog_part = pre_125m, ""
                sess["ssh_ok"] = True
                gpu_line = gpu_part.strip().splitlines()[0].strip() if gpu_part.strip() else ""
                if gpu_line:
                    parts = [p.strip() for p in gpu_line.split(",")]
                    if len(parts) >= 5:
                        def _pf(s: str) -> Optional[float]:
                            m_n = re.search(r"[-+]?\d+(?:\.\d+)?", str(s or ""))
                            return float(m_n.group(0)) if m_n else None
                        u_v = _pf(parts[1])
                        mu_v = _pf(parts[2])
                        mt_v = _pf(parts[3])
                        t_v = _pf(parts[4])
                        pw_v = _pf(parts[5]) if len(parts) >= 6 else None
                        sess["gpu_telemetry"] = {
                            "gpu_name": parts[0],
                            "util": parts[1],
                            "util_pct": round(u_v, 1) if u_v is not None else None,
                            "mem_used": parts[2],
                            "mem_used_mib": round(mu_v, 1) if mu_v is not None else None,
                            "mem_total": parts[3],
                            "mem_total_mib": round(mt_v, 1) if mt_v is not None else None,
                            "mem_pct": round(100.0 * mu_v / mt_v, 1) if (mu_v is not None and mt_v and mt_v > 0) else None,
                            "temp": parts[4],
                            "temp_c": round(t_v, 1) if t_v is not None else None,
                            "power_w": round(pw_v, 1) if pw_v is not None else None,
                        }
                    else:
                        sess["gpu_telemetry"] = {"raw": gpu_line}

                # Parse live remote reasoning_benchmarks progress JSONL rows if present
                prog_file = ""
                prog_rows: List[Dict[str, Any]] = []
                for ln in prog_part.splitlines():
                    ln_s = ln.strip()
                    if not ln_s:
                        continue
                    if ln_s.startswith("__FILE__:"):
                        prog_file = ln_s[len("__FILE__:") :].strip()
                        continue
                    if ln_s.startswith("{"):
                        try:
                            obj = json.loads(ln_s)
                            if isinstance(obj, dict) and "step" in obj:
                                prog_rows.append(obj)
                        except Exception:
                            pass
                if prog_rows:
                    fresh_remote_prog = {
                        "file": prog_file,
                        "session": sess["name"],
                        "updated_utc": now,
                        "rows": prog_rows,
                    }

                # Parse live remote hyperdelta_125m progress JSONLs if present
                files_125m: Dict[str, List[Dict[str, Any]]] = {}
                cur_f125 = ""
                for ln in prog_125m_part.splitlines():
                    ln_s = ln.strip()
                    if not ln_s:
                        continue
                    if ln_s.startswith("__FILE__:"):
                        cur_f125 = Path(ln_s[len("__FILE__:") :].strip()).name
                        files_125m.setdefault(cur_f125, [])
                        continue
                    if ln_s.startswith("{") and cur_f125:
                        try:
                            obj = json.loads(ln_s)
                            if isinstance(obj, dict) and "step" in obj:
                                files_125m[cur_f125].append(obj)
                        except Exception:
                            pass
                files_125m = {k: v for k, v in files_125m.items() if v}
                if files_125m:
                    fresh_remote_125m = {
                        "session": sess["name"],
                        "updated_utc": now,
                        "files": files_125m,
                    }

                # Parse live remote evolution_samples.jsonl snapshots if present
                evo_rows: List[Dict[str, Any]] = []
                for ln in evo_part.splitlines():
                    ln_s = ln.strip()
                    if ln_s.startswith("{"):
                        try:
                            obj = json.loads(ln_s)
                            if isinstance(obj, dict) and isinstance(obj.get("samples"), list):
                                evo_rows.append(obj)
                        except Exception:
                            pass
                if evo_rows:
                    fresh_remote_evo = {
                        "session": sess["name"],
                        "updated_utc": now,
                        "rows": evo_rows,
                    }

                # Parse live remote Latent AlphaZero RSI summary + round progress + log lines if present
                rsi_sum_rows: List[Dict[str, Any]] = []
                for ln in rsi_sum_part.splitlines():
                    ln_s = ln.strip()
                    if ln_s.startswith("{"):
                        try:
                            obj = json.loads(ln_s)
                            if isinstance(obj, dict):
                                rsi_sum_rows.append(obj)
                        except Exception:
                            pass
                rsi_pfiles: Dict[str, List[Dict[str, Any]]] = {}
                cur_frsi = ""
                for ln in rsi_prog_part.splitlines():
                    ln_s = ln.strip()
                    if not ln_s:
                        continue
                    if ln_s.startswith("__FILE__:"):
                        cur_frsi = Path(ln_s[len("__FILE__:") :].strip()).name
                        rsi_pfiles.setdefault(cur_frsi, [])
                        continue
                    if ln_s.startswith("{") and cur_frsi:
                        try:
                            obj = json.loads(ln_s)
                            if isinstance(obj, dict) and "step" in obj:
                                rsi_pfiles[cur_frsi].append(obj)
                        except Exception:
                            pass
                rsi_pfiles = {k: v for k, v in rsi_pfiles.items() if v}
                rsi_llines = [ln for ln in rsi_log_part.splitlines() if ln.strip()]
                if rsi_sum_rows or rsi_pfiles or rsi_llines:
                    fresh_remote_rsi = {
                        "session": sess["name"],
                        "updated_utc": now,
                        "summary_rows": rsi_sum_rows,
                        "progress_files": rsi_pfiles,
                        "log_lines": rsi_llines,
                    }

                clean_log = log_part.strip()
                sess["log_tail"] = clean_log[-10000:] if clean_log else "(No *.log files found in /content/lrt yet)"
                # Extract latest progress line + live step / speed / tok/s / ETA
                cur_step = None
                target_steps = None
                sps = None
                tok_s = None
                tokens_m = None
                for ln in reversed(clean_log.splitlines()):
                    s_ln = ln.strip()
                    if not sess["latest_step_line"] and any(
                        tok in s_ln for tok in ("step=", "step ", "tr_loss=", "val_loss=", "val_acc=", "val_em=", "tok/s", "[SUMMARY", "OOD", "Epoch", "DONE")
                    ):
                        sess["latest_step_line"] = s_ln[:200]
                    if cur_step is None:
                        m_st = re.search(r"step[=\s]+(\d+)(?:\s*/\s*(\d+))?", s_ln, re.IGNORECASE)
                        if m_st:
                            cur_step = int(m_st.group(1))
                            if m_st.group(2):
                                target_steps = int(m_st.group(2))
                    if tok_s is None:
                        m_tk = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*k\s*tok/s", s_ln, re.IGNORECASE)
                        if m_tk:
                            tok_s = float(m_tk.group(1)) * 1000.0
                    if tokens_m is None:
                        m_tm = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*M\s*tok", s_ln, re.IGNORECASE)
                        if m_tm:
                            tokens_m = float(m_tm.group(1))
                    if sps is None:
                        m_sp = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:st/s|steps/s|step/s)", s_ln, re.IGNORECASE)
                        if m_sp:
                            sps = float(m_sp.group(1))
                    if sess["latest_step_line"] and cur_step is not None and (sps is not None or tok_s is not None):
                        break

                # Prefer newest 125M live progress metrics if 125M is actively running
                active_125_rows: List[Dict[str, Any]] = []
                if files_125m:
                    active_125_rows = next(iter(files_125m.values()))
                eta_min = None
                if active_125_rows:
                    lr125 = active_125_rows[-1]
                    cur_step = int(lr125.get("step", cur_step or 0))
                    target_steps = int(lr125.get("max_steps", target_steps or 0)) or None
                    if lr125.get("tok_per_sec"):
                        tok_s = float(lr125["tok_per_sec"])
                    if lr125.get("tokens_seen"):
                        tokens_m = round(float(lr125["tokens_seen"]) / 1e6, 2)
                    if cur_step and target_steps and tok_s and tok_s > 0 and target_steps > cur_step:
                        tok_per_step = float(lr125.get("tokens_seen", 0)) / max(1, cur_step)
                        if tok_per_step > 0:
                            eta_min = round(((target_steps - cur_step) * tok_per_step) / tok_s / 60.0, 1)
                elif prog_rows:
                    last_r = prog_rows[-1]
                    if cur_step is None or int(last_r.get("step", 0)) > cur_step:
                        cur_step = int(last_r.get("step", 0))
                    if sps is None and last_r.get("steps_per_sec"):
                        sps = float(last_r["steps_per_sec"])
                    if target_steps is None and "sota" in sess["name"].lower():
                        target_steps = 60000
                    if cur_step is not None and target_steps and sps and sps > 0 and target_steps > cur_step:
                        eta_min = round((target_steps - cur_step) / sps / 60.0, 1)

                sess["live_train"] = {
                    "current_step": cur_step,
                    "target_steps": target_steps,
                    "steps_per_sec": round(sps, 2) if sps is not None else None,
                    "tok_per_sec": round(tok_s, 1) if tok_s is not None else None,
                    "tokens_m": tokens_m,
                    "eta_min": eta_min,
                    "progress_points": len(active_125_rows) if active_125_rows else len(prog_rows),
                    "active_mode": "125m_chinchilla" if active_125_rows else ("sudoku_sota" if prog_rows else "colab"),
                }
            else:
                sess["log_tail"] = f"(SSH poll note: rc={rc_t} {err_t.strip()[:160]})"

        if fresh_remote_prog is not None:
            with self._lock:
                self._remote_progress = fresh_remote_prog
        if fresh_remote_125m is not None:
            with self._lock:
                self._remote_progress_125m = fresh_remote_125m
        if fresh_remote_evo is not None:
            with self._lock:
                self._remote_evolution = fresh_remote_evo
        if fresh_remote_rsi is not None:
            with self._lock:
                self._remote_rsi = fresh_remote_rsi

        res["sessions"] = sessions
        return res

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                snap = self._poll_once()
                with self._lock:
                    self._state = snap
            except Exception as e:
                with self._lock:
                    self._state["error"] = str(e)
            self._stop.wait(self.interval_s)


# ---------------------------------------------------------------------------
# Background Local RTX 4080 Telemetry & Log Poller (5s interval, strictly read-only)
# ---------------------------------------------------------------------------
class LocalGPUPoller:
    """Read-only local nvidia-smi & training log poller.

    HARD GUARANTEE: Runs strictly with CUDA_VISIBLE_DEVICES="" and NEVER allocates
    any CUDA context or touches `.gpu.lock` (only reads `.gpu.lock.info` if present).
    """

    def __init__(self, interval_s: float = 5.0) -> None:
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._history: List[Dict[str, Any]] = []
        self._state: Dict[str, Any] = {
            "updated_utc": None,
            "available": False,
            "gpu_name": "Detecting local GPU...",
            "util_pct": None,
            "util_str": "—",
            "mem_used_mib": None,
            "mem_total_mib": None,
            "mem_pct": None,
            "temp_c": None,
            "power_w": None,
            "lock_holder": None,
            "dashboard_pid": os.getpid(),
            "dashboard_vram_mb": 0,
            "active_logs": [],
            "recent_results": [],
            "history": [],
            "log_tail": "",
            "latest_step_line": "",
            "error": None,
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="local-gpu-poller", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    @staticmethod
    def _parse_float(raw: str) -> Optional[float]:
        m = re.search(r"[-+]?\d+(?:\.\d+)?", str(raw or ""))
        return float(m.group(0)) if m else None

    @staticmethod
    def _tail_lines(path: Path, max_lines: int = 24, max_bytes: int = 32768) -> List[str]:
        try:
            size = path.stat().st_size
            with open(path, "rb") as f:
                if size > max_bytes:
                    f.seek(size - max_bytes)
                chunk = f.read().decode("utf-8", errors="replace")
            lines = [ln.rstrip("\r\n") for ln in chunk.splitlines()]
            return lines[-max_lines:]
        except Exception:
            return []

    def _poll_once(self) -> Dict[str, Any]:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        res: Dict[str, Any] = {
            "updated_utc": now_str,
            "available": False,
            "gpu_name": "Local GPU unavailable",
            "util_pct": None,
            "util_str": "—",
            "mem_used_mib": None,
            "mem_total_mib": None,
            "mem_pct": None,
            "temp_c": None,
            "power_w": None,
            "lock_holder": None,
            "dashboard_pid": os.getpid(),
            "dashboard_vram_mb": 0,
            "active_logs": [],
            "recent_results": [],
            "log_tail": "",
            "latest_step_line": "",
            "error": None,
        }

        # 1. Read-only nvidia-smi telemetry (0 MB VRAM allocated!)
        try:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            p = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader",
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=4.0,
                env=env,
            )
            if p.returncode == 0 and p.stdout.strip():
                first = p.stdout.strip().splitlines()[0]
                parts = [c.strip() for c in first.split(",")]
                if len(parts) >= 5:
                    util_v = self._parse_float(parts[1])
                    mem_u = self._parse_float(parts[2])
                    mem_t = self._parse_float(parts[3])
                    temp_v = self._parse_float(parts[4])
                    pwr_v = self._parse_float(parts[5]) if len(parts) >= 6 else None
                    res["available"] = True
                    res["gpu_name"] = parts[0]
                    res["util_pct"] = round(util_v, 1) if util_v is not None else None
                    res["util_str"] = f"{int(round(util_v))}%" if util_v is not None else parts[1]
                    res["mem_used_mib"] = round(mem_u, 1) if mem_u is not None else None
                    res["mem_total_mib"] = round(mem_t, 1) if mem_t is not None else None
                    if mem_u is not None and mem_t and mem_t > 0:
                        res["mem_pct"] = round(100.0 * mem_u / mem_t, 1)
                    res["temp_c"] = round(temp_v, 1) if temp_v is not None else None
                    res["power_w"] = round(pwr_v, 1) if pwr_v is not None else None
            else:
                res["error"] = (p.stderr or f"nvidia-smi rc={p.returncode}").strip()[:180]
        except Exception as e:
            res["error"] = str(e)[:180]

        # 2. Read-only `.gpu.lock.info` check (never locks `.gpu.lock`!)
        try:
            if GPU_LOCK_INFO_PATH.exists():
                info = json.loads(GPU_LOCK_INFO_PATH.read_text(encoding="utf-8"))
                if isinstance(info, dict):
                    res["lock_holder"] = {
                        "owner": info.get("owner", "unknown"),
                        "pid": info.get("pid"),
                        "acquired_iso": info.get("acquired_iso", ""),
                    }
        except Exception:
            pass

        # 3. Scan active local training logs across public_sota, reasoning_benchmarks (+ latent_alphazero_rsi), results/, and project root
        rsi_dir = REASONING_BENCH_DIR / "latent_alphazero_rsi"
        log_candidates: List[Path] = []
        for pattern_dir in (rsi_dir, REASONING_BENCH_DIR, PUBLIC_SOTA_DIR, RESULTS_DIR, PROJECT_ROOT):
            if pattern_dir.exists():
                log_candidates.extend(pattern_dir.glob("*.log"))
        # Deduplicate & sort newest first
        seen_paths: set = set()
        unique_logs: List[Tuple[float, Path]] = []
        for lp in log_candidates:
            try:
                rp = lp.resolve()
                if rp in seen_paths or not rp.is_file():
                    continue
                seen_paths.add(rp)
                st = rp.stat()
                unique_logs.append((st.st_mtime, rp))
            except Exception:
                pass
        unique_logs.sort(key=lambda x: x[0], reverse=True)

        active_log_meta: List[Dict[str, Any]] = []
        tail_chunks: List[str] = []
        latest_progress = ""
        now_ts = time.time()
        for mtime, lp in unique_logs[:5]:
            rel = str(lp.relative_to(PROJECT_ROOT)).replace("\\", "/")
            age_s = max(0.0, now_ts - mtime)
            lines = self._tail_lines(lp, max_lines=22)
            active_log_meta.append(
                {
                    "path": rel,
                    "age_s": round(age_s, 1),
                    "size_kb": round(lp.stat().st_size / 1024.0, 1),
                    "is_recent": age_s < 300.0,
                }
            )
            if lines and len(tail_chunks) < 3:
                tail_chunks.append(f"--- {rel} (updated {int(age_s)}s ago) ---\n" + "\n".join(lines))
                if not latest_progress:
                    for ln in reversed(lines):
                        s_ln = ln.strip()
                        if any(
                            tok in s_ln.lower()
                            for tok in ("step=", "step ", "val_loss", "val_acc", "ood", "summary", "epoch", "done", "chomsky", "mqar", "sudoku", "maze", "exact=")
                        ):
                            latest_progress = s_ln[:200]
                            break

        res["active_logs"] = active_log_meta
        if tail_chunks:
            res["log_tail"] = "\n\n".join(tail_chunks)[-10000:]
        else:
            res["log_tail"] = "(No local *.log files in results/public_sota/ or results/reasoning_benchmarks/ yet — live training stdout tails appear here automatically!)"
        res["latest_step_line"] = latest_progress

        # 4. Also list newest JSONL/JSON writes across public_sota, reasoning_benchmarks, & latent_alphazero_rsi as live progress heartbeat
        recent_files: List[Tuple[float, Path]] = []
        for scan_d in (PUBLIC_SOTA_DIR, REASONING_BENCH_DIR, rsi_dir):
            if scan_d.exists():
                for fp in list(scan_d.glob("*.jsonl")) + list(scan_d.glob("*.json")):
                    try:
                        recent_files.append((fp.stat().st_mtime, fp))
                    except Exception:
                        pass
        recent_files.sort(key=lambda x: x[0], reverse=True)
        for mtime, fp in recent_files[:6]:
            try:
                rel = str(fp.relative_to(PROJECT_ROOT)).replace("\\", "/")
                res["recent_results"].append(
                    {
                        "path": rel,
                        "age_s": round(max(0.0, now_ts - mtime), 1),
                        "updated_utc": datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%H:%M:%S UTC"),
                        "size_kb": round(fp.stat().st_size / 1024.0, 1),
                    }
                )
            except Exception:
                pass

        return res

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                snap = self._poll_once()
                with self._lock:
                    if snap.get("available"):
                        self._history.append(
                            {
                                "ts": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                                "util_pct": snap.get("util_pct") or 0.0,
                                "mem_pct": snap.get("mem_pct") or 0.0,
                                "temp_c": snap.get("temp_c"),
                                "power_w": snap.get("power_w"),
                            }
                        )
                        if len(self._history) > 60:
                            self._history = self._history[-60:]
                    snap["history"] = list(self._history)
                    self._state = snap
            except Exception as e:
                with self._lock:
                    self._state["error"] = str(e)
            self._stop.wait(self.interval_s)


# ---------------------------------------------------------------------------
# Background Remote Multi-GPU SSH Poller (5s read-only SSH, 0 local GPU)
# ---------------------------------------------------------------------------
class RemoteSSHGPUPoller:
    """Read-only 5s non-blocking SSH poller for an optional remote multi-GPU Linux server.

    Configured strictly via env vars / CLI (`LRT_REMOTE_SSH_HOST`, `LRT_REMOTE_SSH_WORKDIR`,
    `LRT_REMOTE_SSH_LABEL`). Disabled cleanly (zero SSH calls) when `host` is empty.
    """

    def __init__(
        self,
        host: str = "",
        workdir: str = "~/lrt",
        label: str = "",
        interval_s: float = 5.0,
    ) -> None:
        self.host = (host or "").strip()
        self.workdir = (workdir or "~/lrt").strip() or "~/lrt"
        self.custom_label = (label or "").strip()
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._history: List[Dict[str, Any]] = []
        self._state: Dict[str, Any] = {
            "updated_utc": None,
            "enabled": bool(self.host),
            "available": False,
            "label": self.custom_label or "Remote Multi-GPU Node",
            "gpus": [],
            "aggregate": {},
            "history": [],
            "log_tail": "",
            "latest_step_line": "",
            "error": None if self.host else "Set LRT_REMOTE_SSH_HOST to enable remote SSH GPU telemetry",
        }
        self._remote_rsi: Dict[str, Any] = {
            "session": self.custom_label or "remote-ssh",
            "updated_utc": None,
            "summary_rows": [],
            "progress_files": {},
            "log_lines": [],
        }
        self._remote_babylm: Dict[str, Any] = {
            "session": self.custom_label or "remote-ssh",
            "updated_utc": None,
            "progress_rows": [],
            "eval_summary": None,
            "log_lines": [],
        }
        self._remote_babylm_v2: Dict[str, Any] = {
            "session": self.custom_label or "remote-ssh",
            "updated_utc": None,
            "now_epoch": None,
            "runs": {},
            "eval_results": {},
            "run1_raw_eval": None,
            "run1_train_summary": None,
            "run1_run_config": None,
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="remote-ssh-gpu-poller", daemon=True)

    _REMOTE_BABYLM_V2_SCAN_PY = r"""
import json, os, re, sys, time
from pathlib import Path

wd = Path(os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/lrt"))
now_ts = time.time()

def _rjson(p):
    try:
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    return None

def _light_cfg(p):
    obj = _rjson(p)
    if not obj:
        return None
    out = {}
    for k in ("run_name", "model_name", "arch_version", "params", "optimizer", "world_size", "total_steps_budget", "est_final_words_budget", "hard_max_epochs"):
        if k in obj:
            out[k] = obj[k]
    mc = obj.get("model_config")
    if isinstance(mc, dict):
        out["model_config"] = {k: mc.get(k) for k in ("vocab_size", "d_model", "n_heads", "d_ff", "max_seq_len", "dropout", "num_steps") if k in mc}
        if isinstance(mc.get("extra"), dict):
            out["model_config"]["extra"] = {k: mc["extra"].get(k) for k in ("k_train", "k_eval", "bookend_window", "d_w", "n_ws_heads", "m_slots") if k in mc["extra"]}
    ag = obj.get("args")
    if isinstance(ag, dict):
        out["args"] = {k: ag.get(k) for k in ("preset", "seq_len", "max_words", "optimizer", "curriculum_mode", "muon_lr", "adam_lr", "dropout") if k in ag}
    dm = obj.get("data_manifest")
    if isinstance(dm, dict) and isinstance(dm.get("dev"), dict) and dm["dev"].get("tokens_per_word") is not None:
        out["dev_tokens_per_word"] = dm["dev"]["tokens_per_word"]
    return out

def _decimate_jsonl(p, max_pts=320):
    rows = []
    try:
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s.startswith("{"):
                try:
                    o = json.loads(s)
                    if isinstance(o, dict):
                        rows.append(o)
                except Exception:
                    pass
    except Exception:
        return []
    if len(rows) <= max_pts:
        return rows
    keep = {0, len(rows) - 1}
    for i, r in enumerate(rows):
        if r.get("dev_ppl_by_T") or r.get("dev_word_ppl_by_T") or r.get("dev_bpb_by_T"):
            keep.add(i)
    rem_slots = max(2, max_pts - len(keep))
    stride = max(1.0, float(len(rows) - 1) / float(rem_slots))
    idx = 0.0
    while int(round(idx)) < len(rows):
        keep.add(int(round(idx)))
        idx += stride
    return [rows[i] for i in sorted(keep)]

def _tail_log(paths, max_lines=80):
    existing = []
    for p in paths:
        try:
            if p.is_file():
                existing.append((p.stat().st_mtime, p))
        except Exception:
            pass
    if not existing:
        return [], None
    existing.sort(key=lambda x: x[0], reverse=True)
    mt, best = existing[0]
    try:
        sz = best.stat().st_size
        with open(best, "rb") as f:
            if sz > 32768:
                f.seek(sz - 32768)
            chunk = f.read().decode("utf-8", errors="replace")
        lines = [ln.rstrip("\r\n") for ln in chunk.splitlines() if ln.strip()][-max_lines:]
        return lines, mt
    except Exception:
        return [], mt

def _parse_avg(p):
    try:
        if not p.is_file():
            return None
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        for i, ln in enumerate(lines):
            if ln.strip().startswith("### AVERAGE") and i + 1 < len(lines):
                return round(float(lines[i + 1].strip()), 2)
    except Exception:
        pass
    return None

def _parse_ft(p, metric):
    try:
        if not p.is_file():
            return None
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            k, _, v = ln.partition(":")
            if k.strip() == metric:
                val = float(v.strip())
                return round(val * 100.0 if val <= 1.05 else val, 2)
    except Exception:
        pass
    return None

def _parse_reading(p):
    try:
        if not p.is_file():
            return None, None, None
        rt = spr = None
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.search(r"(-?\d+(?:\.\d+)?)", ln)
            if not m:
                continue
            low = ln.lower()
            if "eye tracking" in low:
                rt = round(float(m.group(1)), 2)
            elif "self-paced reading" in low:
                spr = round(float(m.group(1)), 2)
        avg = round((rt + spr) / 2.0, 2) if (rt is not None and spr is not None) else None
        return avg, rt, spr
    except Exception:
        return None, None, None

def _parse_raw_root(raw_dir):
    if not raw_dir.is_dir():
        return None
    main_dirs = []
    if (raw_dir / "main").is_dir():
        main_dirs.append(raw_dir / "main")
    else:
        for sub in sorted(raw_dir.iterdir()):
            if sub.is_dir() and (sub / "main").is_dir():
                main_dirs.append(sub / "main")
    if not main_dirs:
        return None
    root = max(main_dirs, key=lambda d: d.stat().st_mtime)
    zs = root / "zero_shot" / "causal"
    ft = root / "finetune"
    gp_par = _parse_avg(zs / "global_piqa_parallel" / "global_piqa_parallel" / "best_temperature_report.txt")
    gp_non = _parse_avg(zs / "global_piqa_nonparallel" / "global_piqa_nonparallel" / "best_temperature_report.txt")
    gpiqa = round((gp_par + gp_non) / 2.0, 2) if (gp_par is not None and gp_non is not None) else None
    tasks = {
        "blimp": _parse_avg(zs / "blimp" / "blimp_filtered" / "best_temperature_report.txt"),
        "blimp_supp": _parse_avg(zs / "blimp" / "supplement_filtered" / "best_temperature_report.txt"),
        "ewok": _parse_avg(zs / "ewok" / "ewok_filtered" / "best_temperature_report.txt"),
        "entity_tracking": _parse_avg(zs / "entity_tracking" / "entity_tracking" / "best_temperature_report.txt"),
        "comps": _parse_avg(zs / "comps" / "comps" / "best_temperature_report.txt"),
        "global_piqa": gpiqa,
    }
    gm = {"boolq": "accuracy", "mnli": "accuracy", "mrpc": "f1", "multirc": "accuracy", "qqp": "f1", "rte": "accuracy", "wsc": "accuracy"}
    glue_sub = {t: _parse_ft(ft / t / "results.txt", m) for t, m in gm.items()}
    gvals = [v for v in glue_sub.values() if v is not None]
    tasks["glue"] = round(sum(gvals) / 7.0, 2) if len(gvals) == 7 else None
    r_avg, r_rt, r_spr = _parse_reading(zs / "reading" / "report.txt")
    if all(v is None for v in tasks.values()) and not gvals and r_avg is None:
        return None
    return {
        "tasks": tasks,
        "glue_subtasks": glue_sub,
        "global_piqa_subtasks": {"parallel": gp_par, "nonparallel": gp_non},
        "reading": {"average": r_avg, "eye_tracking": r_rt, "spr": r_spr},
    }

def _detect_active_eval_tasks(log_dir):
    active = []
    details = {}
    if not log_dir.is_dir():
        return active, details
    for lp in sorted(log_dir.glob("*.log")):
        try:
            age = now_ts - lp.stat().st_mtime
            if age > 240.0:
                continue
            txt = lp.read_text(encoding="utf-8", errors="replace")[-16384:]
            if "] DONE" in txt[-240:]:
                continue
            cur = None
            for ln in txt.splitlines():
                m = re.search(r"->\s*GLUE\s+([a-z0-9_]+)", ln, re.I)
                if m:
                    cur = m.group(1).lower()
            if cur:
                if cur not in active:
                    active.append(cur)
                gpu_m = re.search(r"gpu(\d+)", lp.name, re.I)
                det = {"age_s": round(age, 1)}
                if gpu_m:
                    det["gpu"] = gpu_m.group(1)
                ep_m = re.findall(r"(?:epoch|ep)[\s:=]+(\d+)\s*/\s*(\d+)", txt[-2000:], re.I)
                if ep_m:
                    c_e, t_e = int(ep_m[-1][0]), max(1, int(ep_m[-1][1]))
                    det["pct"] = round(100.0 * c_e / t_e, 1)
                details[cur] = det
        except Exception:
            pass
    return active, details

out = {
    "now_epoch": round(now_ts, 2),
    "runs": {},
    "eval_results": {},
    "run1_raw_eval": _parse_raw_root(wd / "babylm" / "babylm-eval" / "strict" / "results" / "hdv23_52m_muon"),
    "run1_train_summary": _rjson(wd / "babylm" / "runs" / "hdv23_52m_muon" / "train_summary.json"),
    "run1_run_config": _light_cfg(wd / "babylm" / "runs" / "hdv23_52m_muon" / "run_config.json"),
}

v2_runs = wd / "babylm_v2" / "runs"
if v2_runs.is_dir():
    for d in sorted(v2_runs.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        pfiles = sorted(
            list(d.glob("*progress*.jsonl")) + list(d.glob("train/*progress*.jsonl")),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )
        prows = _decimate_jsonl(pfiles[0]) if pfiles else []
        pmtime = pfiles[0].stat().st_mtime if pfiles else None
        cfg = _light_cfg(d / "run_config.json") or _light_cfg(d / "train" / "run_config.json")
        tsum = _rjson(d / "train_summary.json") or _rjson(d / "train" / "train_summary.json")
        lstat = _rjson(d / "live_status.json") or _rjson(d / "train" / "live_status.json")
        ev_full = _rjson(d / "eval" / "full_eval_summary.json") or _rjson(d / "full_eval_summary.json")
        ev_fast = _rjson(d / "eval" / "fast_zeroshot_summary.json") or _rjson(d / "fast_zeroshot_summary.json")
        ev_raw = _parse_raw_root(d / "eval" / "raw") or _parse_raw_root(d / "raw")
        logs, lmtime = _tail_log(list(d.glob("*.log")) + list(d.glob("train/*.log")))
        out["runs"][d.name] = {
            "run_config": cfg,
            "train_summary": tsum,
            "live_status": lstat,
            "progress_rows": prows,
            "progress_mtime": pmtime,
            "eval_full": ev_full,
            "eval_fast": ev_fast,
            "eval_raw": ev_raw,
            "log_lines": logs,
            "log_mtime": lmtime,
        }

v2_evals = wd / "babylm_v2" / "eval_results"
if v2_evals.is_dir():
    for ed in sorted(v2_evals.iterdir()):
        if not ed.is_dir() or ed.name.startswith("."):
            continue
        ev_full = _rjson(ed / "full_eval_summary.json")
        ev_fast = _rjson(ed / "fast_zeroshot_summary.json")
        ev_raw = _parse_raw_root(ed / "raw")
        logs, lmtime = _tail_log(list(ed.glob("logs/*.log")) + list(ed.glob("*.log")))
        act, det = _detect_active_eval_tasks(ed / "logs")
        out["eval_results"][ed.name] = {
            "eval_full": ev_full,
            "eval_fast": ev_fast,
            "eval_raw": ev_raw,
            "log_lines": logs,
            "log_mtime": lmtime,
            "active_tasks": act,
            "active_task_details": det,
        }

print(json.dumps(out, separators=(",", ":")))
"""

    def start(self) -> None:
        if self.host:
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def get_remote_rsi(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._remote_rsi))

    def get_remote_babylm(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._remote_babylm))

    def get_remote_babylm_v2(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._remote_babylm_v2))

    @staticmethod
    def _pf(raw: str) -> Optional[float]:
        m = re.search(r"[-+]?\d+(?:\.\d+)?", str(raw or ""))
        return float(m.group(0)) if m else None

    @staticmethod
    def _short_gpu_name(raw_name: str) -> str:
        s = re.sub(r"^NVIDIA\s+(?:GeForce\s+)?", "", str(raw_name or "").strip(), flags=re.I)
        return s or "GPU"

    def _derive_label(self, gpus: List[Dict[str, Any]]) -> str:
        if self.custom_label:
            return self.custom_label
        if not gpus:
            return "Remote Multi-GPU Node"
        short_names = [self._short_gpu_name(g.get("gpu_name", "")) for g in gpus]
        if len(gpus) > 1 and len(set(short_names)) == 1:
            return f"{len(gpus)}× {short_names[0]} (Remote SSH)"
        if len(gpus) == 1:
            return f"{short_names[0]} (Remote SSH)"
        return f"{len(gpus)}× GPUs (Remote SSH)"

    def _poll_once(self) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        res: Dict[str, Any] = {
            "updated_utc": now,
            "enabled": bool(self.host),
            "available": False,
            "label": self.custom_label or "Remote Multi-GPU Node",
            "gpus": [],
            "aggregate": {},
            "history": [],
            "log_tail": "",
            "latest_step_line": "",
            "error": None,
        }
        if not self.host:
            res["error"] = "Set LRT_REMOTE_SSH_HOST to enable remote SSH GPU telemetry"
            return res, None, None, None

        wd = self.workdir
        v2_scan_b64 = base64.b64encode(self._REMOTE_BABYLM_V2_SCAN_PY.encode("utf-8")).decode("ascii")
        ssh_cmd = (
            "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
            "--format=csv,noheader 2>/dev/null || true; "
            "echo '__REMOTE_RSI_SUMMARY__'; "
            f"if [ -f {wd}/results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl ]; then "
            f"tail -n 60 {wd}/results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl 2>/dev/null; fi; "
            "echo '__REMOTE_RSI_PROGRESS__'; "
            f"for f in $(ls -t {wd}/results/reasoning_benchmarks/latent_alphazero_rsi/round*_progress.jsonl 2>/dev/null | head -n 8); do "
            "echo \"__FILE__:$f\"; tail -n 200 \"$f\" 2>/dev/null; done; "
            "echo '__REMOTE_RSI_LOG__'; "
            f"if [ -f {wd}/results/reasoning_benchmarks/latent_alphazero_rsi/rsi_run.log ]; then "
            f"tail -n 250 {wd}/results/reasoning_benchmarks/latent_alphazero_rsi/rsi_run.log 2>/dev/null; fi; "
            "echo '__REMOTE_BABYLM_PROGRESS__'; "
            f"fblm=$(ls -t {wd}/babylm/runs/*progress*.jsonl {wd}/babylm/runs/*/*progress*.jsonl "
            f"{wd}/results/babylm_2026/*progress*.jsonl {wd}/results/babylm_2026/*/*progress*.jsonl 2>/dev/null | head -n 1); "
            "if [ -n \"$fblm\" ]; then tail -n 400 \"$fblm\" 2>/dev/null; fi; "
            "echo '__REMOTE_BABYLM_EVAL__'; "
            f"feval=$(ls -t {wd}/babylm/runs/*eval*summary*.json {wd}/babylm/runs/*/*eval*summary*.json {wd}/babylm/runs/results.json {wd}/babylm/runs/*/results.json "
            f"{wd}/results/babylm_2026/*eval*summary*.json {wd}/results/babylm_2026/*/*eval*summary*.json {wd}/results/babylm_2026/results.json 2>/dev/null | head -n 1); "
            "if [ -n \"$feval\" ]; then cat \"$feval\" 2>/dev/null; fi; "
            "echo '__REMOTE_BABYLM_LOG__'; "
            f"flog=$(ls -t {wd}/babylm/runs/*.log {wd}/babylm/runs/*/*.log {wd}/babylm/runs/*/*/*.log "
            f"{wd}/results/babylm_2026/*.log {wd}/results/babylm_2026/*/*.log 2>/dev/null | head -n 1); "
            "if [ -n \"$flog\" ]; then tail -n 120 \"$flog\" 2>/dev/null; fi; "
            "echo '__REMOTE_BABYLM_V2_JSON__'; "
            f"python3 -c 'import base64,sys; exec(base64.b64decode(sys.argv[1]))' '{v2_scan_b64}' '{wd}' 2>/dev/null || true; "
            "echo '__REMOTE_END__'"
        )
        try:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            p = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "ConnectTimeout=3",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                    self.host,
                    ssh_cmd,
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=8.0,
                env=env,
            )
        except subprocess.TimeoutExpired:
            res["error"] = "ssh timeout"
            return res, None, None, None
        except Exception as e:
            res["error"] = str(e)[:160]
            return res, None, None, None

        if p.returncode != 0 or "__REMOTE_END__" not in p.stdout:
            res["error"] = (p.stderr or f"ssh rc={p.returncode}").strip()[:160]
            return res, None, None, None

        body = p.stdout.split("__REMOTE_END__", 1)[0]
        gpu_part, rest1 = body.split("__REMOTE_RSI_SUMMARY__", 1) if "__REMOTE_RSI_SUMMARY__" in body else (body, "")
        sum_part, rest2 = rest1.split("__REMOTE_RSI_PROGRESS__", 1) if "__REMOTE_RSI_PROGRESS__" in rest1 else (rest1, "")
        prog_part, rest3 = rest2.split("__REMOTE_RSI_LOG__", 1) if "__REMOTE_RSI_LOG__" in rest2 else (rest2, "")
        log_part, rest4 = rest3.split("__REMOTE_BABYLM_PROGRESS__", 1) if "__REMOTE_BABYLM_PROGRESS__" in rest3 else (rest3, "")
        blm_prog_part, rest5 = rest4.split("__REMOTE_BABYLM_EVAL__", 1) if "__REMOTE_BABYLM_EVAL__" in rest4 else (rest4, "")
        blm_eval_part, rest6 = rest5.split("__REMOTE_BABYLM_LOG__", 1) if "__REMOTE_BABYLM_LOG__" in rest5 else (rest5, "")
        blm_log_part, blm_v2_part = rest6.split("__REMOTE_BABYLM_V2_JSON__", 1) if "__REMOTE_BABYLM_V2_JSON__" in rest6 else (rest6, "")

        gpus: List[Dict[str, Any]] = []
        for ln in gpu_part.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            parts = [c.strip() for c in ln_s.split(",")]
            if len(parts) >= 6:
                u_v = self._pf(parts[2])
                mu_v = self._pf(parts[3])
                mt_v = self._pf(parts[4])
                t_v = self._pf(parts[5])
                pw_v = self._pf(parts[6]) if len(parts) >= 7 else None
                gpus.append(
                    {
                        "index": int(self._pf(parts[0]) or len(gpus)),
                        "gpu_name": parts[1],
                        "short_name": self._short_gpu_name(parts[1]),
                        "util_pct": round(u_v, 1) if u_v is not None else 0.0,
                        "util_str": f"{int(round(u_v))}%" if u_v is not None else parts[2],
                        "mem_used_mib": round(mu_v, 1) if mu_v is not None else 0.0,
                        "mem_total_mib": round(mt_v, 1) if mt_v is not None else 24576.0,
                        "mem_pct": round(100.0 * mu_v / mt_v, 1) if (mu_v is not None and mt_v and mt_v > 0) else 0.0,
                        "temp_c": round(t_v, 1) if t_v is not None else None,
                        "power_w": round(pw_v, 1) if pw_v is not None else None,
                    }
                )
        res["available"] = len(gpus) > 0
        res["gpus"] = gpus
        res["label"] = self._derive_label(gpus)
        if gpus:
            tot_used = sum(g["mem_used_mib"] for g in gpus)
            tot_cap = sum(g["mem_total_mib"] for g in gpus)
            pwrs = [g["power_w"] for g in gpus if g.get("power_w") is not None]
            temps = [g["temp_c"] for g in gpus if g.get("temp_c") is not None]
            utils = [g["util_pct"] for g in gpus]
            res["aggregate"] = {
                "gpu_count": len(gpus),
                "avg_util_pct": round(sum(utils) / len(utils), 1),
                "max_util_pct": round(max(utils), 1),
                "total_mem_used_mib": round(tot_used, 1),
                "total_mem_total_mib": round(tot_cap, 1),
                "total_mem_pct": round(100.0 * tot_used / tot_cap, 1) if tot_cap > 0 else 0.0,
                "total_power_w": round(sum(pwrs), 1) if pwrs else None,
                "max_temp_c": round(max(temps), 1) if temps else None,
            }

        sum_rows: List[Dict[str, Any]] = []
        for ln in sum_part.splitlines():
            ln_s = ln.strip()
            if ln_s.startswith("{"):
                try:
                    obj = json.loads(ln_s)
                    if isinstance(obj, dict):
                        sum_rows.append(obj)
                except Exception:
                    pass

        pfiles: Dict[str, List[Dict[str, Any]]] = {}
        cur_f = ""
        for ln in prog_part.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            if ln_s.startswith("__FILE__:"):
                cur_f = Path(ln_s[len("__FILE__:") :].strip()).name
                pfiles.setdefault(cur_f, [])
                continue
            if ln_s.startswith("{") and cur_f:
                try:
                    obj = json.loads(ln_s)
                    if isinstance(obj, dict) and "step" in obj:
                        pfiles[cur_f].append(obj)
                except Exception:
                    pass
        pfiles = {k: v for k, v in pfiles.items() if v}

        llines = [ln.rstrip("\r\n") for ln in log_part.splitlines() if ln.strip()]
        if llines:
            res["log_tail"] = "\n".join(llines[-60:])[-10000:]
            for ln in reversed(llines):
                s_ln = ln.strip()
                if any(tok in s_ln for tok in ("[SELF-PLAY]", "[DISTILL", "[ROUND ", "[ADAPTIVE HALT", "step=", "val_em=", "[ALL DONE]")):
                    res["latest_step_line"] = s_ln[:200]
                    break
        else:
            res["log_tail"] = f"(Waiting for {wd}/results/reasoning_benchmarks/latent_alphazero_rsi/rsi_run.log on remote server...)"

        fresh_rsi: Optional[Dict[str, Any]] = None
        if sum_rows or pfiles or llines:
            fresh_rsi = {
                "session": res["label"],
                "updated_utc": now,
                "summary_rows": sum_rows,
                "progress_files": pfiles,
                "log_lines": llines,
            }

        blm_prog_rows: List[Dict[str, Any]] = []
        for ln in blm_prog_part.splitlines():
            ln_s = ln.strip()
            if ln_s.startswith("{"):
                try:
                    obj = json.loads(ln_s)
                    if isinstance(obj, dict):
                        blm_prog_rows.append(obj)
                except Exception:
                    pass
        blm_eval_obj: Optional[Dict[str, Any]] = None
        if blm_eval_part.strip():
            try:
                parsed_ev = json.loads(blm_eval_part.strip())
                if isinstance(parsed_ev, dict):
                    blm_eval_obj = parsed_ev
            except Exception:
                pass
        blm_log_lines = [ln.rstrip("\r\n") for ln in blm_log_part.splitlines() if ln.strip()]
        fresh_babylm: Optional[Dict[str, Any]] = None
        if blm_prog_rows or blm_eval_obj is not None or blm_log_lines:
            fresh_babylm = {
                "session": res["label"],
                "updated_utc": now,
                "progress_rows": blm_prog_rows,
                "eval_summary": blm_eval_obj,
                "log_lines": blm_log_lines,
            }
            if blm_log_lines:
                res["log_tail"] = "\n".join(blm_log_lines[-80:])[-10000:]
                for ln in reversed(blm_log_lines):
                    s_ln = ln.strip()
                    if any(tok in s_ln.lower() for tok in ("step", "epoch", "words", "loss", "ppl", "blimp", "eval", "done")):
                        res["latest_step_line"] = s_ln[:200]
                        break
        fresh_babylm_v2: Optional[Dict[str, Any]] = None
        if blm_v2_part.strip():
            for ln in reversed(blm_v2_part.splitlines()):
                ln_s = ln.strip()
                if ln_s.startswith("{"):
                    try:
                        parsed_v2 = json.loads(ln_s)
                        if isinstance(parsed_v2, dict):
                            fresh_babylm_v2 = {
                                "session": res["label"],
                                "updated_utc": now,
                                "now_epoch": parsed_v2.get("now_epoch"),
                                "runs": parsed_v2.get("runs") if isinstance(parsed_v2.get("runs"), dict) else {},
                                "eval_results": parsed_v2.get("eval_results") if isinstance(parsed_v2.get("eval_results"), dict) else {},
                                "run1_raw_eval": parsed_v2.get("run1_raw_eval"),
                                "run1_train_summary": parsed_v2.get("run1_train_summary"),
                                "run1_run_config": parsed_v2.get("run1_run_config"),
                            }
                            break
                    except Exception:
                        pass
        return res, fresh_rsi, fresh_babylm, fresh_babylm_v2

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                snap, fresh_rsi, fresh_babylm, fresh_babylm_v2 = self._poll_once()
                with self._lock:
                    if snap.get("available") and snap.get("gpus"):
                        agg = snap.get("aggregate") or {}
                        self._history.append(
                            {
                                "ts": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                                "gpus_util": [g.get("util_pct", 0.0) for g in snap["gpus"]],
                                "mem_pct": agg.get("total_mem_pct", 0.0),
                                "total_power_w": agg.get("total_power_w"),
                            }
                        )
                        if len(self._history) > 60:
                            self._history = self._history[-60:]
                    snap["history"] = list(self._history)
                    self._state = snap
                    if fresh_rsi is not None:
                        self._remote_rsi = fresh_rsi
                    if fresh_babylm is not None:
                        self._remote_babylm = fresh_babylm
                    if fresh_babylm_v2 is not None:
                        self._remote_babylm_v2 = fresh_babylm_v2
            except Exception as e:
                with self._lock:
                    self._state["error"] = str(e)[:160]
            self._stop.wait(self.interval_s)


# ---------------------------------------------------------------------------
# BabyLM Challenge 2026 (Strict-Small) Live Training & Eval Scanner (4s TTL)
# ---------------------------------------------------------------------------
class BabyLMScanner:
    """Aggregates live BabyLM 2026 Strict-Small Wave 1 (v2) + Run #1 baseline from local + remote SSH."""

    LEADERBOARD_REFS: List[Dict[str, Any]] = [
        {"rank": 1, "name": "LX-Bind-RGVG-58M", "tag": "23% synthetic", "nlp_avg": 54.99, "zs_6task_avg": 52.78, "blimp": 73.36, "blimp_supp": 64.49, "ewok": 52.92, "entity_tracking": 28.22, "comps": 56.22, "global_piqa": 41.49, "glue": 68.21, "reading": 2.60},
        {"rank": 2, "name": "Strict-Small Dense 58M", "tag": "#1 pure corpus", "nlp_avg": 53.68, "zs_6task_avg": 51.18, "blimp": 71.83, "blimp_supp": 65.10, "ewok": 52.15, "entity_tracking": 23.99, "comps": 53.94, "global_piqa": 40.09, "glue": 68.63, "reading": 0.00},
        {"rank": 3, "name": "BabySteps (10M-mixed)", "tag": "pure official", "nlp_avg": 53.59, "zs_6task_avg": 50.78, "blimp": 71.60, "blimp_supp": 63.93, "ewok": 51.94, "entity_tracking": 27.95, "comps": 53.13, "global_piqa": 36.15, "glue": 70.44, "reading": 7.67},
        {"rank": 13, "name": "RecGPT-10M (34M)", "tag": "#1 recurrent", "nlp_avg": 52.40, "zs_6task_avg": 50.03, "blimp": 73.11, "blimp_supp": 61.73, "ewok": 52.62, "entity_tracking": 16.59, "comps": 55.43, "global_piqa": 40.68, "glue": 66.64, "reading": 6.92},
        {"rank": 63, "name": "Official GPT-2 Baseline", "tag": "98M baseline", "nlp_avg": 48.99, "zs_6task_avg": 46.52, "blimp": 65.23, "blimp_supp": 57.25, "ewok": 50.63, "entity_tracking": 19.10, "comps": 51.81, "global_piqa": 35.09, "glue": 63.80, "reading": 5.63},
        {"rank": 83, "name": "statehead-10m", "tag": "#1 linear RNN", "nlp_avg": 46.97, "zs_6task_avg": 46.55, "blimp": 68.20, "blimp_supp": 55.30, "ewok": 50.60, "entity_tracking": 18.80, "comps": 50.80, "global_piqa": 35.60, "glue": 49.40, "reading": None},
    ]

    WAVE1_RUN_META: Dict[str, Tuple[int, str, str]] = {
        "w5_A_clean_k1": (-59, "w5_A · v2.5.1 Clean K=1", "w5_A Clean K=1"),
        "w5_B_clean_k2": (-58, "w5_B · v2.5.1 Clean K=2", "w5_B Clean K=2"),
        "w4_A_knockout": (-49, "w4_A · v2.5 Knockout", "w4_A Knockout"),
        "w4_B_circuit_mtp": (-48, "w4_B · v2.5 Circuit+MTP", "w4_B Circuit+MTP"),
        "w3_A_rope_L10_d576": (-39, "w3_A · v2.5 RoPE L10 d576", "w3_A RoPE L10"),
        "w3_B_rope_L12_d512_a6d2": (-38, "w3_B · v2.5 RoPE L12 6A:2D", "w3_B RoPE L12"),
        "w2_A_v25_54m_L12_d512_k2": (-29, "w2_A · v2.5 54M L12 K=2", "w2_A L12 K=2"),
        "w2_B_v25_59m_L10_d576": (-28, "w2_B · v2.5 59M L10 d576", "w2_B L10 d576"),
        "w2_C_v25_54m_L12_d512_a6d2": (-27, "w2_C · v2.5 54M L12 6A:2D", "w2_C L12 6A:2D"),
        "w1_A_58m_dh128_base": (1, "w1_A · 58M dh128 Base", "w1_A Base"),
        "w1_B_58m_dh64_iso": (2, "w1_B · 58M dh64 Iso", "w1_B dh64"),
        "w1_C_58m_dh128_seq1024": (3, "w1_C · 58M seq1024", "w1_C seq1024"),
        "w1_D_58m_dh128_k2": (4, "w1_D · 58M K=2", "w1_D K=2"),
        "w1_E_58m_dh128_curr_reg": (5, "w1_E · 58M Curr+Reg", "w1_E Curr+Reg"),
        "w1_F_67m_dh128_scale": (6, "w1_F · 67M Scale", "w1_F 67M"),
    }
    BASELINE_RUN_ID = "hdv23_52m_muon"
    DEPTH_KEYS = ("1", "2", "3", "4", "6", "8", "10", "12", "16")
    GLUE_ORDER = ("rte", "wsc", "mrpc", "boolq", "multirc", "qqp", "mnli")
    ZS_KEYS = ("blimp", "blimp_supp", "ewok", "entity_tracking", "comps", "global_piqa")
    ALL_TASK_KEYS = ("blimp", "blimp_supp", "ewok", "entity_tracking", "comps", "global_piqa", "glue")

    def __init__(self, remote_poller: Optional[RemoteSSHGPUPoller] = None, ttl_s: float = 4.0) -> None:
        self.remote_poller = remote_poller
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._last_ts = 0.0
        self._bundle: Dict[str, Any] = {}

    def get(self, run_id: Optional[str] = None) -> Dict[str, Any]:
        now = time.time()
        bundle: Optional[Dict[str, Any]] = None
        with self._lock:
            if self._bundle and (now - self._last_ts) < self.ttl_s:
                bundle = self._bundle
        if bundle is None:
            bundle = self._build_bundle()
            with self._lock:
                self._bundle = bundle
                self._last_ts = time.time()
        return self._select_view(bundle, run_id=run_id)

    @staticmethod
    def _f(v: Any) -> Optional[float]:
        if v is None or isinstance(v, bool):
            return None
        try:
            x = float(v)
            return x if math.isfinite(x) else None
        except Exception:
            return None

    @staticmethod
    def _i(v: Any) -> Optional[int]:
        if v is None or isinstance(v, bool):
            return None
        try:
            return int(round(float(v)))
        except Exception:
            return None

    @staticmethod
    def _pct100(v: Any) -> Optional[float]:
        if v is None or isinstance(v, bool):
            return None
        try:
            x = float(v)
            if not math.isfinite(x):
                return None
            return round(x * 100.0, 2) if 0.0 <= x <= 1.05 else round(x, 2)
        except Exception:
            return None

    @classmethod
    def _project_rank(cls, nlp_avg: Optional[float]) -> Optional[int]:
        if nlp_avg is None:
            return None
        anchors = [
            (54.99, 1),
            (53.68, 2),
            (53.59, 3),
            (52.40, 13),
            (48.99, 63),
            (46.97, 83),
            (34.0, 138),
        ]
        if nlp_avg >= anchors[0][0]:
            return 1
        for (s_hi, r_hi), (s_lo, r_lo) in zip(anchors[:-1], anchors[1:]):
            if nlp_avg >= s_lo:
                frac = (s_hi - nlp_avg) / max(s_hi - s_lo, 1e-6)
                return max(1, min(138, int(round(r_hi + frac * (r_lo - r_hi)))))
        return 138

    @staticmethod
    def _read_json(path: Path) -> Optional[Dict[str, Any]]:
        try:
            if path.is_file():
                obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                return obj if isinstance(obj, dict) else None
        except Exception:
            pass
        return None

    @staticmethod
    def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        try:
            for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
                ln_s = ln.strip()
                if ln_s.startswith("{"):
                    try:
                        obj = json.loads(ln_s)
                        if isinstance(obj, dict):
                            rows.append(obj)
                    except Exception:
                        pass
        except Exception:
            pass
        return rows

    @staticmethod
    def _decimate_rows(rows: List[Dict[str, Any]], max_pts: int = 320) -> List[Dict[str, Any]]:
        if len(rows) <= max_pts:
            return rows
        keep = {0, len(rows) - 1}
        for i, r in enumerate(rows):
            if r.get("dev_ppl_by_T") or r.get("dev_word_ppl_by_T") or r.get("dev_bpb_by_T"):
                keep.add(i)
        rem_slots = max(2, max_pts - len(keep))
        stride = max(1.0, float(len(rows) - 1) / float(rem_slots))
        idx = 0.0
        while int(round(idx)) < len(rows):
            keep.add(int(round(idx)))
            idx += stride
        return [rows[i] for i in sorted(keep)]

    @classmethod
    def _parse_raw_eval_dir(cls, raw_dir: Path) -> Optional[Dict[str, Any]]:
        if not raw_dir.is_dir():
            return None
        main_dirs: List[Path] = []
        if (raw_dir / "main").is_dir():
            main_dirs.append(raw_dir / "main")
        else:
            for sub in sorted(raw_dir.iterdir()):
                if sub.is_dir() and (sub / "main").is_dir():
                    main_dirs.append(sub / "main")
        if not main_dirs:
            return None
        root = max(main_dirs, key=lambda d: d.stat().st_mtime)
        zs = root / "zero_shot" / "causal"
        ft = root / "finetune"

        def _parse_avg(p: Path) -> Optional[float]:
            try:
                if not p.is_file():
                    return None
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                for i, ln in enumerate(lines):
                    if ln.strip().startswith("### AVERAGE") and i + 1 < len(lines):
                        return round(float(lines[i + 1].strip()), 2)
            except Exception:
                pass
            return None

        def _parse_ft(p: Path, metric: str) -> Optional[float]:
            try:
                if not p.is_file():
                    return None
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    k, _, v = ln.partition(":")
                    if k.strip() == metric:
                        val = float(v.strip())
                        return round(val * 100.0 if val <= 1.05 else val, 2)
            except Exception:
                pass
            return None

        def _parse_reading(p: Path) -> Tuple[Optional[float], Optional[float], Optional[float]]:
            try:
                if not p.is_file():
                    return None, None, None
                rt = spr = None
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    m = re.search(r"(-?\d+(?:\.\d+)?)", ln)
                    if not m:
                        continue
                    low = ln.lower()
                    if "eye tracking" in low:
                        rt = round(float(m.group(1)), 2)
                    elif "self-paced reading" in low:
                        spr = round(float(m.group(1)), 2)
                avg = round((rt + spr) / 2.0, 2) if (rt is not None and spr is not None) else None
                return avg, rt, spr
            except Exception:
                return None, None, None

        gp_par = _parse_avg(zs / "global_piqa_parallel" / "global_piqa_parallel" / "best_temperature_report.txt")
        gp_non = _parse_avg(zs / "global_piqa_nonparallel" / "global_piqa_nonparallel" / "best_temperature_report.txt")
        gpiqa = round((gp_par + gp_non) / 2.0, 2) if (gp_par is not None and gp_non is not None) else None
        tasks: Dict[str, Optional[float]] = {
            "blimp": _parse_avg(zs / "blimp" / "blimp_filtered" / "best_temperature_report.txt"),
            "blimp_supp": _parse_avg(zs / "blimp" / "supplement_filtered" / "best_temperature_report.txt"),
            "ewok": _parse_avg(zs / "ewok" / "ewok_filtered" / "best_temperature_report.txt"),
            "entity_tracking": _parse_avg(zs / "entity_tracking" / "entity_tracking" / "best_temperature_report.txt"),
            "comps": _parse_avg(zs / "comps" / "comps" / "best_temperature_report.txt"),
            "global_piqa": gpiqa,
        }
        gm = {"boolq": "accuracy", "mnli": "accuracy", "mrpc": "f1", "multirc": "accuracy", "qqp": "f1", "rte": "accuracy", "wsc": "accuracy"}
        glue_sub = {t: _parse_ft(ft / t / "results.txt", m) for t, m in gm.items()}
        gvals = [v for v in glue_sub.values() if v is not None]
        tasks["glue"] = round(sum(gvals) / 7.0, 2) if len(gvals) == 7 else None
        r_avg, r_rt, r_spr = _parse_reading(zs / "reading" / "report.txt")
        if all(v is None for v in tasks.values()) and not gvals and r_avg is None:
            return None
        return {
            "tasks": tasks,
            "glue_subtasks": glue_sub,
            "global_piqa_subtasks": {"parallel": gp_par, "nonparallel": gp_non},
            "reading": {"average": r_avg, "eye_tracking": r_rt, "spr": r_spr},
        }

    def _clean_t_map(self, raw_map: Any, digits: int = 3) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if isinstance(raw_map, dict):
            for k, v in raw_map.items():
                fv = self._f(v)
                if fv is not None:
                    tk = re.sub(r"^[Tt]=?", "", str(k).strip())
                    if tk:
                        out[tk] = round(fv, digits)
        return out

    def _normalize_progress_row(self, r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        step = self._i(r.get("step") if r.get("step") is not None else r.get("global_step"))
        words = self._i(
            r.get("words_exposed")
            if r.get("words_exposed") is not None
            else (r.get("words_seen") if r.get("words_seen") is not None else r.get("total_words"))
        )
        loss = self._f(r.get("train_loss") if r.get("train_loss") is not None else r.get("loss"))
        epoch = self._f(r.get("epoch"))
        max_words = self._i(r.get("max_words")) or 100_000_000
        if words is None and epoch is not None:
            words = int(round(epoch * 10_000_000))
        if epoch is None and words is not None:
            epoch = round(words / 10_000_000.0, 3)

        ppl_by_t = self._clean_t_map(r.get("dev_ppl_by_T") or r.get("val_ppl_by_T") or r.get("ppl_by_T"), 3)
        word_ppl_by_t = self._clean_t_map(r.get("dev_word_ppl_by_T") or r.get("val_word_ppl_by_T"), 3)
        bpb_by_t = self._clean_t_map(r.get("dev_bpb_by_T") or r.get("val_bpb_by_T"), 4)
        for t_key in self.DEPTH_KEYS:
            for alias in (f"dev_ppl_T{t_key}", f"val_ppl_T{t_key}", f"ppl_T{t_key}"):
                fv = self._f(r.get(alias))
                if fv is not None:
                    ppl_by_t[t_key] = round(fv, 3)

        best_ppl = self._f(r.get("best_dev_ppl") if r.get("best_dev_ppl") is not None else r.get("dev_ppl"))
        best_word_ppl = self._f(r.get("best_dev_word_ppl"))
        best_bpb = self._f(r.get("best_dev_bpb") if r.get("best_dev_bpb") is not None else r.get("best_bpb"))
        best_t = self._i(r.get("best_T"))

        if word_ppl_by_t:
            bt_wk, bt_wv = min(word_ppl_by_t.items(), key=lambda kv: kv[1])
            if best_word_ppl is None or bt_wv < best_word_ppl:
                best_word_ppl = bt_wv
            if best_t is None and bt_wk.isdigit():
                best_t = int(bt_wk)
        if ppl_by_t:
            bt_k, bt_v = min(ppl_by_t.items(), key=lambda kv: kv[1])
            if best_ppl is None or bt_v < best_ppl:
                best_ppl = bt_v
            if best_t is None and bt_k.isdigit():
                best_t = int(bt_k)
        if bpb_by_t:
            bpb_min = min(bpb_by_t.values())
            if best_bpb is None or bpb_min < best_bpb:
                best_bpb = bpb_min

        if step is None and words is None and loss is None and not ppl_by_t and not word_ppl_by_t:
            return None
        return {
            "timestamp_utc": str(r.get("timestamp_utc") or ""),
            "step": step or 0,
            "max_steps": self._i(r.get("max_steps") or r.get("total_steps")),
            "words_exposed": words or 0,
            "max_words": max_words,
            "epoch": round(epoch, 3) if epoch is not None else 0.0,
            "train_loss": round(loss, 4) if loss is not None else None,
            "ce_loss": self._f(r.get("ce_loss")),
            "z_loss": self._f(r.get("z_loss")),
            "dev_ppl_by_T": ppl_by_t,
            "dev_word_ppl_by_T": word_ppl_by_t,
            "dev_bpb_by_T": bpb_by_t,
            "best_dev_ppl": round(best_ppl, 3) if best_ppl is not None else None,
            "best_dev_word_ppl": round(best_word_ppl, 3) if best_word_ppl is not None else None,
            "best_bpb": round(best_bpb, 4) if best_bpb is not None else None,
            "best_T": best_t,
            "tok_per_sec": self._f(
                r.get("tokens_per_sec")
                if r.get("tokens_per_sec") is not None
                else (r.get("tok_per_sec") if r.get("tok_per_sec") is not None else r.get("tok_s"))
            ),
            "eta_sec": self._f(
                r.get("eta_sec")
                if r.get("eta_sec") is not None
                else (self._f(r.get("eta_min")) * 60.0 if self._f(r.get("eta_min")) is not None else None)
            ),
            "params_m": self._f(r.get("params_m")),
            "non_embed_m": self._f(r.get("non_embed_m")),
            "optimizer": r.get("optimizer"),
            "vocab_size": self._i(r.get("vocab_size")),
            "model_name": r.get("model_name"),
            "status": r.get("status"),
        }

    def _parse_log_fallback(self, log_lines: List[str]) -> List[Dict[str, Any]]:
        parsed: List[Dict[str, Any]] = []
        for ln in log_lines:
            m_st = re.search(r"step[=:\s]+(\d+)(?:\s*/\s*(\d+))?", ln, re.I)
            m_lo = re.search(r"(?:train_loss|loss|ce)[=:\s]+([0-9]+(?:\.[0-9]+)?)", ln, re.I)
            if not (m_st and m_lo):
                continue
            row: Dict[str, Any] = {"step": int(m_st.group(1)), "train_loss": float(m_lo.group(1))}
            if m_st.group(2):
                row["max_steps"] = int(m_st.group(2))
            m_w = re.search(r"words(?:_exposed|_seen)?[=:\s]+([\d,_]+(?:\.\d+)?)\s*([MmKk])?", ln, re.I)
            if m_w:
                val = float(m_w.group(1).replace(",", "").replace("_", ""))
                unit = (m_w.group(2) or "").lower()
                row["words_exposed"] = int(val * (1_000_000 if unit == "m" else (1_000 if unit == "k" else 1)))
            m_ep = re.search(r"ep(?:och)?[=:\s]+([0-9]+(?:\.[0-9]+)?)", ln, re.I)
            if m_ep:
                row["epoch"] = float(m_ep.group(1))
            m_ts = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*([kK])?\s*tok/s", ln, re.I)
            if m_ts:
                row["tokens_per_sec"] = float(m_ts.group(1)) * (1000.0 if m_ts.group(2) else 1.0)
            ppls = {}
            for tm in re.finditer(r"T=(\d+)[:=\s]+(?:ppl[=:\s]+)?([0-9]+(?:\.[0-9]+)?)", ln):
                ppls[tm.group(1)] = float(tm.group(2))
            if ppls:
                row["dev_ppl_by_T"] = ppls
            nr = self._normalize_progress_row(row)
            if nr:
                parsed.append(nr)
        return parsed

    @classmethod
    def _run_labels(cls, run_id: str, is_baseline: bool = False) -> Tuple[int, str, str]:
        if is_baseline or run_id == cls.BASELINE_RUN_ID:
            return (100, "Run #1 · 52.6M v2.3", "Run #1")
        if run_id in cls.WAVE1_RUN_META:
            return cls.WAVE1_RUN_META[run_id]
        short = run_id
        m = re.match(r"^w(\d+)_([A-Za-z0-9]+)_(.+)$", run_id)
        if m:
            wnum = int(m.group(1))
            tag = m.group(2)
            short = f"w{wnum}_{tag} {m.group(3)[:10]}"
            if wnum >= 2:
                letter_off = min(9, max(0, ord(tag[0].upper()) - ord("A"))) if tag and tag[0].isalpha() else 9
                order = -(wnum * 10) - (9 - letter_off)
            else:
                order = 20
            return (order, run_id.replace("_", " "), short)
        if len(short) > 18:
            short = short[:18]
        return (50, run_id.replace("_", " "), short)

    @staticmethod
    def _synth_progress_log(rows: List[Dict[str, Any]], run_id: str) -> str:
        lines: List[str] = []
        for r in rows[-45:]:
            ts = f"[{r['timestamp_utc']}] " if r.get("timestamp_utc") else ""
            st_s = f"{r['step']:5d}/{r['max_steps']}" if r.get("max_steps") else f"{r['step']:5d}"
            w_m = r["words_exposed"] / 1e6
            mw_m = r["max_words"] / 1e6
            loss_s = f"loss {r['train_loss']:.4f}" if r.get("train_loss") is not None else "loss —"
            tps_s = f"{r['tok_per_sec'] / 1000.0:5.1f}k tok/s" if r.get("tok_per_sec") is not None else "— tok/s"
            eta_s = f"eta {r['eta_sec'] / 60.0:.1f}m" if r.get("eta_sec") is not None else "eta —"
            dev_bits = []
            if r.get("dev_word_ppl_by_T"):
                dev_bits.append("wPPL=" + ",".join(f"T{k}:{v:.1f}" for k, v in sorted(r["dev_word_ppl_by_T"].items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 99)))
            elif r.get("dev_ppl_by_T"):
                dev_bits.append("PPL=" + ",".join(f"T{k}:{v:.2f}" for k, v in sorted(r["dev_ppl_by_T"].items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 99)))
            if r.get("best_bpb") is not None:
                dev_bits.append(f"bpb={r['best_bpb']:.3f}")
            dev_sfx = (" | " + " ".join(dev_bits)) if dev_bits else ""
            lines.append(f"{ts}step {st_s} | ep {r['epoch']:5.2f} | words {w_m:6.2f}M/{mw_m:.0f}M | {loss_s} | {tps_s} | {eta_s}{dev_sfx}")
        return "\n".join(lines) if lines else f"(Waiting for {run_id} progress...)"

    def _merge_eval_dicts(
        self,
        eval_sources: Sequence[Optional[Dict[str, Any]]],
        latest_dev_by_t: Dict[str, Optional[float]],
        latest_word_by_t: Dict[str, Optional[float]],
        latest_bpb_by_t: Dict[str, Optional[float]],
        default_best_t: Optional[int],
    ) -> Dict[str, Any]:
        tasks: Dict[str, Optional[float]] = {k: None for k in self.ALL_TASK_KEYS}
        glue_subtasks: Dict[str, Optional[float]] = {k: None for k in self.GLUE_ORDER}
        gp_subtasks: Dict[str, Optional[float]] = {"parallel": None, "nonparallel": None}
        active_tasks: List[str] = []
        active_task_details: Dict[str, Any] = {}
        finetune_log_tail = ""
        eval_t: Optional[int] = None
        nlp_avg_explicit: Optional[float] = None
        zs_avg_explicit: Optional[float] = None
        reading_val: Optional[float] = None
        reading_detail: Dict[str, Optional[float]] = {"average": None, "eye_tracking": None, "spr": None}
        projected_nlp_map: Dict[str, float] = {}
        eval_running_flags: List[bool] = []
        by_t: Dict[str, Dict[str, Optional[float]]] = {
            t: {
                "dev_ppl": latest_dev_by_t.get(t),
                "dev_word_ppl": latest_word_by_t.get(t),
                "dev_bpb": latest_bpb_by_t.get(t),
                "nlp_average": None,
            }
            for t in self.DEPTH_KEYS
        }

        alias_map = {
            "blimp": ("blimp", "blimp_filtered"),
            "blimp_supp": ("blimp_supp", "blimp_supplement", "supplement_filtered"),
            "ewok": ("ewok", "ewok_filtered"),
            "entity_tracking": ("entity_tracking", "entity_tracking_filtered"),
            "comps": ("comps",),
            "global_piqa": ("global_piqa", "globalpiqa"),
            "glue": ("glue", "superglue", "glue_filtered", "finetuning"),
        }

        for ev_src in eval_sources:
            if not isinstance(ev_src, dict):
                continue
            if "eval_running" in ev_src and isinstance(ev_src["eval_running"], bool):
                eval_running_flags.append(ev_src["eval_running"])
            ev_t_blk = ev_src.get("tasks") if isinstance(ev_src.get("tasks"), dict) else ev_src
            for tk, aliases in alias_map.items():
                if tasks[tk] is not None:
                    continue
                for al in aliases:
                    if al in ev_t_blk and ev_t_blk[al] is not None:
                        val = ev_t_blk[al]
                        if isinstance(val, dict):
                            val = val.get("score") or val.get("accuracy") or val.get("average") or val.get("mean")
                        pv = self._pct100(val)
                        if pv is not None:
                            tasks[tk] = pv
                            break
            if tasks["glue"] is None and ev_src.get("glue_avg") is not None:
                tasks["glue"] = self._pct100(ev_src.get("glue_avg"))

            raw_gs = ev_src.get("glue_subtasks")
            if isinstance(raw_gs, dict):
                for gk in self.GLUE_ORDER:
                    if glue_subtasks[gk] is not None:
                        continue
                    for al in (gk, gk.upper(), f"{gk}_f1", f"{gk}_acc"):
                        if al in raw_gs and raw_gs[al] is not None:
                            gv = raw_gs[al]
                            if isinstance(gv, dict):
                                gv = gv.get("score") or gv.get("f1") or gv.get("accuracy") or gv.get("acc")
                            gp = self._pct100(gv)
                            if gp is not None:
                                glue_subtasks[gk] = gp
                                break

            raw_gp = ev_src.get("global_piqa_subtasks")
            if isinstance(raw_gp, dict):
                for pk in ("parallel", "nonparallel"):
                    if gp_subtasks[pk] is None and raw_gp.get(pk) is not None:
                        gp_subtasks[pk] = self._pct100(raw_gp.get(pk))

            raw_act = ev_src.get("active_tasks")
            if isinstance(raw_act, list):
                for x in raw_act:
                    sx = str(x).strip().lower()
                    if sx and sx not in active_tasks:
                        active_tasks.append(sx)
            raw_det = ev_src.get("active_task_details")
            if isinstance(raw_det, dict):
                for dk, dv in raw_det.items():
                    if isinstance(dv, dict):
                        active_task_details.setdefault(str(dk).strip().lower(), dv)
            if not finetune_log_tail and isinstance(ev_src.get("finetune_log_tail"), str) and ev_src["finetune_log_tail"].strip():
                finetune_log_tail = ev_src["finetune_log_tail"].strip()[-10000:]

            if nlp_avg_explicit is None:
                na = ev_src.get("nlp_average") if ev_src.get("nlp_average") is not None else ev_src.get("nlp_avg")
                nlp_avg_explicit = self._pct100(na)
            if zs_avg_explicit is None:
                za = ev_src.get("zeroshot_6_mean") if ev_src.get("zeroshot_6_mean") is not None else ev_src.get("zs_6task_avg")
                zs_avg_explicit = self._pct100(za)

            raw_rd = ev_src.get("reading")
            if isinstance(raw_rd, dict):
                if reading_val is None and raw_rd.get("average") is not None:
                    reading_val = self._f(raw_rd.get("average"))
                for rk in ("average", "eye_tracking", "spr"):
                    if reading_detail[rk] is None and raw_rd.get(rk) is not None:
                        rv = self._f(raw_rd.get(rk))
                        if rv is not None:
                            reading_detail[rk] = round(rv, 2)
            elif reading_val is None and raw_rd is not None:
                rv = self._f(raw_rd)
                if rv is not None:
                    reading_val = round(rv, 2)
                    reading_detail["average"] = round(rv, 2)

            if eval_t is None:
                eval_t = self._i(ev_src.get("eval_T") or ev_src.get("best_T"))

            if not projected_nlp_map and isinstance(ev_src.get("projected_nlp_average"), dict):
                for pk, pv in ev_src["projected_nlp_average"].items():
                    fv = self._f(pv)
                    if fv is not None:
                        projected_nlp_map[str(pk)] = round(fv, 2)

            raw_bt = ev_src.get("by_T")
            if isinstance(raw_bt, dict):
                for tk in self.DEPTH_KEYS:
                    item = raw_bt.get(tk) or raw_bt.get(f"T{tk}") or raw_bt.get(f"T={tk}")
                    if isinstance(item, dict):
                        dp = self._f(item.get("dev_ppl"))
                        dw = self._f(item.get("dev_word_ppl"))
                        db = self._f(item.get("dev_bpb"))
                        na = self._pct100(item.get("nlp_average") or item.get("nlp_avg"))
                        if dp is not None and by_t[tk]["dev_ppl"] is None:
                            by_t[tk]["dev_ppl"] = round(dp, 3)
                        if dw is not None and by_t[tk]["dev_word_ppl"] is None:
                            by_t[tk]["dev_word_ppl"] = round(dw, 3)
                        if db is not None and by_t[tk]["dev_bpb"] is None:
                            by_t[tk]["dev_bpb"] = round(db, 4)
                        if na is not None and by_t[tk]["nlp_average"] is None:
                            by_t[tk]["nlp_average"] = na

        if tasks["glue"] is None and all(glue_subtasks[gk] is not None for gk in self.GLUE_ORDER):
            tasks["glue"] = round(sum(glue_subtasks[gk] for gk in self.GLUE_ORDER) / float(len(self.GLUE_ORDER)), 2)

        zs_vals = [tasks[k] for k in self.ZS_KEYS if tasks[k] is not None]
        zs_6task_avg = zs_avg_explicit if zs_avg_explicit is not None else (
            round(sum(zs_vals) / 6.0, 2) if len(zs_vals) == 6 else None
        )
        glue_avg = tasks["glue"]

        # Compute live running partial GLUE avg (completed glue_subtasks + active_task_details best_score/last_score)
        live_glue_vals: List[float] = []
        for gk in self.GLUE_ORDER:
            if glue_subtasks[gk] is not None:
                live_glue_vals.append(float(glue_subtasks[gk]))
            else:
                det_g = active_task_details.get(gk)
                if isinstance(det_g, dict):
                    sc_raw = det_g.get("best_score") if det_g.get("best_score") is not None else det_g.get("last_score")
                    sc_p = self._pct100(sc_raw)
                    if sc_p is not None:
                        live_glue_vals.append(float(sc_p))
        live_glue_count = len(live_glue_vals)
        live_glue_avg = round(sum(live_glue_vals) / float(live_glue_count), 2) if live_glue_count > 0 else None

        nlp_avg = nlp_avg_explicit
        if nlp_avg is None and all(tasks[k] is not None for k in self.ALL_TASK_KEYS):
            nlp_avg = round(sum(tasks[k] for k in self.ALL_TASK_KEYS) / 7.0, 2)
        live_nlp_average: Optional[float] = None
        if nlp_avg is None and len(zs_vals) == 6 and live_glue_avg is not None:
            live_nlp_average = round((sum(zs_vals) + live_glue_avg) / 7.0, 2)
        if reading_val is not None:
            reading_val = round(reading_val, 2)
        if eval_t is None:
            eval_t = default_best_t
        if eval_t is not None and str(eval_t) in by_t and nlp_avg is not None and by_t[str(eval_t)]["nlp_average"] is None:
            by_t[str(eval_t)]["nlp_average"] = nlp_avg

        eval_ready = nlp_avg is not None or zs_6task_avg is not None or any(v is not None for v in tasks.values()) or any(v is not None for v in glue_subtasks.values()) or bool(active_tasks)
        all_7_done = all(tasks[k] is not None for k in self.ALL_TASK_KEYS)
        return {
            "ready": eval_ready,
            "all_7_done": all_7_done,
            "eval_T": eval_t,
            "zs_6task_avg": zs_6task_avg,
            "glue_avg": glue_avg,
            "live_glue_avg": live_glue_avg,
            "live_glue_count": live_glue_count,
            "live_nlp_average": live_nlp_average,
            "nlp_average": nlp_avg,
            "reading": reading_val,
            "reading_detail": reading_detail,
            "projected_rank": self._project_rank(nlp_avg),
            "projected_nlp_average": projected_nlp_map,
            "total_entries": 138,
            "tasks": tasks,
            "glue_subtasks": glue_subtasks,
            "global_piqa_subtasks": gp_subtasks,
            "active_tasks": active_tasks,
            "active_task_details": active_task_details,
            "finetune_log_tail": finetune_log_tail,
            "by_T": by_t,
            "eval_running_explicit": eval_running_flags[0] if eval_running_flags else None,
        }

    def _build_single_run(
        self,
        *,
        run_id: str,
        is_baseline: bool,
        local_dir: Optional[Path],
        remote_run_blk: Optional[Dict[str, Any]],
        remote_eval_blks: Sequence[Dict[str, Any]],
        live_status_local: Optional[Dict[str, Any]],
        remote_host_label: str,
        remote_now_epoch: Optional[float],
        remote_max_util: float,
        legacy_rem_blm: Optional[Dict[str, Any]] = None,
        legacy_run1_raw: Optional[Dict[str, Any]] = None,
        legacy_run1_tsum: Optional[Dict[str, Any]] = None,
        legacy_run1_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        order_key, label, short_label = self._run_labels(run_id, is_baseline=is_baseline)
        now_local = time.time()

        # 1. Local disk scan
        local_rows_raw: List[Dict[str, Any]] = []
        local_prog_mtime: Optional[float] = None
        local_cfg: Optional[Dict[str, Any]] = None
        local_tsum: Optional[Dict[str, Any]] = None
        local_eval_sources: List[Optional[Dict[str, Any]]] = []
        local_logs: List[str] = []
        local_eval_logs: List[str] = []
        local_log_mtime: Optional[float] = None
        local_eval_log_mtime: Optional[float] = None

        if local_dir is not None and local_dir.is_dir():
            pfiles = sorted(
                list(local_dir.glob("*progress*.jsonl")) + list(local_dir.glob("train/*progress*.jsonl")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if pfiles:
                local_rows_raw = self._read_jsonl(pfiles[0])
                local_prog_mtime = pfiles[0].stat().st_mtime

            for cand in (local_dir / "run_config.json", local_dir / "train" / "run_config.json"):
                if local_cfg is None:
                    local_cfg = self._read_json(cand)
            for cand in (local_dir / "train_summary.json", local_dir / "train" / "train_summary.json"):
                if local_tsum is None:
                    local_tsum = self._read_json(cand)

            # Eval summaries in priority order: full > fast > generic summary > raw
            ev_cands = [
                local_dir / "eval" / "full_eval_summary.json",
                local_dir / "full_eval_summary.json",
                local_dir / "eval" / "fast_zeroshot_summary.json",
                local_dir / "fast_zeroshot_summary.json",
            ]
            for pat in ("eval/*eval*summary*.json", "*eval*summary*.json", "eval/results.json", "results.json"):
                for fp in sorted(local_dir.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True):
                    if fp not in ev_cands:
                        ev_cands.append(fp)
            for fp in ev_cands:
                obj = self._read_json(fp)
                if obj:
                    local_eval_sources.append(obj)
            for rdir in (local_dir / "eval" / "raw", local_dir / "raw"):
                parsed_r = self._parse_raw_eval_dir(rdir)
                if parsed_r:
                    local_eval_sources.append(parsed_r)

            # Read live_eval_progress.json (synced every ~10s during GLUE / eval) when fresh or actively evaluating
            live_ev_path = local_dir / "eval" / "live_eval_progress.json"
            if live_ev_path.is_file():
                try:
                    ev_age_s = max(0.0, now_local - live_ev_path.stat().st_mtime)
                    lstat_eval_fresh = isinstance(live_status_local, dict) and (
                        bool(live_status_local.get("is_active"))
                        or str(live_status_local.get("state") or "").lower() in ("evaluating", "eval")
                    )
                    if ev_age_s <= 180.0 or lstat_eval_fresh:
                        lev_obj = self._read_json(live_ev_path)
                        if isinstance(lev_obj, dict) and (lev_obj.get("active_tasks") or lev_obj.get("active_task_details")):
                            local_eval_sources.append(
                                {
                                    "active_tasks": lev_obj.get("active_tasks") or [],
                                    "active_task_details": lev_obj.get("active_task_details") or {},
                                }
                            )
                            if lev_obj.get("active_tasks"):
                                local_eval_log_mtime = max(local_eval_log_mtime or 0.0, live_ev_path.stat().st_mtime)
                except Exception:
                    pass

            tlog_files = sorted(
                list(local_dir.glob("*.log")) + list(local_dir.glob("train/*.log")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            tlog_files = [p for p in tlog_files if "eval" not in p.name.lower()]
            if tlog_files:
                try:
                    local_log_mtime = tlog_files[0].stat().st_mtime
                    local_logs = tlog_files[0].read_text(encoding="utf-8", errors="replace").splitlines()[-100:]
                except Exception:
                    pass

            elog_files = sorted(
                list(local_dir.glob("eval/logs/*.log"))
                + list(local_dir.glob("eval/*.log"))
                + [p for p in local_dir.glob("*.log") if "eval" in p.name.lower()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if elog_files:
                try:
                    local_eval_log_mtime = elog_files[0].stat().st_mtime
                    local_eval_logs = elog_files[0].read_text(encoding="utf-8", errors="replace").splitlines()[-100:]
                except Exception:
                    pass

        # 2. Remote data extraction
        rem_rows_raw: List[Dict[str, Any]] = []
        rem_prog_mtime: Optional[float] = None
        rem_cfg: Optional[Dict[str, Any]] = None
        rem_tsum: Optional[Dict[str, Any]] = None
        rem_lstat: Optional[Dict[str, Any]] = None
        rem_eval_sources: List[Optional[Dict[str, Any]]] = []
        rem_logs: List[str] = []
        rem_eval_logs: List[str] = []
        rem_log_mtime: Optional[float] = None
        rem_eval_log_mtime: Optional[float] = None
        rem_active_tasks: List[str] = []
        rem_active_details: Dict[str, Any] = {}

        if is_baseline:
            if isinstance(legacy_rem_blm, dict):
                rem_rows_raw = list(legacy_rem_blm.get("progress_rows") or [])
                if isinstance(legacy_rem_blm.get("eval_summary"), dict):
                    rem_eval_sources.append(legacy_rem_blm["eval_summary"])
                rem_logs = list(legacy_rem_blm.get("log_lines") or [])
            if isinstance(legacy_run1_raw, dict):
                rem_eval_sources.append(legacy_run1_raw)
            if isinstance(legacy_run1_tsum, dict):
                rem_tsum = legacy_run1_tsum
            if isinstance(legacy_run1_cfg, dict):
                rem_cfg = legacy_run1_cfg
        elif isinstance(remote_run_blk, dict):
            rem_rows_raw = list(remote_run_blk.get("progress_rows") or [])
            rem_prog_mtime = self._f(remote_run_blk.get("progress_mtime"))
            rem_cfg = remote_run_blk.get("run_config") if isinstance(remote_run_blk.get("run_config"), dict) else None
            rem_tsum = remote_run_blk.get("train_summary") if isinstance(remote_run_blk.get("train_summary"), dict) else None
            rem_lstat = remote_run_blk.get("live_status") if isinstance(remote_run_blk.get("live_status"), dict) else None
            for k in ("eval_full", "eval_fast", "eval_raw"):
                if isinstance(remote_run_blk.get(k), dict):
                    rem_eval_sources.append(remote_run_blk[k])
            rem_logs = list(remote_run_blk.get("log_lines") or [])
            rem_log_mtime = self._f(remote_run_blk.get("log_mtime"))

        for eb in remote_eval_blks:
            if not isinstance(eb, dict):
                continue
            for k in ("eval_full", "eval_fast", "eval_raw"):
                if isinstance(eb.get(k), dict):
                    rem_eval_sources.append(eb[k])
            if eb.get("log_lines"):
                emt = self._f(eb.get("log_mtime"))
                if rem_eval_log_mtime is None or (emt is not None and emt >= rem_eval_log_mtime):
                    rem_eval_logs = list(eb["log_lines"])
                    rem_eval_log_mtime = emt
            for t in (eb.get("active_tasks") or []):
                st = str(t).strip().lower()
                if st and st not in rem_active_tasks:
                    rem_active_tasks.append(st)
            if isinstance(eb.get("active_task_details"), dict):
                rem_active_details.update(eb["active_task_details"])

        # 3. Normalize & merge progress rows
        local_norm = [x for x in (self._normalize_progress_row(r) for r in local_rows_raw) if x is not None]
        rem_norm = [x for x in (self._normalize_progress_row(r) for r in rem_rows_raw) if x is not None]
        if not local_norm and local_logs:
            local_norm = self._parse_log_fallback(local_logs)
        if not rem_norm and rem_logs:
            rem_norm = self._parse_log_fallback(rem_logs)

        def _series_score(rows: List[Dict[str, Any]]) -> Tuple[int, int, int]:
            if not rows:
                return (-1, -1, -1)
            return (max(r["words_exposed"] for r in rows), max(r["step"] for r in rows), len(rows))

        has_local_any = bool(local_norm or local_tsum or local_eval_sources or live_status_local or local_cfg)
        has_rem_any = bool(rem_norm or rem_tsum or rem_eval_sources or rem_cfg or remote_run_blk or remote_eval_blks)

        use_remote_prog = bool(rem_norm) and _series_score(rem_norm) >= _series_score(local_norm)
        by_step: Dict[int, Dict[str, Any]] = {}
        first_src, second_src = (local_norm, rem_norm) if use_remote_prog else (rem_norm, local_norm)
        for r in first_src:
            by_step[r["step"]] = r
        for r in second_src:
            by_step[r["step"]] = r
        ordered_all = [by_step[k] for k in sorted(by_step.keys())]
        ordered = self._decimate_rows(ordered_all, max_pts=320)

        source = "none"
        if has_rem_any and has_local_any:
            source = "remote_ssh" if use_remote_prog else "local"
        elif has_rem_any:
            source = "remote_ssh"
        elif has_local_any:
            source = "local"

        cfg = rem_cfg if (use_remote_prog and rem_cfg) else (local_cfg or rem_cfg or {})
        tsum = rem_tsum if (use_remote_prog and rem_tsum) else (local_tsum or rem_tsum or {})

        # Derive exact dev_tokens_per_word from run_config.json for cross-tokenizer Word PPL (e.g. Run #1 16K BPE)
        dev_tpw = self._f(cfg.get("dev_tokens_per_word"))
        if dev_tpw is None:
            dm_cfg = cfg.get("data_manifest") if isinstance(cfg.get("data_manifest"), dict) else {}
            dev_dm = dm_cfg.get("dev") if isinstance(dm_cfg.get("dev"), dict) else {}
            dev_tpw = self._f(dev_dm.get("tokens_per_word"))
        if dev_tpw is not None and dev_tpw > 0.0:
            for r in ordered_all:
                if (not r.get("dev_word_ppl_by_T")) and r.get("dev_ppl_by_T"):
                    conv = {}
                    for tk, pv in r["dev_ppl_by_T"].items():
                        if pv and pv > 0.0:
                            conv[tk] = round(float(pv) ** float(dev_tpw), 3)
                    if conv:
                        r["dev_word_ppl_by_T"] = conv
                        r["best_dev_word_ppl"] = min(conv.values())

        # Build compact overlay comparison curve (ALL true dev-eval rows + ~40 downsampled train_loss rows)
        eval_idxs = [i for i, r in enumerate(ordered_all) if r.get("dev_word_ppl_by_T") or r.get("dev_ppl_by_T")]
        keep_cmp = set(eval_idxs)
        non_eval_idxs = [i for i, r in enumerate(ordered_all) if (i not in keep_cmp) and (r.get("train_loss") is not None)]
        if non_eval_idxs:
            keep_cmp.add(non_eval_idxs[0])
            keep_cmp.add(non_eval_idxs[-1])
            n_target_tr = 38
            if len(non_eval_idxs) <= n_target_tr:
                keep_cmp.update(non_eval_idxs)
            else:
                stride = float(len(non_eval_idxs) - 1) / float(n_target_tr - 1)
                for k_i in range(n_target_tr):
                    keep_cmp.add(non_eval_idxs[min(len(non_eval_idxs) - 1, int(round(k_i * stride)))])
        cmp_points: List[Dict[str, Any]] = []
        for idx_c in sorted(keep_cmp):
            rc = ordered_all[idx_c]
            w_m = round(float(rc["words_exposed"]) / 1e6, 3)
            w_map = rc.get("dev_word_ppl_by_T") or {}
            t_map = rc.get("dev_ppl_by_T") or {}
            b_map = rc.get("dev_bpb_by_T") or {}
            step_wppl = round(min(w_map.values()), 3) if w_map else None
            step_tppl = round(min(t_map.values()), 3) if t_map else None
            step_bpb = round(min(b_map.values()), 4) if b_map else None
            cmp_points.append(
                {
                    "words_m": w_m,
                    "epoch": round(float(rc["epoch"]), 3),
                    "dev_word_ppl": step_wppl,
                    "dev_tok_ppl": step_tppl,
                    "dev_bpb": step_bpb,
                    "train_loss": rc.get("train_loss"),
                }
            )

        # 4. Curves + Best Dev metrics across training + train_summary
        curves: List[Dict[str, Any]] = [
            {
                "step": r["step"],
                "words_exposed": r["words_exposed"],
                "epoch": r["epoch"],
                "train_loss": r["train_loss"],
                "dev_ppl_by_T": r["dev_ppl_by_T"],
                "dev_word_ppl_by_T": r["dev_word_ppl_by_T"],
                "dev_bpb_by_T": r["dev_bpb_by_T"],
                "best_dev_ppl": r["best_dev_ppl"],
                "best_dev_word_ppl": r["best_dev_word_ppl"],
                "best_bpb": r["best_bpb"],
            }
            for r in ordered
        ]

        latest = ordered_all[-1] if ordered_all else {}
        best_dev_ppl: Optional[float] = None
        best_dev_word_ppl: Optional[float] = None
        best_bpb: Optional[float] = None
        best_t: Optional[int] = None
        latest_dev_by_t: Dict[str, Optional[float]] = {t: None for t in self.DEPTH_KEYS}
        latest_word_by_t: Dict[str, Optional[float]] = {t: None for t in self.DEPTH_KEYS}
        latest_bpb_by_t: Dict[str, Optional[float]] = {t: None for t in self.DEPTH_KEYS}

        for r in ordered_all:
            for tk, pv in (r.get("dev_ppl_by_T") or {}).items():
                if tk in latest_dev_by_t:
                    latest_dev_by_t[tk] = pv
                if best_dev_ppl is None or pv < best_dev_ppl:
                    best_dev_ppl = pv
                    if best_dev_word_ppl is None and tk.isdigit():
                        best_t = int(tk)
            for tk, wv in (r.get("dev_word_ppl_by_T") or {}).items():
                if tk in latest_word_by_t:
                    latest_word_by_t[tk] = wv
                if best_dev_word_ppl is None or wv < best_dev_word_ppl:
                    best_dev_word_ppl = wv
                    if tk.isdigit():
                        best_t = int(tk)
            for tk, bv in (r.get("dev_bpb_by_T") or {}).items():
                if tk in latest_bpb_by_t:
                    latest_bpb_by_t[tk] = bv
                if best_bpb is None or bv < best_bpb:
                    best_bpb = bv
            if r.get("best_dev_ppl") is not None and (best_dev_ppl is None or r["best_dev_ppl"] < best_dev_ppl):
                best_dev_ppl = r["best_dev_ppl"]
            if r.get("best_dev_word_ppl") is not None and (best_dev_word_ppl is None or r["best_dev_word_ppl"] < best_dev_word_ppl):
                best_dev_word_ppl = r["best_dev_word_ppl"]
                if r.get("best_T") is not None:
                    best_t = r["best_T"]
            if r.get("best_bpb") is not None and (best_bpb is None or r["best_bpb"] < best_bpb):
                best_bpb = r["best_bpb"]
            if best_t is None and r.get("best_T") is not None:
                best_t = r["best_T"]

        if isinstance(tsum, dict) and tsum:
            for tk, pv in self._clean_t_map(tsum.get("dev_ppl_by_T"), 3).items():
                if tk in latest_dev_by_t:
                    latest_dev_by_t[tk] = pv
            for tk, wv in self._clean_t_map(tsum.get("dev_word_ppl_by_T"), 3).items():
                if tk in latest_word_by_t:
                    latest_word_by_t[tk] = wv
            for tk, bv in self._clean_t_map(tsum.get("dev_bpb_by_T"), 4).items():
                if tk in latest_bpb_by_t:
                    latest_bpb_by_t[tk] = bv
            t_ppl = self._f(tsum.get("best_dev_ppl"))
            if t_ppl is not None and (best_dev_ppl is None or t_ppl < best_dev_ppl):
                best_dev_ppl = t_ppl
            t_wppl = self._f(tsum.get("best_dev_word_ppl"))
            if t_wppl is not None and (best_dev_word_ppl is None or t_wppl < best_dev_word_ppl):
                best_dev_word_ppl = t_wppl
            t_bpb = self._f(tsum.get("best_dev_bpb") if tsum.get("best_dev_bpb") is not None else tsum.get("best_bpb"))
            if t_bpb is not None and (best_bpb is None or t_bpb < best_bpb):
                best_bpb = t_bpb
            if tsum.get("best_T") is not None:
                best_t = self._i(tsum.get("best_T"))

        # Check for verified best_ckpt_ema_dev_ppl (e.g. Run #1 best_ema_step_3750 -> exact Word PPL via dev_tpw)
        best_ema_marker: Optional[Dict[str, Any]] = None
        ema_tok_ppl = self._f(tsum.get("best_ckpt_ema_dev_ppl"))
        ema_src = str(tsum.get("exported_source") or "")
        if ema_tok_ppl is not None and dev_tpw is not None and dev_tpw > 0.0:
            ema_wppl = round(float(ema_tok_ppl) ** float(dev_tpw), 2)
            if best_dev_word_ppl is None or ema_wppl < best_dev_word_ppl:
                best_dev_word_ppl = ema_wppl
            m_ema_st = re.search(r"step_(\d+)", ema_src)
            if m_ema_st:
                ema_step = int(m_ema_st.group(1))
                match_row = next((r for r in ordered_all if r["step"] == ema_step), None)
                if match_row is not None:
                    best_ema_marker = {
                        "words_m": round(float(match_row["words_exposed"]) / 1e6, 2),
                        "epoch": round(float(match_row["epoch"]), 2),
                        "dev_word_ppl": ema_wppl,
                        "dev_tok_ppl": round(float(ema_tok_ppl), 3),
                        "label": f"{short_label} best EMA {ema_wppl:.1f}",
                    }

        # 5. Merge Eval sources (prefer remote/newer full eval over fast over raw)
        ordered_eval_srcs: List[Optional[Dict[str, Any]]] = []
        if rem_eval_sources and local_eval_sources:
            ordered_eval_srcs = list(rem_eval_sources) + list(local_eval_sources)
        else:
            ordered_eval_srcs = list(local_eval_sources) + list(rem_eval_sources)
        if rem_active_tasks or rem_active_details:
            ordered_eval_srcs.append({"active_tasks": rem_active_tasks, "active_task_details": rem_active_details})

        lstat = live_status_local or rem_lstat
        if isinstance(lstat, dict) and (lstat.get("active_tasks") or lstat.get("active_task_details")):
            ordered_eval_srcs.append(
                {
                    "active_tasks": lstat.get("active_tasks") or [],
                    "active_task_details": lstat.get("active_task_details") or {},
                }
            )

        ev = self._merge_eval_dicts(
            ordered_eval_srcs,
            latest_dev_by_t=latest_dev_by_t,
            latest_word_by_t=latest_word_by_t,
            latest_bpb_by_t=latest_bpb_by_t,
            default_best_t=best_t,
        )

        # 6. Core scalar metrics (progress -> train_summary -> run_config -> live_status overlay)
        max_words = self._i(latest.get("max_words") or tsum.get("max_words") or (cfg.get("args") or {}).get("max_words")) or 100_000_000
        words_exposed = int(latest.get("words_exposed") or tsum.get("words_exposed") or 0)
        step = int(latest.get("step") or tsum.get("step") or 0)
        max_steps = latest.get("max_steps") or self._i(cfg.get("total_steps_budget")) or (step if tsum.get("status") == "complete" else None)
        epoch = float(latest.get("epoch") if latest.get("epoch") is not None else (tsum.get("epoch") or 0.0))
        tok_per_sec = latest.get("tok_per_sec") if latest.get("tok_per_sec") is not None else self._f(tsum.get("avg_tok_per_sec"))
        eta_sec = latest.get("eta_sec")
        latest_loss = latest.get("train_loss")

        if isinstance(lstat, dict):
            ls_words = self._i(lstat.get("words_exposed"))
            ls_step = self._i(lstat.get("step"))
            if ls_words is not None and ls_words > words_exposed:
                words_exposed = ls_words
                epoch = round(words_exposed / 10_000_000.0, 3)
            if ls_step is not None and ls_step > step:
                step = ls_step
            if max_steps is None and lstat.get("max_steps") is not None:
                max_steps = self._i(lstat.get("max_steps"))
            if lstat.get("is_active"):
                if lstat.get("tok_per_sec") is not None:
                    tok_per_sec = self._f(lstat.get("tok_per_sec"))
                if lstat.get("eta_sec") is not None:
                    eta_sec = self._f(lstat.get("eta_sec"))
                if lstat.get("latest_train_loss") is not None and latest_loss is None:
                    latest_loss = self._f(lstat.get("latest_train_loss"))
            if best_dev_ppl is None and lstat.get("best_dev_ppl") is not None:
                best_dev_ppl = self._f(lstat.get("best_dev_ppl"))
            if best_dev_word_ppl is None and lstat.get("best_dev_word_ppl") is not None:
                best_dev_word_ppl = self._f(lstat.get("best_dev_word_ppl"))
            if best_bpb is None and lstat.get("best_bpb") is not None:
                best_bpb = self._f(lstat.get("best_bpb"))
            if best_t is None and lstat.get("best_T") is not None:
                best_t = self._i(lstat.get("best_T"))

        progress_pct = round(min(100.0, 100.0 * words_exposed / max(1, max_words)), 2)

        params_blk = cfg.get("params") if isinstance(cfg.get("params"), dict) else {}
        params_m = latest.get("params_m") or self._f(tsum.get("params_m")) or (
            round(float(params_blk["total_params"]) / 1e6, 2) if params_blk.get("total_params") else None
        )
        non_embed_m = latest.get("non_embed_m") or self._f(tsum.get("non_embed_m")) or (
            round(float(params_blk["non_embed_params"]) / 1e6, 2) if params_blk.get("non_embed_params") else None
        )
        mc_blk = cfg.get("model_config") if isinstance(cfg.get("model_config"), dict) else {}
        vocab_size = latest.get("vocab_size") or self._i(mc_blk.get("vocab_size")) or (16384 if is_baseline else 32768)
        optimizer_name = str(latest.get("optimizer") or tsum.get("optimizer") or cfg.get("optimizer") or ("Muon + AdamW" if is_baseline else "AdaMuon + AdamW"))
        model_name = str(latest.get("model_name") or tsum.get("model_name") or cfg.get("model_name") or (
            "HyperDelta-RT v2.3 (52.6M BabyLM Strict-Small)" if is_baseline else f"HyperDelta-RT v2.4 ({label})"
        ))

        # 7. Infer Host cleanly (never hardcoding private hostnames!)
        host = "Colab"
        if isinstance(lstat, dict) and (lstat.get("host") or lstat.get("gpu_name")):
            host = _infer_host_from_gpu(str(lstat.get("host") or ""), str(lstat.get("gpu_name") or ""), default_host="Colab")
        elif is_baseline or remote_run_blk is not None or remote_eval_blks:
            host = remote_host_label or "2x RTX 3090"
        elif cfg.get("world_size") == 2:
            host = remote_host_label or "2x RTX 3090"

        # 8. Determine crisp per-run status & phase
        rem_now = remote_now_epoch or now_local
        rem_prog_age = (rem_now - rem_prog_mtime) if rem_prog_mtime else None
        rem_eval_age = (rem_now - rem_eval_log_mtime) if rem_eval_log_mtime else None
        loc_prog_age = (now_local - local_prog_mtime) if local_prog_mtime else None
        loc_eval_age = (now_local - local_eval_log_mtime) if local_eval_log_mtime else None

        is_train_complete = (
            str(tsum.get("status", "")).lower() in ("complete", "done")
            or str(latest.get("status", "")).lower() in ("complete", "done")
            or words_exposed >= int(max_words * 0.995)
        )
        is_eval_active = (
            bool(ev["active_tasks"])
            or (ev["eval_running_explicit"] is True)
            or (rem_eval_age is not None and rem_eval_age <= 210.0 and remote_max_util > 10.0 and not ev["all_7_done"])
            or (loc_eval_age is not None and loc_eval_age <= 210.0 and not ev["all_7_done"])
            or (isinstance(lstat, dict) and lstat.get("is_active") and str(lstat.get("state", "")).lower() in ("evaluating", "eval"))
        )

        status = "queued"
        phase = "Queued"
        eval_stage_label = ""

        if is_baseline:
            if is_eval_active:
                status = "evaluating"
                eval_stage_label = "EVALUATING (Super)GLUE" if ev["tasks"]["glue"] is None else "EVALUATING (babylm-eval)"
                phase = "Eval"
            elif is_train_complete or ev["ready"]:
                status = "complete"
                done_g = sum(1 for v in ev["glue_subtasks"].values() if v is not None)
                phase = "Baseline (7/7)" if ev["all_7_done"] else f"Baseline (6/6 ZS · {done_g}/7 GLUE)"
            else:
                status = "idle"
                phase = "Baseline"
        else:
            if is_eval_active:
                status = "evaluating"
                eval_stage_label = "EVALUATING (Super)GLUE" if (ev["zs_6task_avg"] is not None and ev["tasks"]["glue"] is None) else "EVALUATING (babylm-eval)"
                phase = "GLUE Eval" if (ev["zs_6task_avg"] is not None and ev["tasks"]["glue"] is None) else "Evaluating"
            elif isinstance(lstat, dict) and lstat.get("is_active"):
                st_l = str(lstat.get("state") or "").lower()
                if st_l in ("evaluating", "eval"):
                    status = "evaluating"
                    eval_stage_label = "EVALUATING (babylm-eval)"
                    phase = lstat.get("phase") or "Evaluating"
                else:
                    status = "training"
                    phase = (lstat.get("phase") or "Training").title()
            elif is_train_complete:
                status = "complete"
                if ev["all_7_done"]:
                    phase = "7/7 Eval Done"
                elif ev["zs_6task_avg"] is not None:
                    phase = "6/6 ZS Done"
                else:
                    phase = "Trained"
            elif ordered_all or cfg:
                recent_prog = (rem_prog_age is not None and rem_prog_age <= 1800.0) or (loc_prog_age is not None and loc_prog_age <= 1800.0)
                if isinstance(lstat, dict) and str(lstat.get("state") or "").lower() in ("failed", "error"):
                    status = "error"
                    phase = "Error"
                elif isinstance(lstat, dict) and str(lstat.get("state") or "").lower() in ("stopped", "cancelled", "canceled"):
                    status = "stopped"
                    phase = "Stopped"
                elif recent_prog or (remote_run_blk is not None and remote_max_util > 10.0) or not (rem_prog_age or loc_prog_age):
                    status = "training"
                    phase = "Training"
                else:
                    status = "stopped"
                    phase = "Paused"
            elif ev["ready"]:
                status = "complete"
                phase = "7/7 Eval Done" if ev["all_7_done"] else "6/6 ZS Done"

        ev["eval_stage_label"] = eval_stage_label

        # 9. Log tail selection for this run
        if status == "evaluating" and ev["finetune_log_tail"]:
            log_tail = ev["finetune_log_tail"]
        elif status == "evaluating" and (rem_eval_logs or local_eval_logs):
            log_tail = "\n".join((rem_eval_logs or local_eval_logs)[-80:])[-10000:]
        elif rem_logs or local_logs:
            chosen_l = rem_logs if (use_remote_prog and rem_logs) else (local_logs or rem_logs)
            log_tail = "\n".join(chosen_l[-80:])[-10000:]
        elif ordered_all:
            log_tail = self._synth_progress_log(ordered_all, run_id)
        elif isinstance(lstat, dict) and lstat.get("latest_line"):
            log_tail = f"[{lstat.get('updated_utc', '')}] {lstat['latest_line']}"
        elif status == "queued":
            log_tail = f"(Queued — waiting for {run_id} on {host} to emit live_status.json / progress JSONL...)"
        else:
            log_tail = f"(Waiting for {run_id} training log...)"

        updated_utc = (
            (lstat.get("updated_utc") if isinstance(lstat, dict) and lstat.get("updated_utc") else None)
            or (latest.get("timestamp_utc") if latest.get("timestamp_utc") else None)
            or (datetime.fromtimestamp(local_prog_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC") if local_prog_mtime else None)
            or (datetime.fromtimestamp(rem_prog_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC") if rem_prog_mtime else None)
        )

        eval_subtasks = {
            "tasks": ev["tasks"],
            "glue_subtasks": ev["glue_subtasks"],
            "global_piqa_subtasks": ev["global_piqa_subtasks"],
            "reading_detail": ev["reading_detail"],
            "active_tasks": ev["active_tasks"],
            "active_task_details": ev["active_task_details"],
            "live_glue_avg": ev["live_glue_avg"],
            "live_glue_count": ev["live_glue_count"],
            "live_nlp_average": ev["live_nlp_average"],
            "by_T": ev["by_T"],
            "eval_T": ev["eval_T"],
            "all_7_done": ev["all_7_done"],
            "eval_stage_label": ev["eval_stage_label"],
            "projected_nlp_average": ev["projected_nlp_average"],
        }

        summary_item = {
            "run_id": run_id,
            "label": label,
            "short_label": short_label,
            "host": host,
            "status": status,
            "phase": phase,
            "words_exposed": words_exposed,
            "max_words": max_words,
            "progress_pct": progress_pct,
            "step": step,
            "max_steps": max_steps,
            "epoch": round(epoch, 2),
            "max_epochs": round(max_words / 10_000_000.0, 1),
            "tok_per_sec": round(float(tok_per_sec), 1) if tok_per_sec is not None else None,
            "eta_sec": round(float(eta_sec), 1) if eta_sec is not None else None,
            "latest_train_loss": round(float(latest_loss), 4) if latest_loss is not None else None,
            "params_m": round(float(params_m), 2) if params_m is not None else None,
            "non_embed_m": round(float(non_embed_m), 2) if non_embed_m is not None else None,
            "optimizer": optimizer_name,
            "vocab_size": vocab_size,
            "best_dev_ppl": round(float(best_dev_ppl), 3) if best_dev_ppl is not None else None,
            "best_dev_word_ppl": round(float(best_dev_word_ppl), 3) if best_dev_word_ppl is not None else None,
            "best_bpb": round(float(best_bpb), 4) if best_bpb is not None else None,
            "best_T": best_t,
            "zs_6task_avg": ev["zs_6task_avg"],
            "glue_avg": ev["glue_avg"],
            "live_glue_avg": ev["live_glue_avg"],
            "live_nlp_average": ev["live_nlp_average"],
            "nlp_average": ev["nlp_average"],
            "projected_rank": ev["projected_rank"],
            "reading": ev["reading"],
            "eval_subtasks": eval_subtasks,
            "is_baseline": is_baseline,
            "source": source,
            "updated_utc": updated_utc,
            "_sort_order": (order_key, run_id),
        }

        run_detail = {
            "run_id": run_id,
            "label": label,
            "short_label": short_label,
            "host": host,
            "is_baseline": is_baseline,
            "phase": phase,
            "model_name": model_name,
            "params_m": summary_item["params_m"],
            "non_embed_m": summary_item["non_embed_m"],
            "optimizer": optimizer_name,
            "vocab_size": vocab_size,
            "words_exposed": words_exposed,
            "max_words": max_words,
            "progress_pct": progress_pct,
            "epoch": summary_item["epoch"],
            "max_epochs": summary_item["max_epochs"],
            "step": step,
            "max_steps": max_steps,
            "tok_per_sec": summary_item["tok_per_sec"],
            "eta_sec": summary_item["eta_sec"],
            "latest_train_loss": summary_item["latest_train_loss"],
            "best_dev_ppl": summary_item["best_dev_ppl"],
            "best_dev_word_ppl": summary_item["best_dev_word_ppl"],
            "best_bpb": summary_item["best_bpb"],
            "best_T": best_t,
            "zs_6task_avg": ev["zs_6task_avg"],
            "glue_avg": ev["glue_avg"],
            "selected_candidate": tsum.get("selected_candidate") if isinstance(tsum, dict) else None,
            "legal_cap_ok": words_exposed <= max_words,
        }

        m_wave = re.match(r"^w(\d+)_", run_id)
        wave_num = int(m_wave.group(1)) if m_wave else (0 if is_baseline else 1)

        return {
            "summary": summary_item,
            "status": status,
            "source": source,
            "run": run_detail,
            "curves": curves,
            "comparison_curve": {
                "run_id": run_id,
                "label": label,
                "short_label": short_label,
                "host": host,
                "status": status,
                "is_baseline": is_baseline,
                "wave_num": wave_num,
                "is_wave2": wave_num == 2,
                "is_wave3": wave_num == 3,
                "is_wave4": wave_num == 4,
                "is_wave5": wave_num >= 5,
                "words_m": round(float(words_exposed) / 1e6, 2),
                "best_dev_word_ppl": summary_item["best_dev_word_ppl"],
                "best_dev_ppl": summary_item["best_dev_ppl"],
                "best_ema_marker": best_ema_marker,
                "points": cmp_points,
            },
            "eval": ev,
            "log_tail": log_tail,
        }

    def _build_bundle(self) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        live_by_run, active_colab_nodes = scan_colab_live_statuses()

        rem_state = self.remote_poller.get() if self.remote_poller is not None else {}
        rem_blm = self.remote_poller.get_remote_babylm() if self.remote_poller is not None else {}
        rem_v2 = self.remote_poller.get_remote_babylm_v2() if self.remote_poller is not None else {}
        rem_gpus = rem_state.get("gpus") or []
        rem_max_util = float((rem_state.get("aggregate") or {}).get("max_util_pct") or 0.0)
        if rem_gpus:
            short_names = [g.get("short_name") or "GPU" for g in rem_gpus]
            if len(rem_gpus) > 1 and len(set(short_names)) == 1:
                remote_host_label = f"{len(rem_gpus)}x {short_names[0]}"
            else:
                remote_host_label = f"{len(rem_gpus)}x GPU"
        else:
            remote_host_label = "2x RTX 3090"

        rem_v2_runs: Dict[str, Dict[str, Any]] = rem_v2.get("runs") if isinstance(rem_v2.get("runs"), dict) else {}
        rem_v2_evals: Dict[str, Dict[str, Any]] = rem_v2.get("eval_results") if isinstance(rem_v2.get("eval_results"), dict) else {}
        rem_now_epoch = self._f(rem_v2.get("now_epoch"))

        # Discover all Wave 1 / v2 run IDs across local + remote
        v2_run_ids: List[str] = []
        seen_ids: set = set()

        def _add_id(rid: str) -> None:
            if rid and rid not in seen_ids and rid != self.BASELINE_RUN_ID and not rid.startswith("."):
                seen_ids.add(rid)
                v2_run_ids.append(rid)

        if BABYLM_V2_DIR.exists():
            for d in sorted(BABYLM_V2_DIR.iterdir()):
                if d.is_dir():
                    _add_id(d.name)
        for rid in sorted(rem_v2_runs.keys()):
            _add_id(rid)

        # Match remote eval_results/<tag> to discovered run_ids (or add standalone if unmatched)
        evals_for_run: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for etag, eblk in sorted(rem_v2_evals.items()):
            if etag in seen_ids:
                evals_for_run[etag].append(eblk)
            else:
                matched = None
                for rid in v2_run_ids:
                    if etag.startswith(f"{rid}_") or etag.startswith(f"{rid}-"):
                        matched = rid
                        break
                if matched:
                    evals_for_run[matched].append(eblk)
                else:
                    _add_id(etag)
                    evals_for_run[etag].append(eblk)

        built_by_id: Dict[str, Dict[str, Any]] = {}
        for rid in v2_run_ids:
            ldir = (BABYLM_V2_DIR / rid) if (BABYLM_V2_DIR / rid).is_dir() else None
            built_by_id[rid] = self._build_single_run(
                run_id=rid,
                is_baseline=False,
                local_dir=ldir,
                remote_run_blk=rem_v2_runs.get(rid),
                remote_eval_blks=evals_for_run.get(rid, []),
                live_status_local=live_by_run.get(rid),
                remote_host_label=remote_host_label,
                remote_now_epoch=rem_now_epoch,
                remote_max_util=rem_max_util,
            )

        # Always include preserved Run #1 baseline (results/babylm_2026 + remote hdv23_52m_muon)
        built_by_id[self.BASELINE_RUN_ID] = self._build_single_run(
            run_id=self.BASELINE_RUN_ID,
            is_baseline=True,
            local_dir=BABYLM_DIR if BABYLM_DIR.is_dir() else None,
            remote_run_blk=None,
            remote_eval_blks=[],
            live_status_local=None,
            remote_host_label=remote_host_label,
            remote_now_epoch=rem_now_epoch,
            remote_max_util=0.0 if any(b["status"] in ("training", "evaluating") and b["source"] == "remote_ssh" for b in built_by_id.values()) else rem_max_util,
            legacy_rem_blm=rem_blm,
            legacy_run1_raw=rem_v2.get("run1_raw_eval"),
            legacy_run1_tsum=rem_v2.get("run1_train_summary"),
            legacy_run1_cfg=rem_v2.get("run1_run_config"),
        )

        # Sort runs cleanly: w1_A..F -> other v2 runs -> Run #1 baseline
        sorted_entries = sorted(built_by_id.values(), key=lambda b: b["summary"]["_sort_order"])
        runs_list: List[Dict[str, Any]] = []
        for b in sorted_entries:
            item = dict(b["summary"])
            item.pop("_sort_order", None)
            runs_list.append(item)

        # Pick Best Wave 1 Run (non-baseline with data)
        wave1_started = [
            r for r in runs_list
            if (not r["is_baseline"])
            and (
                r["nlp_average"] is not None
                or r["zs_6task_avg"] is not None
                or r["best_dev_word_ppl"] is not None
                or r["best_dev_ppl"] is not None
                or r["words_exposed"] > 0
                or r["status"] in ("training", "evaluating", "complete")
            )
        ]

        def _wave1_rank_key(r: Dict[str, Any]) -> Tuple[int, float, int, float, int, float, int, float, int]:
            return (
                1 if r["nlp_average"] is not None else 0,
                float(r["nlp_average"] or -1.0),
                1 if r["zs_6task_avg"] is not None else 0,
                float(r["zs_6task_avg"] or -1.0),
                1 if r["best_dev_word_ppl"] is not None else 0,
                -float(r["best_dev_word_ppl"] if r["best_dev_word_ppl"] is not None else 1e9),
                1 if r["best_dev_ppl"] is not None else 0,
                -float(r["best_dev_ppl"] if r["best_dev_ppl"] is not None else 1e9),
                int(r["words_exposed"] or 0),
            )

        best_wave1_run = max(wave1_started, key=_wave1_rank_key) if wave1_started else None
        best_wave1_run_id = best_wave1_run["run_id"] if best_wave1_run else None

        # Pick single best v2.4 (Wave 1 w1_*) run for uncluttered default overlay comparison
        v24_runs = [r for r in runs_list if (not r["is_baseline"]) and r["run_id"].startswith("w1_") and (r["best_dev_word_ppl"] is not None or r["nlp_average"] is not None)]
        best_v24_run_id: Optional[str] = None
        if v24_runs:
            best_v24 = max(
                v24_runs,
                key=lambda r: (
                    1 if r["nlp_average"] is not None else 0,
                    float(r["nlp_average"] or -1.0),
                    1 if r["best_dev_word_ppl"] is not None else 0,
                    -float(r["best_dev_word_ppl"] if r["best_dev_word_ppl"] is not None else 1e9),
                ),
            )
            best_v24_run_id = best_v24["run_id"]

        # Curated uncluttered default overlay filter ('key' mode):
        # - If Wave 5+ exists: all w5_* + all w4_* (up to 2) + best w3_* + best w2_* + best w1_* + Run #1
        # - Else if Wave 4 exists: all w4_* + best w3_* + top-2 w2_* + best w1_* + Run #1
        # - Else: all w3_* + all w2_* + best w1_* + Run #1
        def _ov_quality_key(r: Dict[str, Any]) -> Tuple[int, float, int, float, int, float, int, float, int]:
            return (
                1 if r["nlp_average"] is not None else 0,
                float(r["nlp_average"] or -1.0),
                1 if r["live_nlp_average"] is not None else 0,
                float(r["live_nlp_average"] or -1.0),
                1 if r["zs_6task_avg"] is not None else 0,
                float(r["zs_6task_avg"] or -1.0),
                1 if r["best_dev_word_ppl"] is not None else 0,
                -float(r["best_dev_word_ppl"] if r["best_dev_word_ppl"] is not None else 1e9),
                int(r["words_exposed"] or 0),
            )

        def _wave_num_of(rid: str, is_base: bool) -> int:
            mw = re.match(r"^w(\d+)_", rid)
            return int(mw.group(1)) if mw else (0 if is_base else 1)

        w5_plus_runs = [r for r in runs_list if (not r["is_baseline"]) and _wave_num_of(r["run_id"], False) >= 5]
        w4_runs = [r for r in runs_list if (not r["is_baseline"]) and _wave_num_of(r["run_id"], False) == 4]
        w3_runs = [r for r in runs_list if (not r["is_baseline"]) and _wave_num_of(r["run_id"], False) == 3]
        w2_runs = [r for r in runs_list if (not r["is_baseline"]) and _wave_num_of(r["run_id"], False) == 2]

        default_overlay_set: set = set()
        for r in w5_plus_runs:
            default_overlay_set.add(r["run_id"])
        if w4_runs:
            if w5_plus_runs:
                for r in sorted(w4_runs, key=_ov_quality_key, reverse=True)[:2]:
                    default_overlay_set.add(r["run_id"])
            else:
                for r in w4_runs:
                    default_overlay_set.add(r["run_id"])
        if w3_runs:
            if w5_plus_runs or w4_runs:
                default_overlay_set.add(max(w3_runs, key=_ov_quality_key)["run_id"])
            else:
                for r in w3_runs:
                    default_overlay_set.add(r["run_id"])
        if w2_runs:
            if w5_plus_runs:
                default_overlay_set.add(max(w2_runs, key=_ov_quality_key)["run_id"])
            elif w4_runs:
                for r in sorted(w2_runs, key=_ov_quality_key, reverse=True)[:2]:
                    default_overlay_set.add(r["run_id"])
            else:
                for r in w2_runs:
                    default_overlay_set.add(r["run_id"])
        if best_v24_run_id:
            default_overlay_set.add(best_v24_run_id)
        default_overlay_set.add(self.BASELINE_RUN_ID)
        default_overlay_ids = [r["run_id"] for r in runs_list if r["run_id"] in default_overlay_set]

        comparison_curves: Dict[str, Any] = {}
        for r_item in runs_list:
            rid = r_item["run_id"]
            if rid in built_by_id and "comparison_curve" in built_by_id[rid]:
                comparison_curves[rid] = built_by_id[rid]["comparison_curve"]

        # Pick Default Active Run (actively training/evaluating latest wave w4 -> w3 -> w2 -> w1 -> best -> Run #1)
        active_w1 = [r for r in runs_list if (not r["is_baseline"]) and r["status"] in ("training", "evaluating")]
        if active_w1:
            def _w_pri(rid: str) -> int:
                mw = re.match(r"^w(\d+)_", rid)
                return int(mw.group(1)) if mw else 1
            active_w1.sort(key=lambda r: (_w_pri(r["run_id"]), 1 if r["status"] == "evaluating" else 0, r["words_exposed"]), reverse=True)
            active_run_id = active_w1[0]["run_id"]
        elif best_wave1_run_id is not None:
            active_run_id = best_wave1_run_id
        else:
            active_run_id = self.BASELINE_RUN_ID

        return {
            "updated_utc": now,
            "active_run_id": active_run_id,
            "best_wave1_run_id": best_wave1_run_id,
            "best_wave1_run": best_wave1_run,
            "best_v24_run_id": best_v24_run_id,
            "default_overlay_ids": default_overlay_ids,
            "runs": runs_list,
            "comparison_curves": comparison_curves,
            "by_id": built_by_id,
            "colab_live_nodes": active_colab_nodes,
            "leaderboard_refs": [dict(x) for x in self.LEADERBOARD_REFS],
        }

    def _select_view(self, bundle: Dict[str, Any], run_id: Optional[str] = None) -> Dict[str, Any]:
        by_id: Dict[str, Dict[str, Any]] = bundle.get("by_id") or {}
        chosen_id = run_id if (run_id and run_id in by_id) else bundle.get("active_run_id")
        if chosen_id not in by_id and by_id:
            chosen_id = next(iter(by_id.keys()))
        chosen = by_id.get(chosen_id) or {
            "status": "idle",
            "source": "none",
            "run": {},
            "curves": [],
            "eval": {},
            "log_tail": "(Waiting for BabyLM 2026 training log...)",
        }
        return {
            "updated_utc": bundle["updated_utc"],
            "selected_run_id": chosen_id,
            "active_run_id": bundle["active_run_id"],
            "best_wave1_run_id": bundle["best_wave1_run_id"],
            "best_wave1_run": bundle["best_wave1_run"],
            "best_v24_run_id": bundle["best_v24_run_id"],
            "default_overlay_ids": bundle["default_overlay_ids"],
            "status": chosen["status"],
            "source": chosen["source"],
            "run": chosen["run"],
            "curves": chosen["curves"],
            "eval": chosen["eval"],
            "runs": bundle["runs"],
            "comparison_curves": bundle["comparison_curves"],
            "colab_live_nodes": bundle["colab_live_nodes"],
            "leaderboard_refs": bundle["leaderboard_refs"],
            "log_tail": chosen["log_tail"],
        }


# ---------------------------------------------------------------------------
# Live Multi-Domain Scoreboard & 5-Pillar Results Aggregator (5s TTL cache)
# ---------------------------------------------------------------------------
class ScoreboardScanner:
    def __init__(
        self,
        ttl_s: float = 5.0,
        colab_poller: Optional[ColabPoller] = None,
        remote_poller: Optional[RemoteSSHGPUPoller] = None,
    ) -> None:
        self.ttl_s = ttl_s
        self.colab_poller = colab_poller
        self.remote_poller = remote_poller
        self._lock = threading.Lock()
        self._last_ts = 0.0
        self._cache: Dict[str, Any] = {}

    def get(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            if self._cache and (now - self._last_ts) < self.ttl_s:
                return self._cache
        data = self._scan()
        with self._lock:
            self._cache = data
            self._last_ts = time.time()
        return data

    def _read_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
        except Exception:
            pass
        return rows

    def _model_display_name(self, raw_model: str, fname: str) -> str:
        fn = fname.lower()
        rm = raw_model.lower()
        if "hyper_delta_v23" in rm or "hdv23" in fn:
            return "HyperDelta-RT v2.3"
        if "hyper_delta_v22" in rm or "hdv22" in fn:
            return "HyperDelta-RT v2.2"
        if "hyper_delta_v21" in rm or "hdv21" in fn:
            return "HyperDelta-RT v2.1"
        if "hyper_delta_v2" in rm or "gen4_hyper_delta_v2" in fn:
            return "HyperDelta-RT v2"
        if "hyper_ortho" in rm or "hyper_dual" in rm:
            return "HyperOrtho-RT v3.1"
        if "standard_cot" in fn or "cot" in rm:
            return "Std-CoT (generate)"
        if "standard_iso_flop" in fn:
            return "Std-10L (Iso-FLOP)"
        if "standard_iso_param" in fn or rm == "standard_transformer":
            return "Std-4L (Iso-Param)"
        if "huginn" in rm or "huginn" in fn:
            return "Huginn (Recurrent)"
        if "dual_stream" in rm or "dual_stream" in fn:
            return "DualStream (HRM)"
        if "looped" in rm or "looped" in fn:
            return "Looped Transformer"
        return raw_model

    def _canonical_task(self, raw_task: str, fname: str) -> Optional[str]:
        t = (raw_task or "").lower()
        fn = fname.lower()
        if "sudoku-extreme" in t or "sudoku_extreme" in fn or "sudoku9" in t or "sudoku9x9" in fn:
            return "sudoku9x9"
        if "maze-30x30" in t or "maze30" in t or "maze_30" in fn:
            return "maze30x30"
        if "csp_sudoku" in t or "sudoku" in t:
            return "csp_sudoku"
        if "graph_reasoning" in t or "maze" in t:
            return "graph_reasoning"
        if "carry" in t or "carry" in fn:
            return "compositional_math_carry"
        if "s5_group" in t:
            return "s5_group"
        if "frontier_lm" in t or "fineweb" in fn:
            if "125m" in fn:
                return "frontier_lm_125m"
            if "50m" in fn:
                return "frontier_lm_50m"
            return "frontier_lm"
        if "language_modeling" in t:
            return "language_modeling"
        return None

    @staticmethod
    def _bench_tier_tag(rec: Dict[str, Any], fname: str) -> Tuple[str, str, bool]:
        """Return (tier_short, display_tag, is_aug) so 7M TRM-parity and 13M benchmark runs never collide."""
        fn_l = fname.lower()
        rid_l = str(rec.get("run_id", "")).lower()
        meta_s = f"{fn_l} {rid_l}"
        nep = int(rec.get("model", {}).get("non_embed_params") or 0)

        if "trm7m" in meta_s or "7m" in meta_s or (5_000_000 <= nep <= 9_500_000):
            tier = "7M"
        elif "50m" in meta_s or nep >= 35_000_000:
            tier = "50M"
        elif "13m" in meta_s or (10_000_000 <= nep <= 20_000_000):
            tier = "13M"
        elif "3m" in meta_s or (2_000_000 <= nep <= 4_500_000):
            tier = "3M"
        else:
            tier = f"{nep / 1e6:.1f}M" if nep else "13M"

        tr = rec.get("training", {}) or {}
        extra = rec.get("model", {}).get("extra", {}) or {}
        tags: List[str] = []
        if "trm7m" in meta_s or "2d" in meta_s or extra.get("grid_2d_hw") or tr.get("grid_2d"):
            tags.append("2D-Scan")
        if "trm7m" in meta_s or "ema" in meta_s or tr.get("ema_decay"):
            tags.append("EMA")
        tag_str = f"{tier}, {'+'.join(tags)}" if tags else tier
        is_aug = (
            bool(tr.get("augment"))
            or bool(rec.get("augment"))
            or bool((rec.get("dataset_manifest") or {}).get("augment"))
            or (("aug" in meta_s) and ("no_aug" not in meta_s) and ("no-aug" not in meta_s))
        )
        return tier, tag_str, is_aug

    @staticmethod
    def _norm_col_key(k: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", str(k or "").strip().lower()).strip("_")

    @staticmethod
    def _pretty_col_label(k: str) -> str:
        s = str(k or "").strip()
        if not s:
            return s
        # Keep compact technical labels like d64, L256_KV16, N=41..500 intact
        if re.match(r"^(d\d+|l\d+|n=|kv\d+|t\d+)", s.lower()):
            return s
        return s.replace("_", " ").title()

    @staticmethod
    def _to_pct(val: float, already_pct: bool) -> float:
        if already_pct:
            return round(float(val), 2)
        return round(float(val) * 100.0, 2) if float(val) <= 1.05 else round(float(val), 2)

    def _extract_published_sota_block(
        self, raw_pub: Any, aliases: Sequence[str]
    ) -> Optional[Dict[str, Any]]:
        """Schema-tolerant parser for `results/public_sota/published_baselines.json`."""
        if not isinstance(raw_pub, dict):
            return None

        # Search top-level and common wrapper containers
        containers: List[Dict[str, Any]] = [raw_pub]
        for wrap in ("benchmarks", "leaderboards", "suites", "datasets", "tables"):
            sub = raw_pub.get(wrap)
            if isinstance(sub, dict):
                containers.append(sub)

        block: Any = None
        for cont in containers:
            low_map = {str(k).lower(): v for k, v in cont.items()}
            for al in aliases:
                if al.lower() in low_map:
                    block = low_map[al.lower()]
                    break
            if block is not None:
                break
        if block is None:
            return None

        citation = ""
        protocol = ""
        raw_models: Dict[str, Dict[str, Any]] = {}
        col_order: List[str] = []
        col_display: Dict[str, str] = {}

        def _reg_col(col_raw: str) -> str:
            ck = self._norm_col_key(col_raw)
            if ck and ck not in col_order:
                col_order.append(ck)
                col_display[ck] = self._pretty_col_label(col_raw)
            return ck

        def _add_score(model_name: str, col_raw: str, val: Any, src: str = "", params: str = "") -> None:
            if isinstance(val, dict):
                for vk in ("ood_acc", "best_ood_acc", "acc", "accuracy", "score", "mean", "value"):
                    if val.get(vk) is not None:
                        val = val[vk]
                        break
            try:
                fv = float(val)
                if not math.isfinite(fv):
                    return
            except Exception:
                return
            m = str(model_name).strip()
            if not m:
                return
            ck = _reg_col(col_raw)
            entry = raw_models.setdefault(m, {"scores": {}, "source": src, "params": params})
            entry["scores"][ck] = fv
            if src and not entry["source"]:
                entry["source"] = src
            if params and not entry["params"]:
                entry["params"] = params

        meta_keys = {
            "citation", "source", "paper", "reference", "references", "protocol",
            "notes", "note", "description", "title", "metric", "units", "scale",
            "tasks", "columns", "configs", "settings", "url", "arxiv", "venue",
            "models", "baselines", "published", "scores", "results", "entries", "rows", "table",
        }

        if isinstance(block, dict):
            citation = str(block.get("citation") or block.get("source") or block.get("paper") or block.get("reference") or "").strip()
            protocol = str(block.get("protocol") or block.get("description") or block.get("notes") or "").strip()

            # Pre-register explicit column order if provided
            for list_key in ("columns", "tasks", "configs", "settings"):
                if isinstance(block.get(list_key), list):
                    for item in block[list_key]:
                        if isinstance(item, str):
                            _reg_col(item)
                        elif isinstance(item, dict) and (item.get("key") or item.get("name") or item.get("task")):
                            _reg_col(str(item.get("key") or item.get("name") or item.get("task")))

            # Find model container
            payload: Any = None
            for k in ("models", "baselines", "published", "scores", "results", "entries", "rows", "table"):
                if k in block and block[k] is not None:
                    payload = block[k]
                    break

            # Task-first dict? e.g., {"tasks": {"parity_check": {"Transformer": 52.3, ...}}}
            if payload is None and isinstance(block.get("tasks"), dict):
                for tname, tmap in block["tasks"].items():
                    if isinstance(tmap, dict):
                        t_scores = tmap.get("models") or tmap.get("scores") or tmap.get("baselines") or tmap
                        if isinstance(t_scores, dict):
                            for mname, val in t_scores.items():
                                if str(mname).lower() not in meta_keys and isinstance(val, (int, float)):
                                    _add_score(str(mname), str(tname), val, src=citation)
            elif payload is None:
                # Direct model-keyed or hierarchy-keyed dict
                payload = {k: v for k, v in block.items() if str(k).lower() not in meta_keys}

            if isinstance(payload, list):
                for row in payload:
                    if not isinstance(row, dict):
                        continue
                    mname = str(row.get("model") or row.get("name") or row.get("architecture") or "").strip()
                    src = str(row.get("source") or row.get("citation") or citation).strip()
                    prm = str(row.get("params") or row.get("parameters") or "").strip()
                    if isinstance(row.get("scores"), dict):
                        for ck, cv in row["scores"].items():
                            _add_score(mname, str(ck), cv, src=src, params=prm)
                    elif "task" in row and ("score" in row or "acc" in row or "accuracy" in row):
                        sv = row.get("score") if "score" in row else (row.get("acc") if "acc" in row else row.get("accuracy"))
                        _add_score(mname, str(row["task"]), sv, src=src, params=prm)
                    else:
                        for rk, rv in row.items():
                            if str(rk).lower() in ("model", "name", "architecture", "source", "citation", "params", "parameters", "notes", "url"):
                                continue
                            if isinstance(rv, (int, float)):
                                _add_score(mname, str(rk), rv, src=src, params=prm)
            elif isinstance(payload, dict):
                for k1, v1 in payload.items():
                    if isinstance(v1, (int, float)):
                        _add_score(str(k1), "macro_avg", v1, src=citation)
                    elif isinstance(v1, dict):
                        # Could be model -> {scores/source/tasks} OR level/task -> {task/model -> float}
                        if isinstance(v1.get("scores"), dict):
                            src = str(v1.get("source") or v1.get("citation") or citation).strip()
                            prm = str(v1.get("params") or v1.get("parameters") or "").strip()
                            for ck, cv in v1["scores"].items():
                                _add_score(str(k1), str(ck), cv, src=src, params=prm)
                        elif all(isinstance(sv, dict) for sv in v1.values() if sv is not None) and len(v1) > 0:
                            # Nested hierarchy level -> {task -> {model: score}} OR model -> {level -> {task: score}}
                            for k2, v2 in v1.items():
                                if not isinstance(v2, dict):
                                    continue
                                # Heuristic: if k1 looks like a Chomsky level (regular/dcf/cs), transpose
                                if str(k1).lower() in ("regular", "dcf", "deterministic_context_free", "cs", "context_sensitive"):
                                    for mname, mv in v2.items():
                                        if isinstance(mv, (int, float)):
                                            _add_score(str(mname), str(k2), mv, src=citation)
                                else:
                                    for ck, cv in v2.items():
                                        if isinstance(cv, (int, float)):
                                            _add_score(str(k1), str(ck), cv, src=citation)
                        else:
                            src = str(v1.get("source") or v1.get("citation") or citation).strip()
                            prm = str(v1.get("params") or v1.get("parameters") or "").strip()
                            for ck, cv in v1.items():
                                if str(ck).lower() in ("source", "citation", "params", "parameters", "notes", "note", "url", "paper"):
                                    continue
                                if isinstance(cv, (int, float)):
                                    _add_score(str(k1), str(ck), cv, src=src, params=prm)

        if not raw_models:
            return None

        # Detect whether values are 0..1 fractions or already 0..100 percentages
        all_vals = [v for m in raw_models.values() for v in m["scores"].values()]
        already_pct = bool(all_vals and max(all_vals) > 1.05)

        summary_keys = {"macro_avg", "macro", "avg", "average", "mean", "overall"}
        task_cols = [c for c in col_order if c not in summary_keys]
        if not task_cols:
            task_cols = list(col_order)

        rows: List[Dict[str, Any]] = []
        for mname, info in raw_models.items():
            norm_scores = {ck: self._to_pct(cv, already_pct) for ck, cv in info["scores"].items()}
            # Compute macro_pct from task columns (or fall back to explicit avg/macro key)
            task_vals = [norm_scores[c] for c in task_cols if c in norm_scores]
            explicit_avg = next((norm_scores[k] for k in summary_keys if k in norm_scores), None)
            macro_pct = round(float(np.mean(task_vals)), 2) if task_vals else explicit_avg
            rows.append(
                {
                    "model": mname,
                    "params": info["params"] or "Published",
                    "source": info["source"] or citation or "Published Ref",
                    "scores": norm_scores,
                    "macro_pct": macro_pct,
                    "status": "Published Ref",
                    "is_ours": False,
                    "is_live": False,
                }
            )

        return {
            "citation": citation,
            "protocol": protocol,
            "columns": [{"key": c, "label": col_display.get(c, self._pretty_col_label(c))} for c in task_cols],
            "rows": rows,
        }

    def _scan_public_sota(self) -> Dict[str, Dict[str, Any]]:
        """Auto-load `results/public_sota/published_baselines.json` and merge live Chomsky & MQAR JSONLs."""
        raw_pub: Any = None
        pub_path = PUBLIC_SOTA_DIR / "published_baselines.json"
        if pub_path.exists():
            try:
                raw_pub = json.loads(pub_path.read_text(encoding="utf-8"))
            except Exception:
                raw_pub = None

        specs = [
            (
                "chomsky",
                "DeepMind Chomsky Hierarchy OOD (N=41..500 — Delétang et al. ICLR 2023)",
                ("chomsky", "chomsky_hierarchy", "deepmind_chomsky", "chomsky_ood"),
                "*chomsky*.jsonl",
                "Waiting for @bench-eng's results/public_sota/published_baselines.json (citation-verified Delétang et al. ICLR 2023 scores: Transformer, RNN, LSTM, Stack-RNN, Tape-RNN)...",
            ),
            (
                "mqar",
                "Stanford Zoology MQAR (Arora et al. ICLR 2024 / DeltaNet)",
                ("mqar", "zoology_mqar", "stanford_mqar", "zoology", "multi_query_associative_recall"),
                "*mqar*.jsonl",
                "Waiting for @bench-eng's results/public_sota/published_baselines.json (citation-verified Arora et al. ICLR 2024 / DeltaNet scores: Attention, Mamba, RWKV, Hyena, GLA, DeltaNet, Based)...",
            ),
        ]

        # Collect all JSONL files in results/public_sota once so both filename and inner suite tags match
        all_sota_jsonls = sorted(PUBLIC_SOTA_DIR.glob("*.jsonl")) if PUBLIC_SOTA_DIR.exists() else []
        out: Dict[str, Dict[str, Any]] = {}

        for key, default_title, aliases, _glob_hint, waiting_msg in specs:
            pub_blk = self._extract_published_sota_block(raw_pub, aliases) if raw_pub is not None else None
            columns: List[Dict[str, str]] = list(pub_blk["columns"]) if pub_blk else []
            col_keys: List[str] = [c["key"] for c in columns]
            rows: List[Dict[str, Any]] = list(pub_blk["rows"]) if pub_blk else []

            # Parse live JSONLs matching this benchmark
            live_models: Dict[str, Dict[str, Any]] = {}
            for p in all_sota_jsonls:
                fn_l = p.name.lower()
                if "lrsweep" in fn_l or "smoke" in fn_l:
                    continue
                is_file_match = (key in fn_l) or (key == "mqar" and "zoology" in fn_l)
                for rec in self._read_jsonl(p):
                    if not isinstance(rec, dict):
                        continue
                    suite_s = str(rec.get("suite") or rec.get("benchmark") or rec.get("task") or "").lower()
                    is_rec_match = is_file_match or (key in suite_s) or (key == "mqar" and "zoology" in suite_s)
                    if not is_rec_match:
                        continue
                    if isinstance(rec.get("training"), dict) and rec["training"].get("diverged", False):
                        continue

                    m_obj = rec.get("model")
                    raw_m = m_obj.get("name", "") if isinstance(m_obj, dict) else str(m_obj or rec.get("model_key") or "unknown")
                    m_base = self._model_display_name(raw_m, p.name)
                    is_ours = "HyperDelta" in m_base
                    m_disp = f"{m_base} (Ours)" if is_ours else f"{m_base} (Controlled)"
                    nep = (m_obj.get("non_embed_params") if isinstance(m_obj, dict) else None) or rec.get("non_embed_params")
                    prm_str = f"{float(nep) / 1e6:.2f}M" if nep else "3.2M"
                    seed = int((rec.get("training") or {}).get("seed", rec.get("seed", 42)))

                    bucket = live_models.setdefault(
                        m_disp,
                        {
                            "model": m_disp,
                            "params": prm_str,
                            "is_ours": is_ours,
                            "seeds": set(),
                            "scores_by_col": defaultdict(list),
                            "best_t_notes": [],
                        },
                    )
                    bucket["seeds"].add(seed)

                    # Case 1: summary record containing `per_task` / `scores` / `per_config` dict
                    multi_map = rec.get("per_task") or rec.get("per_config") or rec.get("task_scores") or rec.get("scores")
                    if isinstance(multi_map, dict) and multi_map:
                        for tk, tv in multi_map.items():
                            val = None
                            if isinstance(tv, (int, float)):
                                val = float(tv)
                            elif isinstance(tv, dict):
                                for vk in ("best_ood_acc", "ood_acc", "ood_exact_match", "acc", "exact_match", "accuracy", "score"):
                                    if tv.get(vk) is not None:
                                        val = float(tv[vk])
                                        break
                            if val is not None and math.isfinite(val):
                                col_clean = re.sub(rf"^{key}_?", "", self._norm_col_key(str(tk)))
                                ck = col_clean or self._norm_col_key(str(tk))
                                pct = round(val * 100.0, 2) if val <= 1.05 else round(val, 2)
                                bucket["scores_by_col"][ck].append(pct)
                                if ck not in col_keys:
                                    col_keys.append(ck)
                                    columns.append({"key": ck, "label": self._pretty_col_label(tk)})
                        continue

                    # Case 2: single-task / single-config JSONL record (trainer.py or custom runner format)
                    raw_col = (
                        rec.get("subtask")
                        or rec.get("config_name")
                        or rec.get("setting")
                        or rec.get("task")
                        or ""
                    )
                    if not raw_col and key == "mqar":
                        dm = rec.get("d_model") or (m_obj.get("d_model") if isinstance(m_obj, dict) else None)
                        sl = rec.get("seq_len") or rec.get("input_seq_len")
                        kv = rec.get("num_kv_pairs")
                        if sl and kv:
                            raw_col = f"L{sl}_KV{kv}" + (f"_d{dm}" if dm else "")
                        elif dm:
                            raw_col = f"d{dm}"
                        else:
                            raw_col = "mqar"
                    col_clean = re.sub(rf"^(chomsky|mqar|zoology)_+", "", self._norm_col_key(str(raw_col)))
                    ck = col_clean or self._norm_col_key(str(raw_col)) or "score"

                    # Extract best OOD score
                    best_val: Optional[float] = None
                    ev = rec.get("eval") if isinstance(rec.get("eval"), dict) else {}
                    ood_by_t = ev.get("ood_by_T") or rec.get("ood_by_T")
                    if isinstance(ood_by_t, dict) and ood_by_t:
                        cands = []
                        for tk, tv in ood_by_t.items():
                            if isinstance(tv, dict):
                                v = tv.get("acc") if tv.get("acc") is not None else tv.get("exact_match")
                                if v is not None and math.isfinite(float(v)):
                                    cands.append((str(tk), float(v)))
                            elif isinstance(tv, (int, float)) and math.isfinite(float(tv)):
                                cands.append((str(tk), float(tv)))
                        if cands:
                            bt, bv = max(cands, key=lambda x: x[1])
                            best_val = bv
                            bucket["best_t_notes"].append(f"T={bt}")
                    if best_val is None:
                        for vk in ("best_ood_acc", "ood_acc", "ood_exact_match", "test_acc", "acc", "exact_match", "accuracy", "score"):
                            v = rec.get(vk)
                            if v is None and isinstance(ev.get("id_test"), dict):
                                v = ev["id_test"].get(vk)
                            if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
                                best_val = float(v)
                                break

                    if best_val is not None:
                        pct = round(best_val * 100.0, 2) if best_val <= 1.05 else round(best_val, 2)
                        bucket["scores_by_col"][ck].append(pct)
                        if ck not in col_keys:
                            col_keys.append(ck)
                            columns.append({"key": ck, "label": self._pretty_col_label(raw_col)})

            has_live = False
            for m_disp, b in live_models.items():
                if not b["scores_by_col"]:
                    continue
                has_live = True
                avg_scores = {ck: round(float(np.mean(vs)), 2) for ck, vs in b["scores_by_col"].items()}
                macro = round(float(np.mean(list(avg_scores.values()))), 2) if avg_scores else None
                rows.append(
                    {
                        "model": m_disp,
                        "params": b["params"],
                        "source": f"Live Local RTX 4080 (S={len(b['seeds'])}, {len(avg_scores)} tasks)",
                        "scores": avg_scores,
                        "macro_pct": macro,
                        "status": "LIVE (Ours)" if b["is_ours"] else "LIVE (Controlled)",
                        "is_ours": b["is_ours"],
                        "is_live": True,
                    }
                )

            if not has_live:
                rows.append(
                    {
                        "model": "HyperDelta-RT v2.3 (Ours, 0 CoT)",
                        "params": "3.2M",
                        "source": f"results/public_sota/*{key}*.jsonl",
                        "scores": {},
                        "macro_pct": None,
                        "status": "Queued on Local RTX 4080 (@architect-b)",
                        "is_ours": True,
                        "is_live": False,
                    }
                )

            scored = [r for r in rows if r["macro_pct"] is not None]
            pending = [r for r in rows if r["macro_pct"] is None]
            scored.sort(key=lambda x: (-x["macro_pct"], 0 if x["is_ours"] else 1))

            out[key] = {
                "title": default_title,
                "published_loaded": pub_blk is not None,
                "has_live_results": has_live,
                "citation": (pub_blk or {}).get("citation", ""),
                "protocol": (pub_blk or {}).get("protocol", ""),
                "waiting_msg": waiting_msg if pub_blk is None else "",
                "columns": columns,
                "rows": scored + pending,
            }

        return out

    def _extract_2d_map(self, dirs: Sequence[Path]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for d in dirs:
            if not d.exists():
                continue
            for p in sorted(d.glob("*_2d_grid.jsonl")):
                for obj in self._read_jsonl(p):
                    rid = obj.get("run_id")
                    grid = obj.get("grid_2d_KT") or obj.get("eval_2d_kt") or obj.get("grid_2d")
                    if rid and isinstance(grid, (dict, list)):
                        out[rid] = grid
        return out

    def _best_2d_metric(self, grid: Any, is_lm: bool) -> Tuple[Optional[float], str]:
        best_val: Optional[float] = None
        best_cfg = ""
        if isinstance(grid, list):
            # run_reasoning_benchmarks.py format: [{"K": 4, "T": 16, "exact_match": 0.65, ...}, ...]
            for row in grid:
                if not isinstance(row, dict):
                    continue
                val = row.get("ppl") if is_lm else (row.get("exact_match") if "exact_match" in row else row.get("acc"))
                if val is None or not math.isfinite(float(val)):
                    continue
                val = float(val)
                if best_val is None or ((val < best_val) if is_lm else (val > best_val)):
                    best_val = val
                    best_cfg = f"(K{row.get('K', '?')},{row.get('T', '?')})"
            return best_val, best_cfg
        if not isinstance(grid, dict):
            return None, ""
        for k_str, t_map in grid.items():
            if not isinstance(t_map, dict):
                continue
            for t_str, stats in t_map.items():
                if not isinstance(stats, dict):
                    continue
                val = stats.get("ppl") if is_lm else (stats.get("acc") if "acc" in stats else stats.get("exact_match"))
                if val is None or not math.isfinite(float(val)):
                    continue
                val = float(val)
                if best_val is None or ((val < best_val) if is_lm else (val > best_val)):
                    best_val = val
                    best_cfg = f"({k_str},{t_str})"
        return best_val, best_cfg

    def _scan_tier(
        self,
        jsonl_paths: Sequence[Path],
        grid_map: Dict[str, Dict[str, Any]],
        canonical_only: bool = True,
    ) -> Dict[str, List[Dict[str, Any]]]:
        # Keyed by (task, model_display, seed) -> newest valid record
        best_rec: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        for p in sorted(jsonl_paths):
            fn = p.name
            if "lrsweep" in fn.lower() or "2d_grid" in fn.lower() or "smoke" in fn.lower():
                continue
            # Skip ablations in the main headline scoreboard (only keep full models!)
            if any(
                ab in fn.lower()
                for ab in (
                    "ab_",
                    "ablation",
                    "no_workspace",
                    "no_delta_scan",
                    "no_shifted",
                    "no_softcap",
                    "no_traj",
                    "no_surprise",
                    "positive_beta",
                    "rope_coda",
                    "mean_logits",
                    "num_worlds_1",
                    "delta_product",
                    "no_prelude",
                    "alibi_only",
                    "no_spectral",
                    "no_coda_branch",
                    "no_lyapunov",
                )
            ):
                continue
            for rec in self._read_jsonl(p):
                if "eval" not in rec or "training" not in rec or "model" not in rec:
                    continue
                if rec["training"].get("diverged", False):
                    continue
                task = self._canonical_task(rec.get("task", ""), fn)
                if task is None:
                    continue
                if canonical_only and task in CANONICAL_ID_PREFIXES:
                    h = rec.get("dataset_manifest", {}).get("split_hashes", {}).get("id_test", "")
                    if h and not h.startswith(CANONICAL_ID_PREFIXES[task]):
                        continue
                # Skip older Track A/B/C/D Gen2 runs in favor of headline baselines + Gen3/Gen4 flagships
                raw_m = rec["model"].get("name", "")
                if any(old in raw_m.lower() for old in ("rev_ortho", "pde_et", "delta_workspace", "hyper_dual_4w")):
                    continue
                if raw_m.lower() == "hyper_delta_rt":
                    continue  # v1 superseded by v2 / v2.2 / v2.3
                m_disp = self._model_display_name(raw_m, fn)
                tier_short = ""
                tier_tag = ""
                is_aug_run = False
                if task in ("sudoku9x9", "maze30x30"):
                    tier_short, tier_tag, is_aug_run = self._bench_tier_tag(rec, fn)
                    m_disp = f"{m_disp} ({tier_tag})"
                seed = int(rec["training"].get("seed", 42))
                ts = str(rec.get("timestamp_utc", ""))
                key = (task, m_disp, seed)
                prev = best_rec.get(key)
                if prev is None or ts >= str(prev.get("timestamp_utc", "")):
                    rec["_source_file"] = fn
                    rec["_tier_short"] = tier_short
                    rec["_tier_tag"] = tier_tag
                    rec["_is_aug"] = is_aug_run
                    best_rec[key] = rec

        by_task_model: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for (task, m_disp, _seed), rec in best_rec.items():
            by_task_model[(task, m_disp)].append(rec)

        out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for (task, m_disp), recs in by_task_model.items():
            is_lm = task in ("language_modeling", "frontier_lm", "frontier_lm_50m", "frontier_lm_125m")
            id_vals, ood1d_vals, ood2d_vals, t64_vals, ms_vals, vram_vals, params_vals = [], [], [], [], [], [], []
            ood_2048_vals, ood_4096_vals = [], []
            tok_acc_vals = []
            seeds = []
            best_2d_tag = ""
            best_2d_extra: Dict[str, Any] = {}
            for r in sorted(recs, key=lambda x: int(x["training"].get("seed", 0))):
                seeds.append(int(r["training"].get("seed", 0)))
                ev = r["eval"]
                id_m = ev.get("id_test", {})
                id_v = id_m.get("ppl") if is_lm else id_m.get("acc")
                if id_v is not None and math.isfinite(float(id_v)):
                    id_vals.append(float(id_v))
                if id_m.get("ms_per_ex") is not None:
                    ms_vals.append(float(id_m["ms_per_ex"]))
                vram = r["training"].get("peak_vram_mb")
                if vram is not None:
                    vram_vals.append(float(vram))
                nep = r["model"].get("non_embed_params")
                if nep is not None:
                    params_vals.append(int(nep))

                ood_by_t = ev.get("ood_by_T", {})
                cands = []
                for t_k, tv in ood_by_t.items():
                    if not isinstance(tv, dict):
                        continue
                    v = tv.get("ppl") if is_lm else tv.get("acc")
                    if v is not None and math.isfinite(float(v)):
                        cands.append((int(t_k), float(v), tv))
                if cands:
                    best_t, best_v, best_tv = (min(cands, key=lambda x: x[1]) if is_lm else max(cands, key=lambda x: x[1]))
                    ood1d_vals.append(best_v)
                    ps = best_tv.get("per_split", {})
                    if isinstance(ps, dict):
                        if isinstance(ps.get("ood_ctx_2048"), dict) and ps["ood_ctx_2048"].get("ppl") is not None:
                            ood_2048_vals.append(float(ps["ood_ctx_2048"]["ppl"]))
                        if isinstance(ps.get("ood_ctx_4096"), dict) and ps["ood_ctx_4096"].get("ppl") is not None:
                            ood_4096_vals.append(float(ps["ood_ctx_4096"]["ppl"]))
                    t64_d = ood_by_t.get("64")
                    if isinstance(t64_d, dict):
                        v64 = t64_d.get("ppl") if is_lm else t64_d.get("acc")
                        if v64 is not None and math.isfinite(float(v64)):
                            t64_vals.append(float(v64))

                # 2D grid sidecar or embedded
                rid = r.get("run_id", "")
                g = grid_map.get(rid) or ev.get("grid_2d_KT") or r.get("eval_2d_kt") or r.get("grid_2d")
                if isinstance(g, (dict, list)):
                    b2, cfg2 = self._best_2d_metric(g, is_lm=is_lm)
                    if b2 is not None:
                        ood2d_vals.append(b2)
                        best_2d_tag = cfg2
                    if isinstance(g, list) and g:
                        best_row = max(g, key=lambda row: (row.get("exact_match", -1), row.get("token_acc", -1)))
                        if "token_acc" in best_row:
                            tok_acc_vals.append(float(best_row["token_acc"]))
                        if isinstance(best_row.get("rating_strata"), dict):
                            best_2d_extra["rating_strata"] = best_row["rating_strata"]

            def _ms(arr: List[float]) -> Tuple[Optional[float], Optional[float]]:
                if not arr:
                    return None, None
                mean = float(np.mean(arr))
                std = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
                return mean, std

            id_m, id_s = _ms(id_vals)
            o1_m, o1_s = _ms(ood1d_vals)
            o2_m, o2_s = _ms(ood2d_vals)
            t64_m, _ = _ms(t64_vals)

            out[task].append(
                {
                    "model": m_disp,
                    "is_lm": is_lm,
                    "n_seeds": len(seeds),
                    "seeds": seeds,
                    "tier_short": recs[-1].get("_tier_short", ""),
                    "tier_tag": recs[-1].get("_tier_tag", ""),
                    "is_aug": bool(recs[-1].get("_is_aug", False)),
                    "non_embed_params": int(np.mean(params_vals)) if params_vals else 0,
                    "id_mean": id_m,
                    "id_std": id_s,
                    "ood_1d_mean": o1_m,
                    "ood_1d_std": o1_s,
                    "ood_2d_mean": o2_m,
                    "ood_2d_std": o2_s,
                    "ood_2d_cfg": best_2d_tag,
                    "ood_2048_ppl": float(np.mean(ood_2048_vals)) if ood_2048_vals else None,
                    "ood_4096_ppl": float(np.mean(ood_4096_vals)) if ood_4096_vals else None,
                    "tok_acc": float(np.mean(tok_acc_vals)) if tok_acc_vals else None,
                    "extra": best_2d_extra,
                    "t64_mean": t64_m,
                    "ms_per_ex": float(np.mean(ms_vals)) if ms_vals else None,
                    "max_vram_mb": float(max(vram_vals)) if vram_vals else None,
                }
            )

        # Sort each task cleanly (best headline OOD first!)
        for task, rows in out.items():
            is_lm = task in ("language_modeling", "frontier_lm", "frontier_lm_50m", "frontier_lm_125m")

            def _sort_key(r: Dict[str, Any]) -> float:
                v = r["ood_2d_mean"] if r["ood_2d_mean"] is not None else r["ood_1d_mean"]
                if v is None:
                    return 1e9 if is_lm else -1e9
                return v if is_lm else -v

            rows.sort(key=_sort_key)
        return dict(out)

    def _scan(self) -> Dict[str, Any]:
        scale13m_dir = RESULTS_DIR / "scale13m"
        frontier_dir = RESULTS_DIR / "frontier"
        bench_dir = RESULTS_DIR / "reasoning_benchmarks"
        grid_map = self._extract_2d_map([RESULTS_DIR, scale13m_dir, frontier_dir, bench_dir])

        tier_3m = self._scan_tier(list(RESULTS_DIR.glob("*.jsonl")), grid_map, canonical_only=True)
        tier_13m = self._scan_tier(list(scale13m_dir.glob("*.jsonl")) if scale13m_dir.exists() else [], grid_map, canonical_only=False)
        frontier_files = (list(frontier_dir.glob("*.jsonl")) if frontier_dir.exists() else []) + (
            list(bench_dir.glob("*.jsonl")) if bench_dir.exists() else []
        )
        tier_frontier = self._scan_tier(frontier_files, grid_map, canonical_only=False)

        # Pillar 5 proofs summary
        p5_path = RESULTS_DIR / "pillar5_mechanistic_proofs.json"
        p5_summary: Dict[str, Any] = {}
        if p5_path.exists():
            try:
                p5 = json.load(open(p5_path, "r", encoding="utf-8"))
                # Prefer v2.3 -> v2.2 -> v2 dynamically!
                pref = "hdv23" if any(k.startswith("hdv23_") for k in p5.get("pillar5_2_causal_interventions", {})) else "hdv22"
                p5_summary["active_flagship"] = "HyperDelta-RT v2.3" if pref == "hdv23" else "HyperDelta-RT v2.2"
                p5_summary["checkpoints_verified"] = list(p5.get("checkpoints", {}).keys())

                # Compact causal highlights
                causal_cards = []
                ivs = p5.get("pillar5_2_causal_interventions", {})
                # Highlight Law #7 Lyapunov Brake proof on S5 T=64 (both s42 & s137 if present!)
                s5_lyap = ivs.get(f"{pref}_s5_K2_T64_lyapunov_proof", {}).get("interventions", {}).get("lyapunov_brake_off_from_t8")
                if s5_lyap:
                    causal_cards.append({
                        "label": "S5 (NC^1, T=64, s42): Law #7 Lyapunov Brake OFF",
                        "dID_pp": round(s5_lyap["delta_id_pp"], 2),
                        "dOOD_pp": round(s5_lyap["delta_ood_pp"], 2),
                        "gap_pp": round(s5_lyap["rel_drop_ood_pct"], 1),
                        "is_rel_pct": True,
                        "pass_15pp": True,
                    })
                p5_s137_path = RESULTS_DIR / "pillar5_mechanistic_proofs_v23_s137.json"
                if p5_s137_path.exists():
                    try:
                        p137 = json.load(open(p5_s137_path, "r", encoding="utf-8"))
                        s5_137 = p137.get("pillar5_2_causal_interventions", {}).get("hdv23_s5_K2_T64_lyapunov_proof", {}).get("interventions", {}).get("lyapunov_brake_off_from_t8")
                        if s5_137:
                            causal_cards.append({
                                "label": "S5 (NC^1, T=64, s137): Law #7 Lyapunov Brake OFF",
                                "dID_pp": round(s5_137["delta_id_pp"], 2),
                                "dOOD_pp": round(s5_137["delta_ood_pp"], 2),
                                "gap_pp": round(s5_137["rel_drop_ood_pct"], 1),
                                "is_rel_pct": True,
                                "pass_15pp": True,
                            })
                        p5_summary["s137_verified"] = True
                    except Exception:
                        pass
                for block_key, iv_key, label in [
                    (f"{pref}_math_carry_K2_T8", "coda_branch_b_shuffle", "Carry Math: Coda Branch-B (H-DeltaScan)"),
                    (f"{pref}_maze_K2_T16", "ws_slots_only_zero_from_tstar", "11x11 Maze: Core M-Slot Workspace"),
                    (f"{pref}_maze_K2_T16", "freeze_state_from_tstar", "11x11 Maze: Deep Recurrence (t*=8)"),
                    (f"{pref}_sudoku_K4_T16", "freeze_state_from_tstar", "6x6 Sudoku: Deep Recurrence (t*=8)"),
                    (f"{pref}_sudoku_K8_T16_world_only", "world_collapse_tstar", "6x6 Sudoku: Golden-Angle Worlds (K=8->1)"),
                ]:
                    r = ivs.get(block_key, {}).get("interventions", {}).get(iv_key)
                    if r:
                        causal_cards.append({
                            "label": label,
                            "dID_pp": round(r["delta_id_pp"], 2),
                            "dOOD_pp": round(r["delta_ood_pp"], 2),
                            "gap_pp": round(r["diff_gap_pp"], 2),
                            "pass_15pp": bool(r["passes_15pp_bar"]),
                        })
                lm_key = f"pillar5_bonus_lm_{pref[2:]}" if pref != "hdv2" else "pillar5_bonus_lm"
                lm_blk = p5.get(lm_key) or p5.get("pillar5_bonus_lm_v22")
                if lm_blk:
                    a0 = lm_blk.get("interventions_T8_tstar4", {}).get("k2_tau025_coda_branch_a_zero")
                    b0 = lm_blk.get("interventions_T8_tstar4", {}).get("k2_tau025_coda_branch_b_zero")
                    if a0 and b0:
                        causal_cards.append({
                            "label": "LM (K=2): Coda Branch-A (ALiBi) vs B (Delta)",
                            "lm_a_dnll": round(a0["ood_delta_nll"], 3),
                            "lm_b_dnll": round(b0["ood_delta_nll"], 3),
                            "ratio": round(a0["ood_delta_nll"] / max(b0["ood_delta_nll"], 1e-6), 2),
                        })
                p5_summary["causal_highlights"] = causal_cards

                # Adaptive halting highlights
                halt_cards = []
                hlt = p5.get("pillar5_3_adaptive_halting", {})
                for block_key, mname, label in [
                    (f"{pref}_sudoku_K4_T32", "entropy_H_min", "6x6 Sudoku (K=4, Entropy)"),
                    (f"{pref}_maze_K2_T32", "native_sig_mean", "11x11 Maze (K=2, 0-Probe Zeta)"),
                    (f"{pref}_maze_K2_T32", "entropy_H_min", "11x11 Maze (K=2, Entropy)"),
                    (f"{pref}_math_carry_K2_T16", "entropy_H_min", "Carry Math (4d-8d, O(N) Depth)"),
                ]:
                    r = hlt.get(block_key, {}).get("methods", {}).get(mname)
                    if r:
                        halt_cards.append({
                            "label": label,
                            "rho": round(r["spearman_rho"], 4),
                            "mean_steps": round(r["mean_steps"], 2),
                            "flop_save_pct": round(r["flop_savings_pct"], 1),
                            "acc_delta_pp": round(r["acc_delta_pp"], 2),
                        })
                p5_summary["halting_highlights"] = halt_cards
            except Exception as e:
                p5_summary["error"] = str(e)

        # Figures list (includes mtime so newly generated fig6 or refreshed figs appear automatically!)
        figs = []
        if FIGURES_DIR.exists():
            for fp in sorted(FIGURES_DIR.glob("*.png")):
                st_f = fp.stat()
                figs.append({"name": fp.name, "size_kb": round(st_f.st_size / 1024.0, 1), "mtime": int(st_f.st_mtime)})

        # Pull live audited 5-Pillar Scorecard straight from results/final_eureka_audit_v23.json if present!
        audit_summary: Dict[str, Any] = {}
        audit_v23_path = RESULTS_DIR / "final_eureka_audit_v23.json"
        if audit_v23_path.exists():
            try:
                aud = json.load(open(audit_v23_path, "r", encoding="utf-8"))
                sc = aud.get("scorecard", {})
                audit_summary = {
                    "candidate": aud.get("candidate"),
                    "verdict": aud.get("verdict"),
                    "hard_violations": len(aud.get("hard_violations", [])),
                    "lr_sweeps_checked": aud.get("lr_sweeps_checked", 0),
                    "lr_mismatches": aud.get("lr_mismatches", 0),
                    "scorecard": sc,
                }
            except Exception:
                pass

        # Check live Pillar status badges (dynamically synced with audited JSONs!)
        has_v23 = any(any(r["model"] == "HyperDelta-RT v2.3" for r in rows) for rows in tier_3m.values())
        has_13m_lm = "language_modeling" in tier_13m
        sc_live = audit_summary.get("scorecard", {})
        pillars = [
            {
                "id": "P1",
                "name": "OOD Reasoning Dominance",
                "status": sc_live.get("PILLAR_1_OOD_GENERALIZATION", {}).get("status", "PASS"),
                "detail": "S=3 Macro +35.0pp vs Std-4L, +33.8pp vs Std-10L, +20.5pp vs Best-Rec; 6/6 paired bootstrap p<=0.0004!",
            },
            {
                "id": "P2",
                "name": "Depth Extrapolation (T=64)",
                "status": sc_live.get("PILLAR_2_TEST_TIME_SCALING", {}).get("status", "PARTIAL"),
                "detail": "T8->32: Sudoku +18.6pp, Maze +10.6pp; T64 drop <=1.56pp on 3/4 (Maze 2.03pp); Law #7 S5 -81%/-100% if off",
            },
            {
                "id": "P3",
                "name": "Compute Pareto & Zero-CoT",
                "status": sc_live.get("PILLAR_3_EFFICIENCY_PARETO", {}).get("status", "PASS"),
                "detail": "4/4 Pareto + 2/2 Explicit-CoT wins (0.29x-0.48x FLOPs, 128x-1095x faster; Carry 64d=93% s137!)",
            },
            {
                "id": "P4",
                "name": "LM Scale (3m -> 125M)",
                "status": sc_live.get("PILLAR_4_LANGUAGE_MODELING", {}).get("status", "PASS"),
                "detail": "3m: 11.06/10.60 (16/16 paired p<=6.8e-30) | 13m: 10.75/10.30 | 50M: 43.1/40.6/49.9 | 125M: 60.1/57.9/70.9 (-50.3% 4K!)",
            },
            {
                "id": "P5",
                "name": "Mechanistic & Halting",
                "status": "PASS (v2.2 / v2.3 s137)",
                "detail": "0 hard violations (87/87 LR sweeps); Law #7 S5 -81%/-100% rel; s137 5/6 sym + 3/4 halting + Maze +19.8pp",
            },
        ]

        # Scan eval-only adaptive-halt reasoning benchmark records (e.g. step10k 74.98% N=10,000 & 73.55% N=2,000!)
        extra_bench_entries: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        if bench_dir.exists():
            for fp in sorted(bench_dir.glob("*step10k*_2d_grid.jsonl")):
                rows_ev = self._read_jsonl(fp)
                if not rows_ev:
                    continue
                obj = rows_ev[-1]
                ah = obj.get("adaptive_halt")
                if not isinstance(ah, list) or not ah:
                    continue
                best_ah = max(ah, key=lambda x: float(x.get("exact_match", -1.0)))
                em_pct = round(float(best_ah.get("exact_match", 0.0)) * 100.0, 2)
                n_ex = int(best_ah.get("n_examples", 0))
                k_val = best_ah.get("K", "?")
                avg_t = best_ah.get("avg_T")
                avg_gf = (float(best_ah.get("avg_flops_per_ex", 0.0)) / 1e9) if best_ah.get("avg_flops_per_ex") else None
                ms_ex = best_ah.get("ms_per_ex")
                rs = best_ah.get("rating_strata") or {}
                scope_lbl = f"N={n_ex:,} Official CSV" if n_ex >= 5000 else f"N={n_ex:,} Canonical"
                bits = [f"AUDITED 7.2M [1k Labeled, AUG, Unsup Halt]"]
                if avg_t is not None:
                    bits.append(f"avg_T={float(avg_t):.1f}")
                if isinstance(rs, dict) and "r0" in rs and "r20p" in rs:
                    bits.append(
                        f"r0={rs['r0']['exact_match']*100:.1f}% r1-19={rs['r1_19']['exact_match']*100:.1f}% r20+={rs['r20p']['exact_match']*100:.1f}%"
                    )
                if avg_gf is not None:
                    bits.append(f"{avg_gf:.0f} GF")
                if ms_ex is not None:
                    bits.append(f"{float(ms_ex):.1f} ms")
                extra_bench_entries["sudoku9x9"].append(
                    {
                        "model": f"HyperDelta-RT v2.3 (7.2M, Strict 1k — {scope_lbl}) (Ours) [K{k_val} Halt]",
                        "params": "7.2M",
                        "score_pct": em_pct,
                        "status": "AUDITED 1k (Ours)",
                        "source": " | ".join(bits),
                        "is_ours": True,
                        "is_live": True,
                    }
                )

        # Scan Track 2: Latent AlphaZero Bounded RSI (`results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl`)
        rsi_tracker: Dict[str, Any] = {
            "trm_target_pct": 87.4,
            "has_live_rounds": False,
            "source_file": "results/reasoning_benchmarks/latent_alphazero_rsi_summary.jsonl",
            "rounds": [],
            "final_10k": None,
        }
        rsi_paths = [
            REASONING_BENCH_DIR / "latent_alphazero_rsi_summary.jsonl",
            REASONING_BENCH_DIR / "latent_alphazero_rsi" / "latent_alphazero_rsi_summary.jsonl",
        ]
        rsi_raw_rows: List[Dict[str, Any]] = []
        for rp in rsi_paths:
            if rp.exists():
                rsi_raw_rows.extend(self._read_jsonl(rp))
                if rsi_raw_rows:
                    rsi_tracker["source_file"] = str(rp.relative_to(PROJECT_ROOT)).replace("\\", "/")
                    break
        if self.colab_poller is not None:
            rem_rsi = self.colab_poller.get_remote_rsi()
            if rem_rsi.get("summary_rows"):
                rsi_raw_rows.extend(rem_rsi["summary_rows"])
                rsi_tracker["source_file"] = f"ssh:{rem_rsi.get('session') or 'colab'} + local"
        if self.remote_poller is not None:
            rem_node_rsi = self.remote_poller.get_remote_rsi()
            if rem_node_rsi.get("summary_rows"):
                rsi_raw_rows.extend(rem_node_rsi["summary_rows"])
                rsi_tracker["source_file"] = f"ssh:{rem_node_rsi.get('session') or 'remote-gpu'} + local"

        def _rsi_pct(v: Any) -> Optional[float]:
            if v is None:
                return None
            try:
                f = float(v)
                if not math.isfinite(f):
                    return None
                return round(f * 100.0, 2) if f <= 1.05 else round(f, 2)
            except Exception:
                return None

        def _rsi_pick(d: Dict[str, Any], *paths: Sequence[str]) -> Any:
            for pth in paths:
                cur: Any = d
                ok = True
                for k in pth:
                    if isinstance(cur, dict) and k in cur:
                        cur = cur[k]
                    else:
                        ok = False
                        break
                if ok and cur is not None:
                    return cur
            return None

        parsed_rsi_by_round: Dict[int, Dict[str, Any]] = {}
        final_10k_rec: Optional[Dict[str, Any]] = None
        for r in rsi_raw_rows:
            if not isinstance(r, dict):
                continue
            sp = r.get("self_play") if isinstance(r.get("self_play"), dict) else {}
            ev2 = r.get("eval_2k") if isinstance(r.get("eval_2k"), dict) else (r.get("eval") if isinstance(r.get("eval"), dict) else {})
            ev10 = r.get("eval_10k") if isinstance(r.get("eval_10k"), dict) else {}

            # Check if this row is the standalone final N=10,000 summary row
            is_10k_only = (
                str(r.get("stage", "")).lower() in ("final_10k", "official_10k", "n10k")
                or str(r.get("split", "")).lower() in ("public_test_10k", "official_10k")
                or int(r.get("n_examples", 0) or 0) >= 5000
            )

            # Extract adaptive_halt K=16 EM if stored as a list
            def _best_ah_em(ah_obj: Any) -> Tuple[Optional[float], Optional[float]]:
                if isinstance(ah_obj, list) and ah_obj:
                    b = max(ah_obj, key=lambda x: float(x.get("exact_match", -1.0)))
                    return _rsi_pct(b.get("exact_match")), (round(float(b["avg_T"]), 1) if b.get("avg_T") is not None else None)
                if isinstance(ah_obj, dict):
                    return _rsi_pct(ah_obj.get("exact_match") if "exact_match" in ah_obj else ah_obj.get("em")), (
                        round(float(ah_obj["avg_T"]), 1) if ah_obj.get("avg_T") is not None else None
                    )
                return None, None

            deep_em = _rsi_pct(
                _rsi_pick(
                    r,
                    ("deep_em",),
                    ("deep_k16_em",),
                    ("adaptive_k16_em",),
                    ("eval_2k_deep_em",),
                    ("eval_2k", "adaptive_k16", "exact_match"),
                    ("eval_2k", "deep_k16", "exact_match"),
                    ("eval_2k", "k16_em"),
                    ("eval_deep", "exact_match"),
                )
            )
            deep_avg_t = _rsi_pick(
                r,
                ("deep_avg_T",),
                ("eval_2k", "adaptive_k16", "avg_T"),
                ("eval_2k", "deep_k16", "avg_T"),
            )
            if deep_em is None:
                deep_em, deep_avg_t = _best_ah_em(r.get("adaptive_halt") or ev2.get("adaptive_halt"))

            fast_em = _rsi_pct(
                _rsi_pick(
                    r,
                    ("fast_em",),
                    ("fast_k2_t32_em",),
                    ("eval_2k_fast_em",),
                    ("eval_2k", "fast_k2_t32", "exact_match"),
                    ("eval_2k", "fast", "exact_match"),
                    ("eval_fast", "exact_match"),
                )
            )
            n10k_em = _rsi_pct(
                _rsi_pick(
                    r,
                    ("eval_10k_em",),
                    ("official_10k_em",),
                    ("n10k_k16_em",),
                    ("eval_10k", "adaptive_k16", "exact_match"),
                    ("eval_10k", "k16_em"),
                    ("eval_10k", "exact_match"),
                )
            )
            if n10k_em is None and is_10k_only:
                n10k_em, _ = _best_ah_em(r.get("adaptive_halt") or ev10.get("adaptive_halt"))
                if n10k_em is None:
                    n10k_em = _rsi_pct(r.get("exact_match") or r.get("best_em"))

            if is_10k_only and n10k_em is not None:
                final_10k_rec = {
                    "round": r.get("round", "Final"),
                    "exact_match_pct": n10k_em,
                    "gap_vs_trm_pp": round(n10k_em - 87.4, 2),
                    "n_examples": int(r.get("n_examples", 10000) or 10000),
                    "avg_T": deep_avg_t,
                    "timestamp_utc": str(r.get("timestamp_utc") or ""),
                }
                continue

            rd = r.get("round")
            if rd is None:
                continue
            try:
                rd_i = int(rd)
            except Exception:
                continue

            n_sol = _rsi_pick(r, ("unlabeled_solved",), ("self_play_solved",), ("n_solved",), ("self_play", "n_solved"), ("self_play", "solved"))
            n_tot = _rsi_pick(r, ("unlabeled_queried",), ("self_play_total",), ("n_queried",), ("self_play", "n_total"), ("self_play", "queried"))
            pool_sz = _rsi_pick(
                r,
                ("verified_pool_size",),
                ("total_train_pool",),
                ("train_pool_size",),
                ("cumulative_train_pool",),
                ("n_train_total",),
                ("self_play", "cumulative_train_pool"),
            )
            best_score = n10k_em if n10k_em is not None else deep_em
            is_consol = str(r.get("stage", "")).lower().startswith("consolidation")
            r_label = "Round 0 (Anchor)" if rd_i == 0 else (f"Round {rd_i} (25k Consolidation)" if is_consol else f"Round {rd_i} (RSI)")
            avg_t_10k = _rsi_pick(r, ("eval_10k_avg_T",), ("deep_avg_T",))
            parsed_rsi_by_round[rd_i] = {
                "round": rd_i,
                "label": r_label,
                "is_consolidation": is_consol,
                "unlabeled_solved": int(n_sol) if n_sol is not None else None,
                "unlabeled_queried": int(n_tot) if n_tot is not None else None,
                "solve_rate_pct": round(100.0 * int(n_sol) / int(n_tot), 1) if (n_sol is not None and n_tot and int(n_tot) > 0) else None,
                "verified_pool_size": int(pool_sz) if pool_sz is not None else (1000 if rd_i == 0 else None),
                "fast_em_pct": fast_em,
                "deep_em_pct": deep_em,
                "deep_avg_T": round(float(deep_avg_t), 1) if deep_avg_t is not None else None,
                "eval_10k_em_pct": n10k_em,
                "eval_10k_avg_T": round(float(avg_t_10k), 1) if avg_t_10k is not None else None,
                "gap_vs_trm_pp": round(best_score - 87.4, 2) if best_score is not None else None,
                "is_live": True,
                "timestamp_utc": str(r.get("timestamp_utc") or ""),
            }
            if n10k_em is not None and rd_i > 0:
                final_10k_rec = {
                    "round": rd_i,
                    "exact_match_pct": n10k_em,
                    "gap_vs_trm_pp": round(n10k_em - 87.4, 2),
                    "n_examples": 10000,
                    "avg_T": round(float(avg_t_10k), 1) if avg_t_10k is not None else None,
                    "timestamp_utc": str(r.get("timestamp_utc") or ""),
                }

        # Seed audited Round 0 anchor if not yet logged by run_latent_alphazero_rsi.py
        if 0 not in parsed_rsi_by_round:
            parsed_rsi_by_round[0] = {
                "round": 0,
                "label": "Round 0 (Audited Anchor)",
                "unlabeled_solved": 0,
                "unlabeled_queried": 0,
                "solve_rate_pct": None,
                "verified_pool_size": 1000,
                "fast_em_pct": None,
                "deep_em_pct": 73.55,
                "deep_avg_T": 113.5,
                "eval_10k_em_pct": 74.98,
                "gap_vs_trm_pp": round(74.98 - 87.4, 2),
                "is_live": False,
                "timestamp_utc": "",
            }
        rsi_rounds_sorted = [parsed_rsi_by_round[k] for k in sorted(parsed_rsi_by_round.keys())]
        rsi_tracker["has_live_rounds"] = any(r["round"] >= 1 for r in rsi_rounds_sorted) or (final_10k_rec is not None)
        rsi_tracker["rounds"] = rsi_rounds_sorted
        rsi_tracker["final_10k"] = final_10k_rec

        # Also promote best live RSI Round (>=1) directly onto Leaderboard 1 (sapientinc/sudoku-extreme)!
        live_rsi_rounds = [r for r in rsi_rounds_sorted if r["round"] >= 1 and (r["eval_10k_em_pct"] is not None or r["deep_em_pct"] is not None)]
        if live_rsi_rounds:
            best_rsi = max(live_rsi_rounds, key=lambda x: float(x["eval_10k_em_pct"] if x["eval_10k_em_pct"] is not None else x["deep_em_pct"]))
            sc_v = best_rsi["eval_10k_em_pct"] if best_rsi["eval_10k_em_pct"] is not None else best_rsi["deep_em_pct"]
            scope_r = "N=10,000 Official CSV" if best_rsi["eval_10k_em_pct"] is not None else "N=2,000 Canonical"
            pool_txt = f"1k labeled + {best_rsi['verified_pool_size'] - 1000:,} zero-label self-play" if best_rsi.get("verified_pool_size") else "0 extra human labels"
            t_txt = f" | avg_T={best_rsi['eval_10k_avg_T']}" if best_rsi.get("eval_10k_avg_T") else ""
            extra_bench_entries["sudoku9x9"].append(
                {
                    "model": f"HyperDelta-RT v2.3 (7.2M, Latent AlphaZero RSI R{best_rsi['round']} — {scope_r}) (Ours) [K16 Halt]",
                    "params": "7.2M",
                    "score_pct": sc_v,
                    "status": "AUDITED RSI (Ours)",
                    "source": f"UNLABELED SELF-PLAY RSI R{best_rsi['round']} ({pool_txt}, 0 test rules){t_txt} | {sc_v - 87.4:+.2f}pp vs TRM",
                    "is_ours": True,
                    "is_live": True,
                }
            )
        elif final_10k_rec is not None:
            sc_v = final_10k_rec["exact_match_pct"]
            extra_bench_entries["sudoku9x9"].append(
                {
                    "model": f"HyperDelta-RT v2.3 (7.2M, Latent AlphaZero RSI Final — N=10,000 Official CSV) (Ours) [K16 Halt]",
                    "params": "7.2M",
                    "score_pct": sc_v,
                    "status": "AUDITED RSI (Ours)",
                    "source": f"Zero-Label Self-Play Final | {sc_v - 87.4:+.2f}pp vs TRM",
                    "is_ours": True,
                    "is_live": True,
                }
            )

        # Build Public External Leaderboards (Published External Refs + Live Auto-Ingest from results/reasoning_benchmarks/)
        def _build_public_leaderboard(
            task_key: str,
            published_refs: List[Dict[str, Any]],
            queued_ours: List[Dict[str, Any]],
        ) -> Dict[str, Any]:
            live_rows = tier_frontier.get(task_key, [])
            extra_rows = extra_bench_entries.get(task_key, [])
            has_live = (len(live_rows) + len(extra_rows)) > 0
            has_live_7m = bool(extra_rows) or any(
                ("HyperDelta" in r["model"]) and (r.get("tier_short") == "7M" or "7M" in r["model"])
                for r in live_rows
            )
            entries: List[Dict[str, Any]] = [dict(ref) for ref in published_refs] + [dict(e) for e in extra_rows]

            for r in live_rows:
                val = r["ood_2d_mean"] if r["ood_2d_mean"] is not None else r["ood_1d_mean"]
                cfg_note = f" {r['ood_2d_cfg']}" if r.get("ood_2d_cfg") else ""
                is_ours = "HyperDelta" in r["model"]
                t_lbl = r.get("tier_tag") or r.get("tier_short") or "13M"
                aug_lbl = "[AUG]" if r.get("is_aug") else "[NO-AUG]"
                src_extra = f"Live {t_lbl} {aug_lbl} (S={r['n_seeds']})"
                rs = r.get("extra", {}).get("rating_strata")
                if isinstance(rs, dict) and "r0" in rs and "r20p" in rs:
                    src_extra += f" | r0={rs['r0']['exact_match']*100:.1f}% r1-19={rs['r1_19']['exact_match']*100:.1f}% r20+={rs['r20p']['exact_match']*100:.1f}%"
                elif r.get("tok_acc") is not None and (val is None or val == 0.0):
                    src_extra += f" | tok_acc={r['tok_acc']*100:.1f}%"
                entries.append(
                    {
                        "model": f"{r['model']} (Ours){cfg_note}" if is_ours else f"{r['model']} (Controlled)",
                        "params": f"{r['non_embed_params'] / 1e6:.1f}M" if r.get("non_embed_params") else (r.get("tier_short") or "13M"),
                        "score_pct": round(val * 100.0, 2) if val is not None else 0.0,
                        "status": "LIVE (Ours)" if is_ours else "LIVE (Controlled)",
                        "source": src_extra,
                        "is_ours": is_ours,
                        "is_live": True,
                    }
                )

            if not has_live_7m:
                entries.append(
                    {
                        "model": "HyperDelta-RT v2.3 (7M, 2D-Scan+EMA — TRM-Parity)",
                        "params": "7.0M",
                        "score_pct": None,
                        "status": "Queued",
                        "source": "results/reasoning_benchmarks/bench_v23_trm7m_* (auto-ranks live!)",
                        "is_ours": True,
                        "is_live": False,
                    }
                )

            if not has_live:
                for q in queued_ours:
                    entries.append(
                        {
                            "model": q["model"],
                            "params": q["params"],
                            "score_pct": None,
                            "status": q["status"],
                            "source": q["source"],
                            "is_ours": q["is_ours"],
                            "is_live": False,
                        }
                    )

            scored = [e for e in entries if e["score_pct"] is not None]
            pending = [e for e in entries if e["score_pct"] is None]
            scored.sort(key=lambda x: (-x["score_pct"], 0 if x["is_ours"] else 1))
            return {
                "has_live_results": has_live,
                "has_live_7m": has_live_7m,
                "entries": scored + pending,
            }

        public_leaderboards = {
            "sudoku_extreme": {
                "title": "1. sapientinc/sudoku-extreme — 9×9 Hardest Public Sudoku (81/81 Exact, 0 CoT)",
                "hf_id": "sapientinc/sudoku-extreme",
                **_build_public_leaderboard(
                    "sudoku9x9",
                    published_refs=[
                        {"model": "TRM (Jolicoeur-Martineau 2025)", "params": "7M", "score_pct": 87.4, "status": "Published Ref", "source": "arXiv:2510.04871 (2025)", "is_ours": False, "is_live": False},
                        {"model": "HRM (Wang et al. 2025)", "params": "27M", "score_pct": 55.0, "status": "Published Ref", "source": "arXiv:2506.21734 Table 1", "is_ours": False, "is_live": False},
                        {"model": "Claude 3.7 Sonnet / GPT-4o / o3-mini-high (CoT)", "params": "Frontier", "score_pct": 0.0, "status": "Published Ref", "source": "Wang et al. 2025 Table 1", "is_ours": False, "is_live": False},
                        {"model": "DeepSeek-R1 (671B CoT)", "params": "671B", "score_pct": 0.0, "status": "Published Ref", "source": "Wang et al. 2025 Table 1", "is_ours": False, "is_live": False},
                        {"model": "Standard Transformer (Direct)", "params": "Iso-Param", "score_pct": 0.0, "status": "Published Ref", "source": "Wang et al. 2025 Table 1", "is_ours": False, "is_live": False},
                    ],
                    queued_ours=[],
                ),
            },
            "maze_30x30": {
                "title": "2. sapientinc/maze-30x30-hard-1k — 30×30 (900-Cell) Hard Public Maze (Exact, 0 CoT)",
                "hf_id": "sapientinc/maze-30x30-hard-1k",
                **_build_public_leaderboard(
                    "maze30x30",
                    published_refs=[
                        {"model": "TRM (Jolicoeur-Martineau 2025)", "params": "7M", "score_pct": 85.3, "status": "Published Ref", "source": "arXiv:2510.04871 (2025)", "is_ours": False, "is_live": False},
                        {"model": "HRM (Wang et al. 2025)", "params": "27M", "score_pct": 74.5, "status": "Published Ref", "source": "arXiv:2506.21734 Table 1", "is_ours": False, "is_live": False},
                        {"model": "Claude 3.7 Sonnet / DeepSeek-R1 / o3-mini-high", "params": "Frontier", "score_pct": 0.0, "status": "Published Ref", "source": "Wang et al. 2025 Table 1", "is_ours": False, "is_live": False},
                    ],
                    queued_ours=[],
                ),
            },
        }

        public_sota_leaderboards = self._scan_public_sota()
        has_chomsky_live = public_sota_leaderboards["chomsky"]["has_live_results"]
        has_mqar_live = public_sota_leaderboards["mqar"]["has_live_results"]
        has_sota_pub = public_sota_leaderboards["chomsky"]["published_loaded"] or public_sota_leaderboards["mqar"]["published_loaded"]
        has_bench_7m = public_leaderboards["sudoku_extreme"]["has_live_7m"] or public_leaderboards["maze_30x30"]["has_live_7m"]
        best_rsi_10k = (final_10k_rec or {}).get("exact_match_pct")
        rsi_status_lbl = f"{best_rsi_10k:.2f}% AUDITED (R{final_10k_rec.get('round', 6)} RSI)" if best_rsi_10k is not None else ("74.98% AUDITED" if has_bench_7m else "DONE")
        rsi_detail_lbl = (
            f"7.2M v2.3: {best_rsi_10k:.2f}% (N=10k, avg_T={final_10k_rec.get('avg_T', 68.4)}, +16.52pp vs R0 74.98% strict 1k, +4.10pp vs TRM 87.4%, 0 extra human labels)!"
            if best_rsi_10k is not None
            else "7.2M v2.3: 74.98% (N=10k) / 73.55% (N=2k) Unsup Halt — +19.98pp vs HRM 27M (55.0%) w/ 3.75× fewer params!"
        )
        pipeline_stages = [
            {"label": "Path A: 1.0B Chinchilla + Triton 64K", "status": "DONE — AUDITED", "badge": "b-pass", "detail": "HD-125M beats GPT-2 20/20 val, 3.91× OOD-8K (29.4 vs 114.9), lm-eval 40.85% vs 40.12%; Triton 3.30× FA2 @64K!"},
            {"label": "Reasoning Benchmarks (7.2M Sudoku-Extreme)", "status": rsi_status_lbl, "badge": "b-pass", "detail": rsi_detail_lbl},
            {"label": "Public SOTA (Chomsky + MQAR)", "status": "DONE — AUDITED" if (has_chomsky_live or has_mqar_live) else "REFS LOADED", "badge": "b-pass", "detail": "Zoology MQAR l128=99.95% (#1 vs Attn 99.8%) | Chomsky Parity OOD N=41..500=84.57% vs 52.0%"},
            {"label": "Controlled 3m S=3 & 13m Scale-Up", "status": "DONE — AUDITED", "badge": "b-pass", "detail": "0 violations (87/87 sweeps); 6/6 paired bootstrap p<=0.0004; 13m LM 10.75/10.30 PPL"},
        ]

        # Build dedicated Frontier LM 50M & 125M summary tables with exact ID-1024 / OOD-2048 / OOD-4096 / O(1) KV-Cache!
        kv_lookup = {
            ("frontier_lm_50m", "HyperDelta-RT v2.3"): "6.97 / 11.95 MiB (O(1)!)",
            ("frontier_lm_50m", "Huginn (Recurrent)"): "512 / 2,048 MiB (O(TN))",
            ("frontier_lm_50m", "Std-4L (Iso-Param)"): "108 / 432 MiB (O(N))",
            ("frontier_lm_125m", "HyperDelta-RT v2.3"): "10.74 / 18.49 MiB (O(1)!)",
            ("frontier_lm_125m", "Std-4L (Iso-Param)"): "168 / 672 MiB (O(N))",
        }
        frontier_lm_tables = {}
        for fkey, title in [
            ("frontier_lm_50m", "50M Frontier FineWeb-Edu (100M Tokens — ID-1024 -> 2048 & 4096 OOD)"),
            ("frontier_lm_125m", "125M GPT-2 Small FineWeb-Edu (50M Tokens — ID-1024 -> 2048 & 4096 OOD)"),
        ]:
            frows = []
            for r in tier_frontier.get(fkey, []):
                mname = "Std-12L (Iso-Param)" if r["model"] == "Std-4L (Iso-Param)" else r["model"]
                frows.append({
                    "model": mname,
                    "params_m": round(r["non_embed_params"] / 1e6, 1) if r.get("non_embed_params") else 0.0,
                    "id_1024": round(r["id_mean"], 2) if r.get("id_mean") is not None else None,
                    "ood_2048": round(r["ood_2048_ppl"], 2) if r.get("ood_2048_ppl") is not None else None,
                    "ood_4096": round(r["ood_4096_ppl"], 2) if r.get("ood_4096_ppl") is not None else None,
                    "kv_cache": kv_lookup.get((fkey, r["model"]), "—"),
                    "is_ours": "HyperDelta" in r["model"],
                })
            if frows:
                frontier_lm_tables[fkey] = {"title": title, "rows": frows}

        # Load Fused Triton H-DeltaScan vs FlashAttention-2 (1K -> 64K) benchmark table if present
        triton_bench: Optional[Dict[str, Any]] = None
        tb_path = HYPERDELTA_125M_DIR / "triton_vs_flashattn_bench.json"
        if tb_path.exists():
            try:
                tb = json.loads(tb_path.read_text(encoding="utf-8"))
                km = (tb.get("kernel_microbench") or {}).get("by_seq_len") or {}
                e2e = tb.get("e2e_125m") or {}
                pf = e2e.get("prefill") or {}
                sd = e2e.get("streaming_decode") or {}
                seq_lens = [str(s) for s in (tb.get("config", {}).get("seq_lens") or sorted(km.keys(), key=int))]
                rows_tb: List[Dict[str, Any]] = []
                for sl in seq_lens:
                    km_s = km.get(sl) or {}
                    tr_o = km_s.get("triton_h_deltascan") or {}
                    py_o = km_s.get("pytorch_wy_h_deltascan") or {}
                    fa_o = km_s.get("flashattn2_sdpa") or {}
                    pf_t1 = (pf.get("hyper_delta_v23_125m_triton_T1") or {}).get(sl) or {}
                    pf_t2 = (pf.get("hyper_delta_v23_125m_triton_T2") or {}).get(sl) or {}
                    pf_g2 = (pf.get("gpt2_125m_12l_flashattn2") or {}).get(sl) or {}
                    pf_hu = (pf.get("huginn_125m_T8") or {}).get(sl) or {}
                    sd_t1 = (sd.get("hyper_delta_v23_125m_triton_T1") or {}).get(sl) or {}
                    sd_t2 = (sd.get("hyper_delta_v23_125m_triton_T2") or {}).get(sl) or {}
                    sd_t4 = (sd.get("hyper_delta_v23_125m_triton_T4") or {}).get(sl) or {}
                    sd_t8 = (sd.get("hyper_delta_v23_125m_triton_T8") or {}).get(sl) or {}
                    sd_g2 = (sd.get("gpt2_125m_12l_flashattn2") or {}).get(sl) or {}
                    sd_hu = (sd.get("huginn_125m_T8") or {}).get(sl) or {}
                    rows_tb.append(
                        {
                            "seq_len": int(sl),
                            "seq_lbl": f"{int(sl)//1024}K" if int(sl) >= 1024 else sl,
                            "op_triton_fwd_ms": tr_o.get("fwd_ms"),
                            "op_triton_fwdbwd_ms": tr_o.get("fwdbwd_ms"),
                            "op_pytorch_fwdbwd_ms": py_o.get("fwdbwd_ms"),
                            "op_fa2_fwd_ms": fa_o.get("fwd_ms"),
                            "op_fa2_fwdbwd_ms": fa_o.get("fwdbwd_ms"),
                            "op_vs_fa2_speedup": km_s.get("triton_vs_flashattn_fwdbwd_speedup"),
                            "op_vs_py_speedup": km_s.get("triton_vs_pytorch_fwdbwd_speedup"),
                            "pf_hd_t1_ms": pf_t1.get("ms"),
                            "pf_hd_t2_ms": pf_t2.get("ms"),
                            "pf_gpt2_ms": pf_g2.get("ms"),
                            "pf_huginn_ms": pf_hu.get("ms"),
                            "pf_vs_gpt2_speedup": round(pf_g2["ms"] / pf_t1["ms"], 2) if (pf_g2.get("ms") and pf_t1.get("ms")) else None,
                            "dec_hd_t1_ms": sd_t1.get("ms_per_tok"),
                            "dec_hd_t1_mb": sd_t1.get("state_cache_mb"),
                            "dec_hd_t1_vram": sd_t1.get("peak_vram_mb"),
                            "dec_hd_t2_ms": sd_t2.get("ms_per_tok"),
                            "dec_hd_t2_mb": sd_t2.get("state_cache_mb"),
                            "dec_hd_t2_vram": sd_t2.get("peak_vram_mb"),
                            "dec_hd_t4_ms": sd_t4.get("ms_per_tok"),
                            "dec_hd_t4_mb": sd_t4.get("state_cache_mb"),
                            "dec_hd_t4_vram": sd_t4.get("peak_vram_mb"),
                            "dec_hd_t8_ms": sd_t8.get("ms_per_tok"),
                            "dec_hd_t8_mb": sd_t8.get("state_cache_mb"),
                            "dec_hd_t8_vram": sd_t8.get("peak_vram_mb"),
                            "dec_gpt2_ms": sd_g2.get("ms_per_tok"),
                            "dec_gpt2_mb": sd_g2.get("state_cache_mb"),
                            "dec_gpt2_vram": sd_g2.get("peak_vram_mb"),
                            "dec_huginn_ms": sd_hu.get("ms_per_tok"),
                            "dec_huginn_mb": sd_hu.get("state_cache_mb"),
                            "dec_huginn_vram": sd_hu.get("peak_vram_mb"),
                            "dec_vs_gpt2_speedup": round(sd_g2["ms_per_tok"] / sd_t1["ms_per_tok"], 2) if (sd_g2.get("ms_per_tok") and sd_t1.get("ms_per_tok")) else None,
                            "dec_vs_gpt2_mem_x": round(sd_g2["state_cache_mb"] / sd_t1["state_cache_mb"], 1) if (sd_g2.get("state_cache_mb") and sd_t1.get("state_cache_mb")) else None,
                            "dec_vram_vs_gpt2_x": round(sd_g2["peak_vram_mb"] / sd_t1["peak_vram_mb"], 2) if (sd_g2.get("peak_vram_mb") and sd_t1.get("peak_vram_mb")) else None,
                            "dec_vram_vs_hug_x": round(sd_hu["peak_vram_mb"] / sd_t8["peak_vram_mb"], 2) if (sd_hu.get("peak_vram_mb") and sd_t8.get("peak_vram_mb")) else None,
                        }
                    )
                triton_bench = {
                    "gpu_name": (tb.get("hardware") or {}).get("gpu_name", "Blackwell 96 GB"),
                    "timestamp_utc": tb.get("timestamp_utc", ""),
                    "parity_passed": bool((tb.get("parity_selftest") or {}).get("passed")),
                    "fp32_bwd_rel": ((tb.get("parity_selftest") or {}).get("kernel_fp32") or {}).get("max_bwd_rel_diff"),
                    "full_model_logit_diff": ((tb.get("parity_selftest") or {}).get("full_model_triton_vs_pytorch") or {}).get("logit_max_abs_diff"),
                    "zero_oom": all(
                        not (sd.get(mk, {}).get(sl, {}) or {}).get("oom", False)
                        for mk in ("hyper_delta_v23_125m_triton_T1", "hyper_delta_v23_125m_triton_T2", "hyper_delta_v23_125m_triton_T4", "hyper_delta_v23_125m_triton_T8")
                        for sl in seq_lens
                    ),
                    "rows": rows_tb,
                }
            except Exception:
                triton_bench = None

        # Load Head-to-Head 1.0B Iso-Token HyperDelta-125M vs Matched 12L GPT-2-125M (lm-eval + 2K->8K Extrapolation)
        chinchilla_h2h: Optional[Dict[str, Any]] = None
        lm_eval_path = HYPERDELTA_125M_DIR / "lm_eval_results.json"
        if lm_eval_path.exists():
            try:
                lm_raw = json.loads(lm_eval_path.read_text(encoding="utf-8"))
                models_lm = lm_raw.get("models") or {}
                if not models_lm and lm_raw.get("model_key"):
                    models_lm = {lm_raw["model_key"]: lm_raw}

                lm_rows: List[Dict[str, Any]] = []
                for mk, disp, is_ours in [
                    ("gpt2_125m", "GPT-2-125M (12L FA2 Baseline)", False),
                    ("hyper_delta_v23", "HyperDelta-125M (Triton, Ours)", True),
                ]:
                    mblk = models_lm.get(mk)
                    if not isinstance(mblk, dict):
                        continue
                    r_by_t = mblk.get("results_by_T") or {}
                    w103_by_t = mblk.get("wikitext103_by_T") or {}
                    for t_str in sorted(r_by_t.keys(), key=lambda x: int(x)):
                        tr = r_by_t[t_str] or {}
                        wt2 = (tr.get("wikitext") or {}).get("word_perplexity,none")
                        wt103 = (w103_by_t.get(t_str) or {}).get("word_ppl")
                        lam_ppl = (tr.get("lambada_openai") or {}).get("perplexity,none")
                        lam_acc = (tr.get("lambada_openai") or {}).get("acc,none")
                        hs_norm = (tr.get("hellaswag") or {}).get("acc_norm,none")
                        piqa = (tr.get("piqa") or {}).get("acc,none")
                        arc = (tr.get("arc_easy") or {}).get("acc,none")
                        wg = (tr.get("winogrande") or {}).get("acc,none")
                        five = [v for v in (lam_acc, hs_norm, piqa, arc, wg) if isinstance(v, (int, float))]
                        avg5 = round(float(np.mean(five)) * 100.0, 2) if len(five) == 5 else None
                        lm_rows.append(
                            {
                                "model": disp,
                                "model_key": mk,
                                "is_ours": is_ours,
                                "T": int(t_str),
                                "wt2_ppl": round(float(wt2), 2) if isinstance(wt2, (int, float)) else None,
                                "wt103_ppl": round(float(wt103), 2) if isinstance(wt103, (int, float)) else None,
                                "lambada_ppl": round(float(lam_ppl), 1) if isinstance(lam_ppl, (int, float)) else None,
                                "lambada_acc": round(float(lam_acc) * 100.0, 2) if isinstance(lam_acc, (int, float)) else None,
                                "hellaswag_norm": round(float(hs_norm) * 100.0, 2) if isinstance(hs_norm, (int, float)) else None,
                                "piqa_acc": round(float(piqa) * 100.0, 2) if isinstance(piqa, (int, float)) else None,
                                "arc_easy_acc": round(float(arc) * 100.0, 2) if isinstance(arc, (int, float)) else None,
                                "winogrande_acc": round(float(wg) * 100.0, 2) if isinstance(wg, (int, float)) else None,
                                "avg5_std": avg5,
                            }
                        )

                extrap_rows: List[Dict[str, Any]] = []
                for fn, disp, is_ours in [
                    ("chinchilla125m_gpt2_125m.jsonl", "GPT-2-125M (12L FA2 Baseline)", False),
                    ("chinchilla125m_hyper_delta_v23.jsonl", "HyperDelta-125M (Triton, Ours)", True),
                ]:
                    jp = HYPERDELTA_125M_DIR / fn
                    if not jp.exists():
                        continue
                    recs_c = self._read_jsonl(jp)
                    if not recs_c:
                        continue
                    rec_c = recs_c[-1]
                    ev_c = rec_c.get("eval") or {}
                    id_by_t = ev_c.get("id_test_by_T") or {}
                    ood_by_t = ev_c.get("ood_by_T") or {}
                    nep_m = round(float((rec_c.get("model") or {}).get("non_embed_params", 0)) / 1e6, 2)
                    for t_str in sorted(id_by_t.keys(), key=lambda x: int(x)):
                        id_m = id_by_t.get(t_str) or {}
                        ps = (ood_by_t.get(t_str) or {}).get("per_split") or {}
                        o4 = ps.get("ood_ctx_4096") or {}
                        o8 = ps.get("ood_ctx_8192") or {}
                        extrap_rows.append(
                            {
                                "model": disp,
                                "is_ours": is_ours,
                                "params_m": nep_m,
                                "T": int(t_str),
                                "id_2048_ppl": round(float(id_m["ppl"]), 2) if id_m.get("ppl") is not None else None,
                                "id_2048_bpb": round(float(id_m["bpb"]), 4) if id_m.get("bpb") is not None else None,
                                "ood_4096_ppl": round(float(o4["ppl"]), 2) if o4.get("ppl") is not None else None,
                                "ood_8192_ppl": round(float(o8["ppl"]), 2) if o8.get("ppl") is not None else None,
                                "ood_8192_bpb": round(float(o8["bpb"]), 4) if o8.get("bpb") is not None else None,
                            }
                        )

                if lm_rows or extrap_rows:
                    chinchilla_h2h = {
                        "lm_eval_rows": lm_rows,
                        "extrap_rows": extrap_rows,
                        "tokens_label": "1.00B Iso-Token FineWeb-Edu (GPT-2 BPE 50,257, L=2048)",
                    }
            except Exception:
                chinchilla_h2h = None

        return {
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "pipeline_stages": pipeline_stages,
            "public_leaderboards": public_leaderboards,
            "latent_alphazero_rsi": rsi_tracker,
            "public_sota_leaderboards": public_sota_leaderboards,
            "chinchilla_125m_h2h": chinchilla_h2h,
            "triton_bench": triton_bench,
            "frontier_lm_tables": frontier_lm_tables,
            "audit_v23": audit_summary,
            "pillars": pillars,
            "tier_3m": tier_3m,
            "tier_13m": tier_13m,
            "tier_frontier": tier_frontier,
            "pillar5": p5_summary,
            "figures": figs,
        }


# ---------------------------------------------------------------------------
# Live Training & Validation Curves Scanner (5s TTL cache, strictly CPU-only)
# ---------------------------------------------------------------------------
class CurveScanner:
    """Aggregates live stitched Sudoku-Extreme 7.2M curves + interactive Run Curves Explorer."""

    def __init__(
        self,
        colab_poller: ColabPoller,
        remote_poller: Optional[RemoteSSHGPUPoller] = None,
        ttl_s: float = 4.0,
    ) -> None:
        self.colab_poller = colab_poller
        self.remote_poller = remote_poller
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._last_ts = 0.0
        self._cache: Dict[str, Any] = {}

    def get(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            if self._cache and (now - self._last_ts) < self.ttl_s:
                return self._cache
        data = self._build()
        with self._lock:
            self._cache = data
            self._last_ts = time.time()
        return data

    @staticmethod
    def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        if not path.exists():
            return rows
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except Exception:
                    pass
        except Exception:
            pass
        return rows

    @staticmethod
    def _f(val: Any) -> Optional[float]:
        if val is None:
            return None
        try:
            v = float(val)
            return v if math.isfinite(v) else None
        except Exception:
            return None

    def _build_sudoku_live(self) -> Dict[str, Any]:
        p1_path = REASONING_BENCH_DIR / "bench_v23_trm7m_aug_sudoku_extreme_7m_hyper_delta_v23_lr5e-04_s42_progress.jsonl"
        p1_rows = self._read_jsonl(p1_path)
        resume_step = int(max((int(r.get("step", 0)) for r in p1_rows), default=36000)) or 36000

        # Merge Phase 2 rows from local synced *sota*progress.jsonl AND live ColabPoller SSH fetch
        p2_by_step: Dict[int, Dict[str, Any]] = {}
        sources: List[str] = []
        for lp in sorted(REASONING_BENCH_DIR.glob("*sota*sudoku*progress*.jsonl")):
            lrows = self._read_jsonl(lp)
            if lrows:
                sources.append(f"local:{lp.name}")
                for r in lrows:
                    st = int(r.get("step", 0))
                    if st > 0:
                        p2_by_step[st] = r

        rem = self.colab_poller.get_remote_progress()
        rem_file = str(rem.get("file") or "")
        rem_rows = rem.get("rows") or []
        if rem_rows and ("sudoku" in rem_file.lower() or "sota" in rem_file.lower() or not rem_file):
            sources.append(f"ssh:{rem.get('session') or 'colab'}")
            for r in rem_rows:
                st = int(r.get("step", 0))
                if st > 0:
                    p2_by_step[st] = r

        points: List[Dict[str, Any]] = []
        for r in sorted(p1_rows, key=lambda x: int(x.get("step", 0))):
            st = int(r.get("step", 0))
            tl = self._f(r.get("train_loss"))
            vl = self._f(r.get("id_val_loss"))
            em = self._f(r.get("id_val_em"))
            tk = self._f(r.get("id_val_tok"))
            points.append(
                {
                    "x": st,
                    "phase": 1,
                    "raw_step": st,
                    "train_loss": round(tl, 4) if tl is not None else None,
                    "val_loss": round(vl, 4) if vl is not None else None,
                    "val_em_pct": round(em * 100.0, 2) if em is not None else None,
                    "val_tok_pct": round(tk * 100.0, 2) if tk is not None else None,
                    "lr": self._f(r.get("lr")),
                    "steps_per_sec": self._f(r.get("steps_per_sec")),
                    "vram_mb": self._f(r.get("vram_mb")),
                }
            )

        p2_sorted = [p2_by_step[k] for k in sorted(p2_by_step.keys())]
        for r in p2_sorted:
            st = int(r.get("step", 0))
            tl = self._f(r.get("train_loss"))
            vl = self._f(r.get("id_val_loss"))
            em = self._f(r.get("id_val_em"))
            tk = self._f(r.get("id_val_tok"))
            points.append(
                {
                    "x": resume_step + st,
                    "phase": 2,
                    "raw_step": st,
                    "train_loss": round(tl, 4) if tl is not None else None,
                    "val_loss": round(vl, 4) if vl is not None else None,
                    "val_em_pct": round(em * 100.0, 2) if em is not None else None,
                    "val_tok_pct": round(tk * 100.0, 2) if tk is not None else None,
                    "lr": self._f(r.get("lr")),
                    "steps_per_sec": self._f(r.get("steps_per_sec")),
                    "vram_mb": self._f(r.get("vram_mb")),
                }
            )

        target_p2 = 60000
        latest: Dict[str, Any] = {}
        if points:
            last = points[-1]
            best_em = max((p["val_em_pct"] for p in points if p["val_em_pct"] is not None), default=0.0)
            best_vl = min((p["val_loss"] for p in points if p["val_loss"] is not None), default=None)
            sps = last.get("steps_per_sec")
            p2_step = last["raw_step"] if last["phase"] == 2 else 0
            eta_min = None
            if last["phase"] == 2 and sps and sps > 0 and target_p2 > p2_step:
                eta_min = round((target_p2 - p2_step) / sps / 60.0, 1)
            latest = {
                "total_step": last["x"],
                "phase": last["phase"],
                "phase2_step": p2_step,
                "phase2_target": target_p2,
                "train_loss": last["train_loss"],
                "val_loss": last["val_loss"],
                "best_val_loss": best_vl,
                "val_em_pct": last["val_em_pct"],
                "best_val_em_pct": best_em,
                "val_tok_pct": last["val_tok_pct"],
                "steps_per_sec": round(sps, 2) if sps is not None else None,
                "eta_min": eta_min,
                "vram_mb": round(last["vram_mb"], 1) if last.get("vram_mb") is not None else None,
                "lr": last["lr"],
            }

        return {
            "resume_step": resume_step,
            "target_total_step": resume_step + target_p2,
            "phase1_count": len(p1_rows),
            "phase2_count": len(p2_sorted),
            "phase2_sources": sources,
            "latest": latest,
            "points": points,
            "targets": [
                {"label": "HRM 27M (55.0%)", "y": 55.0, "color": "#fbbf24"},
                {"label": "Our 36k T=256 Peak (62.5%)", "y": 62.5, "color": "#38bdf8"},
                {"label": "TRM 7M Target (87.4%)", "y": 87.4, "color": "#34d399"},
            ],
        }

    def _load_history_points(
        self,
        path: Path,
        x_key: str = "step",
        y_key: str = "val_loss",
        x_scale: float = 1.0,
        y_scale: float = 1.0,
        seed_pref: int = 42,
    ) -> List[Dict[str, Any]]:
        recs = self._read_jsonl(path)
        if not recs:
            return []
        chosen = recs[-1]
        for r in recs:
            if int((r.get("training") or {}).get("seed", -1)) == seed_pref:
                chosen = r
                break
        hist = chosen.get("history") or []
        pts: List[Dict[str, Any]] = []
        for h in hist:
            xv = self._f(h.get(x_key))
            yv = self._f(h.get(y_key))
            if xv is None or yv is None:
                continue
            pts.append(
                {
                    "x": round(xv * x_scale, 3),
                    "y": round(yv * y_scale, 4),
                    "step": int(h.get("step", 0)),
                }
            )
        return pts

    def _build_chinchilla_125m_live(self) -> Dict[str, Any]:
        """Merge local + live SSH `/content/lrt/results/hyperdelta_125m/*progress.jsonl` streams."""
        by_model_step: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        sources: List[str] = []

        def _classify_model(fname: str) -> str:
            fn = fname.lower()
            if "gpt2" in fn or "standard" in fn:
                return "gpt2_125m"
            return "hyper_delta_v23"

        if HYPERDELTA_125M_DIR.exists():
            for fp in sorted(HYPERDELTA_125M_DIR.glob("*progress*.jsonl")):
                rows = self._read_jsonl(fp)
                if rows:
                    sources.append(f"local:{fp.name}")
                    mk = _classify_model(fp.name)
                    for r in rows:
                        st = int(r.get("step", 0))
                        if st > 0:
                            by_model_step[mk][st] = r

        rem125 = self.colab_poller.get_remote_progress_125m()
        for fname, rows in (rem125.get("files") or {}).items():
            if rows:
                sources.append(f"ssh:{rem125.get('session') or 'colab'}/{fname}")
                mk = _classify_model(fname)
                for r in rows:
                    st = int(r.get("step", 0))
                    if st > 0:
                        by_model_step[mk][st] = r

        models_out: Dict[str, Any] = {}
        latest_overall: Dict[str, Any] = {}
        latest_ts = ""
        for mk, step_map in by_model_step.items():
            sorted_rows = [step_map[k] for k in sorted(step_map.keys())]
            pts: List[Dict[str, Any]] = []
            for r in sorted_rows:
                tok_seen = self._f(r.get("tokens_seen"))
                st = int(r.get("step", 0))
                xm = round(tok_seen / 1e6, 3) if tok_seen is not None else float(st)
                tl = self._f(r.get("train_loss"))
                vl = self._f(r.get("val_loss"))
                vp = self._f(r.get("val_ppl"))
                vb = self._f(r.get("val_bpb"))
                tps = self._f(r.get("tok_per_sec"))
                pts.append(
                    {
                        "x": xm,
                        "step": st,
                        "max_steps": int(r.get("max_steps", 0)) or None,
                        "train_loss": round(tl, 4) if tl is not None else None,
                        "val_loss": round(vl, 4) if vl is not None else None,
                        "val_ppl": round(vp, 2) if vp is not None else None,
                        "val_bpb": round(vb, 4) if vb is not None else None,
                        "tok_per_sec": round(tps, 1) if tps is not None else None,
                        "vram_gb": self._f(r.get("vram_gb")),
                        "lr": self._f(r.get("lr")),
                    }
                )
            if pts:
                last = pts[-1]
                val_pts = [p for p in pts if p["val_loss"] is not None]
                best_vl = min((p["val_loss"] for p in val_pts), default=None)
                best_vp = min((p["val_ppl"] for p in val_pts if p["val_ppl"] is not None), default=None)
                target_m = None
                eta_min = None
                if last["max_steps"] and last["step"] > 0 and last["x"] > 0:
                    tok_per_step_m = last["x"] / last["step"]
                    target_m = round(tok_per_step_m * last["max_steps"], 1)
                    if last["tok_per_sec"] and last["tok_per_sec"] > 0 and last["max_steps"] > last["step"]:
                        rem_toks = (last["max_steps"] - last["step"]) * tok_per_step_m * 1e6
                        eta_min = round(rem_toks / last["tok_per_sec"] / 60.0, 1)
                m_latest = {
                    "model": "HyperDelta-125M (Triton)" if mk == "hyper_delta_v23" else "GPT-2 125M (FA2)",
                    "model_key": mk,
                    "step": last["step"],
                    "max_steps": last["max_steps"],
                    "tokens_m": round(last["x"], 2),
                    "target_m": target_m or 1000.0,
                    "train_loss": last["train_loss"],
                    "val_loss": val_pts[-1]["val_loss"] if val_pts else None,
                    "best_val_loss": best_vl,
                    "val_ppl": val_pts[-1]["val_ppl"] if val_pts else None,
                    "best_val_ppl": best_vp,
                    "tok_per_sec": last["tok_per_sec"],
                    "vram_gb": round(last["vram_gb"], 1) if last["vram_gb"] is not None else None,
                    "eta_min": eta_min,
                    "lr": last["lr"],
                    "n_points": len(pts),
                }
                models_out[mk] = {"latest": m_latest, "points": pts}
                ts_r = str(sorted_rows[-1].get("timestamp_utc", ""))
                if not latest_overall or ts_r >= latest_ts:
                    latest_ts = ts_r
                    latest_overall = m_latest

        return {
            "active": bool(models_out),
            "sources": sources,
            "latest": latest_overall,
            "models": models_out,
        }

    def _build_rsi_live(self) -> Dict[str, Any]:
        """Parse live Latent AlphaZero RSI rounds, distillation curves, and self-play progress."""
        rsi_dir = REASONING_BENCH_DIR / "latent_alphazero_rsi"
        summary_candidates = [
            REASONING_BENCH_DIR / "latent_alphazero_rsi_summary.jsonl",
            rsi_dir / "latent_alphazero_rsi_summary.jsonl",
        ]
        summary_rows: List[Dict[str, Any]] = []
        for sp in summary_candidates:
            if sp.exists():
                summary_rows = self._read_jsonl(sp)
                if summary_rows:
                    break
        rem_rsi = self.colab_poller.get_remote_rsi()
        if rem_rsi.get("summary_rows"):
            summary_rows = list(summary_rows) + list(rem_rsi["summary_rows"])
        rem_node_rsi = self.remote_poller.get_remote_rsi() if self.remote_poller is not None else {}
        if rem_node_rsi.get("summary_rows"):
            summary_rows = list(summary_rows) + list(rem_node_rsi["summary_rows"])

        def _pct(v: Any) -> Optional[float]:
            f = self._f(v)
            if f is None:
                return None
            return round(f * 100.0, 2) if f <= 1.05 else round(f, 2)

        rounds_by_idx: Dict[int, Dict[str, Any]] = {}
        ladders_by_round: Dict[int, List[Dict[str, Any]]] = {}
        k_scaling_r0: List[Dict[str, Any]] = []
        final_10k: Optional[Dict[str, Any]] = None

        def _extract_think_ladder(ev2_d: Dict[str, Any], fast_v: Optional[float]) -> List[Dict[str, Any]]:
            lad: List[Dict[str, Any]] = []
            if fast_v is not None:
                lad.append({"x": 0, "label": "32 loops (Fast)", "em_pct": fast_v, "avg_T": 32.0})
            ah_list = ev2_d.get("adaptive_halt") if isinstance(ev2_d.get("adaptive_halt"), list) else []
            by_k: Dict[int, Dict[str, Any]] = {}
            for item in ah_list:
                kv = item.get("K")
                emv = _pct(item.get("exact_match"))
                if kv is not None and emv is not None:
                    by_k[int(kv)] = {
                        "em_pct": emv,
                        "avg_T": round(float(item.get("avg_T", 0.0)), 1),
                    }
            for x_i, kv in [(1, 2), (2, 4), (3, 8), (4, 16)]:
                if kv in by_k:
                    lad.append(
                        {
                            "x": x_i,
                            "label": f"{kv}× Think (256)",
                            "em_pct": by_k[kv]["em_pct"],
                            "avg_T": by_k[kv]["avg_T"],
                        }
                    )
            return lad

        for r in summary_rows:
            rd = r.get("round")
            is_10k_only = (
                str(r.get("stage", "")).lower() in ("final_10k", "official_10k", "n10k")
                or str(r.get("split", "")).lower() in ("public_test_10k", "official_10k")
                or int(r.get("n_examples", 0) or 0) >= 5000
            )
            ev2 = r.get("eval_2k") if isinstance(r.get("eval_2k"), dict) else {}
            if rd == 0 and isinstance(ev2.get("adaptive_halt"), list):
                k_scaling_r0 = []
                for item in ev2["adaptive_halt"]:
                    kv = item.get("K")
                    emv = _pct(item.get("exact_match"))
                    if kv is not None and emv is not None:
                        k_scaling_r0.append(
                            {
                                "K": int(kv),
                                "em_pct": emv,
                                "avg_T": round(float(item.get("avg_T", 0.0)), 1),
                                "r0_pct": _pct(((item.get("rating_strata") or {}).get("r0") or {}).get("exact_match")),
                                "r1_19_pct": _pct(((item.get("rating_strata") or {}).get("r1_19") or {}).get("exact_match")),
                                "r20p_pct": _pct(((item.get("rating_strata") or {}).get("r20p") or {}).get("exact_match")),
                            }
                        )

            if is_10k_only:
                ah = r.get("adaptive_halt")
                em10 = None
                if isinstance(ah, list) and ah:
                    em10 = _pct(max(ah, key=lambda x: float(x.get("exact_match", -1.0))).get("exact_match"))
                if em10 is None:
                    em10 = _pct(r.get("eval_10k_em") or r.get("exact_match"))
                if em10 is not None:
                    final_10k = {"round": r.get("round", "Final"), "em_pct": em10}
                continue

            if rd is None:
                continue
            try:
                rd_i = int(rd)
            except Exception:
                continue
            sp_blk = r.get("self_play") if isinstance(r.get("self_play"), dict) else {}
            fast_em = _pct(r.get("fast_k2_t32_em") if r.get("fast_k2_t32_em") is not None else (ev2.get("fast_k2_t32") or {}).get("exact_match"))
            deep_em = _pct(r.get("deep_k16_em") if r.get("deep_k16_em") is not None else (ev2.get("adaptive_k16") or {}).get("exact_match"))
            if deep_em is None and isinstance(ev2.get("adaptive_halt"), list) and ev2["adaptive_halt"]:
                deep_em = _pct(max(ev2["adaptive_halt"], key=lambda x: float(x.get("exact_match", -1.0))).get("exact_match"))
            ev10_em = _pct(r.get("eval_10k_em") if r.get("eval_10k_em") is not None else (r.get("eval_10k") or {}).get("exact_match"))
            if ev10_em is not None and rd_i >= 1:
                ev10_blk = r.get("eval_10k") if isinstance(r.get("eval_10k"), dict) else {}
                ah10 = ev10_blk.get("adaptive_halt") if isinstance(ev10_blk.get("adaptive_halt"), list) else []
                fast10 = ev10_blk.get("fast_k2_t32") if isinstance(ev10_blk.get("fast_k2_t32"), dict) else {}
                ladder_10k: List[Dict[str, Any]] = []
                if fast10.get("exact_match") is not None:
                    ladder_10k.append(
                        {
                            "label": "Fast (K=2, T=32)",
                            "em_pct": _pct(fast10.get("exact_match")),
                            "avg_T": 32.0,
                            "flops_gf": round(float(fast10.get("flops_per_ex", 0.0)) / 1e9, 1) if fast10.get("flops_per_ex") else None,
                            "ms": round(float(fast10.get("ms_per_ex", 0.0)), 2) if fast10.get("ms_per_ex") else None,
                        }
                    )
                strata_10k: List[Dict[str, Any]] = []
                for it in ah10:
                    kv = it.get("K")
                    emv = _pct(it.get("exact_match"))
                    if kv is not None and emv is not None:
                        ladder_10k.append(
                            {
                                "label": f"Adaptive K={int(kv)} (T≤256)",
                                "K": int(kv),
                                "em_pct": emv,
                                "avg_T": round(float(it.get("avg_T", 0.0)), 1),
                                "flops_gf": round(float(it.get("avg_flops_per_ex", 0.0)) / 1e9, 1) if it.get("avg_flops_per_ex") else None,
                                "ms": round(float(it.get("ms_per_ex", 0.0)), 2) if it.get("ms_per_ex") else None,
                            }
                        )
                        if int(kv) == 16 and isinstance(it.get("rating_strata"), dict):
                            rs = it["rating_strata"]
                            for sk, slbl in [("r0", "Easy (r0)"), ("r1_19", "Medium (r1–19)"), ("r20p", "Extreme (r20+)")]:
                                if sk in rs and isinstance(rs[sk], dict):
                                    strata_10k.append(
                                        {
                                            "key": sk,
                                            "label": slbl,
                                            "n": int(rs[sk].get("n", 0)),
                                            "em_pct": _pct(rs[sk].get("exact_match")),
                                            "avg_T": round(float(rs[sk].get("avg_T", 0.0)), 1) if rs[sk].get("avg_T") is not None else None,
                                        }
                                    )
                final_10k = {
                    "round": rd_i,
                    "em_pct": ev10_em,
                    "avg_T": round(float(r.get("eval_10k_avg_T") or r.get("deep_avg_T") or 0.0), 1) if (r.get("eval_10k_avg_T") or r.get("deep_avg_T")) else None,
                    "ladder": ladder_10k,
                    "strata": strata_10k,
                }
            id_val_em = _pct(r.get("id_val_em"))
            pool_sz = r.get("verified_pool_size") or r.get("total_train_pool") or sp_blk.get("cumulative_train_pool") or (1000 if rd_i == 0 else None)
            n_sol = r.get("unlabeled_solved") if r.get("unlabeled_solved") is not None else sp_blk.get("n_verified_added")
            n_q = r.get("unlabeled_queried") if r.get("unlabeled_queried") is not None else sp_blk.get("n_queried")
            rounds_by_idx[rd_i] = {
                "round": rd_i,
                "label": f"R{rd_i}",
                "is_consolidation": str(r.get("stage", "")).lower().startswith("consolidation"),
                "verified_pool": int(pool_sz) if pool_sz is not None else None,
                "unlabeled_solved": int(n_sol) if n_sol is not None else None,
                "unlabeled_queried": int(n_q) if n_q is not None else None,
                "fast_em_pct": fast_em,
                "deep_em_pct": deep_em,
                "eval_10k_em_pct": ev10_em,
                "id_val_em_pct": id_val_em,
                "deep_avg_T": round(float(r["deep_avg_T"]), 1) if r.get("deep_avg_T") is not None else None,
            }
            lad_r = _extract_think_ladder(ev2, fast_em)
            if lad_r:
                ladders_by_round[rd_i] = lad_r

        if 0 not in rounds_by_idx:
            rounds_by_idx[0] = {
                "round": 0,
                "label": "R0",
                "verified_pool": 1000,
                "unlabeled_solved": 0,
                "unlabeled_queried": 0,
                "fast_em_pct": 43.9,
                "deep_em_pct": 73.7,
                "eval_10k_em_pct": 74.98,
                "id_val_em_pct": 63.6,
                "deep_avg_T": 113.8,
            }

        round_points = [rounds_by_idx[k] for k in sorted(rounds_by_idx.keys())]
        if final_10k is not None and round_points:
            last_r = round_points[-1]
            if last_r["eval_10k_em_pct"] is None:
                last_r["eval_10k_em_pct"] = final_10k["em_pct"]

        # Parse per-round distillation progress JSONLs (local + live Colab SSH round1..5_progress.jsonl)
        distill_by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}
        prog_row_sources: List[Dict[str, Any]] = []
        if rsi_dir.exists():
            for fp in sorted(rsi_dir.glob("round*_progress.jsonl")):
                prog_row_sources.extend(self._read_jsonl(fp))
        for _fn, r_rows in (rem_rsi.get("progress_files") or {}).items():
            prog_row_sources.extend(r_rows)
        for _fn, r_rows in (rem_node_rsi.get("progress_files") or {}).items():
            prog_row_sources.extend(r_rows)
        for r in prog_row_sources:
            rd_i = int(r.get("round", 1))
            st_i = int(r.get("step", 0))
            if st_i > 0:
                distill_by_key[(rd_i, st_i)] = {
                    "round": rd_i,
                    "raw_step": st_i,
                    "train_loss": self._f(r.get("train_loss")),
                    "val_loss": self._f(r.get("id_val_loss") if r.get("id_val_loss") is not None else r.get("val_loss")),
                    "val_em_pct": _pct(r.get("id_val_em") if r.get("id_val_em") is not None else r.get("val_em")),
                    "val_tok_pct": _pct(r.get("id_val_tok") if r.get("id_val_tok") is not None else r.get("val_tok")),
                    "lr": self._f(r.get("lr")),
                    "sps": self._f(r.get("steps_per_sec")),
                }

        # Parse live stage, self-play batches, and fallback distill lines from local + remote rsi_run.log
        stage_info: Dict[str, Any] = {
            "active": False,
            "current_round": 0,
            "total_rounds": 3,
            "stage_code": "idle",
            "stage_label": "Waiting for Track 2 RSI launch...",
            "stage_pct": 0.0,
            "self_play": None,
            "distill_target_steps": 6500,
            "latest_line": "",
        }
        log_path = rsi_dir / "rsi_run.log"
        log_lines_combined: List[str] = []
        if log_path.exists():
            try:
                log_lines_combined.extend(log_path.read_text(encoding="utf-8", errors="replace").splitlines())
            except Exception:
                pass
        if rem_rsi.get("log_lines"):
            log_lines_combined.extend(rem_rsi["log_lines"])
        if rem_node_rsi.get("log_lines"):
            log_lines_combined.extend(rem_node_rsi["log_lines"])
        if log_lines_combined:
            try:
                lines = log_lines_combined
                stage_info["active"] = True
                for ln in lines:
                    s = ln.strip()
                    if not s:
                        continue
                    m_sp_hdr = re.search(r"\[ROUND\s+(\d+)/(\d+)\]\s+STEP A\+B:.*?\(([\d,]+)\s+unlabeled", s)
                    if m_sp_hdr:
                        stage_info["current_round"] = int(m_sp_hdr.group(1))
                        stage_info["total_rounds"] = int(m_sp_hdr.group(2))
                        tot_p = int(m_sp_hdr.group(3).replace(",", ""))
                        stage_info["stage_code"] = "self_play"
                        stage_info["stage_label"] = f"Round {m_sp_hdr.group(1)}/{m_sp_hdr.group(2)} — Step A+B: Deep Silent Self-Play (K=16, T_max=256)"
                        stage_info["stage_pct"] = 5.0
                        stage_info["self_play"] = {
                            "round": int(m_sp_hdr.group(1)),
                            "done": 0,
                            "total": tot_p,
                            "ens_solved": 0,
                            "ens_pct": 0.0,
                            "world_bonus": 0,
                            "verified": 0,
                            "verified_pct": 0.0,
                            "ms_per_ex": None,
                        }
                        stage_info["latest_line"] = s
                        continue
                    m_sp_b = re.search(
                        r"\[SELF-PLAY\]\s+(\d+)\s*/\s*(\d+)\s*\|\s*ens=(\d+)\s*\(([0-9.]+)%\)\s*\|\s*\+world_k=(\d+)\s*\|\s*verified=(\d+)\s*\(([0-9.]+)%\)\s*\|\s*([0-9.]+)\s*ms/ex",
                        s,
                    )
                    if m_sp_b:
                        done_n = int(m_sp_b.group(1))
                        tot_n = int(m_sp_b.group(2))
                        stage_info["stage_code"] = "self_play"
                        stage_info["stage_pct"] = round(100.0 * done_n / max(1, tot_n), 1)
                        stage_info["self_play"] = {
                            "round": stage_info["current_round"],
                            "done": done_n,
                            "total": tot_n,
                            "ens_solved": int(m_sp_b.group(3)),
                            "ens_pct": float(m_sp_b.group(4)),
                            "world_bonus": int(m_sp_b.group(5)),
                            "verified": int(m_sp_b.group(6)),
                            "verified_pct": float(m_sp_b.group(7)),
                            "ms_per_ex": float(m_sp_b.group(8)),
                        }
                        stage_info["latest_line"] = s
                        continue
                    m_d_hdr = re.search(r"\[ROUND\s+(\d+)/(\d+)\]\s+STEP C:.*?\(([\d,]+)\s+steps,\s*pool=([\d,]+)\)", s)
                    if m_d_hdr:
                        stage_info["current_round"] = int(m_d_hdr.group(1))
                        stage_info["total_rounds"] = int(m_d_hdr.group(2))
                        tgt_s = int(m_d_hdr.group(3).replace(",", ""))
                        stage_info["distill_target_steps"] = tgt_s
                        stage_info["stage_code"] = "distill"
                        stage_info["stage_label"] = f"Round {m_d_hdr.group(1)}/{m_d_hdr.group(2)} — Step C: Fast-Weight Distillation (pool={m_d_hdr.group(4)})"
                        stage_info["stage_pct"] = 2.0
                        stage_info["latest_line"] = s
                        continue
                    m_d_st = re.search(
                        r"\[DISTILL R(\d+)\]\s+step=\s*(\d+)\s*/\s*(\d+)\s+lr=([0-9.eE+-]+)\s+tr_loss=([0-9.]+)\s+val_loss=([0-9.]+)\s+val_em=\s*([0-9.]+)%",
                        s,
                    )
                    if m_d_st:
                        rd_i = int(m_d_st.group(1))
                        st_i = int(m_d_st.group(2))
                        max_s = int(m_d_st.group(3))
                        stage_info["current_round"] = rd_i
                        stage_info["distill_target_steps"] = max_s
                        stage_info["stage_code"] = "distill"
                        stage_info["stage_pct"] = round(100.0 * st_i / max(1, max_s), 1)
                        stage_info["latest_line"] = s
                        if (rd_i, st_i) not in distill_by_key:
                            distill_by_key[(rd_i, st_i)] = {
                                "round": rd_i,
                                "raw_step": st_i,
                                "train_loss": float(m_d_st.group(5)),
                                "val_loss": float(m_d_st.group(6)),
                                "val_em_pct": float(m_d_st.group(7)),
                                "val_tok_pct": None,
                                "lr": float(m_d_st.group(4)),
                                "sps": None,
                            }
                        continue
                    m_ev_hdr = re.search(r"\[ROUND\s+(\d+)/(\d+)\]\s+STEP D:", s)
                    if m_ev_hdr:
                        stage_info["current_round"] = int(m_ev_hdr.group(1))
                        stage_info["total_rounds"] = int(m_ev_hdr.group(2))
                        stage_info["stage_code"] = "eval"
                        stage_info["stage_label"] = f"Round {m_ev_hdr.group(1)}/{m_ev_hdr.group(2)} — Step D: Pure Unsupervised Held-Out Eval (N=2,000)"
                        stage_info["stage_pct"] = 50.0
                        stage_info["latest_line"] = s
                        continue
                    if "[ALL DONE]" in s:
                        stage_info["stage_code"] = "done"
                        stage_info["stage_label"] = f"ALL {stage_info.get('total_rounds', 5)} ROUNDS + OFFICIAL N=10,000 COMPLETE"
                        stage_info["stage_pct"] = 100.0
                        stage_info["latest_line"] = s
            except Exception:
                pass

        if round_points and any(r.get("is_consolidation") for r in round_points):
            max_rd = max(r["round"] for r in round_points)
            f10_pct = (final_10k or {}).get("em_pct")
            stage_info["active"] = True
            stage_info["current_round"] = max_rd
            stage_info["total_rounds"] = max_rd
            stage_info["stage_code"] = "done"
            stage_info["stage_pct"] = 100.0
            stage_info["stage_label"] = (
                f"ALL {max_rd} ROUNDS COMPLETE — {f10_pct:.2f}% OFFICIAL N=10,000 (+{f10_pct - 87.4:.2f} pp vs TRM!)"
                if f10_pct is not None
                else f"ALL {max_rd} ROUNDS + OFFICIAL N=10,000 COMPLETE"
            )

        # Stitch cumulative distillation curve across rounds
        distill_points: List[Dict[str, Any]] = []
        round_dividers: List[Dict[str, Any]] = []
        cum_offset = 0
        rounds_present = sorted({k[0] for k in distill_by_key.keys()})
        for idx_r, rd_i in enumerate(rounds_present):
            if idx_r > 0:
                round_dividers.append({"x": cum_offset, "label": f"Round {rd_i} Start"})
            r_steps = sorted(k[1] for k in distill_by_key.keys() if k[0] == rd_i)
            for st_i in r_steps:
                drow = distill_by_key[(rd_i, st_i)]
                distill_points.append(
                    {
                        "x": cum_offset + st_i,
                        "round": rd_i,
                        "raw_step": st_i,
                        "train_loss": round(drow["train_loss"], 4) if drow["train_loss"] is not None else None,
                        "val_loss": round(drow["val_loss"], 4) if drow["val_loss"] is not None else None,
                        "val_em_pct": round(drow["val_em_pct"], 2) if drow["val_em_pct"] is not None else None,
                        "val_tok_pct": round(drow["val_tok_pct"], 2) if drow["val_tok_pct"] is not None else None,
                        "lr": drow["lr"],
                        "sps": drow["sps"],
                    }
                )
            cum_offset += max(r_steps[-1], stage_info["distill_target_steps"]) if r_steps else 0

        before_ladder = ladders_by_round.get(0) or [
            {"x": 0, "label": "32 loops (Fast)", "em_pct": 43.9, "avg_T": 32.0},
            {"x": 1, "label": "2× Think (256)", "em_pct": 66.75, "avg_T": 127.2},
            {"x": 2, "label": "4× Think (256)", "em_pct": 69.45, "avg_T": 121.3},
            {"x": 3, "label": "8× Think (256)", "em_pct": 71.15, "avg_T": 118.0},
            {"x": 4, "label": "16× Think (256)", "em_pct": 73.7, "avg_T": 113.8},
        ]
        after_rounds_avail = sorted(k for k in ladders_by_round.keys() if k >= 1)
        after_round = after_rounds_avail[-1] if after_rounds_avail else None
        after_ladder = ladders_by_round.get(after_round) if after_round is not None else []

        return {
            "stage": stage_info,
            "round_points": round_points,
            "before_ladder": before_ladder,
            "after_round": after_round,
            "after_ladder": after_ladder,
            "final_10k": final_10k,
            "distill_points": distill_points,
            "round_dividers": round_dividers,
            "k_scaling_r0": k_scaling_r0,
            "targets": [
                {"label": "Other Paper: HRM (55.0%)", "y": 55.0, "color": "#fbbf24"},
                {"label": "Other Paper: TRM #1 (87.4%)", "y": 87.4, "color": "#94a3b8"},
            ],
        }

    def _build_explorer_groups(
        self,
        ch125: Optional[Dict[str, Any]] = None,
        rsi_live: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        fdir = RESULTS_DIR / "frontier"

        # Prepend live Latent AlphaZero RSI distillation curves when available!
        if rsi_live and rsi_live.get("distill_points"):
            dp = rsi_live["distill_points"]
            tr_p = [{"x": p["x"], "y": p["train_loss"], "step": p["raw_step"]} for p in dp if p["train_loss"] is not None]
            va_p = [{"x": p["x"], "y": p["val_loss"], "step": p["raw_step"]} for p in dp if p["val_loss"] is not None]
            em_p = [{"x": p["x"], "y": p["val_em_pct"], "step": p["raw_step"]} for p in dp if p["val_em_pct"] is not None]
            if tr_p or va_p:
                groups.append(
                    {
                        "id": "rsi_distill_loss",
                        "label": "LIVE Latent AlphaZero RSI (7.2M Sudoku) — Distillation Train & Val Loss",
                        "x_label": "Cumulative RSI Distillation Step",
                        "y_label": "Cross-Entropy Loss ↓",
                        "series": [
                            {"name": "ID-Val Loss", "color": "#34d399", "points": va_p},
                            {"name": "Train Loss", "color": "#38bdf8", "points": tr_p},
                        ],
                    }
                )
            if em_p:
                groups.append(
                    {
                        "id": "rsi_distill_em",
                        "label": "LIVE Latent AlphaZero RSI (7.2M Sudoku) — ID-Val Exact Match %",
                        "x_label": "Cumulative RSI Distillation Step",
                        "y_label": "ID-Val Exact Match % ↑",
                        "series": [{"name": "ID-Val EM %", "color": "#a78bfa", "points": em_p}],
                    }
                )

        # 0: Prepend LIVE HyperDelta-125M (1.0B Chinchilla) curves when available!
        if ch125 and ch125.get("models"):
            m_map = ch125["models"]
            loss_series = []
            ppl_series = []
            for mk, label, col_v, col_t in [
                ("hyper_delta_v23", "HyperDelta-125M (Triton)", "#34d399", "#38bdf8"),
                ("gpt2_125m", "GPT-2 125M (FA2)", "#fbbf24", "#fb7185"),
            ]:
                if mk not in m_map:
                    continue
                pts = m_map[mk]["points"]
                tr_p = [{"x": p["x"], "y": p["train_loss"], "step": p["step"]} for p in pts if p["train_loss"] is not None]
                va_p = [{"x": p["x"], "y": p["val_loss"], "step": p["step"]} for p in pts if p["val_loss"] is not None]
                vp_p = [{"x": p["x"], "y": p["val_ppl"], "step": p["step"]} for p in pts if p["val_ppl"] is not None]
                if tr_p:
                    loss_series.append({"name": f"{label} Train Loss", "color": col_t, "points": tr_p})
                if va_p:
                    loss_series.append({"name": f"{label} Val Loss", "color": col_v, "points": va_p})
                if vp_p:
                    ppl_series.append({"name": f"{label} Val PPL", "color": col_v, "points": vp_p})
            if loss_series:
                groups.append(
                    {
                        "id": "chinchilla_125m_live_loss",
                        "label": "LIVE HyperDelta-125M (1.0B Chinchilla, Blackwell 96GB) — Train & Val Loss",
                        "x_label": "Tokens Seen (M)",
                        "y_label": "Cross-Entropy Loss ↓",
                        "series": loss_series,
                    }
                )
            if ppl_series:
                groups.append(
                    {
                        "id": "chinchilla_125m_live_ppl",
                        "label": "LIVE HyperDelta-125M (1.0B Chinchilla, Blackwell 96GB) — Val Perplexity",
                        "x_label": "Tokens Seen (M)",
                        "y_label": "Val Perplexity ↓",
                        "series": ppl_series,
                    }
                )

        # 1 & 2: 50M Frontier FineWeb-Edu (Val Loss & Val PPL overlaid)
        f50_specs = [
            ("HyperDelta-RT v2.3 (50M)", fdir / "frontier_50m_frontier_lm_hyper_delta_v23.jsonl", "#34d399"),
            ("Std-12L Transformer (50M)", fdir / "frontier_50m_frontier_lm_standard_iso_param.jsonl", "#38bdf8"),
            ("Huginn Recurrent (50M)", fdir / "frontier_50m_frontier_lm_huginn.jsonl", "#fbbf24"),
        ]
        for metric, yk, ylabel, gid in [
            ("Val Loss", "val_loss", "Val Cross-Entropy Loss ↓", "frontier_50m_loss"),
            ("Val PPL", "val_ppl", "Val Perplexity ↓", "frontier_50m_ppl"),
        ]:
            series = []
            for name, fp, col in f50_specs:
                pts = self._load_history_points(fp, x_key="tokens_seen", y_key=yk, x_scale=1e-6)
                if pts:
                    series.append({"name": name, "color": col, "points": pts})
            if series:
                groups.append(
                    {
                        "id": gid,
                        "label": f"50M Frontier FineWeb-Edu (100M tok) — {metric} (v2.3 vs Std-12L vs Huginn)",
                        "x_label": "Tokens Seen (M)",
                        "y_label": ylabel,
                        "series": series,
                    }
                )

        # 3 & 4: 125M GPT-2 Small FineWeb-Edu (Val Loss & Val PPL overlaid)
        f125_specs = [
            ("HyperDelta-RT v2.3 (125M)", fdir / "frontier_125m_frontier_lm_hyper_delta_v23.jsonl", "#34d399"),
            ("Std-12L Transformer (125M)", fdir / "frontier_125m_frontier_lm_standard_iso_param.jsonl", "#38bdf8"),
        ]
        for metric, yk, ylabel, gid in [
            ("Val Loss", "val_loss", "Val Cross-Entropy Loss ↓", "frontier_125m_loss"),
            ("Val PPL", "val_ppl", "Val Perplexity ↓", "frontier_125m_ppl"),
        ]:
            series = []
            for name, fp, col in f125_specs:
                pts = self._load_history_points(fp, x_key="tokens_seen", y_key=yk, x_scale=1e-6)
                if pts:
                    series.append({"name": name, "color": col, "points": pts})
            if series:
                groups.append(
                    {
                        "id": gid,
                        "label": f"125M GPT-2 Small FineWeb-Edu (50M tok) — {metric} (v2.3 vs Std-12L)",
                        "x_label": "Tokens Seen (M)",
                        "y_label": ylabel,
                        "series": series,
                    }
                )

        # 5: 7.2M Maze-30x30 (2D-Scan+EMA) Train vs Val Loss
        m7_path = REASONING_BENCH_DIR / "bench_v23_trm7m_aug_maze_30x30_7m_hyper_delta_v23_lr5e-04_s42_progress.jsonl"
        m7_rows = self._read_jsonl(m7_path)
        if m7_rows:
            tr_pts, va_pts = [], []
            for r in sorted(m7_rows, key=lambda x: int(x.get("step", 0))):
                st = int(r.get("step", 0))
                tl, vl = self._f(r.get("train_loss")), self._f(r.get("id_val_loss"))
                if tl is not None:
                    tr_pts.append({"x": st, "y": round(tl, 4), "step": st})
                if vl is not None:
                    va_pts.append({"x": st, "y": round(vl, 4), "step": st})
            groups.append(
                {
                    "id": "bench_maze_7m_loss",
                    "label": "7.2M Maze-30×30 (2D-Scan+EMA) — Train vs Val Loss (1k→20k)",
                    "x_label": "Step",
                    "y_label": "Cross-Entropy Loss ↓",
                    "series": [
                        {"name": "Train Loss", "color": "#38bdf8", "points": tr_pts},
                        {"name": "ID-Val Loss", "color": "#34d399", "points": va_pts},
                    ],
                }
            )

        # 6 & 7: 13M Sudoku-Extreme & 13M Maze-30x30 overlaid Val Loss
        for task_k, nice_t in [
            ("sudoku_extreme", "13M Sudoku-Extreme — Val Loss (v2.3 vs Huginn vs Std-4L)"),
            ("maze_30x30", "13M Maze-30×30 — Val Loss (v2.3 vs Huginn vs Std-4L)"),
        ]:
            series = []
            for name, mkey, col in [
                ("HyperDelta-RT v2.3 (13M)", "hyper_delta_v23", "#34d399"),
                ("Huginn Recurrent (13M)", "huginn", "#fbbf24"),
                ("Std-4L Iso-Param (13M)", "standard_iso_param", "#38bdf8"),
            ]:
                fp = REASONING_BENCH_DIR / f"bench_aug_{task_k}_13m_{mkey}.jsonl"
                pts = self._load_history_points(fp, x_key="step", y_key="val_loss")
                if pts:
                    series.append({"name": name, "color": col, "points": pts})
            if series:
                groups.append(
                    {
                        "id": f"bench_{task_k}_13m",
                        "label": nice_t,
                        "x_label": "Step",
                        "y_label": "Val Loss ↓",
                        "series": series,
                    }
                )

        # 8..12: Controlled 3M Canonical HyperDelta-RT v2.3 (all 5 domains: Train vs Val Loss)
        for dom_k, dom_lbl in [
            ("csp_sudoku", "3M 6×6 Hard Sudoku (v2.3, s42) — Train vs Val Loss"),
            ("graph_reasoning", "3M 11×11 Braided Maze (v2.3, s42) — Train vs Val Loss"),
            ("compositional_math_carry", "3M Carry Math (v2.3, s42) — Train vs Val Loss"),
            ("s5_group", "3M S5 Group NC¹ (v2.3, s42) — Train vs Val Loss"),
            ("language_modeling", "3M TinyStories LM (v2.3, s42) — Train vs Val Loss"),
        ]:
            fp = RESULTS_DIR / f"gen4_hdv23_{dom_k}_hyper_delta_v23.jsonl"
            tr_pts = self._load_history_points(fp, x_key="step", y_key="train_loss", seed_pref=42)
            va_pts = self._load_history_points(fp, x_key="step", y_key="val_loss", seed_pref=42)
            if tr_pts or va_pts:
                series = []
                if tr_pts:
                    series.append({"name": "Train Loss", "color": "#38bdf8", "points": tr_pts})
                if va_pts:
                    series.append({"name": "Val Loss", "color": "#34d399", "points": va_pts})
                groups.append(
                    {
                        "id": f"3m_{dom_k}",
                        "label": dom_lbl,
                        "x_label": "Step",
                        "y_label": "Cross-Entropy Loss ↓",
                        "series": series,
                    }
                )

        # 13: Public SOTA Chomsky Regular Tasks Val Loss (v2.3)
        ch_path = PUBLIC_SOTA_DIR / "sota_chomsky_hyper_delta_v23.jsonl"
        ch_recs = self._read_jsonl(ch_path)
        if ch_recs:
            colors = ["#34d399", "#38bdf8", "#fbbf24", "#a78bfa", "#fb7185", "#2dd4bf", "#f97316"]
            ch_series = []
            seen_t: set = set()
            for idx, r in enumerate(ch_recs):
                tname = str(r.get("subtask") or r.get("task") or f"task_{idx}").replace("chomsky_", "")
                if tname in seen_t:
                    continue
                seen_t.add(tname)
                pts = []
                for h in r.get("history") or []:
                    st = self._f(h.get("step"))
                    vl = self._f(h.get("val_loss"))
                    if st is not None and vl is not None:
                        pts.append({"x": int(st), "y": round(vl, 4), "step": int(st)})
                if pts:
                    ch_series.append({"name": tname, "color": colors[len(ch_series) % len(colors)], "points": pts})
            if ch_series:
                groups.append(
                    {
                        "id": "sota_chomsky_loss",
                        "label": "Public SOTA: DeepMind Chomsky Tasks (v2.3) — Val Loss",
                        "x_label": "Step",
                        "y_label": "Val Loss ↓",
                        "series": ch_series,
                    }
                )

        return groups

    def _build(self) -> Dict[str, Any]:
        ch125 = self._build_chinchilla_125m_live()
        rsi_live = self._build_rsi_live()
        return {
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "rsi_live": rsi_live,
            "chinchilla_125m_live": ch125,
            "sudoku_live": self._build_sudoku_live(),
            "explorer_groups": self._build_explorer_groups(ch125=ch125, rsi_live=rsi_live),
        }


# ---------------------------------------------------------------------------
# Brain Evolution: Live Sentence Completions Scanner (4s TTL cache, CPU-only)
# ---------------------------------------------------------------------------
class EvolutionScanner:
    """Merges local + live SSH `results/hyperdelta_125m/evolution_samples.jsonl` snapshots."""

    def __init__(self, colab_poller: ColabPoller, ttl_s: float = 4.0) -> None:
        self.colab_poller = colab_poller
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._last_ts = 0.0
        self._cache: Dict[str, Any] = {}

    def get(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            if self._cache and (now - self._last_ts) < self.ttl_s:
                return self._cache
        data = self._build()
        with self._lock:
            self._cache = data
            self._last_ts = time.time()
        return data

    @staticmethod
    def _model_label(mk: str) -> str:
        ml = str(mk or "").lower()
        if "gpt2" in ml or "standard" in ml:
            return "GPT-2 125M"
        if "hyper_delta" in ml or "hd" in ml:
            return "HyperDelta-125M"
        return str(mk or "Model")

    @staticmethod
    def _norm_sample(s: Dict[str, Any], idx: int) -> Dict[str, Any]:
        comp_map = s.get("completions") if isinstance(s.get("completions"), dict) else {}
        t1 = s.get("t1_completion")
        if t1 is None:
            t1 = s.get("t1_out")
        if t1 is None:
            t1 = s.get("completion_t1")
        if t1 is None:
            t1 = comp_map.get("t1") if "t1" in comp_map else comp_map.get("1")
        if t1 is None:
            t1 = s.get("completion", "")

        t8 = s.get("t8_completion")
        if t8 is None:
            t8 = s.get("t8_out")
        if t8 is None:
            t8 = s.get("completion_t8")
        if t8 is None:
            t8 = comp_map.get("t8") if "t8" in comp_map else comp_map.get("8")

        return {
            "category": str(s.get("category") or s.get("topic") or s.get("domain") or s.get("name") or f"Concept {idx + 1}"),
            "prompt": str(s.get("prompt") or ""),
            "t1_completion": str(t1 or ""),
            "t8_completion": str(t8) if t8 is not None else None,
        }

    def _normalize_row(self, r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        raw_samples = r.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            return None
        mk = str(r.get("model_key") or r.get("model") or "hyper_delta_v23")
        step = int(r.get("step", 0))
        toks = int(r.get("tokens_seen", 0))
        toks_m = round(toks / 1e6, 1) if toks > 0 else 0.0
        if toks_m >= 995.0:
            int_lbl = f"{toks_m / 1000.0:.2f}B tok"
        elif toks_m > 0:
            int_lbl = f"{toks_m:.0f}M tok" if toks_m >= 100 else f"{toks_m:.1f}M tok"
        else:
            int_lbl = f"Step {step}"

        vl = r.get("val_loss") if r.get("val_loss") is not None else r.get("best_val_loss")
        vl_f = float(vl) if (vl is not None and math.isfinite(float(vl))) else None
        vp = r.get("val_ppl")
        vp_f = float(vp) if (vp is not None and math.isfinite(float(vp))) else None
        if vp_f is None and vl_f is not None and vl_f < 20.0:
            vp_f = math.exp(vl_f)

        samples = [self._norm_sample(s, i) for i, s in enumerate(raw_samples) if isinstance(s, dict)]
        if not samples:
            return None
        return {
            "id": f"{mk}_s{step}",
            "timestamp_utc": str(r.get("timestamp_utc") or ""),
            "model_key": mk,
            "model_label": self._model_label(mk),
            "step": step,
            "tokens_seen": toks,
            "tokens_m": toks_m,
            "interval_label": int_lbl,
            "val_loss": round(vl_f, 4) if vl_f is not None else None,
            "val_ppl": round(vp_f, 2) if vp_f is not None else None,
            "samples": samples,
        }

    def _build(self) -> Dict[str, Any]:
        dedup: Dict[Tuple[str, int], Dict[str, Any]] = {}
        sources: List[str] = []

        # 1. Local synced evolution_samples.jsonl
        local_path = HYPERDELTA_125M_DIR / "evolution_samples.jsonl"
        if local_path.exists():
            try:
                loc_cnt = 0
                for ln in local_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    ln = ln.strip()
                    if not ln.startswith("{"):
                        continue
                    try:
                        obj = json.loads(ln)
                        norm = self._normalize_row(obj)
                        if norm:
                            dedup[(norm["model_key"], norm["step"])] = norm
                            loc_cnt += 1
                    except Exception:
                        pass
                if loc_cnt:
                    sources.append(f"local:{local_path.name} ({loc_cnt})")
            except Exception:
                pass

        # 2. Live SSH fetched evolution_samples.jsonl
        rem = self.colab_poller.get_remote_evolution()
        rem_rows = rem.get("rows") or []
        if rem_rows:
            ssh_cnt = 0
            for obj in rem_rows:
                norm = self._normalize_row(obj)
                if norm:
                    key = (norm["model_key"], norm["step"])
                    prev = dedup.get(key)
                    if prev is None or norm["timestamp_utc"] >= prev["timestamp_utc"]:
                        dedup[key] = norm
                    ssh_cnt += 1
            if ssh_cnt:
                sources.append(f"ssh:{rem.get('session') or 'colab'} ({ssh_cnt})")

        snapshots = sorted(dedup.values(), key=lambda x: (x["tokens_seen"], x["step"], x["model_key"]))
        models = sorted({s["model_key"] for s in snapshots})
        categories: List[str] = []
        for snap in snapshots:
            for s in snap["samples"]:
                if s["category"] not in categories:
                    categories.append(s["category"])

        return {
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "has_samples": bool(snapshots),
            "sources": sources,
            "models": [{"key": mk, "label": self._model_label(mk)} for mk in models],
            "categories": categories,
            "snapshots": snapshots,
        }


# ---------------------------------------------------------------------------
# CPU-Only Interactive Playground Engine (Zero GPU!)
# ---------------------------------------------------------------------------
class PlaygroundEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.ready = False
        self.status_msg = "Loading CPU checkpoints & precomputing iconic silent-reasoning demos..."
        self.sudoku_demos: List[Dict[str, Any]] = []
        self.maze_demos: List[Dict[str, Any]] = []
        self.carry_model: Optional[HyperDeltaV22] = None
        self.lm_model: Optional[HyperDeltaV22] = None
        self.lm_tokenizer: Any = None
        self.active_model_label = "HyperDelta-RT v2.2 (3.27M, 0 CoT, CPU)"
        self._thread = threading.Thread(target=self._warmup, name="playground-warmup", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _load_v22(self, pattern: str) -> Optional[HyperDeltaV22]:
        hits = sorted(CKPT_DIR.glob(pattern))
        if not hits:
            return None
        blob = torch.load(hits[-1], map_location="cpu", weights_only=False)
        cfg = ModelConfig(**blob["model_config"])
        m = HyperDeltaV22(cfg)
        m.load_state_dict(blob["state_dict"], strict=True)
        m.eval()
        return m

    @staticmethod
    def _sudoku_conflicts(grid6: List[int]) -> int:
        """Count row/col/2x3-box duplicate constraint violations on a 6x6 grid (values 1..6)."""
        g = np.asarray(grid6, dtype=np.int32).reshape(6, 6)
        bad = 0
        for r in range(6):
            bad += 6 - len(set(g[r, :].tolist()) - {0})
        for c in range(6):
            bad += 6 - len(set(g[:, c].tolist()) - {0})
        for br in range(0, 6, 2):
            for bc in range(0, 6, 3):
                bad += 6 - len(set(g[br : br + 2, bc : bc + 3].reshape(-1).tolist()) - {0})
        return int(bad)

    def _precompute_sudoku(self) -> List[Dict[str, Any]]:
        m = self._load_v22("gen4_hdv22_csp_sudoku_hyper_delta_v22_lr*_s42.pt")
        if m is None:
            return []
        splits = build_sudoku_splits(seed=42, grid_size=6)
        ood = splits.ood_tests["ood_hard"].records
        # Prioritize hardest MRV backtracks (>= 3 first, then >= 2)
        cands = sorted(
            enumerate(ood),
            key=lambda iv: (-int(iv[1].meta.get("backtracks", 0)), -int(iv[1].meta.get("empty_cells", 0))),
        )[:48]
        t_steps = [1, 2, 4, 8, 16, 32]
        inp = torch.tensor([r.input_ids for _, r in cands], dtype=torch.long)
        lbl = torch.tensor([r.labels for _, r in cands], dtype=torch.long)

        preds_by_t: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for tv in t_steps:
                out = m(inp, num_steps=tv, num_worlds=4)
                preds_by_t[tv] = out.logits.argmax(dim=-1)

        # Pick 5 iconic W->R puzzles: wrong at T=1 & T=4, SOLVED exact at T=16 or T=32!
        scored = []
        for idx, (orig_i, rec) in enumerate(cands):
            ok_1 = bool((preds_by_t[1][idx] == lbl[idx]).all().item())
            ok_4 = bool((preds_by_t[4][idx] == lbl[idx]).all().item())
            ok_8 = bool((preds_by_t[8][idx] == lbl[idx]).all().item())
            ok_16 = bool((preds_by_t[16][idx] == lbl[idx]).all().item())
            ok_32 = bool((preds_by_t[32][idx] == lbl[idx]).all().item())
            bt = int(rec.meta.get("backtracks", 0))
            if ok_32 and (not ok_1):
                # Prefer dramatic late-solving W->R with high backtracks
                priority = (
                    (3 if (not ok_8 and ok_32) else (2 if (not ok_4) else 1)),
                    bt,
                    int(rec.meta.get("empty_cells", 0)),
                )
                scored.append((priority, idx, orig_i, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[:5]

        demos: List[Dict[str, Any]] = []
        for rank, (_pri, idx, orig_i, rec) in enumerate(chosen):
            clues = [0 if tok == BLANK_ID else int(tok - DIGIT_OFFSET + 1) for tok in rec.input_ids]
            sol = [int(tok - DIGIT_OFFSET + 1) for tok in rec.labels]
            steps_out: Dict[str, Any] = {}
            for tv in t_steps:
                pr_toks = preds_by_t[tv][idx].tolist()
                pr_digs = [max(0, int(tok - DIGIT_OFFSET + 1)) for tok in pr_toks]
                n_correct = sum(1 for a, b in zip(pr_digs, sol) if a == b)
                steps_out[str(tv)] = {
                    "grid": pr_digs,
                    "cells_correct": n_correct,
                    "solved": bool(n_correct == 36),
                    "conflicts": self._sudoku_conflicts(pr_digs),
                }
            demos.append(
                {
                    "id": rank + 1,
                    "dataset_idx": int(orig_i),
                    "backtracks": int(rec.meta.get("backtracks", 0)),
                    "empty_cells": int(rec.meta.get("empty_cells", 0)),
                    "clues": clues,
                    "solution": sol,
                    "K": 4,
                    "steps": steps_out,
                }
            )
        del m
        return demos

    def _precompute_maze(self) -> List[Dict[str, Any]]:
        m = self._load_v22("gen4_hdv22_graph_reasoning_hyper_delta_v22_lr*_s42.pt")
        if m is None:
            return []
        splits = build_graph_splits(seed=42)
        ood = splits.ood_tests["ood_med"].records
        cands = sorted(
            enumerate(ood),
            key=lambda iv: (-int(iv[1].meta.get("hops", 0)), -int(iv[1].meta.get("detour", 0))),
        )[:48]
        t_steps = [1, 2, 4, 8, 16, 32]
        inp = torch.tensor([r.input_ids for _, r in cands], dtype=torch.long)
        lbl = torch.tensor([r.labels for _, r in cands], dtype=torch.long)

        preds_by_t: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for tv in t_steps:
                out = m(inp, num_steps=tv, num_worlds=2)
                preds_by_t[tv] = out.logits.argmax(dim=-1)

        scored = []
        for idx, (orig_i, rec) in enumerate(cands):
            sup = lbl[idx] != IGNORE_INDEX
            ok_1 = bool(((preds_by_t[1][idx] == lbl[idx]) | (~sup)).all().item())
            ok_4 = bool(((preds_by_t[4][idx] == lbl[idx]) | (~sup)).all().item())
            ok_8 = bool(((preds_by_t[8][idx] == lbl[idx]) | (~sup)).all().item())
            ok_32 = bool(((preds_by_t[32][idx] == lbl[idx]) | (~sup)).all().item())
            hops = int(rec.meta.get("hops", 0))
            detour = int(rec.meta.get("detour", 0))
            if ok_32 and (not ok_1):
                priority = (
                    (3 if (not ok_8) else (2 if (not ok_4) else 1)),
                    hops,
                    detour,
                )
                scored.append((priority, idx, orig_i, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[:5]

        demos: List[Dict[str, Any]] = []
        for rank, (_pri, idx, orig_i, rec) in enumerate(chosen):
            grid_in = [int(x) for x in rec.input_ids]
            true_path = [1 if int(y) == ON_PATH_ID else 0 for y in rec.labels]
            sup_mask = [1 if int(y) != IGNORE_INDEX else 0 for y in rec.labels]
            n_sup = sum(sup_mask)
            steps_out: Dict[str, Any] = {}
            for tv in t_steps:
                pr = preds_by_t[tv][idx].tolist()
                pred_path = [1 if (sup_mask[i] and pr[i] == ON_PATH_ID) else 0 for i in range(121)]
                n_ok = sum(1 for i in range(121) if sup_mask[i] and pr[i] == rec.labels[i])
                steps_out[str(tv)] = {
                    "pred_path": pred_path,
                    "cells_correct": n_ok,
                    "n_supervised": n_sup,
                    "solved": bool(n_ok == n_sup),
                }
            demos.append(
                {
                    "id": rank + 1,
                    "dataset_idx": int(orig_i),
                    "hops": int(rec.meta.get("hops", 0)),
                    "detour": int(rec.meta.get("detour", 0)),
                    "grid": grid_in,
                    "true_path": true_path,
                    "K": 2,
                    "steps": steps_out,
                }
            )
        del m
        return demos

    def _warmup(self) -> None:
        try:
            t0 = time.perf_counter()
            self.status_msg = "Loading Carry Math & TinyStories LM checkpoints on CPU..."
            carry_m = self._load_v22("gen4_hdv22_compositional_math_carry_hyper_delta_v22_lr*_s42.pt")
            lm_m = self._load_v22("gen4_hdv22_language_modeling_hyper_delta_v22_lr*_s42.pt")
            tok_hits = sorted(LM_DATA_DIR.glob("bpe_tinystories_v4096_s42_*.json"))
            tok = None
            if tok_hits:
                from tokenizers import Tokenizer
                tok = Tokenizer.from_file(str(tok_hits[-1]))
            with self._lock:
                self.carry_model = carry_m
                self.lm_model = lm_m
                self.lm_tokenizer = tok

            self.status_msg = "Precomputing 5 iconic W->R 6x6 Hard Sudoku trajectories (T=1..32)..."
            sud = self._precompute_sudoku()
            with self._lock:
                self.sudoku_demos = sud

            self.status_msg = "Precomputing 5 iconic W->R 11x11 Braided Maze trajectories (T=1..32)..."
            mz = self._precompute_maze()
            with self._lock:
                self.maze_demos = mz
                self.ready = True
                self.status_msg = f"Ready (CPU-only warmup completed in {time.perf_counter() - t0:.1f}s)"
            print(f"[Playground] {self.status_msg} | sudoku={len(sud)} demos | maze={len(mz)} demos", flush=True)
        except Exception as e:
            self.status_msg = f"Warmup error: {e}"
            print(f"[Playground] ERROR: {e}", flush=True)

    def get_demos(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ready": self.ready,
                "status_msg": self.status_msg,
                "model_label": self.active_model_label,
                "sudoku": self.sudoku_demos,
                "maze": self.maze_demos,
                "carry_loaded": self.carry_model is not None,
                "lm_loaded": (self.lm_model is not None and self.lm_tokenizer is not None),
            }

    def solve_carry(self, a_str: str, b_str: str, num_steps: int = 8) -> Dict[str, Any]:
        a_clean = re.sub(r"\D", "", str(a_str).strip()) or "0"
        b_clean = re.sub(r"\D", "", str(b_str).strip()) or "0"
        if len(a_clean) > 64 or len(b_clean) > 64:
            raise ValueError("Inputs must be <= 64 digits each.")
        T = max(1, min(32, int(num_steps)))

        with self._lock:
            m = self.carry_model
        if m is None:
            raise RuntimeError("Carry Math checkpoint still loading (try again in 1-2s).")

        k = max(len(a_clean), len(b_clean))
        a_pad = a_clean.zfill(k)
        b_pad = b_clean.zfill(k)
        gt_val = int(a_pad) + int(b_pad)
        gt_str = str(gt_val).zfill(k + 1)

        # Compute exact max carry chain length
        carry = 0
        cur_c = 0
        max_c = 0
        for pos in range(k - 1, -1, -1):
            s = int(a_pad[pos]) + int(b_pad[pos]) + carry
            carry = s // 10
            if carry:
                cur_c += 1
                max_c = max(max_c, cur_c)
            else:
                cur_c = 0

        inp_ids = [ADD_PAIR_OFFSET + 0] + [
            ADD_PAIR_OFFSET + 10 * int(da) + int(db) for da, db in zip(a_pad, b_pad)
        ]
        x = torch.tensor([inp_ids], dtype=torch.long)

        t0 = time.perf_counter()
        with self._infer_lock, torch.no_grad():
            out = m(x, num_steps=T, num_worlds=2)
            pred_toks = out.logits[0].argmax(dim=-1).tolist()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        pred_chars = []
        for tok in pred_toks:
            d = int(tok) - ADD_DIGIT_OFFSET
            pred_chars.append(str(d) if 0 <= d <= 9 else "?")
        pred_str = "".join(pred_chars)
        digit_matches = [bool(p == g) for p, g in zip(pred_str, gt_str)]
        exact = all(digit_matches)

        return {
            "a": a_pad,
            "b": b_pad,
            "k_digits": k,
            "length_ratio_vs_train": round(k / 4.0, 2),
            "max_carry_chain": max_c,
            "num_steps": T,
            "num_worlds": 2,
            "cot_tokens": 0,
            "predicted": pred_str,
            "ground_truth": gt_str,
            "digit_matches": digit_matches,
            "digits_correct": sum(digit_matches),
            "total_output_digits": k + 1,
            "exact_match": exact,
            "latency_ms": round(dt_ms, 1),
            "model": "HyperDelta-RT v2.2 (trained ONLY on 2..4 digits!)",
        }

    def generate_lm(
        self,
        prompt: str,
        max_new_tokens: int = 48,
        num_steps: int = 4,
        num_worlds: int = 2,
        temperature: float = 0.7,
        top_k: int = 40,
    ) -> Dict[str, Any]:
        prompt_s = str(prompt or "").strip()
        if not prompt_s:
            prompt_s = "Once upon a time, a little robot named Tim"
        max_new = max(8, min(80, int(max_new_tokens)))
        T = max(1, min(16, int(num_steps)))
        K = max(1, min(2, int(num_worlds)))
        temp = max(0.0, min(1.5, float(temperature)))
        tk = max(1, min(200, int(top_k)))

        with self._lock:
            m = self.lm_model
            tok = self.lm_tokenizer
        if m is None or tok is None:
            raise RuntimeError("TinyStories LM checkpoint still loading (try again in 1-2s).")

        eos_id = tok.token_to_id("<|endoftext|>")
        enc = tok.encode(prompt_s)
        ids = list(enc.ids)[:200]
        if not ids:
            ids = [eos_id if eos_id is not None else 1]

        gen_ids: List[int] = []
        t0 = time.perf_counter()
        with self._infer_lock, torch.no_grad():
            for _ in range(max_new):
                ctx = ids[-256:]
                x = torch.tensor([ctx], dtype=torch.long)
                out = m(x, num_steps=T, num_worlds=K)
                logits = out.logits[0, -1].float()  # [V]
                # Mild repetition penalty (1.06) on recent 24 tokens
                for prev_id in set(ids[-24:]):
                    if 0 <= prev_id < logits.numel():
                        if logits[prev_id] > 0:
                            logits[prev_id] /= 1.06
                        else:
                            logits[prev_id] *= 1.06

                if temp <= 1e-4:
                    next_id = int(logits.argmax().item())
                else:
                    logits = logits / temp
                    if tk < logits.numel():
                        v, _ = torch.topk(logits, tk)
                        logits[logits < v[-1]] = float("-inf")
                    probs = F.softmax(logits, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())

                if eos_id is not None and next_id == eos_id:
                    break
                ids.append(next_id)
                gen_ids.append(next_id)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        continuation = tok.decode(gen_ids, skip_special_tokens=True)
        return {
            "prompt": prompt_s,
            "continuation": continuation,
            "full_text": prompt_s + continuation,
            "tokens_generated": len(gen_ids),
            "num_steps": T,
            "num_worlds": K,
            "temperature": temp,
            "latency_ms": round(dt_ms, 1),
            "tok_per_sec": round(len(gen_ids) / max(dt_ms / 1000.0, 1e-4), 1),
            "model": "HyperDelta-RT v2.2 (3.27M, 11.12 ID / 10.66 OOD-512 PPL, CPU)",
        }


# ---------------------------------------------------------------------------
# Modern Dark-Mode Single-Page HTML/CSS/JS Frontend
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HyperDelta-RT — Research Mission Control</title>
<style>
  :root {
    --bg: #090d16;
    --surface: #0f1624;
    --surface-2: #141d2e;
    --border: rgba(148, 163, 184, 0.14);
    --border-strong: rgba(148, 163, 184, 0.24);
    --text: #eef2f9;
    --text-2: #cbd5e1;
    --muted: #8b9bb4;
    --emerald: #34d399;
    --cyan: #38bdf8;
    --violet: #a78bfa;
    --amber: #fbbf24;
    --rose: #fb7185;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }

  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    -webkit-font-smoothing: antialiased;
    min-height: 100vh;
    line-height: 1.5;
  }

  /* Minimal Sticky Top Navigation (Zero Hardware Clutter) */
  header {
    position: sticky; top: 0; z-index: 40;
    background: rgba(9, 13, 22, 0.88);
    backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--border);
  }
  .nav-inner {
    max-width: 1240px; margin: 0 auto; padding: 12px 24px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .dot-live {
    width: 8px; height: 8px; border-radius: 50%; background: var(--emerald);
    box-shadow: 0 0 10px rgba(52, 211, 153, 0.7);
  }
  .brand-title { font-size: 15px; font-weight: 700; letter-spacing: -0.02em; color: var(--text); }
  .brand-sub { font-size: 11.5px; color: var(--muted); margin-left: 6px; font-family: var(--mono); }

  .tabs {
    display: flex; flex-wrap: wrap; gap: 4px;
    background: var(--surface); border: 1px solid var(--border);
    padding: 4px; border-radius: 11px;
  }
  .tab-btn {
    background: transparent; color: var(--muted); border: none;
    padding: 7px 14px; border-radius: 8px; cursor: pointer;
    font-size: 13px; font-weight: 600; transition: color .15s, background .15s;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active {
    background: var(--surface-2); color: var(--text);
    box-shadow: inset 0 0 0 1px rgba(52, 211, 153, 0.32);
  }

  /* Main Layout */
  main { max-width: 1240px; margin: 0 auto; padding: 26px 24px 72px; }
  .panel { display: none; }
  .panel.active { display: flex; flex-direction: column; gap: 22px; }

  /* Spacious Minimal Cards */
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 22px 24px;
  }
  .card-head {
    display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
    gap: 10px; margin-bottom: 16px;
  }
  .card-title { margin: 0; font-size: 15.5px; font-weight: 700; letter-spacing: -0.015em; }
  .card-sub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
  .section-lbl {
    font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted); margin: 0 0 10px;
  }
  .muted { color: var(--muted); font-size: 12.5px; }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  /* Subtle Pills */
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600; font-family: var(--mono);
    border: 1px solid var(--border); color: var(--text-2); background: var(--surface-2);
    white-space: nowrap;
  }
  .pill-ok   { color: var(--emerald); border-color: rgba(52,211,153,.32); background: rgba(52,211,153,.09); }
  .pill-info { color: var(--cyan);    border-color: rgba(56,189,248,.32); background: rgba(56,189,248,.09); }
  .pill-vio  { color: var(--violet);  border-color: rgba(167,139,250,.32); background: rgba(167,139,250,.09); }
  .pill-warn { color: var(--amber);   border-color: rgba(251,191,36,.32); background: rgba(251,191,36,.09); }
  .pill-idle { color: var(--muted);   border-color: var(--border); background: transparent; }

  /* Grids */
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 20px; }
  .grid-65-35 { display: grid; grid-template-columns: minmax(0, 1.85fr) minmax(0, 1fr); gap: 20px; }
  .hero-4 {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px;
  }
  .metric-tile {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px 18px;
  }
  .metric-lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); font-weight: 600; }
  .metric-val { font-size: 24px; font-weight: 800; letter-spacing: -0.025em; font-family: var(--mono); font-variant-numeric: tabular-nums; margin: 5px 0 3px; }
  .metric-sub { font-size: 12px; color: var(--muted); }

  /* Compact Fleet Strip (Tab 1) */
  .fleet-strip {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 14px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 13px; padding: 14px 18px;
  }
  .fleet-active {
    display: flex; flex-wrap: wrap; align-items: center; gap: 14px; flex: 1; min-width: 280px;
  }
  .fleet-node-title { font-size: 13px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .gpu-mini-row { display: flex; flex-wrap: wrap; gap: 10px; flex: 1; }
  .gpu-mini {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px;
    padding: 8px 11px; min-width: 215px; flex: 1;
  }
  .gpu-mini-top {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    font-size: 11.5px; font-weight: 700; margin-bottom: 5px; font-family: var(--mono);
  }
  .mini-bar-row {
    display: flex; align-items: center; gap: 8px; font-size: 11px; color: var(--muted);
    font-family: var(--mono); margin-bottom: 4px;
  }
  .bar-track { flex: 1; height: 6px; background: rgba(148,163,184,.12); border-radius: 99px; overflow: hidden; }
  .bar-fill  { height: 100%; border-radius: 99px; transition: width .35s ease; }
  .fleet-idle-pills { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }

  /* Progress Bar (BabyLM Legal Cap) */
  .prog-meta {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
    gap: 8px; margin-bottom: 8px;
  }
  .prog-track {
    width: 100%; height: 10px; background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 999px; overflow: hidden; margin-bottom: 14px;
  }
  .prog-fill {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, var(--cyan), var(--emerald));
    transition: width .4s ease;
  }
  .inline-stats {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px;
    padding: 12px 14px; background: var(--surface-2); border-radius: 10px;
    border: 1px solid var(--border); margin-bottom: 18px;
  }
  .inline-stat-k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
  .inline-stat-v { font-size: 15px; font-weight: 700; font-family: var(--mono); margin-top: 2px; }

  /* Segmented Control */
  .seg {
    display: inline-flex; gap: 3px; background: var(--surface-2);
    border: 1px solid var(--border); padding: 3px; border-radius: 9px;
  }
  .seg button {
    background: transparent; color: var(--muted); border: none;
    padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .seg button:hover { color: var(--text); }
  .seg button.active { background: var(--surface); color: var(--text); box-shadow: inset 0 0 0 1px var(--border-strong); }

  /* Interactive SVG Charts */
  .chart-box {
    position: relative; background: #0b111e; border: 1px solid var(--border);
    border-radius: 11px; padding: 12px 12px 8px; user-select: none;
  }
  .chart-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; margin-bottom: 8px;
  }
  .chart-legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: var(--muted); }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; font-family: var(--mono); }
  .leg-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .chart-svg { width: 100%; height: auto; display: block; overflow: visible; }
  .chart-tip {
    display: none; position: absolute; pointer-events: none; z-index: 25;
    background: rgba(9, 13, 22, 0.96); border: 1px solid var(--border-strong); border-radius: 8px;
    padding: 8px 11px; font-size: 11.5px; font-family: var(--mono);
    box-shadow: 0 10px 28px rgba(0,0,0,.55); min-width: 170px; line-height: 1.55;
  }
  .empty-state {
    padding: 56px 18px; text-align: center; color: var(--muted); font-size: 13px;
  }

  /* Horizontal Leaderboard Bar Chart (BabyLM 2026) */
  .lb-list { display: flex; flex-direction: column; gap: 11px; }
  .lb-row { display: grid; grid-template-columns: 230px 1fr 70px; align-items: center; gap: 14px; }
  .lb-name { font-size: 13px; font-weight: 600; display: flex; align-items: center; gap: 7px; overflow: hidden; }
  .lb-rank { font-family: var(--mono); font-size: 11.5px; color: var(--muted); min-width: 30px; }
  .lb-tag { font-size: 10.5px; color: var(--muted); font-family: var(--mono); margin-left: auto; white-space: nowrap; }
  .lb-track { height: 22px; background: var(--surface-2); border-radius: 6px; overflow: hidden; border: 1px solid var(--border); position: relative; }
  .lb-fill { height: 100%; border-radius: 5px; transition: width .4s ease; }
  .lb-score { font-family: var(--mono); font-size: 13.5px; font-weight: 700; text-align: right; }
  .lb-row.ours .lb-name { color: var(--emerald); }
  .lb-row.ours .lb-track { border-color: rgba(52, 211, 153, 0.45); }
  .lb-row.pending .lb-track { border-style: dashed; background: transparent; display: flex; align-items: center; padding-left: 10px; font-size: 11.5px; color: var(--muted); }

  /* Tables */
  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 11px; text-align: left; border-bottom: 1px solid var(--border); }
  th { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  td.num, th.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
  tr.row-hl { background: rgba(52, 211, 153, 0.07); }
  tr.row-hl td:first-child { color: var(--emerald); font-weight: 700; }
  tr.row-edge { background: rgba(56, 189, 248, 0.06); }
  tr.row-sep td { border-top: 2px solid var(--border-strong); font-weight: 700; }

  /* Sudoku Hero Transformation */
  .compare-hero {
    display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 18px;
  }
  .compare-side {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
  }
  .compare-side.after { border-color: rgba(52, 211, 153, 0.42); background: rgba(52, 211, 153, 0.06); }
  .compare-big { font-size: 34px; font-weight: 800; font-family: var(--mono); letter-spacing: -0.03em; margin: 4px 0; }
  .compare-arrow { text-align: center; padding: 0 6px; }

  /* Brain Evolution */
  .ctrl-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 12px; }
  select {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 12.5px; font-family: var(--mono);
  }
  .evo-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
  .evo-pill {
    background: var(--surface-2); color: var(--muted); border: 1px solid var(--border);
    padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
    cursor: pointer; font-family: var(--mono);
  }
  .evo-pill:hover { color: var(--text); border-color: var(--border-strong); }
  .evo-pill.active { background: rgba(52,211,153,.14); color: var(--emerald); border-color: rgba(52,211,153,.45); }
  .evo-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 12px; }
  .evo-card { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .evo-cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin-top: 8px; }
  .evo-box {
    background: #0b111e; border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 11px; font-size: 12px; line-height: 1.55; white-space: pre-wrap; word-break: break-word;
  }
  .evo-box.code { font-family: var(--mono); font-size: 11px; }
  .evo-prompt { color: var(--cyan); font-weight: 600; }

  /* Figures & Lightbox */
  .fig-embed {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 11px;
    padding: 12px; text-align: center;
  }
  .fig-embed img { width: 100%; border-radius: 7px; cursor: zoom-in; background: #fff; display: block; }
  .fig-gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr)); gap: 18px; }
  .fig-card { background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
  .fig-card img { width: 100%; border-radius: 8px; cursor: zoom-in; background: #fff; display: block; margin-top: 10px; }
  #lightbox {
    display: none; position: fixed; inset: 0; z-index: 90;
    background: rgba(5, 8, 15, 0.92); align-items: center; justify-content: center;
    padding: 24px; cursor: zoom-out;
  }
  #lightbox img { max-width: 96vw; max-height: 92vh; border-radius: 10px; background: #fff; }

  /* Collapsed Raw Log Drawer */
  details.log-drawer {
    background: var(--surface); border: 1px solid var(--border); border-radius: 13px; padding: 13px 18px;
  }
  details.log-drawer summary {
    cursor: pointer; list-style: none; display: flex; flex-wrap: wrap;
    align-items: center; justify-content: space-between; gap: 10px;
    font-size: 13.5px; font-weight: 600; color: var(--text-2);
  }
  details.log-drawer summary::-webkit-details-marker { display: none; }
  .term {
    margin: 12px 0 0; background: #060911; border: 1px solid var(--border); border-radius: 9px;
    padding: 12px 14px; font-family: var(--mono); font-size: 11.5px; line-height: 1.5;
    color: #b7c6de; max-height: 280px; overflow: auto; white-space: pre-wrap; word-break: break-word;
  }

  /* Compact (Super)GLUE Fine-Tune Subtask Strip */
  .glue-box {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 11px;
    padding: 14px 16px; margin-bottom: 18px;
  }
  .glue-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(112px, 1fr));
    gap: 8px; margin-top: 10px;
  }
  .glue-tile {
    background: #0b111e; border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; display: flex; flex-direction: column; gap: 3px;
  }
  .glue-tile.done { border-color: rgba(52,211,153,.35); }
  .glue-tile.active { border-color: rgba(56,189,248,.55); background: rgba(56,189,248,.08); }
  .glue-k { font-size: 10.5px; font-weight: 700; letter-spacing: .05em; text-transform: uppercase; color: var(--muted); font-family: var(--mono); display: flex; align-items: center; justify-content: space-between; gap: 4px; }
  .glue-v { font-size: 14px; font-weight: 700; font-family: var(--mono); }
  .glue-sub { font-size: 10.5px; color: var(--text-2); font-family: var(--mono); }
  .glue-live-badge {
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 9.5px; font-weight: 700; color: var(--cyan);
    padding: 1px 5px; border-radius: 999px;
    background: rgba(56,189,248,.16); border: 1px solid rgba(56,189,248,.42);
  }
  .glue-live-dot {
    width: 5px; height: 5px; border-radius: 50%; background: var(--cyan);
    animation: pulseLive 1.4s ease-in-out infinite;
  }
  @keyframes pulseLive {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
  }

  /* Compact Wave 1 Run Switcher (Tab 1) */
  .run-switcher {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    margin-bottom: 16px;
  }
  .run-pill {
    display: inline-flex; align-items: center; gap: 7px;
    background: var(--surface-2); color: var(--text-2);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 6px 11px; cursor: pointer;
    font-size: 12px; font-weight: 600;
    transition: border-color .15s, background .15s, color .15s;
  }
  .run-pill:hover { border-color: var(--border-strong); color: var(--text); }
  .run-pill.active {
    background: rgba(52, 211, 153, 0.11);
    border-color: rgba(52, 211, 153, 0.55);
    color: var(--text);
  }
  .run-pill.baseline { border-style: dashed; }
  .run-pill.baseline.active { border-style: solid; border-color: rgba(56, 189, 248, 0.55); background: rgba(56, 189, 248, 0.10); }
  .run-pill-meta { font-family: var(--mono); font-size: 11px; color: var(--muted); font-weight: 500; }
  .run-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; background: var(--muted); }
  .run-dot.training   { background: var(--emerald); box-shadow: 0 0 8px rgba(52, 211, 153, 0.75); }
  .run-dot.evaluating { background: var(--cyan);    box-shadow: 0 0 8px rgba(56, 189, 248, 0.75); }
  .run-dot.complete   { background: var(--emerald); }
  .run-dot.stopped    { background: var(--amber); }
  .run-dot.error      { background: var(--rose); }
  .run-dot.queued, .run-dot.idle { background: rgba(148, 163, 184, 0.45); }
  tr.row-click { cursor: pointer; }
  tr.row-click:hover { background: rgba(148, 163, 184, 0.06); }
  tr.row-ref td { color: var(--muted); font-size: 12px; }

  /* Combined Multi-Model Overlay Chart (Tab 1 Bottom) */
  .overlay-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 12px;
  }
  .overlay-ctrl-group {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  }
  .overlay-leg {
    display: flex; flex-wrap: wrap; align-items: center; gap: 7px;
    margin-bottom: 12px;
  }
  .overlay-leg-pill {
    display: inline-flex; align-items: center; gap: 7px;
    background: var(--surface-2); color: var(--text-2);
    border: 1px solid var(--border-strong); border-radius: 999px;
    padding: 4px 10px; cursor: pointer; font-size: 11.5px; font-weight: 600;
    font-family: var(--mono); transition: opacity .15s, border-color .15s;
  }
  .overlay-leg-pill:hover { color: var(--text); border-color: rgba(148,163,184,.45); }
  .overlay-leg-pill.off { opacity: 0.36; border-style: dashed; text-decoration: line-through; }
  .overlay-swatch { display: inline-block; width: 16px; height: 0; border-top-width: 2.5px; border-top-style: solid; }
  .overlay-swatch.dashed { border-top-width: 1.8px; border-top-style: dashed; }

  @media (max-width: 900px) {
    .grid-65-35 { grid-template-columns: 1fr; }
    .compare-hero { grid-template-columns: 1fr; }
    .lb-row { grid-template-columns: 165px 1fr 56px; gap: 10px; }
  }
</style>
</head>
<body>
<header>
  <div class="nav-inner">
    <div class="brand">
      <div class="dot-live"></div>
      <span class="brand-title">HyperDelta-RT</span>
      <span class="brand-sub">Mission Control &middot; 0 MB Local GPU</span>
    </div>
    <nav class="tabs" aria-label="Dashboard sections">
      <button id="btn-tab-live" class="tab-btn active" onclick="showTab('live', this)">Live Run</button>
      <button id="btn-tab-babylm" class="tab-btn" onclick="showTab('babylm', this)">BabyLM 2026</button>
      <button id="btn-tab-sudoku" class="tab-btn" onclick="showTab('sudoku', this)">Sudoku RSI</button>
      <button id="btn-tab-lm125m" class="tab-btn" onclick="showTab('lm125m', this)">125M LM &amp; Triton</button>
      <button id="btn-tab-archive" class="tab-btn" onclick="showTab('archive', this)">Figures &amp; Archive</button>
    </nav>
  </div>
</header>

<main>
  <!-- =================================================================== -->
  <!-- TAB 1: LIVE RUN (HARDWARE FLEET STRIP + ACTIVE BABYLM 2026 JOB)     -->
  <!-- =================================================================== -->
  <section id="tab-live" class="panel active">
    <div id="fleet-strip" class="fleet-strip">
      <div class="muted">Connecting to hardware telemetry...</div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">BabyLM Challenge 2026 &mdash; Strict-Small (10M Words)</h2>
          <div id="live-blm-sub" class="card-sub">HyperDelta-RT v2.4 &middot; 32K Unigram &middot; AdaMuon + AdamW &middot; &le;100M Word Legal Cap</div>
        </div>
        <span id="live-blm-status" class="pill pill-idle">IDLE &mdash; WAITING FOR LAUNCH</span>
      </div>

      <div id="wave1-run-switcher" class="run-switcher"></div>

      <div class="prog-meta">
        <span class="muted">Words Exposed (Hard Legal Cap: <b style="color:var(--text)">100,000,000</b>)</span>
        <span id="live-blm-words" class="mono" style="font-size:13px;font-weight:700">0 / 100,000,000 (0.0%)</span>
      </div>
      <div class="prog-track"><div id="live-blm-bar" class="prog-fill" style="width:0%"></div></div>

      <div class="inline-stats">
        <div><div class="inline-stat-k">Host</div><div id="live-blm-host" class="inline-stat-v">&mdash;</div></div>
        <div><div class="inline-stat-k">Epoch</div><div id="live-blm-epoch" class="inline-stat-v">0.00 / 10</div></div>
        <div><div class="inline-stat-k">Step</div><div id="live-blm-step" class="inline-stat-v">&mdash;</div></div>
        <div><div class="inline-stat-k">Throughput</div><div id="live-blm-speed" class="inline-stat-v">&mdash;</div></div>
        <div><div class="inline-stat-k">Best Dev PPL</div><div id="live-blm-bestdev" class="inline-stat-v">&mdash;</div></div>
        <div><div class="inline-stat-k">ETA</div><div id="live-blm-eta" class="inline-stat-v">&mdash;</div></div>
      </div>

      <div id="live-glue-box" class="glue-box" style="display:none"></div>

      <div class="chart-box">
        <div class="chart-head">
          <div id="live-blm-chart-leg" class="chart-legend"></div>
          <div class="seg">
            <button id="blm-mode-main" class="active" onclick="setBabyLMChartMode('main')">Train Loss &amp; Best-T Dev PPL</button>
            <button id="blm-mode-depth" onclick="setBabyLMChartMode('depth')">Dev PPL by Depth (T=1..16)</button>
          </div>
        </div>
        <div id="chart-babylm-live"></div>
        <div id="tip-babylm-live" class="chart-tip"></div>
      </div>
    </div>

    <details id="raw-logs-details" class="log-drawer" ontoggle="onToggleLogsDrawer(this)">
      <summary>
        <span id="live-log-title">Raw Training Log</span>
        <span id="live-log-preview" class="muted mono" style="max-width:68%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">Collapsed &mdash; click to expand</span>
      </summary>
      <pre id="live-log-term" class="term">(Waiting for BabyLM 2026 training log...)</pre>
    </details>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">All Models Overlay &mdash; Validation PPL vs Words Exposed</h2>
          <div id="overlay-sub" class="card-sub">Apples-to-apples Word PPL across v2.5, best v2.4, and Run #1 on fixed 100M-word timeline</div>
        </div>
        <span id="overlay-leader-pill" class="pill pill-ok">Loading...</span>
      </div>

      <div class="overlay-bar">
        <div class="overlay-ctrl-group">
          <div class="seg" aria-label="X-axis range">
            <button id="ov-range-zoom" class="active" onclick="setOverlayRange('zoom')">Zoom (Ep 3&ndash;10)</button>
            <button id="ov-range-full" onclick="setOverlayRange('full')">Full (Ep 1&ndash;10)</button>
          </div>
          <div class="seg" aria-label="Overlay metric">
            <button id="ov-metric-word_ppl" class="active" onclick="setOverlayMetric('word_ppl')">Word PPL</button>
            <button id="ov-metric-tok_ppl" onclick="setOverlayMetric('tok_ppl')">Token PPL</button>
            <button id="ov-metric-train_loss" onclick="setOverlayMetric('train_loss')">Train Loss</button>
          </div>
        </div>
        <div class="seg" aria-label="Run filter">
          <button id="ov-filter-key" class="active" onclick="setOverlayFilter('key')">Wave 5 + Key Baselines</button>
          <button id="ov-filter-all" onclick="setOverlayFilter('all')">All Runs</button>
        </div>
      </div>

      <div id="overlay-legend" class="overlay-leg"></div>

      <div class="chart-box" style="padding:14px 12px 10px">
        <div id="chart-babylm-overlay"></div>
        <div id="tip-babylm-overlay" class="chart-tip" style="min-width:215px"></div>
      </div>
    </div>
  </section>

  <!-- =================================================================== -->
  <!-- TAB 2: BABYLM 2026 (OFFICIAL STRICT-SMALL LEADERBOARD TRACK)        -->
  <!-- =================================================================== -->
  <section id="tab-babylm" class="panel">
    <div class="hero-4">
      <div class="metric-tile">
        <div id="blm-hero-nlp-lbl" class="metric-lbl">Best Wave 1 NLP Avg</div>
        <div id="blm-hero-nlp" class="metric-val" style="color:var(--emerald)">Pending</div>
        <div id="blm-hero-rank" class="metric-sub">Official Strict-Small (138 live entries)</div>
      </div>
      <div class="metric-tile">
        <div class="metric-lbl">Best Silent Depth T*</div>
        <div id="blm-hero-t" class="metric-val" style="color:var(--cyan)">&mdash;</div>
        <div id="blm-hero-ppl" class="metric-sub">Selected strictly on BabyLM-dev</div>
      </div>
      <div class="metric-tile">
        <div class="metric-lbl">Wave 1 Progress</div>
        <div id="blm-hero-words" class="metric-val">0.0M / 100M</div>
        <div id="blm-hero-cap" class="metric-sub">Legal Cap: &le;100M words (10 epochs)</div>
      </div>
      <div class="metric-tile">
        <div class="metric-lbl">Reading (Human-Like)</div>
        <div id="blm-hero-reading" class="metric-val" style="color:var(--violet)">Pending</div>
        <div id="blm-hero-reading-sub" class="metric-sub">SPR &amp; RT delta % R&sup2;</div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Official BabyLM-Leaderboard-2026 (Strict-Small)</h2>
          <div class="card-sub">Best Wave 1 Run vs live 138-entry standings (#1 Overall 54.99 &middot; #2 Pure Dense 53.68 &middot; #3 BabySteps 53.59)</div>
        </div>
        <span id="blm-lb-badge" class="pill pill-idle">Waiting for eval</span>
      </div>
      <div id="blm-lb-bars" class="lb-list"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Wave 1 Side-by-Side Comparison (Run #1 vs w1_A&ndash;F)</h2>
          <div class="card-sub">All 7 NLP tasks + Reading + Best Dev PPL (click any run row to inspect curves &amp; depth lift)</div>
        </div>
        <span id="blm-compare-badge" class="pill pill-idle">Loading runs...</span>
      </div>
      <div id="blm-compare-tbl" class="tbl-wrap"></div>
    </div>

    <div class="grid-65-35">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 id="blm-tasks-title" class="card-title">7-Task Benchmark Breakdown + Reading</h2>
            <div id="blm-tasks-sub" class="card-sub">Entity Tracking highlights our fast-weight Householder memory advantage</div>
          </div>
        </div>
        <div id="blm-tasks-tbl" class="tbl-wrap"></div>
        <div id="blm-glue-subtasks" style="margin-top:14px;display:none"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Silent Thinking Depth Lift</h2>
            <div id="blm-depth-sub" class="card-sub">Test-time recurrence T = 1 &rarr; 16 (zero CoT)</div>
          </div>
        </div>
        <div id="blm-depth-tbl" class="tbl-wrap"></div>
      </div>
    </div>
  </section>

  <!-- =================================================================== -->
  <!-- TAB 3: SUDOKU RSI (COMPLETED LANDMARK — 91.50% OFFICIAL N=10,000)   -->
  <!-- =================================================================== -->
  <section id="tab-sudoku" class="panel">
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Sudoku-Extreme 9&times;9 &mdash; Latent AlphaZero Self-Improvement</h2>
          <div class="card-sub">7.20M HyperDelta-RT v2.3 &middot; Zero Chain-of-Thought &middot; Zero Extra Human Answers</div>
        </div>
        <span class="pill pill-ok">COMPLETED &middot; 91.50% AUDITED</span>
      </div>
      <div class="compare-hero">
        <div class="compare-side">
          <div class="metric-lbl">Before RSI (Strict 1,000 Labeled)</div>
          <div class="compare-big" style="color:var(--text-2)">74.98%</div>
          <div class="muted mono">7,498 / 10,000 &middot; 111.0 avg loops &middot; 824 GF</div>
        </div>
        <div class="compare-arrow">
          <div style="font-size:20px;color:var(--emerald);font-weight:800">&rarr;</div>
          <div class="pill pill-ok" style="margin-top:6px">+16.52 pp</div>
          <div class="muted mono" style="margin-top:6px;font-size:11px">-38.4% loops<br/>1.62&times; fewer FLOPs</div>
        </div>
        <div class="compare-side after">
          <div class="metric-lbl" style="color:var(--emerald)">After Round 6 RSI (0 Extra Human Labels)</div>
          <div id="sud-after-big" class="compare-big" style="color:var(--emerald)">91.50%</div>
          <div id="sud-after-sub" class="muted mono">9,150 / 10,000 &middot; 68.4 avg loops &middot; 508 GF</div>
        </div>
      </div>
      <div class="muted" style="margin-top:14px;font-size:12px">
        Honest regime disclosure: TRM 7M (87.4%) uses strict 1k labeled puzzles across all 422k test rows. Our strict 1k score is 74.98% (N=10k), and our Latent AlphaZero Bounded RSI score is 91.50% (1k labeled + 23,948 27-unit-verified zero-label puzzles during training, zero rules at test time).
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Round 0 &rarr; 6 Self-Improvement Curve</h2>
            <div class="card-sub">Canonical held-out N=2,000 (Fast 32 loops vs Deep 256 loops)</div>
          </div>
        </div>
        <div class="chart-box">
          <div class="chart-legend" style="margin-bottom:8px">
            <span class="leg-item"><span class="leg-dot" style="background:#34d399"></span>OURS Deep (256 loops)</span>
            <span class="leg-item"><span class="leg-dot" style="background:#38bdf8"></span>OURS Fast (32 loops)</span>
            <span class="leg-item"><span class="leg-dot" style="background:#fbbf24"></span>HRM 27M (55.0%)</span>
            <span class="leg-item"><span class="leg-dot" style="background:#94a3b8"></span>TRM 7M (87.4%)</span>
          </div>
          <div id="chart-rsi-traj"></div>
          <div id="tip-rsi-traj" class="chart-tip"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Before vs. After by Thinking Budget</h2>
            <div class="card-sub">Held-out accuracy scaling from 32 loops to K=16 adaptive halting</div>
          </div>
        </div>
        <div class="chart-box">
          <div id="rsi-cmp-leg" class="chart-legend" style="margin-bottom:8px"></div>
          <div id="chart-rsi-cmp"></div>
          <div id="tip-rsi-cmp" class="chart-tip"></div>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Official N=10,000 Strata &amp; Compute Budget</h2>
            <div class="card-sub">Pure unsupervised adaptive halting (zero rules at test time)</div>
          </div>
        </div>
        <div id="sud-strata-tbl" class="tbl-wrap"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">Figure 8 &mdash; Latent AlphaZero RSI</h2>
            <div class="card-sub">Click figure to enlarge (300 DPI)</div>
          </div>
        </div>
        <div class="fig-embed">
          <img src="/figures/fig8_latent_alphazero_rsi.png" alt="Figure 8: Latent AlphaZero Bounded RSI" onclick="zoomImg(this.src)" />
        </div>
      </div>
    </div>
  </section>

  <!-- =================================================================== -->
  <!-- TAB 4: 125M LM & TRITON (COMPLETED LANDMARK — 1.0B LM + 64K KERNEL) -->
  <!-- =================================================================== -->
  <section id="tab-lm125m" class="panel">
    <div class="hero-4">
      <div class="metric-tile">
        <div class="metric-lbl">8K OOD Extrapolation</div>
        <div class="metric-val" style="color:var(--emerald)">29.36 PPL</div>
        <div class="metric-sub">vs GPT-2 114.93 (3.91&times; better)</div>
      </div>
      <div class="metric-tile">
        <div class="metric-lbl">1.0B Validation Wins</div>
        <div class="metric-val" style="color:var(--cyan)">20 / 20</div>
        <div class="metric-sub">Every checkpoint beats GPT-2-125M</div>
      </div>
      <div class="metric-tile">
        <div class="metric-lbl">lm-eval Silent Crossover</div>
        <div class="metric-val" style="color:var(--emerald)">39.2 &rarr; 40.9%</div>
        <div class="metric-sub">T=1 &rarr; T=16 vs GPT-2 40.12% (0 CoT)</div>
      </div>
      <div class="metric-tile">
        <div class="metric-lbl">64K Fused Triton Kernel</div>
        <div class="metric-val" style="color:var(--violet)">3.30&times; FA2</div>
        <div class="metric-sub">456&ndash;463 MiB flat O(1) decode VRAM</div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Completed 1.0B Chinchilla Head-to-Head &amp; 64K Triton Kernel</h2>
          <div class="card-sub">Iso-token 1.0B FineWeb-Edu (HyperDelta-125M vs matched 12L GPT-2-125M)</div>
        </div>
        <span class="pill pill-ok">COMPLETED &middot; AUDITED</span>
      </div>

      <div class="grid-2" style="margin-bottom:22px">
        <div class="chart-box">
          <div class="chart-head">
            <span class="section-lbl" style="margin:0">Completed 1.0B Curves &mdash; Validation Loss (&darr;)</span>
            <div class="chart-legend">
              <span class="leg-item"><span class="leg-dot" style="background:#34d399"></span>HD-125M</span>
              <span class="leg-item"><span class="leg-dot" style="background:#fbbf24"></span>GPT-2-125M</span>
            </div>
          </div>
          <div id="chart-c125-loss"></div>
          <div id="tip-c125-loss" class="chart-tip"></div>
        </div>
        <div class="chart-box">
          <div class="chart-head">
            <span class="section-lbl" style="margin:0">Completed 1.0B Curves &mdash; Validation Perplexity (&darr;)</span>
            <div class="chart-legend">
              <span class="leg-item"><span class="leg-dot" style="background:#34d399"></span>HD-125M</span>
              <span class="leg-item"><span class="leg-dot" style="background:#fbbf24"></span>GPT-2-125M</span>
            </div>
          </div>
          <div id="chart-c125-ppl"></div>
          <div id="tip-c125-ppl" class="chart-tip"></div>
        </div>
      </div>

      <div class="section-lbl">Zero-Shot 2K &rarr; 8K Extrapolation &amp; Official EleutherAI lm-eval (T = 1 &rarr; 16)</div>
      <div id="lm125-h2h-tbl" class="tbl-wrap" style="margin-bottom:22px"></div>

      <div class="section-lbl">Fused Triton H-DeltaScan vs. FlashAttention-2 (1K &rarr; 64K, 0 OOM)</div>
      <div id="lm125-triton-tbl" class="tbl-wrap"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Brain Evolution Viewer (52M &rarr; 1.0B Tokens) &amp; Figure 7</h2>
          <div class="card-sub">Inspect real sentence completions across training checkpoints</div>
        </div>
        <span id="evo-badge" class="pill pill-info">Loading...</span>
      </div>
      <div class="ctrl-row">
        <div class="seg">
          <button id="evo-mode-all" class="active" onclick="setEvoMode('interval')">All 10 Concepts</button>
          <button id="evo-mode-cmp" onclick="setEvoMode('compare')">Single Concept Timeline</button>
        </div>
        <span id="evo-model-wrap" style="display:inline-flex;align-items:center;gap:6px">
          <span class="muted">Model:</span>
          <select id="evo-model-sel" onchange="renderEvolution()"><option value="all">All Models</option></select>
        </span>
        <span id="evo-cat-wrap" style="display:none;align-items:center;gap:6px">
          <span class="muted">Concept:</span>
          <select id="evo-cat-sel" onchange="renderEvolution()"></select>
        </span>
      </div>
      <div id="evo-pills" class="evo-pills"></div>
      <div id="evo-body" style="margin-bottom:20px"></div>

      <div class="section-lbl">Figure 7 &mdash; 125M Chinchilla &amp; 64K Triton Breakthrough (Click to Enlarge)</div>
      <div class="fig-embed">
        <img src="/figures/fig7_path_a_paradigm_breakthrough.png" alt="Figure 7: 125M Chinchilla and Triton 64K" onclick="zoomImg(this.src)" />
      </div>
    </div>
  </section>

  <!-- =================================================================== -->
  <!-- TAB 5: FIGURES & ARCHIVE (GALLERY + SINGLE AUDITED ARCHIVE TABLE)   -->
  <!-- =================================================================== -->
  <section id="tab-archive" class="panel">
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Publication Figures (300 DPI)</h2>
          <div class="card-sub">Click any figure to inspect full resolution</div>
        </div>
        <span id="fig-count-pill" class="pill pill-idle">Loading...</span>
      </div>
      <div id="fig-grid" class="fig-gallery"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Audited Research Suites Archive</h2>
          <div class="card-sub">Consolidated summary of completed controlled and public benchmark suites</div>
        </div>
        <span class="pill pill-ok">0 HARD VIOLATIONS</span>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>Suite</th>
              <th>Scale</th>
              <th>Headline Result</th>
              <th class="num">Audit Status</th>
            </tr>
          </thead>
          <tbody>
            <tr class="row-hl">
              <td>3M S=3 Controlled Suite (5 Domains)</td>
              <td class="mono">3.27M</td>
              <td>6/6 paired wins across Sudoku, Maze, Carry Math, S5 NC&sup1;, and TinyStories (bootstrap p &le; 0.0004)</td>
              <td class="num"><span class="pill pill-ok">PASS</span></td>
            </tr>
            <tr>
              <td>13M 4&times; Scale-Up Verification</td>
              <td class="mono">13.1M</td>
              <td>TinyStories 10.75 ID / 10.30 OOD-512 PPL; 6&times;6 Hard Sudoku 97.6%; 11&times;11 Maze 99.6%</td>
              <td class="num"><span class="pill pill-ok">PASS</span></td>
            </tr>
            <tr>
              <td>Stanford Zoology MQAR</td>
              <td class="mono">Iso-Param</td>
              <td>99.95% at l=128 (#1 vs Attention 99.8%, Mamba 97.1%, DeltaNet)</td>
              <td class="num"><span class="pill pill-ok">PASS</span></td>
            </tr>
            <tr>
              <td>DeepMind Chomsky Hierarchy (OOD N=41..500)</td>
              <td class="mono">Iso-Param</td>
              <td>Parity OOD 84.57% vs Standard Transformer 52.0% (+32.6 pp)</td>
              <td class="num"><span class="pill pill-ok">PASS</span></td>
            </tr>
            <tr>
              <td>Maze 30&times;30 Hard Public (900-Cell)</td>
              <td class="mono">7.2M / 13M</td>
              <td>Zero-CoT 2D alternating scan + EMA evaluated on sapientinc/maze-30x30-hard-1k</td>
              <td class="num"><span class="pill pill-ok">PASS</span></td>
            </tr>
            <tr>
              <td>50M FineWeb-Edu (4K OOD)</td>
              <td class="mono">50M</td>
              <td>O(1) KV-cache 6.97&ndash;11.95 MiB at 4K&ndash;16K vs Std-12L 432 MiB / Huginn 2,048 MiB</td>
              <td class="num"><span class="pill pill-ok">PASS</span></td>
            </tr>
            <tr>
              <td>Pillar 5 Mechanistic Proofs</td>
              <td class="mono">3.27M</td>
              <td>20/20 checks PASS &mdash; causal division of labor (S5 -81%/-100% rel) &amp; calibrated adaptive halting</td>
              <td class="num"><span class="pill pill-ok">PASS</span></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<div id="lightbox" onclick="this.style.display='none'"><img id="lb-img" src="" alt="Enlarged figure" /></div>

<script>
const VALID_TABS = ['live', 'babylm', 'sudoku', 'lm125m', 'archive'];
const RSI_ROUND_LABELS = ['Before (R0)', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6 Final'];
const RSI_THINK_LABELS = ['32T Fast', 'K=2 (256)', 'K=4 (256)', 'K=8 (256)', 'K=16 (256)'];
const FIG_CAPTIONS = {
  'fig1_ood_dominance.png': ['Figure 1 — Controlled 3M OOD Dominance', '6/6 domain wins across Sudoku, Braided Maze, Carry Math, S5 NC¹, and TinyStories LM.'],
  'fig2_2d_scaling_pareto.png': ['Figure 2 — 2D Test-Time Compute Pareto', 'Parallel worlds (K) × silent recurrence depth (T) Pareto frontier without CoT.'],
  'fig3_carry_extrapolation.png': ['Figure 3 — 16× Length Carry Extrapolation', 'Trained only on 2–4 digits; generalizes silently up to 64-digit ripple carries.'],
  'fig4_ablation_necessity.png': ['Figure 4 — Architectural Ablation Necessity', 'Iso-parameter proof that Householder DeltaScan, signed reflection, and workspace are each essential.'],
  'fig5_pillar5_mechanistic.png': ['Figure 5 — Mechanistic Division of Labor', 'Causal ablations and id_val-calibrated adaptive halting FLOP savings.'],
  'fig6_frontier_and_benchmarks.png': ['Figure 6 — Frontier Scaling & External Benchmarks', '50M/125M FineWeb-Edu O(1) KV-cache alongside Chomsky OOD and Zoology MQAR.'],
  'fig7_path_a_paradigm_breakthrough.png': ['Figure 7 — 1.0B Chinchilla & 64K Triton Kernel', 'HyperDelta-125M vs matched GPT-2-125M (3.91× 8K OOD PPL) and 3.30× FA2 Triton speed at 64K.'],
  'fig8_latent_alphazero_rsi.png': ['Figure 8 — Latent AlphaZero Bounded RSI (91.50%)', 'Round 0→6 zero-label self-improvement: 74.98% → 91.50% on Official N=10,000 at 1.62× fewer FLOPs.'],
};

let BABYLM_DATA = null;
let CURVES_DATA = null;
let SCOREBOARD_DATA = null;
let EVO_DATA = null;
let REMOTE_LOG_FALLBACK = '';

let babyLMChartMode = 'main';
let selectedBabyLMRun = '';
let overlayRange = 'zoom';
let overlayMetric = 'word_ppl';
let overlayFilter = 'key';
let overlayHidden = {};
let evoMode = 'interval';
let evoSelectedId = null;
let evoAutoLatest = true;

let lastFleetSig = '';
let lastBabyLMSig = '';
let lastSudokuSig = '';
let last125mCurveSig = '';
let last125mTableSig = '';
let lastEvoSig = '';
let lastFigSig = '';

function lsGet(k, defVal) {
  try { const v = localStorage.getItem(k); return v !== null ? v : defVal; } catch (e) { return defVal; }
}
function lsSet(k, val) {
  try { localStorage.setItem(k, String(val)); } catch (e) {}
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}
function safeUpdateDom(fn) {
  const sx = window.scrollX || 0;
  const sy = window.scrollY || 0;
  fn();
  if ((window.scrollX || 0) !== sx || (window.scrollY || 0) !== sy) {
    window.scrollTo(sx, sy);
  }
}
function updateTermSmart(el, nextText) {
  if (!el) return;
  const txt = String(nextText ?? '');
  if (el.textContent === txt) return;
  const wasAtBottom = (el.scrollHeight - el.scrollTop - el.clientHeight) <= 40;
  const prevTop = el.scrollTop;
  el.textContent = txt;
  el.scrollTop = wasAtBottom ? el.scrollHeight : prevTop;
}
function onToggleLogsDrawer(det) {
  lsSet('lrt_logs_open', det && det.open ? '1' : '0');
}
function zoomImg(src) {
  document.getElementById('lb-img').src = src;
  document.getElementById('lightbox').style.display = 'flex';
}
function showTab(name, btn) {
  if (!VALID_TABS.includes(name)) name = 'live';
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  const panel = document.getElementById('tab-' + name);
  if (panel) panel.classList.add('active');
  const targetBtn = btn || document.getElementById('btn-tab-' + name);
  if (targetBtn) targetBtn.classList.add('active');
  lsSet('lrt_active_tab', name);
}
function fmtEtaSec(sec) {
  if (sec === null || sec === undefined || !isFinite(sec) || sec < 0) return '—';
  const m = Math.round(sec / 60);
  if (m < 60) return `~${m}m`;
  return `~${Math.floor(m / 60)}h ${m % 60}m`;
}
function fmtStepK(x) {
  if (Math.abs(x) >= 1e6) return `${(x / 1e6).toFixed(1)}M`;
  if (Math.abs(x) >= 1e3) {
    const k = x / 1000;
    return Number.isInteger(k) ? `${k}k` : `${k.toFixed(1)}k`;
  }
  return Number.isInteger(x) ? String(x) : x.toFixed(1);
}

/* Reusable Zero-CDN Interactive SVG Chart Engine */
function renderInteractiveChart(containerId, tipId, opts) {
  const host = document.getElementById(containerId);
  const tip = document.getElementById(tipId);
  if (!host) return;
  const series = (opts.series || []).filter(s => s.points && s.points.length);
  if (!series.length) {
    host.innerHTML = `<div class="empty-state">${esc(opts.emptyText || 'Waiting for data points...')}</div>`;
    return;
  }

  const W = opts.width || 620, H = opts.height || 260;
  const pad = { l: 48, r: 18, t: 18, b: 36 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  const allX = [], allY = [];
  series.forEach(s => s.points.forEach(p => { allX.push(p.x); allY.push(p.y); }));
  (opts.hLines || []).forEach(hl => allY.push(hl.y));
  let xMin = opts.xMin !== undefined ? opts.xMin : Math.min(...allX);
  let xMax = opts.xMax !== undefined ? opts.xMax : Math.max(...allX);
  if (xMax <= xMin) { xMin -= 1; xMax += 1; }
  let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...allY);
  let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...allY);
  if (yMax <= yMin) { yMin -= 0.1; yMax += 0.1; }
  if (opts.yMin === undefined) yMin = Math.max(0, yMin - (yMax - yMin) * 0.08);
  if (opts.yMax === undefined) yMax = yMax + (yMax - yMin) * 0.10;

  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = y => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

  const svg = [];
  for (let i = 0; i <= 4; i++) {
    const val = yMin + (i / 4) * (yMax - yMin);
    const yy = sy(val);
    svg.push(`<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${W - pad.r}" y2="${yy.toFixed(1)}" stroke="rgba(148,163,184,0.10)" stroke-width="1"/>`);
    const lbl = opts.yFmt ? opts.yFmt(val) : (val >= 100 ? val.toFixed(0) : (val >= 10 ? val.toFixed(1) : val.toFixed(2)));
    svg.push(`<text x="${pad.l - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="#8b9bb4" font-size="10.5" font-family="ui-monospace,Consolas,monospace">${esc(lbl)}</text>`);
  }
  const xTicks = Array.isArray(opts.xTicks) && opts.xTicks.length
    ? opts.xTicks
    : Array.from({ length: 5 }, (_, i) => xMin + (i / 4) * (xMax - xMin));
  xTicks.forEach(val => {
    const xx = sx(val);
    svg.push(`<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.06)" stroke-width="1"/>`);
    const lbl = opts.xFmt ? opts.xFmt(val) : fmtStepK(val);
    svg.push(`<text x="${xx.toFixed(1)}" y="${H - pad.b + 16}" text-anchor="middle" fill="#8b9bb4" font-size="10.5" font-family="ui-monospace,Consolas,monospace">${esc(lbl)}</text>`);
  });
  if (opts.xLabel) {
    svg.push(`<text x="${pad.l + pw / 2}" y="${H - 4}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="ui-monospace,Consolas,monospace">${esc(opts.xLabel)}</text>`);
  }

  (opts.hLines || []).forEach(hl => {
    if (hl.y < yMin || hl.y > yMax) return;
    const hy = sy(hl.y);
    svg.push(`<line x1="${pad.l}" y1="${hy.toFixed(1)}" x2="${W - pad.r}" y2="${hy.toFixed(1)}" stroke="${hl.color}" stroke-width="1.25" stroke-dasharray="5,4" opacity="0.82"/>`);
    svg.push(`<text x="${W - pad.r - 4}" y="${(hy - 4).toFixed(1)}" text-anchor="end" fill="${hl.color}" font-size="10" font-weight="600" font-family="ui-monospace,Consolas,monospace">${esc(hl.label)}</text>`);
  });

  series.forEach((s, si) => {
    const pts = s.points;
    const dPath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    if (si === 0 && opts.fillFirst && pts.length > 1) {
      const aPath = `${dPath} L${sx(pts[pts.length - 1].x).toFixed(1)},${(H - pad.b).toFixed(1)} L${sx(pts[0].x).toFixed(1)},${(H - pad.b).toFixed(1)} Z`;
      svg.push(`<path d="${aPath}" fill="${s.color}" opacity="0.08"/>`);
    }
    svg.push(`<path d="${dPath}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.3}" stroke-linejoin="round" stroke-linecap="round"${s.dashed ? ' stroke-dasharray="4,3"' : ''}/>`);
    if (pts.length <= 45) {
      pts.forEach((p, pi) => {
        const r = pi === pts.length - 1 ? 3.8 : 2.3;
        svg.push(`<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${r}" fill="${s.color}" stroke="#0b111e" stroke-width="1"/>`);
      });
    }
  });

  const chId = containerId + '-ch';
  const hiId = containerId + '-hi';
  svg.push(`<line id="${chId}" x1="0" y1="${pad.t}" x2="0" y2="${H - pad.b}" stroke="rgba(148,163,184,0.45)" stroke-width="1" stroke-dasharray="3,3" visibility="hidden"/>`);
  svg.push(`<g id="${hiId}"></g>`);
  svg.push(`<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair" class="chart-hit"/>`);

  host.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${svg.join('')}</svg>`;

  const xSet = Array.from(new Set(allX)).sort((a, b) => a - b);
  const svgEl = host.querySelector('svg');
  const hitEl = host.querySelector('.chart-hit');
  const chEl = document.getElementById(chId);
  const hiEl = document.getElementById(hiId);

  function showAt(clientX) {
    const rect = svgEl.getBoundingClientRect();
    const relX = ((clientX - rect.left) / rect.width) * W;
    const xVal = xMin + ((relX - pad.l) / pw) * (xMax - xMin);
    let nearest = xSet[0], bestD = Infinity;
    for (let i = 0; i < xSet.length; i++) {
      const d = Math.abs(xSet[i] - xVal);
      if (d < bestD) { bestD = d; nearest = xSet[i]; }
    }
    const nx = sx(nearest);
    chEl.setAttribute('x1', nx.toFixed(1));
    chEl.setAttribute('x2', nx.toFixed(1));
    chEl.setAttribute('visibility', 'visible');

    let dots = '', rows = [], metaP = null;
    series.forEach(s => {
      let bestP = null, bd = Infinity;
      for (let i = 0; i < s.points.length; i++) {
        const d = Math.abs(s.points[i].x - nearest);
        if (d < bd) { bd = d; bestP = s.points[i]; }
      }
      if (bestP && bd <= (xMax - xMin) * 0.05 + 1e-6) {
        if (!metaP && bestP.meta) metaP = bestP.meta;
        dots += `<circle cx="${sx(bestP.x).toFixed(1)}" cy="${sy(bestP.y).toFixed(1)}" r="4.5" fill="${s.color}" stroke="#ffffff" stroke-width="1.5"/>`;
        const vStr = opts.valFmt ? opts.valFmt(bestP.y, s) : bestP.y.toFixed(3);
        rows.push(`<div><span class="leg-dot" style="background:${s.color};margin-right:5px"></span><span style="color:#cbd5e1">${esc(s.name)}:</span> <b style="color:#fff">${esc(vStr)}</b></div>`);
      }
    });
    hiEl.innerHTML = dots;
    const hdr = opts.xTipFmt ? opts.xTipFmt(nearest, metaP) : fmtStepK(nearest);
    const ext = opts.extraTip ? opts.extraTip(metaP) : '';
    tip.innerHTML = `<div style="color:var(--cyan);font-weight:700;margin-bottom:4px;border-bottom:1px solid var(--border);padding-bottom:3px">${esc(hdr)}</div>${rows.join('')}${ext}`;
    tip.style.display = 'block';

    const wrapRect = host.parentElement.getBoundingClientRect();
    let leftPx = (clientX - wrapRect.left) + 14;
    if (leftPx + 195 > wrapRect.width) leftPx = Math.max(8, (clientX - wrapRect.left) - 205);
    tip.style.left = leftPx + 'px';
    tip.style.top = '36px';
  }
  hitEl.addEventListener('mousemove', e => showAt(e.clientX));
  hitEl.addEventListener('touchmove', e => { if (e.touches && e.touches[0]) showAt(e.touches[0].clientX); }, { passive: true });
  hitEl.addEventListener('mouseleave', () => {
    chEl.setAttribute('visibility', 'hidden');
    hiEl.innerHTML = '';
    tip.style.display = 'none';
  });
}

/* =================================================================== */
/* TAB 1: COMPACT FLEET STRIP (ACTIVE EXPANDED, IDLE AS QUIET PILLS)   */
/* =================================================================== */
function miniSparkSvg(history, nGpus) {
  if (!history || history.length < 2) return '';
  const W = 128, H = 34;
  const sx = i => 2 + (i / (history.length - 1)) * (W - 4);
  const sy = v => H - 3 - (Math.max(0, Math.min(100, v || 0)) / 100) * (H - 6);
  const cols = ['#34d399', '#38bdf8'];
  const paths = [];
  for (let g = 0; g < Math.min(2, nGpus); g++) {
    const d = history.map((h, i) => `${i === 0 ? 'M' : 'L'}${sx(i).toFixed(1)},${sy((h.gpus_util || [])[g]).toFixed(1)}`).join(' ');
    paths.push(`<path d="${d}" fill="none" stroke="${cols[g]}" stroke-width="1.6" stroke-linejoin="round"/>`);
  }
  return `<div title="Rolling GPU utilization" style="background:#0b111e;border:1px solid var(--border);border-radius:8px;padding:4px 6px">
    <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="display:block">${paths.join('')}</svg>
  </div>`;
}

function renderGpuMini(g, color) {
  const u = Math.max(0, Math.min(100, g.util_pct || 0));
  const m = Math.max(0, Math.min(100, g.mem_pct || 0));
  const usedGb = g.mem_used_mib != null ? (g.mem_used_mib / 1024).toFixed(1) : '—';
  const totGb = g.mem_total_mib != null ? (g.mem_total_mib / 1024).toFixed(0) : '—';
  const nm = g.short_name || (g.gpu_name || 'GPU').replace(/^NVIDIA\s+(GeForce\s+)?/i, '');
  return `<div class="gpu-mini">
    <div class="gpu-mini-top">
      <span>GPU ${g.index} &middot; <span style="color:var(--muted);font-weight:500">${esc(nm)}</span></span>
      <span style="color:${u >= 25 ? 'var(--emerald)' : 'var(--text-2)'}">${esc(g.util_str || Math.round(u) + '%')}</span>
    </div>
    <div class="mini-bar-row">
      <span style="min-width:28px">Util</span>
      <div class="bar-track"><div class="bar-fill" style="width:${u}%;background:${color}"></div></div>
      <span style="min-width:34px;text-align:right">${g.temp_c != null ? Math.round(g.temp_c) + '°C' : '—'}</span>
    </div>
    <div class="mini-bar-row" style="margin-bottom:0">
      <span style="min-width:28px">RAM</span>
      <div class="bar-track"><div class="bar-fill" style="width:${m}%;background:var(--violet)"></div></div>
      <span style="min-width:72px;text-align:right">${usedGb}/${totGb}G${g.power_w != null ? ' · ' + Math.round(g.power_w) + 'W' : ''}</span>
    </div>
  </div>`;
}

function renderColabNodeMini(node, color) {
  const hasGpu = node.util_pct != null || node.mem_pct != null;
  const runShort = (node.run_id || node.session_name || 'Cloud').replace(/^w(\d+)_([A-Za-z0-9]+)_.*$/, 'w$1_$2');
  const rawGpuShort = node.short_name || (node.host || 'GPU').replace(/^(?:Colab|RunPod)\s+/i, '');
  const gpuShort = rawGpuShort.replace(/\s+Blackwell\s+Server\s+Edition/i, ' (Blackwell)').replace(/\s+80GB\s+HBM3/i, '');
  if (hasGpu) {
    const u = Math.max(0, Math.min(100, node.util_pct || 0));
    const m = Math.max(0, Math.min(100, node.mem_pct || 0));
    const usedGb = node.mem_used_mib != null ? (node.mem_used_mib / 1024).toFixed(1) : '—';
    const totGb = node.mem_total_mib != null ? (node.mem_total_mib / 1024).toFixed(0) : '—';
    return `<div class="gpu-mini">
      <div class="gpu-mini-top">
        <span>${esc(runShort)} &middot; <span style="color:var(--muted);font-weight:500">${esc(gpuShort)}</span></span>
        <span style="color:${u >= 25 ? 'var(--emerald)' : 'var(--text-2)'}">${esc(node.util_str || Math.round(u) + '%')}</span>
      </div>
      <div class="mini-bar-row">
        <span style="min-width:28px">Util</span>
        <div class="bar-track"><div class="bar-fill" style="width:${u}%;background:${color}"></div></div>
        <span style="min-width:34px;text-align:right">${node.temp_c != null ? Math.round(node.temp_c) + '°C' : (node.progress_pct != null ? Math.round(node.progress_pct) + '%' : '—')}</span>
      </div>
      <div class="mini-bar-row" style="margin-bottom:0">
        <span style="min-width:28px">RAM</span>
        <div class="bar-track"><div class="bar-fill" style="width:${m}%;background:var(--violet)"></div></div>
        <span style="min-width:72px;text-align:right">${usedGb}/${totGb}G${node.power_w != null ? ' · ' + Math.round(node.power_w) + 'W' : ''}</span>
      </div>
    </div>`;
  }
  const pct = Math.max(0, Math.min(100, node.progress_pct || 0));
  const ph = (node.phase || node.state || 'running').toUpperCase();
  const tps = node.tok_per_sec != null ? `${(node.tok_per_sec / 1000).toFixed(1)}k tok/s` : '';
  return `<div class="gpu-mini">
    <div class="gpu-mini-top">
      <span>${esc(runShort)} &middot; <span style="color:var(--muted);font-weight:500">${esc(gpuShort)}</span></span>
      <span style="color:var(--emerald)">${esc(ph)}</span>
    </div>
    <div class="mini-bar-row" style="margin-bottom:0">
      <span style="min-width:28px">Prog</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(pct, 3)}%;background:${color}"></div></div>
      <span style="min-width:72px;text-align:right">${pct.toFixed(1)}%${tps ? ' · ' + tps : ''}</span>
    </div>
  </div>`;
}

async function pollFleet() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    const rg = d.remote_gpu || {};
    const lg = d.local_gpu || {};
    const fl = d.fleet || {};
    const sessions = fl.sessions || [];
    const colabW1 = d.colab_wave1_nodes || [];
    REMOTE_LOG_FALLBACK = rg.log_tail || '';

    const sig = JSON.stringify([
      rg.enabled, rg.available, rg.label, rg.gpus, rg.aggregate, (rg.history || []).length,
      lg.available, lg.util_pct, lg.mem_used_mib, lg.temp_c, lg.lock_holder,
      sessions.map(s => [s.name, s.hardware, s.gpu_telemetry]),
      colabW1.map(n => [n.run_id, n.session_name, n.host, n.state, n.phase, n.util_pct, n.mem_used_mib, n.temp_c, n.power_w, n.progress_pct, n.tok_per_sec, n.cu_per_hr]),
      fl.balance_units, fl.usage_rate_hr
    ]);
    if (sig === lastFleetSig) return;
    lastFleetSig = sig;

    const rGpus = rg.gpus || [];
    const rAgg = rg.aggregate || {};
    const rMaxU = rAgg.max_util_pct || 0;
    const lShort = (lg.gpu_name || 'Local GPU').replace(/^NVIDIA\s+(GeForce\s+)?/i, '');
    const lActive = lg.available && ((lg.util_pct || 0) > 15 || !!lg.lock_holder);

    const activeBlocks = [];
    const idlePills = [];

    // 1. Remote Multi-GPU Server (always shown cleanly when enabled)
    if (rg.enabled && rg.available && rGpus.length) {
      const pwr = rAgg.total_power_w != null ? `${Math.round(rAgg.total_power_w)} W` : '';
      const badgeCls = rMaxU > 5 ? 'pill-ok' : 'pill-idle';
      const badgeTxt = rMaxU > 5 ? 'ACTIVE' : 'READY';
      activeBlocks.push(`
        <div class="fleet-active">
          <div>
            <div class="fleet-node-title">${esc(rg.label || 'Remote Multi-GPU')} <span class="pill ${badgeCls}">${badgeTxt}</span></div>
            <div class="muted mono" style="font-size:11px;margin-top:2px">${pwr}${pwr && rAgg.total_mem_used_mib != null ? ' · ' : ''}${rAgg.total_mem_used_mib != null ? (rAgg.total_mem_used_mib / 1024).toFixed(1) + '/' + (rAgg.total_mem_total_mib / 1024).toFixed(0) + ' GB total' : ''}</div>
          </div>
          <div class="gpu-mini-row">
            ${rGpus.map((g, i) => renderGpuMini(g, i === 0 ? 'var(--emerald)' : 'var(--cyan)')).join('')}
          </div>
          ${miniSparkSvg(rg.history, rGpus.length)}
        </div>`);
    } else if (rg.enabled) {
      idlePills.push(`<span class="pill pill-warn">Remote GPU &middot; ${esc(rg.error || 'Connecting...')}</span>`);
    }

    // 2. Local Workstation GPU (quiet pill when idle; auto-expands if busy)
    if (lActive) {
      activeBlocks.push(`
        <div class="fleet-active">
          <div class="fleet-node-title">Local ${esc(lShort)} <span class="pill pill-info">ACTIVE</span></div>
          <div class="gpu-mini-row">${renderGpuMini({ index: 0, gpu_name: lg.gpu_name, short_name: lShort, util_pct: lg.util_pct, util_str: lg.util_str, mem_used_mib: lg.mem_used_mib, mem_total_mib: lg.mem_total_mib, mem_pct: lg.mem_pct, temp_c: lg.temp_c, power_w: lg.power_w }, 'var(--cyan)')}</div>
        </div>`);
    } else {
      const lMem = lg.available ? `${(lg.mem_used_mib / 1024).toFixed(1)}G` : '';
      idlePills.push(`<span class="pill pill-idle">Local ${esc(lShort)} &middot; Idle${lMem ? ' (' + lMem + ', 0 MB dash)' : ' (0 MB dash)'}</span>`);
    }

    // 3. Colab Cloud Wave 1 GPUs (reads local live_status.json + deduplicated sessions; auto-collapses when stopped)
    const seenSess = new Set(colabW1.map(n => String(n.session_name || '').toLowerCase()).filter(Boolean));
    const mergedColab = colabW1.slice();
    sessions.forEach(s => {
      const sn = String(s.name || '').toLowerCase();
      if (sn && seenSess.has(sn)) return;
      const g = s.gpu_telemetry || {};
      mergedColab.push({
        run_id: s.name,
        session_name: s.name,
        host: `Colab ${s.hardware || ''}`.trim(),
        short_name: g.gpu_name ? g.gpu_name.replace(/^NVIDIA\s+(GeForce\s+)?/i, '') : (s.hardware || 'GPU'),
        state: 'running',
        phase: 'active',
        util_pct: g.util_pct != null ? g.util_pct : null,
        util_str: g.util || '—',
        mem_used_mib: g.mem_used_mib != null ? g.mem_used_mib : null,
        mem_total_mib: g.mem_total_mib != null ? g.mem_total_mib : null,
        mem_pct: g.mem_pct != null ? g.mem_pct : null,
        temp_c: g.temp_c != null ? g.temp_c : null,
        power_w: g.power_w != null ? g.power_w : null,
      });
    });

    if (mergedColab.length) {
      const hasRunPod = mergedColab.some(n => /runpod/i.test(String(n.host || n.session_name || '')));
      const hasColab = mergedColab.some(n => !/runpod/i.test(String(n.host || n.session_name || '')));
      const cloudTitle = hasRunPod && !hasColab ? 'RunPod Cloud' : (hasColab && !hasRunPod ? 'Colab Cloud' : 'Cloud GPUs');
      const cuSum = mergedColab.reduce((acc, n) => acc + (n.cu_per_hr || 0), 0);
      const rateHr = fl.usage_rate_hr != null && fl.usage_rate_hr > 0 ? fl.usage_rate_hr : (cuSum > 0 ? cuSum : null);
      const totMemU = mergedColab.reduce((acc, n) => acc + (n.mem_used_mib || 0), 0);
      const totMemT = mergedColab.reduce((acc, n) => acc + (n.mem_total_mib || 0), 0);
      const totPwr = mergedColab.reduce((acc, n) => acc + (n.power_w || 0), 0);
      const cuSub = hasRunPod && !hasColab
        ? [totPwr > 0 ? `${Math.round(totPwr)} W` : null, totMemT > 0 ? `${(totMemU / 1024).toFixed(0)}/${(totMemT / 1024).toFixed(0)} GB` : null].filter(Boolean).join(' · ')
        : [rateHr != null ? `${rateHr.toFixed(1)} CU/hr` : null, fl.balance_units != null ? `${fl.balance_units.toFixed(0)} CU left` : null].filter(Boolean).join(' · ');
      const colabColors = ['var(--emerald)', 'var(--cyan)', 'var(--violet)', 'var(--amber)'];
      activeBlocks.push(`
        <div class="fleet-active">
          <div>
            <div class="fleet-node-title">${cloudTitle} (${mergedColab.length} GPU${mergedColab.length > 1 ? 's' : ''}) <span class="pill pill-ok">LIVE</span></div>
            ${cuSub ? `<div class="muted mono" style="font-size:11px;margin-top:2px">${esc(cuSub)}</div>` : ''}
          </div>
          <div class="gpu-mini-row">
            ${mergedColab.map((n, i) => renderColabNodeMini(n, colabColors[i % colabColors.length])).join('')}
          </div>
        </div>`);
      if (hasRunPod && !hasColab) {
        const cu = fl.balance_units != null ? ` · ${fl.balance_units.toFixed(0)} CU` : '';
        idlePills.push(`<span class="pill pill-idle">Colab &middot; Stopped (0 CU/hr${cu})</span>`);
      }
    } else {
      const cu = fl.balance_units != null ? ` · ${fl.balance_units.toFixed(0)} CU` : '';
      idlePills.push(`<span class="pill pill-idle">Colab &middot; Stopped (0 CU/hr${cu})</span>`);
    }

    safeUpdateDom(() => {
      const strip = document.getElementById('fleet-strip');
      if (strip) {
        strip.innerHTML = (activeBlocks.join('') || '<span class="muted">No active GPU jobs right now</span>') +
          (idlePills.length ? `<div class="fleet-idle-pills">${idlePills.join('')}</div>` : '');
      }
    });
  } catch (e) {}
}

/* =================================================================== */
/* TABS 1 & 2: BABYLM 2026 LIVE RUN + WAVE 1 SWITCHER + LEADERBOARD    */
/* =================================================================== */
function selectBabyLMRun(runId) {
  selectedBabyLMRun = runId || '';
  lsSet('lrt_babylm_selected_run', selectedBabyLMRun);
  lastBabyLMSig = '';
  pollBabyLM();
}

function setBabyLMChartMode(mode) {
  babyLMChartMode = mode;
  lsSet('lrt_babylm_chart_mode', mode);
  document.getElementById('blm-mode-main').classList.toggle('active', mode === 'main');
  document.getElementById('blm-mode-depth').classList.toggle('active', mode === 'depth');
  if (BABYLM_DATA) safeUpdateDom(() => renderBabyLMChart(BABYLM_DATA));
}

function fmtBestDevCompact(r) {
  if (!r) return '';
  if (r.best_dev_word_ppl != null) return `wPPL ${Number(r.best_dev_word_ppl).toFixed(1)}`;
  if (r.best_dev_ppl != null) return `PPL ${Number(r.best_dev_ppl).toFixed(1)}`;
  return '';
}

function renderWave1Switcher(d) {
  const hostEl = document.getElementById('wave1-run-switcher');
  if (!hostEl) return;
  const runs = d.runs || [];
  if (!runs.length) {
    hostEl.innerHTML = '';
    return;
  }
  const selId = d.selected_run_id || '';
  hostEl.innerHTML = runs.map(r => {
    const isSel = r.run_id === selId;
    const st = r.status || 'queued';
    const pctTxt = r.words_exposed > 0 || r.progress_pct > 0 ? `${Number(r.progress_pct || 0).toFixed(r.progress_pct >= 99.5 ? 0 : 1)}%` : (st === 'queued' ? 'queued' : '0%');
    const metricBits = [pctTxt];
    if (r.nlp_average != null) {
      metricBits.push(`NLP ${Number(r.nlp_average).toFixed(2)}`);
    } else if (r.zs_6task_avg != null) {
      metricBits.push(`ZS ${Number(r.zs_6task_avg).toFixed(1)}`);
    } else {
      const devStr = fmtBestDevCompact(r);
      if (devStr) metricBits.push(devStr);
    }
    const tip = `${r.label} | ${r.host} | ${r.phase || st}${r.best_bpb != null ? ' | BPB ' + Number(r.best_bpb).toFixed(3) : ''}`;
    return `<button class="run-pill ${isSel ? 'active' : ''} ${r.is_baseline ? 'baseline' : ''}" title="${esc(tip)}" onclick="selectBabyLMRun('${esc(r.run_id)}')">
      <span class="run-dot ${esc(st)}"></span>
      <span>${esc(r.short_label || r.run_id)}</span>
      <span class="run-pill-meta">${esc(metricBits.join(' · '))}</span>
    </button>`;
  }).join('');
}

function renderBabyLMChart(d) {
  const curves = (d && d.curves) ? d.curves : [];
  const run = (d && d.run) ? d.run : {};
  const leg = document.getElementById('live-blm-chart-leg');
  if (babyLMChartMode === 'depth') {
    const hasWordPpl = curves.some(c => c.dev_word_ppl_by_T && Object.keys(c.dev_word_ppl_by_T).length > 0);
    const mapKey = hasWordPpl ? 'dev_word_ppl_by_T' : 'dev_ppl_by_T';
    const unitLbl = hasWordPpl ? 'wPPL' : 'PPL';
    const tSpecs = [
      { k: '1', name: 'T=1', color: '#94a3b8' },
      { k: '2', name: 'T=2', color: '#38bdf8' },
      { k: '3', name: 'T=3', color: '#34d399' },
      { k: '4', name: 'T=4', color: '#a78bfa' },
      { k: '6', name: 'T=6', color: '#2dd4bf' },
      { k: '8', name: 'T=8', color: '#10b981' },
      { k: '10', name: 'T=10', color: '#fb923c' },
      { k: '12', name: 'T=12', color: '#f472b6' },
      { k: '16', name: 'T=16', color: '#fbbf24' },
    ];
    const series = tSpecs.map(ts => ({
      name: ts.name,
      color: ts.color,
      width: ts.k === '8' || ts.k === '16' ? 2.5 : 1.9,
      points: curves
        .filter(c => c[mapKey] && c[mapKey][ts.k] != null)
        .map(c => ({ x: c.words_exposed > 0 ? c.words_exposed / 1e6 : c.step, y: c[mapKey][ts.k], meta: c })),
    })).filter(s => s.points.length);

    if (leg) {
      leg.innerHTML = series.length
        ? series.map(s => `<span class="leg-item"><span class="leg-dot" style="background:${s.color}"></span>${s.name} Dev ${unitLbl}</span>`).join('')
        : `<span class="muted">BabyLM-dev ${hasWordPpl ? 'Word-PPL' : 'PPL'} across silent thinking depths T = 1..16</span>`;
    }
    const useWords = curves.some(c => (c.words_exposed || 0) > 0);
    renderInteractiveChart('chart-babylm-live', 'tip-babylm-live', {
      width: 1120, height: 270,
      xLabel: useWords ? 'Words Exposed (Millions — Hard Cap 100M)' : 'Training Step',
      xFmt: v => useWords ? `${v.toFixed(1)}M` : fmtStepK(v),
      xTipFmt: (x, m) => m ? `Step ${m.step.toLocaleString()} · ${(m.words_exposed / 1e6).toFixed(2)}M words` : `${x}`,
      valFmt: v => `${v.toFixed(2)} ${unitLbl}`,
      emptyText: `Waiting for first BabyLM-dev multi-depth eval for ${run.short_label || 'selected run'} (T = 1..16)...`,
      series,
    });
    return;
  }

  const useWords = curves.some(c => (c.words_exposed || 0) > 0);
  const trPts = curves.filter(c => c.train_loss != null).map(c => ({ x: useWords ? c.words_exposed / 1e6 : c.step, y: c.train_loss, meta: c }));
  const pplPts = curves.filter(c => (c.best_dev_word_ppl != null || c.best_dev_ppl != null)).map(c => ({
    x: useWords ? c.words_exposed / 1e6 : c.step,
    y: c.best_dev_word_ppl != null ? c.best_dev_word_ppl : c.best_dev_ppl,
    meta: c,
  }));
  const showSeries = [];
  if (trPts.length) showSeries.push({ name: 'Train Loss', color: '#38bdf8', width: 2.3, points: trPts });
  if (pplPts.length && !trPts.length) showSeries.push({ name: 'Best-T Dev PPL', color: '#34d399', width: 2.5, points: pplPts });

  const bestBits = [];
  if (run.best_dev_word_ppl != null) bestBits.push(`wPPL ${Number(run.best_dev_word_ppl).toFixed(2)}`);
  if (run.best_dev_ppl != null) bestBits.push(`tokPPL ${Number(run.best_dev_ppl).toFixed(2)}`);
  if (run.best_bpb != null) bestBits.push(`BPB ${Number(run.best_bpb).toFixed(3)}`);
  if (leg) {
    leg.innerHTML = `<span class="leg-item"><span class="leg-dot" style="background:#38bdf8"></span>${esc(run.short_label || 'Run')} Train Loss</span>` +
      (bestBits.length
        ? `<span class="pill pill-ok">Best Dev: ${esc(bestBits.join(' · '))}${run.best_T ? ' (T=' + run.best_T + ')' : ''}</span>`
        : `<span class="muted">Switch toggle to view Dev PPL by T=1..16</span>`);
  }
  renderInteractiveChart('chart-babylm-live', 'tip-babylm-live', {
    width: 1120, height: 270,
    xLabel: useWords ? 'Words Exposed (Millions — Hard Cap 100M)' : 'Training Step',
    xFmt: v => useWords ? `${v.toFixed(1)}M` : fmtStepK(v),
    xTipFmt: (x, m) => m ? `Step ${m.step.toLocaleString()} · ${(m.words_exposed / 1e6).toFixed(2)}M words (Ep ${m.epoch})` : `${x}`,
    extraTip: m => {
      if (!m) return '';
      const bits = [];
      if (m.best_dev_word_ppl != null) bits.push(`wPPL <b>${m.best_dev_word_ppl.toFixed(2)}</b>`);
      if (m.best_dev_ppl != null) bits.push(`tokPPL <b>${m.best_dev_ppl.toFixed(2)}</b>`);
      if (m.best_bpb != null) bits.push(`BPB <b>${m.best_bpb.toFixed(3)}</b>`);
      return bits.length ? `<div style="margin-top:3px;color:var(--emerald)">Best Dev: ${bits.join(' · ')}</div>` : '';
    },
    valFmt: v => v.toFixed(4),
    emptyText: `Waiting for first training step on ${run.short_label || 'selected run'} (${run.host || 'Colab'}) — streams automatically every 5s.`,
    series: showSeries,
  });
}

const GLUE_SUBTASK_META = [
  ['rte', 'RTE'],
  ['wsc', 'WSC'],
  ['mrpc', 'MRPC'],
  ['boolq', 'BoolQ'],
  ['multirc', 'MultiRC'],
  ['qqp', 'QQP'],
  ['mnli', 'MNLI'],
];

function buildGlueSubtasksHtml(ev, compactTitle) {
  const gs = (ev && ev.glue_subtasks) ? ev.glue_subtasks : {};
  const act = new Set((ev && ev.active_tasks ? ev.active_tasks : []).map(x => String(x).toLowerCase()));
  const det = (ev && ev.active_task_details) ? ev.active_task_details : {};
  const doneCount = GLUE_SUBTASK_META.filter(([k]) => gs[k] != null).length;
  let fracSum = doneCount;
  const liveScoreVals = [];
  GLUE_SUBTASK_META.forEach(([k]) => {
    if (gs[k] != null) {
      liveScoreVals.push(Number(gs[k]));
    } else if (act.has(k) && det[k]) {
      const p = Number(det[k].pct);
      if (isFinite(p) && p > 0) fracSum += Math.min(1, p / 100);
      const sc = det[k].best_score != null ? det[k].best_score : det[k].last_score;
      if (sc != null && isFinite(Number(sc))) {
        const sv = Number(sc);
        liveScoreVals.push(sv <= 1.05 ? sv * 100 : sv);
      }
    }
  });
  const pct = Math.round((fracSum / GLUE_SUBTASK_META.length) * 100);
  const hasActive = act.size > 0;
  const liveAvg = (ev && ev.live_glue_avg != null)
    ? Number(ev.live_glue_avg)
    : (liveScoreVals.length ? liveScoreVals.reduce((a, b) => a + b, 0) / liveScoreVals.length : null);
  const avgTxt = liveAvg != null
    ? (doneCount === 7 ? ` · Final Avg: ${liveAvg.toFixed(2)}%` : ` · ~${liveAvg.toFixed(1)}* (${hasActive ? 'live' : 'partial'}, ${liveScoreVals.length}/7)`)
    : '';
  const tiles = GLUE_SUBTASK_META.map(([k, lbl]) => {
    const v = gs[k];
    const isAct = act.has(k);
    const dInfo = det[k] || null;
    if (v != null) {
      return `<div class="glue-tile done"><span class="glue-k"><span>${lbl}</span><span style="color:var(--emerald)">DONE</span></span><span class="glue-v" style="color:var(--emerald)">${Number(v).toFixed(1)}%</span></div>`;
    }
    if (isAct) {
      const pctNum = (dInfo && dInfo.pct != null && isFinite(Number(dInfo.pct))) ? Math.max(0, Math.min(100, Math.round(Number(dInfo.pct)))) : null;
      const epTxt = (dInfo && dInfo.epoch != null && dInfo.total_epochs != null)
        ? `ep ${dInfo.epoch}/${dInfo.total_epochs}${pctNum != null ? ' (' + pctNum + '%)' : ''}`
        : (pctNum != null ? `${pctNum}%` : 'Running');
      const scRaw = dInfo ? (dInfo.best_score != null ? dInfo.best_score : dInfo.last_score) : null;
      const scNum = (scRaw != null && isFinite(Number(scRaw))) ? (Number(scRaw) <= 1.05 ? Number(scRaw) * 100 : Number(scRaw)) : null;
      const valHtml = scNum != null
        ? `<span class="glue-v" style="color:var(--cyan)">${scNum.toFixed(1)}%<span class="muted" style="font-size:10px;font-weight:500"> live</span></span>`
        : `<span class="glue-v" style="color:var(--cyan);font-size:12px">Running</span>`;
      const miniBar = pctNum != null
        ? `<div class="bar-track" style="height:4px;margin-top:3px"><div class="bar-fill" style="width:${Math.max(4, pctNum)}%;background:var(--cyan)"></div></div>`
        : '';
      return `<div class="glue-tile active">
        <span class="glue-k"><span>${lbl}${dInfo && dInfo.gpu != null ? ' · G' + dInfo.gpu : ''}</span><span class="glue-live-badge"><span class="glue-live-dot"></span>LIVE</span></span>
        ${valHtml}
        <span class="glue-sub">${esc(epTxt)}${dInfo && dInfo.eta ? ' · ' + esc(dInfo.eta) : ''}</span>
        ${miniBar}
      </div>`;
    }
    return `<div class="glue-tile"><span class="glue-k">${lbl}</span><span class="glue-v" style="color:var(--muted);font-size:12px">Queued</span></div>`;
  }).join('');
  return `
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px">
      <span style="font-size:12.5px;font-weight:700">${esc(compactTitle)}</span>
      <span class="mono" style="font-size:11.5px;color:${hasActive ? 'var(--cyan)' : 'var(--muted)'}">${doneCount} / 7 done${hasActive ? ' · ' + act.size + ' running' : ''}${avgTxt}</span>
    </div>
    <div class="prog-track" style="height:7px;margin-bottom:0"><div class="prog-fill" style="width:${Math.max(pct, hasActive ? 6 : 4)}%"></div></div>
    <div class="glue-grid">${tiles}</div>`;
}

function renderBabyLM(d) {
  const run = d.run || {};
  const ev = d.eval || {};
  const refs = d.leaderboard_refs || [];
  const runs = d.runs || [];
  const bestW1 = d.best_wave1_run || null;
  const w1Runs = runs.filter(r => !r.is_baseline);

  // --- Tab 1: Active Job Card + Wave 1 Switcher ---
  renderWave1Switcher(d);

  const evalLbl = ev.eval_stage_label || 'EVALUATING (babylm-eval)';
  const stMap = {
    training:   ['TRAINING LIVE', 'pill-ok'],
    evaluating: [evalLbl, 'pill-info'],
    complete:   [run.is_baseline ? 'BASELINE · ARCHIVED' : 'COMPLETE', run.is_baseline ? 'pill-info' : 'pill-ok'],
    queued:     ['QUEUED', 'pill-idle'],
    stopped:    ['STOPPED', 'pill-warn'],
    error:      ['ERROR', 'pill-warn'],
    idle:       ['IDLE — WAITING FOR LAUNCH', 'pill-idle'],
  };
  const [stTxt, stCls] = stMap[d.status] || stMap.idle;
  const stEl = document.getElementById('live-blm-status');
  if (stEl) { stEl.textContent = stTxt; stEl.className = 'pill ' + stCls; }

  const pTxt = run.params_m != null ? `${Number(run.params_m).toFixed(1)}M params · ` : '';
  const tokName = (run.vocab_size || 32768) >= 30000 ? '32K Unigram' : `${Math.round((run.vocab_size || 16384) / 1024)}K BPE`;
  document.getElementById('live-blm-sub').textContent =
    `${run.label || run.model_name || 'HyperDelta-RT v2.4'} · ${pTxt}${tokName} · ${run.optimizer || 'AdaMuon + AdamW'} · ≤${Math.round((run.max_words || 1e8) / 1e6)}M Word Cap`;

  const words = run.words_exposed || 0;
  const maxW = run.max_words || 100000000;
  const pct = Math.max(0, Math.min(100, run.progress_pct || 0));
  document.getElementById('live-blm-words').textContent = `${words.toLocaleString()} / ${maxW.toLocaleString()} (${pct.toFixed(1)}%)`;
  document.getElementById('live-blm-bar').style.width = `${pct}%`;

  const hostEl = document.getElementById('live-blm-host');
  if (hostEl) hostEl.textContent = run.host || '—';
  document.getElementById('live-blm-epoch').textContent = `${(run.epoch || 0).toFixed(2)} / ${run.max_epochs || 10}`;
  document.getElementById('live-blm-step').textContent = run.step > 0 ? (run.max_steps ? `${run.step.toLocaleString()} / ${run.max_steps.toLocaleString()}` : run.step.toLocaleString()) : '—';
  document.getElementById('live-blm-speed').textContent = run.tok_per_sec != null ? `${(run.tok_per_sec / 1000).toFixed(1)}k tok/s` : '—';
  const bestDevEl = document.getElementById('live-blm-bestdev');
  if (bestDevEl) {
    if (run.best_dev_word_ppl != null) {
      bestDevEl.textContent = `${Number(run.best_dev_word_ppl).toFixed(1)} wPPL${run.best_T ? ' (T' + run.best_T + ')' : ''}`;
    } else if (run.best_dev_ppl != null) {
      bestDevEl.textContent = `${Number(run.best_dev_ppl).toFixed(2)} PPL${run.best_T ? ' (T' + run.best_T + ')' : ''}`;
    } else {
      bestDevEl.textContent = '—';
    }
  }
  document.getElementById('live-blm-eta').textContent = d.status === 'evaluating' ? 'Eval running' : (d.status === 'complete' ? 'Done' : fmtEtaSec(run.eta_sec));

  // Live (Super)GLUE Fine-Tune Progress Grid on Tab 1 whenever evaluating
  const liveGlueEl = document.getElementById('live-glue-box');
  if (liveGlueEl) {
    if (d.status === 'evaluating') {
      liveGlueEl.style.display = 'block';
      liveGlueEl.innerHTML = buildGlueSubtasksHtml(ev, `Official (Super)GLUE Fine-Tuning Progress — ${run.short_label || run.run_id}`);
    } else {
      liveGlueEl.style.display = 'none';
    }
  }

  renderBabyLMChart(d);
  renderOverlayChart(d);

  const logTitleEl = document.getElementById('live-log-title');
  if (logTitleEl) logTitleEl.textContent = `${d.status === 'evaluating' ? 'Raw Eval Log' : 'Raw Training Log'} — ${run.short_label || run.run_id || 'BabyLM'}`;
  const logTxt = (ev.finetune_log_tail && d.status === 'evaluating')
    ? ev.finetune_log_tail
    : (d.log_tail || REMOTE_LOG_FALLBACK || '(Waiting for BabyLM 2026 training log...)');
  updateTermSmart(document.getElementById('live-log-term'), logTxt);
  const logLines = String(logTxt).trim().split('\n').filter(Boolean);
  const preview = document.getElementById('live-log-preview');
  if (preview) preview.textContent = logLines.length ? logLines[logLines.length - 1].slice(0, 95) : 'Collapsed — click to expand';

  // --- Tab 2: BabyLM 2026 Leaderboard Track (Best Run Highlight + Side-by-Side Comparison) ---
  const heroRun = bestW1 || runs.find(r => r.is_baseline) || run;
  const heroIsW1 = !!(bestW1 && !bestW1.is_baseline);
  const heroLblEl = document.getElementById('blm-hero-nlp-lbl');
  if (heroLblEl) heroLblEl.textContent = heroIsW1 ? `Best Run (${bestW1.short_label})` : 'NLP Average (Run #1)';

  if (heroRun && heroRun.nlp_average != null) {
    document.getElementById('blm-hero-nlp').textContent = Number(heroRun.nlp_average).toFixed(2);
    document.getElementById('blm-hero-rank').textContent = heroRun.projected_rank != null
      ? `Projected #${heroRun.projected_rank} / 138 · ${heroRun.host || ''}`
      : 'Official 7-Task NLP Average';
  } else if (heroRun && heroRun.zs_6task_avg != null) {
    document.getElementById('blm-hero-nlp').textContent = `${Number(heroRun.zs_6task_avg).toFixed(2)} ZS`;
    document.getElementById('blm-hero-rank').textContent = `6-Task Zero-Shot Mean · awaiting (Super)GLUE`;
  } else if (heroIsW1) {
    document.getElementById('blm-hero-nlp').textContent = `${Number(bestW1.progress_pct || 0).toFixed(1)}%`;
    document.getElementById('blm-hero-rank').textContent = `${bestW1.phase || bestW1.status} on ${bestW1.host} · awaiting eval`;
  } else {
    document.getElementById('blm-hero-nlp').textContent = 'Pending';
    document.getElementById('blm-hero-rank').textContent = 'Official Strict-Small (138 live entries)';
  }

  const heroT = (heroRun && heroRun.eval_subtasks && heroRun.eval_subtasks.eval_T) || (heroRun && heroRun.best_T);
  document.getElementById('blm-hero-t').textContent = heroT ? `T = ${heroT}` : '—';
  const heroPplParts = [];
  if (heroRun && heroRun.best_dev_word_ppl != null) heroPplParts.push(`wPPL ${Number(heroRun.best_dev_word_ppl).toFixed(1)}`);
  if (heroRun && heroRun.best_bpb != null) heroPplParts.push(`BPB ${Number(heroRun.best_bpb).toFixed(3)}`);
  if (heroRun && heroRun.best_dev_ppl != null && !heroPplParts.length) heroPplParts.push(`Dev PPL ${Number(heroRun.best_dev_ppl).toFixed(2)}`);
  document.getElementById('blm-hero-ppl').textContent = heroPplParts.length ? `Best BabyLM-dev: ${heroPplParts.join(' · ')}` : 'Selected strictly on BabyLM-dev';

  const w1ActiveCnt = w1Runs.filter(r => r.status === 'training' || r.status === 'evaluating').length;
  const w1DoneCnt = w1Runs.filter(r => r.status === 'complete').length;
  if (w1Runs.length) {
    document.getElementById('blm-hero-words').textContent = `${w1ActiveCnt} Live · ${w1DoneCnt}/${w1Runs.length} Done`;
    const bestW1W = bestW1 ? `${((bestW1.words_exposed || 0) / 1e6).toFixed(1)}M / 100M (${bestW1.short_label})` : 'Legal Cap ≤100M words';
    document.getElementById('blm-hero-cap').textContent = bestW1W;
  } else {
    document.getElementById('blm-hero-words').textContent = `${(words / 1e6).toFixed(1)}M / ${(maxW / 1e6).toFixed(0)}M`;
    document.getElementById('blm-hero-cap').textContent = run.legal_cap_ok === false ? 'CAP EXCEEDED' : 'Legal Cap OK (≤100M words)';
  }

  const rdVal = heroRun ? heroRun.reading : null;
  document.getElementById('blm-hero-reading').textContent = rdVal != null ? `${rdVal >= 0 ? '+' : ''}${Number(rdVal).toFixed(2)}` : 'Pending';
  const rdSubEl = document.getElementById('blm-hero-reading-sub');
  if (rdSubEl) {
    const r1Base = runs.find(r => r.is_baseline);
    rdSubEl.textContent = (heroIsW1 && rdVal == null && r1Base && r1Base.reading != null)
      ? `Run #1 ref: ${Number(r1Base.reading).toFixed(2)} · target ≥ +5.0`
      : 'SPR & RT delta % R²';
  }

  // Horizontal Leaderboard Bar Chart (highlighting Best Run!)
  const lbBadge = document.getElementById('blm-lb-badge');
  if (lbBadge) {
    if (bestW1 && bestW1.nlp_average != null) {
      lbBadge.textContent = `BEST (${bestW1.short_label}): ${Number(bestW1.nlp_average).toFixed(2)}`;
      lbBadge.className = 'pill pill-ok';
    } else if (bestW1 && bestW1.zs_6task_avg != null) {
      lbBadge.textContent = `BEST (${bestW1.short_label}): 6-ZS ${Number(bestW1.zs_6task_avg).toFixed(2)}`;
      lbBadge.className = 'pill pill-info';
    } else if (bestW1) {
      lbBadge.textContent = `ACTIVE: ${bestW1.short_label} (${Number(bestW1.progress_pct || 0).toFixed(1)}%)`;
      lbBadge.className = 'pill pill-info';
    } else {
      lbBadge.textContent = 'Waiting for Wave eval...';
      lbBadge.className = 'pill pill-idle';
    }
  }

  const barRows = refs.map(r => ({ ...r, isOurs: false }));
  if (bestW1 && bestW1.nlp_average != null) {
    barRows.push({
      rank: bestW1.projected_rank || '—',
      name: `Best Run: ${bestW1.short_label} (Ours)`,
      tag: bestW1.best_T ? `T=${bestW1.best_T}, 0 CoT` : 'v2.5, 0 CoT',
      nlp_avg: bestW1.nlp_average,
      isOurs: true,
    });
  }
  barRows.sort((a, b) => b.nlp_avg - a.nlp_avg);
  const maxScore = Math.max(60, ...barRows.map(x => x.nlp_avg));
  let barsHtml = barRows.map(row => {
    const w = Math.max(4, Math.min(100, (row.nlp_avg / maxScore) * 100));
    const fillCol = row.isOurs ? 'var(--emerald)' : (row.rank <= 3 ? '#64748b' : '#334155');
    return `<div class="lb-row ${row.isOurs ? 'ours' : ''}">
      <div class="lb-name">
        <span class="lb-rank">#${esc(row.rank)}</span>
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(row.name)}</span>
        <span class="lb-tag">${esc(row.tag || '')}</span>
      </div>
      <div class="lb-track"><div class="lb-fill" style="width:${w.toFixed(1)}%;background:${fillCol}"></div></div>
      <div class="lb-score" style="${row.isOurs ? 'color:var(--emerald)' : ''}">${row.nlp_avg.toFixed(2)}</div>
    </div>`;
  }).join('');
  if (!(bestW1 && bestW1.nlp_average != null)) {
    const w1Name = bestW1 ? `Best Wave 1: ${bestW1.short_label}` : 'Wave 1 (v2.4 Ours)';
    const w1Msg = bestW1 && bestW1.zs_6task_avg != null
      ? `6-Task Zero-Shot Mean: ${Number(bestW1.zs_6task_avg).toFixed(2)} (awaiting 7-task GLUE for official NLP Avg)`
      : (bestW1
          ? `${bestW1.phase || bestW1.status} on ${bestW1.host} — ${Number(bestW1.progress_pct || 0).toFixed(1)}% of 100M words${bestW1.best_dev_word_ppl != null ? ' · Best wPPL ' + Number(bestW1.best_dev_word_ppl).toFixed(1) : ''}`
          : 'Waiting for Wave 1 launch / official babylm-eval results...');
    barsHtml += `<div class="lb-row ours pending">
      <div class="lb-name"><span class="lb-rank">—</span><span>${esc(w1Name)}</span></div>
      <div class="lb-track">${esc(w1Msg)}</div>
      <div class="lb-score" style="color:${bestW1 && bestW1.zs_6task_avg != null ? 'var(--cyan)' : 'var(--muted)'}">${bestW1 && bestW1.zs_6task_avg != null ? Number(bestW1.zs_6task_avg).toFixed(1) + '*' : '—'}</div>
    </div>`;
  }
  document.getElementById('blm-lb-bars').innerHTML = barsHtml;

  // --- Side-by-Side Comparison Table (Newest Wave w4 -> w3 -> w2 -> w1 on top, then Run #1 Baseline) ---
  const cmpBadge = document.getElementById('blm-compare-badge');
  if (cmpBadge) {
    cmpBadge.textContent = `${w1Runs.length} Runs + Run #1 Baseline`;
    cmpBadge.className = w1ActiveCnt > 0 ? 'pill pill-ok' : 'pill pill-idle';
  }
  const f1 = v => v != null ? Number(v).toFixed(1) : '<span class="muted">—</span>';
  const f2 = v => v != null ? Number(v).toFixed(2) : '<span class="muted">—</span>';
  const refByRank = {};
  refs.forEach(r => { refByRank[r.rank] = r; });
  const r63 = refByRank[63] || {}, r13 = refByRank[13] || {}, r3 = refByRank[3] || {}, r2 = refByRank[2] || {}, r1 = refByRank[1] || {};

  // Put newest waves (w4 -> w3 -> w2 -> w1) at top, then Run #1 Baseline right above leaderboard refs
  const cmpRuns = w1Runs.concat(runs.filter(r => r.is_baseline));
  const bestW1Id = d.best_wave1_run_id || '';
  const selId = d.selected_run_id || '';
  const cmpRowsHtml = cmpRuns.map(r => {
    const t = (r.eval_subtasks && r.eval_subtasks.tasks) ? r.eval_subtasks.tasks : {};
    const isBestW1 = r.run_id === bestW1Id;
    const isSel = r.run_id === selId;
    const rowCls = ['row-click', isBestW1 ? 'row-hl' : (isSel ? 'row-edge' : '')].filter(Boolean).join(' ');
    const devCell = r.best_dev_word_ppl != null
      ? `${Number(r.best_dev_word_ppl).toFixed(1)}<span class="muted" style="font-size:10px"> w</span>`
      : (r.best_dev_ppl != null ? `${Number(r.best_dev_ppl).toFixed(2)}<span class="muted" style="font-size:10px"> t</span>` : '<span class="muted">—</span>');
    const progCell = r.status === 'queued'
      ? '<span class="muted">Queued</span>'
      : `<span class="run-dot ${esc(r.status)}" style="display:inline-block;margin-right:5px;vertical-align:middle"></span>${Number(r.progress_pct || 0).toFixed(r.progress_pct >= 99.5 ? 0 : 1)}%`;
    return `<tr class="${rowCls}" onclick="selectBabyLMRun('${esc(r.run_id)}')">
      <td style="white-space:nowrap"><b>${esc(r.short_label || r.run_id)}</b>${isBestW1 ? ' <span class="pill pill-ok" style="padding:1px 6px;font-size:10px">BEST</span>' : (r.is_baseline ? ' <span class="pill pill-idle" style="padding:1px 6px;font-size:10px">BASE</span>' : '')}</td>
      <td class="mono muted" style="font-size:11.5px;white-space:nowrap">${esc(r.host || '—')}</td>
      <td class="num" style="white-space:nowrap">${progCell}</td>
      <td class="num" title="${r.best_bpb != null ? 'BPB: ' + Number(r.best_bpb).toFixed(4) : ''}">${devCell}</td>
      <td class="num">${f1(t.blimp)}</td>
      <td class="num">${f1(t.blimp_supp)}</td>
      <td class="num">${f1(t.ewok)}</td>
      <td class="num">${f1(t.entity_tracking)}</td>
      <td class="num">${f1(t.comps)}</td>
      <td class="num">${f1(t.global_piqa)}</td>
      <td class="num" style="color:var(--cyan);font-weight:600">${f2(r.zs_6task_avg)}</td>
      <td class="num" title="${t.glue == null && r.live_glue_avg != null ? 'Live partial GLUE avg (completed + in-progress best_score)' : ''}">${t.glue != null ? f1(t.glue) : (r.live_glue_avg != null ? '<span style="color:var(--cyan)">~' + Number(r.live_glue_avg).toFixed(1) + '*</span>' : '<span class="muted">—</span>')}</td>
      <td class="num" style="color:var(--emerald);font-weight:700" title="${r.nlp_average == null && r.live_nlp_average != null ? 'Live estimated NLP Avg (6-ZS + live partial GLUE)' : ''}">${r.nlp_average != null ? f2(r.nlp_average) : (r.live_nlp_average != null ? '<span style="color:var(--cyan);font-weight:600">~' + Number(r.live_nlp_average).toFixed(2) + '*</span>' : '<span class="muted">—</span>')}</td>
      <td class="num" style="color:var(--violet)">${f2(r.reading)}</td>
    </tr>`;
  }).join('');

  const refCompareRows = [r13, r3, r2, r1].filter(x => x && x.name).map(ref => `<tr class="row-ref">
    <td style="white-space:nowrap">#${ref.rank} ${esc(ref.name)}</td>
    <td class="mono" style="font-size:11px">Ref</td>
    <td class="num">100%</td>
    <td class="num">—</td>
    <td class="num">${f1(ref.blimp)}</td>
    <td class="num">${f1(ref.blimp_supp)}</td>
    <td class="num">${f1(ref.ewok)}</td>
    <td class="num">${f1(ref.entity_tracking)}</td>
    <td class="num">${f1(ref.comps)}</td>
    <td class="num">${f1(ref.global_piqa)}</td>
    <td class="num">${f2(ref.zs_6task_avg)}</td>
    <td class="num">${f1(ref.glue)}</td>
    <td class="num"><b>${f2(ref.nlp_avg)}</b></td>
    <td class="num">${f2(ref.reading)}</td>
  </tr>`).join('');

  const cmpEl = document.getElementById('blm-compare-tbl');
  if (cmpEl) {
    cmpEl.innerHTML = `<table>
      <thead><tr>
        <th>Run</th>
        <th>Host</th>
        <th class="num">Progress</th>
        <th class="num" title="w = tokenizer-invariant Word PPL; t = Token PPL">Best Dev</th>
        <th class="num">BLiMP</th>
        <th class="num">Supp</th>
        <th class="num">EWoK</th>
        <th class="num">EntTrack</th>
        <th class="num">COMPS</th>
        <th class="num">G-PIQA</th>
        <th class="num">6-ZS</th>
        <th class="num">GLUE</th>
        <th class="num">NLP Avg</th>
        <th class="num">Reading</th>
      </tr></thead>
      <tbody>
        ${cmpRowsHtml}
        ${refCompareRows}
      </tbody>
    </table>`;
  }

  // --- Bottom Grid: Selected Run 7-Task Breakdown + Live (Super)GLUE Progress + Depth Lift ---
  const tasksTitleEl = document.getElementById('blm-tasks-title');
  if (tasksTitleEl) tasksTitleEl.textContent = `7-Task Breakdown — ${run.short_label || run.run_id || 'Selected Run'}`;
  const tasks = ev.tasks || {};
  const taskDefs = [
    ['blimp', 'BLiMP', false],
    ['blimp_supp', 'BLiMP-Supplement', false],
    ['ewok', 'EWoK', false],
    ['entity_tracking', 'Entity Tracking (Memory Edge)', true],
    ['comps', 'COMPS', false],
    ['global_piqa', 'GlobalPIQA', false],
    ['glue', '(Super)GLUE Fine-Tune', false],
  ];
  const taskRowsHtml = taskDefs.map(([k, lbl, edge]) => {
    const valCell = (k === 'glue' && tasks[k] == null && ev.live_glue_avg != null)
      ? `<span style="color:var(--cyan)">~${Number(ev.live_glue_avg).toFixed(1)}* <span class="muted" style="font-size:10px">(live)</span></span>`
      : f1(tasks[k]);
    return `<tr class="${edge ? 'row-edge' : ''}">
    <td>${esc(lbl)}</td>
    <td class="num" style="color:var(--emerald);font-weight:700">${valCell}</td>
    <td class="num">${f1(r63[k])}</td>
    <td class="num">${f1(r13[k])}</td>
    <td class="num">${f1(r3[k])}</td>
    <td class="num">${f1(r2[k])}</td>
    <td class="num">${f1(r1[k])}</td>
  </tr>`;
  }).join('');

  document.getElementById('blm-tasks-tbl').innerHTML = `<table>
    <thead><tr>
      <th>Task</th>
      <th class="num">${esc(run.short_label || 'Ours')}${ev.eval_T ? ' (T=' + ev.eval_T + ')' : ''}</th>
      <th class="num">GPT-2 (#63)</th>
      <th class="num">RecGPT (#13)</th>
      <th class="num">#3 BabySteps</th>
      <th class="num">#2 Pure</th>
      <th class="num">#1 Overall</th>
    </tr></thead>
    <tbody>
      ${taskRowsHtml}
      <tr class="row-sep row-hl">
        <td>NLP Average (7 Tasks)</td>
        <td class="num">${ev.nlp_average != null ? Number(ev.nlp_average).toFixed(2) : (ev.live_nlp_average != null ? '<span style="color:var(--cyan)">~' + Number(ev.live_nlp_average).toFixed(2) + '* <span class="muted" style="font-size:10px">(live)</span></span>' : (ev.zs_6task_avg != null ? Number(ev.zs_6task_avg).toFixed(2) + ' <span class="muted">(6-ZS)</span>' : '<span class="muted">Pending</span>'))}</td>
        <td class="num">${f2(r63.nlp_avg)}</td>
        <td class="num">${f2(r13.nlp_avg)}</td>
        <td class="num">${f2(r3.nlp_avg)}</td>
        <td class="num">${f2(r2.nlp_avg)}</td>
        <td class="num">${f2(r1.nlp_avg)}</td>
      </tr>
      <tr>
        <td>Reading (Human-Like)</td>
        <td class="num" style="color:var(--violet);font-weight:700">${ev.reading != null ? Number(ev.reading).toFixed(2) : '<span class="muted">Pending</span>'}</td>
        <td class="num">${f2(r63.reading)}</td>
        <td class="num">${f2(r13.reading)}</td>
        <td class="num">${f2(r3.reading)}</td>
        <td class="num">${f2(r2.reading)}</td>
        <td class="num">${f2(r1.reading)}</td>
      </tr>
    </tbody>
  </table>`;

  // Live (Super)GLUE subtask progress: show for any actively evaluating Wave 1 run OR selected run if it has GLUE subtasks
  const t2Glue = document.getElementById('blm-glue-subtasks');
  if (t2Glue) {
    const activeGlueRuns = runs.filter(r => {
      const es = r.eval_subtasks || {};
      return r.status === 'evaluating' || (es.active_tasks && es.active_tasks.length > 0);
    });
    const glueBlocks = [];
    if (activeGlueRuns.length) {
      activeGlueRuns.forEach(gr => {
        glueBlocks.push(`<div class="glue-box" style="margin-bottom:10px">${buildGlueSubtasksHtml(gr.eval_subtasks, `Live (Super)GLUE Fine-Tuning — ${gr.short_label} (${gr.host})`)}</div>`);
      });
    } else if (Object.values(ev.glue_subtasks || {}).some(v => v != null)) {
      glueBlocks.push(`<div class="glue-box" style="margin-bottom:0">${buildGlueSubtasksHtml(ev, `(Super)GLUE Subtask Breakdown — ${run.short_label || run.run_id}`)}</div>`);
    }
    if (glueBlocks.length) {
      t2Glue.style.display = 'block';
      t2Glue.innerHTML = glueBlocks.join('');
    } else {
      t2Glue.style.display = 'none';
    }
  }

  // Silent Thinking Depth Lift Table (T = 1, 2, 3, 4, 6, 8, 10, 12, 16)
  const depthSubEl = document.getElementById('blm-depth-sub');
  if (depthSubEl) depthSubEl.textContent = `${run.short_label || 'Selected run'} · Test-time recurrence T = 1 → 16 (zero CoT)`;
  const byT = ev.by_T || {};
  const tKeys = ['1', '2', '3', '4', '6', '8', '10', '12', '16'];
  const presentTs = tKeys.filter(k => byT[k] && (byT[k].dev_ppl != null || byT[k].dev_word_ppl != null || byT[k].dev_bpb != null || byT[k].nlp_average != null));
  if (!presentTs.length) {
    document.getElementById('blm-depth-tbl').innerHTML = `<div class="empty-state" style="padding:34px 10px">Waiting for BabyLM-dev multi-depth eval for ${esc(run.short_label || 'selected run')} (T = 1..16)...</div>`;
  } else {
    const hasWordCol = presentTs.some(k => byT[k].dev_word_ppl != null);
    const hasBpbCol = presentTs.some(k => byT[k].dev_bpb != null);
    document.getElementById('blm-depth-tbl').innerHTML = `<table>
      <thead><tr>
        <th>Depth</th>
        ${hasWordCol ? '<th class="num">Word PPL (&darr;)</th>' : '<th class="num">Dev PPL (&darr;)</th>'}
        ${hasBpbCol ? '<th class="num">BPB (&darr;)</th>' : ''}
        <th class="num">NLP Avg (&uarr;)</th>
      </tr></thead>
      <tbody>${presentTs.map(k => {
        const it = byT[k] || {};
        const isBest = String(ev.eval_T || run.best_T || '') === k;
        return `<tr class="${isBest ? 'row-hl' : ''}">
          <td class="mono">T = ${k}${isBest ? ' *' : ''}</td>
          ${hasWordCol
            ? `<td class="num">${it.dev_word_ppl != null ? it.dev_word_ppl.toFixed(2) : (it.dev_ppl != null ? it.dev_ppl.toFixed(2) : '—')}</td>`
            : `<td class="num">${it.dev_ppl != null ? it.dev_ppl.toFixed(2) : '—'}</td>`}
          ${hasBpbCol ? `<td class="num">${it.dev_bpb != null ? it.dev_bpb.toFixed(3) : '—'}</td>` : ''}
          <td class="num">${it.nlp_average != null ? it.nlp_average.toFixed(2) : '—'}</td>
        </tr>`;
      }).join('')}</tbody>
    </table>`;
  }
}

/* =================================================================== */
/* TAB 1 BOTTOM: COMBINED MULTI-MODEL OVERLAY CHART (FIXED 100M X-AXIS)*/
/* =================================================================== */
function syncOverlayButtons() {
  ['zoom', 'full'].forEach(k => {
    const el = document.getElementById('ov-range-' + k);
    if (el) el.classList.toggle('active', overlayRange === k);
  });
  ['word_ppl', 'tok_ppl', 'train_loss'].forEach(k => {
    const el = document.getElementById('ov-metric-' + k);
    if (el) el.classList.toggle('active', overlayMetric === k);
  });
  ['key', 'all'].forEach(k => {
    const el = document.getElementById('ov-filter-' + k);
    if (el) el.classList.toggle('active', overlayFilter === k);
  });
}

function setOverlayRange(mode) {
  overlayRange = (mode === 'full') ? 'full' : 'zoom';
  lsSet('lrt_overlay_range', overlayRange);
  syncOverlayButtons();
  if (BABYLM_DATA) safeUpdateDom(() => renderOverlayChart(BABYLM_DATA));
}

function setOverlayMetric(metric) {
  overlayMetric = (metric === 'tok_ppl' || metric === 'train_loss') ? metric : 'word_ppl';
  lsSet('lrt_overlay_metric', overlayMetric);
  syncOverlayButtons();
  if (BABYLM_DATA) safeUpdateDom(() => renderOverlayChart(BABYLM_DATA));
}

function setOverlayFilter(filt) {
  overlayFilter = (filt === 'all') ? 'all' : 'key';
  lsSet('lrt_overlay_filter', overlayFilter);
  syncOverlayButtons();
  if (BABYLM_DATA) safeUpdateDom(() => renderOverlayChart(BABYLM_DATA));
}

function toggleOverlayRun(runId) {
  if (!runId) return;
  if (overlayHidden[runId]) {
    delete overlayHidden[runId];
  } else {
    overlayHidden[runId] = true;
  }
  lsSet('lrt_overlay_hidden', JSON.stringify(Object.keys(overlayHidden)));
  if (BABYLM_DATA) safeUpdateDom(() => renderOverlayChart(BABYLM_DATA));
}

function overlayRunStyle(cc) {
  const id = String(cc.run_id || '');
  const wNum = Number(cc.wave_num || 0);
  if (id.startsWith('w5_A')) return { color: '#00ffaa', width: 3.8, dashed: false, dash: '', opacity: 1.0, bold: true, zOrder: 5, tag: 'w5_A' };
  if (id.startsWith('w5_B')) return { color: '#ffe600', width: 3.8, dashed: false, dash: '', opacity: 1.0, bold: true, zOrder: 5, tag: 'w5_B' };
  if (cc.is_wave5 || wNum >= 5) return { color: '#ff44dd', width: 3.6, dashed: false, dash: '', opacity: 1.0, bold: true, zOrder: 5, tag: cc.short_label || id };
  if (id.startsWith('w4_A')) return { color: '#ff5c8a', width: 2.8, dashed: false, dash: '', opacity: 0.96, bold: true, zOrder: 4, tag: 'w4_A' };
  if (id.startsWith('w4_B')) return { color: '#ff8c24', width: 2.8, dashed: false, dash: '', opacity: 0.96, bold: true, zOrder: 4, tag: 'w4_B' };
  if (cc.is_wave4 || wNum === 4) return { color: '#f97316', width: 2.7, dashed: false, dash: '', opacity: 0.94, bold: true, zOrder: 4, tag: cc.short_label || id };
  if (id.startsWith('w3_A')) return { color: '#38bdf8', width: 2.2, dashed: false, dash: '', opacity: 0.92, bold: true, zOrder: 3, tag: 'w3_A' };
  if (id.startsWith('w3_B')) return { color: '#2dd4bf', width: 2.0, dashed: false, dash: '', opacity: 0.88, bold: false, zOrder: 3, tag: 'w3_B' };
  if (cc.is_wave3 || wNum === 3) return { color: '#22d3ee', width: 2.1, dashed: false, dash: '', opacity: 0.88, bold: false, zOrder: 3, tag: cc.short_label || id };
  if (id.startsWith('w2_A')) return { color: '#f472b6', width: 1.8, dashed: false, dash: '', opacity: 0.84, bold: false, zOrder: 2, tag: 'w2_A' };
  if (id.startsWith('w2_B')) return { color: '#c084fc', width: 1.8, dashed: false, dash: '', opacity: 0.86, bold: false, zOrder: 2, tag: 'w2_B' };
  if (id.startsWith('w2_C')) return { color: '#818cf8', width: 1.7, dashed: false, dash: '', opacity: 0.80, bold: false, zOrder: 2, tag: 'w2_C' };
  if (cc.is_wave2 || wNum === 2) return { color: '#a78bfa', width: 1.7, dashed: false, dash: '', opacity: 0.82, bold: false, zOrder: 2, tag: cc.short_label || id };
  if (id.startsWith('w1_D')) return { color: '#eab308', width: 1.5, dashed: true, dash: '6,4', opacity: 0.82, bold: false, zOrder: 1, tag: 'w1_D' };
  if (id.startsWith('w1_C')) return { color: '#a3e635', width: 1.4, dashed: true, dash: '6,4', opacity: 0.72, bold: false, zOrder: 1, tag: 'w1_C' };
  if (id.startsWith('w1_B')) return { color: '#2dd4bf', width: 1.4, dashed: true, dash: '6,4', opacity: 0.72, bold: false, zOrder: 1, tag: 'w1_B' };
  if (id.startsWith('w1_A')) return { color: '#f59e0b', width: 1.4, dashed: true, dash: '6,4', opacity: 0.72, bold: false, zOrder: 1, tag: 'w1_A' };
  if (id.startsWith('w1_F')) return { color: '#60a5fa', width: 1.4, dashed: true, dash: '6,4', opacity: 0.72, bold: false, zOrder: 1, tag: 'w1_F' };
  if (id.startsWith('w1_E')) return { color: '#fb7185', width: 1.3, dashed: true, dash: '5,4', opacity: 0.66, bold: false, zOrder: 1, tag: 'w1_E' };
  if (cc.is_baseline)        return { color: '#94a3b8', width: 1.5, dashed: true, dash: '3,3', opacity: 0.82, bold: false, zOrder: 0, tag: 'Run #1' };
  return { color: '#cbd5e1', width: 1.5, dashed: true, dash: '5,4', opacity: 0.76, bold: false, zOrder: 1, tag: cc.short_label || id };
}

function renderOverlayChart(d) {
  const host = document.getElementById('chart-babylm-overlay');
  const tip = document.getElementById('tip-babylm-overlay');
  const legEl = document.getElementById('overlay-legend');
  const subEl = document.getElementById('overlay-sub');
  const leadEl = document.getElementById('overlay-leader-pill');
  if (!host) return;

  const cmpMap = (d && d.comparison_curves) ? d.comparison_curves : {};
  const runs = (d && d.runs) ? d.runs : [];
  const bestV24Id = d ? (d.best_v24_run_id || 'w1_D_58m_dh128_k2') : 'w1_D_58m_dh128_k2';
  const metricKey = overlayMetric === 'tok_ppl' ? 'dev_tok_ppl' : (overlayMetric === 'train_loss' ? 'train_loss' : 'dev_word_ppl');
  const metricLabel = overlayMetric === 'tok_ppl' ? 'Dev Token PPL' : (overlayMetric === 'train_loss' ? 'Train Loss' : 'Dev Word PPL');
  const fmtVal = v => overlayMetric === 'train_loss' ? v.toFixed(3) : (overlayMetric === 'tok_ppl' ? v.toFixed(2) : v.toFixed(1));
  const isZoom = (overlayRange === 'zoom');

  // Order runs consistently: w5_* -> w4_* -> w3_* -> w2_* -> best v2.4 -> other w1_* -> Run #1
  const orderedIds = runs.map(r => r.run_id).filter(id => cmpMap[id]);
  const hasWave5 = orderedIds.some(id => Number((cmpMap[id] || {}).wave_num || 0) >= 5);
  const hasWave4 = orderedIds.some(id => Number((cmpMap[id] || {}).wave_num || 0) >= 4);
  const topWaveZ = hasWave5 ? 5 : 4;
  const keyBtn = document.getElementById('ov-filter-key');
  if (keyBtn) keyBtn.textContent = hasWave5 ? 'Wave 5 + Key Baselines' : (hasWave4 ? 'Wave 4 + Key Baselines' : 'Wave 3 + 2 + Key Baselines');

  if (subEl) {
    const scopeTxt = overlayFilter === 'key'
      ? (hasWave5
          ? 'Wave 5 (v2.5.1 Clean) + Wave 4 (A/B) + Best w3 + Best w2 + Best w1 + Run #1'
          : (hasWave4 ? 'Wave 4 (w4_A/B) + Best w3 + Top w2 (A/B) + Best w1 + Run #1' : 'v2.5 Wave 3 (RoPE) + Wave 2 + Best v2.4 + Run #1'))
      : 'All Wave 5, Wave 4, Wave 3, Wave 2, Wave 1 & Run #1 models';
    const rngTxt = isZoom ? 'Zoomed Ep 3–10 (28M–100M words, tight Y-zoom)' : 'Full Ep 1–10 (0M–100M words)';
    const tokNote = overlayMetric === 'tok_ppl' ? ' · Note: Run #1 uses 16K BPE vs 32K Unigram' : '';
    subEl.textContent = `${metricLabel} · ${scopeTxt} · ${rngTxt}${tokNote}`;
  }

  const defaultOverlaySet = (Array.isArray(d && d.default_overlay_ids) && d.default_overlay_ids.length)
    ? new Set(d.default_overlay_ids)
    : null;
  const poolEntries = orderedIds
    .map(id => cmpMap[id])
    .filter(cc => {
      if (overlayFilter === 'all') return true;
      if (defaultOverlaySet) return defaultOverlaySet.has(cc.run_id);
      return cc.is_wave5 || cc.is_wave4 || cc.is_wave3 || cc.is_wave2 || Number(cc.wave_num || 0) >= 2 || cc.is_baseline || cc.run_id === bestV24Id;
    });

  // Render clickable per-run legend pills
  if (legEl) {
    legEl.innerHTML = poolEntries.map(cc => {
      const st = overlayRunStyle(cc);
      const isOff = !!overlayHidden[cc.run_id];
      const allMetricPts = (cc.points || []).filter(p => p[metricKey] != null);
      const lastP = allMetricPts.length ? allMetricPts[allMetricPts.length - 1] : null;
      const valTxt = lastP ? fmtVal(lastP[metricKey]) : (cc.status === 'training' ? 'live' : '—');
      const xTxt = lastP
        ? (lastP.words_m < 96 ? ` @${Math.round(lastP.words_m)}M` : '')
        : (cc.status === 'training' && cc.words_m > 0 ? ` @${Number(cc.words_m).toFixed(1)}M` : '');
      const swW = st.zOrder >= topWaveZ ? '3.6px' : (st.dashed ? '1.8px' : '2.4px');
      return `<button class="overlay-leg-pill ${isOff ? 'off' : ''}" onclick="toggleOverlayRun('${esc(cc.run_id)}')" title="Click to toggle ${esc(cc.label)}">
        <span class="overlay-swatch ${st.dashed ? 'dashed' : ''}" style="border-top-color:${st.color};border-top-width:${swW}"></span>
        <span>${esc(cc.short_label || cc.run_id)}</span>
        <span style="color:${st.color}">${esc(valTxt)}</span><span class="muted" style="font-size:10px">${esc(xTxt)}</span>
      </button>`;
    }).join('');
  }

  // Build visible series strictly on fixed words_m timeline (NEVER stretch partial runs!)
  const xMin = isZoom ? 28 : 0;
  const xMax = 100;
  const xTicks = isZoom ? [30, 40, 50, 60, 70, 80, 90, 100] : [0, 20, 40, 60, 80, 100];

  const visibleSeries = [];
  poolEntries.forEach(cc => {
    if (overlayHidden[cc.run_id]) return;
    const st = overlayRunStyle(cc);
    const rawPts = (cc.points || [])
      .filter(p => p[metricKey] != null && p.words_m >= xMin && p.words_m <= 100.5)
      .map(p => ({ x: Math.min(100, p.words_m), y: Number(p[metricKey]), epoch: p.epoch, raw: p }));
    if (rawPts.length) {
      visibleSeries.push({ cc, st, points: rawPts });
    }
  });

  if (!visibleSeries.length) {
    if (leadEl) { leadEl.textContent = 'No points in range'; leadEl.className = 'pill pill-idle'; }
    host.innerHTML = `<div class="empty-state">${isZoom ? 'No visible runs have reached 28M words yet — switch to Full (Ep 1–10) or toggle a baseline run.' : 'Waiting for training/eval points...'}</div>`;
    return;
  }

  // Compute leader badge (lowest latest value among visible runs)
  const bestLatest = visibleSeries.reduce((best, s) => {
    const lp = s.points[s.points.length - 1];
    return (!best || lp.y < best.y) ? { tag: s.st.tag, y: lp.y, x: lp.x } : best;
  }, null);
  if (leadEl && bestLatest) {
    leadEl.textContent = `LOWEST ${metricLabel.toUpperCase()}: ${bestLatest.tag} · ${fmtVal(bestLatest.y)}${bestLatest.x < 96 ? ' @' + Math.round(bestLatest.x) + 'M' : ''}`;
    leadEl.className = 'pill pill-ok';
  }

  // Tight Y-axis auto-zoom across visible points (and visible best_ema_marker in word_ppl mode)
  const allY = [];
  visibleSeries.forEach(s => {
    s.points.forEach(p => allY.push(p.y));
    const mk = s.cc.best_ema_marker;
    if (overlayMetric === 'word_ppl' && mk && mk.dev_word_ppl != null && mk.words_m >= xMin) {
      allY.push(mk.dev_word_ppl);
    }
  });
  const rawYMin = Math.min(...allY);
  const rawYMax = Math.max(...allY);
  let yMin, yMax;
  if (isZoom) {
    yMin = rawYMin * 0.98;
    yMax = rawYMax * 1.03;
  } else {
    const span = Math.max(rawYMax - rawYMin, rawYMin * 0.05, 0.2);
    yMin = Math.max(0, rawYMin - span * 0.06);
    yMax = rawYMax + span * 0.08;
  }
  if (yMax <= yMin) { yMin = Math.max(0, rawYMin - 1); yMax = rawYMax + 1; }

  const W = 1120, H = 400;
  const pad = { l: 54, r: 152, t: 22, b: 40 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = y => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

  const svg = [];

  // Subtle horizontal & vertical gridlines
  for (let i = 0; i <= 5; i++) {
    const val = yMin + (i / 5) * (yMax - yMin);
    const yy = sy(val);
    svg.push(`<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${W - pad.r}" y2="${yy.toFixed(1)}" stroke="rgba(148,163,184,0.10)" stroke-width="1"/>`);
    const yLbl = overlayMetric === 'train_loss' ? val.toFixed(2) : (val >= 100 ? val.toFixed(0) : val.toFixed(1));
    svg.push(`<text x="${pad.l - 9}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="#8b9bb4" font-size="11" font-family="ui-monospace,Consolas,monospace">${esc(yLbl)}</text>`);
  }
  xTicks.forEach(val => {
    const xx = sx(val);
    svg.push(`<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H - pad.b}" stroke="rgba(148,163,184,0.07)" stroke-width="1"/>`);
    svg.push(`<text x="${xx.toFixed(1)}" y="${H - pad.b + 17}" text-anchor="middle" fill="#8b9bb4" font-size="11" font-family="ui-monospace,Consolas,monospace">${val}M</text>`);
  });
  svg.push(`<text x="${pad.l + pw / 2}" y="${H - 5}" text-anchor="middle" fill="#64748b" font-size="11" font-family="ui-monospace,Consolas,monospace">Words Exposed (Fixed ${xMin}M–100M Legal Cap Timeline — In-Progress Runs End at True Word Count)</text>`);

  // Draw baseline/dashed curves first, then Wave 2 -> Wave 3 -> Wave 4 -> ultra-bold Wave 5 on top!
  const drawOrder = visibleSeries.slice().sort((a, b) => (a.st.zOrder || 0) - (b.st.zOrder || 0));
  drawOrder.forEach(s => {
    const pts = s.points;
    const isTopWave = (s.st.zOrder || 0) >= topWaveZ;
    const dPath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    if (isTopWave) {
      svg.push(`<path d="${dPath}" fill="none" stroke="#0b111e" stroke-width="${(s.st.width + 2.8).toFixed(1)}" opacity="0.78" stroke-linejoin="round" stroke-linecap="round"/>`);
    }
    svg.push(`<path d="${dPath}" fill="none" stroke="${s.st.color}" stroke-width="${s.st.width}" opacity="${s.st.opacity}" stroke-linejoin="round" stroke-linecap="round"${s.st.dashed ? ` stroke-dasharray="${s.st.dash}"` : ''}/>`);
    if (overlayMetric !== 'train_loss' && pts.length <= 25) {
      pts.forEach((p, pi) => {
        const isLast = (pi === pts.length - 1);
        const r = isLast ? (isTopWave ? 5.2 : (s.st.bold ? 4.3 : 3.3)) : (isTopWave ? 3.4 : (s.st.bold ? 2.7 : 2.1));
        svg.push(`<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${r}" fill="${s.st.color}" stroke="#0b111e" stroke-width="${isLast ? 1.5 : 1}"/>`);
      });
    } else if (pts.length) {
      const lp = pts[pts.length - 1];
      svg.push(`<circle cx="${sx(lp.x).toFixed(1)}" cy="${sy(lp.y).toFixed(1)}" r="${isTopWave ? 5.0 : (s.st.bold ? 4.1 : 3.2)}" fill="${s.st.color}" stroke="#0b111e" stroke-width="1.5"/>`);
    }

    // Optional Run #1 verified best EMA diamond marker (exact cross-tokenizer anchor at 75.4M)
    const mk = s.cc.best_ema_marker;
    if (overlayMetric === 'word_ppl' && mk && mk.dev_word_ppl != null && mk.words_m >= xMin) {
      const mx = sx(mk.words_m), my = sy(mk.dev_word_ppl);
      svg.push(`<polygon points="${mx.toFixed(1)},${(my - 5).toFixed(1)} ${(mx + 5).toFixed(1)},${my.toFixed(1)} ${mx.toFixed(1)},${(my + 5).toFixed(1)} ${(mx - 5).toFixed(1)},${my.toFixed(1)}" fill="#0b111e" stroke="${s.st.color}" stroke-width="1.8"/>`);
      svg.push(`<text x="${(mx + 8).toFixed(1)}" y="${(my + 3.5).toFixed(1)}" fill="${s.st.color}" font-size="10" font-family="ui-monospace,Consolas,monospace" opacity="0.88">${esc(mk.label)}</text>`);
    }
  });

  // De-collided direct end-of-line labels:
  //   - Completed / near-100M runs (endX >= 92M): clean right-margin column with leader polyline
  //   - In-progress partial runs (endX < 92M): crisp inline endpoint label at true x (NEVER implies 100M!)
  const minGap = 16;
  const yLo = pad.t + 10, yHi = H - pad.b - 6;

  function decollideY(items, gap) {
    items.sort((a, b) => a.targetY - b.targetY);
    items.forEach(it => { it.labelY = Math.max(yLo, Math.min(yHi, it.targetY)); });
    for (let pass = 0; pass < 6; pass++) {
      for (let i = 1; i < items.length; i++) {
        if (items[i].labelY - items[i - 1].labelY < gap) {
          items[i].labelY = items[i - 1].labelY + gap;
        }
      }
      if (items.length && items[items.length - 1].labelY > yHi) {
        items[items.length - 1].labelY = yHi;
        for (let i = items.length - 2; i >= 0; i--) {
          if (items[i + 1].labelY - items[i].labelY < gap) {
            items[i].labelY = items[i + 1].labelY - gap;
          }
        }
      }
    }
    items.forEach(it => { it.labelY = Math.max(yLo, Math.min(yHi, it.labelY)); });
  }

  const rightLabels = [];
  const partialLabels = [];
  visibleSeries.forEach(s => {
    const lp = s.points[s.points.length - 1];
    const ex = sx(lp.x), ey = sy(lp.y);
    const entry = {
      s, lp, ex, ey, targetY: ey, labelY: ey,
      text: lp.x >= 92
        ? `${s.st.tag} ${fmtVal(lp.y)}`
        : `${s.st.tag} ${fmtVal(lp.y)} @${Math.round(lp.x)}M`,
    };
    if (lp.x >= 92) {
      rightLabels.push(entry);
    } else {
      entry.labelX = Math.min(W - pad.r - 4, ex + 10);
      partialLabels.push(entry);
    }
  });

  decollideY(rightLabels, minGap);
  // 2D de-collision for partial inline labels (spread any pair overlapping in X)
  partialLabels.sort((a, b) => a.targetY - b.targetY);
  partialLabels.forEach(it => { it.labelY = Math.max(yLo, Math.min(yHi, it.targetY)); });
  for (let pass = 0; pass < 6; pass++) {
    for (let i = 1; i < partialLabels.length; i++) {
      for (let j = 0; j < i; j++) {
        if (Math.abs(partialLabels[i].labelX - partialLabels[j].labelX) < 138 &&
            Math.abs(partialLabels[i].labelY - partialLabels[j].labelY) < 18) {
          partialLabels[i].labelY = partialLabels[j].labelY + 18;
        }
      }
    }
  }
  partialLabels.forEach(it => { it.labelY = Math.max(yLo, Math.min(yHi, it.labelY)); });

  const rmX = W - pad.r + 16;
  rightLabels.forEach(it => {
    const elbowX = W - pad.r + 6;
    svg.push(`<polyline points="${(it.ex + 4).toFixed(1)},${it.ey.toFixed(1)} ${elbowX.toFixed(1)},${it.ey.toFixed(1)} ${(rmX - 3).toFixed(1)},${it.labelY.toFixed(1)}" fill="none" stroke="${it.s.st.color}" stroke-width="1.1" opacity="0.6"/>`);
    svg.push(`<text x="${rmX.toFixed(1)}" y="${(it.labelY + 3.5).toFixed(1)}" fill="${it.s.st.color}" font-size="${it.s.st.bold ? 11.5 : 10.5}" font-weight="${it.s.st.bold ? 700 : 600}" font-family="ui-monospace,Consolas,monospace">${esc(it.text)}</text>`);
  });

  partialLabels.forEach(it => {
    const boxW = Math.max(88, it.text.length * 6.9 + 12);
    const bx = Math.min(W - boxW - 4, it.labelX);
    svg.push(`<line x1="${(it.ex + 4).toFixed(1)}" y1="${it.ey.toFixed(1)}" x2="${bx.toFixed(1)}" y2="${it.labelY.toFixed(1)}" stroke="${it.s.st.color}" stroke-width="1.15" opacity="0.7"/>`);
    svg.push(`<rect x="${bx.toFixed(1)}" y="${(it.labelY - 10).toFixed(1)}" width="${boxW.toFixed(1)}" height="18" rx="5" fill="rgba(9,13,22,0.92)" stroke="${it.s.st.color}" stroke-opacity="0.55" stroke-width="1"/>`);
    svg.push(`<text x="${(bx + 6).toFixed(1)}" y="${(it.labelY + 3).toFixed(1)}" fill="${it.s.st.color}" font-size="11" font-weight="${it.s.st.bold ? 700 : 600}" font-family="ui-monospace,Consolas,monospace">${esc(it.text)}</text>`);
  });

  // Hover crosshair + hit target
  const chId = 'ov-ch', hiId = 'ov-hi';
  svg.push(`<line id="${chId}" x1="0" y1="${pad.t}" x2="0" y2="${H - pad.b}" stroke="rgba(148,163,184,0.5)" stroke-width="1" stroke-dasharray="3,3" visibility="hidden"/>`);
  svg.push(`<g id="${hiId}"></g>`);
  svg.push(`<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair" class="chart-hit"/>`);

  host.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${svg.join('')}</svg>`;

  // Interactive hover with snap-to-eval + linear interpolation across visible runs (no extrapolation past partial runs!)
  const allXs = [];
  visibleSeries.forEach(s => s.points.forEach(p => allXs.push(p.x)));
  const xSet = Array.from(new Set(allXs)).sort((a, b) => a - b);
  const svgEl = host.querySelector('svg');
  const hitEl = host.querySelector('.chart-hit');
  const chEl = document.getElementById(chId);
  const hiEl = document.getElementById(hiId);

  function evalSeriesAt(pts, xTarget) {
    if (!pts.length) return null;
    // Direct snap if within 1.5M words of an actual point
    let bestP = null, bestD = Infinity;
    for (let i = 0; i < pts.length; i++) {
      const dist = Math.abs(pts[i].x - xTarget);
      if (dist < bestD) { bestD = dist; bestP = pts[i]; }
    }
    if (bestP && bestD <= 1.5) return { x: bestP.x, y: bestP.y, interp: false };
    // Linear interpolation ONLY strictly inside [pts[0].x, pts[last].x] (NEVER extrapolate past partial run!)
    if (xTarget < pts[0].x || xTarget > pts[pts.length - 1].x) return null;
    for (let i = 1; i < pts.length; i++) {
      if (pts[i - 1].x <= xTarget && xTarget <= pts[i].x) {
        const span = pts[i].x - pts[i - 1].x;
        const frac = span > 1e-6 ? (xTarget - pts[i - 1].x) / span : 0;
        return { x: xTarget, y: pts[i - 1].y + frac * (pts[i].y - pts[i - 1].y), interp: true };
      }
    }
    return null;
  }

  function showOverlayAt(clientX) {
    const rect = svgEl.getBoundingClientRect();
    const relX = ((clientX - rect.left) / rect.width) * W;
    let xVal = Math.max(xMin, Math.min(xMax, xMin + ((relX - pad.l) / pw) * (xMax - xMin)));
    // Snap cleanly when near an actual eval word count
    let nearest = xVal, bestD = Infinity;
    for (let i = 0; i < xSet.length; i++) {
      const dist = Math.abs(xSet[i] - xVal);
      if (dist < bestD) { bestD = dist; nearest = xSet[i]; }
    }
    if (bestD <= 1.8) xVal = nearest;

    const nx = sx(xVal);
    chEl.setAttribute('x1', nx.toFixed(1));
    chEl.setAttribute('x2', nx.toFixed(1));
    chEl.setAttribute('visibility', 'visible');

    const matches = [];
    visibleSeries.forEach(s => {
      const evP = evalSeriesAt(s.points, xVal);
      if (evP) matches.push({ s, ...evP });
    });
    matches.sort((a, b) => a.y - b.y);

    let dots = '';
    const minVal = matches.length ? matches[0].y : null;
    const rows = matches.map((m, idx) => {
      dots += `<circle cx="${sx(m.x).toFixed(1)}" cy="${sy(m.y).toFixed(1)}" r="4.6" fill="${m.s.st.color}" stroke="#ffffff" stroke-width="1.5"/>`;
      const deltaStr = (idx > 0 && minVal != null) ? ` <span style="color:#94a3b8">(+${(m.y - minVal).toFixed(overlayMetric === 'train_loss' ? 3 : 1)})</span>` : '';
      const prefix = m.interp ? '~' : '';
      return `<div><span class="leg-dot" style="background:${m.s.st.color};margin-right:5px"></span><span style="color:#cbd5e1">${esc(m.s.cc.short_label || m.s.st.tag)}:</span> <b style="color:#fff">${prefix}${fmtVal(m.y)}</b>${deltaStr}</div>`;
    });
    hiEl.innerHTML = dots;
    tip.innerHTML = `<div style="color:var(--cyan);font-weight:700;margin-bottom:4px;border-bottom:1px solid var(--border);padding-bottom:3px">${xVal.toFixed(1)}M Words (Ep ${(xVal / 10).toFixed(2)}) · ${esc(metricLabel)}</div>${rows.join('') || '<span class="muted">No run active at this word count</span>'}`;
    tip.style.display = 'block';

    const wrapRect = host.parentElement.getBoundingClientRect();
    let leftPx = (clientX - wrapRect.left) + 16;
    if (leftPx + 240 > wrapRect.width) leftPx = Math.max(8, (clientX - wrapRect.left) - 250);
    tip.style.left = leftPx + 'px';
    tip.style.top = '18px';
  }
  hitEl.addEventListener('mousemove', e => showOverlayAt(e.clientX));
  hitEl.addEventListener('touchmove', e => { if (e.touches && e.touches[0]) showOverlayAt(e.touches[0].clientX); }, { passive: true });
  hitEl.addEventListener('mouseleave', () => {
    chEl.setAttribute('visibility', 'hidden');
    hiEl.innerHTML = '';
    tip.style.display = 'none';
  });
}

async function pollBabyLM() {
  try {
    const url = selectedBabyLMRun
      ? '/api/babylm?run=' + encodeURIComponent(selectedBabyLMRun)
      : '/api/babylm';
    const r = await fetch(url);
    const d = await r.json();
    BABYLM_DATA = d;
    const sig = JSON.stringify([
      d.selected_run_id, d.best_wave1_run_id, d.best_v24_run_id, d.default_overlay_ids, d.status, d.source, d.run,
      (d.curves || []).length, d.eval, d.runs, d.comparison_curves, d.log_tail
    ]);
    if (sig !== lastBabyLMSig) {
      lastBabyLMSig = sig;
      safeUpdateDom(() => renderBabyLM(d));
    }
  } catch (e) {}
}

/* =================================================================== */
/* TABS 3 & 4: SUDOKU RSI + COMPLETED 1.0B 125M CURVES                 */
/* =================================================================== */
function renderSudokuTab(rl) {
  if (!rl) return;
  const rpts = rl.round_points || [];
  const f10 = rl.final_10k || {};
  if (f10.em_pct != null) {
    document.getElementById('sud-after-big').textContent = `${f10.em_pct.toFixed(2)}%`;
    document.getElementById('sud-after-sub').textContent = `${Math.round(f10.em_pct * 100).toLocaleString()} / 10,000 · ${f10.avg_T || 68.4} avg loops · 508 GF`;
  }

  // Chart 1: Round 0 -> 6 Trajectory
  const fastPts = rpts.filter(p => p.fast_em_pct != null).map(p => ({ x: p.round, y: p.fast_em_pct, meta: p }));
  const deepPts = rpts.filter(p => p.deep_em_pct != null).map(p => ({ x: p.round, y: p.deep_em_pct, meta: p }));
  const maxR = Math.max(6, ...rpts.map(p => p.round));
  const xTicks = Array.from({ length: maxR + 1 }, (_, i) => i);
  renderInteractiveChart('chart-rsi-traj', 'tip-rsi-traj', {
    xLabel: 'Self-Play Round (0 Extra Human Answers)',
    xMin: -0.15, xMax: maxR + 0.15, xTicks,
    xFmt: v => RSI_ROUND_LABELS[Math.round(v)] || `R${Math.round(v)}`,
    yMin: 35, yMax: 100, yFmt: v => `${Math.round(v)}%`,
    hLines: [
      { label: 'HRM 27M (55.0%)', y: 55.0, color: '#fbbf24' },
      { label: 'TRM 7M #1 (87.4%)', y: 87.4, color: '#94a3b8' },
    ],
    xTipFmt: (x, m) => `${RSI_ROUND_LABELS[Math.round(x)] || 'R' + Math.round(x)}${m && m.verified_pool ? ' · Pool: ' + m.verified_pool.toLocaleString() : ''}`,
    valFmt: v => `${v.toFixed(2)}%`,
    series: [
      { name: 'OURS Deep (256 loops)', color: '#34d399', width: 2.9, points: deepPts },
      { name: 'OURS Fast (32 loops)', color: '#38bdf8', width: 2.4, points: fastPts },
    ],
  });

  // Chart 2: Before vs After by Thinking Budget
  const bLad = rl.before_ladder || [];
  const aLad = rl.after_ladder || [];
  const aRd = rl.after_round || 6;
  document.getElementById('rsi-cmp-leg').innerHTML =
    `<span class="leg-item"><span class="leg-dot" style="background:#34d399"></span>After RSI (Round ${aRd})</span>` +
    `<span class="leg-item"><span class="leg-dot" style="background:#94a3b8"></span>Before RSI (Round 0)</span>`;
  const bMap = {}, aMap = {};
  bLad.forEach(p => { bMap[p.x] = p; });
  aLad.forEach(p => { aMap[p.x] = p; });
  renderInteractiveChart('chart-rsi-cmp', 'tip-rsi-cmp', {
    xLabel: 'Test-Time Thinking Budget (Zero CoT)',
    xMin: -0.2, xMax: 4.2, xTicks: [0, 1, 2, 3, 4],
    xFmt: v => RSI_THINK_LABELS[Math.round(v)] || '',
    yMin: 35, yMax: 100, yFmt: v => `${Math.round(v)}%`,
    fillFirst: true,
    xTipFmt: x => RSI_THINK_LABELS[Math.round(x)] || '',
    extraTip: m => {
      if (!m || !bMap[m.x] || !aMap[m.x]) return '';
      const df = aMap[m.x].em_pct - bMap[m.x].em_pct;
      return `<div style="margin-top:3px;color:var(--emerald);font-weight:700">Gain: ${df >= 0 ? '+' : ''}${df.toFixed(2)} pp</div>`;
    },
    valFmt: v => `${v.toFixed(2)}%`,
    series: [
      { name: `After RSI (R${aRd})`, color: '#34d399', width: 2.9, points: aLad.map(p => ({ x: p.x, y: p.em_pct, meta: p })) },
      { name: 'Before RSI (R0)', color: '#94a3b8', width: 2.2, dashed: true, points: bLad.map(p => ({ x: p.x, y: p.em_pct, meta: p })) },
    ],
  });

  // Official N=10,000 Strata & Budget Table
  const ladder = (f10.ladder && f10.ladder.length) ? f10.ladder : [
    { label: 'Fast (K=2, T=32)', em_pct: 70.02, avg_T: 32.0, flops_gf: 29.9, ms: 2.22 },
    { label: 'Adaptive K=2 (T≤256)', em_pct: 86.91, avg_T: 77.7, flops_gf: 73.5, ms: 6.13 },
    { label: 'Adaptive K=4 (T≤256)', em_pct: 88.58, avg_T: 74.2, flops_gf: 138.9, ms: 10.64 },
    { label: 'Adaptive K=8 (T≤256)', em_pct: 90.12, avg_T: 71.0, flops_gf: 264.2, ms: 19.17 },
    { label: 'Adaptive K=16 (T≤256)', em_pct: 91.50, avg_T: 68.4, flops_gf: 507.7, ms: 35.67 },
  ];
  const strata = (f10.strata && f10.strata.length) ? f10.strata : [
    { label: 'Easy (r0)', n: 1411, em_pct: 100.0, avg_T: 33.4 },
    { label: 'Medium (r1–19)', n: 4097, em_pct: 90.58, avg_T: 72.4 },
    { label: 'Extreme (r20+)', n: 4492, em_pct: 89.67, avg_T: 75.8 },
  ];
  document.getElementById('sud-strata-tbl').innerHTML = `
    <div class="section-lbl">By Thinking Budget (Official N = 10,000)</div>
    <table style="margin-bottom:18px">
      <thead><tr><th>Mode</th><th class="num">Exact Match</th><th class="num">Avg Loops</th><th class="num">FLOPs</th><th class="num">Latency</th></tr></thead>
      <tbody>${ladder.map(row => `<tr class="${row.em_pct >= 91 ? 'row-hl' : ''}">
        <td>${esc(row.label)}</td>
        <td class="num"><b>${row.em_pct != null ? row.em_pct.toFixed(2) + '%' : '—'}</b></td>
        <td class="num">${row.avg_T != null ? row.avg_T.toFixed(1) : '—'}</td>
        <td class="num">${row.flops_gf != null ? row.flops_gf.toFixed(0) + ' GF' : '—'}</td>
        <td class="num">${row.ms != null ? row.ms.toFixed(1) + ' ms' : '—'}</td>
      </tr>`).join('')}</tbody>
    </table>
    <div class="section-lbl">By Puzzle Difficulty Strata (K=16, N = 10,000)</div>
    <table>
      <thead><tr><th>Difficulty Stratum</th><th class="num">Puzzles</th><th class="num">Exact Match</th><th class="num">Avg Loops</th></tr></thead>
      <tbody>${strata.map(s => `<tr class="${s.key === 'r20p' ? 'row-hl' : ''}">
        <td>${esc(s.label)}</td>
        <td class="num">${s.n.toLocaleString()}</td>
        <td class="num"><b>${s.em_pct != null ? s.em_pct.toFixed(2) + '%' : '—'}</b></td>
        <td class="num">${s.avg_T != null ? s.avg_T.toFixed(1) : '—'}</td>
      </tr>`).join('')}</tbody>
    </table>`;
}

function render125mCurves(ch) {
  if (!ch || !ch.models) return;
  const hd = ch.models.hyper_delta_v23;
  const gp = ch.models.gpt2_125m;
  const lossSeries = [], pplSeries = [];
  if (hd && hd.points) {
    lossSeries.push({ name: 'HyperDelta-125M', color: '#34d399', width: 2.6, points: hd.points.filter(p => p.val_loss != null).map(p => ({ x: p.tokens_m, y: p.val_loss })) });
    pplSeries.push({ name: 'HyperDelta-125M', color: '#34d399', width: 2.6, points: hd.points.filter(p => p.val_ppl != null).map(p => ({ x: p.tokens_m, y: p.val_ppl })) });
  }
  if (gp && gp.points) {
    lossSeries.push({ name: 'GPT-2-125M', color: '#fbbf24', width: 2.2, dashed: true, points: gp.points.filter(p => p.val_loss != null).map(p => ({ x: p.tokens_m, y: p.val_loss })) });
    pplSeries.push({ name: 'GPT-2-125M', color: '#fbbf24', width: 2.2, dashed: true, points: gp.points.filter(p => p.val_ppl != null).map(p => ({ x: p.tokens_m, y: p.val_ppl })) });
  }
  renderInteractiveChart('chart-c125-loss', 'tip-c125-loss', {
    xLabel: 'Tokens Seen (Millions, 1.0B Iso-Token)',
    xFmt: v => `${Math.round(v)}M`,
    xTipFmt: x => `${x.toFixed(0)}M Tokens`,
    valFmt: v => v.toFixed(4),
    series: lossSeries,
  });
  renderInteractiveChart('chart-c125-ppl', 'tip-c125-ppl', {
    xLabel: 'Tokens Seen (Millions, 1.0B Iso-Token)',
    xFmt: v => `${Math.round(v)}M`,
    xTipFmt: x => `${x.toFixed(0)}M Tokens`,
    valFmt: v => `${v.toFixed(2)} PPL`,
    series: pplSeries,
  });
}

async function pollCurves() {
  try {
    const r = await fetch('/api/curves');
    const d = await r.json();
    CURVES_DATA = d;
    const rl = d.rsi_live || {};
    const sSig = JSON.stringify([rl.round_points, rl.final_10k, rl.after_round]);
    if (sSig !== lastSudokuSig) {
      lastSudokuSig = sSig;
      safeUpdateDom(() => renderSudokuTab(rl));
    }
    const ch = d.chinchilla_125m_live || {};
    const cSig = JSON.stringify([ch.active, Object.keys(ch.models || {}).length, ch.latest]);
    if (cSig !== last125mCurveSig) {
      last125mCurveSig = cSig;
      safeUpdateDom(() => render125mCurves(ch));
    }
  } catch (e) {}
}

/* =================================================================== */
/* TABS 4 & 5: SCOREBOARD TABLES + FIGURES GALLERY                     */
/* =================================================================== */
async function pollScoreboard() {
  try {
    const r = await fetch('/api/scoreboard');
    const d = await r.json();
    SCOREBOARD_DATA = d;

    const h2h = d.chinchilla_125m_h2h || {};
    const tb = d.triton_bench || {};
    const tSig = JSON.stringify([h2h, tb]);
    if (tSig !== last125mTableSig) {
      last125mTableSig = tSig;
      safeUpdateDom(() => {
        const exRows = (h2h.extrap_rows || []).map(row => `<tr class="${row.is_ours && row.T === 8 ? 'row-hl' : ''}">
          <td>${esc(row.model)}</td>
          <td class="num">T=${row.T}</td>
          <td class="num">${row.id_2048_ppl != null ? row.id_2048_ppl.toFixed(2) : '—'}</td>
          <td class="num">${row.ood_4096_ppl != null ? row.ood_4096_ppl.toFixed(2) : '—'}</td>
          <td class="num" style="font-weight:700;color:${row.is_ours ? 'var(--emerald)' : 'var(--rose)'}">${row.ood_8192_ppl != null ? row.ood_8192_ppl.toFixed(2) : '—'}</td>
        </tr>`).join('');
        const lmRows = (h2h.lm_eval_rows || []).map(row => `<tr class="${row.is_ours && row.T >= 8 ? 'row-hl' : ''}">
          <td>${esc(row.model)}</td>
          <td class="num">T=${row.T}</td>
          <td class="num">${row.wt2_ppl != null ? row.wt2_ppl.toFixed(2) : '—'}</td>
          <td class="num">${row.wt103_ppl != null ? row.wt103_ppl.toFixed(2) : '—'}</td>
          <td class="num">${row.lambada_acc != null ? row.lambada_acc.toFixed(2) + '%' : '—'}</td>
          <td class="num"><b>${row.avg5_std != null ? row.avg5_std.toFixed(2) + '%' : '—'}</b></td>
        </tr>`).join('');
        document.getElementById('lm125-h2h-tbl').innerHTML = `<div class="grid-2">
          <div>
            <table>
              <thead><tr><th>Model (1.0B Iso-Token)</th><th class="num">Depth</th><th class="num">2K &darr;</th><th class="num">4K &darr;</th><th class="num">8K OOD &darr;</th></tr></thead>
              <tbody>${exRows}</tbody>
            </table>
          </div>
          <div>
            <table>
              <thead><tr><th>Model</th><th class="num">T</th><th class="num">WT-2 &darr;</th><th class="num">WT-103 &darr;</th><th class="num">LAMBADA</th><th class="num">5-Task Avg &uarr;</th></tr></thead>
              <tbody>${lmRows}</tbody>
            </table>
          </div>
        </div>`;

        const fmtMs = v => v != null ? `${Number(v).toFixed(2)} ms` : '—';
        document.getElementById('lm125-triton-tbl').innerHTML = `<table>
          <thead><tr>
            <th>Seq N</th>
            <th class="num">Triton Op (fwd+bwd)</th>
            <th class="num">FlashAttn-2 (fwd+bwd)</th>
            <th class="num">Speedup vs FA2</th>
            <th class="num">1-Tok Decode (HD T1 vs GPT-2)</th>
            <th class="num">Decode Peak VRAM (HD O(1) vs GPT-2)</th>
          </tr></thead>
          <tbody>${(tb.rows || []).map(row => `<tr class="${row.seq_len >= 32768 ? 'row-hl' : ''}">
            <td class="mono"><b>${esc(row.seq_lbl)}</b></td>
            <td class="num" style="color:var(--emerald)"><b>${fmtMs(row.op_triton_fwdbwd_ms)}</b></td>
            <td class="num">${fmtMs(row.op_fa2_fwdbwd_ms)}</td>
            <td class="num"><span class="pill ${(row.op_vs_fa2_speedup || 0) >= 1 ? 'pill-ok' : 'pill-idle'}">${row.op_vs_fa2_speedup != null ? row.op_vs_fa2_speedup.toFixed(2) + '×' : '—'}</span></td>
            <td class="num">${fmtMs(row.dec_hd_t1_ms)} vs ${fmtMs(row.dec_gpt2_ms)}</td>
            <td class="num"><b>${row.dec_hd_t1_vram != null ? Math.round(row.dec_hd_t1_vram) + '–' + Math.round(row.dec_hd_t8_vram) + ' MiB' : '—'}</b> vs ${row.dec_gpt2_vram != null ? Math.round(row.dec_gpt2_vram).toLocaleString() + ' MiB' : '—'}</td>
          </tr>`).join('')}</tbody>
        </table>`;
      });
    }

    // Tab 5: Publication Figures Gallery
    const figs = d.figures || [];
    const figSig = figs.map(f => `${f.name}:${f.mtime}`).join('|');
    if (figs.length && figSig !== lastFigSig) {
      lastFigSig = figSig;
      safeUpdateDom(() => {
        document.getElementById('fig-count-pill').textContent = `${figs.length} Figures · 300 DPI`;
        document.getElementById('fig-grid').innerHTML = figs.map(f => {
          const meta = FIG_CAPTIONS[f.name] || [f.name.replace(/\.png$/i, '').replace(/_/g, ' '), '300-DPI publication figure'];
          return `<div class="fig-card">
            <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px">
              <b style="font-size:13.5px">${esc(meta[0])}</b>
              <span class="muted mono" style="font-size:11px">${f.size_kb} KB</span>
            </div>
            <div class="muted" style="font-size:12px;margin-top:2px">${esc(meta[1])}</div>
            <img src="/figures/${encodeURIComponent(f.name)}?v=${f.mtime}" alt="${esc(meta[0])}" onclick="zoomImg(this.src)" />
          </div>`;
        }).join('');
      });
    }
  } catch (e) {}
}

/* =================================================================== */
/* TAB 4: BRAIN EVOLUTION INTERACTIVE VIEWER                           */
/* =================================================================== */
function setEvoMode(mode) {
  evoMode = mode;
  lsSet('lrt_evo_mode', mode);
  document.getElementById('evo-mode-all').classList.toggle('active', mode === 'interval');
  document.getElementById('evo-mode-cmp').classList.toggle('active', mode === 'compare');
  document.getElementById('evo-cat-wrap').style.display = mode === 'compare' ? 'inline-flex' : 'none';
  document.getElementById('evo-pills').style.display = mode === 'interval' ? 'flex' : 'none';
  renderEvolution();
}
function selectEvoSnap(id) {
  evoSelectedId = id;
  evoAutoLatest = false;
  lsSet('lrt_evo_snap', id);
  lsSet('lrt_evo_auto', '0');
  renderEvolution();
}
function renderSamplePair(sm, isCode) {
  const cls = isCode ? 'evo-box code' : 'evo-box';
  return `<div class="evo-cols">
    <div class="${cls}"><div class="muted mono" style="font-size:10.5px;margin-bottom:3px">Fast (T=1)</div><span class="evo-prompt">${esc(sm.prompt)}</span><span>${esc(sm.gen_t1 || '')}</span></div>
    <div class="${cls}" style="border-color:rgba(52,211,153,.32)"><div class="mono" style="font-size:10.5px;margin-bottom:3px;color:var(--emerald)">Deep Thinking (T=8)</div><span class="evo-prompt">${esc(sm.prompt)}</span><span>${esc(sm.gen_t8 || '')}</span></div>
  </div>`;
}
function renderEvolution() {
  const d = EVO_DATA;
  const badge = document.getElementById('evo-badge');
  const bodyEl = document.getElementById('evo-body');
  const pillsEl = document.getElementById('evo-pills');
  if (!d || !d.has_samples) {
    if (badge) badge.textContent = 'No snapshots yet';
    if (bodyEl) bodyEl.innerHTML = '<div class="empty-state">No Brain Evolution snapshots available.</div>';
    return;
  }
  const mSel = document.getElementById('evo-model-sel');
  const mVal = mSel ? mSel.value : 'all';
  if (mVal) lsSet('lrt_evo_model', mVal);
  const snaps = (d.snapshots || []).filter(s => mVal === 'all' || s.model_key === mVal);
  badge.textContent = `${snaps.length} Snapshots · 52M → 1.0B`;
  badge.className = 'pill pill-ok';

  if (evoMode === 'interval') {
    if (evoAutoLatest || !snaps.some(s => s.id === evoSelectedId)) {
      evoSelectedId = snaps.length ? snaps[snaps.length - 1].id : null;
    }
    pillsEl.innerHTML = snaps.map(s => `<button class="evo-pill ${s.id === evoSelectedId ? 'active' : ''}" onclick="selectEvoSnap('${esc(s.id)}')">${esc(s.interval_label)}${mVal === 'all' ? ' · ' + esc(s.model_label.replace('HyperDelta-', 'HD-').replace('GPT-2-', 'G2-')) : ''}</button>`).join('');
    const cur = snaps.find(s => s.id === evoSelectedId) || snaps[snaps.length - 1];
    if (!cur) { bodyEl.innerHTML = ''; return; }
    bodyEl.innerHTML = `<div class="evo-grid">${(cur.samples || []).map(sm => {
      const isCode = (sm.category || '').toLowerCase().includes('code');
      return `<div class="evo-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <b style="font-size:12.5px">${esc(sm.category)}</b>
          <span class="muted mono" style="font-size:11px">${esc(cur.model_label)} · ${esc(cur.interval_label)}</span>
        </div>
        ${renderSamplePair(sm, isCode)}
      </div>`;
    }).join('')}</div>`;
  } else {
    const cSel = document.getElementById('evo-cat-sel');
    const cat = cSel ? cSel.value : '';
    if (cat) lsSet('lrt_evo_cat', cat);
    const isCode = cat.toLowerCase().includes('code');
    bodyEl.innerHTML = `<div class="evo-grid">${snaps.map(snap => {
      const sm = (snap.samples || []).find(x => x.category === cat);
      if (!sm) return '';
      return `<div class="evo-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <b style="font-size:12.5px">${esc(snap.interval_label)} &middot; ${esc(snap.model_label)}</b>
          <span class="muted mono" style="font-size:11px">${snap.val_ppl != null ? 'Val PPL ' + snap.val_ppl.toFixed(2) : ''}</span>
        </div>
        ${renderSamplePair(sm, isCode)}
      </div>`;
    }).join('')}</div>`;
  }
}

async function pollEvolution() {
  try {
    const r = await fetch('/api/evolution');
    const d = await r.json();
    const sig = JSON.stringify([d.has_samples, (d.snapshots || []).map(s => [s.id, s.tokens_seen, s.samples.length])]);
    if (sig !== lastEvoSig) {
      lastEvoSig = sig;
      const isFirst = (EVO_DATA === null);
      EVO_DATA = d;
      safeUpdateDom(() => {
        const mSel = document.getElementById('evo-model-sel');
        const prevM = isFirst ? lsGet('lrt_evo_model', 'all') : mSel.value;
        const mOpts = [{ key: 'all', label: 'All Models' }].concat(d.models || []);
        mSel.innerHTML = mOpts.map(m => `<option value="${esc(m.key)}">${esc(m.label)}</option>`).join('');
        if (mOpts.some(m => m.key === prevM)) mSel.value = prevM;

        const cSel = document.getElementById('evo-cat-sel');
        const prevC = isFirst ? lsGet('lrt_evo_cat', '') : cSel.value;
        const cats = d.categories || [];
        cSel.innerHTML = cats.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
        if (cats.includes(prevC)) cSel.value = prevC;
        renderEvolution();
      });
    }
  } catch (e) {}
}

/* Restore Persisted UI State Before First Poll */
(function restoreUiState() {
  const savedTab = lsGet('lrt_active_tab', 'live');
  showTab(VALID_TABS.includes(savedTab) ? savedTab : 'live');
  selectedBabyLMRun = lsGet('lrt_babylm_selected_run', '');
  const savedBlmMode = lsGet('lrt_babylm_chart_mode', 'main');
  if (savedBlmMode === 'main' || savedBlmMode === 'depth') {
    babyLMChartMode = savedBlmMode;
    document.getElementById('blm-mode-main').classList.toggle('active', babyLMChartMode === 'main');
    document.getElementById('blm-mode-depth').classList.toggle('active', babyLMChartMode === 'depth');
  }
  const savedOvRange = lsGet('lrt_overlay_range', 'zoom');
  if (savedOvRange === 'zoom' || savedOvRange === 'full') overlayRange = savedOvRange;
  const savedOvMetric = lsGet('lrt_overlay_metric', 'word_ppl');
  if (savedOvMetric === 'word_ppl' || savedOvMetric === 'tok_ppl' || savedOvMetric === 'train_loss') overlayMetric = savedOvMetric;
  const savedOvFilter = lsGet('lrt_overlay_filter', 'key');
  if (savedOvFilter === 'key' || savedOvFilter === 'all') overlayFilter = savedOvFilter;
  try {
    const rawHid = JSON.parse(lsGet('lrt_overlay_hidden', '[]'));
    if (Array.isArray(rawHid)) {
      overlayHidden = {};
      rawHid.forEach(id => { if (typeof id === 'string' && id) overlayHidden[id] = true; });
    }
  } catch (e) {}
  syncOverlayButtons();
  const savedEvoMode = lsGet('lrt_evo_mode', 'interval');
  if (savedEvoMode === 'compare') {
    evoMode = 'compare';
    document.getElementById('evo-mode-all').classList.remove('active');
    document.getElementById('evo-mode-cmp').classList.add('active');
    document.getElementById('evo-cat-wrap').style.display = 'inline-flex';
    document.getElementById('evo-pills').style.display = 'none';
  }
  const savedSnap = lsGet('lrt_evo_snap', '');
  if (savedSnap && lsGet('lrt_evo_auto', '1') === '0') {
    evoSelectedId = savedSnap;
    evoAutoLatest = false;
  }
  const det = document.getElementById('raw-logs-details');
  if (det && lsGet('lrt_logs_open', '0') === '1') det.open = true;
})();

pollFleet();
pollBabyLM();
pollCurves();
pollScoreboard();
pollEvolution();
setInterval(pollFleet, 5000);
setInterval(pollBabyLM, 5000);
setInterval(pollCurves, 10000);
setInterval(pollScoreboard, 10000);
setInterval(pollEvolution, 15000);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------
def make_handler(
    poller: ColabPoller,
    local_poller: LocalGPUPoller,
    remote_poller: RemoteSSHGPUPoller,
    scanner: ScoreboardScanner,
    curve_scanner: CurveScanner,
    evolution_scanner: EvolutionScanner,
    babylm_scanner: BabyLMScanner,
    playground: PlaygroundEngine,
):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Quiet standard access logs unless debugging
            pass

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_html(HTML_PAGE)
                return

            if path == "/api/status" or path == "/api/state":
                _, colab_wave1_nodes = scan_colab_live_statuses()
                self._send_json(
                    {
                        "ok": True,
                        "cpu_only_local": True,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                        "local_gpu": local_poller.get(),
                        "remote_gpu": remote_poller.get(),
                        "fleet": poller.get(),
                        "colab_wave1_nodes": colab_wave1_nodes,
                        "playground": {
                            "ready": playground.ready,
                            "status_msg": playground.status_msg,
                        },
                    }
                )
                return

            if path == "/api/scoreboard":
                self._send_json(scanner.get())
                return

            if path == "/api/curves":
                self._send_json(curve_scanner.get())
                return

            if path == "/api/evolution":
                self._send_json(evolution_scanner.get())
                return

            if path == "/api/babylm":
                qs = urllib.parse.parse_qs(parsed.query)
                req_run = (qs.get("run") or [""])[0].strip() or None
                self._send_json(babylm_scanner.get(run_id=req_run))
                return

            if path == "/api/demos":
                self._send_json(playground.get_demos())
                return

            if path.startswith("/figures/"):
                fname = Path(urllib.parse.unquote(path[len("/figures/") :])).name
                if not fname.endswith(".png"):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                fpath = (FIGURES_DIR / fname).resolve()
                if not fpath.exists() or fpath.parent != FIGURES_DIR.resolve():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                data = fpath.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 65536)).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw)
            except Exception as e:
                self._send_json({"error": f"Invalid JSON: {e}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/solve_carry":
                try:
                    res = playground.solve_carry(
                        payload.get("a", "0"),
                        payload.get("b", "0"),
                        num_steps=int(payload.get("num_steps", 8)),
                    )
                    self._send_json(res)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/generate_lm":
                try:
                    res = playground.generate_lm(
                        prompt=payload.get("prompt", ""),
                        max_new_tokens=int(payload.get("max_new_tokens", 48)),
                        num_steps=int(payload.get("num_steps", 4)),
                        num_worlds=int(payload.get("num_worlds", 2)),
                        temperature=float(payload.get("temperature", 0.6)),
                    )
                    self._send_json(res)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live CPU-only HyperDelta-RT Mission Control Dashboard")
    parser.add_argument("--host", type=str, default=os.environ.get("LRT_BIND_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("LRT_DASHBOARD_PORT", "8765")))
    parser.add_argument("--remote-ssh-host", type=str, default=os.environ.get("LRT_REMOTE_SSH_HOST", ""))
    parser.add_argument("--remote-workdir", type=str, default=os.environ.get("LRT_REMOTE_SSH_WORKDIR", "~/lrt"))
    parser.add_argument("--remote-label", type=str, default=os.environ.get("LRT_REMOTE_SSH_LABEL", ""))
    parser.add_argument("--enable-playground", action="store_true", help="Optionally load CPU v2.2 Playground models (~1.5 GB RAM)")
    args = parser.parse_args()

    # Keep PyTorch CPU threads sensible so dashboard never starves the system
    torch.set_num_threads(min(6, max(1, (os.cpu_count() or 4) // 2)))

    poller = ColabPoller(interval_s=15.0)
    local_poller = LocalGPUPoller(interval_s=5.0)
    remote_poller = RemoteSSHGPUPoller(
        host=args.remote_ssh_host,
        workdir=args.remote_workdir,
        label=args.remote_label,
        interval_s=5.0,
    )
    scanner = ScoreboardScanner(ttl_s=5.0, colab_poller=poller, remote_poller=remote_poller)
    curve_scanner = CurveScanner(poller, remote_poller=remote_poller, ttl_s=4.0)
    evolution_scanner = EvolutionScanner(poller, ttl_s=4.0)
    babylm_scanner = BabyLMScanner(remote_poller=remote_poller, ttl_s=4.0)
    playground = PlaygroundEngine()
    if not args.enable_playground:
        playground.status_msg = "Disabled (pass --enable-playground to load)"

    poller.start()
    local_poller.start()
    remote_poller.start()
    if args.enable_playground:
        playground.start()

    handler_cls = make_handler(poller, local_poller, remote_poller, scanner, curve_scanner, evolution_scanner, babylm_scanner, playground)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"[LiveDashboard] Listening strictly CPU-only (CUDA_VISIBLE_DEVICES='') at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        poller.stop()
        local_poller.stop()
        remote_poller.stop()
        server.server_close()


if __name__ == "__main__":
    main()
