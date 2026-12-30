"""GPU Parity, Throughput & Peak-VRAM Verification for HyperDelta-RT v2.4 + Triton v2.4 (`dh=64, 96, 128`).

Run on CUDA (Linux RTX 3090 SM_86 or Colab H100 SM_90):
    LRT_TRITON_SCAN=1 CUDA_VISIBLE_DEVICES=0 python3 experiments/babylm_v2/tests/bench_triton_v24_gpu.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["LRT_TRITON_SCAN"] = "1"

import torch
import torch.nn.functional as F

from src.metrics import count_params
from src.models.hyper_delta_v24 import HyperDeltaV24, build_v24_config
from experiments.babylm_v2.models.triton_h_deltascan_v24 import (
    TRITON_AVAILABLE,
    is_triton_scan_enabled,
    verify_triton_v24_parity,
)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for GPU Triton benchmark!"
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"[gpu] {props.name} | SM {props.major}.{props.minor} | VRAM {props.total_memory / 1e9:.1f} GB | triton_enabled={is_triton_scan_enabled()} (avail={TRITON_AVAILABLE})", flush=True)

    # 1. Exact Triton vs Pure-PyTorch Chunk-WY Parity for dh=64, 96, 128 (FP32 & BF16 dot)
    print("\n=== 1. Triton v2.4 Numerical Parity (dh=64, 96, 128; N=137, C=64) ===", flush=True)
    for use_bf16 in (False, True):
        mode_lbl = "bf16_dot" if use_bf16 else "fp32_ieee"
        tol_fwd = 5e-2 if use_bf16 else 1e-4
        tol_bwd = 1e-1 if use_bf16 else 2e-4
        res = verify_triton_v24_parity(
            dh_list=(64, 96, 128),
            seq_len=137,
            chunk_size=64,
            device=dev,
            use_bf16_dot=use_bf16,
        )
        for dh, st in res.items():
            assert st["used_triton"] == 1.0, f"Triton did not activate for dh={dh}!"
            assert st["max_err_o"] < tol_fwd, f"{mode_lbl} dh={dh} max_err_o={st['max_err_o']:.3e} >= {tol_fwd}"
            assert st["max_err_dq"] < tol_bwd, f"{mode_lbl} dh={dh} max_err_dq={st['max_err_dq']:.3e} >= {tol_bwd}"
            assert st["max_err_dk"] < tol_bwd, f"{mode_lbl} dh={dh} max_err_dk={st['max_err_dk']:.3e} >= {tol_bwd}"
            assert st["max_err_dv"] < tol_bwd, f"{mode_lbl} dh={dh} max_err_dv={st['max_err_dv']:.3e} >= {tol_bwd}"
            print(
                f"  [PASS] {mode_lbl:9s} dh={dh:3d} | err_o={st['max_err_o']:.2e} err_s={st['max_err_s']:.2e} "
                f"err_dq={st['max_err_dq']:.2e} err_dk={st['max_err_dk']:.2e} err_dv={st['max_err_dv']:.2e} "
                f"err_dla={st['max_err_dla']:.2e} err_db={st['max_err_db']:.2e}",
                flush=True,
            )

    # 2. Full HyperDeltaV24 Training Step Speed & Peak VRAM Benchmark (BF16, T=4, V=32768)
    print("\n=== 2. HyperDeltaV24 BF16 Train-Step Speed & Peak VRAM (V=32768, T=4, z_loss=1e-4) ===", flush=True)
    print(f"{'config':28s} | {'params':>6s} | {'dh':>3s} | {'W':>3s} | {'seq':>4s} | {'bs':>2s} | {'K':>1s} | {'tok/s':>8s} | {'VRAM_GB':>7s} | {'triton':>6s}", flush=True)
    bench_cases = [
        ("55m_dh96", 512, 512, 16, 1),
        ("58m_dh64", 512, 512, 16, 1),
        ("58m_dh96", 512, 512, 16, 1),
        ("58m_dh128", 512, 512, 16, 1),
        ("58m_dh128_seq1024", 512, 1024, 8, 1),
        ("58m_dh128_K2", 512, 512, 8, 2),
        ("59m_dh128", 512, 512, 16, 1),
        ("67m_dh128_oddH7", 512, 512, 16, 1),
    ]
    for label, bw, seq_len, bs, K in bench_cases:
        preset = label.split("_seq")[0].split("_K")[0].split("_odd")[0]
        cfg = build_v24_config(
            preset,
            vocab_size=32768,
            dropout=0.10,
            z_loss_weight=1e-4,
            k_train=K,
            k_eval=K,
            num_steps=4,
            gradient_checkpointing=True,
            overrides={"bookend_window": bw},
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        m = HyperDeltaV24(cfg).to(dev).train()
        tot_m = count_params(m)["total_params"] / 1e6
        dh = cfg.d_model // cfg.n_heads
        x = torch.randint(4, 32768, (bs, seq_len), device=dev, dtype=torch.long)
        y = torch.randint(4, 32768, (bs, seq_len), device=dev, dtype=torch.long)

        # Warmup (compiles Triton kernels)
        triton_active = False
        for _ in range(2):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = m(x, num_steps=4, num_worlds=K)
                loss = F.cross_entropy(out.logits.reshape(-1, 32768).float(), y.reshape(-1))
                if out.aux_loss is not None:
                    loss = loss + out.aux_loss
            loss.backward()
            triton_active = bool(out.metrics.get("triton_h_deltascan", False))

        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        n_it = 5
        for _ in range(n_it):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = m(x, num_steps=4, num_worlds=K)
                loss = F.cross_entropy(out.logits.reshape(-1, 32768).float(), y.reshape(-1))
                if out.aux_loss is not None:
                    loss = loss + out.aux_loss
            loss.backward()
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        tok_s = (n_it * bs * seq_len) / max(1e-6, dt)
        vram_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
        print(
            f"{label:28s} | {tot_m:5.2f}M | {dh:3d} | {bw:3d} | {seq_len:4d} | {bs:2d} | {K:1d} | {tok_s:8.0f} | {vram_gb:6.2f}G | {str(triton_active):>6s}",
            flush=True,
        )
        del m, x, y, out, loss
        torch.cuda.empty_cache()

    print("\nALL GPU TRITON v2.4 PARITY & SPEED/VRAM BENCHMARKS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
