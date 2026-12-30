"""CUDA throughput, VRAM, and Triton v2.4 parity benchmark for HyperDelta-RT v2.5 presets."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ.setdefault("LRT_TRITON_SCAN", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from src.metrics import count_params
from src.models.hyper_delta_v25 import HyperDeltaV25, build_v25_config


def bench_preset(name: str, bs: int, seq_len: int, T: int, K: int, n_warmup: int = 2, n_iters: int = 5) -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = build_v25_config(
        name,
        vocab_size=32768,
        num_steps=T,
        k_train=K,
        k_eval=K,
        z_loss_weight=1e-4,
        gradient_checkpointing=True,
    )
    m = HyperDeltaV25(cfg).cuda().train()
    st = count_params(m)
    x = torch.randint(4, 32000, (bs, seq_len), device="cuda")
    y = torch.randint(4, 32000, (bs, seq_len), device="cuda")

    def _step() -> None:
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = m(x, num_steps=T, num_worlds=K)
            loss = F.cross_entropy(out.logits.reshape(-1, 32768).float(), y.reshape(-1))
            if out.aux_loss is not None:
                loss = loss + out.aux_loss
        loss.backward()

    for _ in range(n_warmup):
        _step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n_iters
    tok_s = (bs * seq_len) / dt
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    dh = cfg.d_model // cfg.n_heads
    print(
        f"{name:22s} (dh={dh:3d}, K={K}, bs={bs:2d}, seq={seq_len:4d}, T={T}) | "
        f"tot={st['total_params']/1e6:5.2f}M NE={st['non_embed_params']/1e6:5.2f}M | "
        f"{tok_s:8.0f} tok/s | {dt*1000:6.1f} ms/step | peak={peak_gb:5.2f} GB"
    )
    del m, x, y
    torch.cuda.empty_cache()


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    print(f"GPU: {torch.cuda.get_device_name(0)} | LRT_TRITON_SCAN={os.environ.get('LRT_TRITON_SCAN')}")
    cases = [
        ("v25_50m_L10_d512", 8, 1024, 2, 1),
        ("v25_50m_L10_d512", 4, 1024, 2, 2),
        ("v25_54m_L12_d512", 8, 1024, 2, 1),
        ("v25_59m_L10_d576", 8, 1024, 2, 1),
        ("v25_59m_L10_d576_d64", 8, 1024, 2, 1),
        ("v25_52m_L8_d576", 4, 1024, 2, 2),
        ("v25_57m_L7_d640", 8, 1024, 2, 1),
        ("v25_55m_L6_d640_d128", 8, 1024, 3, 1),
    ]
    for args in cases:
        bench_preset(*args)


if __name__ == "__main__":
    main()
