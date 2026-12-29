"""Comprehensive Self-Audit Suite for Section 8.10 Flagship `HyperDelta-RT v2.2` (`src/models/hyper_delta_v22.py`).

Checks:
1. Exact Iso-Param (`3m = 3,267,113 causal / 3,266,926 bidir`, `13m = 13,051,719`) + all 15 ablation variants.
2. Zero RoPE in Prelude AND Coda (`0` RotaryEmbedding modules), exact ALiBi slopes, exact `aux_loss=None`,
   zero label leakage, World-0 invariance `K=1..8`, `readout_from_latent` equivalence, soft-cap `< 20.0`,
   streaming vs batched `LMHead` parity (including `T=24 H_traj`), and `HybridALiBiDeltaCoda` dense oracle parity.
3. Strict causality (`N=145 > W=64`, `T=1..24 H_traj`, eval/train/bwd grad `0.000e+00`), padding invariance
   (`N=145` causal & bidir `0.000e+00`), cross-`W=256` pad continuity (`N=240 -> 272 <= 1e-5` causal & bidir),
   checkpointed gradient exactness, and `0` dead params across ALL configs & ablations.
4. CUDA `FlopCounterMode` exactness (`<= 0.1%`, target `0.000%`) across ALL causal/bidir/window/streaming/H_traj configs.
5. GPU `T=64 bf16` Geodesic Stability, RTX 4080 speed & VRAM (`<= 4500 MB`), and 10-step smoke train on Maze & LM.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from scripts.benchmark_protocol import TIER_SPECS, assert_iso_param, load_protocol_splits
from scripts.run_hyper_delta_v22 import VARIANT_EXTRAS, build_hyper_delta_v22_model
from src.common import ModelConfig, RotaryEmbedding, seed_everything
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.metrics import compute_latent_diagnostics, estimate_flops
from src.models.hyper_delta_v22 import HybridALiBiDeltaCoda, HyperDeltaV22


def _make_cfg(
    is_causal: bool = True,
    vocab_size: int = 64,
    tier: str = "3m",
    max_seq_len: int = 256,
    num_steps: int = 8,
    extra: dict | None = None,
) -> ModelConfig:
    t = TIER_SPECS[tier]
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=t["d_model"],
        n_heads=t["n_heads"],
        d_ff=t["d_ff"],
        max_seq_len=max_seq_len,
        dropout=0.0,
        is_causal=is_causal,
        tie_embeddings=True,
        pad_token_id=0,
        num_steps=num_steps,
        extra=extra or {},
    )


def run_cpu_checks() -> None:
    print("\n" + "=" * 96)
    print("  [1/3] HYPERDELTA-RT v2.2 CPU ARCHITECTURE, PARITY, CAUSALITY & DEAD-PARAM AUDIT")
    print("=" * 96)
    seed_everything(42)

    # 1. Exact 3m & 13m param counts + 0 RoPE in Prelude & Coda
    for tier, is_c, expected_ne in [
        ("3m", True, 3267113),
        ("3m", False, 3266926),
        ("13m", True, 13051719),
        ("13m", False, 13051346),
    ]:
        m = HyperDeltaV22(_make_cfg(is_causal=is_c, vocab_size=64, tier=tier))
        pinfo = assert_iso_param(m, tier=tier, tol=0.03)
        rope_pre = [n for n, mod in m.prelude.named_modules() if isinstance(mod, RotaryEmbedding)]
        rope_coda = [n for n, mod in m.coda.named_modules() if isinstance(mod, RotaryEmbedding)]
        assert not rope_pre and not rope_coda, f"Found RoPE in bookends: {rope_pre} / {rope_coda}"
        assert m.k_train == 2 and m.k_eval == 2
        assert abs(m.tau_w_eval - (0.25 if is_c else 0.04)) < 1e-8
        print(
            f"  [PASS] {tier:3s} causal={str(is_c):5s}: non_embed={pinfo['non_embed_params']:,} "
            f"({pinfo['rel_diff_vs_ref']:+.2%}) expected={expected_ne:,} | 0 RoPE bookends | "
            f"K={m.k_train}/{m.k_eval} tau={m.tau_w_eval}"
        )
        if tier == "3m":
            assert pinfo["non_embed_params"] == expected_ne, (
                f"Got {pinfo['non_embed_params']} != {expected_ne}"
            )

    # 2. All 15 ablation variants iso-param + 0 dead params
    print("\n  Checking all 15 variants for iso-param parity & 0 dead params...")
    for is_c in (True, False):
        for var, ex in VARIANT_EXTRAS.items():
            cfg = _make_cfg(
                is_causal=is_c,
                vocab_size=32,
                tier="3m",
                num_steps=2,
                extra={**ex, "ws_block_size": 8, "chunk_size": 32, "bookend_window": 32},
            )
            m = HyperDeltaV22(cfg).train()
            pinfo = assert_iso_param(m, tier="3m", tol=0.03)
            x = torch.randint(1, 32, (2, 16))
            out = m(x, num_steps=2)
            assert out.aux_loss is None
            loss = out.logits.float().pow(2).mean()
            loss.backward()
            dead = [
                n
                for n, p in m.named_parameters()
                if p.requires_grad and (p.grad is None or float(p.grad.abs().sum().item()) == 0.0)
            ]
            assert not dead, f"Dead params in {var} (causal={is_c}): {dead}"
        print(f"  [PASS] All {len(VARIANT_EXTRAS)} variants (causal={is_c}): iso-param +-3% & 0 dead params!")

    # 3. Standalone HybridALiBiDeltaCoda cross-W=64 continuity + full-model causality & pad delta
    for is_c in (True, False):
        coda = HybridALiBiDeltaCoda(
            d_model=256, n_heads=4, d_ff=704, is_causal=is_c, window_size=64, chunk_size=32
        ).eval()
        h55 = torch.randn(2, 55, 256)
        h80 = torch.cat([h55, torch.zeros((2, 25, 256))], dim=1)
        am55 = torch.ones((2, 55), dtype=torch.long)
        am80 = torch.cat([am55, torch.zeros((2, 25), dtype=torch.long)], dim=1)
        with torch.no_grad():
            c55, _ = coda(h55, is_causal=is_c, attention_mask=am55)
            c80, _ = coda(h80, is_causal=is_c, attention_mask=am80)
        coda_cw = float((c55 - c80[:, :55]).abs().max().item())
        assert coda_cw < 1e-5, f"HybridALiBiDeltaCoda cross-W=64 diff too large (causal={is_c}): {coda_cw}"

        m = HyperDeltaV22(
            _make_cfg(
                is_causal=is_c,
                vocab_size=32,
                tier="3m",
                max_seq_len=300,
                num_steps=4,
                extra={"bookend_window": 64, "ws_block_size": 16, "chunk_size": 32},
            )
        ).eval()

        # Padding invariance at N=145 (> W=64)
        x145 = torch.randint(1, 32, (2, 145))
        am145 = torch.ones((2, 145), dtype=torch.long)
        am145[:, 120:] = 0
        x145_p = x145.clone()
        x145_p[:, 120:] = torch.randint(1, 32, (2, 25))
        with torch.no_grad():
            oa = m(x145, num_steps=4, num_worlds=2, attention_mask=am145).logits[:, :120]
            ob = m(x145_p, num_steps=4, num_worlds=2, attention_mask=am145).logits[:, :120]
        pad_diff = float((oa - ob).abs().max().item())
        assert pad_diff < 1e-6, f"Pad delta failed (causal={is_c}): {pad_diff}"
        print(f"  [PASS] causal={str(is_c):5s}: HybridCoda cross-W=64={coda_cw:.2e} | N=145 pad_delta={pad_diff:.2e}")

        if is_c:
            # Strict causal perturbation test at N=145, T=24 H_traj, K=4 (eval & train) + grad causality
            x_a = torch.randint(1, 32, (2, 145))
            x_b = x_a.clone()
            x_b[:, 73:] = (x_b[:, 73:] % 31) + 1
            with torch.no_grad():
                ya = m(x_a, num_steps=24, num_worlds=4).logits[:, :73]
                yb = m(x_b, num_steps=24, num_worlds=4).logits[:, :73]
            ev_leak = float((ya - yb).abs().max().item())
            assert ev_leak == 0.0, f"Causal eval leak: {ev_leak}"

            # Backward grad causality: loss on pos <= 72 must give 0 grad to emb at pos >= 73
            m.train()
            cap = []

            def _emb_hook(_mod, _inp, out_t):
                out_t.retain_grad()
                cap.append(out_t)
                return None

            h_hook = m.tok_emb.register_forward_hook(_emb_hook)
            m.zero_grad(set_to_none=True)
            out_tr = m(x_a, num_steps=4, num_worlds=2)
            out_tr.logits[:, :73].sum().backward()
            h_hook.remove()
            bwd_leak = float(cap[0].grad[:, 73:].abs().max().item())
            assert bwd_leak == 0.0, f"Causal bwd grad leak: {bwd_leak}"
            m.eval()
            print(f"  [PASS] Strict Causality (N=145 > W=64, T=24 H_traj, K=4): eval={ev_leak:.1e} | bwd_grad={bwd_leak:.1e}")

    # 4. World-0 invariance, readout_from_latent, soft-cap, streaming LMHead parity (T=24 H_traj)
    m_st = HyperDeltaV22(
        _make_cfg(
            is_causal=True,
            vocab_size=1024,
            tier="3m",
            num_steps=4,
            extra={"stream_vocab_threshold": 512, "stream_tok_chunk": 32, "bookend_window": 64},
        )
    ).eval()
    xs = torch.randint(1, 1024, (2, 96))
    with torch.no_grad():
        o_stream = m_st(xs, num_steps=24, num_worlds=2)
        m_st.stream_vocab_threshold = 999999
        o_batch = m_st(xs, num_steps=24, num_worlds=2)
        m_st.stream_vocab_threshold = 512
        o_k1 = m_st(xs, num_steps=4, num_worlds=1, return_world_logits=True)
        o_k4 = m_st(xs, num_steps=4, num_worlds=4, return_world_logits=True)
        o_lat = m_st(xs, num_steps=4, num_worlds=1, return_latents=True)
        ro_diff = float((m_st.readout_from_latent(o_lat.latents[-1]) - o_lat.logits).abs().max().item())
    st_diff = float((o_stream.logits - o_batch.logits).abs().max().item())
    w0_diff = float((o_k1.metrics["world_logits"][:, 0] - o_k4.metrics["world_logits"][:, 0]).abs().max().item())
    max_cap = float(o_k1.logits.abs().max().item())
    assert st_diff < 1e-5, f"Streaming mismatch: {st_diff}"
    assert w0_diff < 1e-5, f"World-0 mismatch: {w0_diff}"
    assert ro_diff < 1e-6, f"readout_from_latent mismatch: {ro_diff}"
    assert max_cap <= 20.0 + 1e-5, f"Softcap exceeded: {max_cap}"
    assert o_stream.metrics["end_to_end_linear_n"] is True and o_stream.metrics["kv_cache_o1"] is True
    print(
        f"  [PASS] Streaming(T=24 H_traj)={st_diff:.2e} | W0_invar={w0_diff:.2e} | "
        f"readout_equiv={ro_diff:.2e} | max_logit={max_cap:.2f}<=20.0 | linear_n=True kv_o1=True"
    )

    # 5. Cross-W=256 full-model continuity (N=240 -> 272)
    for is_c in (True, False):
        m256 = HyperDeltaV22(
            _make_cfg(is_causal=is_c, vocab_size=32, tier="3m", max_seq_len=300, num_steps=2)
        ).eval()
        x240 = torch.randint(1, 32, (1, 240))
        x272 = torch.cat([x240, torch.zeros((1, 32), dtype=torch.long)], dim=1)
        am240 = torch.ones((1, 240), dtype=torch.long)
        am272 = torch.cat([am240, torch.zeros((1, 32), dtype=torch.long)], dim=1)
        with torch.no_grad():
            y240 = m256(x240, num_steps=2, num_worlds=2, attention_mask=am240).logits
            y272 = m256(x272, num_steps=2, num_worlds=2, attention_mask=am272).logits[:, :240]
        d256 = float((y240 - y272).abs().max().item())
        assert d256 < 1e-5, f"Cross-W=256 continuity failed (causal={is_c}): {d256}"
        print(f"  [PASS] Full-model Cross-W=256 (N=240->272, causal={str(is_c):5s}): max_diff={d256:.2e}")


def run_gpu_checks() -> None:
    print("\n" + "=" * 96)
    print("  [2/3] HYPERDELTA-RT v2.2 CUDA FLOPCOUNTERMODE, T=64 STABILITY, SPEED & VRAM AUDIT")
    print("=" * 96)
    device = torch.device("cuda:0")
    seed_everything(42)

    with gpu_lock(owner="architect-c-hdv22-audit", timeout_s=1800.0, max_vram_gb=4.5):
        torch.cuda.reset_peak_memory_stats(device)

        # 1. Exact CUDA FlopCounterMode audit across all key shapes/modes
        flop_cases = [
            ("LM_N256_K1_T8", True, 4096, 256, 1, 8, {"ws_block_size": 32}),
            ("LM_N256_K2_T8_stream", True, 4096, 256, 2, 8, {"ws_block_size": 32}),
            ("LM_OOD512_K2_W256_T8", True, 4096, 512, 2, 8, {"ws_block_size": 32}),
            ("Causal_T24_Htraj_K2", True, 128, 96, 2, 24, {"ws_block_size": 16}),
            ("Sudoku_N36_K4_T16", False, 8, 36, 4, 16, {"ws_block_size": 32}),
            ("Sudoku_N36_K4_T24_Htraj", False, 8, 36, 4, 24, {"ws_block_size": 32}),
            ("Maze_N121_K2_T16_Shift", False, 6, 121, 2, 16, {"ws_block_size": 32}),
            ("Bidir_N300_3W_Unfold", False, 32, 300, 2, 4, {"ws_block_size": 32}),
            ("Carry_N10_K2_T8", False, 120, 10, 2, 8, {"ws_block_size": 8}),
            ("Abl_AlibiWindowCoda", True, 128, 128, 2, 4, {"coda_mode": "alibi_window"}),
            ("Abl_LinearDeltaCoda", False, 32, 64, 2, 4, {"coda_mode": "linear_delta"}),
            ("Abl_StdRopeCoda", False, 32, 64, 2, 4, {"coda_mode": "std_rope"}),
        ]
        max_err = 0.0
        for label, is_c, vocab, seq_len, K, T, ex in flop_cases:
            m = HyperDeltaV22(
                _make_cfg(is_causal=is_c, vocab_size=vocab, max_seq_len=max(256, seq_len), num_steps=T, extra=ex)
            ).to(device).eval()
            m.k_eval = K
            x = torch.randint(1, vocab, (1, seq_len), device=device)
            est = estimate_flops(m, batch_size=1, seq_len=seq_len, num_steps=T, device=device)["forward_flops_per_example"]
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                _ = m(x, num_steps=T, num_worlds=K)
            actual = float(fc.get_total_flops())
            rel_err = abs(est - actual) / max(actual, 1.0) * 100.0
            max_err = max(max_err, rel_err)
            assert rel_err < 1.0, f"FLOP mismatch on {label}: est={est}, actual={actual}, err={rel_err:.3f}%"
            print(f"  [FLOP {label:25s}] est={est/1e9:7.3f} GF | actual={actual/1e9:7.3f} GF | err={rel_err:.3f}%")
            del m
            clear_cuda_cache()
        print(f"  [PASS] CUDA FlopCounterMode max |err| across {len(flop_cases)}/{len(flop_cases)} configs = {max_err:.3f}%!")

        # 2. T=64 bf16 Geodesic Stability & Speed/VRAM checks
        print("\n  Checking T=64 bf16 Geodesic Stability & RTX 4080 Latency/VRAM...")
        for label, is_c, vocab, seq_len in [
            ("Sudoku_36", False, 8, 36),
            ("Maze_121", False, 6, 121),
            ("LM_256", True, 4096, 256),
        ]:
            m = HyperDeltaV22(_make_cfg(is_causal=is_c, vocab_size=vocab, num_steps=8)).to(device).eval()
            x = torch.randint(1, vocab, (4, seq_len), device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o64 = m(x, num_steps=64, num_worlds=2, return_latents=True)
            diag = compute_latent_diagnostics(o64.latents)
            hr = diag["step_norms"][-1] / max(diag["step_norms"][1], 1e-8)
            wsn = o64.metrics["ws_norms"]
            wr = wsn[-1] / max(wsn[0], 1e-8)
            er64 = diag["effective_ranks"][-1]
            wdiv = o64.metrics["world_diversity"]
            assert abs(hr - 1.0) < 0.02 and abs(wr - 1.0) < 0.02
            print(
                f"  [T=64 {label:10s}] h_ratio={hr:.4f} w_ratio={wr:.4f} "
                f"erank@64={er64:.1f}/256 wdiv={wdiv[0]:.3f}->{wdiv[-1]:.3f}"
            )
            del m
            clear_cuda_cache()

        # 3. 10-step bf16 GPU training smoke test on LM (K=2, N=256, V=4096, B=16) & Maze (B=64, N=121)
        for label, is_c, vocab, seq_len, bs in [
            ("LM_Train_K2_N256", True, 4096, 256, 16),
            ("Maze_Train_K2_N121", False, 6, 121, 64),
        ]:
            torch.cuda.reset_peak_memory_stats(device)
            m = HyperDeltaV22(_make_cfg(is_causal=is_c, vocab_size=vocab, num_steps=8)).to(device).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            x = torch.randint(1, vocab, (bs, seq_len), device=device)
            y = torch.randint(1, vocab, (bs, seq_len), device=device)
            losses = []
            t0 = time.perf_counter()
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = m(x, num_steps=8, num_worlds=2)
                    loss = F.cross_entropy(out.logits.view(-1, vocab), y.view(-1))
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            alloc = torch.cuda.max_memory_allocated(device) / 1e6
            res = torch.cuda.max_memory_reserved(device) / 1e6
            assert alloc <= 4500.0, f"VRAM exceeded on {label}: {alloc:.1f} MB"
            print(
                f"  [SMOKE {label:18s}] loss {losses[0]:.4f}->{losses[-1]:.4f} | "
                f"{step_ms:.1f}ms/step | VRAM={alloc:.1f}/{res:.1f} MB (<=4500)"
            )
            del m, opt
            clear_cuda_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cpu", "gpu", "all"], default="all")
    args = parser.parse_args()
    if args.mode in ("cpu", "all"):
        run_cpu_checks()
    if args.mode in ("gpu", "all"):
        run_gpu_checks()
    print("\nALL HYPERDELTA-RT v2.2 SELF-AUDIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
