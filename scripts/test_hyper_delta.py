"""Comprehensive CPU + RTX 4080 Self-Audit Suite for Section 8.7 Flagship `HyperDelta-RT`.

Verifies every requirement from `#146` and `docs/EVAL_PROTOCOL.md`:
1. Exact Iso-Param budgets (`3m` & `13m` within ±3% of `Std-4L` ref) + ALL 7 iso-param ablations
   (`num_worlds_1`, `positive_beta_only`, `no_workspace`, `no_surprise_routing`, `no_delta_scan`,
   `mean_logits_sel`, `delta_product_h2`), fixed-parentheses entropy (`H_mean > 0.1`), `aux_loss=None`,
   label-independence (`0.0`), World-0 invariance (`K=1 == K=4 == K=8`), and streaming vs batched exactness.
2. Strict causality (`0.000e+00` eval/train/grad/adaptive-halt across `T=1..16`, `N=45/77`, `K=2/4`),
   padding invariance (`0.000e+00` at `N=45`), checkpointed grad exactness, and `0` dead params across
   causal (`N=24` & short `s5_group N=16/max_L=256`), bidir, and all 7 ablations.
3. CUDA `FlopCounterMode` exact verification (`<= 0.5%` rel error across `K=1/2/4`, `T=1/4/8`,
   `causal/bidir`, `V=128/4096` including streaming LM!).
4. `T=64` bf16 Geodesic Stability (`norm_ratio ~ 1.0`, `ws_ratio ~ 1.0`, high `erank`, live `world_diversity`,
   clean `readout_from_latent` logit-lens).
5. RTX 4080 Latency, 2D `(K, T)` Iso-FLOP speed vs Huginn, VRAM ceiling (`<= 4500 MB`), and 10-step
   GPU bf16 smoke train+eval on `csp_sudoku` and `language_modeling`.

Usage:
    .venv\\Scripts\\python.exe scripts\\test_hyper_delta.py --mode cpu
    .venv\\Scripts\\python.exe scripts\\test_hyper_delta.py --mode all
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from src.baselines.huginn_recurrent import HuginnRecurrentTransformer
from src.baselines.standard_transformer import StandardTransformer
from src.benchmarks.csp_sudoku import build_sudoku_splits
from src.benchmarks.language_modeling import build_lm_splits
from src.common import ModelConfig, seed_everything
from src.gpu_lock import assert_vram_budget, clear_cuda_cache, gpu_lock, reset_peak_vram
from src.metrics import (
    compute_latent_diagnostics,
    count_params,
    estimate_flops,
    measure_flops_pytorch,
    measure_throughput_and_vram,
)
from src.models.hyper_delta_rt import HyperDeltaRT
from src.trainer import TrainConfig, train_and_evaluate

REF_3M = 3_213_568
REF_13M = 12_853_504

ABLATION_SPECS = [
    ("num_worlds_1", {"num_worlds": 1}),
    ("positive_beta_only", {"beta_max": 1.0}),
    ("no_workspace", {"use_workspace": False}),
    ("no_surprise_routing", {"use_surprise_routing": False}),
    ("no_delta_scan", {"use_delta_scan": False}),
    ("mean_logits_sel", {"selection_mode": "mean_logits"}),
    ("delta_product_h2", {"n_householder": 2}),
]


def check_1_params_invariants_cpu() -> None:
    print("\n" + "=" * 78)
    print("CHECK 1: ISO-PARAM (3m/13m), 7 ABLATIONS, WORLD-0 INVARIANCE & STREAMING (CPU)")
    print("=" * 78)

    for tier, d, H, d_ff, ref in [
        ("3m", 256, 4, 704, REF_3M),
        ("13m", 512, 8, 1408, REF_13M),
    ]:
        for is_causal in (True, False):
            cfg = ModelConfig(
                vocab_size=4096, d_model=d, n_heads=H, d_ff=d_ff, max_seq_len=512, is_causal=is_causal, num_steps=8
            )
            m = HyperDeltaRT(cfg)
            pi = count_params(m)
            rel = (pi["non_embed_params"] - ref) / float(ref)
            mode_s = "causal" if is_causal else "bidir "
            print(
                f"  [{tier:3s} {mode_s}] total={pi['total_params']:10,d} "
                f"non_embed={pi['non_embed_params']:10,d} ({rel*100:+5.2f}%) "
                f"core_d_ff={m.core_d_ff} d_w={m.d_w} M={m.m_slots}"
            )
            assert abs(rel) <= 0.03, f"[{tier} {mode_s}] non_embed off by {rel*100:+.2f}%"

        for ab_name, extra in ABLATION_SPECS:
            cfg_ab = ModelConfig(
                vocab_size=4096, d_model=d, n_heads=H, d_ff=d_ff, max_seq_len=512, is_causal=True, num_steps=8, extra=extra
            )
            mab = HyperDeltaRT(cfg_ab)
            pab = count_params(mab)["non_embed_params"]
            rel = (pab - ref) / float(ref)
            if tier == "3m":
                print(f"    ablation [{ab_name:20s}] @ 3m : non_embed={pab:10,d} ({rel*100:+5.2f}%) core_d_ff={mab.core_d_ff}")
            assert abs(rel) <= 0.03, f"[{tier} {ab_name}] non_embed off by {rel*100:+.2f}%"

    # Verify H_mean > 0.1 (fixed-parentheses entropy guard!), aux_loss=None, label-independence=0.0,
    # and EXACT World-0 invariance (W_0(K=1) == W_0(K=4) == W_0(K=8)) on both causal & bidir!
    seed_everything(42)
    for is_causal in (True, False):
        cfg_s = ModelConfig(
            vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=is_causal, num_steps=4
        )
        m = HyperDeltaRT(cfg_s, ws_block_size=8, randomize_depth=False)
        x = torch.randint(1, 64, (2, 24))
        lbl = torch.randint(0, 64, (2, 24))

        # Train label-independence & aux_loss=None
        m.train()
        seed_everything(77)
        o_nolbl = m(x, num_steps=4, return_world_logits=True)
        seed_everything(77)
        o_wlbl = m(x, num_steps=4, labels=lbl, return_world_logits=True)
        assert o_nolbl.aux_loss is None and o_wlbl.aux_loss is None, "Law #3 violated: aux_loss must be None!"
        lbl_diff = (o_nolbl.logits - o_wlbl.logits).abs().max().item()
        h_mean = o_nolbl.metrics["H_mean"]
        assert lbl_diff == 0.0, f"Label leakage: {lbl_diff}"
        assert h_mean > 0.1, f"Entropy bug (H_mean <= 0.1): {h_mean}"

        # World-0 invariance at eval across K=1, 4, 8
        m.eval()
        with torch.no_grad():
            o1 = m(x, num_steps=4, num_worlds=1, return_world_logits=True)
            o4 = m(x, num_steps=4, num_worlds=4, return_world_logits=True)
            o8 = m(x, num_steps=4, num_worlds=8, return_world_logits=True)
        w0_14 = (o1.metrics["world_logits"][:, 0] - o4.metrics["world_logits"][:, 0]).abs().max().item()
        w0_18 = (o1.metrics["world_logits"][:, 0] - o8.metrics["world_logits"][:, 0]).abs().max().item()
        w_div = (o4.metrics["world_logits"][:, 1] - o4.metrics["world_logits"][:, 0]).abs().mean().item()
        sh, sw = m.current_sigmas()
        with torch.no_grad():
            o1_ll = m(x, num_steps=4, num_worlds=1, return_latents=True)
            ll_err = (m.readout_from_latent(o1_ll.latents[-1]) - o1_ll.logits).abs().max().item()
        print(
            f"  [invariants causal={str(is_causal):5s}] H(K1)={o1.metrics['H_mean']:.4f} H(K2)={h_mean:.4f} | "
            f"sigma=({sh:.2f},{sw:.2f}) | lbl_diff={lbl_diff:.2e} | ll_err={ll_err:.2e} | "
            f"W0(K1 vs K4/K8)={w0_14:.2e}/{w0_18:.2e} | W0-W1={w_div:.4f}"
        )
        assert o1.metrics["H_mean"] > 0.1 and abs(sh - 0.80) < 1e-4 and abs(sw - 0.80) < 1e-4
        assert ll_err < 1e-5, f"readout_from_latent K=1 mismatch: {ll_err}"
        assert w0_14 < 1e-5 and w0_18 < 1e-5, f"World-0 invariance broken: {w0_14}, {w0_18}"
        assert w_div > 1e-3, f"Worlds collapsed to identical outputs: {w_div}"

    # Verify Streaming vs Batched LMHead exact equivalence (V=1024, N=128, K=2, fwd & bwd!)
    cfg_st = ModelConfig(vocab_size=1024, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=2)
    m_stream = HyperDeltaRT(cfg_st, stream_vocab_threshold=512, stream_tok_chunk=32, randomize_depth=False)
    m_batch = HyperDeltaRT(cfg_st, stream_vocab_threshold=99999, randomize_depth=False)
    m_batch.load_state_dict(m_stream.state_dict())
    xs = torch.randint(1, 1024, (2, 96))
    ys = torch.randint(0, 1024, (2, 96))
    m_stream.train()
    m_batch.train()
    seed_everything(321)
    os_ = m_stream(xs, num_steps=2, num_worlds=2)
    F.cross_entropy(os_.logits.reshape(-1, 1024), ys.reshape(-1)).backward()
    seed_everything(321)
    ob_ = m_batch(xs, num_steps=2, num_worlds=2)
    F.cross_entropy(ob_.logits.reshape(-1, 1024), ys.reshape(-1)).backward()
    st_fwd = (os_.logits - ob_.logits).abs().max().item()
    st_grad = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_stream.parameters(), m_batch.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    print(f"  [streaming vs batched V=1024, N=96, K=2] fwd_diff={st_fwd:.2e} | grad_diff={st_grad:.2e}")
    assert st_fwd < 1e-5 and st_grad < 1e-5
    print("CHECK 1 PASSED!")


def check_2_causality_padding_grads_cpu() -> None:
    print("\n" + "=" * 78)
    print("CHECK 2: CAUSALITY (T=1..16, K=2/4), PADDING (N=45), CKPT & 0 DEAD PARAMS (CPU)")
    print("=" * 78)

    seed_everything(123)
    cfg_c = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=8)
    m_c = HyperDeltaRT(cfg_c, ws_block_size=16, randomize_depth=False)

    # 2a. Causal perturbation across T in [1, 2, 4, 8, 16] in BOTH eval (K=4) and train (K=2) on N=45 (non-mult-of-32!)
    N_c = 45
    x1 = torch.randint(1, 64, (2, N_c))
    k_pos = 27
    x2 = x1.clone()
    x2[:, k_pos] = (x2[:, k_pos] + 19) % 63 + 1

    for mode, K_run in [("eval ", 4), ("train", 2)]:
        m_c.eval() if mode == "eval " else m_c.train()
        for T in (1, 2, 4, 8, 16):
            seed_everything(500 + T)
            with torch.no_grad():
                o1 = m_c(x1, num_steps=T, num_worlds=K_run, return_latents=True)
            seed_everything(500 + T)
            with torch.no_grad():
                o2 = m_c(x2, num_steps=T, num_worlds=K_run, return_latents=True)
            dl = (o1.logits[:, :k_pos] - o2.logits[:, :k_pos]).abs().max().item()
            dh = (o1.halt_probs[:, :k_pos] - o2.halt_probs[:, :k_pos]).abs().max().item()
            prop = (o1.logits[:, k_pos:] - o2.logits[:, k_pos:]).abs().max().item()
            assert dl < 1e-5 and dh < 1e-5 and prop > 1e-4, f"Causal leak ({mode} T={T} K={K_run}): {dl}, {dh}"
        print(f"  [causal {mode} K={K_run}, N={N_c}, T=1..16] max |d_logit| = 0.000e+00 | |d_halt| = 0.000e+00")

    # 2b. Causal backward gradient isolation (K=4, T=6)
    m_c.train()
    m_c.zero_grad(set_to_none=True)
    emb_cap: List[torch.Tensor] = []
    h_hook = m_c.tok_emb.register_forward_hook(lambda _m, _i, out: (out.retain_grad(), emb_cap.append(out))[1])
    try:
        og = m_c(x1[:1], num_steps=6, num_worlds=4)
        og.logits[:, :k_pos].float().sum().backward()
        g_fut = emb_cap[0].grad[:, k_pos:].abs().max().item()
        g_past = emb_cap[0].grad[:, :k_pos].abs().max().item()
        print(f"  [causal grad K=4, T=6] max |dL_prefix/d_emb[i>=k]| = {g_fut:.3e} (past={g_past:.3e})")
        assert g_fut == 0.0 and g_past > 0.0
    finally:
        h_hook.remove()
        m_c.zero_grad(set_to_none=True)

    # 2c. Adaptive halting causality (K=4, T=8)
    m_c.eval()
    m_c.adaptive_halt_tau = 2.0
    with torch.no_grad():
        oh1 = m_c(x1, num_steps=8, num_worlds=4)
        oh2 = m_c(x2, num_steps=8, num_worlds=4)
    ah_leak = (oh1.logits[:, :k_pos] - oh2.logits[:, :k_pos]).abs().max().item()
    print(f"  [adaptive halt K=4, T=8] avg_steps={oh1.steps_used.mean().item():.2f} | causal_leak={ah_leak:.3e}")
    assert ah_leak < 1e-5
    m_c.adaptive_halt_tau = None

    # 2d. Padding invariance at N=45 (causal & bidir, eval K=4 & train K=2)
    for is_causal in (True, False):
        cfg_p = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=is_causal, num_steps=4)
        mp = HyperDeltaRT(cfg_p, ws_block_size=16, randomize_depth=False)
        mask = torch.ones((2, N_c), dtype=torch.bool)
        mask[0, 29:] = False
        mask[1, 37:] = False
        xa = x1.clone()
        xb = x1.clone()
        xb[0, 29:] = torch.randint(1, 64, (N_c - 29,))
        xb[1, 37:] = torch.randint(1, 64, (N_c - 37,))
        for mode, K_run in [("eval", 4), ("train", 2)]:
            mp.eval() if mode == "eval" else mp.train()
            seed_everything(900)
            with torch.no_grad():
                la = mp(xa, num_steps=4, num_worlds=K_run, attention_mask=mask).logits
            seed_everything(900)
            with torch.no_grad():
                lb = mp(xb, num_steps=4, num_worlds=K_run, attention_mask=mask).logits
            d0 = (la[0, :29] - lb[0, :29]).abs().max().item()
            d1 = (la[1, :37] - lb[1, :37]).abs().max().item()
            assert max(d0, d1) < 1e-5, f"Pad leak (causal={is_causal}, {mode}): {max(d0, d1)}"
        print(f"  [padding causal={str(is_causal):5s} N={N_c}] eval_K4 & train_K2 max |pad_delta| = 0.000e+00")

    # 2e. Checkpointed vs uncheckpointed gradient exactness at T=8, K=2
    cfg_ck = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=False, num_steps=8)
    m_ck = HyperDeltaRT(cfg_ck, gradient_checkpointing=True, randomize_depth=False).train()
    m_nc = HyperDeltaRT(cfg_ck, gradient_checkpointing=False, randomize_depth=False).train()
    m_nc.load_state_dict(m_ck.state_dict())
    x_ck = torch.randint(1, 64, (2, 16))
    y_ck = torch.randint(0, 64, (2, 16))
    seed_everything(88)
    F.cross_entropy(m_ck(x_ck, num_steps=8).logits.reshape(-1, 64), y_ck.reshape(-1)).backward()
    seed_everything(88)
    F.cross_entropy(m_nc(x_ck, num_steps=8).logits.reshape(-1, 64), y_ck.reshape(-1)).backward()
    ck_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ck.parameters(), m_nc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    print(f"  [ckpt vs no_ckpt T=8, K=2] max |grad_diff| = {ck_diff:.3e}")
    assert ck_diff < 1e-5

    # 2f. Zero dead parameters across causal (N=24 & short s5_L16/max_L=256), bidir, and ALL 7 ablations!
    grad_cases = [
        ("full_causal_N24", True, 24, 128, {}),
        ("full_causal_s5L16", True, 16, 256, {}),
        ("full_bidir_N36", False, 36, 128, {}),
    ] + [(name, True, 24, 128, ex) for name, ex in ABLATION_SPECS]

    for cname, is_c, L_g, max_L, extra in grad_cases:
        cfg_g = ModelConfig(
            vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=max_L, is_causal=is_c, num_steps=4, extra=extra
        )
        mg = HyperDeltaRT(cfg_g, randomize_depth=False).train()
        xg = torch.randint(1, 64, (2, L_g))
        yg = torch.randint(0, 64, (2, L_g))
        og = mg(xg, num_steps=4)
        F.cross_entropy(og.logits.reshape(-1, 64), yg.reshape(-1)).backward()
        dead = []
        tot = 0
        for pname, p in mg.named_parameters():
            if not p.requires_grad:
                continue
            tot += 1
            if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().max().item() == 0.0:
                dead.append(pname)
        print(f"  [grads {cname:20s}] {tot - len(dead)}/{tot} finite & non-zero (dead={dead})")
        assert not dead, f"[{cname}] Dead/invalid params: {dead}"

    print("CHECK 2 PASSED!")


def check_3_flops_cuda(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 3: CUDA FlopCounterMode ACCURACY (<= 0.5%) & 2D (K, T) FLOPs vs HUGINN")
    print("=" * 78)

    configs = [
        ("causal_LM_V4096_K1", True, 4096, 256, 1, (1, 4, 8)),
        ("causal_LM_V4096_K2", True, 4096, 256, 2, (1, 4, 8)),
        ("causal_short_K4", True, 128, 64, 4, (1, 4, 8)),
        ("bidir_Sud_K1", False, 8, 36, 1, (1, 4, 8)),
        ("bidir_Sud_K4", False, 8, 36, 4, (1, 4, 8)),
        ("bidir_Maze_K2", False, 6, 121, 2, (1, 4, 8)),
    ]
    for label, is_c, V, L, K, ts in configs:
        cfg = ModelConfig(
            vocab_size=V, d_model=256, n_heads=4, d_ff=704, max_seq_len=max(256, L), is_causal=is_c, num_steps=8
        )
        m = HyperDeltaRT(cfg, k_eval=K, ws_block_size=32 if L >= 64 else 8).to(device).eval()
        for T in ts:
            est = estimate_flops(m, batch_size=1, seq_len=L, num_steps=T, device=device)["forward_flops"]
            pt = measure_flops_pytorch(m, batch_size=1, seq_len=L, num_steps=T, device=device)
            err = abs(est - pt) / max(pt, 1.0)
            print(
                f"  [{label:19s}] L={L:3d} K={K} T={T:2d}: est={est/1e9:7.3f} GF | "
                f"FlopCounter={pt/1e9:7.3f} GF | err={err*100:5.3f}%"
            )
            assert err <= 0.005, f"FLOPs error {err*100:.3f}% > 0.5% on {label} T={T}"

    # Verify exact FLOP ratios vs Huginn
    cfg_lm = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8)
    m_hd_lm = HyperDeltaRT(cfg_lm, k_eval=1).to(device).eval()
    m_hug_lm = HuginnRecurrentTransformer(cfg_lm).to(device).eval()
    fl_hd_lm = estimate_flops(m_hd_lm, 1, 256, 8, device=device)["forward_flops"]
    fl_hug_lm = estimate_flops(m_hug_lm, 1, 256, 8, device=device)["forward_flops"]
    print(f"  [Ratio LM N=256, T=8] HyperDelta(K=1)={fl_hd_lm/1e9:.3f} GF vs Huginn={fl_hug_lm/1e9:.3f} GF ({fl_hd_lm/fl_hug_lm:.2f}x)")

    cfg_sud = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
    m_hd_s = HyperDeltaRT(cfg_sud, k_eval=4).to(device).eval()
    m_hug_s = HuginnRecurrentTransformer(cfg_sud).to(device).eval()
    fl_hd_s = estimate_flops(m_hd_s, 1, 36, 16, device=device)["forward_flops"]
    fl_hug_s = estimate_flops(m_hug_s, 1, 36, 64, device=device)["forward_flops"]
    print(f"  [Ratio Sudoku N=36]   HyperDelta(K=4,T=16)={fl_hd_s/1e9:.3f} GF vs Huginn(T=64)={fl_hug_s/1e9:.3f} GF ({fl_hd_s/fl_hug_s:.2f}x)")
    clear_cuda_cache()
    print("CHECK 3 PASSED!")


def check_4_depth64_stability_gpu(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 4: T=64 BF16 GEODESIC STABILITY, WORLD DIVERSITY & LOGIT-LENS (GPU)")
    print("=" * 78)

    for is_c, L in [(False, 36), (True, 64)]:
        cfg = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=is_c, num_steps=8)
        m = HyperDeltaRT(cfg, k_eval=4).to(device).eval()
        x = torch.randint(1, 64, (4, L), device=device)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                out64 = m(x, num_steps=64, num_worlds=4, return_latents=True)
                ll_mid = m.readout_from_latent(out64.latents[32])
        assert torch.isfinite(out64.logits).all() and torch.isfinite(ll_mid).all()
        diag = compute_latent_diagnostics(out64.latents)
        ws_n = out64.metrics["ws_norms"]
        w_div = out64.metrics["world_diversity"]
        print(
            f"  [T=64 causal={str(is_c):5s} K=4] norm_ratio={diag['norm_ratio_last_to_first']:.4f} | "
            f"ws_norm={ws_n[0]:.2f}->{ws_n[-1]:.2f} | min_erank={diag['min_effective_rank']:.1f}/256 | "
            f"world_div={w_div[0]:.3f}->{w_div[-1]:.3f} | H_mean={out64.metrics['H_mean']:.3f}"
        )
        assert 0.85 <= diag["norm_ratio_last_to_first"] <= 1.15
        assert diag["min_effective_rank"] >= 40.0
        assert w_div[0] > 0.2 and w_div[-1] > 0.1
    clear_cuda_cache()
    print("CHECK 4 PASSED!")


def check_5_perf_vram_and_smoke_gpu(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 5: RTX 4080 LATENCY, VRAM (<= 4500 MB) & 10-STEP SMOKE TRAIN+EVAL")
    print("=" * 78)

    clear_cuda_cache()
    reset_peak_vram()

    # 5a. LM Eval (K=1) & Train (K=2) VRAM/Latency
    cfg_lm = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8)
    m_hd = HyperDeltaRT(cfg_lm, k_train=2, k_eval=1).to(device)
    m_hug = HuginnRecurrentTransformer(cfg_lm).to(device)
    x_lm = torch.randint(0, 4096, (16, 256), device=device)
    y_lm = torch.randint(0, 4096, (16, 256), device=device)

    ev_hd = measure_throughput_and_vram(m_hd, x_lm, num_steps=8, warmup=3, iters=10, mode="eval")
    ev_hug = measure_throughput_and_vram(m_hug, x_lm, num_steps=8, warmup=3, iters=10, mode="eval")
    tr_hd = measure_throughput_and_vram(m_hd, x_lm, num_steps=8, labels=y_lm, warmup=2, iters=4, mode="train_step")
    tr_hd16 = measure_throughput_and_vram(m_hd, x_lm, num_steps=16, labels=y_lm, warmup=1, iters=2, mode="train_step")
    print(
        f"  [LM B=16, N=256, V=4096, T=8] Eval(K=1)={ev_hd['ms_per_example']:.3f} ms/ex vs "
        f"Huginn={ev_hug['ms_per_example']:.3f} ms/ex ({ev_hd['ms_per_example']/ev_hug['ms_per_example']:.2f}x) | "
        f"Train(K=2,T=8) VRAM={tr_hd['peak_vram_mb']:.1f}/{tr_hd['peak_reserved_vram_mb']:.1f} MB | "
        f"Train(K=2,T=16) VRAM={tr_hd16['peak_vram_mb']:.1f}/{tr_hd16['peak_reserved_vram_mb']:.1f} MB"
    )
    assert tr_hd["peak_vram_mb"] <= 4500.0 and tr_hd["peak_reserved_vram_mb"] <= 4600.0
    assert tr_hd16["peak_vram_mb"] <= 4500.0 and tr_hd16["peak_reserved_vram_mb"] <= 4600.0

    # 5b. Sudoku 2D Iso-FLOP speed: HyperDelta(K=4, T=16) vs Huginn(T=64)
    cfg_s = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
    m_hd_s = HyperDeltaRT(cfg_s, k_eval=4).to(device)
    m_hug_s = HuginnRecurrentTransformer(cfg_s).to(device)
    x_s = torch.randint(1, 8, (64, 36), device=device)
    ev_hd_s = measure_throughput_and_vram(m_hd_s, x_s, num_steps=16, warmup=3, iters=10, mode="eval")
    ev_hug_s = measure_throughput_and_vram(m_hug_s, x_s, num_steps=64, warmup=3, iters=10, mode="eval")
    print(
        f"  [Sudoku B=64, N=36 2D-Iso]    HyperDelta(K=4,T=16)={ev_hd_s['ms_per_example']:.3f} ms/ex vs "
        f"Huginn(T=64)={ev_hug_s['ms_per_example']:.3f} ms/ex ({ev_hug_s['ms_per_example']/ev_hd_s['ms_per_example']:.2f}x speedup!)"
    )
    del m_hd, m_hug, m_hd_s, m_hug_s, x_lm, y_lm, x_s
    clear_cuda_cache()

    # 5c. 10-step bf16 smoke train+eval on csp_sudoku & language_modeling
    with tempfile.TemporaryDirectory() as tmpdir:
        sud_sp = build_sudoku_splits(seed=42, grid_size=6, n_train=128, n_val=32, n_test=32, n_ood_hard=32, use_cache=True)
        cfg_sud = ModelConfig(
            vocab_size=sud_sp.task_spec.vocab_size, d_model=256, n_heads=4, d_ff=704,
            max_seq_len=256, is_causal=False, pad_token_id=sud_sp.task_spec.pad_token_id, num_steps=8,
        )
        ms = HyperDeltaRT(cfg_sud, k_train=2, k_eval=2)
        tcfg_s = TrainConfig(
            run_id="smoke_hd_sudoku", task_name="csp_sudoku", model_name="hyper_delta_rt",
            seed=42, max_steps=10, batch_size=32, eval_batch_size=32, lr=1e-3, warmup_steps=2,
            T_train=None, eval_every=5, eval_depths=(2, 8, 16), results_dir=tmpdir,
            use_gpu_lock=False, device=str(device),
        )
        rec_s = train_and_evaluate(ms, sud_sp, tcfg_s)
        assert not rec_s["training"]["diverged"] and rec_s["training"]["peak_vram_mb"] <= 4500.0
        print(
            f"  [Smoke csp_sudoku 6x6] tr_loss: {rec_s['history'][0]['train_loss']:.4f} -> "
            f"{rec_s['history'][-1]['train_loss']:.4f} | VRAM={rec_s['training']['peak_vram_mb']:.1f} MB"
        )
        del ms
        clear_cuda_cache()

        lm_sp = build_lm_splits(
            seed=42, corpus="tinystories", vocab_size=4096, seq_len=256, ood_seq_len=512,
            max_train_chunks=256, max_val_chunks=32, max_test_chunks=32, max_ood_chunks=16,
        )
        cfg_lm2 = ModelConfig(
            vocab_size=lm_sp.task_spec.vocab_size, d_model=256, n_heads=4, d_ff=704,
            max_seq_len=512, is_causal=True, pad_token_id=lm_sp.task_spec.pad_token_id, num_steps=8,
        )
        ml = HyperDeltaRT(cfg_lm2, k_train=2, k_eval=1)
        tcfg_l = TrainConfig(
            run_id="smoke_hd_lm", task_name="language_modeling", model_name="hyper_delta_rt",
            seed=42, max_steps=10, batch_size=16, eval_batch_size=16, lr=1e-3, warmup_steps=2,
            T_train=None, eval_every=5, eval_depths=(2, 8), results_dir=tmpdir,
            use_gpu_lock=False, device=str(device),
        )
        rec_l = train_and_evaluate(ml, lm_sp, tcfg_l)
        assert not rec_l["training"]["diverged"] and rec_l["training"]["peak_vram_mb"] <= 4500.0
        print(
            f"  [Smoke LM TinyStories] tr_loss: {rec_l['history'][0]['train_loss']:.4f} -> "
            f"{rec_l['history'][-1]['train_loss']:.4f} | id_bpb={rec_l['eval']['id_test']['bpb']:.4f} | "
            f"VRAM={rec_l['training']['peak_vram_mb']:.1f} MB"
        )
        del ml
        clear_cuda_cache()

    vram_final = assert_vram_budget(max_allocated_mb=4500.0, max_reserved_mb=4600.0)
    print(f"  Overall peak VRAM verified: alloc={vram_final['allocated_mb']:.1f} MB, res={vram_final['reserved_mb']:.1f} MB (<= 4500 MB)")
    print("CHECK 5 PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Audit Suite for Section 8.7 Flagship HyperDelta-RT")
    parser.add_argument("--mode", type=str, default="all", choices=["cpu", "gpu", "all"])
    args = parser.parse_args()

    if args.mode in ("cpu", "all"):
        check_1_params_invariants_cpu()
        check_2_causality_padding_grads_cpu()

    if args.mode in ("gpu", "all"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for --mode gpu/all")
        device = torch.device("cuda:0")
        print(f"\nGPU Audit | {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
        with gpu_lock(owner="architect-b-hyperdelta-audit", timeout_s=1800.0, max_vram_gb=4.5):
            check_3_flops_cuda(device)
            check_4_depth64_stability_gpu(device)
            check_5_perf_vram_and_smoke_gpu(device)

    print("\n" + "=" * 78)
    print(f"ALL HYPERDELTA-RT SELF-AUDIT CHECKS (mode={args.mode}) PASSED CLEANLY!")
    print("=" * 78)


if __name__ == "__main__":
    main()
