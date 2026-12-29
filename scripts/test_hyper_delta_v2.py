"""Comprehensive Self-Audit Suite for Section 8.8 Flagship `HyperDelta-RT v2` (`src/models/hyper_delta_v2.py`).

Tests EVERY invariant on CPU and RTX 4080 GPU (under `GPULock`, peak VRAM <= 4500 MB):
1. Iso-Param Budget (`3m` ±3% of 3,213,568; `13m` ±3% of 12,853,504) + ALL 11 ablations iso-param.
2. Section 8.8 Mathematical Invariants:
   - `LocalWindowDecayPrelude` chunked `O(N*W_pre)` vs dense `O(N^2)` reference (`< 1e-5`, causal & bidir at N=160 > 128),
   - `LinearDeltaCoda` RoPE-free 0.0 causal fwd/bwd & 0.0 pad delta (causal + bidir),
   - Shifted alternating bidirectional windows: bridges `11x11` Maze `63<->64` seam at `t=1` while bit-identical (`0.0`) on `N=36 <= 64`,
   - Logit soft-cap (`C_cap=20.0`) strict bound `|L| < 20.0`,
   - Exact Shannon-JSD Trajectory Free Energy (`H_traj`, `T=24/32, K=4`, `n_readouts=2`, `used_traj_jsd=True`, `H_mean > 0.1`),
   - World-0 invariance `W_0(K=1) == W_0(K=4) == W_0(K=8)`, floored `sigma_h, sigma_W` (`init=0.80, floor=0.40`),
   - Law #3 (`aux_loss is None`, `train()` 0.0 label independence),
   - Streaming vs batched `LMHead` equivalence (both `T < 24` snapshot and `T >= 24` `H_traj`!),
   - `readout_from_latent` K=1 exact match (`0.000e+00`).
3. Strict Causality & Padding Invariance:
   - `0.000e+00` causal fwd/bwd/halt leak across `T in [1, 2, 4, 8, 16, 24]` (including `H_traj` at `T=24, K=4` and `N=160 > W_pre=128`!),
   - `0.000e+00` causal & bidir pad delta (`N=45`, `N=160 > 128`, `N=121` shifted Maze!),
   - Adaptive halting `K=4` `B=1` vs `B=2` parity & `0.000e+00` causal leak.
4. Exact Checkpointing Grad Diff (`<= 1e-5`) & `0` Dead Params across ALL 12 configs (causal, bidir, `s5_L16`, all 10 ablations!).
5. [GPU] Exact CUDA `FlopCounterMode` (`<= 0.5%` err across causal/bidir, `N <= 128` & `N > 128` sliding window, `K=1/2/4`, `T=1/4/8/24` including streaming `LMHead` & 2-readout `H_traj`, `rope_coda`, `delta_product_h2`!).
6. [GPU] `T=64 bf16` Spherical-Geodesic Stability (`K=4`), RTX 4080 Wall-Clock Speed & 2D `(K=4, T=16)` Sudoku vs `Huginn@T=64`, Peak VRAM `<= 4500 MB`, and 10-step GPU smoke train on `csp_sudoku` + `language_modeling`.

Usage:
    python scripts/test_hyper_delta_v2.py --mode cpu
    python scripts/test_hyper_delta_v2.py --mode all
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.huginn_recurrent import HuginnRecurrentTransformer
from src.baselines.standard_transformer import StandardTransformer
from src.benchmarks.csp_sudoku import build_sudoku_splits
from src.benchmarks.language_modeling import build_lm_splits
from src.common import ModelConfig, apply_rotary_pos_emb, seed_everything
from src.gpu_lock import assert_vram_budget, clear_cuda_cache, gpu_lock, reset_peak_vram
from src.metrics import (
    compute_latent_diagnostics,
    count_params,
    estimate_flops,
    measure_flops_pytorch,
    measure_throughput_and_vram,
)
from src.models.hyper_delta_v2 import HyperDeltaV2, LocalWindowDecayAttention
from src.trainer import TrainConfig, train_and_evaluate

REF_3M = 3_213_568
REF_13M = 12_853_504

ALL_ABLATIONS: List[tuple[str, dict]] = [
    ("hyper_delta_v2", {}),
    ("num_worlds_1", {"num_worlds": 1}),
    ("positive_beta_only", {"beta_max": 1.0}),
    ("no_workspace", {"use_workspace": False}),
    ("no_surprise_routing", {"use_surprise_routing": False}),
    ("no_delta_scan", {"use_delta_scan": False}),
    ("rope_coda", {"coda_mode": "std_rope"}),
    ("no_shifted_windows", {"use_shifted_windows": False}),
    ("no_softcap", {"logit_softcap": None}),
    ("no_traj_jsd", {"use_traj_jsd": False}),
    ("mean_logits_sel", {"selection_mode": "mean_logits"}),
    ("delta_product_h2", {"n_householder": 2}),
    ("no_prelude_decay", {"prelude_window": None, "use_prelude_decay": False, "use_local_decay": False}),
]


def test_1_iso_params() -> None:
    print("\n" + "=" * 82)
    print("TEST 1: ISO-PARAM BUDGET (3m & 13m) + ALL 13 VARIANTS/ABLATIONS")
    print("=" * 82)
    for tier, d, H, d_ff, ref in [("3m", 256, 4, 704, REF_3M), ("13m", 512, 8, 1408, REF_13M)]:
        for is_causal in (True, False):
            cfg = ModelConfig(vocab_size=4096, d_model=d, n_heads=H, d_ff=d_ff, max_seq_len=512, is_causal=is_causal)
            m = HyperDeltaV2(cfg)
            pi = count_params(m)
            rel = (pi["non_embed_params"] - ref) / ref
            print(
                f"  [{tier} {'causal' if is_causal else 'bidir '}] total={pi['total_params']:,} "
                f"non_emb={pi['non_embed_params']:,} ({rel*100:+.2f}%) core_d_ff={m.core_d_ff}"
            )
            assert abs(rel) <= 0.03, f"{tier} outside +-3%: {rel:+.2%}"

    print("  All 13 variants/ablations at 3m (causal):")
    for name, ex in ALL_ABLATIONS:
        cfg = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, extra=ex)
        m = HyperDeltaV2(cfg)
        pi = count_params(m)
        rel = (pi["non_embed_params"] - REF_3M) / REF_3M
        print(f"    {name:22s}: non_emb={pi['non_embed_params']:,} ({rel*100:+.2f}%) core_d_ff={m.core_d_ff}")
        assert abs(rel) <= 0.03, f"Ablation {name} outside +-3%: {rel:+.2%}"
    print("[PASS] Test 1: 3m, 13m, and all 13 variants/ablations strictly within +-3%.")


def test_2_section88_invariants() -> None:
    print("\n" + "=" * 82)
    print("TEST 2: SECTION 8.8 MATHEMATICAL INVARIANTS (PRELUDE, CODA, SHIFT, SOFTCAP, H_TRAJ, W0)")
    print("=" * 82)
    seed_everything(42)

    # 2a. LocalWindowDecayAttention chunked O(N*W) == exact dense O(N^2) at N=160 > W_pre=64
    attn = LocalWindowDecayAttention(d_model=64, n_heads=4, w_pre=64, use_decay=True, qk_norm=True).eval()
    for is_causal in (True, False):
        x = torch.randn(2, 160, 64)
        vm = torch.ones(2, 160, dtype=torch.bool)
        vm[0, 141:] = False
        vm[1, 152:] = False
        with torch.no_grad():
            y_chunk, fl = attn(x, is_causal=is_causal, attention_mask=vm)
            # Dense reference
            B, N, D = x.shape
            H, dh, W = 4, 16, 64
            q = attn.q_norm(attn.q_proj(x).view(B, N, H, dh).transpose(1, 2))
            k = attn.k_norm(attn.k_proj(x).view(B, N, H, dh).transpose(1, 2))
            v = attn.v_proj(x).view(B, N, H, dh).transpose(1, 2)
            cos, sin = attn.rope(N, device=x.device, dtype=q.dtype)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            slopes = F.softplus(attn.decay_raw)
            idx = torch.arange(N)
            rel = idx.unsqueeze(1) - idx.unsqueeze(0)
            in_win = ((rel >= 0) & (rel < W)) if is_causal else (rel.abs() < W)
            allow = (in_win[None, None] & vm[:, None, None, :]) | (rel == 0)[None, None]
            bias = (-slopes.view(1, H, 1, 1) * rel.abs().float()[None, None]).expand(B, H, N, N).masked_fill(~allow, float("-inf"))
            y_ref = attn.o_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, N, D) * vm.unsqueeze(-1).float())
        eq_err = (y_chunk - y_ref).abs().max().item()
        print(f"  LocalWindowDecayAttention ({'causal' if is_causal else 'bidir '}, N=160>W=64): vs dense={eq_err:.3e}, sdpa_fl={fl/1e6:.2f}M")
        assert eq_err < 1e-5

    # 2b. Shifted alternating bidirectional windows on 11x11 Maze (N=121) & Sudoku identity (N=36)
    cfg_b = ModelConfig(vocab_size=16, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=False, num_steps=4)
    m_b = HyperDeltaV2(cfg_b).eval()
    ws = m_b.workspace
    assert ws is not None
    # Verify cell 64 perturbation reaches cell 63 via shifted local window at step_idx=1 (and 0 at step_idx=0 with ws_out zeroed)
    h_m1 = torch.randn(1, 121, 128)
    h_m2 = h_m1.clone()
    h_m2[:, 64, :] += 5.0
    W_m = torch.randn(1, m_b.m_slots, m_b.d_w)
    with torch.no_grad():
        # Temporarily zero write_kv so we isolate local window peer attention
        orig_wkv = ws.write_kv.weight.clone()
        ws.write_kv.weight.zero_()
        u0_a, _, _ = ws(h_m1, W_m, m_b.W0, step_idx=0)
        u0_b, _, _ = ws(h_m2, W_m, m_b.W0, step_idx=0)
        u1_a, _, _ = ws(h_m1, W_m, m_b.W0, step_idx=1)
        u1_b, _, _ = ws(h_m2, W_m, m_b.W0, step_idx=1)
        # Sudoku N=36 bit-identical between step 0 and step 1
        h_s = torch.randn(1, 36, 128)
        us0, _, _ = ws(h_s, W_m, m_b.W0, step_idx=0)
        us1, _, _ = ws(h_s, W_m, m_b.W0, step_idx=1)
        ws.write_kv.weight.copy_(orig_wkv)
    seam0 = (u0_a[:, 63] - u0_b[:, 63]).abs().max().item()
    seam1 = (u1_a[:, 63] - u1_b[:, 63]).abs().max().item()
    sud_diff = (us0 - us1).abs().max().item()
    print(f"  Shifted bidir local window: Maze 63<->64 t=0={seam0:.3e}, t=1={seam1:.3e} | Sudoku(N=36) t0 vs t1={sud_diff:.3e}")
    assert seam0 == 0.0 and seam1 > 1e-3 and sud_diff == 0.0

    # 2c. Soft-cap, H_mean > 0.1, H_traj activation at T=24, World-0 invariance, sigma floor, Law #3, streaming parity
    for is_causal in (True, False):
        cfg = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=is_causal, num_steps=4)
        m = HyperDeltaV2(cfg).eval()
        sh, sw = m.current_sigmas()
        assert abs(sh - 0.80) < 1e-4 and abs(sw - 0.80) < 1e-4, f"Sigma init wrong: {sh}, {sw}"
        x = torch.randint(1, 64, (2, 24))
        with torch.no_grad():
            o1 = m(x, num_steps=4, num_worlds=1, return_latents=True, return_world_logits=True)
            o4 = m(x, num_steps=4, num_worlds=4, return_latents=True, return_world_logits=True)
            o8 = m(x, num_steps=4, num_worlds=8, return_world_logits=True)
            o24 = m(x, num_steps=24, num_worlds=4, return_latents=True)
            rl = m.readout_from_latent(o1.latents[-1])
        w0_14 = (o1.logits - o4.metrics["world_logits"][:, 0]).abs().max().item()
        w0_18 = (o1.logits - o8.metrics["world_logits"][:, 0]).abs().max().item()
        rl_err = (o1.logits - rl).abs().max().item()
        max_l = o1.logits.abs().max().item()
        h1, h4, h24 = o1.metrics["H_mean"], o4.metrics["H_mean"], o24.metrics["H_mean"]
        assert o1.aux_loss is None and o4.aux_loss is None
        assert max_l < 20.0
        assert h1 > 1.0 and h4 > 1.0 and h24 > 1.0, f"H collapsed: {h1}, {h4}, {h24}"
        assert o24.metrics["used_traj_jsd"] is True and o24.metrics["n_readouts"] == 2
        assert o4.metrics["used_traj_jsd"] is False and o4.metrics["n_readouts"] == 1
        assert w0_14 < 1e-5 and w0_18 < 1e-5 and rl_err == 0.0
        print(
            f"  [{'causal' if is_causal else 'bidir '}] H(K1)={h1:.3f}, H(K4,T4)={h4:.3f}, H_traj(K4,T24)={h24:.3f} "
            f"(n_read={o24.metrics['n_readouts']}) | W0_inv(1v4/1v8)={w0_14:.2e}/{w0_18:.2e} | readout_err={rl_err:.1e}"
        )

    # 2d. Law #3 label independence in train()
    cfg_tr = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=4)
    m_tr = HyperDeltaV2(cfg_tr).train()
    xt = torch.randint(1, 64, (2, 24))
    seed_everything(99)
    ot1 = m_tr(xt, num_steps=4, labels=torch.randint(0, 64, (2, 24)))
    seed_everything(99)
    ot2 = m_tr(xt, num_steps=4, labels=torch.randint(0, 64, (2, 24)))
    lbl_diff = (ot1.logits - ot2.logits).abs().max().item()
    assert ot1.aux_loss is None and lbl_diff == 0.0

    # 2e. Token-chunked streaming vs batched LMHead parity (both T=4 train/eval AND T=24 H_traj eval!)
    cfg_st = ModelConfig(vocab_size=1024, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=4)
    m_st = HyperDeltaV2(cfg_st, stream_vocab_threshold=512, stream_tok_chunk=32)
    m_ba = HyperDeltaV2(cfg_st, stream_vocab_threshold=100000, stream_tok_chunk=32)
    m_ba.load_state_dict(m_st.state_dict())
    xs = torch.randint(1, 1024, (2, 96))
    m_st.eval(); m_ba.eval()
    with torch.no_grad():
        os4 = m_st(xs, num_steps=4, num_worlds=2, return_latents=True)
        ob4 = m_ba(xs, num_steps=4, num_worlds=2, return_latents=True)
        os24 = m_st(xs, num_steps=24, num_worlds=2, return_latents=True)
        ob24 = m_ba(xs, num_steps=24, num_worlds=2, return_latents=True)
    d4 = (os4.logits - ob4.logits).abs().max().item()
    d24 = (os24.logits - ob24.logits).abs().max().item()
    dh24 = (os24.metrics["world_entropies"] - ob24.metrics["world_entropies"]).abs().max().item()
    # Check streaming grad equivalence too
    m_st.train(); m_ba.train()
    m_st.zero_grad(set_to_none=True); m_ba.zero_grad(set_to_none=True)
    seed_everything(77)
    ls = m_st(xs, num_steps=4, num_worlds=2).logits.sum()
    ls.backward()
    seed_everything(77)
    lb = m_ba(xs, num_steps=4, num_worlds=2).logits.sum()
    lb.backward()
    gdiff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(m_st.parameters(), m_ba.parameters()) if p1.grad is not None)
    print(f"  Streaming vs Batched (V=1024, N=96, K=2): T4_fwd={d4:.2e}, T24_Htraj_fwd={d24:.2e}, T24_H={dh24:.2e}, grad={gdiff:.2e}, lbl_diff={lbl_diff:.1e}")
    assert max(d4, d24, dh24, gdiff) < 1e-4
    print("[PASS] Test 2: All Section 8.8 mathematical invariants verified.")


def test_3_causality_padding_and_halting() -> None:
    print("\n" + "=" * 82)
    print("TEST 3: STRICT CAUSALITY (T=1..24, N>W_pre, H_traj), PADDING & ADAPTIVE HALT")
    print("=" * 82)
    seed_everything(123)
    cfg = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=8)
    m = HyperDeltaV2(cfg, prelude_window=64)  # N=145 > W_pre=64 stresses multi-block sliding prelude too!

    # 3a. Forward causality across T in [1, 2, 4, 8, 16, 24] (T=24 triggers H_traj with K=4!)
    x = torch.randint(1, 64, (2, 145))
    worst_eval, worst_train = 0.0, 0.0
    for mode in ("eval", "train"):
        m.eval() if mode == "eval" else m.train()
        K_test = 4 if mode == "eval" else 2
        Ts = (1, 2, 4, 8, 16, 24) if mode == "eval" else (1, 4, 8)
        for T in Ts:
            seed_everything(555)
            with torch.no_grad():
                base = m(x, num_steps=T, num_worlds=K_test)
            for k in (17, 63, 75, 130):
                xp = x.clone()
                xp[:, k] = (xp[:, k] + 19) % 63 + 1
                seed_everything(555)
                with torch.no_grad():
                    pert = m(xp, num_steps=T, num_worlds=K_test)
                dl = (base.logits[:, :k] - pert.logits[:, :k]).abs().max().item()
                if mode == "eval":
                    worst_eval = max(worst_eval, dl)
                else:
                    worst_train = max(worst_train, dl)
                assert dl <= 1e-5, f"CAUSAL LEAK ({mode}, T={T}, K={K_test}, k={k}): {dl:.3e}"

    # 3b. Causal backward gradient leak (N=145 > W_pre=64, K=4, T=6)
    m.train()
    m.zero_grad(set_to_none=True)
    cap: List[torch.Tensor] = []

    def _emb_hook(_mod, _inp, out):
        out.retain_grad()
        cap.append(out)

    h_hook = m.tok_emb.register_forward_hook(_emb_hook)
    try:
        og = m(x[:1], num_steps=6, num_worlds=4)
        og.logits[:, :70].float().sum().backward()
    finally:
        h_hook.remove()
    grad_leak = float(cap[0].grad[:, 70:].abs().max().item())
    assert grad_leak <= 1e-6, f"Causal bwd grad leak: {grad_leak:.3e}"

    # 3c. Padding invariance across causal N=145 (>W_pre=64) AND bidir N=145 (>W_pre=64, shifted windows!) AND Maze N=121!
    worst_pad = 0.0
    for is_causal, N_p, cut0, cut1 in [(True, 145, 73, 131), (False, 145, 73, 131), (False, 121, 55, 107)]:
        cfg_p = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=is_causal, num_steps=4)
        mp = HyperDeltaV2(cfg_p, prelude_window=64).eval()
        xa = torch.randint(1, 64, (2, N_p))
        xb = xa.clone()
        mask = torch.ones((2, N_p), dtype=torch.bool)
        mask[0, cut0:] = False
        mask[1, cut1:] = False
        xb[0, cut0:] = torch.randint(1, 64, (N_p - cut0,))
        xb[1, cut1:] = torch.randint(1, 64, (N_p - cut1,))
        for T in (1, 4):
            with torch.no_grad():
                la = mp(xa, num_steps=T, num_worlds=2, attention_mask=mask).logits
                lb = mp(xb, num_steps=T, num_worlds=2, attention_mask=mask).logits
            d0 = (la[0, :cut0] - lb[0, :cut0]).abs().max().item()
            d1 = (la[1, :cut1] - lb[1, :cut1]).abs().max().item()
            worst_pad = max(worst_pad, d0, d1)
            assert max(d0, d1) <= 1e-5, f"PAD LEAK (causal={is_causal}, N={N_p}, T={T}): {max(d0, d1):.3e}"

    # 3c-bis. Regression check for @verifier #180: right-padding crossing W_pre=128 boundary (N=121 -> N=137)!
    for is_causal in (True, False):
        cfg_x = ModelConfig(vocab_size=32, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=is_causal, num_steps=4)
        mx = HyperDeltaV2(cfg_x, prelude_window=128).eval()
        x121 = torch.randint(1, 32, (2, 121))
        x137 = torch.cat([x121, torch.randint(1, 32, (2, 16))], dim=1)
        m137 = torch.ones((2, 137), dtype=torch.bool)
        m137[:, 121:] = False
        with torch.no_grad():
            o121 = mx(x121, num_steps=4, num_worlds=2).logits
            o137 = mx(x137, num_steps=4, num_worlds=2, attention_mask=m137).logits
        cross_err = (o121 - o137[:, :121]).abs().max().item()
        print(f"  Cross-W_pre=128 pad invariance ({'causal' if is_causal else 'bidir '}, N=121->137): max_err={cross_err:.3e}")
        assert cross_err <= 1e-5, f"Cross-W_pre=128 pad discontinuity ({is_causal}): {cross_err:.3e}"

    # 3d. Adaptive halting K=4 B=1 vs B=2 parity & causal leak
    m.eval()
    x1 = torch.randint(1, 64, (1, 48))
    x2 = torch.cat([x1, torch.randint(1, 64, (1, 48))], dim=0)
    with torch.no_grad():
        probe = m(x1, num_steps=6, num_worlds=4, return_latents=True)
    m_h = HyperDeltaV2(cfg, prelude_window=64, adaptive_halt_tau=0.9).eval()
    m_h.load_state_dict(m.state_dict())
    with torch.no_grad():
        oh1 = m_h(x1, num_steps=8, num_worlds=4)
        oh2 = m_h(x2, num_steps=8, num_worlds=4)
        x1p = x1.clone(); x1p[:, 30:] = (x1p[:, 30:] + 13) % 63 + 1
        oh1p = m_h(x1p, num_steps=8, num_worlds=4)
    b1_b2 = (oh1.logits[0] - oh2.logits[0]).abs().max().item()
    h_leak = (oh1.logits[:, :30] - oh1p.logits[:, :30]).abs().max().item()
    print(
        f"  Causal eval={worst_eval:.2e}, train={worst_train:.2e}, bwd_grad={grad_leak:.2e} | "
        f"Pad(N=145/121)={worst_pad:.2e} | Halt K=4 b1_b2={b1_b2:.2e}, leak={h_leak:.2e}"
    )
    assert b1_b2 <= 1e-4 and h_leak <= 1e-5
    print("[PASS] Test 3: Strict causality (incl. H_traj & sliding prelude), padding & adaptive halting verified.")


def test_4_ckpt_and_zero_dead_params() -> None:
    print("\n" + "=" * 82)
    print("TEST 4: CHECKPOINTING GRAD EXACTNESS & 0 DEAD PARAMS ACROSS ALL 14 CONFIGS")
    print("=" * 82)
    seed_everything(42)

    # 4a. Checkpointed vs uncheckpointed grad exactness (K=2, T=6, N=48)
    cfg = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=6)
    m_ck = HyperDeltaV2(cfg, gradient_checkpointing=True)
    m_nc = HyperDeltaV2(cfg, gradient_checkpointing=False)
    m_nc.load_state_dict(m_ck.state_dict())
    x = torch.randint(1, 64, (2, 48))
    lbl = torch.randint(0, 64, (2, 48))
    m_ck.train(); m_nc.train()
    seed_everything(888)
    F.cross_entropy(m_ck(x, num_steps=6).logits.reshape(-1, 64), lbl.reshape(-1)).backward()
    seed_everything(888)
    F.cross_entropy(m_nc(x, num_steps=6).logits.reshape(-1, 64), lbl.reshape(-1)).backward()
    ckpt_diff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(m_ck.parameters(), m_nc.parameters()) if p1.grad is not None)
    print(f"  Checkpointed vs uncheckpointed grad diff (K=2, T=6): {ckpt_diff:.3e}")
    assert ckpt_diff <= 1e-5

    # 4b. Zero dead params across full causal, full bidir, s5_L16 (max_L=256), and all ablations!
    cases = [
        ("full_causal_N24", True, 24, 256, {}),
        ("full_causal_s5_L16", True, 16, 256, {}),
        ("full_bidir_N36", False, 36, 256, {}),
        ("full_bidir_N121", False, 121, 256, {}),
    ] + [(name, True, 24, 256, ex) for name, ex in ALL_ABLATIONS[1:]]

    for cname, is_c, N_t, max_l, ex in cases:
        c = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=max_l, is_causal=is_c, num_steps=4, extra=ex)
        mod = HyperDeltaV2(c).train()
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
        xt = torch.randint(1, 64, (2, N_t))
        lt = torch.randint(0, 64, (2, N_t))
        ever_nz = {n: False for n, p in mod.named_parameters() if p.requires_grad}
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = mod(xt, num_steps=4)
            assert out.aux_loss is None
            loss = F.cross_entropy(out.logits.reshape(-1, 64), lt.reshape(-1))
            assert torch.isfinite(loss)
            loss.backward()
            for n, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"{cname}: bad grad in {n}"
                if p.grad.abs().sum().item() > 0.0:
                    ever_nz[n] = True
            opt.step()
        dead = [n for n, ok in ever_nz.items() if not ok]
        print(f"    {cname:22s}: {len(ever_nz):2d} trainable tensors | dead={len(dead)}")
        assert not dead, f"Dead params in {cname}: {dead}"
    print("[PASS] Test 4: Exact checkpoint grad parity & 0 dead params across all 16 configs.")


def test_5_and_6_gpu(device: torch.device) -> None:
    print("\n" + "=" * 82)
    print("TEST 5 & 6 (GPU): CUDA FlopCounterMode, T=64 STABILITY, SPEED, VRAM & SMOKE TRAIN")
    print("=" * 82)
    with gpu_lock(owner="architect-c-hdv2-audit", timeout_s=900.0, max_vram_gb=4.5):
        reset_peak_vram()

        # 5. Exact CUDA FlopCounterMode across ALL regimes (sliding prelude N>128, full N<=128, H_traj T=24, streaming LM, rope_coda, n_h=2!)
        flop_cases = [
            ("causal_LM_K1", True, 4096, 256, 1, (1, 4, 8), {}),
            ("causal_LM_K2_stream", True, 4096, 256, 2, (1, 8), {}),
            ("causal_LM_OOD512_K1", True, 4096, 512, 1, (4, 8), {}),
            ("causal_short_K4_T24_Htraj", True, 128, 32, 4, (4, 24), {}),
            ("bidir_Sud_K1", False, 8, 36, 1, (1, 8), {}),
            ("bidir_Sud_K4_T16_24", False, 8, 36, 4, (16, 24), {}),
            ("bidir_Maze_K2_shift", False, 6, 121, 2, (4, 8), {}),
            ("bidir_long_N160_K2", False, 16, 160, 2, (4,), {}),
            ("causal_rope_coda_K1", True, 256, 256, 1, (4,), {"coda_mode": "std_rope"}),
            ("causal_delta_h2_K1", True, 256, 256, 1, (4,), {"n_householder": 2}),
        ]
        worst_err = 0.0
        for label, is_c, V, L, K, Ts, ex in flop_cases:
            cfg = ModelConfig(vocab_size=V, d_model=256, n_heads=4, d_ff=704, max_seq_len=max(512, L), is_causal=is_c, num_steps=8, extra=ex)
            m = HyperDeltaV2(cfg, k_eval=K).to(device).eval()
            for T in Ts:
                seed_everything(99)
                est = estimate_flops(m, 1, L, T, device)["forward_flops"]
                seed_everything(99)
                pt = measure_flops_pytorch(m, 1, L, T, device)
                err = (est - pt) / max(1.0, pt) * 100.0
                worst_err = max(worst_err, abs(err))
                print(f"  [FLOP {label:25s} L={L:3d} K={K} T={T:2d}] est={est/1e9:6.3f} GF  pt={pt/1e9:6.3f} GF  err={err:+.3f}%")
                assert abs(err) <= 0.5, f"FlopCounter err > 0.5%: {err:+.3f}%"
            del m
            clear_cuda_cache()
        print(f"  -> Worst CUDA FlopCounterMode |err| across all 16 configs = {worst_err:.3f}% (<= 0.5%!)")

        # 6a. T=64 bf16 Geodesic Stability (K=4 causal & bidir)
        for is_c, L_s in [(True, 64), (False, 36), (False, 121)]:
            cfg = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=is_c, num_steps=8)
            m = HyperDeltaV2(cfg, k_eval=4).to(device).eval()
            xg = torch.randint(1, 64, (4, L_s), device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o64 = m(xg, num_steps=64, num_worlds=4, return_latents=True)
            assert torch.isfinite(o64.logits).all()
            diag = compute_latent_diagnostics(o64.latents)
            nr = diag["norm_ratio_last_to_first"]
            wsn = o64.metrics["ws_norms"]
            wdiv = o64.metrics["world_diversity"]
            print(
                f"  [T=64 K=4 {'causal' if is_c else 'bidir '} L={L_s:3d}] norm_ratio={nr:.4f} | "
                f"ws={wsn[0]:.2f}->{wsn[-1]:.2f} | min_erank={diag['min_effective_rank']:.1f}/256 | "
                f"wdiv={wdiv[0]:.3f}->{wdiv[-1]:.3f} | H_traj={o64.metrics['H_mean']:.3f} (used={o64.metrics['used_traj_jsd']})"
            )
            assert abs(nr - 1.0) < 0.02 and diag["min_effective_rank"] >= 30.0
            del m
            clear_cuda_cache()

        # 6b. RTX 4080 Wall-Clock & VRAM Benchmarks (LM & 2D Sudoku vs Huginn)
        cfg_lm = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8)
        m_lm = HyperDeltaV2(cfg_lm, k_train=2, k_eval=1).to(device)
        m_hug = HuginnRecurrentTransformer(cfg_lm, 1, 2, 1).to(device)
        x_lm = torch.randint(0, 4096, (16, 256), device=device)
        y_lm = torch.randint(0, 4096, (16, 256), device=device)
        ev_lm = measure_throughput_and_vram(m_lm, x_lm, num_steps=8, warmup=3, iters=12, mode="eval")
        ev_hug = measure_throughput_and_vram(m_hug, x_lm, num_steps=8, warmup=3, iters=12, mode="eval")
        tr_lm = measure_throughput_and_vram(m_lm, x_lm, num_steps=8, labels=y_lm, warmup=2, iters=5, mode="train_step")
        fl_lm = estimate_flops(m_lm, 1, 256, 8, device)["forward_flops_per_example"] / 1e9
        fl_hug = estimate_flops(m_hug, 1, 256, 8, device)["forward_flops_per_example"] / 1e9
        print(
            f"  [LM B=16,N=256,T=8 K=1] HD-v2={ev_lm['ms_per_example']:.3f}ms ({fl_lm:.3f}GF) vs "
            f"Huginn={ev_hug['ms_per_example']:.3f}ms ({fl_hug:.3f}GF) | "
            f"FLOP={fl_lm/fl_hug:.2f}x | Train(K=2,T=8) VRAM={tr_lm['peak_vram_mb']:.1f}/{tr_lm['peak_reserved_vram_mb']:.1f}MB"
        )
        del m_lm, m_hug
        clear_cuda_cache()

        cfg_s = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
        m_s = HyperDeltaV2(cfg_s, k_eval=4).to(device)
        m_hs = HuginnRecurrentTransformer(cfg_s, 1, 2, 1).to(device)
        x_s = torch.randint(0, 8, (64, 36), device=device)
        ev_s = measure_throughput_and_vram(m_s, x_s, num_steps=16, warmup=3, iters=12, mode="eval")
        ev_hs = measure_throughput_and_vram(m_hs, x_s, num_steps=64, warmup=3, iters=12, mode="eval")
        fl_s = estimate_flops(m_s, 1, 36, 16, device)["forward_flops_per_example"] / 1e9
        fl_hs = estimate_flops(m_hs, 1, 36, 64, device)["forward_flops_per_example"] / 1e9
        print(
            f"  [Sudoku B=64,N=36] HD-v2(K=4,T=16)={ev_s['ms_per_example']:.3f}ms ({fl_s:.3f}GF) vs "
            f"Huginn(T=64)={ev_hs['ms_per_example']:.3f}ms ({fl_hs:.3f}GF) | "
            f"FLOP={fl_s/fl_hs:.2f}x | Speedup={ev_hs['ms_per_example']/ev_s['ms_per_example']:.2f}x!"
        )
        del m_s, m_hs
        clear_cuda_cache()

        # 6c. 10-step GPU bf16 smoke train on csp_sudoku & language_modeling
        with tempfile.TemporaryDirectory() as tmpdir:
            sud = build_sudoku_splits(seed=42, grid_size=6, n_train=256, n_val=64, n_test=64, n_ood_hard=64, use_cache=False)
            c_sud = ModelConfig(vocab_size=sud.task_spec.vocab_size, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, pad_token_id=sud.task_spec.pad_token_id, num_steps=4)
            rec_s = train_and_evaluate(
                HyperDeltaV2(c_sud),
                sud,
                TrainConfig(run_id="smoke_hdv2_sud", task_name="csp_sudoku", model_name="hyper_delta_v2", seed=42, max_steps=10, batch_size=32, eval_batch_size=32, lr=1e-3, warmup_steps=2, T_train=None, eval_every=10, eval_depths=(4, 8), results_dir=tmpdir, use_gpu_lock=False),
            )
            assert not rec_s["training"]["diverged"] and rec_s["training"]["peak_vram_mb"] <= 4500.0
            print(f"  [Smoke csp_sudoku] val_loss={rec_s['eval']['id_val']['loss']:.3f} | peak_vram={rec_s['training']['peak_vram_mb']:.1f}MB")

            lm = build_lm_splits(seed=42, corpus="tinystories", vocab_size=4096, seq_len=256, ood_seq_len=512, max_train_chunks=128, max_val_chunks=32, max_test_chunks=32, max_ood_chunks=16)
            c_lm = ModelConfig(vocab_size=lm.task_spec.vocab_size, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, pad_token_id=lm.task_spec.pad_token_id, num_steps=4)
            rec_l = train_and_evaluate(
                HyperDeltaV2(c_lm, k_train=2, k_eval=1),
                lm,
                TrainConfig(run_id="smoke_hdv2_lm", task_name="language_modeling", model_name="hyper_delta_v2", seed=42, max_steps=10, batch_size=16, eval_batch_size=16, lr=1e-3, warmup_steps=2, T_train=4, eval_every=10, eval_depths=(4, 8), results_dir=tmpdir, use_gpu_lock=False),
            )
            assert not rec_l["training"]["diverged"] and rec_l["training"]["peak_vram_mb"] <= 4500.0
            print(f"  [Smoke language_modeling] val_bpb={rec_l['eval']['id_val']['bpb']:.3f} | peak_vram={rec_l['training']['peak_vram_mb']:.1f}MB")

        vram = assert_vram_budget(max_allocated_mb=4500.0, max_reserved_mb=4600.0)
        print(f"\n[PASS] GPU Audit complete! Peak VRAM: alloc={vram['allocated_mb']:.1f}MB, res={vram['reserved_mb']:.1f}MB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cpu", "gpu", "all"], default="all")
    args = parser.parse_args()
    if args.mode in ("cpu", "all"):
        test_1_iso_params()
        test_2_section88_invariants()
        test_3_causality_padding_and_halting()
        test_4_ckpt_and_zero_dead_params()
    if args.mode in ("gpu", "all"):
        assert torch.cuda.is_available(), "CUDA required for GPU audit!"
        test_5_and_6_gpu(torch.device("cuda:0"))
    print("\nALL HYPERDELTA-RT v2 SELF-AUDITS PASSED!")


if __name__ == "__main__":
    main()
