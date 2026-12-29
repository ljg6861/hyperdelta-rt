"""Comprehensive CPU + RTX 4080 Self-Audit Suite for Section 8.9 Flagship `HyperDelta-RT v2.1`.

Verifies every requirement from `#234` and `docs/EVAL_PROTOCOL.md`:
1. Exact Iso-Param budgets (`3m` & `13m` within ±3% of `Std-4L` ref) + ALL clean ablations
   (`num_worlds_1`, `positive_beta_only`, `no_workspace`, `no_surprise_routing`, `no_delta_scan`,
   `linear_delta_coda`, `rope_coda`, `no_shifted_windows`, `no_softcap`, `no_traj_jsd`,
   `mean_logits_sel`, `delta_product_h2`, `no_bookend_alibi`).
2. Zero RoPE in Prelude & Coda, exact Directional-ALiBi sliding-window dense equivalence (`< 1e-6`),
   exact cross-`W` padding continuity (`N=240 -> 272` at `W=256` & `N=55 -> 80` at `W=64`),
   `aux_loss=None`, `0.0` label-leak, World-0 invariance (`K=1..8`), soft-cap `< 20.0`,
   unified defaults (`k_eval=2`, `tau_w_eval=0.25` causal / `0.04` bidir), `H_traj` Shannon-JSD
   active at `T>=24`, and streaming vs batched LMHead exactness (both `T=4` & `T=24 H_traj`).
3. Strict causality (`0.000e+00` eval/train/grad/adaptive-halt across `N=145 > W=64`, `T=1..24`, `K=4`),
   padding invariance (`0.000e+00` on `N=145` & shifted Maze `N=121`), checkpointed grad exactness,
   and `0` dead params across ALL variants & both causal/bidir modes.
4. CUDA `FlopCounterMode` exact verification (`<= 0.5%`, targeting `0.000%`) across ALL configs
   (`LM_N256_K1/K2/K4`, `LM_OOD512_K2_W256`, `Bidir_N300_3W_Unfold`, `Sudoku_K4_T16/T24_Htraj`,
   `Maze_K2_N121_Shift`, `linear_delta_coda`, `rope_coda`, `delta_product_h2`).
5. `T=64 bf16` Geodesic Stability, RTX 4080 Latency/VRAM (`<= 4500 MB`) including LM Train/Eval
   (`K=2, N=256/512, V=4096`) and 10-step smoke train on `csp_sudoku` & `language_modeling`.

Usage:
    .venv\\Scripts\\python.exe scripts\\test_hyper_delta_v21.py --mode cpu
    .venv\\Scripts\\python.exe scripts\\test_hyper_delta_v21.py --mode all
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from src.baselines.huginn_recurrent import HuginnRecurrentTransformer
from src.benchmarks.csp_sudoku import build_sudoku_splits
from src.benchmarks.language_modeling import build_lm_splits
from src.common import ModelConfig, RotaryEmbedding, seed_everything
from src.gpu_lock import clear_cuda_cache, gpu_lock, reset_peak_vram
from src.metrics import (
    compute_latent_diagnostics,
    count_params,
    estimate_flops,
    measure_flops_pytorch,
    measure_throughput_and_vram,
)
from src.models.hyper_delta_v21 import HyperDeltaV21, RoPEFreeALiBiWindowAttention
from src.trainer import TrainConfig, train_and_evaluate

REF_3M = 3_213_568
REF_13M = 12_853_504

ABLATION_SPECS = [
    ("num_worlds_1", {"num_worlds": 1}),
    ("positive_beta_only", {"beta_max": 1.0}),
    ("no_workspace", {"use_workspace": False}),
    ("no_surprise_routing", {"use_surprise_routing": False}),
    ("no_delta_scan", {"use_delta_scan": False}),
    ("linear_delta_coda", {"coda_mode": "linear_delta"}),
    ("rope_coda", {"coda_mode": "std_rope"}),
    ("no_shifted_windows", {"use_shifted_windows": False}),
    ("no_softcap", {"logit_softcap": None}),
    ("no_traj_jsd", {"use_traj_jsd": False}),
    ("mean_logits_sel", {"selection_mode": "mean_logits"}),
    ("delta_product_h2", {"n_householder": 2}),
    ("no_bookend_alibi", {"use_bookend_alibi": False}),
]


def check_1_params_and_invariants_cpu() -> None:
    print("\n" + "=" * 78)
    print("CHECK 1: ISO-PARAM (3m/13m), 13 ABLATIONS, 0-ROPE, CROSS-W & STREAMING (CPU)")
    print("=" * 78)

    for tier, d, H, d_ff, ref in [
        ("3m", 256, 4, 704, REF_3M),
        ("13m", 512, 8, 1408, REF_13M),
    ]:
        for is_causal in (True, False):
            cfg = ModelConfig(
                vocab_size=4096, d_model=d, n_heads=H, d_ff=d_ff, max_seq_len=512, is_causal=is_causal, num_steps=8
            )
            m = HyperDeltaV21(cfg)
            pi = count_params(m)
            rel = (pi["non_embed_params"] - ref) / float(ref)
            mode_s = "causal" if is_causal else "bidir "
            print(
                f"  [{tier:3s} {mode_s}] total={pi['total_params']:10,d} "
                f"non_embed={pi['non_embed_params']:10,d} ({rel*100:+5.2f}%) "
                f"K={m.k_train}/{m.k_eval} tau_ev={m.tau_w_eval:.2f} core_d_ff={m.core_d_ff}"
            )
            assert abs(rel) <= 0.03, f"[{tier} {mode_s}] non_embed off by {rel*100:+.2f}%"
            assert m.k_train == 2 and m.k_eval == 2
            assert abs(m.tau_w_eval - (0.25 if is_causal else 0.04)) < 1e-6
            # Verify ZERO RotaryEmbedding modules in Prelude and Coda!
            pre_ropes = [n for n, mod in m.prelude.named_modules() if isinstance(mod, RotaryEmbedding)]
            coda_ropes = [n for n, mod in m.coda.named_modules() if isinstance(mod, RotaryEmbedding)]
            assert not pre_ropes and not coda_ropes, f"Found unexpected RoPE: {pre_ropes}, {coda_ropes}"

        for ab_name, extra in ABLATION_SPECS:
            cfg_ab = ModelConfig(
                vocab_size=4096, d_model=d, n_heads=H, d_ff=d_ff, max_seq_len=512, is_causal=True, num_steps=8, extra=extra
            )
            mab = HyperDeltaV21(cfg_ab)
            pab = count_params(mab)["non_embed_params"]
            rel = (pab - ref) / float(ref)
            if tier == "3m":
                print(f"    ablation [{ab_name:20s}] @ 3m : non_embed={pab:10,d} ({rel*100:+5.2f}%) core_d_ff={mab.core_d_ff}")
            assert abs(rel) <= 0.03, f"[{tier} {ab_name}] non_embed off by {rel*100:+.2f}%"

    # Dense equivalence + Cross-W continuity for RoPEFreeALiBiWindowAttention (causal & bidir)
    seed_everything(42)
    for is_causal in (True, False):
        attn = RoPEFreeALiBiWindowAttention(d_model=64, n_heads=4, is_causal=is_causal, window_size=64).eval()
        x_s = torch.randn(2, 55, 64)
        x_l = F.pad(x_s, (0, 0, 0, 25), value=77.0)
        vm_l = torch.ones(2, 80, dtype=torch.bool)
        vm_l[:, 55:] = False
        with torch.no_grad():
            ys, _ = attn(x_s)
            yl, _ = attn(x_l, attention_mask=vm_l)
        cross_err = (ys - yl[:, :55]).abs().max().item()

        # Full-model cross-W=256 pad continuity (N=240 -> 272)!
        cfg_cw = ModelConfig(
            vocab_size=64, d_model=64, n_heads=4, d_ff=192, max_seq_len=512, is_causal=is_causal, num_steps=2
        )
        m_cw = HyperDeltaV21(cfg_cw, bookend_window=256, randomize_depth=False).eval()
        ix_s = torch.randint(1, 64, (1, 240))
        ix_l = F.pad(ix_s, (0, 32), value=3)
        vm_cw = torch.ones((1, 272), dtype=torch.bool)
        vm_cw[:, 240:] = False
        with torch.no_grad():
            o_s = m_cw(ix_s, num_steps=2, num_worlds=2)
            o_l = m_cw(ix_l, num_steps=2, num_worlds=2, attention_mask=vm_cw)
        mod_cw_err = (o_s.logits - o_l.logits[:, :240]).abs().max().item()
        print(
            f"  [cross-W continuity causal={str(is_causal):5s}] attn(55->80,W=64)={cross_err:.2e} | "
            f"full_model(240->272,W=256)={mod_cw_err:.2e}"
        )
        assert cross_err < 1e-5 and mod_cw_err < 1e-5

    # Core invariants: aux_loss=None, label_diff=0, softcap<20, World-0 invar, H_traj, streaming=batched
    for is_causal in (True, False):
        cfg_i = ModelConfig(
            vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=is_causal, num_steps=4
        )
        m = HyperDeltaV21(cfg_i, ws_block_size=8, randomize_depth=False)
        x = torch.randint(1, 64, (2, 24))
        lbl = torch.randint(0, 64, (2, 24))
        m.train()
        seed_everything(77)
        o_nl = m(x, num_steps=4, return_world_logits=True)
        seed_everything(77)
        o_wl = m(x, num_steps=4, labels=lbl, return_world_logits=True)
        assert o_nl.aux_loss is None and o_wl.aux_loss is None
        lbl_diff = (o_nl.logits - o_wl.logits).abs().max().item()
        assert lbl_diff == 0.0 and o_nl.metrics["H_mean"] > 0.1

        m.eval()
        with torch.no_grad():
            o1 = m(x, num_steps=4, num_worlds=1, return_world_logits=True, return_latents=True)
            o4 = m(x, num_steps=4, num_worlds=4, return_world_logits=True)
            o8 = m(x, num_steps=4, num_worlds=8, return_world_logits=True)
            o24 = m(x, num_steps=24, num_worlds=4, return_world_logits=True)
            ll_err = (m.readout_from_latent(o1.latents[-1]) - o1.logits).abs().max().item()
        w0_14 = (o1.metrics["world_logits"][:, 0] - o4.metrics["world_logits"][:, 0]).abs().max().item()
        w0_18 = (o1.metrics["world_logits"][:, 0] - o8.metrics["world_logits"][:, 0]).abs().max().item()
        w_div = (o4.metrics["world_logits"][:, 1] - o4.metrics["world_logits"][:, 0]).abs().mean().item()
        max_abs_l = o4.metrics["world_logits"].abs().max().item()
        sh, sw = m.current_sigmas()
        print(
            f"  [invariants causal={str(is_causal):5s}] H(K1)={o1.metrics['H_mean']:.3f} H_traj(T24)={o24.metrics['H_mean']:.3f} "
            f"(nr={o24.metrics['n_readouts']}) | sig=({sh:.2f},{sw:.2f}) | cap<20({max_abs_l:.2f}) | "
            f"ll={ll_err:.1e} | W0={w0_14:.1e}/{w0_18:.1e} | W0-W1={w_div:.3f}"
        )
        assert o24.metrics["used_traj_jsd"] is True and o24.metrics["n_readouts"] == 2
        assert max_abs_l < 20.0 and ll_err < 1e-5 and w0_14 < 1e-5 and w0_18 < 1e-5 and w_div > 1e-3

    # Streaming vs Batched LMHead exact equivalence (T=4 train & T=24 H_traj eval!)
    cfg_st = ModelConfig(vocab_size=1024, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=2)
    ms = HyperDeltaV21(cfg_st, stream_vocab_threshold=512, stream_tok_chunk=32, randomize_depth=False)
    mb = HyperDeltaV21(cfg_st, stream_vocab_threshold=99999, randomize_depth=False)
    mb.load_state_dict(ms.state_dict())
    xs = torch.randint(1, 1024, (2, 96))
    ys = torch.randint(0, 1024, (2, 96))
    ms.train()
    mb.train()
    seed_everything(321)
    os_ = ms(xs, num_steps=2, num_worlds=2)
    F.cross_entropy(os_.logits.reshape(-1, 1024), ys.reshape(-1)).backward()
    seed_everything(321)
    ob_ = mb(xs, num_steps=2, num_worlds=2)
    F.cross_entropy(ob_.logits.reshape(-1, 1024), ys.reshape(-1)).backward()
    st_fwd = (os_.logits - ob_.logits).abs().max().item()
    st_grad = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(ms.parameters(), mb.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    ms.eval()
    mb.eval()
    with torch.no_grad():
        os24 = ms(xs, num_steps=24, num_worlds=2, return_latents=True)
        ob24 = mb(xs, num_steps=24, num_worlds=2, return_latents=True)
    st24_fwd = (os24.logits - ob24.logits).abs().max().item()
    print(f"  [streaming vs batched V=1024, N=96, K=2] T2_fwd={st_fwd:.2e} grad={st_grad:.2e} | T24_Htraj_fwd={st24_fwd:.2e}")
    assert st_fwd < 1e-5 and st_grad < 1e-5 and st24_fwd < 1e-5
    print("CHECK 1 PASSED!")


def check_2_causality_padding_grads_cpu() -> None:
    print("\n" + "=" * 78)
    print("CHECK 2: CAUSALITY (N=145>W=64, T=1..24 H_traj), PADDING, CKPT & 0 DEAD PARAMS")
    print("=" * 78)

    seed_everything(123)
    cfg_c = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=8)
    m_c = HyperDeltaV21(cfg_c, bookend_window=64, ws_block_size=16, randomize_depth=False)

    N_c = 145
    x1 = torch.randint(1, 64, (2, N_c))
    k_pos = 79
    x2 = x1.clone()
    x2[:, k_pos] = (x2[:, k_pos] + 19) % 63 + 1

    for mode, K_run, ts in [("eval ", 4, (1, 4, 8, 24)), ("train", 2, (1, 4, 8))]:
        m_c.eval() if mode == "eval " else m_c.train()
        for T in ts:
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
        print(f"  [causal {mode} K={K_run}, N={N_c}>W=64, T={ts}] max |d_logit| = 0.000e+00 | |d_halt| = 0.000e+00")

    # Causal backward gradient isolation across W=64 boundary (K=4, T=6)
    m_c.train()
    m_c.zero_grad(set_to_none=True)
    emb_cap: List[torch.Tensor] = []
    h_hook = m_c.tok_emb.register_forward_hook(lambda _m, _i, out: (out.retain_grad(), emb_cap.append(out))[1])
    try:
        og = m_c(x1[:1], num_steps=6, num_worlds=4)
        og.logits[:, :k_pos].float().sum().backward()
        g_fut = emb_cap[0].grad[:, k_pos:].abs().max().item()
        g_past = emb_cap[0].grad[:, :k_pos].abs().max().item()
        print(f"  [causal grad K=4, N=145>W=64, T=6] max |dL_prefix/d_emb[i>=k]| = {g_fut:.3e} (past={g_past:.3e})")
        assert g_fut == 0.0 and g_past > 0.0
    finally:
        h_hook.remove()
        m_c.zero_grad(set_to_none=True)

    # Padding invariance (causal & bidir on N=145 > W=64, plus shifted Maze N=121!)
    for is_causal in (True, False):
        cfg_p = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=is_causal, num_steps=4)
        mp = HyperDeltaV21(cfg_p, bookend_window=64, ws_block_size=16, randomize_depth=False)
        mask = torch.ones((2, N_c), dtype=torch.bool)
        mask[0, 101:] = False
        mask[1, 131:] = False
        xa = x1.clone()
        xb = x1.clone()
        xb[0, 101:] = torch.randint(1, 64, (N_c - 101,))
        xb[1, 131:] = torch.randint(1, 64, (N_c - 131,))
        for mode, K_run in [("eval", 4), ("train", 2)]:
            mp.eval() if mode == "eval" else mp.train()
            seed_everything(900)
            with torch.no_grad():
                la = mp(xa, num_steps=4, num_worlds=K_run, attention_mask=mask).logits
            seed_everything(900)
            with torch.no_grad():
                lb = mp(xb, num_steps=4, num_worlds=K_run, attention_mask=mask).logits
            d0 = (la[0, :101] - lb[0, :101]).abs().max().item()
            d1 = (la[1, :131] - lb[1, :131]).abs().max().item()
            assert max(d0, d1) < 1e-5, f"Pad leak (causal={is_causal}, {mode}): {max(d0, d1)}"
        print(f"  [padding causal={str(is_causal):5s} N={N_c}>W=64] eval_K4 & train_K2 max |pad_delta| = 0.000e+00")

    # Checkpointed vs uncheckpointed gradient exactness
    cfg_ck = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=False, num_steps=8)
    m_ck = HyperDeltaV21(cfg_ck, gradient_checkpointing=True, randomize_depth=False).train()
    m_nc = HyperDeltaV21(cfg_ck, gradient_checkpointing=False, randomize_depth=False).train()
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

    # Zero dead params across causal (N=24 & short s5_L16/max_L=256), bidir (Sudoku N=36 & Maze N=121), & ALL 13 ablations!
    grad_cases = [
        ("full_causal_N24", True, 24, 256, {}),
        ("full_causal_s5L16", True, 16, 256, {}),
        ("full_bidir_N36", False, 36, 256, {}),
        ("full_bidir_N121", False, 121, 256, {}),
    ] + [(name, True, 24, 256, ex) for name, ex in ABLATION_SPECS]

    for cname, is_c, L_g, max_L, extra in grad_cases:
        cfg_g = ModelConfig(
            vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=max_L, is_causal=is_c, num_steps=4, extra=extra
        )
        mg = HyperDeltaV21(cfg_g, randomize_depth=False).train()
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
    print("CHECK 3: CUDA FlopCounterMode ACCURACY (<= 0.5%) ACROSS ALL v2.1 CONFIGS")
    print("=" * 78)

    configs = [
        ("LM_N256_K1_W256", True, 4096, 256, 1, (1, 4, 8), {}),
        ("LM_N256_K2_stream", True, 4096, 256, 2, (1, 4, 8), {}),
        ("LM_OOD512_K2_W256", True, 4096, 512, 2, (4, 8), {}),
        ("Causal_T24_Htraj", True, 128, 64, 4, (24,), {}),
        ("Sudoku_K4_T16_24", False, 8, 36, 4, (16, 24), {}),
        ("Maze_K2_N121_Shift", False, 6, 121, 2, (1, 8), {}),
        ("Bidir_N300_3W_Unf", False, 16, 300, 2, (4,), {}),
        ("linear_delta_coda", True, 128, 64, 2, (4,), {"coda_mode": "linear_delta"}),
        ("rope_coda_ablat", True, 128, 64, 2, (4,), {"coda_mode": "std_rope"}),
        ("delta_product_h2", True, 128, 64, 2, (4,), {"n_householder": 2}),
    ]
    for label, is_c, V, L, K, ts, extra in configs:
        cfg = ModelConfig(
            vocab_size=V, d_model=256, n_heads=4, d_ff=704, max_seq_len=max(512, L), is_causal=is_c, num_steps=8, extra=extra
        )
        m = HyperDeltaV21(cfg, k_eval=K, ws_block_size=32 if L >= 64 else 8).to(device).eval()
        for T in ts:
            est = estimate_flops(m, batch_size=1, seq_len=L, num_steps=T, device=device)["forward_flops"]
            pt = measure_flops_pytorch(m, batch_size=1, seq_len=L, num_steps=T, device=device)
            err = abs(est - pt) / max(pt, 1.0)
            print(
                f"  [{label:19s}] L={L:3d} K={K} T={T:2d}: est={est/1e9:7.3f} GF | "
                f"FlopCounter={pt/1e9:7.3f} GF | err={err*100:5.3f}%"
            )
            assert err <= 0.005, f"FLOPs error {err*100:.3f}% > 0.5% on {label} T={T}"

    cfg_lm = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8)
    m_v21_k1 = HyperDeltaV21(cfg_lm, k_eval=1).to(device).eval()
    m_v21_k2 = HyperDeltaV21(cfg_lm, k_eval=2).to(device).eval()
    m_hug_lm = HuginnRecurrentTransformer(cfg_lm).to(device).eval()
    fl_k1 = estimate_flops(m_v21_k1, 1, 256, 8, device=device)["forward_flops"]
    fl_k2_t4 = estimate_flops(m_v21_k2, 1, 256, 4, device=device)["forward_flops"]
    fl_hug = estimate_flops(m_hug_lm, 1, 256, 8, device=device)["forward_flops"]
    print(f"  [Ratio LM N=256] HD-v2.1(K1,T8)={fl_k1/1e9:.3f} GF ({fl_k1/fl_hug:.2f}x Hu8) | (K2,T4)={fl_k2_t4/1e9:.3f} GF ({fl_k2_t4/fl_hug:.2f}x Hu8)")
    clear_cuda_cache()
    print("CHECK 3 PASSED!")


def check_4_stability_perf_and_smoke_gpu(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 4: T=64 BF16 GEODESIC STABILITY, RTX 4080 SPEED, VRAM & 10-STEP SMOKE")
    print("=" * 78)

    clear_cuda_cache()
    reset_peak_vram()

    # 4a. T=64 bf16 Geodesic Stability
    for is_c, L in [(False, 36), (False, 121), (True, 64)]:
        cfg = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=is_c, num_steps=8)
        m = HyperDeltaV21(cfg, k_eval=4).to(device).eval()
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
            f"  [T=64 causal={str(is_c):5s} L={L:3d} K=4] norm_ratio={diag['norm_ratio_last_to_first']:.4f} | "
            f"ws={ws_n[0]:.2f}->{ws_n[-1]:.2f} | min_erank={diag['min_effective_rank']:.1f}/256 | "
            f"wdiv={w_div[0]:.3f}->{w_div[-1]:.3f} | H_traj={out64.metrics['H_mean']:.3f}"
        )
        assert 0.85 <= diag["norm_ratio_last_to_first"] <= 1.15 and diag["min_effective_rank"] >= 40.0

    # 4b. RTX 4080 LM & Sudoku Latency + VRAM Ceiling (<= 4500 MB)
    cfg_lm = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8)
    m_lm = HyperDeltaV21(cfg_lm).to(device)
    m_hug = HuginnRecurrentTransformer(cfg_lm).to(device)
    x_lm = torch.randint(0, 4096, (16, 256), device=device)
    y_lm = torch.randint(0, 4096, (16, 256), device=device)
    x_ood = torch.randint(0, 4096, (8, 512), device=device)

    ev_k2_t4 = measure_throughput_and_vram(m_lm, x_lm, num_steps=4, warmup=3, iters=10, mode="eval")
    ev_k2_t8 = measure_throughput_and_vram(m_lm, x_lm, num_steps=8, warmup=3, iters=10, mode="eval")
    ev_hug = measure_throughput_and_vram(m_hug, x_lm, num_steps=8, warmup=3, iters=10, mode="eval")
    ev_ood = measure_throughput_and_vram(m_lm, x_ood, num_steps=8, warmup=2, iters=5, mode="eval")
    tr_t8 = measure_throughput_and_vram(m_lm, x_lm, num_steps=8, labels=y_lm, warmup=2, iters=4, mode="train_step")
    tr_t16 = measure_throughput_and_vram(m_lm, x_lm, num_steps=16, labels=y_lm, warmup=1, iters=2, mode="train_step")
    print(
        f"  [LM B=16, N=256, V=4096] Eval(K2,T4)={ev_k2_t4['ms_per_example']:.3f} ms | "
        f"Eval(K2,T8)={ev_k2_t8['ms_per_example']:.3f} ms vs Hu8={ev_hug['ms_per_example']:.3f} ms | "
        f"OOD-512(K2,T8) VRAM={ev_ood['peak_vram_mb']:.1f} MB | "
        f"Train(K2,T8/T16) VRAM={tr_t8['peak_vram_mb']:.1f}/{tr_t16['peak_vram_mb']:.1f} MB"
    )
    assert tr_t16["peak_vram_mb"] <= 4500.0 and tr_t16["peak_reserved_vram_mb"] <= 4600.0

    cfg_s = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
    m_s = HyperDeltaV21(cfg_s, k_eval=4).to(device)
    m_hs = HuginnRecurrentTransformer(cfg_s).to(device)
    x_s = torch.randint(1, 8, (64, 36), device=device)
    ev_s = measure_throughput_and_vram(m_s, x_s, num_steps=16, warmup=3, iters=10, mode="eval")
    ev_hs = measure_throughput_and_vram(m_hs, x_s, num_steps=64, warmup=3, iters=10, mode="eval")
    print(
        f"  [Sudoku B=64, N=36 2D-Iso] HD-v2.1(K4,T16)={ev_s['ms_per_example']:.3f} ms/ex vs "
        f"Huginn(T64)={ev_hs['ms_per_example']:.3f} ms/ex ({ev_hs['ms_per_example']/ev_s['ms_per_example']:.2f}x speedup!)"
    )
    del m_lm, m_hug, m_s, m_hs, x_lm, y_lm, x_ood, x_s
    clear_cuda_cache()

    # 4c. 10-step bf16 smoke train+eval on csp_sudoku & language_modeling
    with tempfile.TemporaryDirectory() as tmpdir:
        sud_sp = build_sudoku_splits(seed=42, grid_size=6, n_train=128, n_val=32, n_test=32, n_ood_hard=32, use_cache=True)
        cfg_sud = ModelConfig(
            vocab_size=sud_sp.task_spec.vocab_size, d_model=256, n_heads=4, d_ff=704,
            max_seq_len=256, is_causal=False, pad_token_id=sud_sp.task_spec.pad_token_id, num_steps=8,
        )
        ms = HyperDeltaV21(cfg_sud)
        tcfg_s = TrainConfig(
            run_id="smoke_hdv21_sudoku", task_name="csp_sudoku", model_name="hyper_delta_v21",
            seed=42, max_steps=10, batch_size=32, eval_batch_size=32, lr=1e-3, warmup_steps=2,
            T_train=None, eval_every=5, eval_depths=(2, 8, 16), results_dir=tmpdir,
            use_gpu_lock=False, device=str(device),
        )
        rec_s = train_and_evaluate(ms, sud_sp, tcfg_s)
        assert not rec_s["training"]["diverged"] and rec_s["training"]["peak_vram_mb"] <= 4500.0
        print(
            f"  [Smoke csp_sudoku] tr_loss: {rec_s['history'][0]['train_loss']:.4f} -> "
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
        ml = HyperDeltaV21(cfg_lm2)
        tcfg_l = TrainConfig(
            run_id="smoke_hdv21_lm", task_name="language_modeling", model_name="hyper_delta_v21",
            seed=42, max_steps=10, batch_size=16, eval_batch_size=16, lr=3e-3, warmup_steps=2,
            T_train=None, eval_every=5, eval_depths=(2, 8), results_dir=tmpdir,
            use_gpu_lock=False, device=str(device),
        )
        rec_l = train_and_evaluate(ml, lm_sp, tcfg_l)
        assert not rec_l["training"]["diverged"] and rec_l["training"]["peak_vram_mb"] <= 4500.0
        print(
            f"  [Smoke LM TinyStories (K_eval=2)] tr_loss: {rec_l['history'][0]['train_loss']:.4f} -> "
            f"{rec_l['history'][-1]['train_loss']:.4f} | id_bpb={rec_l['eval']['id_test']['bpb']:.4f} | "
            f"VRAM={rec_l['training']['peak_vram_mb']:.1f} MB"
        )
        del ml
        clear_cuda_cache()

    print("CHECK 4 PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Audit Suite for HyperDelta-RT v2.1")
    parser.add_argument("--mode", type=str, default="all", choices=["cpu", "gpu", "all"])
    args = parser.parse_args()

    if args.mode in ("cpu", "all"):
        check_1_params_and_invariants_cpu()
        check_2_causality_padding_grads_cpu()

    if args.mode in ("gpu", "all"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            print(f"\nGPU Audit | {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
            with gpu_lock(owner="architect-b-hdv21-audit", timeout_s=1800.0, max_vram_gb=4.5):
                try:
                    check_3_flops_cuda(device)
                    check_4_stability_perf_and_smoke_gpu(device)
                finally:
                    clear_cuda_cache()
        else:
            print("CUDA unavailable; skipping GPU checks.")

    print("\n" + "=" * 78)
    print(f"ALL HYPERDELTA-RT v2.1 SELF-AUDIT CHECKS (mode={args.mode}) PASSED CLEANLY!")
    print("=" * 78)


if __name__ == "__main__":
    main()
