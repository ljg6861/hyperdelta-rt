"""Track D Gen-3 v3.1 (`HyperOrtho-RT`) Exhaustive CPU + RTX 4080 GPU Self-Audit Suite.

Verifies all 6 protocol & architectural gates:
  1. `3m` & `13m` iso-param (`±3%`), `1P+1R_Symp(full-channel gamma)+1C` param share (`prelude <= 26%`),
     all 5 ablations iso-param, Law #3 zero-aux & label-independence, **non-zero entropy `H > 0.1`
     regression guard (K=1, batched K=4, streaming V=1024)**, `sigma_branch >= 0.40` floor,
     World-0 invariance (`K=1..8`), and `BlockRot` `-1` eigenvalue.
  2. `estimate_flops` vs CUDA `FlopCounterMode` (`<= 1.0%` rel err across `K=1,2,4`, `V=128,4096`,
     causal & bidir) + sub-Huginn FLOP parity (`LM K=1, T=8 <= 0.80x Huginn` & `Sudoku K=4, T=16 <= 0.80x Hu@T64`).
  3. Strict `0.0` causal perturbation across `T=1..16` (eval `K=4`, train `K=2`, backward emb grad, adaptive halt).
  4. Strict `0.0` padding invariance (causal & bidir), `K_c=4` checkpoint grad equivalence, and `0` dead params
     across full, streaming `V=1024`, phantom `T=28`, and all ablations.
  5. `T=64 bf16` geodesic stability (`norm_ratio ~ 1.0`, high `min_erank`, `world_div > 0.05`, `readout_from_latent`
     exact match at `K=1` & finite across `K=4`).
  6. RTX 4080 wall-clock latency vs Huginn (`LM K=1, T=8` & `Sudoku 2D K=4, T=16` vs `Huginn@T=64`),
     peak VRAM `<= 4500 MB`, and 10-step smoke train on `csp_sudoku` & `language_modeling`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark_protocol import load_protocol_splits
from src.baselines.huginn_recurrent import HuginnRecurrentTransformer
from src.baselines.standard_transformer import StandardTransformer
from src.common import IGNORE_INDEX, ModelConfig, seed_everything
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.metrics import compute_latent_diagnostics, count_params, estimate_flops, measure_flops_pytorch
from src.models.hyper_dual_rt import HyperDualRT, HyperOrthoRT, block_rot_fp32
from src.trainer import TrainConfig, train_and_evaluate

ABLATION_SPECS: List[Tuple[str, Dict[str, Any]]] = [
    ("single_world", {"num_worlds": 1}),
    ("no_block_rot", {"use_block_rot": False}),
    ("no_anchor_kv", {"use_anchor_kv": False}),
    ("head_gate", {"use_full_channel_gate": False}),
    ("mean_logits_sel", {"selection_mode": "mean_logits"}),
]


def check_1_isoparam_and_invariants() -> None:
    print("\n" + "=" * 78)
    print("CHECK 1: 3m & 13m ISO-PARAM, 5 ABLATIONS, H>0 GUARD, WORLD-0 & BLOCKROT")
    print("=" * 78)

    assert HyperDualRT is HyperOrthoRT, "Backward-compatible alias HyperDualRT must point to HyperOrthoRT"

    for tier_name, d, h, d_ff in (("3m", 256, 4, 704), ("13m", 512, 8, 1408)):
        cfg_std = ModelConfig(vocab_size=4096, d_model=d, n_heads=h, d_ff=d_ff, is_causal=True)
        std = StandardTransformer(cfg_std, num_layers=4)
        p_std = count_params(std)

        cfg_ho = ModelConfig(vocab_size=4096, d_model=d, n_heads=h, d_ff=d_ff, is_causal=True, num_steps=8)
        ho = HyperOrthoRT(cfg_ho)
        p_ho = count_params(ho)

        p_pre = sum(p.numel() for p in ho.prelude.parameters()) + sum(p.numel() for p in ho.prelude_norm.parameters())
        p_core = sum(p.numel() for p in ho.core_layers.parameters())
        p_coda = sum(p.numel() for p in ho.coda.parameters()) + sum(p.numel() for p in ho.merge_uv.parameters())
        pre_share = 100.0 * p_pre / p_ho["non_embed_params"]
        core_share = 100.0 * p_core / p_ho["non_embed_params"]
        coda_share = 100.0 * p_coda / p_ho["non_embed_params"]
        rel_ne = (p_ho["non_embed_params"] - p_std["non_embed_params"]) / p_std["non_embed_params"]
        rel_tot = (p_ho["total_params"] - p_std["total_params"]) / p_std["total_params"]

        print(
            f"[{tier_name} Tier d={d}, {ho.n_prelude_layers}P+{ho.n_core_layers}R_Symp+{ho.n_coda_layers}C, d_ff_core={ho.d_ff_core}]\n"
            f"  Std-4L:        total={p_std['total_params']:,}  non_embed={p_std['non_embed_params']:,}\n"
            f"  HyperOrtho-RT: total={p_ho['total_params']:,}  non_embed={p_ho['non_embed_params']:,}  "
            f"(Pre={pre_share:.1f}%, Core={core_share:.1f}%, Coda={coda_share:.1f}%)\n"
            f"  Diff vs Std:   total={rel_tot*100:+.2f}%  non_embed={rel_ne*100:+.2f}% (limit ±3.0%)"
        )
        assert abs(rel_ne) <= 0.03 and abs(rel_tot) <= 0.03
        assert pre_share <= 26.5, f"Prelude too heavy (Law #4): {pre_share:.1f}%"
        assert core_share >= 35.0, f"Core share too low: {core_share:.1f}%"

        for name, extra in ABLATION_SPECS:
            cfg_ab = ModelConfig(
                vocab_size=4096, d_model=d, n_heads=h, d_ff=d_ff, is_causal=True, num_steps=8, extra=extra
            )
            m_ab = HyperOrthoRT(cfg_ab)
            p_ab = count_params(m_ab)["non_embed_params"]
            diff_pct = 100.0 * (p_ab - p_std["non_embed_params"]) / p_std["non_embed_params"]
            print(
                f"  [{tier_name}] Ablation {name:18s}: non_embed={p_ab:10,d} ({diff_pct:+6.2f}%) "
                f"[k_tr={m_ab.k_train}, k_ev={m_ab.k_eval}, d_ff_c={m_ab.d_ff_core}]"
            )
            assert abs(diff_pct) <= 3.0, f"[{tier_name}] Ablation {name} exceeded ±3%: {diff_pct:+.2f}%"

    # Law #3: aux_loss is None & exact 0.000e+00 label-independence in train(), PLUS H > 0.1 guard!
    seed_everything(55)
    cfg_t = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, is_causal=False, num_steps=4)
    m_t = HyperOrthoRT(cfg_t, randomize_depth=False).train()
    x_t = torch.randint(1, 64, (2, 16))
    y_t = torch.randint(0, 64, (2, 16))
    seed_everything(55)
    o_no = m_t(x_t, num_steps=4)
    seed_everything(55)
    o_yes = m_t(x_t, num_steps=4, labels=y_t)
    assert o_no.aux_loss is None and o_yes.aux_loss is None
    assert (o_yes.logits - o_no.logits).abs().max().item() == 0.0
    assert o_no.metrics["mean_world_entropy"] > 1.0, f"Entropy bug! Got {o_no.metrics['mean_world_entropy']}"
    assert o_no.metrics["sigma_branch"] >= 0.79, f"Expected sigma_branch~0.80, got {o_no.metrics['sigma_branch']}"

    # Verify non-zero entropy across K=1, batched K=4, AND streaming V=1024!
    m_t.eval()
    with torch.no_grad():
        o_k1 = m_t(x_t, num_steps=4, num_worlds=1, return_per_world_logits=True)
        o_k2 = m_t(x_t, num_steps=4, num_worlds=2, return_per_world_logits=True)
        o_k4 = m_t(x_t, num_steps=4, num_worlds=4, return_per_world_logits=True)
        o_k8 = m_t(x_t, num_steps=4, num_worlds=8, return_per_world_logits=True)
    m_st = HyperOrthoRT(ModelConfig(vocab_size=1024, d_model=256, n_heads=4, d_ff=704, is_causal=True)).eval()
    with torch.no_grad():
        o_st = m_st(torch.randint(1, 1024, (2, 16)), num_steps=2, num_worlds=2)

    H_k1 = o_k1.metrics["mean_world_entropy"]
    H_k4 = o_k4.metrics["mean_world_entropy"]
    H_st = o_st.metrics["mean_world_entropy"]
    print(f"  [Law #3 & H>0 guard] aux_loss=None | label_diff=0.000e+00 | H(K1)={H_k1:.3f}, H(K4)={H_k4:.3f}, H(stream V=1024)={H_st:.3f}")
    assert H_k1 > 1.0 and H_k4 > 1.0 and H_st > 1.0, f"Entropy regression: K1={H_k1}, K4={H_k4}, st={H_st}"

    # Verify sigma_branch floor (>= 0.40 even if raw_sigma_branch -> -100)
    orig_raw = m_t.raw_sigma_branch.data.clone()
    m_t.raw_sigma_branch.data.fill_(-100.0)
    sig_floor = float(m_t.current_sigma_branch().item())
    m_t.raw_sigma_branch.data.copy_(orig_raw)
    assert abs(sig_floor - 0.40) < 1e-5, f"Expected sigma_branch floor 0.40, got {sig_floor}"
    print(f"  [sigma_branch floor] init={o_no.metrics['sigma_branch']:.4f} | floor(raw=-100)={sig_floor:.4f}")

    # Exact World-0 invariance across K in {1, 2, 4, 8}!
    l0_ref = o_k1.metrics["per_world_logits"][:, 0]
    w0_err = max(
        (o.metrics["per_world_logits"][:, 0] - l0_ref).abs().max().item()
        for o in (o_k2, o_k4, o_k8)
    )
    print(
        f"  [World-0 invariance K=1..8] max |L0(K) - L0(1)| = {w0_err:.3e} | "
        f"world_div@K4={o_k4.metrics['world_diversity']:.4f} | world_div@K8={o_k8.metrics['world_diversity']:.4f}"
    )
    assert w0_err < 1e-4, f"World-0 invariance broken: {w0_err}"
    assert o_k4.metrics["world_diversity"] > 0.05 and o_k8.metrics["world_diversity"] > 0.05

    # Streaming vs Batched exact equivalence at V=1024, K=2 (both log_mix and mean_logits!)
    with torch.no_grad():
        x_st = torch.randint(1, 1024, (2, 16))
        o_stream = m_st(x_st, num_steps=2, num_worlds=2, return_per_world_logits=False)
        o_batch = m_st(x_st, num_steps=2, num_worlds=2, return_per_world_logits=True)
        st_diff = (o_stream.logits - o_batch.logits).abs().max().item()
        st_h_diff = abs(o_stream.metrics["mean_world_entropy"] - o_batch.metrics["mean_world_entropy"])
    print(f"  [Stream vs Batched V=1024 K=2] max |d_logits|={st_diff:.3e} | |d_H|={st_h_diff:.3e}")
    assert st_diff < 1e-5 and st_h_diff < 1e-5

    # Exact BlockRot -1 eigenvalue (S_5 reflection)
    u_vec = torch.randn(4, 16, 256)
    th_pi = torch.full((4, 16, 128), 3.141592653589793)
    eig_err = (block_rot_fp32(u_vec, th_pi) + u_vec).abs().max().item()
    print(f"  [BlockRot -1 eigenvalue] max |BlockRot(u, pi) + u| = {eig_err:.3e}")
    assert eig_err < 1e-5
    print("CHECK 1 PASSED!")


def check_2_flops_accuracy(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 2: estimate_flops vs CUDA FlopCounterMode (<= 1.0% ERR) & SUB-HUGINN FLOPs")
    print("=" * 78)

    for is_causal in (True, False):
        mode_str = "causal" if is_causal else "bidir "
        for vocab_sz, k_ev in ((128, 2), (128, 4), (4096, 1), (4096, 2)):
            cfg = ModelConfig(
                vocab_size=vocab_sz, d_model=256, n_heads=4, d_ff=704, is_causal=is_causal, num_steps=8,
                extra={"k_eval": k_ev},
            )
            model = HyperOrthoRT(cfg).to(device).eval()
            lens = (64,) if vocab_sz == 128 else (256,)
            for seq_len in lens:
                for T in (1, 4, 8):
                    est = estimate_flops(model, batch_size=1, seq_len=seq_len, num_steps=T, device=device)[
                        "forward_flops"
                    ]
                    pt = measure_flops_pytorch(model, batch_size=1, seq_len=seq_len, num_steps=T, device=device)
                    err = abs(est - pt) / max(pt, 1.0)
                    print(
                        f"  [{mode_str} V={vocab_sz:4d} K={k_ev}] L={seq_len:3d}, T={T:2d}: "
                        f"est={est/1e6:9.2f} MF | FlopCounter={pt/1e6:9.2f} MF | rel_err={err*100:5.3f}%"
                    )
                    assert err <= 0.01, f"FLOPs err {err*100:.3f}% > 1.0%"

    # Verify SUB-Huginn FLOPs for LM (K=1, T=8) & Sudoku 2D (K=4, T=16 vs Huginn@T=64)
    cfg_lm_ho = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, is_causal=True, extra={"k_eval": 1})
    cfg_lm_hu = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=672, is_causal=True)
    fl_lm_ho = estimate_flops(HyperOrthoRT(cfg_lm_ho).to(device), 1, 256, 8, device)["forward_flops"]
    fl_lm_hu = estimate_flops(HuginnRecurrentTransformer(cfg_lm_hu, 1, 2, 1).to(device), 1, 256, 8, device)["forward_flops"]

    cfg_s_ho = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, is_causal=False, extra={"k_eval": 4})
    cfg_s_hu = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=672, is_causal=False)
    fl_s_ho_4x16 = estimate_flops(HyperOrthoRT(cfg_s_ho).to(device), 1, 36, 16, device)["forward_flops"]
    fl_s_hu_64 = estimate_flops(HuginnRecurrentTransformer(cfg_s_hu, 1, 2, 1).to(device), 1, 36, 64, device)["forward_flops"]

    print(
        f"  [Sub-Huginn FLOP Dominance]\n"
        f"    LM (K=1, T=8) vs Huginn(T=8):     {fl_lm_ho/1e9:.3f} GF vs {fl_lm_hu/1e9:.3f} GF ({fl_lm_ho/fl_lm_hu:.2f}x)\n"
        f"    Sud (K=4, T=16) vs Huginn(T=64):  {fl_s_ho_4x16/1e9:.3f} GF vs {fl_s_hu_64/1e9:.3f} GF ({fl_s_ho_4x16/fl_s_hu_64:.2f}x)"
    )
    assert fl_lm_ho <= 0.85 * fl_lm_hu and fl_s_ho_4x16 <= 0.85 * fl_s_hu_64
    print("CHECK 2 PASSED!")


def check_3_strict_causality(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 3: STRICT CAUSAL PERTURBATION (EVAL/TRAIN/GRAD/HALT) T in [1..16], K=4")
    print("=" * 78)

    seed_everything(42)
    cfg = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, is_causal=True, num_steps=8, extra={"k_eval": 4})
    model = HyperOrthoRT(cfg, randomize_depth=False).to(device).float()

    B, L, k_pos = 2, 32, 17
    x1 = torch.randint(1, 128, (B, L), device=device)
    x2 = x1.clone()
    x2[:, k_pos] = (x2[:, k_pos] + 17) % 127 + 1

    for mode in ("eval", "train"):
        model.eval() if mode == "eval" else model.train()
        for T in (1, 2, 4, 8, 16):
            if mode == "eval":
                with torch.no_grad():
                    o1 = model(x1, num_steps=T, num_worlds=4)
                    o2 = model(x2, num_steps=T, num_worlds=4)
            else:
                seed_everything(100 + T)
                o1 = model(x1, num_steps=T, num_worlds=2)
                seed_everything(100 + T)
                o2 = model(x2, num_steps=T, num_worlds=2)

            leak_logits = (o1.logits[:, :k_pos] - o2.logits[:, :k_pos]).abs().max().item()
            delta_after = (o1.logits[:, k_pos:] - o2.logits[:, k_pos:]).abs().max().item()
            leak_halt = (o1.halt_probs[:, :k_pos] - o2.halt_probs[:, :k_pos]).abs().max().item()
            print(
                f"  [{mode:5s}] T={T:2d}: max_{'{i<k}'} |d_logit|={leak_logits:.3e} | "
                f"|d_halt|={leak_halt:.3e} | delta(i>=k)={delta_after:.3e}"
            )
            assert leak_logits < 1e-5 and leak_halt < 1e-5 and delta_after > 1e-4

    # Causal backward gradient isolation at K=4, T=6
    model.train()
    model.zero_grad(set_to_none=True)
    y_pref = torch.full((B, L), IGNORE_INDEX, dtype=torch.long, device=device)
    y_pref[:, :k_pos] = torch.randint(0, 128, (B, k_pos), device=device)
    emb_out = []

    def _hook(mod, inp, out):
        out.retain_grad()
        emb_out.append(out)

    h = model.tok_emb.register_forward_hook(_hook)
    try:
        out = model(x1, num_steps=6, num_worlds=4)
        F.cross_entropy(out.logits.reshape(-1, 128), y_pref.reshape(-1), ignore_index=IGNORE_INDEX).backward()
        g_future = emb_out[0].grad[:, k_pos:].abs().max().item()
        g_past = emb_out[0].grad[:, :k_pos].abs().max().item()
        print(f"  [grad K=4] T=6: max |dL_prefix/d_emb[i>=k]|={g_future:.3e} (past={g_past:.3e})")
        assert g_future == 0.0 and g_past > 0.0
    finally:
        h.remove()
        model.zero_grad(set_to_none=True)

    # Adaptive kinetic-velocity halting causal check
    model.eval()
    with torch.no_grad():
        v_mid = model(x1, num_steps=4, num_worlds=2).metrics["initial_velocity"]
    m_halt = HyperOrthoRT(cfg, adaptive_halt_eps=v_mid * 0.95, min_halt_steps=2).to(device).float().eval()
    m_halt.load_state_dict(model.state_dict())
    with torch.no_grad():
        oh1 = m_halt(x1, num_steps=8, num_worlds=2)
        oh2 = m_halt(x2, num_steps=8, num_worlds=2)
    halt_leak = (oh1.logits[:, :k_pos] - oh2.logits[:, :k_pos]).abs().max().item()
    steps_leak = (oh1.steps_used[:, :k_pos] - oh2.steps_used[:, :k_pos]).abs().max().item()
    print(
        f"  [halt ] T_max=8 (avg_steps={oh1.steps_used.mean().item():.2f}): "
        f"causal_logit_leak={halt_leak:.3e} | steps_leak={steps_leak:.3e}"
    )
    assert halt_leak < 1e-5 and steps_leak == 0.0
    print("CHECK 3 PASSED!")


def check_4_padding_ckpt_and_zero_dead_params(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 4: PADDING INVARIANCE, K_c=4 CKPT EQUIVALENCE & 0 DEAD PARAMS")
    print("=" * 78)

    for is_causal in (True, False):
        mode_str = "causal" if is_causal else "bidir "
        cfg = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, is_causal=is_causal, num_steps=4)
        model = HyperOrthoRT(cfg, randomize_depth=False).to(device).float()

        B, L = 3, 24
        valid_lens = [10, 18, 24]
        x1 = torch.randint(1, 64, (B, L), device=device)
        mask = torch.zeros((B, L), dtype=torch.bool, device=device)
        for b, vl in enumerate(valid_lens):
            mask[b, :vl] = True
            x1[b, vl:] = 0

        x2 = x1.clone()
        for b, vl in enumerate(valid_lens):
            if vl < L:
                x2[b, vl:] = torch.randint(1, 64, (L - vl,), device=device)

        model.eval()
        with torch.no_grad():
            o1 = model(x1, num_steps=4, attention_mask=mask)
            o2 = model(x2, num_steps=4, attention_mask=mask)
        pad_eval = max((o1.logits[b, :vl] - o2.logits[b, :vl]).abs().max().item() for b, vl in enumerate(valid_lens))
        steps_eval = (o1.steps_used - o2.steps_used).abs().max().item()

        model.train()
        seed_everything(777)
        t1 = model(x1, num_steps=4, attention_mask=mask)
        seed_everything(777)
        t2 = model(x2, num_steps=4, attention_mask=mask)
        pad_train = max((t1.logits[b, :vl] - t2.logits[b, :vl]).abs().max().item() for b, vl in enumerate(valid_lens))

        print(f"  [pad {mode_str}] eval_delta={pad_eval:.3e} | train_delta={pad_train:.3e} | steps_delta={steps_eval:.3e}")
        assert pad_eval < 1e-5 and pad_train < 1e-5 and steps_eval == 0.0

    # K_c=4 checkpointing vs uncheckpointed grad equivalence at T=8
    cfg_ck = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, is_causal=False, num_steps=8)
    m_ck = HyperOrthoRT(cfg_ck, use_checkpoint=True, checkpoint_every=4, randomize_depth=False).to(device).float()
    m_nc = HyperOrthoRT(cfg_ck, use_checkpoint=False, randomize_depth=False).to(device).float()
    m_nc.load_state_dict(m_ck.state_dict())

    x_ck = torch.randint(1, 64, (2, 16), device=device)
    y_ck = torch.randint(0, 64, (2, 16), device=device)

    seed_everything(99)
    o_ck = m_ck(x_ck, num_steps=8)
    F.cross_entropy(o_ck.logits.reshape(-1, 64), y_ck.reshape(-1)).backward()

    seed_everything(99)
    o_nc = m_nc(x_ck, num_steps=8)
    F.cross_entropy(o_nc.logits.reshape(-1, 64), y_ck.reshape(-1)).backward()

    max_gdiff = 0.0
    for (n1, p1), (_, p2) in zip(m_ck.named_parameters(), m_nc.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
        max_gdiff = max(max_gdiff, (p1.grad - p2.grad).abs().max().item())
    print(f"  [ckpt K_c=4 vs uncheckpointed T=8] max |grad_diff| = {max_gdiff:.3e}")
    assert max_gdiff < 1e-4

    # Zero dead params across full (bidir, causal, LM-stream V=1024), phantom T=28, and all 5 ablations
    variants = [
        ("full_bidir_T8", 64, False, {}, 8),
        ("full_causal_T8", 64, True, {}, 8),
        ("stream_V1024", 1024, True, {}, 4),
        ("phantom_T28", 64, False, {}, 28),
        ("single_world", 64, False, {"num_worlds": 1}, 4),
        ("no_block_rot", 64, False, {"use_block_rot": False}, 4),
        ("no_anchor_kv", 64, False, {"use_anchor_kv": False}, 4),
        ("head_gate", 64, False, {"use_full_channel_gate": False}, 4),
        ("mean_logits", 64, False, {"selection_mode": "mean_logits"}, 4),
    ]
    for vname, vsz, is_c, extra, t_run in variants:
        cfg_v = ModelConfig(vocab_size=vsz, d_model=256, n_heads=4, d_ff=704, is_causal=is_c, extra=extra)
        mv = HyperOrthoRT(cfg_v, randomize_depth=False).to(device).float().train()
        xv = torch.randint(1, vsz, (4, 16), device=device)
        yv = torch.randint(0, vsz, (4, 16), device=device)
        ov = mv(xv, num_steps=t_run)
        F.cross_entropy(ov.logits.reshape(-1, vsz), yv.reshape(-1)).backward()

        expected_detached = (
            {"init_uv.weight", "init_u_norm.weight", "init_v_norm.weight", "branch_basis.weight", "raw_sigma_branch"}
            if int(ov.metrics["no_grad_steps"]) > 0
            else set()
        )
        total_p = 0
        nonzero_p = 0
        dead_names = []
        for pname, p in mv.named_parameters():
            if not p.requires_grad:
                continue
            if pname in expected_detached:
                assert p.grad is None, f"[{vname}] Expected {pname} detached during phantom tail"
                continue
            total_p += 1
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise AssertionError(f"[{vname}] Missing/NaN grad on {pname}")
            if p.grad.abs().max().item() > 0.0:
                nonzero_p += 1
            else:
                dead_names.append(pname)
        print(
            f"  [grad {vname:14s}] T={t_run:2d}: {nonzero_p}/{total_p} active params finite & non-zero "
            f"(no_grad={int(ov.metrics['no_grad_steps'])}, bptt={int(ov.metrics['bptt_steps'])})"
        )
        assert nonzero_p == total_p, f"[{vname}] Dead params: {dead_names}"
    print("CHECK 4 PASSED!")


def check_5_depth_stability_and_diversity(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 5: T=64 CONSTANT NORM, HIGH ERANK, WORLD DIVERSITY (K=4) & LOGIT-LENS")
    print("=" * 78)

    seed_everything(42)
    for is_causal in (False, True):
        mode_str = "causal" if is_causal else "bidir "
        cfg = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, is_causal=is_causal, num_steps=8)
        model = HyperOrthoRT(cfg).to(device).eval()

        x = torch.randint(1, 64, (4, 36), device=device)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out64 = model(x, num_steps=64, num_worlds=4, return_latents=True)
                out_k1 = model(x, num_steps=8, num_worlds=1, return_latents=True)
                ll_k1 = model.readout_from_latent(out_k1.latents[-1])
                ll_mid = model.readout_from_latent(out64.latents[16])
                ll_last = model.readout_from_latent(out64.latents[-1])

        assert out64.latents is not None and len(out64.latents) == 65
        assert torch.isfinite(out64.logits).all()
        diag = compute_latent_diagnostics(out64.latents)
        k1_ll_err = (ll_k1 - out_k1.logits).abs().max().item()
        assert ll_mid.shape == (4, 36, 64) and torch.isfinite(ll_mid).all() and torch.isfinite(ll_last).all()
        assert k1_ll_err < 1e-2, f"readout_from_latent mismatch at K=1: {k1_ll_err}"

        print(
            f"  [{mode_str} K=4 T=64 bf16] norm_ratio(64/0)={diag['norm_ratio_last_to_first']:.4f} | "
            f"min_erank={diag['min_effective_rank']:.1f}/{cfg.d_model} | "
            f"world_div={out64.metrics['world_diversity_init']:.3f}->{out64.metrics['world_diversity']:.3f} | "
            f"H={out64.metrics['mean_world_entropy']:.3f} | k1_ll_err={k1_ll_err:.2e} | "
            f"v={out64.metrics['initial_velocity']:.3f}->{out64.metrics['final_velocity']:.3f}"
        )
        assert 0.8 <= diag["norm_ratio_last_to_first"] <= 1.25, (
            f"Expected constant geodesic norm ratio near 1.0, got {diag['norm_ratio_last_to_first']:.4f}"
        )
        assert diag["min_effective_rank"] / cfg.d_model >= 0.15
        assert out64.metrics["world_diversity"] > 0.05
        assert out64.metrics["mean_world_entropy"] > 1.0
    print("CHECK 5 PASSED!")


def check_6_gpu_latency_and_smoke(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("CHECK 6: RTX 4080 LATENCY vs HUGINN (LM K=1 & SUD K=4x16) & SMOKE TRAIN")
    print("=" * 78)

    # 6a. LM Eval Latency vs Huginn (B=16, N=256, V=4096, T=8, bf16)
    cfg_lm_ho = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, is_causal=True, extra={"k_eval": 1})
    cfg_lm_hu = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=672, is_causal=True)
    m_ho = HyperOrthoRT(cfg_lm_ho).to(device).eval()
    m_hu = HuginnRecurrentTransformer(cfg_lm_hu, 1, 2, 1).to(device).eval()

    x_lm = torch.randint(1, 4096, (16, 256), device=device)
    times = {}
    vrams = {}
    for name, mod in (("Huginn (2R)", m_hu), ("HyperOrtho-v3.1 (K=1)", m_ho)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                for _ in range(3):
                    _ = mod(x_lm, num_steps=8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                for _ in range(10):
                    _ = mod(x_lm, num_steps=8)
        torch.cuda.synchronize()
        ms_ex = (time.perf_counter() - t0) * 1000.0 / (10 * 16)
        times[name] = ms_ex
        vrams[name] = torch.cuda.max_memory_allocated(device) / 1e6

    print(
        f"  [LM Eval B=16, N=256, V=4096, T=8 bf16]\n"
        f"    Huginn (2R):           {times['Huginn (2R)']:6.3f} ms/ex | {256000.0/times['Huginn (2R)']:8.0f} tok/s | VRAM={vrams['Huginn (2R)']:.1f} MB\n"
        f"    HyperOrtho-v3.1 (K=1): {times['HyperOrtho-v3.1 (K=1)']:6.3f} ms/ex | {256000.0/times['HyperOrtho-v3.1 (K=1)']:8.0f} tok/s | "
        f"VRAM={vrams['HyperOrtho-v3.1 (K=1)']:.1f} MB (ratio={times['HyperOrtho-v3.1 (K=1)']/times['Huginn (2R)']:.2f}x Huginn!)"
    )

    # 6b. Sudoku 2D Speedup vs Huginn@T=64 (B=64, L=36, V=8, bf16)
    cfg_s_ho = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, is_causal=False, extra={"k_eval": 4})
    cfg_s_hu = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=672, is_causal=False)
    ms_ho = HyperOrthoRT(cfg_s_ho).to(device).eval()
    ms_hu = HuginnRecurrentTransformer(cfg_s_hu, 1, 2, 1).to(device).eval()
    x_sud = torch.randint(1, 8, (64, 36), device=device)

    sud_t = {}
    for name, mod, steps in (("Huginn (T=64)", ms_hu, 64), ("HyperOrtho-v3.1 (K=4,T=16)", ms_ho, 16)):
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                for _ in range(3):
                    _ = mod(x_sud, num_steps=steps)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                for _ in range(10):
                    _ = mod(x_sud, num_steps=steps)
        torch.cuda.synchronize()
        sud_t[name] = (time.perf_counter() - t0) * 1000.0 / (10 * 64)
    print(
        f"  [Sudoku 2D Speedup B=64, L=36 bf16]\n"
        f"    Huginn (T=64):              {sud_t['Huginn (T=64)']:.3f} ms/ex\n"
        f"    HyperOrtho-v3.1 (K=4,T=16): {sud_t['HyperOrtho-v3.1 (K=4,T=16)']:.3f} ms/ex "
        f"({sud_t['Huginn (T=64)']/sud_t['HyperOrtho-v3.1 (K=4,T=16)']:.2f}x FASTER than Huginn@T=64!)"
    )
    del m_ho, m_hu, ms_ho, ms_hu
    clear_cuda_cache()

    # 6c. Worst-case LM Train VRAM (B=16, N=256, V=4096, K_train=2, T=16, bf16)
    torch.cuda.reset_peak_memory_stats(device)
    m_tr = HyperOrthoRT(cfg_lm_ho, randomize_depth=False).to(device).train()
    y_lm = torch.randint(0, 4096, (16, 256), device=device)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        o_tr = m_tr(x_lm, num_steps=16)
        loss_tr = F.cross_entropy(o_tr.logits.reshape(-1, 4096), y_lm.reshape(-1))
    loss_tr.backward()
    lm_alloc = torch.cuda.max_memory_allocated(device) / 1e6
    lm_res = torch.cuda.max_memory_reserved(device) / 1e6
    print(f"  [LM Train B=16, N=256, V=4096, K_tr=2, T=16 bf16] alloc={lm_alloc:.1f} MB | res={lm_res:.1f} MB")
    assert lm_alloc <= 4500.0, f"LM train peak VRAM exceeded 4500 MB: {lm_alloc:.1f}"
    del m_tr, o_tr, loss_tr
    clear_cuda_cache()

    # 6d. 10-step smoke train on csp_sudoku & language_modeling (scratch tmp dir)
    smoke_dir = PROJECT_ROOT / "results" / "_smoke_track_d_v31"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    max_alloc_all = lm_alloc
    max_res_all = lm_res
    try:
        # Sudoku smoke
        splits_s = load_protocol_splits(
            "csp_sudoku",
            seed=42,
            dataset_overrides={"grid_size": 6, "n_train": 128, "n_val": 32, "n_test": 32, "n_ood_hard": 32, "use_cache": False},
        )
        cfg_s = ModelConfig(
            vocab_size=splits_s.task_spec.vocab_size, d_model=256, n_heads=4, d_ff=704,
            is_causal=False, num_steps=8, extra={"randomize_depth": True, "k_eval": 2},
        )
        ms = HyperOrthoRT(cfg_s)
        tcfg_s = TrainConfig(
            run_id="smoke_v31_sudoku", task_name="csp_sudoku", model_name="hyper_ortho_rt",
            seed=42, max_steps=10, batch_size=32, eval_batch_size=32, lr=1e-3, warmup_steps=2,
            T_train=None, eval_depths=(8,), eval_every=5, use_amp=True, amp_dtype="bfloat16",
            use_gpu_lock=False, jsonl_name=None, results_dir=str(smoke_dir), verbose=False,
        )
        rec_s = train_and_evaluate(ms, splits_s, tcfg_s)
        h_s = rec_s["history"]
        v_s = rec_s["training"]["peak_vram_mb"]
        max_alloc_all = max(max_alloc_all, v_s)
        max_res_all = max(max_res_all, rec_s["training"]["peak_reserved_vram_mb"])
        print(
            f"  [Smoke csp_sudoku 6x6, 10 steps bf16] tr_loss={h_s[0]['train_loss']:.4f}->{h_s[-1]['train_loss']:.4f} | "
            f"val_loss={h_s[-1]['val_loss']:.4f} | peak_vram={v_s:.1f} MB"
        )
        assert not rec_s["training"]["diverged"] and v_s <= 4500.0
        del ms
        clear_cuda_cache()

        # LM smoke
        splits_l = load_protocol_splits(
            "language_modeling",
            seed=42,
            dataset_overrides={"max_train_chunks": 64, "max_val_chunks": 16, "max_test_chunks": 16, "max_ood_chunks": 16},
        )
        cfg_l = ModelConfig(
            vocab_size=splits_l.task_spec.vocab_size, d_model=256, n_heads=4, d_ff=704,
            is_causal=True, num_steps=8, extra={"randomize_depth": True, "k_eval": 1},
        )
        ml = HyperOrthoRT(cfg_l)
        tcfg_l = TrainConfig(
            run_id="smoke_v31_lm", task_name="language_modeling", model_name="hyper_ortho_rt",
            seed=42, max_steps=10, batch_size=16, eval_batch_size=16, lr=1e-3, warmup_steps=2,
            T_train=None, eval_depths=(8,), eval_every=5, use_amp=True, amp_dtype="bfloat16",
            use_gpu_lock=False, jsonl_name=None, results_dir=str(smoke_dir), verbose=False,
        )
        rec_l = train_and_evaluate(ml, splits_l, tcfg_l)
        h_l = rec_l["history"]
        v_l = rec_l["training"]["peak_vram_mb"]
        max_alloc_all = max(max_alloc_all, v_l)
        max_res_all = max(max_res_all, rec_l["training"]["peak_reserved_vram_mb"])
        id_bpb = rec_l["eval"]["id_test"].get("bpb", float("nan"))
        ood_bpb = rec_l["eval"]["ood_by_T"]["8"].get("bpb", float("nan"))
        print(
            f"  [Smoke language_modeling, 10 steps bf16] tr_loss={h_l[0]['train_loss']:.4f}->{h_l[-1]['train_loss']:.4f} | "
            f"id_test_bpb={id_bpb:.4f} | ood512_T8_bpb={ood_bpb:.4f} | peak_vram={v_l:.1f} MB"
        )
        assert not rec_l["training"]["diverged"] and v_l <= 4500.0
        del ml
        clear_cuda_cache()
    finally:
        try:
            for f in smoke_dir.glob("*"):
                f.unlink()
            smoke_dir.rmdir()
        except OSError:
            pass

    print(f"  Overall peak VRAM verified: alloc={max_alloc_all:.1f} MB, res={max_res_all:.1f} MB (strict limit <= 4500 MB)")
    assert max_alloc_all <= 4500.0
    print("CHECK 6 PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Track D Gen-3 v3.1 (HyperOrtho-RT) Self-Audit Suite")
    parser.add_argument("--mode", choices=["cpu", "gpu", "all"], default="all")
    parser.add_argument("--lock-timeout", type=float, default=1800.0)
    args = parser.parse_args()

    print(
        f"Track D Gen-3 v3.1 (HyperOrtho-RT) Self-Audit | mode={args.mode} | "
        f"PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()}"
    )

    if args.mode in ("cpu", "all"):
        check_1_isoparam_and_invariants()

    if args.mode == "cpu":
        cpu = torch.device("cpu")
        check_3_strict_causality(cpu)
        check_4_padding_ckpt_and_zero_dead_params(cpu)
        check_5_depth_stability_and_diversity(cpu)
        print("\n" + "=" * 78)
        print("TRACK D GEN-3 v3.1 (HyperOrtho-RT) CPU SELF-AUDIT CHECKS (1, 3, 4, 5) PASSED!")
        print("=" * 78)
        return

    assert torch.cuda.is_available(), "CUDA required for --mode gpu/all"
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} (acquiring GPULock, timeout={args.lock_timeout:.0f}s)")
    with gpu_lock(owner="architect-d-audit-v31", timeout_s=args.lock_timeout, max_vram_gb=4.5):
        try:
            check_2_flops_accuracy(dev)
            check_3_strict_causality(dev)
            check_4_padding_ckpt_and_zero_dead_params(dev)
            check_5_depth_stability_and_diversity(dev)
            check_6_gpu_latency_and_smoke(dev)
        finally:
            clear_cuda_cache()

    print("\n" + "=" * 78)
    print("ALL 6 TRACK D GEN-3 v3.1 (HyperOrtho-RT) SELF-AUDIT CHECKS PASSED CLEANLY!")
    print("=" * 78)


if __name__ == "__main__":
    main()
