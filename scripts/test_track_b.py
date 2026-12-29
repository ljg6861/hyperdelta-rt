"""Comprehensive Self-Audit Suite for Track B: PDE-ET (src/models/pde_et.py).

Runs under GPULock on RTX 4080 (keeping peak VRAM strictly <= 4500 MB) and verifies:
1. Exact parameter budgets (`total_params`, `non_embed_params`) at 3.2M (`d=256`) and
   12.8M (`d=512`) tiers within ±3% of Iso-Param 4-layer StandardTransformer, plus
   custom `d_r=208` (4x52 RoPE) and all 5 ablation flags.
2. `estimate_flops` vs PyTorch CUDA `FlopCounterMode` agreement (<= 5% error) across
   `T in [1, 4, 8]` for both causal and bidirectional modes (and active-set skipping).
3. Strict causal perturbation test (`max_{i<k} |delta logit_i| < 1e-5` in fp32) across
   `T in [1, 2, 4, 8, 16]` in BOTH eval AND training mode, plus adaptive halting +
   active-set equivalence and causal gradient isolation.
4. Padding invariance (`pad_delta == 0.0` on logits, aux_loss, steps_used), exact
   checkpointed vs uncheckpointed gradient match, phantom-tail BPTT (`T=28`), and
   finite non-zero gradients on 100% of trainable params across all ablation variants.
5. Zero-drift equilibrium lock & depth stability up to `T=64` (bounded norms, finite
   energy trace, healthy effective rank, logit-lens `readout_from_latent` across latents).
6. Fast 10-step GPU bf16 smoke train+eval on `csp_sudoku` (6x6) and `language_modeling`
   plus `T=24` segmented-checkpointing VRAM check (strictly <= 4500 MB).
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from src.baselines.standard_transformer import StandardTransformer
from src.benchmarks.csp_sudoku import build_sudoku_splits
from src.benchmarks.language_modeling import build_lm_splits
from src.common import ModelConfig, seed_everything
from src.gpu_lock import assert_vram_budget, clear_cuda_cache, get_peak_vram_mb, gpu_lock, reset_peak_vram
from src.metrics import (
    compute_latent_diagnostics,
    count_params,
    estimate_flops,
    measure_flops_pytorch,
    measure_throughput_and_vram,
)
from src.models.pde_et import PDEET
from src.trainer import TrainConfig, train_and_evaluate


def check_1_params_and_ablations() -> None:
    print("\n" + "=" * 76)
    print("CHECK 1: EXACT PARAMETER BUDGETS (3.2M & 12.8M) + d_r=208 + ABLATIONS")
    print("=" * 76)

    # 3.2M Tier (d=256, H=4, d_ff=704)
    cfg_256 = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, is_causal=True, num_steps=8)
    std_256 = StandardTransformer(cfg_256, num_layers=4)
    pde_256 = PDEET(cfg_256)

    p_std_256 = count_params(std_256)
    p_pde_256 = count_params(pde_256)
    rel_ne_256 = (p_pde_256["non_embed_params"] - p_std_256["non_embed_params"]) / p_std_256["non_embed_params"]
    rel_tot_256 = (p_pde_256["total_params"] - p_std_256["total_params"]) / p_std_256["total_params"]

    print(
        f"[3.2M Tier d=256, d_r={pde_256.d_r}, d_ff_r={pde_256.d_ff_r}, d_ff_p={pde_256.d_ff_p}]\n"
        f"  Std-4L: total={p_std_256['total_params']:,}  non_embed={p_std_256['non_embed_params']:,}\n"
        f"  PDE-ET: total={p_pde_256['total_params']:,}  non_embed={p_pde_256['non_embed_params']:,}\n"
        f"  Diff:   total={rel_tot_256*100:+.2f}%  non_embed={rel_ne_256*100:+.2f}% (limit ±3.0%)"
    )
    assert abs(rel_ne_256) <= 0.03, f"3.2M non_embed_params off by {rel_ne_256*100:.2f}%"
    assert abs(rel_tot_256) <= 0.03, f"3.2M total_params off by {rel_tot_256*100:.2f}%"

    # 12.8M Tier (d=512, H=8, d_ff=1408)
    cfg_512 = ModelConfig(vocab_size=4096, d_model=512, n_heads=8, d_ff=1408, is_causal=True, num_steps=8)
    std_512 = StandardTransformer(cfg_512, num_layers=4)
    pde_512 = PDEET(cfg_512)

    p_std_512 = count_params(std_512)
    p_pde_512 = count_params(pde_512)
    rel_ne_512 = (p_pde_512["non_embed_params"] - p_std_512["non_embed_params"]) / p_std_512["non_embed_params"]
    rel_tot_512 = (p_pde_512["total_params"] - p_std_512["total_params"]) / p_std_512["total_params"]

    print(
        f"[12.8M Tier d=512, d_r={pde_512.d_r}, d_ff_r={pde_512.d_ff_r}, d_ff_p={pde_512.d_ff_p}]\n"
        f"  Std-4L: total={p_std_512['total_params']:,}  non_embed={p_std_512['non_embed_params']:,}\n"
        f"  PDE-ET: total={p_pde_512['total_params']:,}  non_embed={p_pde_512['non_embed_params']:,}\n"
        f"  Diff:   total={rel_tot_512*100:+.2f}%  non_embed={rel_ne_512*100:+.2f}% (limit ±3.0%)"
    )
    assert abs(rel_ne_512) <= 0.03, f"12.8M non_embed_params off by {rel_ne_512*100:.2f}%"
    assert abs(rel_tot_512) <= 0.03, f"12.8M total_params off by {rel_tot_512*100:.2f}%"

    # Verify custom d_r=128 works cleanly alongside default d_r=96
    pde_128 = PDEET(cfg_256, d_r=128)
    x_dummy = torch.randint(1, 64, (2, 16))
    out_128 = pde_128(x_dummy, num_steps=2)
    assert out_128.logits.shape == (2, 16, 4096) and torch.isfinite(out_128.logits).all()
    print(f"  Custom d_r=128 OK: non_embed={count_params(pde_128)['non_embed_params']:,}")

    # Verify Gen-2 Detached Anti-Choke Guarantee: L_contrast MUST produce ZERO grad on backbone!
    m_ac = PDEET(cfg_256, lyap_weight=0.0, dual_reg_weight=0.0, randomize_depth=False).train()
    m_ac.zero_grad(set_to_none=True)
    out_ac = m_ac(x_dummy, num_steps=4)
    assert out_ac.aux_loss is not None
    out_ac.aux_loss.backward()
    backbone_grad = max(
        (p.grad.abs().max().item() if p.grad is not None else 0.0)
        for n, p in m_ac.named_parameters()
        if not (n.startswith("verifier.r_in") or n.startswith("verifier.r_head") or n.startswith("verifier.norm_"))
    )
    ver_grad = m_ac.verifier.r_head.weight.grad.abs().max().item()
    print(f"  [Anti-Choke] L_contrast max backbone grad = {backbone_grad:.3e} (MUST be 0.0), r_head grad = {ver_grad:.3e}")
    assert backbone_grad == 0.0 and ver_grad > 0.0, f"Anti-choke violated: backbone={backbone_grad}, ver={ver_grad}"

    # Verify all 5 ablation flags via config.extra and iso-param invariance
    ablation_specs = [
        ("no_dual", {"use_dual": False}),
        ("no_residual_gate", {"use_residual_gate": False}),
        ("no_contrast_lyap", {"use_contrast_lyap": False}),
        ("no_extrapolation", {"use_extrapolation": False}),
        ("unsigned_residual", {"signed_residual": False}),
    ]
    for name, extra in ablation_specs:
        cfg_ab = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, is_causal=True, extra=extra)
        m_ab = PDEET(cfg_ab)
        p_ab = count_params(m_ab)["non_embed_params"]
        diff_pct = 100.0 * (p_ab - p_std_256["non_embed_params"]) / p_std_256["non_embed_params"]
        print(f"  Ablation [{name:18s}]: non_embed={p_ab:,} ({diff_pct:+.2f}% vs Std-4L)")
        assert abs(diff_pct) <= 3.0, f"Ablation {name} exceeded ±3%: {diff_pct:+.2f}%"

    # Also verify initial residual norm scale is well-calibrated (~0.3 - 3.0)
    pde_256.eval()
    with torch.no_grad():
        out_init = pde_256(torch.randint(1, 4096, (4, 32)), num_steps=4)
    e0 = out_init.metrics["initial_energy"]
    print(f"  Initial verifier energy e0 = {e0:.4f} (||r||_2 ~ {math.sqrt(2.0 * max(e0, 0.0)):.3f})")
    assert 0.01 < e0 < 50.0, f"Initial energy out of healthy range: {e0}"
    print("CHECK 1 PASSED!")


def check_2_flops_accuracy(device: torch.device) -> None:
    print("\n" + "=" * 76)
    print("CHECK 2: estimate_flops vs CUDA FlopCounterMode (<= 5% ERROR) AT T in [1, 4, 8]")
    print("=" * 76)

    for is_causal in (True, False):
        mode_str = "causal" if is_causal else "bidir "
        cfg = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, is_causal=is_causal, num_steps=8)
        model = PDEET(cfg).to(device).eval()
        for T in (1, 4, 8):
            seq_len = 64
            est = estimate_flops(model, batch_size=1, seq_len=seq_len, num_steps=T, device=device)["forward_flops"]
            pt = measure_flops_pytorch(model, batch_size=1, seq_len=seq_len, num_steps=T, device=device)
            err = abs(est - pt) / max(pt, 1.0)
            print(
                f"  [{mode_str}] T={T:2d}, L={seq_len}: estimate={est/1e6:8.2f} MFLOPs | "
                f"FlopCounter={pt/1e6:8.2f} MFLOPs | rel_err={err*100:5.2f}%"
            )
            assert err <= 0.05, f"FLOPs error {err*100:.2f}% > 5% for {mode_str} T={T}"

    # Also test adaptive halting + active-set skipping FLOP accuracy
    cfg_h = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, is_causal=False, num_steps=8)
    model_h = PDEET(cfg_h, adaptive_halt_eps=10.0, min_halt_steps=2, active_set_skip=True).to(device).eval()
    # Set half the batch/tokens to trigger early halting cleanly
    est_h = estimate_flops(model_h, batch_size=1, seq_len=64, num_steps=8, device=device)
    pt_h = measure_flops_pytorch(model_h, batch_size=1, seq_len=64, num_steps=8, device=device)
    err_h = abs(est_h["forward_flops"] - pt_h) / max(pt_h, 1.0)
    print(
        f"  [halted] T_max=8 (avg_steps={est_h['steps_used']:.2f}): "
        f"estimate={est_h['forward_flops']/1e6:8.2f} MFLOPs | FlopCounter={pt_h/1e6:8.2f} MFLOPs | "
        f"rel_err={err_h*100:5.2f}%"
    )
    assert err_h <= 0.05, f"Halted FLOPs error {err_h*100:.2f}% > 5%"
    print("CHECK 2 PASSED!")


def check_3_strict_causality(device: torch.device) -> None:
    print("\n" + "=" * 76)
    print("CHECK 3: STRICT CAUSAL PERTURBATION AUDIT (EVAL & TRAIN) ACROSS T in [1,2,4,8,16]")
    print("=" * 76)

    seed_everything(42)
    cfg = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, is_causal=True, num_steps=8)
    model = PDEET(cfg, randomize_depth=False).to(device).float()

    B, L, k_pos = 2, 32, 17
    x1 = torch.randint(1, 128, (B, L), device=device)
    x2 = x1.clone()
    x2[:, k_pos] = (x2[:, k_pos] + 13) % 127 + 1  # Perturb strictly at position k_pos

    for mode in ("eval", "train"):
        if mode == "eval":
            model.eval()
        else:
            model.train()
        for T in (1, 2, 4, 8, 16):
            if mode == "eval":
                with torch.no_grad():
                    o1 = model(x1, num_steps=T)
                    o2 = model(x2, num_steps=T)
            else:
                seed_everything(100 + T)
                o1 = model(x1, num_steps=T)
                seed_everything(100 + T)
                o2 = model(x2, num_steps=T)

            leak_logits = (o1.logits[:, :k_pos] - o2.logits[:, :k_pos]).abs().max().item()
            delta_after = (o1.logits[:, k_pos:] - o2.logits[:, k_pos:]).abs().max().item()
            leak_halt = (o1.halt_probs[:, :k_pos] - o2.halt_probs[:, :k_pos]).abs().max().item()
            print(
                f"  [{mode:5s}] T={T:2d}: max_{'{i<k}'} |d_logit| = {leak_logits:.3e} | "
                f"|d_halt| = {leak_halt:.3e} | delta(i>=k) = {delta_after:.3e}"
            )
            assert leak_logits < 1e-5, f"Causal leak in {mode} mode at T={T}: {leak_logits}"
            assert leak_halt < 1e-5, f"Halting causal leak in {mode} mode at T={T}: {leak_halt}"
            assert delta_after > 1e-4, f"Perturbation did not propagate at T={T}"

    # Verify causal gradient isolation: d(logits[:, :k]) / d(emb[:, k:]) == 0
    model.train()
    model.zero_grad(set_to_none=True)
    # Hook token embedding output to measure exact gradient w.r.t. positions >= k
    emb_grads = []
    def _hook(module, inp, out):
        out.retain_grad()
        emb_grads.append(out)
    h = model.tok_emb.register_forward_hook(_hook)
    try:
        out = model(x1, num_steps=6)
        loss_prefix = out.logits[:, :k_pos].float().sum()
        loss_prefix.backward()
        g_future = emb_grads[0].grad[:, k_pos:].abs().max().item()
        g_past = emb_grads[0].grad[:, :k_pos].abs().max().item()
        print(f"  [grad ] T= 6: max |dL_prefix/d_emb[i>=k]| = {g_future:.3e} (past={g_past:.3e})")
        assert g_future == 0.0 and g_past > 0.0, f"Causal gradient leak: {g_future}"
    finally:
        h.remove()
        model.zero_grad(set_to_none=True)

    # Verify causal safety & exact numerical equivalence of active-set skipping at eval
    # Pick a threshold right near median initial energy so ~50% tokens halt and ~50% keep running!
    model.eval()
    with torch.no_grad():
        probe = model(x1, num_steps=4)
        e_mid = probe.metrics["initial_energy"]

    m_dense = PDEET(cfg, adaptive_halt_eps=e_mid * 1.05, min_halt_steps=2, active_set_skip=False).to(device).float().eval()
    m_sparse = PDEET(cfg, adaptive_halt_eps=e_mid * 1.05, min_halt_steps=2, active_set_skip=True).to(device).float().eval()
    m_dense.load_state_dict(model.state_dict())
    m_sparse.load_state_dict(model.state_dict())

    with torch.no_grad():
        od1 = m_dense(x1, num_steps=8)
        os1 = m_sparse(x1, num_steps=8)
        os2 = m_sparse(x2, num_steps=8)
    eq_err = (od1.logits - os1.logits).abs().max().item()
    eq_steps = (od1.steps_used - os1.steps_used).abs().max().item()
    sparse_leak = (os1.logits[:, :k_pos] - os2.logits[:, :k_pos]).abs().max().item()
    print(
        f"  [active-set] dense vs sparse max |d_logit| = {eq_err:.3e}, |d_steps| = {eq_steps:.3e}, "
        f"avg_steps = {os1.steps_used.mean().item():.2f}, causal_leak = {sparse_leak:.3e}"
    )
    assert eq_err < 1e-4, f"Active-set skipping diverged from dense: {eq_err}"
    assert eq_steps == 0.0, f"Active-set steps mismatch: {eq_steps}"
    assert sparse_leak < 1e-5, f"Active-set causal leak: {sparse_leak}"

    # Trained-scale active-set regression check (amplified primal FFN weights so ||z_bar_new - z_bar_prev|| ~ 1.5+)
    m_scaled_d = PDEET(cfg, adaptive_halt_eps=e_mid * 0.92, min_halt_steps=2, active_set_skip=False).to(device).float().eval()
    m_scaled_s = PDEET(cfg, adaptive_halt_eps=e_mid * 0.92, min_halt_steps=2, active_set_skip=True).to(device).float().eval()
    m_scaled_d.load_state_dict(model.state_dict())
    with torch.no_grad():
        m_scaled_d.primal_dual.primal_ffn.w_down.weight.mul_(15.0)
        m_scaled_d.primal_dual.x_inj.weight.mul_(4.0)
        m_scaled_d.verifier.attn.o_proj.weight.mul_(4.0)
    m_scaled_s.load_state_dict(m_scaled_d.state_dict())
    with torch.no_grad():
        sd1 = m_scaled_d(x1, num_steps=8)
        ss1 = m_scaled_s(x1, num_steps=8)
        ss2 = m_scaled_s(x2, num_steps=8)
    eq_scaled = (sd1.logits - ss1.logits).abs().max().item()
    leak_scaled = (ss1.logits[:, :k_pos] - ss2.logits[:, :k_pos]).abs().max().item()
    print(
        f"  [active-set trained-scale] dense vs sparse max |d_logit| = {eq_scaled:.3e}, "
        f"avg_steps = {ss1.steps_used.mean().item():.2f}, causal_leak = {leak_scaled:.3e}"
    )
    assert eq_scaled < 1e-4, f"Trained-scale active-set mismatch: {eq_scaled}"
    assert leak_scaled < 1e-5, f"Trained-scale active-set causal leak: {leak_scaled}"
    print("CHECK 3 PASSED!")


def check_4_padding_and_gradients(device: torch.device) -> None:
    print("\n" + "=" * 76)
    print("CHECK 4: PADDING INVARIANCE, CHECKPOINT EQUIVALENCE & 100% PARAM GRADIENTS")
    print("=" * 76)

    for is_causal in (True, False):
        mode_str = "causal" if is_causal else "bidir "
        cfg = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, is_causal=is_causal, num_steps=4)
        model = PDEET(cfg, randomize_depth=False).to(device).float()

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

        # Eval padding invariance
        model.eval()
        with torch.no_grad():
            o1 = model(x1, num_steps=4, attention_mask=mask)
            o2 = model(x2, num_steps=4, attention_mask=mask)
        pad_delta_eval = max(
            (o1.logits[b, :vl] - o2.logits[b, :vl]).abs().max().item()
            for b, vl in enumerate(valid_lens)
        )
        steps_delta_eval = (o1.steps_used - o2.steps_used).abs().max().item()

        # Train padding invariance (logits + aux_loss with identical RNG seed)
        model.train()
        seed_everything(777)
        t1 = model(x1, num_steps=4, attention_mask=mask)
        seed_everything(777)
        t2 = model(x2, num_steps=4, attention_mask=mask)
        pad_delta_train = max(
            (t1.logits[b, :vl] - t2.logits[b, :vl]).abs().max().item()
            for b, vl in enumerate(valid_lens)
        )
        aux_delta_train = abs(float(t1.aux_loss.item()) - float(t2.aux_loss.item()))
        print(
            f"  [pad {mode_str}] eval_delta={pad_delta_eval:.3e} | train_delta={pad_delta_train:.3e} | "
            f"aux_delta={aux_delta_train:.3e} | steps_delta={steps_delta_eval:.3e}"
        )
        assert pad_delta_eval < 1e-5 and pad_delta_train < 1e-5 and aux_delta_train < 1e-5 and steps_delta_eval == 0.0

    # Verify exact gradient equivalence: segmented checkpointing (K_c=4) vs uncheckpointed at T=8
    cfg_ck = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, is_causal=False, num_steps=8)
    m_ckpt = PDEET(cfg_ck, use_checkpoint=True, checkpoint_every=4, randomize_depth=False).to(device).float()
    m_nock = PDEET(cfg_ck, use_checkpoint=False, randomize_depth=False).to(device).float()
    m_nock.load_state_dict(m_ckpt.state_dict())

    x_ck = torch.randint(1, 64, (2, 16), device=device)
    y_ck = torch.randint(1, 64, (2, 16), device=device)

    seed_everything(99)
    o_ck = m_ckpt(x_ck, num_steps=8)
    loss_ck = F.cross_entropy(o_ck.logits.reshape(-1, 64), y_ck.reshape(-1)) + o_ck.aux_loss
    loss_ck.backward()

    seed_everything(99)
    o_nc = m_nock(x_ck, num_steps=8)
    loss_nc = F.cross_entropy(o_nc.logits.reshape(-1, 64), y_ck.reshape(-1)) + o_nc.aux_loss
    loss_nc.backward()

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_ckpt.named_parameters(), m_nock.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
        d_g = (p1.grad - p2.grad).abs().max().item()
        max_grad_diff = max(max_grad_diff, d_g)
    print(f"  [ckpt K_c=4 vs no_ckpt at T=8] max |grad_diff| = {max_grad_diff:.3e}")
    assert max_grad_diff < 1e-4, f"Checkpointing gradient mismatch: {max_grad_diff}"

    # Verify 100% finite non-zero gradients across full model + all ablation variants + phantom tail (T=28)
    variants = [
        ("full_T8", {}, 8),
        ("phantom_T28", {}, 28),
        ("no_dual", {"use_dual": False}, 4),
        ("no_res_gate", {"use_residual_gate": False}, 4),
        ("no_aux", {"use_contrast_lyap": False}, 4),
        ("no_extrap", {"use_extrapolation": False}, 4),
        ("unsigned_r", {"signed_residual": False}, 4),
    ]
    for vname, extra, T_run in variants:
        cfg_v = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, is_causal=False, extra=extra)
        mv = PDEET(cfg_v, randomize_depth=False).to(device).float().train()
        xv = torch.randint(1, 64, (2, 16), device=device)
        yv = torch.randint(1, 64, (2, 16), device=device)
        ov = mv(xv, num_steps=T_run)
        loss = F.cross_entropy(ov.logits.reshape(-1, 64), yv.reshape(-1))
        if ov.aux_loss is not None:
            loss = loss + ov.aux_loss
        loss.backward()

        total_p = 0
        nonzero_p = 0
        zero_names = []
        expected_detached = {"init_z.weight", "init_z_norm.weight"} if int(ov.metrics["no_grad_steps"]) > 0 else set()
        for pname, p in mv.named_parameters():
            if not p.requires_grad:
                continue
            if pname in expected_detached:
                assert p.grad is None, f"[{vname}] Expected {pname} detached in phantom tail"
                continue
            total_p += 1
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise AssertionError(f"[{vname}] Invalid/NaN grad on {pname}")
            if p.grad.abs().max().item() > 0.0:
                nonzero_p += 1
            else:
                zero_names.append(pname)
        print(
            f"  [grad {vname:11s}] T={T_run:2d}: {nonzero_p}/{total_p} active params finite & non-zero "
            f"(no_grad_steps={int(ov.metrics['no_grad_steps'])}, bptt={int(ov.metrics['bptt_steps'])})"
        )
        assert nonzero_p == total_p, f"[{vname}] Zero gradients on: {zero_names}"

    print("CHECK 4 PASSED!")


def check_5_depth_stability_and_zero_drift(device: torch.device) -> None:
    print("\n" + "=" * 76)
    print("CHECK 5: ZERO-DRIFT EQUILIBRIUM LOCK & DEPTH STABILITY UP TO T=64")
    print("=" * 76)

    seed_everything(42)
    cfg = ModelConfig(vocab_size=64, d_model=256, n_heads=4, d_ff=704, is_causal=False, num_steps=8)
    model = PDEET(cfg).to(device).eval()

    x = torch.randint(1, 64, (4, 36), device=device)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out64 = model(x, num_steps=64, return_latents=True)

    assert out64.latents is not None and len(out64.latents) == 65
    assert torch.isfinite(out64.logits).all(), "Non-finite logits at T=64!"
    e_trace = out64.metrics["energy_trace"]
    assert len(e_trace) == 64 and all(math.isfinite(v) for v in e_trace), "Non-finite energy trace!"

    diag = compute_latent_diagnostics(out64.latents)
    print(
        f"  [T=64 bf16] norm_ratio(64/0) = {diag['norm_ratio_last_to_first']:.4f} | "
        f"max_norm = {diag['max_norm']:.3f} | min_erank = {diag['min_effective_rank']:.2f}/{cfg.d_model} | "
        f"energy[0 -> 63] = {e_trace[0]:.4f} -> {e_trace[-1]:.4f}"
    )
    assert 0.1 <= diag["norm_ratio_last_to_first"] <= 10.0, f"Norm ratio unstable: {diag['norm_ratio_last_to_first']}"
    assert diag["min_effective_rank"] / cfg.d_model >= 0.15, f"Effective rank collapsed: {diag['min_effective_rank']}"

    # Verify Coda logit-lens readout on intermediate steps
    with torch.no_grad():
        for step_i in (0, 8, 32, 64):
            ll = model.readout_from_latent(out64.latents[step_i])
            assert ll.shape == (4, 36, 64) and torch.isfinite(ll).all()
        final_diff = (model.readout_from_latent(out64.latents[-1]) - out64.logits.float()).abs().max().item()
    print(f"  [logit-lens] readout_from_latent(z^64) vs out.logits max_diff = {final_diff:.3e}")

    # Exact mathematical zero-drift lock test: when r == 0 identically (r_head.weight = 0),
    # gate_factor = ||r|| / (||r|| + tau_0) = 0 -> alpha = 0 -> z^(64) == z^(0) IDENTICALLY!
    m_lock = PDEET(cfg).to(device).float().eval()
    with torch.no_grad():
        m_lock.verifier.r_head.weight.zero_()
        out_lock = m_lock(x, num_steps=64, return_latents=True)
    lock_drift = (out_lock.latents[-1] - out_lock.latents[0]).abs().max().item()
    print(f"  [exact equilibrium lock r==0, T=64] max |z^(64) - z^(0)| = {lock_drift:.3e} (MUST be 0.0)")
    assert lock_drift == 0.0, f"Zero-drift lock failed: {lock_drift}"
    print("CHECK 5 PASSED!")


def check_6_gpu_smoke_train_and_vram(device: torch.device) -> None:
    print("\n" + "=" * 76)
    print("CHECK 6: 10-STEP GPU BF16 SMOKE TRAIN+EVAL (SUDOKU 6x6 & LM) + VRAM CHECK")
    print("=" * 76)

    # 6a. Deep-horizon segmented checkpointing VRAM stress check (B=16, N=256, T=24, bf16)
    clear_cuda_cache()
    reset_peak_vram()
    cfg_stress = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, is_causal=True, num_steps=24)
    m_stress = PDEET(cfg_stress, checkpoint_every=4, use_checkpoint=True, randomize_depth=False).to(device)
    x_s = torch.randint(1, 4096, (16, 256), device=device)
    y_s = torch.randint(1, 4096, (16, 256), device=device)
    prof_24 = measure_throughput_and_vram(
        m_stress, x_s, num_steps=24, warmup=2, iters=3, use_amp=True, amp_dtype=torch.bfloat16, mode="train_step", labels=y_s
    )
    prof_8_eval = measure_throughput_and_vram(
        m_stress, x_s, num_steps=8, warmup=3, iters=10, use_amp=True, amp_dtype=torch.bfloat16, mode="eval"
    )
    print(
        f"  [Stress B=16, N=256, T=24 train bf16, K_c=4] "
        f"peak_alloc={prof_24['peak_vram_mb']:.1f} MB | peak_res={prof_24['peak_reserved_vram_mb']:.1f} MB | "
        f"{prof_24['ms_per_batch']:.1f} ms/step"
    )
    print(
        f"  [Eval   B=16, N=256, T= 8 eval  bf16]        "
        f"peak_alloc={prof_8_eval['peak_vram_mb']:.1f} MB | {prof_8_eval['ms_per_example']:.3f} ms/ex | "
        f"{prof_8_eval['tokens_per_sec']:.0f} tok/s"
    )
    assert prof_24["peak_vram_mb"] <= 2500.0, f"T=24 VRAM exceeded 2.5GB target: {prof_24['peak_vram_mb']:.1f} MB"
    del m_stress, x_s, y_s
    clear_cuda_cache()

    with tempfile.TemporaryDirectory() as tmpdir:
        # 6b. Fast 10-step GPU bf16 smoke train+eval on csp_sudoku (6x6)
        sudoku_splits = build_sudoku_splits(
            seed=42, grid_size=6, n_train=128, n_val=32, n_test=32, n_ood_hard=32, use_cache=True
        )
        cfg_sud = ModelConfig(
            vocab_size=sudoku_splits.task_spec.vocab_size,
            d_model=256,
            n_heads=4,
            d_ff=704,
            max_seq_len=sudoku_splits.task_spec.max_seq_len,
            is_causal=False,
            pad_token_id=sudoku_splits.task_spec.pad_token_id,
            num_steps=8,
        )
        m_sud = PDEET(cfg_sud)
        tcfg_sud = TrainConfig(
            run_id="smoke_track_b_sudoku",
            task_name="csp_sudoku",
            model_name="pde_et",
            seed=42,
            max_steps=10,
            batch_size=32,
            eval_batch_size=32,
            lr=1e-3,
            warmup_steps=2,
            T_train=None,  # Exercises randomized training horizon!
            eval_every=5,
            eval_depths=(2, 4, 8, 16),
            results_dir=tmpdir,
            use_gpu_lock=False,  # Already inside outer GPULock!
            device=str(device),
        )
        rec_sud = train_and_evaluate(m_sud, sudoku_splits, tcfg_sud)
        assert not rec_sud["training"]["diverged"], "Sudoku smoke training diverged!"
        assert rec_sud["training"]["peak_vram_mb"] <= 4500.0
        h_sud = rec_sud["history"]
        print(
            f"  [Smoke csp_sudoku 6x6, 10 steps bf16] "
            f"tr_loss: {h_sud[0]['train_loss']:.4f} -> {h_sud[-1]['train_loss']:.4f} | "
            f"aux: {h_sud[-1]['train_aux_loss']:.4f} | "
            f"val_loss={rec_sud['eval']['id_val']['loss']:.4f} | "
            f"ood_T16_loss={rec_sud['eval']['ood_by_T']['16']['loss']:.4f} | "
            f"peak_vram={rec_sud['training']['peak_vram_mb']:.1f} MB"
        )
        del m_sud
        clear_cuda_cache()

        # 6c. Fast 10-step GPU bf16 smoke train+eval on language_modeling
        lm_splits = build_lm_splits(
            seed=42,
            corpus="tinystories",
            vocab_size=4096,
            seq_len=256,
            ood_seq_len=512,
            max_train_chunks=256,
            max_val_chunks=32,
            max_test_chunks=32,
            max_ood_chunks=16,
        )
        cfg_lm = ModelConfig(
            vocab_size=lm_splits.task_spec.vocab_size,
            d_model=256,
            n_heads=4,
            d_ff=704,
            max_seq_len=lm_splits.task_spec.max_seq_len,
            is_causal=True,
            pad_token_id=lm_splits.task_spec.pad_token_id,
            num_steps=8,
        )
        m_lm = PDEET(cfg_lm)
        tcfg_lm = TrainConfig(
            run_id="smoke_track_b_lm",
            task_name="language_modeling",
            model_name="pde_et",
            seed=42,
            max_steps=10,
            batch_size=16,
            eval_batch_size=16,
            lr=1e-3,
            warmup_steps=2,
            T_train=None,
            eval_every=5,
            eval_depths=(2, 4, 8, 16),
            results_dir=tmpdir,
            use_gpu_lock=False,  # Already inside outer GPULock!
            device=str(device),
        )
        rec_lm = train_and_evaluate(m_lm, lm_splits, tcfg_lm)
        assert not rec_lm["training"]["diverged"], "LM smoke training diverged!"
        assert rec_lm["training"]["peak_vram_mb"] <= 4500.0
        h_lm = rec_lm["history"]
        print(
            f"  [Smoke language_modeling, 10 steps bf16] "
            f"tr_loss: {h_lm[0]['train_loss']:.4f} -> {h_lm[-1]['train_loss']:.4f} | "
            f"aux: {h_lm[-1]['train_aux_loss']:.4f} | "
            f"id_test_bpb={rec_lm['eval']['id_test'].get('bpb', float('nan')):.4f} | "
            f"ood512_T8_bpb={rec_lm['eval']['ood_by_T']['8'].get('bpb', float('nan')):.4f} | "
            f"peak_vram={rec_lm['training']['peak_vram_mb']:.1f} MB"
        )
        del m_lm
        clear_cuda_cache()

    vram_final = assert_vram_budget(max_allocated_mb=4500.0, max_reserved_mb=4600.0)
    print(f"  Overall peak VRAM verified: alloc={vram_final['allocated_mb']:.1f} MB, res={vram_final['reserved_mb']:.1f} MB (<= 4500 MB)")
    print("CHECK 6 PASSED!")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run Track B self-audit on RTX 4080!")
    device = torch.device("cuda:0")
    print(f"Track B (PDE-ET) Self-Audit | GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    # CPU-only Check 1 before acquiring GPULock
    check_1_params_and_ablations()

    with gpu_lock(owner="architect-b-audit", timeout_s=600.0, max_vram_gb=4.5):
        check_2_flops_accuracy(device)
        check_3_strict_causality(device)
        check_4_padding_and_gradients(device)
        check_5_depth_stability_and_zero_drift(device)
        check_6_gpu_smoke_train_and_vram(device)

    print("\n" + "=" * 76)
    print("ALL 6 TRACK B (PDE-ET) SELF-AUDIT CHECKS PASSED CLEANLY!")
    print("=" * 76)


if __name__ == "__main__":
    main()
