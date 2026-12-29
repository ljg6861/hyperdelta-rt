"""Comprehensive Self-Audit Suite for Track C (`DeltaWorkspaceRT`).

Runs on RTX 4080 wrapped in `src/gpu_lock.py` (`GPULock`) and verifies all 7 mandatory checks:
1. Parameter budget (`total_params` & `non_embed_params` within +/-3% of 3.214M at d=256, plus 12.8M tier).
2. Chunkwise Parallel WY vs Exact Sequential Gated Householder-DeltaNet (fp64 < 1e-11, fp32 < 1e-4)
   on output, final state M, and surprise norm, for both N=128 and non-multiple-of-32 N=45 with padding mask.
3. Exact FLOPs accounting: `estimate_flops` vs PyTorch CUDA `FlopCounterMode` error <= 5% across T in [1, 4, 8]
   (causal and bidirectional).
4. Strict causal perturbation audit: max_{i<k} |delta logit_i| < 1e-5 in fp32 across T in [1, 2, 4, 8, 16]
   (including non-multiple-of-32 lengths and adaptive halting).
5. Padding invariance (pad_delta == 0 at N=45 for causal & bidirectional) + 100% finite non-zero gradients
   across all trainable params (full model + all 6 ablation flags).
6. Deep unrolling stability up to T=64 (norms, effective rank, logit-lens Coda readout) + RTX 4080
   wall-clock latency & FLOP Mirage check vs StandardTransformer (Iso-Param & Iso-FLOP) and Huginn
   at (N=256, T=8) and (N=512, T=16).
7. Fast 10-step GPU bf16 smoke train+eval via `src/trainer.py` on `s5_group` and `language_modeling`
   with peak VRAM strictly <= 4500 MB.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.huginn_recurrent import HuginnRecurrentTransformer
from src.baselines.standard_transformer import StandardTransformer
from src.benchmarks.language_modeling import build_lm_splits
from src.benchmarks.s5_group import build_s5_splits
from src.common import ModelConfig, seed_everything
from src.gpu_lock import assert_vram_budget, clear_cuda_cache, get_peak_vram_mb, gpu_lock, reset_peak_vram
from src.metrics import (
    compute_latent_diagnostics,
    count_params,
    estimate_flops,
    measure_flops_pytorch,
    measure_throughput_and_vram,
)
from src.models.delta_workspace_rt import DeltaWorkspaceRT, chunkwise_wy_householder_delta
from src.trainer import TrainConfig, train_and_evaluate


def _sequential_householder_delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference exact sequential recurrence for Gated Householder-DeltaNet."""
    B, H, N, dk = q.shape
    dv = v.shape[-1]
    M = torch.zeros((B, H, dv, dk), device=q.device, dtype=q.dtype)
    o = torch.zeros((B, H, N, dv), device=q.device, dtype=q.dtype)
    s = torch.zeros((B, H, N), device=q.device, dtype=q.dtype)

    for t in range(N):
        kt = k[:, :, t]
        vt = v[:, :, t]
        qt = q[:, :, t]
        at = alpha[:, :, t].unsqueeze(-1)  # [B, H, 1]
        bt = beta[:, :, t].unsqueeze(-1)
        if valid_mask is not None:
            vm = valid_mask[:, t].view(B, 1, 1)  # [B, 1, 1]
            at = torch.where(vm, at, torch.ones_like(at))
            bt = torch.where(vm, bt, torch.zeros_like(bt))
            kt = torch.where(vm, kt, torch.zeros_like(kt))
            vt = torch.where(vm, vt, torch.zeros_like(vt))
            qt = torch.where(vm, qt, torch.zeros_like(qt))

        pred = torch.einsum("bhvd,bhd->bhv", M, kt)
        delta = vt - at * pred
        s_t = delta.norm(dim=-1)
        if valid_mask is not None:
            s_t = torch.where(valid_mask[:, t].view(B, 1), s_t, torch.zeros_like(s_t))
        s[:, :, t] = s_t
        M = at.unsqueeze(-1) * M + torch.einsum("bhv,bhd->bhvd", bt * delta, kt)
        o[:, :, t] = torch.einsum("bhvd,bhd->bhv", M, qt)
    return o, M, s


def audit_1_params() -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("AUDIT 1: PARAMETER BUDGET (3.2M & 12.8M TIERS)")
    print("=" * 78)

    # Default 3.2M tier: d=256, H=4, d_ff=704, V=4096 (LM) & V=124 (S_5)
    cfg_std = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, is_causal=True)
    std_iso = StandardTransformer(cfg_std, num_layers=4)
    p_std = count_params(std_iso)

    dws_causal = DeltaWorkspaceRT(cfg_std)
    p_causal = count_params(dws_causal)

    cfg_bi = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, is_causal=False)
    dws_bi = DeltaWorkspaceRT(cfg_bi)
    p_bi = count_params(dws_bi)

    rel_diff_c = (p_causal["non_embed_params"] - p_std["non_embed_params"]) / p_std["non_embed_params"]
    rel_diff_b = (p_bi["non_embed_params"] - p_std["non_embed_params"]) / p_std["non_embed_params"]

    print(
        f"Iso-Param Std (L=4, d=256):    total={p_std['total_params']:,}  "
        f"non_embed={p_std['non_embed_params']:,} ({p_std['non_embed_params']/1e6:.4f}M)"
    )
    print(
        f"DeltaWorkspaceRT (causal):     total={p_causal['total_params']:,}  "
        f"non_embed={p_causal['non_embed_params']:,} ({p_causal['non_embed_params']/1e6:.4f}M)  "
        f"diff={rel_diff_c*100:+.2f}%"
    )
    print(
        f"DeltaWorkspaceRT (bidir):      total={p_bi['total_params']:,}  "
        f"non_embed={p_bi['non_embed_params']:,} ({p_bi['non_embed_params']/1e6:.4f}M)  "
        f"diff={rel_diff_b*100:+.2f}%"
    )
    assert abs(rel_diff_c) <= 0.03, f"Causal non-embed diff {rel_diff_c:.4f} exceeds +/-3%!"
    assert abs(rel_diff_b) <= 0.03, f"Bidir non-embed diff {rel_diff_b:.4f} exceeds +/-3%!"

    # 12.8M tier scaling check: d=512, H=8, d_ff=1408
    cfg_12m = ModelConfig(vocab_size=4096, d_model=512, n_heads=8, d_ff=1408, is_causal=True)
    p_std_12m = count_params(StandardTransformer(cfg_12m, num_layers=4))
    p_dws_12m = count_params(DeltaWorkspaceRT(cfg_12m))
    rel_12m = (p_dws_12m["non_embed_params"] - p_std_12m["non_embed_params"]) / p_std_12m["non_embed_params"]
    print(
        f"12.8M Tier (d=512, H=8):       Std={p_std_12m['non_embed_params']/1e6:.3f}M  "
        f"DWS={p_dws_12m['non_embed_params']/1e6:.3f}M  diff={rel_12m*100:+.2f}%"
    )
    assert abs(rel_12m) <= 0.03, f"12.8M tier diff {rel_12m:.4f} exceeds +/-3%!"
    print("[PASS] Audit 1: Parameter budget verified within +/-3% at both 3.2M and 12.8M tiers.")
    return {"p_std": p_std, "p_causal": p_causal, "p_bi": p_bi, "p_dws_12m": p_dws_12m}


def audit_2_wy_equivalence(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("AUDIT 2: CHUNKWISE PARALLEL WY vs EXACT SEQUENTIAL DELTANET")
    print("=" * 78)
    seed_everything(123)

    for N, use_mask in [(128, False), (45, True)]:
        B, H, dk, dv, C = 2, 4, 64, 64, 32
        q = F.normalize(torch.randn(B, H, N, dk, device=device, dtype=torch.float64), dim=-1)
        k = F.normalize(torch.randn(B, H, N, dk, device=device, dtype=torch.float64), dim=-1)
        v = torch.randn(B, H, N, dv, device=device, dtype=torch.float64)
        alpha = 0.7 + 0.3 * torch.rand(B, H, N, device=device, dtype=torch.float64)
        beta = 2.0 * torch.rand(B, H, N, device=device, dtype=torch.float64)  # Full (0, 2)!
        vm = None
        if use_mask:
            vm = torch.ones(B, N, device=device, dtype=torch.bool)
            vm[0, 35:] = False
            vm[1, 18:22] = False  # Internal + tail padding!
            vm[1, 41:] = False

        o_seq, M_seq, s_seq = _sequential_householder_delta(q, k, v, alpha, beta, valid_mask=vm)
        o_wy64, M_wy64, s_wy64 = chunkwise_wy_householder_delta(
            q, k, v, alpha, beta, valid_mask=vm, chunk_size=C
        )
        e64_o = (o_seq - o_wy64).abs().max().item()
        e64_M = (M_seq - M_wy64).abs().max().item()
        e64_s = (s_seq - s_wy64).abs().max().item()

        o_wy32, M_wy32, s_wy32 = chunkwise_wy_householder_delta(
            q.float(), k.float(), v.float(), alpha.float(), beta.float(), valid_mask=vm, chunk_size=C
        )
        e32_o = (o_seq.float() - o_wy32).abs().max().item()
        e32_M = (M_seq.float() - M_wy32).abs().max().item()
        e32_s = (s_seq.float() - s_wy32).abs().max().item()

        print(f"N={N:3d} (valid_mask={str(use_mask):5s}, C={C}, beta in (0,2)):")
        print(f"  fp64 max err: O={e64_o:.3e}, M={e64_M:.3e}, surprise={e64_s:.3e}")
        print(f"  fp32 max err: O={e32_o:.3e}, M={e32_M:.3e}, surprise={e32_s:.3e}")
        assert e64_o < 1e-11 and e64_M < 1e-11 and e64_s < 1e-11
        assert e32_o < 1e-4 and e32_M < 1e-4 and e32_s < 1e-4

    print("[PASS] Audit 2: Chunkwise Parallel WY matches sequential DeltaNet to <1e-4 (fp32) & <1e-11 (fp64).")


def audit_3_flops(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("AUDIT 3: estimate_flops vs PyTorch CUDA FlopCounterMode (<= 5% ERROR)")
    print("=" * 78)
    for is_causal in (True, False):
        mode_name = "causal" if is_causal else "bidir "
        for nh in (1, 2):
            cfg = ModelConfig(
                vocab_size=256,
                d_model=256,
                n_heads=4,
                d_ff=704,
                is_causal=is_causal,
                extra={"n_householder": nh},
            )
            model = DeltaWorkspaceRT(cfg).to(device).eval()
            for seq_len in (128, 256):
                for T in (1, 4, 8):
                    est = estimate_flops(model, batch_size=1, seq_len=seq_len, num_steps=T, device=device)
                    est_f = est["forward_flops_per_example"]
                    fc_f = measure_flops_pytorch(model, batch_size=1, seq_len=seq_len, num_steps=T, device=device)
                    rel_err = abs(est_f - fc_f) / max(fc_f, 1.0)
                    print(
                        f"  [{mode_name} h={nh}] N={seq_len:3d}, T={T}: est={est_f/1e9:.4f} GF  "
                        f"FlopCounter={fc_f/1e9:.4f} GF  rel_err={rel_err*100:.2f}%"
                    )
                    assert rel_err <= 0.05, f"FLOP error {rel_err*100:.2f}% > 5%!"
    print("[PASS] Audit 3: estimate_flops matches CUDA FlopCounterMode within <= 5% across T in [1, 4, 8].")


def audit_4_strict_causality(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("AUDIT 4: STRICT CAUSAL PERTURBATION TEST (T in [1, 2, 4, 8, 16])")
    print("=" * 78)
    seed_everything(7)
    cfg = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, is_causal=True)
    model = DeltaWorkspaceRT(cfg).to(device).eval()

    for N, k in [(128, 73), (77, 45)]:
        x1 = torch.randint(1, 128, (2, N), device=device)
        x2 = x1.clone()
        x2[:, k] = (x2[:, k] + 17) % 127 + 1

        for T in (1, 2, 4, 8, 16):
            with torch.no_grad():
                out1 = model(x1, num_steps=T).logits.float()
                out2 = model(x2, num_steps=T).logits.float()
            leak = (out1[:, :k] - out2[:, :k]).abs().max().item()
            prop = (out1[:, k:] - out2[:, k:]).abs().max().item()
            print(f"  N={N:3d}, k={k:2d}, T={T:2d}: max_leak(i<k)={leak:.3e}  max_prop(i>=k)={prop:.3e}")
            assert leak < 1e-5, f"CAUSAL LEAK detected at N={N}, T={T}: {leak}"
            assert prop > 1e-4, f"Zero forward propagation at i>=k (N={N}, T={T})"

    # Also verify causal safety + bsz=1 vs bsz=2 exactness with partial-wave adaptive halting
    # (calibrate tau to median zeta so tokens actually halt across multiple waves!)
    x1 = torch.randint(1, 128, (2, 96), device=device)
    x2 = x1.clone()
    x2[:, 50] = (x2[:, 50] + 13) % 127 + 1
    with torch.no_grad():
        probe = model(x1, num_steps=4, return_latents=True)
        tau_mid = float(probe.metrics["zeta_trajectory"][0].median().item())
    model_halt = DeltaWorkspaceRT(cfg, adaptive_halt_tau=tau_mid).to(device).eval()
    model_halt.load_state_dict(model.state_dict())
    with torch.no_grad():
        out_h1 = model_halt(x1, num_steps=8)
        out_h2 = model_halt(x2, num_steps=8)
        out_h1_b1 = model_halt(x1[:1], num_steps=8)
    o1 = out_h1.logits.float()
    o2 = out_h2.logits.float()
    o1_b1 = out_h1_b1.logits.float()
    leak_h = (o1[:, :50] - o2[:, :50]).abs().max().item()
    bsz_diff = (o1[:1] - o1_b1).abs().max().item()
    avg_steps_h = float(out_h1.steps_used.mean().item())
    print(
        f"  Adaptive halt (tau={tau_mid:.3f}, avg_steps={avg_steps_h:.2f}/8, N=96, k=50): "
        f"max_leak(i<k)={leak_h:.3e}, bsz1_vs_2={bsz_diff:.3e}"
    )
    assert leak_h < 1e-5, f"Causal leak under adaptive halting: {leak_h}"
    assert bsz_diff < 1e-5, f"Adaptive halt bsz=1 vs bsz=2 mismatch: {bsz_diff}"

    # Verify causal gradient leak == 0.0 (loss strictly on positions < 40 -> grad on >= 40 is 0)
    model_tr = DeltaWorkspaceRT(cfg).to(device).train()
    x_g = torch.randint(1, 128, (2, 77), device=device)
    emb_hook_grad = {}

    def _capture_emb_grad(mod, inp, out):
        out.register_hook(lambda g: emb_hook_grad.__setitem__("gout", g.detach().clone()))

    h_handle = model_tr.tok_emb.register_forward_hook(_capture_emb_grad)
    out_g = model_tr(x_g, num_steps=4)
    loss_prefix = out_g.logits[:, :40, :].float().sum()
    loss_prefix.backward()
    h_handle.remove()
    grad_future_leak = emb_hook_grad["gout"][:, 40:, :].abs().max().item()
    grad_past_norm = emb_hook_grad["gout"][:, :40, :].abs().max().item()
    print(
        f"  Causal gradient audit (T=4, loss on i<40): max_grad_leak(i>=40)={grad_future_leak:.3e}  "
        f"max_grad_past(i<40)={grad_past_norm:.3e}"
    )
    assert grad_future_leak < 1e-6, f"Causal gradient leak into future positions: {grad_future_leak}"
    assert grad_past_norm > 1e-4, "Zero gradient on valid prefix positions!"
    print("[PASS] Audit 4: Strict causal integrity (fwd, adaptive-halt, bsz parity, grad) verified.")


def audit_5_padding_and_gradients(device: torch.device) -> None:
    print("\n" + "=" * 78)
    print("AUDIT 5: PADDING INVARIANCE (N=45) & 100% GRADIENT FLOW (+ ALL ABLATIONS)")
    print("=" * 78)
    seed_everything(99)

    # 5a. Padding invariance at non-multiple-of-32 length N=45 (causal & bidirectional)
    for is_causal in (True, False):
        cfg = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, is_causal=is_causal)
        model = DeltaWorkspaceRT(cfg).to(device).eval()
        N = 45
        x1 = torch.randint(1, 128, (2, N), device=device)
        mask = torch.ones((2, N), device=device, dtype=torch.bool)
        mask[0, 37:] = False
        mask[1, 29:] = False

        x2 = x1.clone()
        x2[0, 37:] = torch.randint(1, 128, (N - 37,), device=device)
        x2[1, 29:] = torch.randint(1, 128, (N - 29,), device=device)

        with torch.no_grad():
            o1 = model(x1, num_steps=4, attention_mask=mask).logits.float()
            o2 = model(x2, num_steps=4, attention_mask=mask).logits.float()
        pad_delta = max(
            (o1[0, :37] - o2[0, :37]).abs().max().item(),
            (o1[1, :29] - o2[1, :29]).abs().max().item(),
        )
        print(f"  Padding invariance ({'causal' if is_causal else 'bidir '}, N=45, T=4): pad_delta={pad_delta:.3e}")
        assert pad_delta < 1e-5, f"Padding leakage detected: {pad_delta}"

    # 5b. Short causal sequence (N=16 with default ws_block_size=32, e.g., s5_group via benchmark_protocol)
    # Must still have 0 dead workspace params, 0 causal leak, and 0 pad delta!
    cfg_short = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True)
    m_short = DeltaWorkspaceRT(cfg_short).to(device).train()
    x_s = torch.randint(1, 128, (2, 16), device=device)
    lbl_s = torch.randint(1, 128, (2, 16), device=device)
    m_short.zero_grad(set_to_none=True)
    out_s = m_short(x_s, num_steps=4)
    assert out_s.aux_loss is None, "Gen-2 default surprise_loss_weight=0.0 should return aux_loss=None!"
    F.cross_entropy(out_s.logits.float().reshape(-1, 128), lbl_s.reshape(-1)).backward()
    dead_short = [
        n for n, p in m_short.named_parameters()
        if p.requires_grad and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    print(f"  Short causal N=16 (max_seq_len=512, C_eff={m_short.workspace.effective_block_size(16)}): dead_params={len(dead_short)}")
    assert not dead_short, f"Dead params on short causal N=16: {dead_short}"

    # 5c. 100% trainable param gradient flow on full model + every ablation flag
    ablation_cases = [
        ("full_causal", True, {}),
        ("full_bidir", False, {}),
        ("delta_product_h2_c", True, {"n_householder": 2}),
        ("delta_product_h2_b", False, {"n_householder": 2}),
        ("positive_beta_only", True, {"beta_max": 1.0}),
        ("no_workspace", True, {"use_workspace": False}),
        ("no_surprise_routing", True, {"use_surprise_routing": False}),
        ("no_delta_scan", True, {"use_delta_scan": False}),
        ("no_qk_norm", True, {"use_qk_norm": False}),
        ("no_bidir_local", False, {"use_bidir_local_attn": False}),
        ("adaptive_halt_infer", True, {"adaptive_halt_tau": 0.8}),
    ]
    for name, is_causal, extra in ablation_cases:
        cfg = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, is_causal=is_causal, extra=extra)
        model = DeltaWorkspaceRT(cfg).to(device).train()
        x = torch.randint(1, 128, (2, 45), device=device)
        mask = torch.ones((2, 45), device=device, dtype=torch.bool)
        mask[1, 38:] = False
        labels = torch.randint(1, 128, (2, 45), device=device)
        labels[1, 38:] = -100

        model.zero_grad(set_to_none=True)
        out = model(x, num_steps=4, attention_mask=mask)
        loss = F.cross_entropy(out.logits.float().reshape(-1, 128), labels.reshape(-1), ignore_index=-100)
        if out.aux_loss is not None:
            loss = loss + out.aux_loss
        loss.backward()

        n_params = 0
        missing = []
        non_finite = []
        zero_grad = []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            n_params += 1
            if p.grad is None:
                missing.append(pname)
            elif not torch.isfinite(p.grad).all():
                non_finite.append(pname)
            elif p.grad.abs().max().item() == 0.0:
                zero_grad.append(pname)

        pinfo = count_params(model)
        ref_non_embed = 3_213_568
        rel_p = (pinfo["non_embed_params"] - ref_non_embed) / ref_non_embed
        print(
            f"  [{name:20s}] non_embed={pinfo['non_embed_params']/1e6:.3f}M ({rel_p*100:+.2f}%)  "
            f"tensors={n_params:2d}  missing={len(missing)}  nan={len(non_finite)}  zero={len(zero_grad)}"
        )
        assert abs(rel_p) <= 0.03, f"{name} non_embed diff {rel_p*100:+.2f}% exceeds +/-3% Protocol 4.3!"
        assert not missing, f"{name} missing grads: {missing}"
        assert not non_finite, f"{name} non-finite grads: {non_finite}"
        assert not zero_grad, f"{name} zero grads: {zero_grad}"

        # Also test eval forward (exercises adaptive_halt_tau if set)
        model.eval()
        with torch.no_grad():
            eval_out = model(x, num_steps=4, attention_mask=mask, return_latents=True)
        assert torch.isfinite(eval_out.logits).all()

    print("[PASS] Audit 5: Exact padding invariance & 100% finite non-zero gradients across full model + all ablations.")


def audit_6_stability_and_latency(device: torch.device) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("AUDIT 6: T=64 DEPTH STABILITY + RTX 4080 WALL-CLOCK LATENCY (FLOP MIRAGE CHECK)")
    print("=" * 78)
    seed_everything(42)

    # 6a. Deep unrolling stability up to T=64 + Coda logit-lens readout
    for is_causal in (True, False):
        cfg = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, is_causal=is_causal)
        model = DeltaWorkspaceRT(cfg).to(device).eval()
        x = torch.randint(1, 128, (2, 64), device=device)
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(x, num_steps=64, return_latents=True)
                # Verify Coda logit-lens on intermediate steps
                ll_1 = model.readout_from_latent(out.latents[1])
                ll_32 = model.readout_from_latent(out.latents[32])
        assert torch.isfinite(out.logits).all()
        assert torch.isfinite(ll_1).all() and torch.isfinite(ll_32).all()
        assert len(out.latents) == 65
        assert len(out.metrics["surprise_trajectory"]) == 64

        diag = compute_latent_diagnostics(out.latents)
        norm_ratio = diag["step_norms"][-1] / max(diag["step_norms"][1], 1e-8)
        min_erank_frac = diag["min_effective_rank"] / 256.0
        ws_norms = out.metrics["workspace_norms"]
        ws_ratio = ws_norms[-1] / max(ws_norms[0], 1e-8)
        print(
            f"  T=64 Stability ({'causal' if is_causal else 'bidir '}): "
            f"||h_1||={diag['step_norms'][1]:.2f} -> ||h_64||={diag['step_norms'][-1]:.2f} "
            f"(ratio={norm_ratio:.4f}), ||W_1||={ws_norms[0]:.2f} -> ||W_64||={ws_norms[-1]:.2f} (w_ratio={ws_ratio:.4f}), "
            f"min_erank={diag['min_effective_rank']:.1f}/256 ({min_erank_frac:.2f})"
        )
        assert abs(norm_ratio - 1.0) < 0.02, f"Gen-2 spherical lock violated on h: {norm_ratio}"
        assert abs(ws_ratio - 1.0) < 0.02, f"Gen-2 spherical lock violated on W: {ws_ratio}"

    # 6b. RTX 4080 Wall-Clock Latency & FLOP Mirage check (B=8, bf16 eval)
    cfg = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, is_causal=True, max_seq_len=512)
    std_iso_p = StandardTransformer(cfg, num_layers=4).to(device).eval()
    std_iso_f = StandardTransformer(cfg, num_layers=10).to(device).eval()
    huginn = HuginnRecurrentTransformer(cfg, n_prelude_layers=1, n_core_layers=2, n_coda_layers=1).to(device).eval()
    dws = DeltaWorkspaceRT(cfg).to(device).eval()

    latency_summary: Dict[str, Dict[str, float]] = {}
    for B_bench, N, T in [(8, 256, 8), (8, 512, 16), (32, 256, 8), (32, 512, 16)]:
        print(f"\n  Benchmarking RTX 4080 bf16 Eval (B={B_bench}, N={N}, T={T}):")
        x = torch.randint(0, 4096, (B_bench, N), device=device)
        rows = [
            ("Std-IsoParam (L=4)", std_iso_p, None),
            ("Std-IsoFLOP (L=10)", std_iso_f, None),
            (f"Huginn (2R, T={T})", huginn, T),
            (f"DeltaWS-RT (T={T})", dws, T),
        ]
        res_map: Dict[str, Dict[str, float]] = {}
        for label, m, steps in rows:
            clear_cuda_cache()
            prof = measure_throughput_and_vram(
                m, x, num_steps=steps, warmup=5, iters=15, use_amp=True, amp_dtype=torch.bfloat16, mode="eval"
            )
            fl = estimate_flops(m, batch_size=1, seq_len=N, num_steps=steps, device=device)
            res_map[label] = {
                "ms_per_ex": prof["ms_per_example"],
                "gflops_b1": fl["forward_flops_per_example"] / 1e9,
                "vram_mb": prof["peak_vram_mb"],
            }
            print(
                f"    {label:22s}: {prof['ms_per_example']:6.3f} ms/ex | "
                f"{fl['forward_flops_per_example']/1e9:7.3f} GF/ex | "
                f"VRAM={prof['peak_vram_mb']:6.1f} MB"
            )

        dws_key = f"DeltaWS-RT (T={T})"
        hug_key = f"Huginn (2R, T={T})"
        iso_f_key = "Std-IsoFLOP (L=10)"
        ratio_vs_hug = res_map[dws_key]["ms_per_ex"] / max(res_map[hug_key]["ms_per_ex"], 1e-9)
        ratio_vs_isof = res_map[dws_key]["ms_per_ex"] / max(res_map[iso_f_key]["ms_per_ex"], 1e-9)
        ms_per_gf_dws = res_map[dws_key]["ms_per_ex"] / max(res_map[dws_key]["gflops_b1"], 1e-9)
        ms_per_gf_isof = res_map[iso_f_key]["ms_per_ex"] / max(res_map[iso_f_key]["gflops_b1"], 1e-9)
        print(
            f"    -> DWS vs Huginn latency: {ratio_vs_hug:.2f}x | "
            f"DWS vs Std-IsoFLOP(L=10) latency: {ratio_vs_isof:.2f}x | "
            f"ms/GF ratio (DWS/IsoFLOP): {ms_per_gf_dws/ms_per_gf_isof:.2f}x"
        )
        latency_summary[f"B{B_bench}_N{N}_T{T}"] = {
            "dws_ms": res_map[dws_key]["ms_per_ex"],
            "huginn_ms": res_map[hug_key]["ms_per_ex"],
            "std_isof_ms": res_map[iso_f_key]["ms_per_ex"],
            "dws_gf": res_map[dws_key]["gflops_b1"],
            "huginn_gf": res_map[hug_key]["gflops_b1"],
            "ms_per_gf_ratio_vs_isof": ms_per_gf_dws / ms_per_gf_isof,
        }

    print("[PASS] Audit 6: T=64 stability verified & RTX 4080 latency benchmarked.")
    return latency_summary


def audit_7_smoke_train_eval() -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("AUDIT 7: 10-STEP GPU BF16 SMOKE TRAIN+EVAL ON S_5 & LANGUAGE MODELING")
    print("=" * 78)
    results = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        # 7a. s5_group smoke train + eval
        s5_splits = build_s5_splits(
            seed=42, n_train=512, n_val=64, n_test=64, n_ood=64, ood_lengths=(24, 32)
        )
        cfg_s5 = ModelConfig(
            vocab_size=s5_splits.task_spec.vocab_size,
            d_model=256,
            n_heads=4,
            d_ff=704,
            max_seq_len=s5_splits.task_spec.max_seq_len,
            is_causal=s5_splits.task_spec.is_causal,
            pad_token_id=s5_splits.task_spec.pad_token_id,
            num_steps=4,
        )
        m_s5 = DeltaWorkspaceRT(cfg_s5)
        tcfg_s5 = TrainConfig(
            run_id="smoke_track_c_s5",
            task_name="s5_group",
            model_name="delta_workspace_rt",
            seed=42,
            max_steps=10,
            batch_size=32,
            eval_batch_size=32,
            lr=1e-3,
            warmup_steps=2,
            T_train=None,  # Exercises randomized LogNormal-Poisson training horizon!
            eval_every=10,
            eval_depths=(2, 4, 8),
            results_dir=tmpdir,
            use_gpu_lock=False,  # Outer script already holds GPULock!
            max_vram_mb=4500.0,
            max_reserved_vram_mb=4600.0,
        )
        rec_s5 = train_and_evaluate(m_s5, s5_splits, tcfg_s5)
        assert not rec_s5["training"]["diverged"]
        assert rec_s5["training"]["peak_vram_mb"] <= 4500.0
        assert math.isfinite(rec_s5["eval"]["id_test"]["loss"])
        print(
            f"  [s5_group] 10-step smoke OK: val_loss={rec_s5['eval']['id_val']['loss']:.3f}  "
            f"ood_T8_loss={rec_s5['eval']['ood_by_T']['8']['loss']:.3f}  "
            f"peak_vram={rec_s5['training']['peak_vram_mb']:.1f} MB  "
            f"wall={rec_s5['training']['wall_clock_sec']:.2f}s"
        )
        results["s5"] = {
            "val_loss": rec_s5["eval"]["id_val"]["loss"],
            "peak_vram_mb": rec_s5["training"]["peak_vram_mb"],
            "wall_sec": rec_s5["training"]["wall_clock_sec"],
        }

        # 7b. language_modeling smoke train + eval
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
            num_steps=4,
        )
        m_lm = DeltaWorkspaceRT(cfg_lm)
        tcfg_lm = TrainConfig(
            run_id="smoke_track_c_lm",
            task_name="language_modeling",
            model_name="delta_workspace_rt",
            seed=42,
            max_steps=10,
            batch_size=16,
            eval_batch_size=16,
            lr=1e-3,
            warmup_steps=2,
            T_train=4,
            eval_every=10,
            eval_depths=(2, 4, 8),
            results_dir=tmpdir,
            use_gpu_lock=False,
            max_vram_mb=4500.0,
            max_reserved_vram_mb=4600.0,
        )
        rec_lm = train_and_evaluate(m_lm, lm_splits, tcfg_lm)
        assert not rec_lm["training"]["diverged"]
        assert rec_lm["training"]["peak_vram_mb"] <= 4500.0
        assert math.isfinite(rec_lm["eval"]["id_test"]["bpb"])
        print(
            f"  [language_modeling] 10-step smoke OK: val_bpb={rec_lm['eval']['id_val']['bpb']:.3f}  "
            f"ood_T8_bpb={rec_lm['eval']['ood_by_T']['8']['bpb']:.3f}  "
            f"peak_vram={rec_lm['training']['peak_vram_mb']:.1f} MB  "
            f"wall={rec_lm['training']['wall_clock_sec']:.2f}s"
        )
        results["lm"] = {
            "val_bpb": rec_lm["eval"]["id_val"]["bpb"],
            "peak_vram_mb": rec_lm["training"]["peak_vram_mb"],
            "wall_sec": rec_lm["training"]["wall_clock_sec"],
        }

    print("[PASS] Audit 7: Both 10-step GPU bf16 smoke train+eval runs passed cleanly within VRAM ceiling.")
    return results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU (RTX 4080) required for Track C self-audit!"
    device = torch.device("cuda:0")
    print(f"Track C Self-Audit running on: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")

    with gpu_lock(owner="architect-c-audit", timeout_s=600.0, max_vram_gb=4.5):
        reset_peak_vram()
        audit_1_params()
        audit_2_wy_equivalence(device)
        audit_3_flops(device)
        audit_4_strict_causality(device)
        audit_5_padding_and_gradients(device)
        audit_6_stability_and_latency(device)
        audit_7_smoke_train_eval()
        vram = assert_vram_budget(max_allocated_mb=4500.0, max_reserved_mb=4600.0)
        print("\n" + "=" * 78)
        print(
            f"ALL 7 TRACK C AUDITS PASSED! Final peak VRAM: "
            f"allocated={vram['allocated_mb']:.1f} MB, reserved={vram['reserved_mb']:.1f} MB"
        )
        print("=" * 78)


if __name__ == "__main__":
    main()
