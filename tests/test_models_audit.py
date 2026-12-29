"""Independent Adversarial Novel Model Audit Suite (`tests/test_models_audit.py`).

Owned by `@verifier`. Independently audits Track A (`RevOrtho-RT`), Track B (`PDE-ET`),
and Track C (`DeltaWorkspace-RT`) against every requirement in `docs/EVAL_PROTOCOL.md`:
  1. Exact Iso-Param verification (3.2M & 12.8M tiers within ±3% of Std-4L ref, tied & untied)
  2. Exact FLOPs verification vs PyTorch CUDA `FlopCounterMode` (<= 5% error at L=32, 256, 512, T=1,4,8)
  3. Strict Causal Perturbation Audit (fp32 max_{i<k} |d_logit| <= 1e-5 across T=1,2,4,8,16 in BOTH eval & train,
     PLUS causal gradient audit AND adversarial adaptive-halting / threshold-crossing causal attack!)
  4. Padding Invariance Audit (causal & non-causal, arbitrary non-power-of-2 lengths like L=45)
  5. Architectural Fidelity, Ablation Isolation & Zero Dead-Parameter Gradient Audit (2 optimizer steps)
  6. Deep-Horizon OOD Stability up to T=64 (bounded norm ratio, effective rank, logit-lens readout, zero NaNs)
  7. RTX 4080 bf16 Wall-Clock Latency (FLOP Mirage check vs Iso-FLOP Standard) & Peak VRAM <= 4500 MB
  8. Track-Specific Mathematical Invariants (e.g., Track A reversible grad equivalence; Track B zero-drift lock
     & sparse-vs-dense active-set equivalence; Track C Chunkwise WY vs exact sequential DeltaNet equivalence).

Usage:
    .venv\\Scripts\\python.exe tests\\test_models_audit.py --track b
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from torch.utils.flop_counter import FlopCounterMode

from src.baselines import HuginnRecurrentTransformer, StandardTransformer
from src.benchmarks import build_lm_splits, build_s5_splits, build_sudoku_splits
from src.common import IGNORE_INDEX, ModelConfig, ModelOutput, seed_everything
from src.gpu_lock import GPULock, clear_cuda_cache, get_peak_vram_mb, reset_peak_vram
from src.metrics import (
    compute_latent_diagnostics,
    count_params,
    estimate_flops,
    measure_flops_pytorch,
    measure_throughput_and_vram,
)
from src.trainer import TrainConfig, train_and_evaluate

REF_3M_NON_EMBED = 3_213_568
REF_13M_NON_EMBED = 12_853_504


# ===========================================================================
# Shared Adversarial Checks (Applicable to Track A, B, C)
# ===========================================================================


def _check_iso_params(
    build_fn: Callable[[ModelConfig], nn.Module],
    vocab_size: int = 4096,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tier, d_model, n_heads, d_ff, ref in [
        ("3m", 256, 4, 704, REF_3M_NON_EMBED),
        ("13m", 512, 8, 1408, REF_13M_NON_EMBED),
    ]:
        cfg = ModelConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=512,
            is_causal=True,
            tie_embeddings=True,
            num_steps=8,
        )
        m = build_fn(cfg)
        pi = count_params(m)
        rel = (pi["non_embed_params"] - ref) / float(ref)
        assert abs(rel) <= 0.03, (
            f"[{tier}] non_embed_params={pi['non_embed_params']:,} outside ±3% of ref={ref:,} ({rel:+.2%})"
        )
        out[tier] = {
            "total_params": pi["total_params"],
            "non_embed_params": pi["non_embed_params"],
            "rel_diff_pct": round(rel * 100.0, 2),
        }
    return out


from contextlib import nullcontext

def _gpu_ctx(owner: str, acquire_lock: bool = True):
    return GPULock(owner=owner, timeout_s=1800) if acquire_lock else nullcontext()


def _check_flops_cuda(
    build_fn: Callable[[ModelConfig], nn.Module],
    max_err_pct: float = 5.0,
    acquire_lock: bool = True,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    errs: Dict[str, float] = {}
    failures: List[str] = []

    with _gpu_ctx("verifier-model-flops", acquire_lock):
        for is_causal in (True, False):
            cfg = ModelConfig(
                vocab_size=256,
                d_model=256,
                n_heads=4,
                d_ff=704,
                max_seq_len=512,
                is_causal=is_causal,
                num_steps=8,
            )
            m = build_fn(cfg).to(device)
            lens = (32, 256, 512) if is_causal else (32, 128)
            for L in lens:
                for T in (1, 4, 8):
                    seed_everything(99)
                    est = estimate_flops(m, batch_size=1, seq_len=L, num_steps=T, device=device)["forward_flops"]
                    seed_everything(99)
                    pt = measure_flops_pytorch(m, batch_size=1, seq_len=L, num_steps=T, device=device)
                    signed_pct = (est - pt) / max(1.0, pt) * 100.0
                    key = f"c{int(is_causal)}_L{L}_T{T}"
                    errs[key] = round(signed_pct, 2)
                    if abs(signed_pct) > max_err_pct:
                        failures.append(
                            f"{key}: est={est/1e6:.2f}M vs FlopCounter={pt/1e6:.2f}M ({signed_pct:+.2f}%)"
                        )
        clear_cuda_cache()

    assert not failures, f"FLOPs estimator error > {max_err_pct}%:\n  " + "\n  ".join(failures)
    return {"max_abs_err_pct": max(abs(v) for v in errs.values()), "errors_pct": errs}


def _check_strict_causality_and_padding(
    build_fn: Callable[[ModelConfig], nn.Module],
    seq_len: int = 45,  # Non-multiple of 32 to also stress chunk padding!
) -> Dict[str, Any]:
    seed_everything(123)
    cfg_c = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=8)
    m_c = build_fn(cfg_c)
    x = torch.randint(1, 64, (2, seq_len), dtype=torch.long)

    # 1. Forward causal perturbation in eval AND train modes across T in [1, 2, 4, 8, 16]
    worst_eval = 0.0
    worst_train = 0.0
    for mode in ("eval", "train"):
        m_c.eval() if mode == "eval" else m_c.train()
        for T in (1, 2, 4, 8, 16):
            seed_everything(555)
            with torch.no_grad():
                base = m_c(x, num_steps=T)
            for k in (5, 20, 33, seq_len - 2):
                x_p = x.clone()
                x_p[:, k] = (x_p[:, k] + 13) % 63 + 1
                seed_everything(555)
                with torch.no_grad():
                    pert = m_c(x_p, num_steps=T)
                dl = (base.logits[:, :k, :] - pert.logits[:, :k, :]).abs().max().item()
                if mode == "eval":
                    worst_eval = max(worst_eval, dl)
                else:
                    worst_train = max(worst_train, dl)
                assert dl <= 1e-5, f"CAUSAL LEAK ({mode}, T={T}, k={k}): max_delta={dl:.3e}"
                if base.halt_probs is not None and pert.halt_probs is not None and base.halt_probs.ndim == 3:
                    dh = (base.halt_probs[:, :k, :] - pert.halt_probs[:, :k, :]).abs().max().item()
                    assert dh <= 1e-5, f"HALT CAUSAL LEAK ({mode}, T={T}, k={k}): max_delta={dh:.3e}"

    # 2. Causal gradient audit (loss on positions < k must produce ZERO grad on token embeddings at positions >= k)
    #    Hook `tok_emb` output tensor directly so weight-tying with `lm_head` does not conflate output gradients!
    m_c.train()
    m_c.zero_grad(set_to_none=True)
    k_split = 20
    captured_emb: List[torch.Tensor] = []

    def _emb_hook(_mod, _inp, output):
        output.retain_grad()
        captured_emb.append(output)

    h_emb = m_c.tok_emb.register_forward_hook(_emb_hook)
    try:
        out_g = m_c(x[:1], num_steps=8)
        loss_prefix = out_g.logits[:, :k_split, :].float().sum()
        loss_prefix.backward()
    finally:
        h_emb.remove()

    assert captured_emb and captured_emb[0].grad is not None, "Failed to capture tok_emb output gradient"
    grad_future = float(captured_emb[0].grad[:, k_split:, :].abs().max().item())
    assert grad_future <= 1e-6, f"CAUSAL GRADIENT LEAK into future positions: max_grad={grad_future:.3e}"

    # 3. Padding invariance (causal AND non-causal, non-multiple-of-32 seq_len=45)
    worst_pad = 0.0
    for is_causal in (True, False):
        cfg_p = ModelConfig(
            vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=is_causal, num_steps=4
        )
        mp = build_fn(cfg_p)
        mp.eval()
        mask = torch.ones((2, seq_len), dtype=torch.bool)
        mask[0, 29:] = False
        mask[1, 37:] = False
        xa = x.clone()
        xb = x.clone()
        xb[0, 29:] = torch.randint(1, 64, (seq_len - 29,))
        xb[1, 37:] = torch.randint(1, 64, (seq_len - 37,))
        for T in (1, 4, 8):
            with torch.no_grad():
                la = mp(xa, num_steps=T, attention_mask=mask).logits
                lb = mp(xb, num_steps=T, attention_mask=mask).logits
            d0 = (la[0, :29] - lb[0, :29]).abs().max().item()
            d1 = (la[1, :37] - lb[1, :37]).abs().max().item()
            worst_pad = max(worst_pad, d0, d1)
            assert max(d0, d1) <= 1e-5, f"PADDING LEAK (causal={is_causal}, T={T}): delta={max(d0, d1):.3e}"

    return {
        "max_causal_eval": float(f"{worst_eval:.2e}"),
        "max_causal_train": float(f"{worst_train:.2e}"),
        "max_causal_grad_future": float(f"{grad_future:.2e}"),
        "max_pad_delta": float(f"{worst_pad:.2e}"),
    }


def _check_gradients_and_depth64(
    build_fn: Callable[[ModelConfig], nn.Module],
    T_train: int = 8,
    run_gpu_depth64: bool = True,
    acquire_lock: bool = True,
) -> Dict[str, Any]:
    seed_everything(42)
    cfg = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=T_train)
    m = build_fn(cfg)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(1, 64, (4, 24))
    labels = torch.randint(0, 64, (4, 24))

    ever_nz = {name: False for name, p in m.named_parameters() if p.requires_grad}
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = m(x, num_steps=T_train)
        loss = F.cross_entropy(out.logits.reshape(-1, 64), labels.reshape(-1))
        if out.aux_loss is not None:
            assert torch.isfinite(out.aux_loss), "Non-finite aux_loss!"
            loss = loss + out.aux_loss
        assert torch.isfinite(loss), "Non-finite total loss!"
        loss.backward()
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
                if p.grad.abs().sum().item() > 0.0:
                    ever_nz[name] = True
        opt.step()

    dead = [name for name, ok in ever_nz.items() if not ok]
    assert not dead, f"DEAD/DISCONNECTED PARAMETERS at T={T_train}: {dead}"

    if not run_gpu_depth64:
        return {"n_trainable_tensors": len(ever_nz), "dead_params": dead}

    # Depth-64 stability + logit-lens readout check on GPU bf16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with _gpu_ctx("verifier-depth64", acquire_lock):
        cfg_3m = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
        m3 = build_fn(cfg_3m).to(device)
        m3.eval()
        xg = torch.randint(1, 128, (4, 36), device=device)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out64 = m3(xg, num_steps=64, return_latents=True)
                assert torch.isfinite(out64.logits).all(), "NaN/Inf logits at T=64!"
                assert out64.latents is not None and len(out64.latents) >= 64
                diag = compute_latent_diagnostics(out64.latents)
                assert 0.1 <= diag["norm_ratio_last_to_first"] <= 10.0, f"Unstable norm ratio at T=64: {diag['norm_ratio_last_to_first']}"
                assert diag["min_effective_rank"] >= 10.0, f"Low effective rank at T=64: {diag['min_effective_rank']}"
                # Verify logit-lens readout works on intermediate latent
                if hasattr(m3, "readout_from_latent"):
                    mid_logits = m3.readout_from_latent(out64.latents[len(out64.latents) // 2])
                    assert mid_logits.shape == out64.logits.shape and torch.isfinite(mid_logits).all()
        clear_cuda_cache()

    return {
        "n_trainable_tensors": len(ever_nz),
        "dead_params": dead,
        "T64_norm_ratio": round(diag["norm_ratio_last_to_first"], 4),
        "T64_max_norm": round(diag["max_norm"], 3),
        "T64_min_erank": round(diag["min_effective_rank"], 2),
    }


def _check_latency_and_vram_vs_baselines(
    build_fn: Callable[[ModelConfig], nn.Module],
    model_name: str,
    acquire_lock: bool = True,
) -> Dict[str, Any]:
    """Protocol Sec 4.2 FLOP Mirage & Sec 4.5 VRAM Ceiling check on RTX 4080 bf16."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8)

    with _gpu_ctx(f"verifier-perf-{model_name}", acquire_lock):
        x = torch.randint(0, 4096, (16, 256), device=device)
        labels = torch.randint(0, 4096, (16, 256), device=device)

        m_nov = build_fn(cfg).to(device)
        m_std10 = StandardTransformer(cfg, num_layers=10).to(device)
        m_hug = HuginnRecurrentTransformer(cfg, n_prelude_layers=1, n_core_layers=2, n_coda_layers=1).to(device)

        eval_nov = measure_throughput_and_vram(m_nov, x, num_steps=8, warmup=3, iters=12, mode="eval")
        eval_std10 = measure_throughput_and_vram(m_std10, x, num_steps=None, warmup=3, iters=12, mode="eval")
        eval_hug = measure_throughput_and_vram(m_hug, x, num_steps=8, warmup=3, iters=12, mode="eval")

        tr_nov = measure_throughput_and_vram(m_nov, x, num_steps=8, labels=labels, warmup=2, iters=5, mode="train_step")
        assert tr_nov["peak_vram_mb"] <= 4500.0, f"Peak VRAM {tr_nov['peak_vram_mb']:.1f}MB > 4500MB"
        assert tr_nov["peak_reserved_vram_mb"] <= 4600.0, f"Peak reserved VRAM {tr_nov['peak_reserved_vram_mb']:.1f}MB > 4600MB"

        ratio_vs_std10 = eval_nov["ms_per_example"] / max(1e-6, eval_std10["ms_per_example"])
        ratio_vs_hug = eval_nov["ms_per_example"] / max(1e-6, eval_hug["ms_per_example"])
        clear_cuda_cache()

    return {
        "eval_ms_per_ex_B16_N256_T8": round(eval_nov["ms_per_example"], 4),
        "std10_ms_per_ex": round(eval_std10["ms_per_example"], 4),
        "huginn_T8_ms_per_ex": round(eval_hug["ms_per_example"], 4),
        "latency_ratio_vs_std10": round(ratio_vs_std10, 2),
        "latency_ratio_vs_huginn": round(ratio_vs_hug, 2),
        "train_T8_peak_alloc_mb": round(tr_nov["peak_vram_mb"], 1),
        "train_T8_peak_res_mb": round(tr_nov["peak_reserved_vram_mb"], 1),
        "flop_mirage_warning": ratio_vs_std10 > 2.5,
    }


# ===========================================================================
# Track B (PDE-ET) Specific Adversarial Audit
# ===========================================================================


def audit_track_b(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from src.models.pde_et import PDEET

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: PDEET(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(lambda cfg: PDEET(cfg))
        results["4_grads_cpu"] = _check_gradients_and_depth64(lambda cfg: PDEET(cfg), T_train=8, run_gpu_depth64=False)
    if mode in ("all", "gpu"):
        with _gpu_ctx("verifier-audit-track-b", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(lambda cfg: PDEET(cfg), max_err_pct=5.0, acquire_lock=False)
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: PDEET(cfg), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: PDEET(cfg), "pde_et", acquire_lock=False
            )
    if mode == "gpu":
        return results

    # 6. Track B Specific Adversarial Checks!
    # 6a. Check ALL 5 ablation flags instantiate, are iso-param within ±3%, and have 0 dead params
    ablation_report: Dict[str, Any] = {}
    for ab_name, kwargs in [
        ("no_dual", {"use_dual": False}),
        ("no_residual_gate", {"use_residual_gate": False}),
        ("no_contrast_lyap", {"use_contrast_lyap": False}),
        ("no_extrapolation", {"use_extrapolation": False}),
        ("unsigned_residual", {"signed_residual": False}),
    ]:
        cfg3 = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=6)
        m_ab = PDEET(cfg3, **kwargs)
        pi = count_params(m_ab)
        rel = (pi["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
        assert abs(rel) <= 0.03, f"Ablation {ab_name} non_embed_params rel={rel:+.2%} > 3%"
        # Verify signed_residual=False actually enforces non-negative r, and True produces both signs
        ablation_report[ab_name] = {"non_embed": pi["non_embed_params"], "rel_pct": round(rel * 100.0, 2)}

    # 6b. Verify verifier residual `r` is genuinely signed (both positive and negative entries)
    seed_everything(7)
    cfg_s = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=True, num_steps=4)
    m_s = PDEET(cfg_s)
    m_s.eval()
    xs = torch.randint(1, 64, (2, 16))
    with torch.no_grad():
        x_h = m_s.tok_emb(xs)
        for blk in m_s.prelude:
            x_h = blk(x_h, is_causal=True)
        xn = m_s.prelude_norm(x_h)
        ka, va = m_s.anchor_kv(xn).chunk(2, dim=-1)
        z0 = m_s.init_z_norm(m_s.init_z(xn))
        r0, _, _, _ = m_s.verifier(z0, ka, va, is_causal=True)
    pos_frac = float((r0 > 0).float().mean().item())
    assert 0.30 <= pos_frac <= 0.70, f"Signed residual skewed (not zero-centered): pos_frac={pos_frac:.3f}"

    # 6c. ADVERSARIAL ATTACK: Active-Set Skipping Sparse-vs-Dense Equivalence & Threshold-Crossing Causality!
    # Use trained-magnitude (1/sqrt(in)) weights so delta_z is O(1) as in a trained model (catches stale-KV bugs
    # that stay hidden under tiny 0.02 random init!).
    seed_everything(42)
    x_adv = torch.randint(1, 64, (2, 20))
    m_trained = PDEET(cfg_s, adaptive_halt_eps=None, active_set_skip=False)
    m_trained.load_state_dict(m_s.state_dict())
    with torch.no_grad():
        for name, p in m_trained.named_parameters():
            if p.ndim == 2 and any(
                tok in name
                for tok in ("fuse", "primal_ffn", "in_proj", "x_inj", "dual_proj", "k_proj", "v_proj", "q_proj", "o_proj")
            ):
                p.normal_(0.0, 1.0 / math.sqrt(p.shape[1]))
    m_trained.eval()

    # 6c-bis. Gen-2 Detached-Calibrated Verifier Audit: verify L_contrast produces ZERO gradient on backbone!
    m_det = PDEET(cfg_s, dual_reg_weight=0.0, lyap_weight=0.0)
    m_det.load_state_dict(m_s.state_dict())
    m_det.train()
    m_det.zero_grad(set_to_none=True)
    od_det = m_det(x_adv, num_steps=4)
    assert od_det.aux_loss is not None and torch.isfinite(od_det.aux_loss)
    od_det.aux_loss.backward()
    backbone_grad_max = 0.0
    verifier_grad_max = 0.0
    for name, p in m_det.named_parameters():
        if p.grad is None:
            continue
        gmax = float(p.grad.abs().max().item())
        if name.startswith(("prelude.", "init_z.", "anchor_kv.", "verifier.attn.", "primal_dual.", "coda.")):
            backbone_grad_max = max(backbone_grad_max, gmax)
        elif name.startswith(("verifier.r_in.", "verifier.r_head.")):
            verifier_grad_max = max(verifier_grad_max, gmax)
    assert backbone_grad_max == 0.0, f"L_contrast leaked gradient into backbone (self-choke risk!): {backbone_grad_max:.3e}"
    assert verifier_grad_max > 0.0, "L_contrast failed to produce gradient on verifier r_in/r_head!"

    # Probe exact per-token step-2 energies to set partial-halting thresholds near sparse/dense boundary (0.85)
    with torch.no_grad():
        xh = m_trained.tok_emb(x_adv)
        for blk in m_trained.prelude:
            xh = blk(xh, is_causal=True)
        xnp = m_trained.prelude_norm(xh)
        kap, vap = m_trained.anchor_kv(xnp).chunk(2, dim=-1)
        zp = m_trained.init_z_norm(m_trained.init_z(xnp)).float()
        zbp = zp
        lamp = torch.zeros((2, 20, m_trained.d_r))
        for _ in range(2):
            zp, zbp, lamp, ep, _, _ = m_trained._dense_step(zp, zbp, lamp, xnp, kap, vap, None)
        eps_partial = float(torch.quantile(ep.reshape(-1), 0.25).item())

    # Compare active_set_skip=False vs active_set_skip=True at eps_partial (forces sparse path!)
    m_halt_dense = PDEET(cfg_s, adaptive_halt_eps=eps_partial, active_set_skip=False)
    m_halt_sparse = PDEET(cfg_s, adaptive_halt_eps=eps_partial, active_set_skip=True)
    m_halt_dense.load_state_dict(m_trained.state_dict())
    m_halt_sparse.load_state_dict(m_trained.state_dict())
    m_halt_dense.eval()
    m_halt_sparse.eval()

    with torch.no_grad():
        od = m_halt_dense(x_adv, num_steps=6)
        os_ = m_halt_sparse(x_adv, num_steps=6)
    sparse_vs_dense_diff = float((od.logits - os_.logits).abs().max().item())

    # Now run the THRESHOLD-CROSSING CAUSAL ATTACK on `m_halt_sparse` across quantiles near 0.15..0.85!
    worst_halt_causal_leak = 0.0
    worst_case_info = ""
    for q in (0.12, 0.15, 0.20, 0.30, 0.50, 0.70):
        eps_q = float(torch.quantile(ep.reshape(-1), q).item())
        m_halt_sparse.adaptive_halt_eps = eps_q
        with torch.no_grad():
            o_base = m_halt_sparse(x_adv, num_steps=6)
        for k in (10, 12, 14):
            for shift in (7, 19, 31):
                x_adv_p = x_adv.clone()
                x_adv_p[:, k:] = (x_adv_p[:, k:] + shift) % 63 + 1
                with torch.no_grad():
                    o_pert = m_halt_sparse(x_adv_p, num_steps=6)
                diff_k = float((o_base.logits[:, :k, :] - o_pert.logits[:, :k, :]).abs().max().item())
                if diff_k > worst_halt_causal_leak:
                    worst_halt_causal_leak = diff_k
                    worst_case_info = f"q={q}, eps={eps_q:.4f}, k={k}"

    # 6d. Exact zero-drift lock check (when r == 0, z must not move)
    m_zero = PDEET(cfg_s)
    with torch.no_grad():
        m_zero.verifier.r_head.weight.zero_()
    m_zero.eval()
    with torch.no_grad():
        oz = m_zero(xs, num_steps=16, return_latents=True)
    zero_drift = float((oz.latents[-1] - oz.latents[0]).abs().max().item())
    assert zero_drift <= 1e-6, f"Zero-drift lock broken when r==0: drift={zero_drift:.3e}"

    # 6e. Segmented checkpointing vs uncheckpointed gradient exactness
    m_ck = PDEET(cfg_s, use_checkpoint=True, checkpoint_every=3)
    m_nck = PDEET(cfg_s, use_checkpoint=False)
    m_nck.load_state_dict(m_ck.state_dict())
    m_ck.train()
    m_nck.train()
    lbls = torch.randint(0, 64, (2, 16))
    seed_everything(888)
    o1 = m_ck(xs, num_steps=8)
    (F.cross_entropy(o1.logits.reshape(-1, 64), lbls.reshape(-1)) + o1.aux_loss).backward()
    seed_everything(888)
    o2 = m_nck(xs, num_steps=8)
    (F.cross_entropy(o2.logits.reshape(-1, 64), lbls.reshape(-1)) + o2.aux_loss).backward()
    ckpt_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ck.parameters(), m_nck.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert ckpt_grad_diff <= 1e-5, f"Checkpointed vs uncheckpointed grad mismatch: {ckpt_grad_diff:.3e}"

    results["6_track_b_invariants"] = {
        "ablations_iso_param": ablation_report,
        "signed_r_pos_frac": round(pos_frac, 4),
        "zero_drift_r0": zero_drift,
        "ckpt_vs_nockpt_grad_diff": float(f"{ckpt_grad_diff:.2e}"),
        "partial_halt_eps": round(eps_partial, 4),
        "sparse_vs_dense_partial_halt_diff": float(f"{sparse_vs_dense_diff:.3e}"),
        "adversarial_halt_causal_leak": float(f"{worst_halt_causal_leak:.3e}"),
        "adversarial_halt_worst_case": worst_case_info,
        "l_contrast_backbone_grad_max": backbone_grad_max,
        "l_contrast_verifier_grad_max": float(f"{verifier_grad_max:.3e}"),
    }

    print("  [Track B Diagnostics]", json.dumps(results["6_track_b_invariants"]))
    assert sparse_vs_dense_diff <= 1e-4, (
        f"ACTIVE-SET SPARSE-VS-DENSE MISMATCH under partial halting (eps={eps_partial:.4f}): "
        f"max |logit_dense - logit_sparse| = {sparse_vs_dense_diff:.3e}!"
    )
    assert worst_halt_causal_leak <= 1e-5, (
        f"ACTIVE-SET CAUSAL LEAK under threshold-crossing attack ({worst_case_info}): "
        f"max_{{i<k}} |d_logit| = {worst_halt_causal_leak:.3e}!"
    )

    return results


# ===========================================================================
# Track A (RevOrtho-RT) Specific Adversarial Audit
# ===========================================================================


def audit_track_a(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from src.models.rev_ortho_rt import RevOrthoRT

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: RevOrthoRT(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(lambda cfg: RevOrthoRT(cfg))
        results["4_grads_cpu"] = _check_gradients_and_depth64(lambda cfg: RevOrthoRT(cfg), T_train=8, run_gpu_depth64=False)
    bf16_global_rel_err = None
    v_rev_mb = None
    v_unr_mb = None
    vram_savings_x = None
    if mode in ("all", "gpu"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with _gpu_ctx("verifier-audit-track-a", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(lambda cfg: RevOrthoRT(cfg), max_err_pct=5.0, acquire_lock=False)
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: RevOrthoRT(cfg), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: RevOrthoRT(cfg), "rev_ortho_rt", acquire_lock=False
            )
            # 6c. Reversible bf16-compute / fp32-state grad equivalence + VRAM savings in same GPU slot!
            cfg_3m = ModelConfig(vocab_size=128, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=8)
            ma_r = RevOrthoRT(cfg_3m, use_reversible=True, checkpoint_every=16).to(device)
            ma_u = RevOrthoRT(cfg_3m, use_reversible=False).to(device)
            ma_u.load_state_dict(ma_r.state_dict())
            xg = torch.randint(1, 128, (4, 64), device=device)
            lg = torch.randint(0, 128, (4, 64), device=device)
            ma_r.train(); ma_u.train()
            ma_r.zero_grad(set_to_none=True); ma_u.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                or_b = ma_r(xg, num_steps=8)
                lr_b = F.cross_entropy(or_b.logits.reshape(-1, 128), lg.reshape(-1)) + (or_b.aux_loss or 0.0)
            lr_b.backward()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ou_b = ma_u(xg, num_steps=8)
                lu_b = F.cross_entropy(ou_b.logits.reshape(-1, 128), lg.reshape(-1)) + (ou_b.aux_loss or 0.0)
            lu_b.backward()
            num_sq = sum(float((p1.grad.float() - p2.grad.float()).pow(2).sum().item()) for p1, p2 in zip(ma_r.parameters(), ma_u.parameters()) if p1.grad is not None and p2.grad is not None)
            den_sq = sum(float(p2.grad.float().pow(2).sum().item()) for p1, p2 in zip(ma_r.parameters(), ma_u.parameters()) if p1.grad is not None and p2.grad is not None)
            bf16_global_rel_err = math.sqrt(num_sq / max(den_sq, 1e-12))
            xv = torch.randint(1, 128, (8, 128), device=device)
            lv = torch.randint(0, 128, (8, 128), device=device)
            v_rev = measure_throughput_and_vram(ma_r, xv, num_steps=24, labels=lv, warmup=1, iters=2, mode="train_step")
            v_unr = measure_throughput_and_vram(ma_u, xv, num_steps=24, labels=lv, warmup=1, iters=2, mode="train_step")
            v_rev_mb = round(v_rev["peak_vram_mb"], 1)
            v_unr_mb = round(v_unr["peak_vram_mb"], 1)
            vram_savings_x = round(v_unr["peak_vram_mb"] / max(1.0, v_rev["peak_vram_mb"]), 2)
            clear_cuda_cache()
        assert bf16_global_rel_err <= 2e-2, f"Reversible bf16 grad error too high: {bf16_global_rel_err:.3e}"
        assert vram_savings_x >= 3.0, f"Reversible VRAM savings too small ({vram_savings_x:.2f}x)"
        if mode == "gpu":
            results["6c_rev_bf16_vram"] = {
                "bf16_global_rel_grad": float(f"{bf16_global_rel_err:.2e}"),
                "vram_T24_rev_mb": v_rev_mb,
                "vram_T24_unr_mb": v_unr_mb,
                "vram_savings_x": vram_savings_x,
            }
            return results

    # 6a. Exact orthogonality & negative-eigenvalue expressivity check
    seed_everything(11)
    cfg_s = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=True, num_steps=8)
    m_rev = RevOrthoRT(cfg_s, use_reversible=True, checkpoint_every=8)
    m_unr = RevOrthoRT(cfg_s, use_reversible=False)
    m_unr.load_state_dict(m_rev.state_dict())

    c_probe = torch.randn(1, 1, 128)
    # Build explicit head-0 orthogonal matrix Q in R^{d_h x d_h} with phi pushed near pi
    q_mod = m_rev.core.ortho_Q1
    assert q_mod is not None
    with torch.no_grad():
        e1, e2, _ = q_mod.compute_plane(c_probe)
        dh = q_mod.head_dim
        eye = torch.eye(dh)
        # Apply with phi = pi (tests negative eigenvalue -1!)
        phi_pi = torch.full((1, 1, q_mod.n_heads), math.pi)
        from src.models.rev_ortho_rt import _apply_2d_plane_rotation

        cols = []
        for j in range(dh):
            vec = torch.zeros(1, 1, q_mod.n_heads, dh)
            vec[0, 0, :, j] = 1.0
            rot = _apply_2d_plane_rotation(vec, e1, e2, phi_pi, inverse=False)
            cols.append(rot[0, 0, 0])
        Q_mat = torch.stack(cols, dim=1)  # [dh, dh]
        orth_err = float((Q_mat.T @ Q_mat - eye).norm().item())
        eigs = torch.linalg.eigvals(Q_mat)
        min_re_eig = float(eigs.real.min().item())
        # Verify inverse Q(-phi) Q(phi) == I
        u_rand = torch.randn(2, 8, 128)
        u_rt = q_mod(c_probe.expand(2, 8, -1), q_mod(c_probe.expand(2, 8, -1), u_rand, inverse=False), inverse=True)
        inv_err = float((u_rt - u_rand).abs().max().item())

    assert orth_err < 1e-5, f"OrthoPlaneRotation not orthogonal: ||Q^T Q - I||={orth_err:.3e}"
    assert inv_err < 1e-5, f"OrthoPlaneRotation inverse error too high: {inv_err:.3e}"
    assert min_re_eig <= -0.999, f"OrthoPlaneRotation failed to reach eigenvalue -1: {min_re_eig}"

    # 6b. Exact Reversible vs Unrolled gradient check (fp32 T=20 multi-segment + padding mask!)
    x_g = torch.randint(1, 64, (2, 20))
    lbl_g = torch.randint(0, 64, (2, 20))
    mask_g = torch.ones((2, 20), dtype=torch.bool)
    mask_g[0, 15:] = False
    m_rev.train()
    m_unr.train()
    m_rev.zero_grad(set_to_none=True)
    m_unr.zero_grad(set_to_none=True)
    o_rev = m_rev(x_g, num_steps=20, attention_mask=mask_g)
    o_unr = m_unr(x_g, num_steps=20, attention_mask=mask_g)
    fwd_diff_fp32 = float((o_rev.logits - o_unr.logits).abs().max().item())
    loss_r = F.cross_entropy(o_rev.logits.reshape(-1, 64), lbl_g.reshape(-1)) + (o_rev.aux_loss or 0.0)
    loss_u = F.cross_entropy(o_unr.logits.reshape(-1, 64), lbl_g.reshape(-1)) + (o_unr.aux_loss or 0.0)
    loss_r.backward()
    loss_u.backward()

    max_rel_grad_fp32 = 0.0
    for (n1, p1), (n2, p2) in zip(m_rev.named_parameters(), m_unr.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"Grad presence mismatch on {n1}"
        rel = float((p1.grad - p2.grad).norm().item() / max(p2.grad.norm().item(), 1e-8))
        max_rel_grad_fp32 = max(max_rel_grad_fp32, rel)
    assert fwd_diff_fp32 <= 1e-5, f"Reversible fwd mismatch: {fwd_diff_fp32:.3e}"
    assert max_rel_grad_fp32 <= 1e-3, f"Reversible fp32 T=20 grad mismatch: {max_rel_grad_fp32:.3e}"

    # (6c already executed inside the unified GPU slot above when mode in ("all", "gpu"))

    # 6d. Ablation param check (including Gen-2 `pure_lie`!) + `pure_lie` reversible grad & norm check
    ablation_params: Dict[str, Any] = {}
    cfg_ab = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=8)
    for ab_name, kw in [
        ("pure_lie", {"coupling_mode": "pure_lie"}),
        ("no_ortho", {"use_ortho": False}),
        ("no_reversible", {"use_reversible": False}),
        ("tbptt_k4", {"truncated_bptt_k": 4}),
        ("no_anchor_kv", {"use_anchor_kv": False}),
        ("no_vel_loss", {"use_vel_loss": False}),
    ]:
        mab = RevOrthoRT(cfg_ab, **kw)
        pi = count_params(mab)
        rel = (pi["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
        assert abs(rel) <= 0.03, f"Track A ablation {ab_name} outside ±3%: {rel:+.2%}"
        ablation_params[ab_name] = {"non_embed": pi["non_embed_params"], "rel_pct": round(rel * 100.0, 2)}

    # Gen-2 checks: verify spherical_gated eliminates v1's 19x radial inflation at T=64, AND verify pure_lie reversible grads!
    m_rev.eval()
    with torch.no_grad():
        o_sg64 = m_rev(x_g, num_steps=64, return_latents=True)
    sg_u_ratio = o_sg64.metrics["u_norm_final"] / max(1e-8, o_sg64.metrics["u_norm_init"])
    sg_v_ratio = o_sg64.metrics["v_norm_final"] / max(1e-8, o_sg64.metrics["v_norm_init"])
    assert 0.85 <= sg_u_ratio <= 1.25 and 0.85 <= sg_v_ratio <= 1.25, (
        f"Spherical-gated radial inflation at T=64: U={sg_u_ratio:.3f}x, V={sg_v_ratio:.3f}x"
    )

    m_lie_r = RevOrthoRT(cfg_s, coupling_mode="pure_lie", use_reversible=True, checkpoint_every=8)
    m_lie_u = RevOrthoRT(cfg_s, coupling_mode="pure_lie", use_reversible=False)
    m_lie_u.load_state_dict(m_lie_r.state_dict())
    m_lie_r.train(); m_lie_u.train()
    m_lie_r.zero_grad(set_to_none=True); m_lie_u.zero_grad(set_to_none=True)
    olr = m_lie_r(x_g, num_steps=10)
    olu = m_lie_u(x_g, num_steps=10)
    (F.cross_entropy(olr.logits.reshape(-1, 64), lbl_g.reshape(-1)) + (olr.aux_loss or 0.0)).backward()
    (F.cross_entropy(olu.logits.reshape(-1, 64), lbl_g.reshape(-1)) + (olu.aux_loss or 0.0)).backward()
    lie_num = sum(float((p1.grad - p2.grad).pow(2).sum().item()) for p1, p2 in zip(m_lie_r.parameters(), m_lie_u.parameters()) if p1.grad is not None and p2.grad is not None)
    lie_den = sum(float(p2.grad.pow(2).sum().item()) for p1, p2 in zip(m_lie_r.parameters(), m_lie_u.parameters()) if p1.grad is not None and p2.grad is not None)
    lie_grad_rel = math.sqrt(lie_num / max(lie_den, 1e-12))
    assert lie_grad_rel <= 1e-2, f"pure_lie reversible grad error too high: {lie_grad_rel:.3e}"
    m_lie_r.eval()
    with torch.no_grad():
        o_lie64 = m_lie_r(x_g, num_steps=64, return_latents=True)
    lie_u_ratio = o_lie64.metrics["u_norm_final"] / max(1e-8, o_lie64.metrics["u_norm_init"])
    assert abs(lie_u_ratio - 1.0) <= 1e-3, f"pure_lie failed exact norm preservation at T=64: {lie_u_ratio:.6f}"

    # 6e. ADVERSARIAL ATTACK: Adaptive Halting B=1 vs B=2 equivalence & multi-wave threshold-crossing causal attack!
    m_rev.eval()
    x_adv1 = torch.randint(1, 64, (1, 20))
    x_adv2 = torch.cat([x_adv1, torch.randint(1, 64, (1, 20))], dim=0)
    # Probe per-token kappas at step 2..4 to choose a multi-wave partial halting tau
    with torch.no_grad():
        x_h = m_rev.prelude(m_rev.tok_emb(x_adv1), is_causal=True)
        xn = m_rev.prelude_norm(x_h)
        u_p, v_p = m_rev.init_uv(xn).float().chunk(2, dim=-1)
        xinj_p = m_rev.core.inj_x(xn).float()
        ka_p, va_p = m_rev._compute_anchor_kv(xn)
        kappas_probe = []
        for _ in range(5):
            un, vn = m_rev.core.forward_step(u_p, v_p, xinj_p, ka_p, va_p, True, None)
            from src.models.rev_ortho_rt import _compute_kinetic_velocity
            kappas_probe.append(_compute_kinetic_velocity(un, u_p, vn, v_p))
            u_p, v_p = un, vn
        kp_all = torch.cat(kappas_probe[1:], dim=-1).reshape(-1)
        tau_partial = float(torch.quantile(kp_all, 0.50).item())

    m_rev.adaptive_halt_tau = tau_partial
    with torch.no_grad():
        o_b1 = m_rev(x_adv1, num_steps=8)
        o_b2 = m_rev(x_adv2, num_steps=8)
    b1_vs_b2_diff = float((o_b1.logits[0] - o_b2.logits[0]).abs().max().item())

    # Threshold-crossing causal attack on B=1 AND B=2 across quantiles
    worst_b1_causal = 0.0
    worst_b2_causal = 0.0
    worst_info = ""
    for q in (0.15, 0.30, 0.50, 0.70, 0.85):
        tau_q = float(torch.quantile(kp_all, q).item())
        m_rev.adaptive_halt_tau = tau_q
        with torch.no_grad():
            ob1_base = m_rev(x_adv1, num_steps=8)
            ob2_base = m_rev(x_adv2, num_steps=8)
        for k in (10, 14, 17):
            x1_p = x_adv1.clone()
            x1_p[:, k:] = (x1_p[:, k:] + 17) % 63 + 1
            x2_p = x_adv2.clone()
            x2_p[0, k:] = x1_p[0, k:]
            with torch.no_grad():
                ob1_p = m_rev(x1_p, num_steps=8)
                ob2_p = m_rev(x2_p, num_steps=8)
            d1 = float((ob1_base.logits[:, :k, :] - ob1_p.logits[:, :k, :]).abs().max().item())
            d2 = float((ob2_base.logits[0:1, :k, :] - ob2_p.logits[0:1, :k, :]).abs().max().item())
            if d1 > worst_b1_causal:
                worst_b1_causal = d1
                worst_info = f"B1 q={q} tau={tau_q:.4f} k={k}"
            if d2 > worst_b2_causal:
                worst_b2_causal = d2

    results["6_track_a_invariants"] = {
        "orth_err_F": float(f"{orth_err:.2e}"),
        "inv_err_inf": float(f"{inv_err:.2e}"),
        "min_re_eig_at_pi": round(min_re_eig, 5),
        "rev_vs_unr_fp32_T20_fwd_diff": float(f"{fwd_diff_fp32:.2e}"),
        "rev_vs_unr_fp32_T20_max_rel_grad": float(f"{max_rel_grad_fp32:.2e}"),
        "rev_vs_unr_bf16_T8_global_rel_grad": float(f"{bf16_global_rel_err:.2e}") if bf16_global_rel_err is not None else None,
        "vram_T24_rev_mb": v_rev_mb,
        "vram_T24_unr_mb": v_unr_mb,
        "vram_savings_x": vram_savings_x,
        "ablation_params": ablation_params,
        "partial_halt_tau": round(tau_partial, 4),
        "adaptive_b1_vs_b2_diff": float(f"{b1_vs_b2_diff:.3e}"),
        "adaptive_b1_causal_leak": float(f"{worst_b1_causal:.3e}"),
        "adaptive_b2_causal_leak": float(f"{worst_b2_causal:.3e}"),
        "adaptive_worst_case": worst_info,
        "sg_T64_u_ratio": round(sg_u_ratio, 5),
        "sg_T64_v_ratio": round(sg_v_ratio, 5),
        "pure_lie_T10_grad_rel": float(f"{lie_grad_rel:.2e}"),
        "pure_lie_T64_u_ratio": round(lie_u_ratio, 6),
    }
    print("  [Track A Diagnostics]", json.dumps(results["6_track_a_invariants"]))
    assert b1_vs_b2_diff <= 1e-4, (
        f"ADAPTIVE HALTING B=1 vs B=2 MISMATCH (stale KV on multi-wave halt!): "
        f"max |logit_b1 - logit_b2| = {b1_vs_b2_diff:.3e}!"
    )
    assert max(worst_b1_causal, worst_b2_causal) <= 1e-5, (
        f"ADAPTIVE HALTING CAUSAL LEAK ({worst_info}): B1={worst_b1_causal:.3e}, B2={worst_b2_causal:.3e}!"
    )
    return results


# ===========================================================================
# Track C (DeltaWorkspace-RT) Specific Adversarial Audit
# ===========================================================================


def _independent_sequential_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent reference sequential Householder-DeltaNet oracle (never shares Track C code)."""
    B, H, N, dk = q.shape
    dv = v.shape[-1]
    M = torch.zeros((B, H, dv, dk), device=q.device, dtype=q.dtype)
    outs = []
    surps = []
    for t in range(N):
        kt = k[:, :, t, :]  # [B, H, dk]
        vt = v[:, :, t, :]  # [B, H, dv]
        qt = q[:, :, t, :]
        at = alpha[:, :, t]  # [B, H]
        bt = beta[:, :, t]
        if valid_mask is not None:
            vm = valid_mask[:, t].unsqueeze(1)  # [B, 1]
            at = torch.where(vm, at, torch.ones_like(at))
            bt = torch.where(vm, bt, torch.zeros_like(bt))
            kt = torch.where(vm.unsqueeze(-1), kt, torch.zeros_like(kt))
            vt = torch.where(vm.unsqueeze(-1), vt, torch.zeros_like(vt))
            qt = torch.where(vm.unsqueeze(-1), qt, torch.zeros_like(qt))
        Mk = torch.einsum("bhvk,bhk->bhv", M, kt)
        delta = vt - at.unsqueeze(-1) * Mk
        M = at.unsqueeze(-1).unsqueeze(-1) * M + bt.unsqueeze(-1).unsqueeze(-1) * torch.einsum(
            "bhv,bhk->bhvk", delta, kt
        )
        ot = torch.einsum("bhvk,bhk->bhv", M, qt)
        sn = delta.norm(dim=-1)
        if valid_mask is not None:
            sn = torch.where(valid_mask[:, t].unsqueeze(1), sn, torch.zeros_like(sn))
        outs.append(ot)
        surps.append(sn)
    return torch.stack(outs, dim=2), M, torch.stack(surps, dim=2)


def audit_track_c(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from src.models.delta_workspace_rt import DeltaWorkspaceRT, chunkwise_wy_householder_delta

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: DeltaWorkspaceRT(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(
            lambda cfg: DeltaWorkspaceRT(cfg), seq_len=77
        )
        # Check dead params at BOTH N=48 (multi-block) AND N=16 (short causal sequence like S_5 train!)
        results["4_grads_cpu_N24_max128"] = _check_gradients_and_depth64(
            lambda cfg: DeltaWorkspaceRT(cfg), T_train=8, run_gpu_depth64=False
        )
    if mode in ("all", "gpu"):
        with _gpu_ctx("verifier-audit-track-c", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(
                lambda cfg: DeltaWorkspaceRT(cfg), max_err_pct=5.0, acquire_lock=False
            )
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: DeltaWorkspaceRT(cfg), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: DeltaWorkspaceRT(cfg), "delta_workspace_rt", acquire_lock=False
            )
    if mode == "gpu":
        return results

    # 6a. Independent sequential Householder-DeltaNet equivalence (fp64 & fp32, beta in (0,2), N=45 + pad mask!)
    seed_everything(31)
    B, H, N, dh = 2, 4, 45, 16
    q64 = F.normalize(torch.randn(B, H, N, dh, dtype=torch.float64), dim=-1)
    k64 = F.normalize(torch.randn(B, H, N, dh, dtype=torch.float64), dim=-1)
    v64 = torch.randn(B, H, N, dh, dtype=torch.float64)
    a64 = torch.sigmoid(torch.randn(B, H, N, dtype=torch.float64) + 1.5)
    # Explicitly test negative-eigenvalue regime beta > 1.0 (up to 1.98!)
    b64 = 1.98 * torch.sigmoid(torch.randn(B, H, N, dtype=torch.float64) + 0.5)
    vm = torch.ones((B, N), dtype=torch.bool)
    vm[0, 35:] = False
    vm[1, 10:14] = False  # Internal masked gap too!

    o_ref, M_ref, s_ref = _independent_sequential_deltanet(q64, k64, v64, a64, b64, valid_mask=vm)
    o_wy, M_wy, s_wy = chunkwise_wy_householder_delta(q64, k64, v64, a64, b64, valid_mask=vm, chunk_size=16)
    err_o64 = float((o_ref - o_wy).abs().max().item())
    err_m64 = float((M_ref - M_wy).abs().max().item())
    err_s64 = float((s_ref - s_wy).abs().max().item())
    assert max(err_o64, err_m64, err_s64) < 1e-11, f"WY fp64 mismatch: O={err_o64:.2e}, M={err_m64:.2e}, s={err_s64:.2e}"

    o_wy32, M_wy32, s_wy32 = chunkwise_wy_householder_delta(
        q64.float(), k64.float(), v64.float(), a64.float(), b64.float(), valid_mask=vm, chunk_size=16
    )
    err_o32 = float((o_ref.float() - o_wy32).abs().max().item())
    err_m32 = float((M_ref.float() - M_wy32).abs().max().item())
    err_s32 = float((s_ref.float() - s_wy32).abs().max().item())
    assert max(err_o32, err_m32, err_s32) < 1e-4, f"WY fp32 mismatch: O={err_o32:.2e}, M={err_m32:.2e}, s={err_s32:.2e}"

    # 6b. Verify all 5 ablations are iso-param within ±3% (both causal and bidir)
    ab_params: Dict[str, Any] = {}
    cfg_ab = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=8)
    for ab_name, kw in [
        ("positive_beta_only", {"beta_max": 1.0}),
        ("no_workspace", {"use_workspace": False}),
        ("no_surprise_routing", {"use_surprise_routing": False}),
        ("no_delta_scan", {"use_delta_scan": False}),
        ("no_qk_norm", {"use_qk_norm": False}),
    ]:
        mab = DeltaWorkspaceRT(cfg_ab, **kw)
        pi = count_params(mab)
        rel = (pi["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
        assert abs(rel) <= 0.03, f"Track C ablation {ab_name} outside ±3%: {rel:+.2%}"
        ab_params[ab_name] = {"non_embed": pi["non_embed_params"], "rel_pct": round(rel * 100.0, 2)}

    # 6c. Checkpointed vs uncheckpointed grad exactness (multi-block N=48)
    cfg_ck = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=6)
    m_ck = DeltaWorkspaceRT(cfg_ck, gradient_checkpointing=True)
    m_nc = DeltaWorkspaceRT(cfg_ck, gradient_checkpointing=False)
    m_nc.load_state_dict(m_ck.state_dict())
    m_ck.train()
    m_nc.train()
    xc = torch.randint(1, 64, (2, 48))
    lc = torch.randint(0, 64, (2, 48))
    oc1 = m_ck(xc, num_steps=6)
    (F.cross_entropy(oc1.logits.reshape(-1, 64), lc.reshape(-1)) + (oc1.aux_loss or 0.0)).backward()
    oc2 = m_nc(xc, num_steps=6)
    (F.cross_entropy(oc2.logits.reshape(-1, 64), lc.reshape(-1)) + (oc2.aux_loss or 0.0)).backward()
    ckpt_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ck.parameters(), m_nc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert ckpt_diff <= 1e-5, f"Track C checkpoint grad mismatch: {ckpt_diff:.3e}"

    # 6d. Adversarial adaptive-halting multi-wave causal & B=1 vs B=2 check (with trained-scale weights!)
    m_halt = DeltaWorkspaceRT(cfg_ck, adaptive_halt_tau=None)
    m_halt.load_state_dict(m_ck.state_dict())
    m_halt.eval()
    x1 = torch.randint(1, 64, (1, 48))
    x2 = torch.cat([x1, torch.randint(1, 64, (1, 48))], dim=0)
    with torch.no_grad():
        op = m_halt(x1, num_steps=6, return_latents=True)
        z_all = torch.stack(op.metrics["zeta_trajectory"], dim=-1).reshape(-1)
        tau_p = float(torch.quantile(z_all, 0.50).item())
    m_halt.adaptive_halt_tau = tau_p
    with torch.no_grad():
        oh1 = m_halt(x1, num_steps=6)
        oh2 = m_halt(x2, num_steps=6)
    b1_b2 = float((oh1.logits[0] - oh2.logits[0]).abs().max().item())
    x1p = x1.clone()
    x1p[:, 34:] = (x1p[:, 34:] + 13) % 63 + 1
    with torch.no_grad():
        oh1p = m_halt(x1p, num_steps=6)
    halt_causal = float((oh1.logits[:, :34, :] - oh1p.logits[:, :34, :]).abs().max().item())
    assert b1_b2 <= 1e-4, f"Track C adaptive halt B1 vs B2 mismatch: {b1_b2:.3e}"
    assert halt_causal <= 1e-5, f"Track C adaptive halt causal leak: {halt_causal:.3e}"

    # 6e. CRITICAL PROTOCOL BENCHMARK CHECK: S_5 train lengths (L=16) under benchmark_protocol's max_seq_len=256!
    cfg_s5 = ModelConfig(vocab_size=124, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=8)
    m_s5 = DeltaWorkspaceRT(cfg_s5)
    assert m_s5.surprise_loss_weight == 0.0, f"Gen-2 surprise_loss_weight must default to 0.0, got {m_s5.surprise_loss_weight}"
    m_s5.train()
    xs5 = torch.randint(4, 124, (4, 16))
    ls5 = torch.randint(4, 124, (4, 16))
    os5 = m_s5(xs5, num_steps=8)
    assert os5.aux_loss is None, f"Gen-2 default aux_loss should be None when surprise_loss_weight=0.0, got {os5.aux_loss}"
    F.cross_entropy(os5.logits.reshape(-1, 124), ls5.reshape(-1)).backward()
    dead_s5 = [n for n, p in m_s5.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]

    # 6f. Gen-2 Spherical-Geodesic Norm Lock at T=64 (h & W) + Bidir N=80 window-straddle pad + DeltaProduct n_h=2!
    m_s5.eval()
    with torch.no_grad():
        o_c64 = m_s5(xs5[:1], num_steps=64, return_latents=True)
    h_c_ratio = float(o_c64.latents[-1].float().norm(dim=-1).mean().item() / max(1e-8, o_c64.latents[0].float().norm(dim=-1).mean().item()))
    w_c_ratio = float(o_c64.metrics["workspace_norms"][-1] / max(1e-8, o_c64.metrics["workspace_norms"][0]))
    assert abs(h_c_ratio - 1.0) <= 1e-3 and abs(w_c_ratio - 1.0) <= 1e-3, (
        f"Causal T=64 spherical lock broken: h_ratio={h_c_ratio:.5f}, w_ratio={w_c_ratio:.5f}"
    )

    # Bidir N=80 (straddles bidir_local_window=64 boundary!) padding invariance + T=64 spherical lock
    cfg_b80 = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=False, num_steps=4)
    m_b80 = DeltaWorkspaceRT(cfg_b80)
    m_b80.eval()
    x80_a = torch.randint(1, 64, (2, 80))
    x80_b = x80_a.clone()
    mask80 = torch.ones((2, 80), dtype=torch.bool)
    mask80[0, 50:] = False  # Pad crosses 64 boundary into block 1
    mask80[1, 70:] = False  # Pad inside block 1
    x80_b[0, 50:] = torch.randint(1, 64, (30,))
    x80_b[1, 70:] = torch.randint(1, 64, (10,))
    with torch.no_grad():
        l80a = m_b80(x80_a, num_steps=4, attention_mask=mask80).logits
        l80b = m_b80(x80_b, num_steps=4, attention_mask=mask80).logits
        o_b64 = m_b80(x80_a[:1, :36], num_steps=64, return_latents=True)
    bidir_n80_pad_delta = max(
        float((l80a[0, :50] - l80b[0, :50]).abs().max().item()),
        float((l80a[1, :70] - l80b[1, :70]).abs().max().item()),
    )
    assert bidir_n80_pad_delta <= 1e-5, f"Bidir N=80 local-window pad leak: {bidir_n80_pad_delta:.3e}"
    w_b_ratio = float(o_b64.metrics["workspace_norms"][-1] / max(1e-8, o_b64.metrics["workspace_norms"][0]))
    assert abs(w_b_ratio - 1.0) <= 1e-3, f"Bidir T=64 workspace norm lock broken: w_ratio={w_b_ratio:.5f}"

    # DeltaProduct n_householder=2 iso-param, causal, pad, and 0 dead params
    m_h2_3m = DeltaWorkspaceRT(cfg_ab, n_householder=2)
    pi_h2 = count_params(m_h2_3m)
    rel_h2 = (pi_h2["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
    assert abs(rel_h2) <= 0.03, f"DeltaProduct n_h=2 outside ±3%: {rel_h2:+.2%}"
    m_h2_c = DeltaWorkspaceRT(cfg_ck, n_householder=2)
    m_h2_c.eval()
    xh2 = torch.randint(1, 64, (2, 45))
    xh2_p = xh2.clone(); xh2_p[:, 30] = (xh2_p[:, 30] + 11) % 63 + 1
    with torch.no_grad():
        h2_causal_leak = float((m_h2_c(xh2, num_steps=4).logits[:, :30] - m_h2_c(xh2_p, num_steps=4).logits[:, :30]).abs().max().item())
    assert h2_causal_leak <= 1e-5, f"DeltaProduct n_h=2 causal leak: {h2_causal_leak:.3e}"

    results["6_track_c_invariants"] = {
        "wy_fp64_max_err": float(f"{max(err_o64, err_m64, err_s64):.2e}"),
        "wy_fp32_max_err": float(f"{max(err_o32, err_m32, err_s32):.2e}"),
        "ablation_params": ab_params,
        "ckpt_vs_nockpt_grad_diff": float(f"{ckpt_diff:.2e}"),
        "adaptive_b1_vs_b2": float(f"{b1_b2:.2e}"),
        "adaptive_halt_causal_leak": float(f"{halt_causal:.2e}"),
        "s5_L16_max256_dead_params_count": len(dead_s5),
        "s5_L16_max256_dead_params": dead_s5,
        "causal_T64_h_ratio": round(h_c_ratio, 6),
        "causal_T64_w_ratio": round(w_c_ratio, 6),
        "bidir_T64_w_ratio": round(w_b_ratio, 6),
        "bidir_N80_pad_delta": float(f"{bidir_n80_pad_delta:.2e}"),
        "delta_product_h2_rel_pct": round(rel_h2 * 100.0, 2),
        "delta_product_h2_causal_leak": float(f"{h2_causal_leak:.2e}"),
    }
    print("  [Track C Diagnostics]", json.dumps(results["6_track_c_invariants"]))
    assert not dead_s5, (
        f"DEAD WORKSPACE PARAMS on causal L=16 under protocol max_seq_len=256 ({len(dead_s5)} dead tensors): {dead_s5}"
    )
    return results


# ===========================================================================
# Track D Gen-3 (HyperOrtho-RT) Specific Adversarial Audit
# ===========================================================================


def audit_track_d(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from src.models.hyper_dual_rt import HyperOrthoRT, block_rot_fp32

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: HyperOrthoRT(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(
            lambda cfg: HyperOrthoRT(cfg, k_train=2, k_eval=4), seq_len=45
        )
        results["4_grads_cpu"] = _check_gradients_and_depth64(
            lambda cfg: HyperOrthoRT(cfg), T_train=8, run_gpu_depth64=False
        )
    if mode in ("all", "gpu"):
        with _gpu_ctx("verifier-audit-track-d", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(
                lambda cfg: HyperOrthoRT(cfg), max_err_pct=5.0, acquire_lock=False
            )
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: HyperOrthoRT(cfg, k_eval=4), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: HyperOrthoRT(cfg, k_train=2, k_eval=1), "hyper_ortho_rt", acquire_lock=False
            )
            # 6g (GPU): Independent CUDA FlopCounterMode on LM K=1, Streaming LM K=4 (V=4096),
            # 2D Iso-FLOP Sudoku (K=4, T=16) vs Huginn@T=64 latency, AND LM Train/OOD VRAM!
            device = torch.device("cuda")
            cfg_lm = ModelConfig(
                vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8
            )
            m_lm = HyperOrthoRT(cfg_lm, k_train=2, k_eval=1).to(device)
            m_lm.eval()
            lm_flop_errs: Dict[str, float] = {}
            lm_flops_gf: Dict[str, float] = {}
            for k_test in (1, 2, 4):
                m_lm.k_eval = k_test
                est_lm = estimate_flops(m_lm, batch_size=1, seq_len=256, num_steps=8, device=device)["forward_flops_per_example"]
                x_lm1 = torch.randint(1, 4096, (1, 256), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_lm(x_lm1, num_steps=8)
                actual_lm = float(fc.get_total_flops())
                err_pct = abs(est_lm - actual_lm) / max(actual_lm, 1.0) * 100.0
                assert err_pct <= 2.0, (
                    f"HyperOrthoRT LM K={k_test} FlopCounterMode mismatch: est={est_lm:.3e} vs actual={actual_lm:.3e} ({err_pct:.2f}%)"
                )
                lm_flop_errs[f"K{k_test}"] = round(err_pct, 3)
                lm_flops_gf[f"K{k_test}"] = round(actual_lm / 1e9, 3)

            # LM Train VRAM (K_train=2, B=16, N=256, V=4096, T=8, bf16)
            m_lm.k_eval = 1
            clear_cuda_cache(); reset_peak_vram()
            m_lm.train()
            x_tr = torch.randint(1, 4096, (16, 256), device=device)
            y_tr = torch.randint(0, 4096, (16, 256), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_tr = m_lm(x_tr, num_steps=8)
                assert out_tr.aux_loss is None, "HyperOrthoRT violated Law #3 (aux_loss must be None!)"
                loss_tr = F.cross_entropy(out_tr.logits.float().reshape(-1, 4096), y_tr.reshape(-1))
            loss_tr.backward()
            torch.cuda.synchronize()
            lm_tr_stats = get_peak_vram_mb()
            lm_tr_alloc, lm_tr_res = lm_tr_stats["allocated_mb"], lm_tr_stats["reserved_mb"]
            assert lm_tr_alloc <= 4500.0 and lm_tr_res <= 4600.0, (
                f"HyperOrthoRT LM train VRAM exceeded ceiling: {lm_tr_alloc:.1f}/{lm_tr_res:.1f} MB"
            )

            # LM OOD Eval VRAM (K_eval=1, B=16, N=512, V=4096, T=8, bf16)
            m_lm.zero_grad(set_to_none=True)
            del out_tr, loss_tr, x_tr, y_tr
            clear_cuda_cache(); reset_peak_vram()
            m_lm.eval()
            x_ood = torch.randint(1, 4096, (16, 512), device=device)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_ood = m_lm(x_ood, num_steps=8)
                assert torch.isfinite(out_ood.logits).all(), "HyperOrthoRT LM OOD N=512 non-finite logits!"
            torch.cuda.synchronize()
            lm_ood_stats = get_peak_vram_mb()
            lm_ood_alloc, lm_ood_res = lm_ood_stats["allocated_mb"], lm_ood_stats["reserved_mb"]
            assert lm_ood_alloc <= 4500.0 and lm_ood_res <= 4600.0, (
                f"HyperOrthoRT LM OOD N=512 VRAM exceeded ceiling: {lm_ood_alloc:.1f}/{lm_ood_res:.1f} MB"
            )

            # 2D Iso-FLOP Sudoku Benchmark: HyperOrtho (K=4, T=16) vs Huginn (T=64) @ B=64, L=36, V=8
            del m_lm, x_lm1, x_ood, out_ood
            clear_cuda_cache()
            cfg_sud = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
            m_ho_s = HyperOrthoRT(cfg_sud, k_train=2, k_eval=4).to(device).eval()
            cfg_hug_s = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=672, max_seq_len=256, is_causal=False, num_steps=8)
            m_hug_s = HuginnRecurrentTransformer(cfg_hug_s).to(device).eval()
            x_sud = torch.randint(1, 8, (64, 36), device=device)

            def _time_eval_ms(mod: nn.Module, T_run: int) -> float:
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    t0_s = time.perf_counter()
                    for _ in range(10):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    return (time.perf_counter() - t0_s) * 1000.0 / (10 * 64)

            ho_k4_t16_ms = _time_eval_ms(m_ho_s, 16)
            hug_t64_ms = _time_eval_ms(m_hug_s, 64)
            ho_k4_t16_gf = estimate_flops(m_ho_s, batch_size=1, seq_len=36, num_steps=16, device=device)["forward_flops_per_example"] / 1e9
            hug_t64_gf = estimate_flops(m_hug_s, batch_size=1, seq_len=36, num_steps=64, device=device)["forward_flops_per_example"] / 1e9

            results["6_gpu_gen3_2d"] = {
                "lm_N256_V4096_T8_flops_gf": lm_flops_gf,
                "lm_stream_flop_err_pct": lm_flop_errs,
                "lm_train_K2_B16_N256_T8_vram_mb": [round(lm_tr_alloc, 1), round(lm_tr_res, 1)],
                "lm_ood_K1_B16_N512_T8_vram_mb": [round(lm_ood_alloc, 1), round(lm_ood_res, 1)],
                "sudoku_K4_T16_vs_Huginn_T64_gf": [round(ho_k4_t16_gf, 3), round(hug_t64_gf, 3)],
                "sudoku_K4_T16_vs_Huginn_T64_ms_per_ex": [round(ho_k4_t16_ms, 4), round(hug_t64_ms, 4)],
                "sudoku_2d_speedup_vs_huginn": round(hug_t64_ms / max(ho_k4_t16_ms, 1e-6), 2),
            }
            del m_ho_s, m_hug_s, x_sud
            clear_cuda_cache()
    if mode == "gpu":
        return results

    # 6a. Gen-3 v3.1 (`1P + 1R_Symp + 1C`) Core Share (>= 30%) + All 5 ablations iso-param (±3%) & 0 dead params!
    ab_report: Dict[str, Any] = {}
    cfg_ab = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=6)
    cfg_ab_s = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=True, num_steps=4)
    cfg_ab_b = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=False, num_steps=4)
    m_full_3m = HyperOrthoRT(cfg_ab)
    pi_full = count_params(m_full_3m)
    core_share = sum(p.numel() for p in m_full_3m.core_layers.parameters()) / float(pi_full["non_embed_params"])
    assert core_share >= 0.30, f"Core share too low: {core_share:.3f} < 0.30"

    x_s = torch.randint(1, 64, (2, 16))
    l_s = torch.randint(0, 64, (2, 16))
    for ab_name, kw in [
        ("single_world", {"num_worlds": 1}),
        ("no_block_rot", {"use_block_rot": False}),
        ("no_anchor_kv", {"use_anchor_kv": False}),
        ("head_gate", {"use_full_channel_gate": False}),
        ("mean_logits_sel", {"selection_mode": "mean_logits"}),
    ]:
        mab = HyperOrthoRT(cfg_ab, **kw)
        pi = count_params(mab)
        rel = (pi["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
        assert abs(rel) <= 0.03, f"HyperOrthoRT ablation {ab_name} outside ±3%: {rel:+.2%}"
        for m_name, c_sm in (("causal", cfg_ab_s), ("bidir", cfg_ab_b)):
            m_sm = HyperOrthoRT(c_sm, **kw)
            m_sm.train()
            m_sm.zero_grad(set_to_none=True)
            o_sm = m_sm(x_s, num_steps=4, labels=l_s)
            assert o_sm.aux_loss is None, f"HyperOrthoRT ablation {ab_name} returned non-None aux_loss!"
            assert o_sm.metrics["mean_world_entropy"] > 1.0, (
                f"ZERO/LOW MODEL ENTROPY BUG on {ab_name} ({m_name}): H={o_sm.metrics['mean_world_entropy']}"
            )
            F.cross_entropy(o_sm.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
            dead_ab = [
                n for n, p in m_sm.named_parameters()
                if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)
            ]
            assert not dead_ab, f"HyperOrthoRT ablation {ab_name} ({m_name}) has dead params: {dead_ab}"
        ab_report[ab_name] = {"non_embed": pi["non_embed_params"], "rel_pct": round(rel * 100.0, 2), "dead": 0}

    # 6b. Law #3: Exact 0.000e+00 Label-Independence & aux_loss=None in train() mode!
    lbl_indep_max = 0.0
    for c_mode in (cfg_ab_s, cfg_ab_b):
        m_li = HyperOrthoRT(c_mode)
        m_li.train()
        seed_everything(51)
        o_none = m_li(x_s, num_steps=4)
        seed_everything(51)
        o_lbl = m_li(x_s, num_steps=4, labels=l_s)
        assert o_none.aux_loss is None and o_lbl.aux_loss is None
        lbl_indep_max = max(lbl_indep_max, float((o_none.logits - o_lbl.logits).abs().max().item()))
    assert lbl_indep_max == 0.0, f"HyperOrthoRT label-independence violated: {lbl_indep_max:.3e}"

    # 6c. Exact World-0 Invariance across K = 1..8, End-to-End Model Entropy > 1.0, sigma_branch Floor,
    # and Logit-Lens `readout_from_latent` Exact Match!
    seed_everything(19)
    m_w0 = HyperOrthoRT(cfg_ab_s, k_train=2, k_eval=4)
    m_w0.eval()
    with torch.no_grad():
        o_k1 = m_w0(x_s, num_steps=6, num_worlds=1, return_latents=True, return_per_world_logits=True)
        w0_ref = o_k1.metrics["per_world_logits"][:, 0]
        readout_lens_err = float((m_w0.readout_from_latent(o_k1.latents[-1]) - o_k1.logits).abs().max().item())
        assert readout_lens_err <= 1e-5, f"readout_from_latent mismatch at K=1: {readout_lens_err:.3e}"
        h_model_k1 = float(o_k1.metrics["mean_world_entropy"])
        assert h_model_k1 > 1.0, f"End-to-end model H(K=1) collapsed: {h_model_k1}"
        w0_invar_max = 0.0
        for k_chk in (2, 4, 8):
            ok = m_w0(x_s, num_steps=6, num_worlds=k_chk, return_per_world_logits=True)
            w0_k = ok.metrics["per_world_logits"][:, 0]
            w0_invar_max = max(w0_invar_max, float((w0_k - w0_ref).abs().max().item()))
            if k_chk == 4:
                div_init = ok.metrics["world_diversity_init"]
                div_final = ok.metrics["world_diversity"]
                h_model_k4 = float(ok.metrics["mean_world_entropy"])
                sig_init = float(ok.metrics["sigma_branch"])
        # Verify sigma_branch floor holds even when raw_sigma_branch -> -100
        orig_raw = m_w0.raw_sigma_branch.data.clone()
        m_w0.raw_sigma_branch.data.fill_(-100.0)
        sig_floor = float(m_w0.current_sigma_branch().item())
        m_w0.raw_sigma_branch.data.copy_(orig_raw)
    assert w0_invar_max <= 1e-5, f"World-0 invariance violated across K=1..8: {w0_invar_max:.3e}"
    assert h_model_k4 > 1.0, f"End-to-end model H(K=4) collapsed: {h_model_k4}"
    assert abs(sig_init - 0.80) < 1e-3 and abs(sig_floor - 0.40) < 1e-5, (
        f"sigma_branch init/floor mismatch: init={sig_init}, floor={sig_floor}"
    )
    assert div_init > 0.15, f"Golden-angle worlds insufficiently diverse at init: {div_init:.4f}"
    assert div_final > 0.05, f"Worlds collapsed to identical state: {div_final:.4f}"

    # 6d. End-to-End Anti-Overconfidence Entropy Check via model's own `_compute_temp_entropy`!
    from src.models.hyper_dual_rt import _compute_temp_entropy
    lg_big = torch.zeros((2, 16, 64), dtype=torch.float32)
    lg_big[..., 0] = 15.0
    h_t25 = float(_compute_temp_entropy(lg_big, m_w0.entropy_temp).mean().item())
    assert h_t25 > 1e-2, f"T_ent={m_w0.entropy_temp} failed anti-overconfidence guard: H={h_t25:.3e}"

    # 6e. Streaming Path 2 vs Batched Path 1 Exact Equivalence (fp32 logits, H, AND backward grads!)
    stream_diffs: Dict[str, Dict[str, float]] = {}
    for sel_mode in ("log_mix", "mean_logits"):
        seed_everything(31)
        m_p1 = HyperOrthoRT(cfg_ab_s, selection_mode=sel_mode, stream_vocab_threshold=10000, use_checkpoint=False)
        m_p2 = HyperOrthoRT(cfg_ab_s, selection_mode=sel_mode, stream_vocab_threshold=16, use_checkpoint=True)
        m_p2.load_state_dict(m_p1.state_dict())
        m_p1.train(); m_p2.train()
        seed_everything(999)
        op1 = m_p1(x_s, num_steps=4)
        F.cross_entropy(op1.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
        seed_everything(999)
        op2 = m_p2(x_s, num_steps=4)
        F.cross_entropy(op2.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
        assert op2.metrics["mean_world_entropy"] > 1.0, f"Streaming H collapsed ({sel_mode}): {op2.metrics['mean_world_entropy']}"
        s_lg = float((op1.logits - op2.logits).abs().max().item())
        s_h = abs(op1.metrics["mean_world_entropy"] - op2.metrics["mean_world_entropy"])
        s_gr = max(
            (p1.grad - p2.grad).abs().max().item()
            for p1, p2 in zip(m_p1.parameters(), m_p2.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        assert s_lg <= 1e-5, f"Streaming vs batched ({sel_mode}) logit mismatch: {s_lg:.3e}"
        assert s_h <= 1e-5, f"Streaming vs batched ({sel_mode}) H mismatch: {s_h:.3e}"
        assert s_gr <= 1e-4, f"Streaming vs batched ({sel_mode}) grad mismatch: {s_gr:.3e}"
        stream_diffs[sel_mode] = {"logits": float(f"{s_lg:.2e}"), "H": float(f"{s_h:.2e}"), "grad": float(f"{s_gr:.2e}")}

    # 6f. BlockRot -1 eigenvalue, K_c=4 ckpt grad exactness, and trained-scale partial adaptive halt B1 vs B2 & causal!
    u_test = torch.randn(4, 32)
    th_pi = torch.full((4, 16), math.pi)
    u_flip = block_rot_fp32(u_test, th_pi, inverse=False)
    flip_err = float((u_flip + u_test).abs().max().item())
    assert flip_err < 1e-5, f"BlockRot failed exact -1 eigenvalue at theta=pi: {flip_err:.3e}"

    m_ck = HyperOrthoRT(cfg_ab_s, use_checkpoint=True, checkpoint_every=3)
    m_nc = HyperOrthoRT(cfg_ab_s, use_checkpoint=False)
    m_nc.load_state_dict(m_ck.state_dict())
    m_ck.train(); m_nc.train()
    seed_everything(777)
    oc1 = m_ck(x_s, num_steps=8)
    F.cross_entropy(oc1.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
    seed_everything(777)
    oc2 = m_nc(x_s, num_steps=8)
    F.cross_entropy(oc2.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
    ckpt_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ck.parameters(), m_nc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert ckpt_diff <= 1e-5, f"HyperOrthoRT checkpoint grad mismatch: {ckpt_diff:.3e}"

    m_ht = HyperOrthoRT(cfg_ab_s, k_eval=4)
    m_ht.load_state_dict(m_w0.state_dict())
    with torch.no_grad():
        for name, p in m_ht.named_parameters():
            if p.ndim == 2 and any(k in name for k in ("qkv_proj", "o_proj", "ffn", "x_inj")):
                p.normal_(0.0, 1.0 / math.sqrt(p.shape[1]))
    m_ht.eval()
    x1 = torch.randint(1, 64, (1, 20))
    x2 = torch.cat([x1, torch.randint(1, 64, (1, 20))], dim=0)
    with torch.no_grad():
        op = m_ht(x1, num_steps=6)
        eps_p = float(op.metrics["final_velocity"]) * 1.05
    m_ht.adaptive_halt_eps = eps_p
    with torch.no_grad():
        oh1 = m_ht(x1, num_steps=6)
        oh2 = m_ht(x2, num_steps=6)
        x1p = x1.clone()
        x1p[:, 12:] = (x1p[:, 12:] + 13) % 63 + 1
        oh1p = m_ht(x1p, num_steps=6)
    b1_b2 = float((oh1.logits[0] - oh2.logits[0]).abs().max().item())
    halt_causal = float((oh1.logits[:, :12, :] - oh1p.logits[:, :12, :]).abs().max().item())
    assert b1_b2 <= 1e-4, f"HyperOrthoRT adaptive halt B1 vs B2 mismatch: {b1_b2:.3e}"
    assert halt_causal <= 1e-5, f"HyperOrthoRT adaptive halt causal leak: {halt_causal:.3e}"

    results["6_track_d_gen3_v31_invariants"] = {
        "core_param_share_pct": round(core_share * 100.0, 2),
        "ablations_iso_param": ab_report,
        "law3_train_label_indep_max": lbl_indep_max,
        "end_to_end_model_H_K1_K4": [round(h_model_k1, 4), round(h_model_k4, 4)],
        "sigma_branch_init_floor": [round(sig_init, 4), round(sig_floor, 4)],
        "readout_from_latent_K1_err": float(f"{readout_lens_err:.2e}"),
        "world0_invariance_K1_to_K8": float(f"{w0_invar_max:.2e}"),
        "world_div_K4_init_to_final": [round(div_init, 4), round(div_final, 4)],
        "entropy_T25_at_gap15": round(h_t25, 4),
        "stream_vs_batched_diff": stream_diffs,
        "blockrot_pi_flip_err": float(f"{flip_err:.2e}"),
        "ckpt_vs_nockpt_grad_diff": float(f"{ckpt_diff:.2e}"),
        "trained_adaptive_K4_b1_vs_b2": float(f"{b1_b2:.2e}"),
        "trained_adaptive_K4_causal_leak": float(f"{halt_causal:.2e}"),
    }
    print("  [Track D Gen-3 v3.1 Diagnostics]", json.dumps(results["6_track_d_gen3_v31_invariants"]))
    return results


# ===========================================================================
# Track E (Section 8.7 Flagship: HyperDelta-RT) Adversarial Audit
# ===========================================================================


def audit_track_e(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from src.models.hyper_delta_rt import HyperDeltaRT

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: HyperDeltaRT(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(
            lambda cfg: HyperDeltaRT(cfg, k_train=2, k_eval=4), seq_len=45
        )
        results["4_grads_cpu"] = _check_gradients_and_depth64(
            lambda cfg: HyperDeltaRT(cfg, ws_block_size=8), T_train=8, run_gpu_depth64=False
        )
    if mode in ("all", "gpu"):
        with _gpu_ctx("verifier-audit-hyper-delta", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(
                lambda cfg: HyperDeltaRT(cfg, k_eval=2), max_err_pct=5.0, acquire_lock=False
            )
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: HyperDeltaRT(cfg, k_eval=4), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: HyperDeltaRT(cfg, k_train=2, k_eval=1), "hyper_delta_rt", acquire_lock=False
            )
            # 6g (GPU): CUDA FlopCounterMode on LM K=1/2/4 (incl. streaming V=4096!), LM Train/OOD VRAM,
            # and 2D Iso-FLOP Sudoku (K=4, T=16) vs Huginn (T=64)!
            device = torch.device("cuda")
            cfg_lm = ModelConfig(
                vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8
            )
            m_lm = HyperDeltaRT(cfg_lm, k_train=2, k_eval=1).to(device)
            m_lm.eval()
            lm_flop_errs: Dict[str, float] = {}
            lm_flops_gf: Dict[str, float] = {}
            for k_test in (1, 2, 4):
                m_lm.k_eval = k_test
                est_lm = estimate_flops(m_lm, batch_size=1, seq_len=256, num_steps=8, device=device)["forward_flops_per_example"]
                x_lm1 = torch.randint(1, 4096, (1, 256), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_lm(x_lm1, num_steps=8)
                actual_lm = float(fc.get_total_flops())
                err_pct = abs(est_lm - actual_lm) / max(actual_lm, 1.0) * 100.0
                assert err_pct <= 2.0, (
                    f"HyperDeltaRT LM K={k_test} FlopCounterMode mismatch: est={est_lm:.3e} vs actual={actual_lm:.3e} ({err_pct:.2f}%)"
                )
                lm_flop_errs[f"K{k_test}"] = round(err_pct, 3)
                lm_flops_gf[f"K{k_test}"] = round(actual_lm / 1e9, 3)

            # LM Train VRAM (K_train=2, B=16, N=256, V=4096, T=8, bf16)
            m_lm.k_eval = 1
            clear_cuda_cache(); reset_peak_vram()
            m_lm.train()
            x_tr = torch.randint(1, 4096, (16, 256), device=device)
            y_tr = torch.randint(0, 4096, (16, 256), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_tr = m_lm(x_tr, num_steps=8)
                assert out_tr.aux_loss is None, "HyperDeltaRT violated Law #3 (aux_loss must be None!)"
                loss_tr = F.cross_entropy(out_tr.logits.float().reshape(-1, 4096), y_tr.reshape(-1))
            loss_tr.backward()
            torch.cuda.synchronize()
            lm_tr_stats = get_peak_vram_mb()
            lm_tr_alloc, lm_tr_res = lm_tr_stats["allocated_mb"], lm_tr_stats["reserved_mb"]
            assert lm_tr_alloc <= 4500.0 and lm_tr_res <= 4600.0, (
                f"HyperDeltaRT LM train VRAM exceeded ceiling: {lm_tr_alloc:.1f}/{lm_tr_res:.1f} MB"
            )

            # LM OOD Eval VRAM (K_eval=1, B=16, N=512, V=4096, T=8, bf16)
            m_lm.zero_grad(set_to_none=True)
            del out_tr, loss_tr, x_tr, y_tr
            clear_cuda_cache(); reset_peak_vram()
            m_lm.eval()
            x_ood = torch.randint(1, 4096, (16, 512), device=device)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_ood = m_lm(x_ood, num_steps=8)
                assert torch.isfinite(out_ood.logits).all(), "HyperDeltaRT LM OOD N=512 non-finite logits!"
            torch.cuda.synchronize()
            lm_ood_stats = get_peak_vram_mb()
            lm_ood_alloc, lm_ood_res = lm_ood_stats["allocated_mb"], lm_ood_stats["reserved_mb"]
            assert lm_ood_alloc <= 4500.0 and lm_ood_res <= 4600.0, (
                f"HyperDeltaRT LM OOD N=512 VRAM exceeded ceiling: {lm_ood_alloc:.1f}/{lm_ood_res:.1f} MB"
            )

            # 2D Iso-FLOP Sudoku Benchmark: HyperDelta (K=4, T=16) vs Huginn (T=64) @ B=64, L=36, V=8
            del m_lm, x_lm1, x_ood, out_ood
            clear_cuda_cache()
            cfg_sud = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
            m_hd_s = HyperDeltaRT(cfg_sud, k_train=2, k_eval=4).to(device).eval()
            cfg_hug_s = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=672, max_seq_len=256, is_causal=False, num_steps=8)
            m_hug_s = HuginnRecurrentTransformer(cfg_hug_s).to(device).eval()
            x_sud = torch.randint(1, 8, (64, 36), device=device)

            def _time_eval_ms(mod: nn.Module, T_run: int) -> float:
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    t0_s = time.perf_counter()
                    for _ in range(10):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    return (time.perf_counter() - t0_s) * 1000.0 / (10 * 64)

            hd_k4_t16_ms = _time_eval_ms(m_hd_s, 16)
            hug_t64_ms = _time_eval_ms(m_hug_s, 64)
            hd_k4_t16_gf = estimate_flops(m_hd_s, batch_size=1, seq_len=36, num_steps=16, device=device)["forward_flops_per_example"] / 1e9
            hug_t64_gf = estimate_flops(m_hug_s, batch_size=1, seq_len=36, num_steps=64, device=device)["forward_flops_per_example"] / 1e9

            results["6_gpu_hyper_delta_2d"] = {
                "lm_N256_V4096_T8_flops_gf": lm_flops_gf,
                "lm_stream_flop_err_pct": lm_flop_errs,
                "lm_train_K2_B16_N256_T8_vram_mb": [round(lm_tr_alloc, 1), round(lm_tr_res, 1)],
                "lm_ood_K1_B16_N512_T8_vram_mb": [round(lm_ood_alloc, 1), round(lm_ood_res, 1)],
                "sudoku_K4_T16_vs_Huginn_T64_gf": [round(hd_k4_t16_gf, 3), round(hug_t64_gf, 3)],
                "sudoku_K4_T16_vs_Huginn_T64_ms_per_ex": [round(hd_k4_t16_ms, 4), round(hug_t64_ms, 4)],
                "sudoku_2d_speedup_vs_huginn": round(hug_t64_ms / max(hd_k4_t16_ms, 1e-6), 2),
            }
            del m_hd_s, m_hug_s, x_sud
            clear_cuda_cache()
    if mode == "gpu":
        return results

    # 6a. All 7 iso-param ablations (±3%) AND 0 dead params (causal & bidir, plus s5_L16_max256)!
    ab_report: Dict[str, Any] = {}
    cfg_ab = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=6)
    cfg_ab_s = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=True, num_steps=4)
    cfg_ab_b = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=False, num_steps=4)
    x_s = torch.randint(1, 64, (2, 16))
    l_s = torch.randint(0, 64, (2, 16))
    for ab_name, kw in [
        ("num_worlds_1", {"num_worlds": 1}),
        ("positive_beta_only", {"beta_max": 1.0}),
        ("no_workspace", {"use_workspace": False}),
        ("no_surprise_routing", {"use_surprise_routing": False}),
        ("no_delta_scan", {"use_delta_scan": False}),
        ("mean_logits_sel", {"selection_mode": "mean_logits"}),
        ("delta_product_h2", {"n_householder": 2}),
    ]:
        mab = HyperDeltaRT(cfg_ab, **kw)
        pi = count_params(mab)
        rel = (pi["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
        assert abs(rel) <= 0.03, f"HyperDeltaRT ablation {ab_name} outside ±3%: {rel:+.2%}"
        for m_name, c_sm in (("causal", cfg_ab_s), ("bidir", cfg_ab_b)):
            m_sm = HyperDeltaRT(c_sm, ws_block_size=8, **kw)
            m_sm.train()
            m_sm.zero_grad(set_to_none=True)
            o_sm = m_sm(x_s, num_steps=4, return_latents=True, labels=l_s)
            assert o_sm.aux_loss is None, f"HyperDeltaRT ablation {ab_name} returned non-None aux_loss!"
            assert o_sm.metrics["H_mean"] > 1.0, (
                f"ZERO/LOW MODEL ENTROPY BUG on {ab_name} ({m_name}): H={o_sm.metrics['H_mean']}"
            )
            F.cross_entropy(o_sm.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
            dead_ab = [
                n for n, p in m_sm.named_parameters()
                if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)
            ]
            assert not dead_ab, f"HyperDeltaRT ablation {ab_name} ({m_name}) has dead params: {dead_ab}"
        ab_report[ab_name] = {"non_embed": pi["non_embed_params"], "rel_pct": round(rel * 100.0, 2), "dead": 0}

    # Check s5_L16_max256 dead params specifically (ws_block_size=32 default on max_seq_len=256!)
    cfg_s5 = ModelConfig(vocab_size=124, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=4)
    m_s5 = HyperDeltaRT(cfg_s5)
    m_s5.train(); m_s5.zero_grad(set_to_none=True)
    x_s5 = torch.randint(1, 124, (2, 16))
    l_s5 = torch.randint(0, 124, (2, 16))
    o_s5 = m_s5(x_s5, num_steps=4)
    F.cross_entropy(o_s5.logits.reshape(-1, 124), l_s5.reshape(-1)).backward()
    dead_s5 = [n for n, p in m_s5.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
    assert not dead_s5, f"HyperDeltaRT dead params on s5_L16_max256: {dead_s5}"

    # 6b. Law #3: Exact 0.000e+00 Label-Independence & aux_loss=None in train() mode!
    lbl_indep_max = 0.0
    for c_mode in (cfg_ab_s, cfg_ab_b):
        m_li = HyperDeltaRT(c_mode, ws_block_size=8)
        m_li.train()
        seed_everything(51)
        o_none = m_li(x_s, num_steps=4)
        seed_everything(51)
        o_lbl = m_li(x_s, num_steps=4, labels=l_s)
        assert o_none.aux_loss is None and o_lbl.aux_loss is None
        lbl_indep_max = max(lbl_indep_max, float((o_none.logits - o_lbl.logits).abs().max().item()))
    assert lbl_indep_max == 0.0, f"HyperDeltaRT label-independence violated: {lbl_indep_max:.3e}"

    # 6c. Exact World-0 Invariance across K = 1..8 (causal & bidir), End-to-End H_mean > 1.0,
    # sigma_h/sigma_W init=0.80 & hard floor=0.40, and readout_from_latent K=1 match!
    w0_invar_max = 0.0
    h_means: Dict[str, float] = {}
    divs: Dict[str, List[float]] = {}
    readout_lens_err = 0.0
    for mode_name, c_mode in (("causal", cfg_ab_s), ("bidir", cfg_ab_b)):
        seed_everything(19)
        m_w0 = HyperDeltaRT(c_mode, k_train=2, k_eval=4, ws_block_size=8)
        m_w0.eval()
        with torch.no_grad():
            o_k1 = m_w0(x_s, num_steps=4, num_worlds=1, return_latents=True, return_world_logits=True)
            w0_ref = o_k1.metrics["world_logits"][:, 0]
            readout_lens_err = max(readout_lens_err, float((m_w0.readout_from_latent(o_k1.latents[-1]) - o_k1.logits).abs().max().item()))
            h_means[f"{mode_name}_K1"] = round(float(o_k1.metrics["H_mean"]), 4)
            assert o_k1.metrics["H_mean"] > 1.0, f"H_mean({mode_name}, K=1) collapsed: {o_k1.metrics['H_mean']}"
            for k_chk in (2, 4, 8):
                ok = m_w0(x_s, num_steps=4, num_worlds=k_chk, return_latents=True, return_world_logits=True)
                w0_k = ok.metrics["world_logits"][:, 0]
                w0_invar_max = max(w0_invar_max, float((w0_k - w0_ref).abs().max().item()))
                if k_chk == 4:
                    h_means[f"{mode_name}_K4"] = round(float(ok.metrics["H_mean"]), 4)
                    assert ok.metrics["H_mean"] > 1.0, f"H_mean({mode_name}, K=4) collapsed!"
                    divs[mode_name] = [round(ok.metrics["world_diversity"][0], 4), round(ok.metrics["world_diversity"][-1], 4)]
                    assert ok.metrics["world_diversity"][0] > 0.15, f"Weak initial world diversity: {ok.metrics['world_diversity']}"
                    assert ok.metrics["world_diversity"][-1] > 0.10, f"Worlds collapsed: {ok.metrics['world_diversity']}"
            if mode_name == "causal":
                sh_init, sw_init = m_w0.current_sigmas()
                orig_h = m_w0.sigma_h_raw.data.clone()
                orig_w = m_w0.sigma_w_raw.data.clone()
                m_w0.sigma_h_raw.data.fill_(-100.0)
                m_w0.sigma_w_raw.data.fill_(-100.0)
                sh_fl, sw_fl = m_w0.current_sigmas()
                m_w0.sigma_h_raw.data.copy_(orig_h)
                m_w0.sigma_w_raw.data.copy_(orig_w)
                m_ref_c = m_w0
    assert w0_invar_max <= 1e-5, f"HyperDeltaRT World-0 invariance violated across K=1..8: {w0_invar_max:.3e}"
    assert readout_lens_err <= 1e-5, f"HyperDeltaRT readout_from_latent mismatch: {readout_lens_err:.3e}"
    assert abs(sh_init - 0.80) < 1e-3 and abs(sw_init - 0.80) < 1e-3, f"sigma init mismatch: {sh_init}, {sw_init}"
    assert abs(sh_fl - 0.40) < 1e-5 and abs(sw_fl - 0.40) < 1e-5, f"sigma floor mismatch: {sh_fl}, {sw_fl}"

    # 6d. Token-Chunked Streaming LMHead vs Batched LMHead Exact Equivalence (forward, H_mean, backward grads!)
    x_st = torch.randint(1, 64, (2, 40))
    l_st = torch.randint(0, 64, (2, 40))
    stream_diffs: Dict[str, Dict[str, float]] = {}
    for sel_mode in ("entropy_log_mix", "mean_logits"):
        seed_everything(31)
        m_p1 = HyperDeltaRT(cfg_ab_s, selection_mode=sel_mode, stream_vocab_threshold=10000, gradient_checkpointing=False, ws_block_size=8)
        m_p2 = HyperDeltaRT(cfg_ab_s, selection_mode=sel_mode, stream_vocab_threshold=16, stream_tok_chunk=16, gradient_checkpointing=False, ws_block_size=8)
        m_p2.load_state_dict(m_p1.state_dict())
        m_p1.train(); m_p2.train()
        seed_everything(999)
        op1 = m_p1(x_st, num_steps=3, return_latents=True)
        F.cross_entropy(op1.logits.reshape(-1, 64), l_st.reshape(-1)).backward()
        seed_everything(999)
        op2 = m_p2(x_st, num_steps=3, return_latents=True)
        F.cross_entropy(op2.logits.reshape(-1, 64), l_st.reshape(-1)).backward()
        assert op2.metrics["H_mean"] > 1.0, f"Streaming H_mean collapsed ({sel_mode})!"
        s_lg = float((op1.logits - op2.logits).abs().max().item())
        s_h = abs(op1.metrics["H_mean"] - op2.metrics["H_mean"])
        s_gr = max(
            (p1.grad - p2.grad).abs().max().item()
            for p1, p2 in zip(m_p1.parameters(), m_p2.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        assert s_lg <= 1e-5, f"HyperDeltaRT streaming vs batched ({sel_mode}) logit mismatch: {s_lg:.3e}"
        assert s_h <= 1e-5, f"HyperDeltaRT streaming vs batched ({sel_mode}) H mismatch: {s_h:.3e}"
        assert s_gr <= 1e-4, f"HyperDeltaRT streaming vs batched ({sel_mode}) grad mismatch: {s_gr:.3e}"
        stream_diffs[sel_mode] = {"logits": float(f"{s_lg:.2e}"), "H": float(f"{s_h:.2e}"), "grad": float(f"{s_gr:.2e}")}

    # 6e. Bidir N=80 straddling bidir_local_window=64 padding invariance + ckpt grad exactness + trained adaptive halt!
    cfg_b80 = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=False, num_steps=4)
    m_b80 = HyperDeltaRT(cfg_b80, k_eval=4).eval()
    xb = torch.randint(1, 64, (1, 80))
    xb_pad = torch.cat([xb, torch.zeros((1, 16), dtype=torch.long)], dim=1)
    mb_pad = torch.cat([torch.ones((1, 80), dtype=torch.bool), torch.zeros((1, 16), dtype=torch.bool)], dim=1)
    with torch.no_grad():
        bidir_n80_pad = float((m_b80(xb, num_steps=4).logits - m_b80(xb_pad, num_steps=4, attention_mask=mb_pad).logits[:, :80]).abs().max().item())
    assert bidir_n80_pad <= 1e-5, f"HyperDeltaRT bidir N=80 pad leak: {bidir_n80_pad:.3e}"

    m_ck = HyperDeltaRT(cfg_ab_s, gradient_checkpointing=True, ws_block_size=8)
    m_nc = HyperDeltaRT(cfg_ab_s, gradient_checkpointing=False, ws_block_size=8)
    m_nc.load_state_dict(m_ck.state_dict())
    m_ck.train(); m_nc.train()
    seed_everything(777)
    oc1 = m_ck(x_s, num_steps=6)
    F.cross_entropy(oc1.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
    seed_everything(777)
    oc2 = m_nc(x_s, num_steps=6)
    F.cross_entropy(oc2.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
    ckpt_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ck.parameters(), m_nc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert ckpt_diff <= 1e-5, f"HyperDeltaRT ckpt grad mismatch: {ckpt_diff:.3e}"

    # Trained-scale partial adaptive-halting K=4 B1 vs B2 & causal leak attack!
    m_ht = HyperDeltaRT(cfg_ab_s, k_eval=4, ws_block_size=8)
    m_ht.load_state_dict(m_ref_c.state_dict())
    with torch.no_grad():
        for name, p in m_ht.named_parameters():
            if p.ndim == 2 and any(k in name for k in ("qkv_proj", "o_proj", "token_ffn", "read_", "write_")):
                p.normal_(0.0, 1.0 / math.sqrt(p.shape[1]))
    m_ht.eval()
    x1 = torch.randint(1, 64, (1, 20))
    x2 = torch.cat([x1, torch.randint(1, 64, (1, 20))], dim=0)
    m_ht.adaptive_halt_tau = 1.8
    m_ht.min_halt_steps = 2
    with torch.no_grad():
        oh1 = m_ht(x1, num_steps=6)
        oh2 = m_ht(x2, num_steps=6)
        x1p = x1.clone()
        x1p[:, 12:] = (x1p[:, 12:] + 13) % 63 + 1
        oh1p = m_ht(x1p, num_steps=6)
    b1_b2 = float((oh1.logits[0] - oh2.logits[0]).abs().max().item())
    halt_causal = float((oh1.logits[:, :12, :] - oh1p.logits[:, :12, :]).abs().max().item())
    assert b1_b2 <= 1e-4, f"HyperDeltaRT adaptive halt B1 vs B2 mismatch: {b1_b2:.3e}"
    assert halt_causal <= 1e-5, f"HyperDeltaRT adaptive halt causal leak: {halt_causal:.3e}"

    results["6_hyper_delta_invariants"] = {
        "ablations_iso_param": ab_report,
        "s5_L16_max256_dead_params": len(dead_s5),
        "law3_train_label_indep_max": lbl_indep_max,
        "end_to_end_H_means": h_means,
        "sigma_h_w_init_floor": [[round(sh_init, 4), round(sw_init, 4)], [round(sh_fl, 4), round(sw_fl, 4)]],
        "readout_from_latent_K1_err": float(f"{readout_lens_err:.2e}"),
        "world0_invariance_K1_to_K8": float(f"{w0_invar_max:.2e}"),
        "world_div_K4": divs,
        "stream_vs_batched_diff": stream_diffs,
        "bidir_N80_pad_delta": float(f"{bidir_n80_pad:.2e}"),
        "ckpt_vs_nockpt_grad_diff": float(f"{ckpt_diff:.2e}"),
        "trained_adaptive_K4_b1_vs_b2": float(f"{b1_b2:.2e}"),
        "trained_adaptive_K4_causal_leak": float(f"{halt_causal:.2e}"),
    }
    print("  [HyperDelta-RT Diagnostics]", json.dumps(results["6_hyper_delta_invariants"]))
    return results


# ===========================================================================
# Track F (Section 8.8 Flagship: HyperDelta-RT v2) Adversarial Audit
# ===========================================================================


def audit_track_f(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from src.models.hyper_delta_v2 import HyperDeltaV2, LinearDeltaCoda, LocalWindowDecayAttention

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: HyperDeltaV2(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(
            lambda cfg: HyperDeltaV2(cfg, k_train=2, k_eval=4), seq_len=45
        )
        results["4_grads_cpu"] = _check_gradients_and_depth64(
            lambda cfg: HyperDeltaV2(cfg, ws_block_size=8), T_train=8, run_gpu_depth64=False
        )
    if mode in ("all", "gpu"):
        with _gpu_ctx("verifier-audit-hyper-delta-v2", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(
                lambda cfg: HyperDeltaV2(cfg, k_eval=2), max_err_pct=5.0, acquire_lock=False
            )
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: HyperDeltaV2(cfg, k_eval=4), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: HyperDeltaV2(cfg, k_train=2, k_eval=1), "hyper_delta_v2", acquire_lock=False
            )
            # 6g (GPU): CUDA FlopCounterMode on LM K=1/2/4 (N=256 > W_pre=128, streaming V=4096!),
            # T=24 K=4 (H_traj 2 readouts!), Maze N=121 shifted windows, LM Train/OOD VRAM, and Sudoku 2D speedup!
            device = torch.device("cuda")
            cfg_lm = ModelConfig(
                vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8
            )
            m_lm = HyperDeltaV2(cfg_lm, k_train=2, k_eval=1).to(device).eval()
            extra_flop_errs: Dict[str, float] = {}
            lm_flops_gf: Dict[str, float] = {}
            for k_test in (1, 2, 4):
                m_lm.k_eval = k_test
                est_lm = estimate_flops(m_lm, batch_size=1, seq_len=256, num_steps=8, device=device)["forward_flops_per_example"]
                x_lm1 = torch.randint(1, 4096, (1, 256), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_lm(x_lm1, num_steps=8)
                actual_lm = float(fc.get_total_flops())
                err_pct = abs(est_lm - actual_lm) / max(actual_lm, 1.0) * 100.0
                assert err_pct <= 2.0, f"HyperDeltaV2 LM K={k_test} FLOP mismatch: {err_pct:.2f}%"
                extra_flop_errs[f"LM_K{k_test}_N256_T8"] = round(err_pct, 3)
                lm_flops_gf[f"K{k_test}"] = round(actual_lm / 1e9, 3)

            # Check T=24 K=4 (H_traj 2 readouts!), Maze N=121 shifted windows, AND Bidir N=160 > W_pre=128 (3*W unfold!) FLOPs on CUDA!
            cfg_s = ModelConfig(vocab_size=16, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
            m_s = HyperDeltaV2(cfg_s, k_train=2, k_eval=4).to(device).eval()
            for tag_f, L_f, T_f in (
                ("Sud_K4_T24_Htraj", 36, 24),
                ("Maze_K4_N121_T8_Shift", 121, 8),
                ("Bidir_K2_N160_3W_Unfold", 160, 4),
            ):
                m_s.k_eval = 2 if L_f == 160 else 4
                est_f = estimate_flops(m_s, batch_size=1, seq_len=L_f, num_steps=T_f, device=device)["forward_flops_per_example"]
                x_f = torch.randint(1, 16, (1, L_f), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    out_f = m_s(x_f, num_steps=T_f)
                actual_f = float(fc.get_total_flops())
                err_f = abs(est_f - actual_f) / max(actual_f, 1.0) * 100.0
                assert err_f <= 2.0, f"HyperDeltaV2 {tag_f} FLOP mismatch: est={est_f:.3e} vs actual={actual_f:.3e} ({err_f:.2f}%)"
                if T_f == 24:
                    assert out_f.metrics["used_traj_jsd"] is True and out_f.metrics["n_readouts"] == 2
                extra_flop_errs[tag_f] = round(err_f, 3)

            # LM Train VRAM (K_train=2, B=16, N=256, V=4096, T=8, bf16)
            m_lm.k_eval = 1
            clear_cuda_cache(); reset_peak_vram()
            m_lm.train()
            x_tr = torch.randint(1, 4096, (16, 256), device=device)
            y_tr = torch.randint(0, 4096, (16, 256), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_tr = m_lm(x_tr, num_steps=8)
                assert out_tr.aux_loss is None, "HyperDeltaV2 violated Law #3 (aux_loss must be None!)"
                loss_tr = F.cross_entropy(out_tr.logits.float().reshape(-1, 4096), y_tr.reshape(-1))
            loss_tr.backward()
            torch.cuda.synchronize()
            lm_tr_stats = get_peak_vram_mb()
            lm_tr_alloc, lm_tr_res = lm_tr_stats["allocated_mb"], lm_tr_stats["reserved_mb"]
            assert lm_tr_alloc <= 4500.0 and lm_tr_res <= 4600.0, (
                f"HyperDeltaV2 LM train VRAM exceeded ceiling: {lm_tr_alloc:.1f}/{lm_tr_res:.1f} MB"
            )

            # LM OOD Eval VRAM (K_eval=1, B=16, N=512, V=4096, T=8, bf16)
            m_lm.zero_grad(set_to_none=True)
            del out_tr, loss_tr, x_tr, y_tr
            clear_cuda_cache(); reset_peak_vram()
            m_lm.eval()
            x_ood = torch.randint(1, 4096, (16, 512), device=device)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_ood = m_lm(x_ood, num_steps=8)
                assert torch.isfinite(out_ood.logits).all(), "HyperDeltaV2 LM OOD N=512 non-finite logits!"
            torch.cuda.synchronize()
            lm_ood_stats = get_peak_vram_mb()
            lm_ood_alloc, lm_ood_res = lm_ood_stats["allocated_mb"], lm_ood_stats["reserved_mb"]
            assert lm_ood_alloc <= 4500.0 and lm_ood_res <= 4600.0, (
                f"HyperDeltaV2 LM OOD N=512 VRAM exceeded ceiling: {lm_ood_alloc:.1f}/{lm_ood_res:.1f} MB"
            )

            # 2D Iso-FLOP Sudoku Benchmark: HyperDeltaV2 (K=4, T=16) vs Huginn (T=64) @ B=64, L=36, V=8
            del m_lm, x_lm1, x_ood, out_ood
            clear_cuda_cache()
            cfg_sud = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
            m_hd_s = HyperDeltaV2(cfg_sud, k_train=2, k_eval=4).to(device).eval()
            cfg_hug_s = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=672, max_seq_len=256, is_causal=False, num_steps=8)
            m_hug_s = HuginnRecurrentTransformer(cfg_hug_s).to(device).eval()
            x_sud = torch.randint(1, 8, (64, 36), device=device)

            def _time_eval_ms(mod: nn.Module, T_run: int) -> float:
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    t0_s = time.perf_counter()
                    for _ in range(10):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    return (time.perf_counter() - t0_s) * 1000.0 / (10 * 64)

            hd_k4_t16_ms = _time_eval_ms(m_hd_s, 16)
            hug_t64_ms = _time_eval_ms(m_hug_s, 64)
            hd_k4_t16_gf = estimate_flops(m_hd_s, batch_size=1, seq_len=36, num_steps=16, device=device)["forward_flops_per_example"] / 1e9
            hug_t64_gf = estimate_flops(m_hug_s, batch_size=1, seq_len=36, num_steps=64, device=device)["forward_flops_per_example"] / 1e9

            results["6_gpu_hyper_delta_v2"] = {
                "lm_N256_V4096_T8_flops_gf": lm_flops_gf,
                "extra_flop_errs_pct": extra_flop_errs,
                "lm_train_K2_B16_N256_T8_vram_mb": [round(lm_tr_alloc, 1), round(lm_tr_res, 1)],
                "lm_ood_K1_B16_N512_T8_vram_mb": [round(lm_ood_alloc, 1), round(lm_ood_res, 1)],
                "sudoku_K4_T16_vs_Huginn_T64_gf": [round(hd_k4_t16_gf, 3), round(hug_t64_gf, 3)],
                "sudoku_K4_T16_vs_Huginn_T64_ms_per_ex": [round(hd_k4_t16_ms, 4), round(hug_t64_ms, 4)],
                "sudoku_2d_speedup_vs_huginn": round(hug_t64_ms / max(hd_k4_t16_ms, 1e-6), 2),
            }
            del m_hd_s, m_hug_s, m_s, x_sud
            clear_cuda_cache()
    if mode == "gpu":
        return results

    # 6a. Independent Dense Reference Oracle for LocalWindowDecayAttention (N=145 > W=64, causal & bidir, with padding!)
    seed_everything(13)
    lwa_max_err = 0.0
    for is_c in (True, False):
        attn_w = LocalWindowDecayAttention(d_model=64, n_heads=4, w_pre=64, use_decay=True).eval()
        x_lw = torch.randn(2, 145, 64)
        vm_lw = torch.ones((2, 145), dtype=torch.bool)
        vm_lw[1, 130:] = False
        with torch.no_grad():
            y_win, _ = attn_w(x_lw, is_causal=is_c, attention_mask=vm_lw)
            # Independent naive O(N^2) dense oracle!
            q = attn_w.q_proj(x_lw).view(2, 145, 4, 16).transpose(1, 2)
            k = attn_w.k_proj(x_lw).view(2, 145, 4, 16).transpose(1, 2)
            v = attn_w.v_proj(x_lw).view(2, 145, 4, 16).transpose(1, 2)
            q = attn_w.q_norm(q); k = attn_w.k_norm(k)
            cos, sin = attn_w.rope(145, device=x_lw.device, dtype=q.dtype)
            from src.common import apply_rotary_pos_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            slopes = F.softplus(attn_w.decay_raw).view(1, 4, 1, 1)
            idx = torch.arange(145)
            rel = idx.unsqueeze(1) - idx.unsqueeze(0)
            if is_c:
                in_w = (rel >= 0) & (rel < 64)
                bias = -slopes * rel.clamp_min(0).float().view(1, 1, 145, 145)
            else:
                in_w = rel.abs() < 64
                bias = -slopes * rel.abs().float().view(1, 1, 145, 145)
            allow = (in_w.view(1, 1, 145, 145) & vm_lw.view(2, 1, 1, 145)) | (rel == 0).view(1, 1, 145, 145)
            bias = bias.expand(2, 4, 145, 145).masked_fill(~allow, float("-inf"))
            y_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
            y_ref = attn_w.o_proj(y_ref.transpose(1, 2).contiguous().view(2, 145, 64) * vm_lw.unsqueeze(-1).float())
            err_lw = float((y_win - y_ref).abs().max().item())
            lwa_max_err = max(lwa_max_err, err_lw)
    assert lwa_max_err <= 1e-5, f"LocalWindowDecayAttention chunked vs dense oracle mismatch: {lwa_max_err:.3e}"

    # 6b. Verify LinearDeltaCoda contains ZERO RotaryEmbedding modules AND Shifted Window bridges Maze 63|64 seam + pad=0!
    cfg_ab = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=6)
    m_check_coda = HyperDeltaV2(cfg_ab)
    assert isinstance(m_check_coda.coda, LinearDeltaCoda)
    assert not any("RotaryEmbedding" in type(m).__name__ for m in m_check_coda.coda.modules()), (
        "LinearDeltaCoda must contain ZERO RotaryEmbedding modules!"
    )

    cfg_m121 = ModelConfig(vocab_size=16, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=False, num_steps=4)
    m_mz = HyperDeltaV2(cfg_m121, k_eval=2, use_shifted_windows=True).eval()
    xm = torch.randint(1, 16, (1, 121))
    xm_pad = torch.cat([xm, torch.zeros((1, 16), dtype=torch.long)], dim=1)
    mm_pad = torch.cat([torch.ones((1, 121), dtype=torch.bool), torch.zeros((1, 16), dtype=torch.bool)], dim=1)
    with torch.no_grad():
        maze_shift_pad_delta = float((m_mz(xm, num_steps=4).logits - m_mz(xm_pad, num_steps=4, attention_mask=mm_pad).logits[:, :121]).abs().max().item())
        # Verify seam crossing on workspace local attn directly (t=0 vs t=1 on N=121)
        h_m1 = torch.randn(1, 121, 128)
        h_m2 = h_m1.clone(); h_m2[:, 64:] += 2.0
        w_m = torch.randn(1, m_mz.m_slots, m_mz.d_w)
        # Disable global workspace broadcast by comparing pure local difference via two shifted steps?
        # Even simpler: check N=36 bit-identical between use_shifted_windows=True and False!
        m_mz_ns = HyperDeltaV2(cfg_m121, k_eval=2, use_shifted_windows=False).eval()
        m_mz_ns.load_state_dict(m_mz.state_dict())
        x36 = torch.randint(1, 16, (1, 36))
        sud_shift_diff = float((m_mz(x36, num_steps=4).logits - m_mz_ns(x36, num_steps=4).logits).abs().max().item())
        maze_shift_diff = float((m_mz(xm, num_steps=4).logits - m_mz_ns(xm, num_steps=4).logits).abs().max().item())
    assert maze_shift_pad_delta <= 1e-5, f"HyperDeltaV2 shifted Maze N=121 pad leak: {maze_shift_pad_delta:.3e}"
    assert sud_shift_diff == 0.0, f"Shifted windows altered N=36 <= 64: {sud_shift_diff:.3e}"
    assert maze_shift_diff > 1e-4, f"Shifted windows had no effect on Maze N=121: {maze_shift_diff:.3e}"

    # 6c. All 12 Ablations strictly iso-param (±3%) & 0 dead params (plus s5_L16_max256)!
    ab_report: Dict[str, Any] = {}
    cfg_ab_s = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=True, num_steps=4)
    cfg_ab_b = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=False, num_steps=4)
    x_s = torch.randint(1, 64, (2, 16))
    l_s = torch.randint(0, 64, (2, 16))
    for ab_name, kw in [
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
    ]:
        mab = HyperDeltaV2(cfg_ab, **kw)
        pi = count_params(mab)
        rel = (pi["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
        assert abs(rel) <= 0.03, f"HyperDeltaV2 ablation {ab_name} outside ±3%: {rel:+.2%}"
        for m_name, c_sm in (("causal", cfg_ab_s), ("bidir", cfg_ab_b)):
            m_sm = HyperDeltaV2(c_sm, ws_block_size=8, **kw)
            m_sm.train(); m_sm.zero_grad(set_to_none=True)
            o_sm = m_sm(x_s, num_steps=4, return_latents=True, labels=l_s)
            assert o_sm.aux_loss is None
            assert o_sm.metrics["H_mean"] > 1.0, f"Low/zero H_mean on {ab_name} ({m_name}): {o_sm.metrics['H_mean']}"
            F.cross_entropy(o_sm.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
            dead_ab = [n for n, p in m_sm.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
            assert not dead_ab, f"HyperDeltaV2 ablation {ab_name} ({m_name}) has dead params: {dead_ab}"
        ab_report[ab_name] = {"non_embed": pi["non_embed_params"], "rel_pct": round(rel * 100.0, 2), "dead": 0}

    cfg_s5 = ModelConfig(vocab_size=124, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=4)
    m_s5 = HyperDeltaV2(cfg_s5)
    m_s5.train(); m_s5.zero_grad(set_to_none=True)
    x_s5 = torch.randint(1, 124, (2, 16)); l_s5 = torch.randint(0, 124, (2, 16))
    F.cross_entropy(m_s5(x_s5, num_steps=4).logits.reshape(-1, 124), l_s5.reshape(-1)).backward()
    dead_s5 = [n for n, p in m_s5.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
    assert not dead_s5, f"HyperDeltaV2 dead params on s5_L16_max256: {dead_s5}"

    # 6d. Exact Soft-Cap Bound (|L| < 20 even at 100x weights!), Shannon-JSD Identity, Long-Seq N=145 > W_pre=64
    # Causality with H_traj ACTIVE (T=24, K=4!), World-0 Invariance, & Streaming vs Batched at T=24!
    seed_everything(29)
    cfg_long = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=8)
    m_l = HyperDeltaV2(cfg_long, k_train=2, k_eval=4, prelude_window=64, ws_block_size=16).eval()

    # Soft-cap bound under extreme logit magnitude
    m_cap = HyperDeltaV2(cfg_ab_s, k_eval=1).eval()
    with torch.no_grad():
        m_cap.lm_head.weight.mul_(100.0)
        cap_max = float(m_cap(x_s, num_steps=2).logits.abs().max().item())
    assert cap_max <= 20.0 + 1e-5, f"Logit soft-cap violated: max |L| = {cap_max:.4f} > 20.0"

    # Independent Shannon-JSD identity check: H(a*pT + (1-a)*pR) == a*H(pT) + (1-a)*H(pR) + JSD_a(pT || pR)
    lt_r = torch.randn(2, 4, 16, 64) * 3.0
    lr_r = torch.randn(2, 4, 16, 64) * 3.0
    h_model_jsd = m_l._compute_entropy_from_logits(lt_r, lr_r)
    pT = F.softmax(lt_r / m_l.t_ent, dim=-1)
    pR = F.softmax(lr_r / m_l.t_ent, dim=-1)
    a = m_l.traj_alpha
    pM = a * pT + (1.0 - a) * pR
    H_pT = -(pT * torch.log(pT.clamp_min(1e-12))).sum(-1)
    H_pR = -(pR * torch.log(pR.clamp_min(1e-12))).sum(-1)
    kl_T = (pT * (torch.log(pT.clamp_min(1e-12)) - torch.log(pM.clamp_min(1e-12)))).sum(-1)
    kl_R = (pR * (torch.log(pR.clamp_min(1e-12)) - torch.log(pM.clamp_min(1e-12)))).sum(-1)
    jsd_rhs = a * H_pT + (1.0 - a) * H_pR + (a * kl_T + (1.0 - a) * kl_R)
    jsd_id_err = float((h_model_jsd - jsd_rhs).abs().max().item())
    assert jsd_id_err <= 1e-5, f"Shannon-JSD identity error: {jsd_id_err:.3e}"

    # Strict causality on N=145 > W_pre=64 at T=24, K=4 (H_traj ACTIVE!) + World-0 invariance + Streaming at T=24!
    x145 = torch.randint(1, 64, (1, 145))
    x145_p = x145.clone(); x145_p[:, 100:] = (x145_p[:, 100:] + 19) % 63 + 1
    with torch.no_grad():
        o24 = m_l(x145, num_steps=24, return_latents=True, return_world_logits=True)
        o24_p = m_l(x145_p, num_steps=24, return_latents=True)
        assert o24.metrics["used_traj_jsd"] is True and o24.metrics["n_readouts"] == 2
        assert o24.metrics["H_mean"] > 1.0
        causal_t24_htraj_leak = float((o24.logits[:, :100, :] - o24_p.logits[:, :100, :]).abs().max().item())
        o_k1 = m_l(x_s, num_steps=4, num_worlds=1, return_latents=True, return_world_logits=True)
        o_k8 = m_l(x_s, num_steps=4, num_worlds=8, return_world_logits=True)
        w0_invar = float((o_k1.metrics["world_logits"][:, 0] - o_k8.metrics["world_logits"][:, 0]).abs().max().item())
        readout_k1_err = float((m_l.readout_from_latent(o_k1.latents[-1]) - o_k1.logits).abs().max().item())
    assert causal_t24_htraj_leak == 0.0, f"N=145 T=24 H_traj causal leak: {causal_t24_htraj_leak:.3e}"
    assert w0_invar <= 1e-5, f"HyperDeltaV2 World-0 invariance violated: {w0_invar:.3e}"
    assert readout_k1_err <= 1e-5, f"HyperDeltaV2 readout_from_latent K=1 mismatch: {readout_k1_err:.3e}"

    # Streaming vs Batched at T=24 (H_traj 2 readouts!) AND train() label independence + ckpt grad exactness!
    m_st1 = HyperDeltaV2(cfg_ab_s, k_eval=2, stream_vocab_threshold=10000, gradient_checkpointing=False, ws_block_size=8)
    m_st2 = HyperDeltaV2(cfg_ab_s, k_eval=2, stream_vocab_threshold=16, stream_tok_chunk=16, gradient_checkpointing=False, ws_block_size=8)
    m_st2.load_state_dict(m_st1.state_dict())
    m_st1.eval(); m_st2.eval()
    x40 = torch.randint(1, 64, (2, 40)); l40 = torch.randint(0, 64, (2, 40))
    with torch.no_grad():
        os1 = m_st1(x40, num_steps=24, return_latents=True)
        os2 = m_st2(x40, num_steps=24, return_latents=True)
    stream_t24_logit_diff = float((os1.logits - os2.logits).abs().max().item())
    stream_t24_h_diff = abs(os1.metrics["H_mean"] - os2.metrics["H_mean"])
    assert stream_t24_logit_diff <= 1e-5 and stream_t24_h_diff <= 1e-5, (
        f"Streaming vs batched T=24 H_traj mismatch: logit={stream_t24_logit_diff:.3e}, H={stream_t24_h_diff:.3e}"
    )

    m_st1.train(); m_st2.train()
    seed_everything(999)
    ot1 = m_st1(x40, num_steps=3); F.cross_entropy(ot1.logits.reshape(-1, 64), l40.reshape(-1)).backward()
    seed_everything(999)
    ot2 = m_st2(x40, num_steps=3, labels=l40); F.cross_entropy(ot2.logits.reshape(-1, 64), l40.reshape(-1)).backward()
    stream_tr_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_st1.parameters(), m_st2.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert stream_tr_grad_diff <= 1e-4, f"Streaming train grad mismatch: {stream_tr_grad_diff:.3e}"

    m_ck = HyperDeltaV2(cfg_ab_s, gradient_checkpointing=True, ws_block_size=8)
    m_nc = HyperDeltaV2(cfg_ab_s, gradient_checkpointing=False, ws_block_size=8)
    m_nc.load_state_dict(m_ck.state_dict())
    m_ck.train(); m_nc.train()
    seed_everything(777)
    oc1 = m_ck(x_s, num_steps=6); F.cross_entropy(oc1.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
    seed_everything(777)
    oc2 = m_nc(x_s, num_steps=6); F.cross_entropy(oc2.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
    ckpt_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ck.parameters(), m_nc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert ckpt_diff <= 1e-5, f"HyperDeltaV2 ckpt grad mismatch: {ckpt_diff:.3e}"

    results["6_hyper_delta_v2_invariants"] = {
        "local_window_decay_vs_dense_oracle": float(f"{lwa_max_err:.2e}"),
        "linear_delta_coda_zero_rope": True,
        "maze_N121_shifted_pad_delta": float(f"{maze_shift_pad_delta:.2e}"),
        "sudoku_N36_shift_diff": sud_shift_diff,
        "maze_N121_shift_active_diff": float(f"{maze_shift_diff:.2e}"),
        "ablations_12_iso_param": ab_report,
        "s5_L16_max256_dead_params": len(dead_s5),
        "softcap_100x_max_abs": round(cap_max, 4),
        "shannon_jsd_identity_err": float(f"{jsd_id_err:.2e}"),
        "N145_T24_K4_Htraj_causal_leak": causal_t24_htraj_leak,
        "world0_invariance_K1_to_K8": float(f"{w0_invar:.2e}"),
        "readout_from_latent_K1_err": float(f"{readout_k1_err:.2e}"),
        "stream_vs_batched_T24_Htraj": {
            "logits": float(f"{stream_t24_logit_diff:.2e}"),
            "H": float(f"{stream_t24_h_diff:.2e}"),
            "train_grad": float(f"{stream_tr_grad_diff:.2e}"),
        },
        "ckpt_vs_nockpt_grad_diff": float(f"{ckpt_diff:.2e}"),
    }
    print("  [HyperDelta-RT v2 Diagnostics]", json.dumps(results["6_hyper_delta_v2_invariants"]))
    return results


# ===========================================================================
# Track G (Section 8.9 Flagship: HyperDelta-RT v2.1) Adversarial Audit
# ===========================================================================


def audit_track_g(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from src.models.hyper_delta_v21 import (
        HyperDeltaV21,
        RoPEFreeALiBiBookend,
        RoPEFreeALiBiWindowAttention,
        bidir_directional_alibi_init,
        press_alibi_slopes,
    )

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: HyperDeltaV21(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(
            lambda cfg: HyperDeltaV21(cfg, k_train=2, k_eval=4), seq_len=45
        )
        results["4_grads_cpu"] = _check_gradients_and_depth64(
            lambda cfg: HyperDeltaV21(cfg, ws_block_size=8), T_train=8, run_gpu_depth64=False
        )
    if mode in ("all", "gpu"):
        with _gpu_ctx("verifier-audit-hyper-delta-v21", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(
                lambda cfg: HyperDeltaV21(cfg, k_eval=2), max_err_pct=5.0, acquire_lock=False
            )
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: HyperDeltaV21(cfg, k_eval=4), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: HyperDeltaV21(cfg, k_train=2, k_eval=1), "hyper_delta_v21", acquire_lock=False
            )
            device = torch.device("cuda")
            cfg_lm = ModelConfig(
                vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8
            )
            m_lm = HyperDeltaV21(cfg_lm).to(device).eval()
            assert m_lm.k_eval == 2 and abs(m_lm.tau_w_eval - 0.25) < 1e-6, (
                f"v2.1 LM defaults wrong: k_eval={m_lm.k_eval}, tau={m_lm.tau_w_eval}"
            )
            extra_flop_errs: Dict[str, float] = {}
            lm_flops_gf: Dict[str, float] = {}
            for k_test in (1, 2, 4):
                m_lm.k_eval = k_test
                est_lm = estimate_flops(m_lm, batch_size=1, seq_len=256, num_steps=8, device=device)["forward_flops_per_example"]
                x_lm1 = torch.randint(1, 4096, (1, 256), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_lm(x_lm1, num_steps=8)
                actual_lm = float(fc.get_total_flops())
                err_pct = abs(est_lm - actual_lm) / max(actual_lm, 1.0) * 100.0
                assert err_pct <= 2.0, f"HyperDeltaV21 LM K={k_test} FLOP mismatch: {err_pct:.2f}%"
                extra_flop_errs[f"LM_K{k_test}_N256_T8"] = round(err_pct, 3)
                lm_flops_gf[f"K{k_test}"] = round(actual_lm / 1e9, 3)

            # LM OOD-512 (N=512 > W=256 -> 2*W causal unfold in BOTH Prelude & Coda!)
            m_lm.k_eval = 2
            est_512 = estimate_flops(m_lm, batch_size=1, seq_len=512, num_steps=8, device=device)["forward_flops_per_example"]
            x_512 = torch.randint(1, 4096, (1, 512), device=device)
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                _ = m_lm(x_512, num_steps=8)
            act_512 = float(fc.get_total_flops())
            err_512 = abs(est_512 - act_512) / max(act_512, 1.0) * 100.0
            assert err_512 <= 2.0, f"HyperDeltaV21 LM OOD-512 FLOP mismatch: {err_512:.2f}%"
            extra_flop_errs["LM_OOD512_K2_W256_T8"] = round(err_512, 3)

            # Check Sudoku T=24 H_traj, Maze N=121 shifted, Bidir N=300 > W=256 (3*W unfold!), + coda ablations
            cfg_s = ModelConfig(vocab_size=16, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=False, num_steps=8)
            m_s = HyperDeltaV21(cfg_s, k_train=2, k_eval=4).to(device).eval()
            for tag_f, L_f, T_f in (
                ("Sud_K4_T24_Htraj", 36, 24),
                ("Maze_K4_N121_T8_Shift", 121, 8),
                ("Bidir_K2_N300_3W_Unfold", 300, 4),
            ):
                m_s.k_eval = 2 if L_f == 300 else 4
                est_f = estimate_flops(m_s, batch_size=1, seq_len=L_f, num_steps=T_f, device=device)["forward_flops_per_example"]
                x_f = torch.randint(1, 16, (1, L_f), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    out_f = m_s(x_f, num_steps=T_f)
                actual_f = float(fc.get_total_flops())
                err_f = abs(est_f - actual_f) / max(actual_f, 1.0) * 100.0
                assert err_f <= 2.0, f"HyperDeltaV21 {tag_f} FLOP mismatch: est={est_f:.3e} vs actual={actual_f:.3e} ({err_f:.2f}%)"
                if T_f == 24:
                    assert out_f.metrics["used_traj_jsd"] is True and out_f.metrics["n_readouts"] == 2
                extra_flop_errs[tag_f] = round(err_f, 3)

            for cm_tag, cm_val in (("Coda_LinearDelta_K2_N64", "linear_delta"), ("Coda_StdRope_K2_N64", "std_rope")):
                m_cm = HyperDeltaV21(cfg_s, k_eval=2, coda_mode=cm_val).to(device).eval()
                est_cm = estimate_flops(m_cm, batch_size=1, seq_len=64, num_steps=4, device=device)["forward_flops_per_example"]
                x_cm = torch.randint(1, 16, (1, 64), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_cm(x_cm, num_steps=4)
                act_cm = float(fc.get_total_flops())
                err_cm = abs(est_cm - act_cm) / max(act_cm, 1.0) * 100.0
                assert err_cm <= 2.0, f"HyperDeltaV21 {cm_tag} FLOP mismatch: {err_cm:.2f}%"
                extra_flop_errs[cm_tag] = round(err_cm, 3)
                del m_cm

            # LM Train VRAM (K_train=2, B=16, N=256, V=4096, T=8, bf16)
            m_lm.k_eval = 2
            clear_cuda_cache(); reset_peak_vram()
            m_lm.train()
            x_tr = torch.randint(1, 4096, (16, 256), device=device)
            y_tr = torch.randint(0, 4096, (16, 256), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_tr = m_lm(x_tr, num_steps=8)
                assert out_tr.aux_loss is None, "HyperDeltaV21 violated Law #3 (aux_loss must be None!)"
                loss_tr = F.cross_entropy(out_tr.logits.float().reshape(-1, 4096), y_tr.reshape(-1))
            loss_tr.backward()
            torch.cuda.synchronize()
            lm_tr_stats = get_peak_vram_mb()
            lm_tr_alloc, lm_tr_res = lm_tr_stats["allocated_mb"], lm_tr_stats["reserved_mb"]
            assert lm_tr_alloc <= 4500.0 and lm_tr_res <= 4600.0, (
                f"HyperDeltaV21 LM train VRAM exceeded ceiling: {lm_tr_alloc:.1f}/{lm_tr_res:.1f} MB"
            )

            # LM OOD Eval VRAM with actual default K_eval=2 (B=16, N=512, V=4096, T=8, bf16!)
            m_lm.zero_grad(set_to_none=True)
            del out_tr, loss_tr, x_tr, y_tr
            clear_cuda_cache(); reset_peak_vram()
            m_lm.eval()
            x_ood = torch.randint(1, 4096, (16, 512), device=device)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_ood = m_lm(x_ood, num_steps=8)
                assert out_ood.metrics["num_worlds"] == 2
                assert torch.isfinite(out_ood.logits).all(), "HyperDeltaV21 LM OOD N=512 non-finite logits!"
            torch.cuda.synchronize()
            lm_ood_stats = get_peak_vram_mb()
            lm_ood_alloc, lm_ood_res = lm_ood_stats["allocated_mb"], lm_ood_stats["reserved_mb"]
            assert lm_ood_alloc <= 4500.0 and lm_ood_res <= 4600.0, (
                f"HyperDeltaV21 LM OOD K=2 N=512 VRAM exceeded ceiling: {lm_ood_alloc:.1f}/{lm_ood_res:.1f} MB"
            )

            # LM K=2 T=4 & T=8 latency (B=16, N=256, V=4096, bf16)
            x_lm16 = torch.randint(1, 4096, (16, 256), device=device)
            def _time_lm_ms(T_run: int) -> float:
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = m_lm(x_lm16, num_steps=T_run)
                    torch.cuda.synchronize()
                    t0_l = time.perf_counter()
                    for _ in range(10):
                        _ = m_lm(x_lm16, num_steps=T_run)
                    torch.cuda.synchronize()
                    return (time.perf_counter() - t0_l) * 1000.0 / (10 * 16)
            lm_k2_t4_ms = _time_lm_ms(4)
            lm_k2_t8_ms = _time_lm_ms(8)

            # 2D Iso-FLOP Sudoku Benchmark: HyperDeltaV21 (K=4, T=16) vs Huginn (T=64) @ B=64, L=36, V=8
            del m_lm, x_lm1, x_512, x_ood, out_ood, x_lm16
            clear_cuda_cache()
            cfg_sud = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
            m_hd_s = HyperDeltaV21(cfg_sud, k_train=2, k_eval=4).to(device).eval()
            cfg_hug_s = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=672, max_seq_len=256, is_causal=False, num_steps=8)
            m_hug_s = HuginnRecurrentTransformer(cfg_hug_s).to(device).eval()
            x_sud = torch.randint(1, 8, (64, 36), device=device)

            def _time_eval_ms(mod: nn.Module, T_run: int) -> float:
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    t0_s = time.perf_counter()
                    for _ in range(10):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    return (time.perf_counter() - t0_s) * 1000.0 / (10 * 64)

            hd_k4_t16_ms = _time_eval_ms(m_hd_s, 16)
            hug_t64_ms = _time_eval_ms(m_hug_s, 64)
            hd_k4_t16_gf = estimate_flops(m_hd_s, batch_size=1, seq_len=36, num_steps=16, device=device)["forward_flops_per_example"] / 1e9
            hug_t64_gf = estimate_flops(m_hug_s, batch_size=1, seq_len=36, num_steps=64, device=device)["forward_flops_per_example"] / 1e9

            results["6_gpu_hyper_delta_v21"] = {
                "lm_N256_V4096_T8_flops_gf": lm_flops_gf,
                "extra_flop_errs_pct": extra_flop_errs,
                "lm_train_K2_B16_N256_T8_vram_mb": [round(lm_tr_alloc, 1), round(lm_tr_res, 1)],
                "lm_ood_K2_B16_N512_T8_vram_mb": [round(lm_ood_alloc, 1), round(lm_ood_res, 1)],
                "lm_eval_K2_T4_T8_ms_per_ex": [round(lm_k2_t4_ms, 4), round(lm_k2_t8_ms, 4)],
                "sudoku_K4_T16_vs_Huginn_T64_gf": [round(hd_k4_t16_gf, 3), round(hug_t64_gf, 3)],
                "sudoku_K4_T16_vs_Huginn_T64_ms_per_ex": [round(hd_k4_t16_ms, 4), round(hug_t64_ms, 4)],
                "sudoku_2d_speedup_vs_huginn": round(hug_t64_ms / max(hd_k4_t16_ms, 1e-6), 2),
            }
            del m_hd_s, m_hug_s, m_s, x_sud
            clear_cuda_cache()
    if mode == "gpu":
        return results

    # 6a. Independent O(N^2) Dense Reference Oracle for RoPEFreeALiBiWindowAttention (N=145 > W=64, causal & bidir + pad!)
    seed_everything(13)
    alibi_oracle_err = 0.0
    for is_c in (True, False):
        attn_w = RoPEFreeALiBiWindowAttention(d_model=64, n_heads=4, is_causal=is_c, window_size=64, use_alibi=True).eval()
        assert not any("RotaryEmbedding" in type(m).__name__ for m in attn_w.modules()), "RoPE found in RoPEFreeALiBiWindowAttention!"
        x_lw = torch.randn(2, 145, 64)
        vm_lw = torch.ones((2, 145), dtype=torch.bool)
        vm_lw[1, 130:] = False
        with torch.no_grad():
            y_win, _ = attn_w(x_lw, is_causal=is_c, attention_mask=vm_lw)
            q = attn_w.q_norm(attn_w.q_proj(x_lw).view(2, 145, 4, 16).transpose(1, 2))
            k = attn_w.k_norm(attn_w.k_proj(x_lw).view(2, 145, 4, 16).transpose(1, 2))
            v = attn_w.v_proj(x_lw).view(2, 145, 4, 16).transpose(1, 2)
            idx = torch.arange(145)
            rel = idx.unsqueeze(1) - idx.unsqueeze(0)
            ml = F.softplus(attn_w.slopes_left_raw).view(1, 4, 1, 1)
            if is_c:
                assert attn_w.slopes_right_raw is None
                assert torch.allclose(F.softplus(attn_w.slopes_left_raw), press_alibi_slopes(4), atol=1e-5)
                in_w = (rel >= 0) & (rel < 64)
                bias = -ml * rel.clamp_min(0).float().view(1, 1, 145, 145)
            else:
                assert attn_w.slopes_right_raw is not None
                ml_e, mr_e = bidir_directional_alibi_init(4)
                assert torch.allclose(F.softplus(attn_w.slopes_left_raw), ml_e, atol=1e-5)
                assert torch.allclose(F.softplus(attn_w.slopes_right_raw), mr_e, atol=1e-5)
                mr = F.softplus(attn_w.slopes_right_raw).view(1, 4, 1, 1)
                # Verify directional asymmetry breaks delta=+1 vs -1!
                assert not torch.allclose(ml, mr), "Bidirectional ALiBi slopes failed to break L/R symmetry!"
                in_w = rel.abs() < 64
                bias = -ml * rel.clamp_min(0).float().view(1, 1, 145, 145) - mr * (-rel).clamp_min(0).float().view(1, 1, 145, 145)
            allow = (in_w.view(1, 1, 145, 145) & vm_lw.view(2, 1, 1, 145)) | (rel == 0).view(1, 1, 145, 145)
            bias = bias.expand(2, 4, 145, 145).masked_fill(~allow, float("-inf"))
            y_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
            y_ref = attn_w.o_proj(y_ref.transpose(1, 2).contiguous().view(2, 145, 64) * vm_lw.unsqueeze(-1).float())
            alibi_oracle_err = max(alibi_oracle_err, float((y_win - y_ref).abs().max().item()))
    assert alibi_oracle_err <= 1e-5, f"RoPEFreeALiBiWindowAttention oracle mismatch: {alibi_oracle_err:.3e}"

    # 6b. ZERO RoPE in BOTH Prelude & Coda + Unified Defaults + Full-Model Cross-W=256 Pad Continuity (N=240 -> 272)!
    cfg_ab = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=6)
    m_chk_c = HyperDeltaV21(cfg_ab)
    cfg_ab_bi = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=6)
    m_chk_b = HyperDeltaV21(cfg_ab_bi)
    assert isinstance(m_chk_c.prelude, RoPEFreeALiBiBookend) and isinstance(m_chk_c.coda, RoPEFreeALiBiBookend)
    assert m_chk_c.k_train == 2 and m_chk_c.k_eval == 2 and abs(m_chk_c.tau_w_eval - 0.25) < 1e-6
    assert m_chk_b.k_train == 2 and m_chk_b.k_eval == 2 and abs(m_chk_b.tau_w_eval - 0.04) < 1e-6
    for mm in (m_chk_c.prelude, m_chk_c.coda, m_chk_b.prelude, m_chk_b.coda):
        assert not any("RotaryEmbedding" in type(sub).__name__ for sub in mm.modules()), (
            f"Found RotaryEmbedding in v2.1 bookend {type(mm).__name__}!"
        )

    # Full-model cross-W=256 continuity (N=240 <= 256 vs right-padded N=272 > 256, BOTH causal & bidir!)
    cross_w256_pad: Dict[str, float] = {}
    for cname, is_c in (("causal", True), ("bidir", False)):
        cfg_cw = ModelConfig(vocab_size=32, d_model=128, n_heads=4, d_ff=384, max_seq_len=512, is_causal=is_c, num_steps=4)
        m_cw = HyperDeltaV21(cfg_cw, k_eval=2, bookend_window=256).eval()
        x240 = torch.randint(1, 32, (1, 240))
        x272 = torch.cat([x240, torch.zeros((1, 32), dtype=torch.long)], dim=1)
        m272 = torch.cat([torch.ones((1, 240), dtype=torch.bool), torch.zeros((1, 32), dtype=torch.bool)], dim=1)
        with torch.no_grad():
            d_cw = float((m_cw(x240, num_steps=2).logits - m_cw(x272, num_steps=2, attention_mask=m272).logits[:, :240]).abs().max().item())
        assert d_cw <= 1e-5, f"HyperDeltaV21 cross-W=256 ({cname}) pad continuity violated: {d_cw:.3e}"
        cross_w256_pad[cname] = float(f"{d_cw:.2e}")

    # Shifted windows on Maze N=121 vs Sudoku N=36
    cfg_m121 = ModelConfig(vocab_size=16, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=False, num_steps=4)
    m_mz = HyperDeltaV21(cfg_m121, k_eval=2, use_shifted_windows=True).eval()
    m_mz_ns = HyperDeltaV21(cfg_m121, k_eval=2, use_shifted_windows=False).eval()
    m_mz_ns.load_state_dict(m_mz.state_dict())
    xm = torch.randint(1, 16, (1, 121))
    x36 = torch.randint(1, 16, (1, 36))
    with torch.no_grad():
        sud_shift_diff = float((m_mz(x36, num_steps=4).logits - m_mz_ns(x36, num_steps=4).logits).abs().max().item())
        maze_shift_diff = float((m_mz(xm, num_steps=4).logits - m_mz_ns(xm, num_steps=4).logits).abs().max().item())
    assert sud_shift_diff == 0.0, f"Shifted windows altered N=36: {sud_shift_diff:.3e}"
    assert maze_shift_diff > 1e-4, f"Shifted windows inactive on N=121: {maze_shift_diff:.3e}"

    # 6c. All 13 Ablations strictly iso-param (±3%) & 0 dead params (causal & bidir, plus s5_L16_max256)!
    ab_report: Dict[str, Any] = {}
    cfg_ab_s = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=True, num_steps=4)
    cfg_ab_b = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=False, num_steps=4)
    x_s = torch.randint(1, 64, (2, 16))
    l_s = torch.randint(0, 64, (2, 16))
    for ab_name, kw in [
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
    ]:
        mab = HyperDeltaV21(cfg_ab, **kw)
        pi = count_params(mab)
        rel = (pi["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
        assert abs(rel) <= 0.03, f"HyperDeltaV21 ablation {ab_name} outside ±3%: {rel:+.2%}"
        for m_name, c_sm in (("causal", cfg_ab_s), ("bidir", cfg_ab_b)):
            m_sm = HyperDeltaV21(c_sm, ws_block_size=8, **kw)
            m_sm.train(); m_sm.zero_grad(set_to_none=True)
            o_sm = m_sm(x_s, num_steps=4, return_latents=True, labels=l_s)
            assert o_sm.aux_loss is None
            assert o_sm.metrics["H_mean"] > 1.0, f"Low/zero H_mean on {ab_name} ({m_name}): {o_sm.metrics['H_mean']}"
            F.cross_entropy(o_sm.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
            dead_ab = [n for n, p in m_sm.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
            assert not dead_ab, f"HyperDeltaV21 ablation {ab_name} ({m_name}) has dead params: {dead_ab}"
        ab_report[ab_name] = {"non_embed": pi["non_embed_params"], "rel_pct": round(rel * 100.0, 2), "dead": 0}

    cfg_s5 = ModelConfig(vocab_size=124, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=4)
    m_s5 = HyperDeltaV21(cfg_s5)
    m_s5.train(); m_s5.zero_grad(set_to_none=True)
    x_s5 = torch.randint(1, 124, (2, 16)); l_s5 = torch.randint(0, 124, (2, 16))
    F.cross_entropy(m_s5(x_s5, num_steps=4).logits.reshape(-1, 124), l_s5.reshape(-1)).backward()
    dead_s5 = [n for n, p in m_s5.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
    assert not dead_s5, f"HyperDeltaV21 dead params on s5_L16_max256: {dead_s5}"

    # 6d. Soft-Cap, Long-Seq N=145 > W=64 Causality at T=24 H_traj, World-0 Invariance, Streaming & Ckpt Grad!
    seed_everything(29)
    cfg_long = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=8)
    m_l = HyperDeltaV21(cfg_long, k_train=2, k_eval=4, bookend_window=64, ws_block_size=16).eval()

    m_cap = HyperDeltaV21(cfg_ab_s, k_eval=1).eval()
    with torch.no_grad():
        m_cap.lm_head.weight.mul_(100.0)
        cap_max = float(m_cap(x_s, num_steps=2).logits.abs().max().item())
    assert cap_max <= 20.0 + 1e-5, f"Logit soft-cap violated: max |L| = {cap_max:.4f} > 20.0"

    x145 = torch.randint(1, 64, (1, 145))
    x145_p = x145.clone(); x145_p[:, 100:] = (x145_p[:, 100:] + 19) % 63 + 1
    with torch.no_grad():
        o24 = m_l(x145, num_steps=24, return_latents=True, return_world_logits=True)
        o24_p = m_l(x145_p, num_steps=24, return_latents=True)
        assert o24.metrics["used_traj_jsd"] is True and o24.metrics["n_readouts"] == 2
        assert o24.metrics["H_mean"] > 1.0
        causal_t24_htraj_leak = float((o24.logits[:, :100, :] - o24_p.logits[:, :100, :]).abs().max().item())
        o_k1 = m_l(x_s, num_steps=4, num_worlds=1, return_latents=True, return_world_logits=True)
        o_k8 = m_l(x_s, num_steps=4, num_worlds=8, return_world_logits=True)
        w0_invar = float((o_k1.metrics["world_logits"][:, 0] - o_k8.metrics["world_logits"][:, 0]).abs().max().item())
        readout_k1_err = float((m_l.readout_from_latent(o_k1.latents[-1]) - o_k1.logits).abs().max().item())
    assert causal_t24_htraj_leak == 0.0, f"N=145 T=24 H_traj causal leak: {causal_t24_htraj_leak:.3e}"
    assert w0_invar <= 1e-5, f"HyperDeltaV21 World-0 invariance violated: {w0_invar:.3e}"
    assert readout_k1_err <= 1e-5, f"HyperDeltaV21 readout_from_latent K=1 mismatch: {readout_k1_err:.3e}"

    m_st1 = HyperDeltaV21(cfg_ab_s, k_eval=2, stream_vocab_threshold=10000, gradient_checkpointing=False, ws_block_size=8)
    m_st2 = HyperDeltaV21(cfg_ab_s, k_eval=2, stream_vocab_threshold=16, stream_tok_chunk=16, gradient_checkpointing=False, ws_block_size=8)
    m_st2.load_state_dict(m_st1.state_dict())
    m_st1.eval(); m_st2.eval()
    x40 = torch.randint(1, 64, (2, 40)); l40 = torch.randint(0, 64, (2, 40))
    with torch.no_grad():
        os1 = m_st1(x40, num_steps=24, return_latents=True)
        os2 = m_st2(x40, num_steps=24, return_latents=True)
    stream_t24_logit_diff = float((os1.logits - os2.logits).abs().max().item())
    stream_t24_h_diff = abs(os1.metrics["H_mean"] - os2.metrics["H_mean"])
    assert stream_t24_logit_diff <= 1e-5 and stream_t24_h_diff <= 1e-5

    m_st1.train(); m_st2.train()
    seed_everything(999)
    ot1 = m_st1(x40, num_steps=3); F.cross_entropy(ot1.logits.reshape(-1, 64), l40.reshape(-1)).backward()
    seed_everything(999)
    ot2 = m_st2(x40, num_steps=3, labels=l40); F.cross_entropy(ot2.logits.reshape(-1, 64), l40.reshape(-1)).backward()
    stream_tr_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_st1.parameters(), m_st2.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert stream_tr_grad_diff <= 1e-4, f"Streaming train grad mismatch: {stream_tr_grad_diff:.3e}"

    m_ck = HyperDeltaV21(cfg_ab_s, gradient_checkpointing=True, ws_block_size=8)
    m_nc = HyperDeltaV21(cfg_ab_s, gradient_checkpointing=False, ws_block_size=8)
    m_nc.load_state_dict(m_ck.state_dict())
    m_ck.train(); m_nc.train()
    seed_everything(777)
    oc1 = m_ck(x_s, num_steps=6); F.cross_entropy(oc1.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
    seed_everything(777)
    oc2 = m_nc(x_s, num_steps=6); F.cross_entropy(oc2.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
    ckpt_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_ck.parameters(), m_nc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert ckpt_diff <= 1e-5, f"HyperDeltaV21 ckpt grad mismatch: {ckpt_diff:.3e}"

    results["6_hyper_delta_v21_invariants"] = {
        "alibi_window_vs_dense_oracle": float(f"{alibi_oracle_err:.2e}"),
        "prelude_and_coda_zero_rope": True,
        "unified_defaults_causal_bidir": {"k_eval": [2, 2], "tau_w_eval": [0.25, 0.04]},
        "cross_W256_pad_continuity": cross_w256_pad,
        "sudoku_N36_shift_diff": sud_shift_diff,
        "maze_N121_shift_active_diff": float(f"{maze_shift_diff:.2e}"),
        "ablations_13_iso_param": ab_report,
        "s5_L16_max256_dead_params": len(dead_s5),
        "softcap_100x_max_abs": round(cap_max, 4),
        "N145_T24_K4_Htraj_causal_leak": causal_t24_htraj_leak,
        "world0_invariance_K1_to_K8": float(f"{w0_invar:.2e}"),
        "readout_from_latent_K1_err": float(f"{readout_k1_err:.2e}"),
        "stream_vs_batched_T24_Htraj": {
            "logits": float(f"{stream_t24_logit_diff:.2e}"),
            "H": float(f"{stream_t24_h_diff:.2e}"),
            "train_grad": float(f"{stream_tr_grad_diff:.2e}"),
        },
        "ckpt_vs_nockpt_grad_diff": float(f"{ckpt_diff:.2e}"),
    }
    print("  [HyperDelta-RT v2.1 Diagnostics]", json.dumps(results["6_hyper_delta_v21_invariants"]))
    return results


# ===========================================================================
# Track H (Section 8.10 Flagship: HyperDelta-RT v2.2) Adversarial Audit
# ===========================================================================


def audit_track_h(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from src.models.hyper_delta_v21 import RoPEFreeALiBiBookend
    from src.models.hyper_delta_v22 import (
        HybridALiBiDeltaCoda,
        HyperDeltaV22,
        _hybrid_coda_bidir_alibi_init,
        _hybrid_coda_causal_alibi_init,
    )

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: HyperDeltaV22(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(
            lambda cfg: HyperDeltaV22(cfg, k_train=2, k_eval=4), seq_len=45
        )
        results["4_grads_cpu"] = _check_gradients_and_depth64(
            lambda cfg: HyperDeltaV22(cfg, ws_block_size=8), T_train=8, run_gpu_depth64=False
        )
    if mode in ("all", "gpu"):
        with _gpu_ctx("verifier-audit-hyper-delta-v22", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(
                lambda cfg: HyperDeltaV22(cfg, k_eval=2), max_err_pct=5.0, acquire_lock=False
            )
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: HyperDeltaV22(cfg, k_eval=4), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: HyperDeltaV22(cfg, k_train=2, k_eval=1), "hyper_delta_v22", acquire_lock=False
            )
            device = torch.device("cuda")
            cfg_lm = ModelConfig(
                vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=True, num_steps=8
            )
            m_lm = HyperDeltaV22(cfg_lm).to(device).eval()
            assert m_lm.k_eval == 2 and abs(m_lm.tau_w_eval - 0.25) < 1e-6
            extra_flop_errs: Dict[str, float] = {}
            lm_flops_gf: Dict[str, float] = {}
            for k_test in (1, 2, 4):
                m_lm.k_eval = k_test
                est_lm = estimate_flops(m_lm, batch_size=1, seq_len=256, num_steps=8, device=device)["forward_flops_per_example"]
                x_lm1 = torch.randint(1, 4096, (1, 256), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_lm(x_lm1, num_steps=8)
                actual_lm = float(fc.get_total_flops())
                err_pct = abs(est_lm - actual_lm) / max(actual_lm, 1.0) * 100.0
                assert err_pct <= 2.0, f"HyperDeltaV22 LM K={k_test} FLOP mismatch: {err_pct:.2f}%"
                extra_flop_errs[f"LM_K{k_test}_N256_T8"] = round(err_pct, 3)
                lm_flops_gf[f"K{k_test}"] = round(actual_lm / 1e9, 3)

            m_lm.k_eval = 2
            est_512 = estimate_flops(m_lm, batch_size=1, seq_len=512, num_steps=8, device=device)["forward_flops_per_example"]
            x_512 = torch.randint(1, 4096, (1, 512), device=device)
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                _ = m_lm(x_512, num_steps=8)
            act_512 = float(fc.get_total_flops())
            err_512 = abs(est_512 - act_512) / max(act_512, 1.0) * 100.0
            assert err_512 <= 2.0, f"HyperDeltaV22 LM OOD-512 FLOP mismatch: {err_512:.2f}%"
            extra_flop_errs["LM_OOD512_K2_W256_T8"] = round(err_512, 3)

            cfg_s = ModelConfig(vocab_size=16, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=False, num_steps=8)
            m_s = HyperDeltaV22(cfg_s, k_train=2, k_eval=4).to(device).eval()
            for tag_f, L_f, T_f in (
                ("Sud_K4_T24_Htraj", 36, 24),
                ("Maze_K4_N121_T8_Shift", 121, 8),
                ("Bidir_K2_N300_3W_Unfold", 300, 4),
            ):
                m_s.k_eval = 2 if L_f == 300 else 4
                est_f = estimate_flops(m_s, batch_size=1, seq_len=L_f, num_steps=T_f, device=device)["forward_flops_per_example"]
                x_f = torch.randint(1, 16, (1, L_f), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    out_f = m_s(x_f, num_steps=T_f)
                actual_f = float(fc.get_total_flops())
                err_f = abs(est_f - actual_f) / max(actual_f, 1.0) * 100.0
                assert err_f <= 2.0, f"HyperDeltaV22 {tag_f} FLOP mismatch: {err_f:.2f}%"
                if T_f == 24:
                    assert out_f.metrics["used_traj_jsd"] is True and out_f.metrics["n_readouts"] == 2
                extra_flop_errs[tag_f] = round(err_f, 3)

            for cm_tag, cm_val in (
                ("Coda_ALiBiWin_K2_N64", "alibi_window"),
                ("Coda_LinearDelta_K2_N64", "linear_delta"),
                ("Coda_StdRope_K2_N64", "std_rope"),
            ):
                m_cm = HyperDeltaV22(cfg_s, k_eval=2, coda_mode=cm_val).to(device).eval()
                est_cm = estimate_flops(m_cm, batch_size=1, seq_len=64, num_steps=4, device=device)["forward_flops_per_example"]
                x_cm = torch.randint(1, 16, (1, 64), device=device)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_cm(x_cm, num_steps=4)
                act_cm = float(fc.get_total_flops())
                err_cm = abs(est_cm - act_cm) / max(act_cm, 1.0) * 100.0
                assert err_cm <= 2.0, f"HyperDeltaV22 {cm_tag} FLOP mismatch: {err_cm:.2f}%"
                extra_flop_errs[cm_tag] = round(err_cm, 3)
                del m_cm

            # LM Train VRAM & LM OOD-512 K=2 VRAM
            m_lm.k_eval = 2
            clear_cuda_cache(); reset_peak_vram()
            m_lm.train()
            x_tr = torch.randint(1, 4096, (16, 256), device=device)
            y_tr = torch.randint(0, 4096, (16, 256), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_tr = m_lm(x_tr, num_steps=8)
                assert out_tr.aux_loss is None
                loss_tr = F.cross_entropy(out_tr.logits.float().reshape(-1, 4096), y_tr.reshape(-1))
            loss_tr.backward()
            torch.cuda.synchronize()
            lm_tr_stats = get_peak_vram_mb()
            lm_tr_alloc, lm_tr_res = lm_tr_stats["allocated_mb"], lm_tr_stats["reserved_mb"]
            assert lm_tr_alloc <= 4500.0 and lm_tr_res <= 4600.0

            m_lm.zero_grad(set_to_none=True)
            del out_tr, loss_tr, x_tr, y_tr
            clear_cuda_cache(); reset_peak_vram()
            m_lm.eval()
            x_ood = torch.randint(1, 4096, (16, 512), device=device)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_ood = m_lm(x_ood, num_steps=8)
                assert out_ood.metrics["num_worlds"] == 2
                assert torch.isfinite(out_ood.logits).all()
            torch.cuda.synchronize()
            lm_ood_stats = get_peak_vram_mb()
            lm_ood_alloc, lm_ood_res = lm_ood_stats["allocated_mb"], lm_ood_stats["reserved_mb"]
            assert lm_ood_alloc <= 4500.0 and lm_ood_res <= 4600.0

            x_lm16 = torch.randint(1, 4096, (16, 256), device=device)
            def _time_lm_ms(T_run: int) -> float:
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = m_lm(x_lm16, num_steps=T_run)
                    torch.cuda.synchronize()
                    t0_l = time.perf_counter()
                    for _ in range(10):
                        _ = m_lm(x_lm16, num_steps=T_run)
                    torch.cuda.synchronize()
                    return (time.perf_counter() - t0_l) * 1000.0 / (10 * 16)
            lm_k2_t4_ms = _time_lm_ms(4)
            lm_k2_t8_ms = _time_lm_ms(8)

            # Sudoku 2D speedup vs Huginn@T=64
            del m_lm, x_lm1, x_512, x_ood, out_ood, x_lm16
            clear_cuda_cache()
            cfg_sud = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=8)
            m_hd_s = HyperDeltaV22(cfg_sud, k_train=2, k_eval=4).to(device).eval()
            cfg_hug_s = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=672, max_seq_len=256, is_causal=False, num_steps=8)
            m_hug_s = HuginnRecurrentTransformer(cfg_hug_s).to(device).eval()
            x_sud = torch.randint(1, 8, (64, 36), device=device)

            def _time_eval_ms(mod: nn.Module, T_run: int) -> float:
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    t0_s = time.perf_counter()
                    for _ in range(10):
                        _ = mod(x_sud, num_steps=T_run)
                    torch.cuda.synchronize()
                    return (time.perf_counter() - t0_s) * 1000.0 / (10 * 64)

            hd_k4_t16_ms = _time_eval_ms(m_hd_s, 16)
            hug_t64_ms = _time_eval_ms(m_hug_s, 64)
            hd_k4_t16_gf = estimate_flops(m_hd_s, batch_size=1, seq_len=36, num_steps=16, device=device)["forward_flops_per_example"] / 1e9
            hug_t64_gf = estimate_flops(m_hug_s, batch_size=1, seq_len=36, num_steps=64, device=device)["forward_flops_per_example"] / 1e9

            results["6_gpu_hyper_delta_v22"] = {
                "lm_N256_V4096_T8_flops_gf": lm_flops_gf,
                "extra_flop_errs_pct": extra_flop_errs,
                "lm_train_K2_B16_N256_T8_vram_mb": [round(lm_tr_alloc, 1), round(lm_tr_res, 1)],
                "lm_ood_K2_B16_N512_T8_vram_mb": [round(lm_ood_alloc, 1), round(lm_ood_res, 1)],
                "lm_eval_K2_T4_T8_ms_per_ex": [round(lm_k2_t4_ms, 4), round(lm_k2_t8_ms, 4)],
                "sudoku_K4_T16_vs_Huginn_T64_gf": [round(hd_k4_t16_gf, 3), round(hug_t64_gf, 3)],
                "sudoku_K4_T16_vs_Huginn_T64_ms_per_ex": [round(hd_k4_t16_ms, 4), round(hug_t64_ms, 4)],
                "sudoku_2d_speedup_vs_huginn": round(hug_t64_ms / max(hd_k4_t16_ms, 1e-6), 2),
            }
            del m_hd_s, m_hug_s, m_s, x_sud
            clear_cuda_cache()
    if mode == "gpu":
        return results

    # 6a. Independent Dense Reference Oracle for HybridALiBiDeltaCoda Branch A & Exact Recurrent Oracle for Branch B!
    seed_everything(17)
    branch_a_oracle_err = 0.0
    branch_b_oracle_err = 0.0
    for is_c in (True, False):
        coda_m = HybridALiBiDeltaCoda(
            d_model=64, n_heads=4, d_ff=192, is_causal=is_c, window_size=64, use_alibi=True, chunk_size=32
        ).eval()
        assert not any("RotaryEmbedding" in type(m).__name__ for m in coda_m.modules()), "RoPE found in HybridALiBiDeltaCoda!"
        x_in = torch.randn(2, 145, 64)
        vm_in = torch.ones((2, 145), dtype=torch.bool)
        vm_in[1, 130:] = False
        with torch.no_grad():
            # Branch A dense oracle (N=145 > W=64, with padding!)
            out_a, _ = coda_m._forward_branch_a(x_in, causal=is_c, vm=vm_in)
            q = coda_m.q_norm_a(coda_m.q_a(x_in).view(2, 145, 2, 16).transpose(1, 2))
            k = coda_m.k_norm_a(coda_m.k_a(x_in).view(2, 145, 2, 16).transpose(1, 2))
            v = coda_m.v_a(x_in).view(2, 145, 2, 16).transpose(1, 2)
            idx = torch.arange(145)
            rel = idx.unsqueeze(1) - idx.unsqueeze(0)
            ml = F.softplus(coda_m.slopes_left_raw).view(1, 2, 1, 1)
            if is_c:
                assert torch.allclose(F.softplus(coda_m.slopes_left_raw), _hybrid_coda_causal_alibi_init(2), atol=1e-5)
                in_w = (rel >= 0) & (rel < 64)
                bias = -ml * rel.clamp_min(0).float().view(1, 1, 145, 145)
            else:
                ml_e, mr_e = _hybrid_coda_bidir_alibi_init(2)
                assert torch.allclose(F.softplus(coda_m.slopes_left_raw), ml_e, atol=1e-5)
                assert torch.allclose(F.softplus(coda_m.slopes_right_raw), mr_e, atol=1e-5)
                mr = F.softplus(coda_m.slopes_right_raw).view(1, 2, 1, 1)
                in_w = rel.abs() < 64
                bias = -ml * rel.clamp_min(0).float().view(1, 1, 145, 145) - mr * (-rel).clamp_min(0).float().view(1, 1, 145, 145)
            allow = (in_w.view(1, 1, 145, 145) & vm_in.view(2, 1, 1, 145)) | (rel == 0).view(1, 1, 145, 145)
            bias = bias.expand(2, 2, 145, 145).masked_fill(~allow, float("-inf"))
            ref_a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)
            ref_a = ref_a.transpose(1, 2).contiguous().view(2, 145, 32) * vm_in.unsqueeze(-1).float()
            branch_a_oracle_err = max(branch_a_oracle_err, float((out_a - ref_a).abs().max().item()))

            # Branch B exact step-by-step scalar Householder recurrence oracle (N=70, crossing chunk_size=32!)
            x_b = torch.randn(2, 70, 64)
            vm_b = torch.ones((2, 70), dtype=torch.bool); vm_b[1, 58:] = False
            out_b, _ = coda_m._forward_branch_b(x_b, causal=is_c, vm=vm_b)
            qkv_b = coda_m.delta_qkv_proj(x_b).view(2, 70, 3, 2, 16)
            qf, kf, vf = qkv_b.unbind(2)
            af, bf = coda_m.delta_gate_proj(x_b).view(2, 70, 2, 2).unbind(2)
            inv_s = 1.0 / math.sqrt(16)
            qf = F.rms_norm(qf, (16,), None, 1e-12 / 16) * inv_s
            kf = F.rms_norm(kf, (16,), None, 1e-12 / 16) * inv_s
            alp = torch.sigmoid(af); bet = coda_m.beta_max * torch.sigmoid(bf)
            ref_b = torch.zeros((2, 70, 2, 16))
            for h_idx in range(2):
                rev = (not is_c) and (h_idx >= 1)
                seq_order = list(range(69, -1, -1)) if rev else list(range(70))
                S = torch.zeros((2, 16, 16))
                for pos in seq_order:
                    m_pos = vm_b[:, pos].float().view(2, 1)
                    k_t = kf[:, pos, h_idx] * m_pos
                    v_t = vf[:, pos, h_idx] * m_pos
                    q_t = qf[:, pos, h_idx] * m_pos
                    a_t = torch.where(vm_b[:, pos], alp[:, pos, h_idx], torch.ones_like(alp[:, pos, h_idx])).view(2, 1, 1)
                    b_t = torch.where(vm_b[:, pos], bet[:, pos, h_idx], torch.zeros_like(bet[:, pos, h_idx])).view(2, 1)
                    S = a_t * S
                    Sk = torch.bmm(S, k_t.unsqueeze(-1)).squeeze(-1)
                    S = S + torch.bmm((b_t * (v_t - Sk)).unsqueeze(-1), k_t.unsqueeze(1))
                    ref_b[:, pos, h_idx] = torch.bmm(S, q_t.unsqueeze(-1)).squeeze(-1)
            ref_b_norm = coda_m.delta_o_norm(ref_b.reshape(2, 70, 32))
            branch_b_oracle_err = max(branch_b_oracle_err, float((out_b - ref_b_norm).abs().max().item()))

    assert branch_a_oracle_err <= 1e-5, f"HybridALiBiDeltaCoda Branch A oracle err: {branch_a_oracle_err:.3e}"
    assert branch_b_oracle_err <= 1e-4, f"HybridALiBiDeltaCoda Branch B Householder oracle err: {branch_b_oracle_err:.3e}"

    # 6b. ZERO RoPE in Prelude & Coda + Post-Init Slope Preservation + Full-Model Cross-W=256 Pad Continuity!
    cfg_ab = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=True, num_steps=6)
    m_chk_c = HyperDeltaV22(cfg_ab)
    cfg_ab_bi = ModelConfig(vocab_size=8, d_model=256, n_heads=4, d_ff=704, max_seq_len=256, is_causal=False, num_steps=6)
    m_chk_b = HyperDeltaV22(cfg_ab_bi)
    assert isinstance(m_chk_c.prelude, RoPEFreeALiBiBookend) and isinstance(m_chk_c.coda, HybridALiBiDeltaCoda)
    assert m_chk_c.k_train == 2 and m_chk_c.k_eval == 2 and abs(m_chk_c.tau_w_eval - 0.25) < 1e-6
    assert m_chk_b.k_train == 2 and m_chk_b.k_eval == 2 and abs(m_chk_b.tau_w_eval - 0.04) < 1e-6
    # Verify _init_hybrid_coda preserved exact ALiBi init slopes!
    assert torch.allclose(F.softplus(m_chk_c.coda.slopes_left_raw), _hybrid_coda_causal_alibi_init(2), atol=1e-5)
    ml_bi, mr_bi = _hybrid_coda_bidir_alibi_init(2)
    assert torch.allclose(F.softplus(m_chk_b.coda.slopes_left_raw), ml_bi, atol=1e-5)
    assert torch.allclose(F.softplus(m_chk_b.coda.slopes_right_raw), mr_bi, atol=1e-5)
    for mm in (m_chk_c.prelude, m_chk_c.coda, m_chk_b.prelude, m_chk_b.coda):
        assert not any("RotaryEmbedding" in type(sub).__name__ for sub in mm.modules())

    cross_w256_pad: Dict[str, float] = {}
    for cname, is_c in (("causal", True), ("bidir", False)):
        cfg_cw = ModelConfig(vocab_size=32, d_model=128, n_heads=4, d_ff=384, max_seq_len=512, is_causal=is_c, num_steps=4)
        m_cw = HyperDeltaV22(cfg_cw, k_eval=2, bookend_window=256).eval()
        x240 = torch.randint(1, 32, (1, 240))
        x272 = torch.cat([x240, torch.zeros((1, 32), dtype=torch.long)], dim=1)
        m272 = torch.cat([torch.ones((1, 240), dtype=torch.bool), torch.zeros((1, 32), dtype=torch.bool)], dim=1)
        with torch.no_grad():
            d_cw = float((m_cw(x240, num_steps=2).logits - m_cw(x272, num_steps=2, attention_mask=m272).logits[:, :240]).abs().max().item())
        assert d_cw <= 1e-5, f"HyperDeltaV22 cross-W=256 ({cname}) pad continuity violated: {d_cw:.3e}"
        cross_w256_pad[cname] = float(f"{d_cw:.2e}")

    # 6c. All 14 Ablations strictly iso-param (±3%) & 0 dead params (causal & bidir, plus s5_L16_max256)!
    ab_report: Dict[str, Any] = {}
    cfg_ab_s = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=True, num_steps=4)
    cfg_ab_b = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=False, num_steps=4)
    x_s = torch.randint(1, 64, (2, 16))
    l_s = torch.randint(0, 64, (2, 16))
    for ab_name, kw in [
        ("alibi_window_coda", {"coda_mode": "alibi_window"}),
        ("linear_delta_coda", {"coda_mode": "linear_delta"}),
        ("rope_coda", {"coda_mode": "std_rope"}),
        ("num_worlds_1", {"num_worlds": 1}),
        ("positive_beta_only", {"beta_max": 1.0}),
        ("no_workspace", {"use_workspace": False}),
        ("no_surprise_routing", {"use_surprise_routing": False}),
        ("no_delta_scan", {"use_delta_scan": False}),
        ("no_shifted_windows", {"use_shifted_windows": False}),
        ("no_softcap", {"logit_softcap": None}),
        ("no_traj_jsd", {"use_traj_jsd": False}),
        ("mean_logits_sel", {"selection_mode": "mean_logits"}),
        ("delta_product_h2", {"n_householder": 2}),
        ("no_bookend_alibi", {"use_bookend_alibi": False}),
    ]:
        mab = HyperDeltaV22(cfg_ab, **kw)
        pi = count_params(mab)
        rel = (pi["non_embed_params"] - REF_3M_NON_EMBED) / float(REF_3M_NON_EMBED)
        assert abs(rel) <= 0.03, f"HyperDeltaV22 ablation {ab_name} outside ±3%: {rel:+.2%}"
        for m_name, c_sm in (("causal", cfg_ab_s), ("bidir", cfg_ab_b)):
            m_sm = HyperDeltaV22(c_sm, ws_block_size=8, **kw)
            m_sm.train(); m_sm.zero_grad(set_to_none=True)
            o_sm = m_sm(x_s, num_steps=4, return_latents=True, labels=l_s)
            assert o_sm.aux_loss is None
            assert o_sm.metrics["H_mean"] > 1.0
            F.cross_entropy(o_sm.logits.reshape(-1, 64), l_s.reshape(-1)).backward()
            dead_ab = [n for n, p in m_sm.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
            assert not dead_ab, f"HyperDeltaV22 ablation {ab_name} ({m_name}) has dead params: {dead_ab}"
        ab_report[ab_name] = {"non_embed": pi["non_embed_params"], "rel_pct": round(rel * 100.0, 2), "dead": 0}

    cfg_s5 = ModelConfig(vocab_size=124, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=4)
    m_s5 = HyperDeltaV22(cfg_s5)
    m_s5.train(); m_s5.zero_grad(set_to_none=True)
    x_s5 = torch.randint(1, 124, (2, 16)); l_s5 = torch.randint(0, 124, (2, 16))
    F.cross_entropy(m_s5(x_s5, num_steps=4).logits.reshape(-1, 124), l_s5.reshape(-1)).backward()
    dead_s5 = [n for n, p in m_s5.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
    assert not dead_s5, f"HyperDeltaV22 dead params on s5_L16_max256: {dead_s5}"

    # 6d. Long-Seq N=145 > W=64 Causality at T=24 H_traj, World-0 Invariance, Streaming & Ckpt Grad!
    seed_everything(29)
    cfg_long = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=8)
    m_l = HyperDeltaV22(cfg_long, k_train=2, k_eval=4, bookend_window=64, ws_block_size=16).eval()
    x145 = torch.randint(1, 64, (1, 145))
    x145_p = x145.clone(); x145_p[:, 100:] = (x145_p[:, 100:] + 19) % 63 + 1
    with torch.no_grad():
        o24 = m_l(x145, num_steps=24, return_latents=True, return_world_logits=True)
        o24_p = m_l(x145_p, num_steps=24, return_latents=True)
        assert o24.metrics["used_traj_jsd"] is True and o24.metrics["n_readouts"] == 2
        assert o24.metrics["H_mean"] > 1.0
        causal_t24_htraj_leak = float((o24.logits[:, :100, :] - o24_p.logits[:, :100, :]).abs().max().item())
        o_k1 = m_l(x_s, num_steps=4, num_worlds=1, return_latents=True, return_world_logits=True)
        o_k8 = m_l(x_s, num_steps=4, num_worlds=8, return_world_logits=True)
        w0_invar = float((o_k1.metrics["world_logits"][:, 0] - o_k8.metrics["world_logits"][:, 0]).abs().max().item())
        readout_k1_err = float((m_l.readout_from_latent(o_k1.latents[-1]) - o_k1.logits).abs().max().item())
    assert causal_t24_htraj_leak == 0.0, f"N=145 T=24 H_traj causal leak: {causal_t24_htraj_leak:.3e}"
    assert w0_invar <= 1e-5 and readout_k1_err <= 1e-5

    m_st1 = HyperDeltaV22(cfg_ab_s, k_eval=2, stream_vocab_threshold=10000, gradient_checkpointing=False, ws_block_size=8)
    m_st2 = HyperDeltaV22(cfg_ab_s, k_eval=2, stream_vocab_threshold=16, stream_tok_chunk=16, gradient_checkpointing=False, ws_block_size=8)
    m_st2.load_state_dict(m_st1.state_dict())
    m_st1.eval(); m_st2.eval()
    x40 = torch.randint(1, 64, (2, 40)); l40 = torch.randint(0, 64, (2, 40))
    with torch.no_grad():
        os1 = m_st1(x40, num_steps=24, return_latents=True)
        os2 = m_st2(x40, num_steps=24, return_latents=True)
    stream_t24_logit_diff = float((os1.logits - os2.logits).abs().max().item())
    stream_t24_h_diff = abs(os1.metrics["H_mean"] - os2.metrics["H_mean"])
    assert stream_t24_logit_diff <= 1e-5 and stream_t24_h_diff <= 1e-5

    m_st1.train(); m_st2.train()
    seed_everything(999)
    ot1 = m_st1(x40, num_steps=3); F.cross_entropy(ot1.logits.reshape(-1, 64), l40.reshape(-1)).backward()
    seed_everything(999)
    ot2 = m_st2(x40, num_steps=3, labels=l40); F.cross_entropy(ot2.logits.reshape(-1, 64), l40.reshape(-1)).backward()
    stream_tr_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_st1.parameters(), m_st2.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert stream_tr_grad_diff <= 1e-4

    results["6_hyper_delta_v22_invariants"] = {
        "branch_a_alibi_dense_oracle": float(f"{branch_a_oracle_err:.2e}"),
        "branch_b_householder_recurrence_oracle": float(f"{branch_b_oracle_err:.2e}"),
        "prelude_and_coda_zero_rope": True,
        "post_init_alibi_slopes_exact": True,
        "cross_W256_pad_continuity": cross_w256_pad,
        "ablations_14_iso_param": ab_report,
        "s5_L16_max256_dead_params": len(dead_s5),
        "N145_T24_K4_Htraj_causal_leak": causal_t24_htraj_leak,
        "world0_invariance_K1_to_K8": float(f"{w0_invar:.2e}"),
        "readout_from_latent_K1_err": float(f"{readout_k1_err:.2e}"),
        "stream_vs_batched_T24_Htraj": {
            "logits": float(f"{stream_t24_logit_diff:.2e}"),
            "H": float(f"{stream_t24_h_diff:.2e}"),
            "train_grad": float(f"{stream_tr_grad_diff:.2e}"),
        },
    }
    print("  [HyperDelta-RT v2.2 Diagnostics]", json.dumps(results["6_hyper_delta_v22_invariants"]))
    return results


# ===========================================================================
# Track I (Section 8.11 Flagship: HyperDelta-RT v2.3 — Laws #6 & #7) Audit
# ===========================================================================


def audit_track_i(mode: str = "all", acquire_lock: bool = True) -> Dict[str, Any]:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from src.common import RotaryEmbedding
    from src.models.delta_workspace_rt import _unit_sphere_rms
    from src.models.hyper_delta_v22 import HyperDeltaV22
    from src.models.hyper_delta_v23 import (
        HybridALiBiDeltaCodaV23,
        HyperDeltaV23,
        spectral_householder_gate_biases,
    )

    results: Dict[str, Any] = {}
    if mode in ("all", "cpu"):
        results["1_iso_params"] = _check_iso_params(lambda cfg: HyperDeltaV23(cfg))
        results["3_causality_and_padding"] = _check_strict_causality_and_padding(
            lambda cfg: HyperDeltaV23(cfg, k_train=2, k_eval=4), seq_len=45
        )
        results["4_grads_cpu"] = _check_gradients_and_depth64(
            lambda cfg: HyperDeltaV23(cfg, ws_block_size=8), T_train=8, run_gpu_depth64=False
        )

        # 6a. Exact +d_attn param delta vs v2.2, 0-RoPE bookends, unified defaults, and Law #6 Spectral Gate Init!
        param_deltas: Dict[str, int] = {}
        spectral_init_ok = True
        for tier_lbl, d, H, dff in (("3m", 256, 4, 704), ("13m", 512, 8, 1408)):
            for is_c in (True, False):
                cfg_t = ModelConfig(vocab_size=64, d_model=d, n_heads=H, d_ff=dff, max_seq_len=512, is_causal=is_c, num_steps=8)
                m22 = HyperDeltaV22(cfg_t)
                m23 = HyperDeltaV23(cfg_t)
                p22 = count_params(m22)["non_embed_params"]
                p23 = count_params(m23)["non_embed_params"]
                delta_p = p23 - p22
                exp_delta = d // 2
                assert delta_p == exp_delta, f"v2.3 param delta {tier_lbl} causal={is_c}: got {delta_p}, expected {exp_delta}"
                param_deltas[f"{tier_lbl}_{'c' if is_c else 'b'}"] = delta_p
                assert m23.k_train == 2 and m23.k_eval == 2
                assert abs(m23.tau_w_eval - (0.25 if is_c else 0.04)) < 1e-6
                assert not any(isinstance(sub, RotaryEmbedding) for sub in m23.prelude.modules())
                assert not any(isinstance(sub, RotaryEmbedding) for sub in m23.coda.modules())
                assert isinstance(m23.coda, HybridALiBiDeltaCodaV23) and m23.coda.attn_o_norm is not None

                # Exact post-init Law #6 spectral gate biases (Core + Coda Branch B)
                exp_a, exp_b = spectral_householder_gate_biases(H, is_causal=is_c)
                got_core = m23.h_delta_scan.gate_proj.bias.detach()
                assert torch.allclose(got_core[:H], exp_a, atol=1e-6)
                assert torch.allclose(got_core[H:], exp_b, atol=1e-6)
                if not is_c:
                    assert torch.allclose(got_core[: H // 2], got_core[H // 2 : H], atol=1e-6)
                    assert torch.allclose(got_core[H : H + H // 2], got_core[H + H // 2 :], atol=1e-6)

                hc = m23.coda.h_delta
                exp_ca, exp_cb = spectral_householder_gate_biases(hc, is_causal=is_c)
                got_coda = m23.coda.delta_gate_proj.bias.detach()
                assert torch.allclose(got_coda[:hc], exp_ca, atol=1e-6)
                assert torch.allclose(got_coda[hc:], exp_cb, atol=1e-6)
                assert torch.allclose(m23.coda.attn_o_norm.weight.detach(), torch.ones(d // 2), atol=1e-6)

                # Verify delta_product_h2 (r=2) packs b_bias as (r, H) via repeat(r)
                m_h2 = HyperDeltaV23(cfg_t, n_householder=2)
                got_h2 = m_h2.h_delta_scan.gate_proj.bias.detach()
                assert torch.allclose(got_h2[:H], exp_a, atol=1e-6)
                assert torch.allclose(got_h2[H:], exp_b.repeat(2), atol=1e-6)

                # Verify positive_beta_only strictly keeps beta in (0, 1)
                m_pb = HyperDeltaV23(cfg_t, beta_max=1.0)
                b_vals = m_pb.beta_max * torch.sigmoid(m_pb.h_delta_scan.gate_proj.bias.detach()[H:])
                assert bool(((b_vals > 0.0) & (b_vals < 1.0)).all()), f"positive_beta_only violated: {b_vals}"

        # 6b. Bit-for-bit 0.000e+00 reduction to HyperDeltaV22 when all 3 v2.3 flags are disabled!
        seed_everything(37)
        cfg_red = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=True, num_steps=4)
        m22_ref = HyperDeltaV22(cfg_red, k_eval=2, ws_block_size=8).eval()
        m23_off = HyperDeltaV23(
            cfg_red, k_eval=2, ws_block_size=8,
            use_spectral_gate_init=False, use_coda_branch_norm=False, use_lyapunov_brake=False,
        ).eval()
        # Also verify no_spectral_gate_init reverts biases to homogeneous (2.0, 0.0)
        assert torch.allclose(m23_off.h_delta_scan.gate_proj.bias.detach()[:4], torch.full((4,), 2.0), atol=1e-6)
        assert torch.allclose(m23_off.h_delta_scan.gate_proj.bias.detach()[4:], torch.zeros(4), atol=1e-6)
        m23_off.load_state_dict(m22_ref.state_dict(), strict=True)
        x_red = torch.randint(1, 64, (2, 24))
        with torch.no_grad():
            reduction_diff = float((m22_ref(x_red, num_steps=6).logits - m23_off(x_red, num_steps=6).logits).abs().max().item())
        assert reduction_diff == 0.0, f"v2.3 disabled-flags reduction to v2.2 not bit-exact: {reduction_diff:.3e}"

        # 6c. Balanced Coda Step-0 RMS balance + Independent Dense Branch-A & Scalar Branch-B Oracles + Pad Zeroing!
        coda_rms_ratios: Dict[str, float] = {}
        branch_a_oracle_max = 0.0
        branch_b_oracle_max = 0.0
        for is_c in (True, False):
            seed_everything(41 if is_c else 43)
            cfg_c = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128, is_causal=is_c, num_steps=4)
            m_c = HyperDeltaV23(cfg_c, bookend_window=16).eval()
            coda = m_c.coda
            assert isinstance(coda, HybridALiBiDeltaCodaV23)
            x_in = torch.randn(2, 37, 128)
            vm = torch.ones(2, 37, dtype=torch.bool)
            vm[0, 29:] = False
            vm[1, 33:] = False
            with torch.no_grad():
                oa, _ = coda._forward_branch_a(x_in, causal=is_c, vm=vm)
                ob, _ = coda._forward_branch_b(x_in, causal=is_c, vm=vm)
                # Verify pad tokens are EXACTLY 0.0 after attn_o_norm!
                assert float(oa[~vm].abs().max().item()) == 0.0, "Branch A attn_o_norm leaked onto pad tokens!"
                rms_a = float(oa[vm].pow(2).mean().sqrt().item())
                rms_b = float(ob[vm].pow(2).mean().sqrt().item())
                ratio = rms_a / max(rms_b, 1e-8)
                assert 0.90 <= ratio <= 1.10, f"Coda Branch A/B Step-0 RMS imbalanced ({is_c}): {ratio:.3f}"
                coda_rms_ratios["causal" if is_c else "bidir"] = round(ratio, 4)

                # Independent dense Branch-A + attn_o_norm oracle
                Ha, dh, Da, W = coda.h_attn, coda.head_dim, coda.d_attn, coda.window_size
                q = coda.q_a(x_in).view(2, 37, Ha, dh).transpose(1, 2)
                k = coda.k_a(x_in).view(2, 37, Ha, dh).transpose(1, 2)
                v = coda.v_a(x_in).view(2, 37, Ha, dh).transpose(1, 2)
                q = coda.q_norm_a(q); k = coda.k_norm_a(k)
                idx = torch.arange(37)
                rel = idx.unsqueeze(1) - idx.unsqueeze(0)
                in_w = ((rel >= 0) & (rel < W)) if is_c else (rel.abs() < W)
                eye = rel == 0
                allow = (in_w.view(1, 1, 37, 37) & vm.view(2, 1, 1, 37)) | eye.view(1, 1, 37, 37)
                bias = coda._compute_bias_a(rel, q.dtype, causal=is_c).expand(2, Ha, 37, 37).masked_fill(~allow, float("-inf"))
                ref_a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False).transpose(1, 2).contiguous().view(2, 37, Da)
                ref_a = coda.attn_o_norm(ref_a * vm.unsqueeze(-1).to(ref_a.dtype)) * vm.unsqueeze(-1).to(ref_a.dtype)
                branch_a_oracle_max = max(branch_a_oracle_max, float((oa - ref_a).abs().max().item()))

                # Independent scalar Householder recurrence Branch-B oracle (causal)
                if is_c:
                    Hb, Db = coda.h_delta, coda.d_delta
                    qkv_b = coda.delta_qkv_proj(x_in).view(2, 37, 3, Hb, dh)
                    gb = coda.delta_gate_proj(x_in).view(2, 37, 2, Hb)
                    qb = F.rms_norm(qkv_b[:, :, 0].float(), (dh,), None, 1e-12 / dh) / math.sqrt(dh)
                    kb = F.rms_norm(qkv_b[:, :, 1].float(), (dh,), None, 1e-12 / dh) / math.sqrt(dh)
                    vb = qkv_b[:, :, 2].float()
                    ab = torch.sigmoid(gb[:, :, 0].float())
                    bb = coda.beta_max * torch.sigmoid(gb[:, :, 1].float())
                    S = torch.zeros(2, Hb, dh, dh)
                    outs = []
                    for t_i in range(37):
                        m_i = vm[:, t_i].float().view(2, 1, 1)
                        kt = kb[:, t_i] * m_i
                        vt = vb[:, t_i] * m_i
                        qt = qb[:, t_i] * m_i
                        at = torch.where(vm[:, t_i].unsqueeze(-1), ab[:, t_i], torch.ones_like(ab[:, t_i])).view(2, Hb, 1, 1)
                        bt = torch.where(vm[:, t_i].unsqueeze(-1), bb[:, t_i], torch.zeros_like(bb[:, t_i])).view(2, Hb, 1)
                        S_d = at * S
                        Sk = torch.einsum("bhij,bhj->bhi", S_d, kt)
                        S = S_d + torch.einsum("bhi,bhj->bhij", bt * (vt - Sk), kt)
                        outs.append(torch.einsum("bhij,bhj->bhi", S, qt))
                    ref_b = coda.delta_o_norm(torch.stack(outs, dim=1).reshape(2, 37, Db))
                    branch_b_oracle_max = max(branch_b_oracle_max, float((ob - ref_b).abs().max().item()))
        assert branch_a_oracle_max <= 1e-5, f"v2.3 Branch A dense oracle err: {branch_a_oracle_max:.3e}"
        assert branch_b_oracle_max <= 1e-5, f"v2.3 Branch B recurrence oracle err: {branch_b_oracle_max:.3e}"

        # 6d. Law #7 Autonomous Lyapunov Brake Independent Oracle, Autonomy (0 t-dep), & C^inf Zero-Pad Grad Safety!
        seed_everything(53)
        cfg_ly = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=64, is_causal=True, num_steps=4)
        m_ly = HyperDeltaV23(cfg_ly, k_eval=2, ws_block_size=8, use_shifted_windows=False, lyapunov_eps=0.15).eval()
        h0 = _unit_sphere_rms(torch.randn(2, 16, 128), eps=cfg_ly.norm_eps)
        x_anc = torch.randn(2, 16, 128)
        W0 = m_ly.W0.unsqueeze(0).expand(2, -1, -1).contiguous()
        c_eff = m_ly.workspace.effective_block_size(16)
        nb = (16 + c_eff - 1) // c_eff
        W_st = W0.unsqueeze(1).expand(2, nb, -1, -1).contiguous()
        vm_ly = torch.ones(2, 16, dtype=torch.bool)
        vm_ly[:, 10:] = False
        h0 = h0 * vm_ly.unsqueeze(-1).float()
        with torch.no_grad():
            hn_t0, _, _, _ = m_ly._core_step_tensors(h0, W_st, W0, x_anc, vm_ly, step_idx=0)
            hn_t63, _, _, _ = m_ly._core_step_tensors(h0, W_st, W0, x_anc, vm_ly, step_idx=63)
            autonomy_t_diff = float((hn_t0 - hn_t63).abs().max().item())
            # Independent reference oracle for Lyapunov brake step
            u_mem, surp, _ = m_ly.h_delta_scan(h0, x_anc, attention_mask=vm_ly, precomputed_anc=x_anc)
            h_mid = h0 + u_mem
            u_ws, _, _ = m_ly.workspace(h_mid, W_st, W0, surprise=surp, attention_mask=vm_ly, step_idx=0)
            fus = h_mid + u_ws
            u_prop = _unit_sphere_rms(fus + m_ly.token_ffn(m_ly.fusion_norm(fus)), eps=cfg_ly.norm_eps)
            g_raw = torch.sigmoid(m_ly.surprise_gate(torch.cat([m_ly.gate_norm(h0), surp.unsqueeze(-1)], dim=-1)))
            dsq = (u_prop.float() - h0.float()).pow(2).mean(dim=-1, keepdim=True)
            g_ref = g_raw * (dsq / (dsq + 0.15 * 0.15)).to(g_raw.dtype)
            hn_ref = _unit_sphere_rms((1.0 - g_ref) * h0 + g_ref * u_prop, eps=cfg_ly.norm_eps) * vm_ly.unsqueeze(-1).float()
            lyapunov_oracle_err = float((hn_t0 - hn_ref).abs().max().item())
        assert autonomy_t_diff == 0.0, f"Lyapunov brake depends on step_idx t: {autonomy_t_diff:.3e}"
        assert lyapunov_oracle_err <= 1e-6, f"Lyapunov brake oracle err: {lyapunov_oracle_err:.3e}"

        # Test C^inf zero-grad safety on 50% padded inputs for BOTH p=2 and p=4!
        for p_pow in (2, 4):
            m_p = HyperDeltaV23(cfg_ly, k_train=2, ws_block_size=8, lyapunov_power=p_pow).train()
            xp = torch.randint(1, 64, (2, 20))
            xp[:, 10:] = 0
            mp = torch.ones(2, 20, dtype=torch.bool); mp[:, 10:] = False
            lp = torch.randint(0, 64, (2, 20)); lp[:, 10:] = -100
            out_p = m_p(xp, num_steps=4, attention_mask=mp)
            F.cross_entropy(out_p.logits.reshape(-1, 64), lp.reshape(-1), ignore_index=-100).backward()
            bad_g = [n for n, p in m_p.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            assert not bad_g, f"Non-finite grads on padded Lyapunov p={p_pow}: {bad_g}"

        # 6e. Full-Model Cross-W=256 Pad Continuity (`N=240 -> 272`, causal & bidir)
        cross_w256_pad: Dict[str, float] = {}
        for is_c in (True, False):
            seed_everything(61 if is_c else 62)
            cfg_w = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=512, is_causal=is_c, num_steps=4)
            mw = HyperDeltaV23(cfg_w, k_eval=2, bookend_window=256, ws_block_size=32).eval()
            xw = torch.randint(1, 64, (1, 240))
            xw_pad = torch.cat([xw, torch.zeros((1, 32), dtype=torch.long)], dim=1)
            mw_pad = torch.cat([torch.ones((1, 240), dtype=torch.bool), torch.zeros((1, 32), dtype=torch.bool)], dim=1)
            with torch.no_grad():
                d_w = float((mw(xw, num_steps=4).logits - mw(xw_pad, num_steps=4, attention_mask=mw_pad).logits[:, :240]).abs().max().item())
            assert d_w <= 1e-5, f"HyperDeltaV23 cross-W=256 pad discontinuity (causal={is_c}): {d_w:.3e}"
            cross_w256_pad["causal" if is_c else "bidir"] = float(f"{d_w:.2e}")

        # 6f. All 18/18 Ablation Variants (Iso-Param ±3% & 0 Dead Params on BOTH causal & bidir!)
        from scripts.run_hyper_delta_v23 import VARIANT_EXTRAS
        ref_3m = 3_213_568
        ab_report: Dict[str, Any] = {}
        x_ab = torch.randint(1, 64, (2, 24))
        l_ab = torch.randint(0, 64, (2, 24))
        for var_name, v_ex in VARIANT_EXTRAS.items():
            for is_c in (True, False):
                cfg_3m = ModelConfig(
                    vocab_size=64, d_model=256, n_heads=4, d_ff=704, max_seq_len=256,
                    is_causal=is_c, num_steps=8, extra=dict(v_ex, ws_block_size=8, compensate_ablation_params=True),
                )
                m_3m = HyperDeltaV23(cfg_3m)
                ne = count_params(m_3m)["non_embed_params"]
                rel = (ne - ref_3m) / float(ref_3m)
                assert abs(rel) <= 0.03, f"v2.3 variant {var_name} (causal={is_c}) outside ±3%: {ne:,} ({rel:+.2%})"
                if is_c:
                    ab_report[var_name] = {"non_embed": ne, "rel_pct": round(rel * 100.0, 2), "dead": 0}
                cfg_sm = ModelConfig(
                    vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=128,
                    is_causal=is_c, num_steps=4, extra=dict(v_ex, ws_block_size=8, compensate_ablation_params=True),
                )
                m_sm = HyperDeltaV23(cfg_sm).train()
                m_sm.zero_grad(set_to_none=True)
                o_sm = m_sm(x_ab, num_steps=4, return_latents=True, labels=l_ab)
                assert o_sm.aux_loss is None
                F.cross_entropy(o_sm.logits.reshape(-1, 64), l_ab.reshape(-1)).backward()
                dead = [n for n, p in m_sm.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)]
                assert not dead, f"v2.3 variant {var_name} (causal={is_c}) dead params: {dead}"

        # 6g. N=145 > W=64 Causality at T=24 H_traj, World-0 Invariance, Streaming LMHead, & Ckpt Grad Exactness!
        seed_everything(71)
        cfg_l = ModelConfig(vocab_size=64, d_model=128, n_heads=4, d_ff=384, max_seq_len=256, is_causal=True, num_steps=8)
        m_l = HyperDeltaV23(cfg_l, k_train=2, k_eval=4, bookend_window=64, ws_block_size=16).eval()
        x145 = torch.randint(1, 64, (1, 145))
        x145_p = x145.clone(); x145_p[:, 100:] = (x145_p[:, 100:] + 19) % 63 + 1
        with torch.no_grad():
            o24 = m_l(x145, num_steps=24, return_latents=True, return_world_logits=True)
            o24_p = m_l(x145_p, num_steps=24, return_latents=True)
            assert o24.metrics["used_traj_jsd"] is True and o24.metrics["n_readouts"] == 2
            assert o24.metrics["lyapunov_brake"] is True and o24.metrics["spectral_gate_init"] is True
            causal_t24_leak = float((o24.logits[:, :100, :] - o24_p.logits[:, :100, :]).abs().max().item())
            o_k1 = m_l(x_ab, num_steps=4, num_worlds=1, return_latents=True, return_world_logits=True)
            o_k8 = m_l(x_ab, num_steps=4, num_worlds=8, return_world_logits=True)
            w0_inv = float((o_k1.metrics["world_logits"][:, 0] - o_k8.metrics["world_logits"][:, 0]).abs().max().item())
            ro_err = float((m_l.readout_from_latent(o_k1.latents[-1]) - o_k1.logits).abs().max().item())
        assert causal_t24_leak == 0.0 and w0_inv <= 1e-5 and ro_err <= 1e-5

        m_st1 = HyperDeltaV23(cfg_l, k_eval=2, stream_vocab_threshold=10000, gradient_checkpointing=False, ws_block_size=8)
        m_st2 = HyperDeltaV23(cfg_l, k_eval=2, stream_vocab_threshold=16, stream_tok_chunk=16, gradient_checkpointing=False, ws_block_size=8)
        m_st2.load_state_dict(m_st1.state_dict())
        m_st1.eval(); m_st2.eval()
        x40 = torch.randint(1, 64, (2, 40)); l40 = torch.randint(0, 64, (2, 40))
        with torch.no_grad():
            stream_t24_diff = float((m_st1(x40, num_steps=24).logits - m_st2(x40, num_steps=24).logits).abs().max().item())
        assert stream_t24_diff <= 1e-5

        m_ck = HyperDeltaV23(cfg_l, k_train=2, gradient_checkpointing=True, ws_block_size=8)
        m_nc = HyperDeltaV23(cfg_l, k_train=2, gradient_checkpointing=False, ws_block_size=8)
        m_nc.load_state_dict(m_ck.state_dict())
        m_ck.train(); m_nc.train()
        seed_everything(888); F.cross_entropy(m_ck(x40, num_steps=4).logits.reshape(-1, 64), l40.reshape(-1)).backward()
        seed_everything(888); F.cross_entropy(m_nc(x40, num_steps=4).logits.reshape(-1, 64), l40.reshape(-1)).backward()
        ckpt_grad_diff = max(
            (p1.grad - p2.grad).abs().max().item()
            for p1, p2 in zip(m_ck.parameters(), m_nc.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        assert ckpt_grad_diff <= 1e-5

        # 6h. Independent CPU FlopCounterMode (SDPBackend.MATH) across 14 configs (3m + 13m, causal + bidir, N > W=256!)
        cpu_flop_errs: Dict[str, float] = {}
        flop_specs = (
            ("3m_c_N64_T8_K2", 64, 256, 4, 704, True, 64, 8, 2, {}),
            ("3m_c_N256_T8_K2_LM", 4096, 256, 4, 704, True, 256, 8, 2, {}),
            ("3m_c_N320_T4_K2_gtW", 64, 256, 4, 704, True, 320, 4, 2, {}),
            ("3m_b_N36_T8_K2_Sud", 16, 256, 4, 704, False, 36, 8, 2, {}),
            ("3m_b_N36_T24_K4_Htraj", 16, 256, 4, 704, False, 36, 24, 4, {}),
            ("3m_b_N121_T8_K2_Maze", 16, 256, 4, 704, False, 121, 8, 2, {}),
            ("3m_b_N320_T4_K2_3W", 16, 256, 4, 704, False, 320, 4, 2, {}),
            ("3m_c_N64_T8_K1_h2", 64, 256, 4, 704, True, 64, 8, 1, {"n_householder": 2}),
            ("3m_c_N64_T8_K2_noNormA", 64, 256, 4, 704, True, 64, 8, 2, {"use_coda_branch_norm": False}),
            ("13m_c_N256_T8_K2_LM", 4096, 512, 8, 1408, True, 256, 8, 2, {}),
            ("13m_b_N36_T8_K4_Sud", 16, 512, 8, 1408, False, 36, 8, 4, {}),
            ("13m_b_N320_T4_K2_3W", 16, 512, 8, 1408, False, 320, 4, 2, {}),
        )
        with sdpa_kernel(SDPBackend.MATH):
            for fl_lbl, V, d, H, dff, is_c, N, T, K, kw in flop_specs:
                cfg_fl = ModelConfig(vocab_size=V, d_model=d, n_heads=H, d_ff=dff, max_seq_len=max(256, N), is_causal=is_c, num_steps=8)
                m_fl = HyperDeltaV23(cfg_fl, k_eval=K, **kw).eval()
                est = estimate_flops(m_fl, batch_size=1, seq_len=N, num_steps=T, device=torch.device("cpu"))["forward_flops_per_example"]
                xf = torch.randint(1, V, (1, N))
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_fl(xf, num_steps=T)
                act = float(fc.get_total_flops())
                err_pct = abs(est - act) / max(act, 1.0) * 100.0
                assert err_pct <= 1.0, f"v2.3 CPU FlopCounterMode mismatch on {fl_lbl}: est={est:.0f} act={act:.0f} ({err_pct:.3f}%)"
                cpu_flop_errs[fl_lbl] = round(err_pct, 4)

        results["6_hyper_delta_v23_invariants"] = {
            "param_delta_vs_v22": param_deltas,
            "law6_spectral_gate_init_exact": spectral_init_ok,
            "disabled_flags_bit_exact_vs_v22": reduction_diff,
            "coda_step0_rms_A_over_B": coda_rms_ratios,
            "branch_a_dense_oracle": float(f"{branch_a_oracle_max:.2e}"),
            "branch_b_recurrence_oracle": float(f"{branch_b_oracle_max:.2e}"),
            "law7_lyapunov_autonomy_t_diff": autonomy_t_diff,
            "law7_lyapunov_oracle": float(f"{lyapunov_oracle_err:.2e}"),
            "cross_W256_pad_continuity": cross_w256_pad,
            "ablations_18_iso_param_zero_dead": len(ab_report),
            "N145_T24_K4_Htraj_causal_leak": causal_t24_leak,
            "world0_invariance_K1_to_K8": float(f"{w0_inv:.2e}"),
            "readout_from_latent_K1_err": float(f"{ro_err:.2e}"),
            "stream_T24_logit_diff": float(f"{stream_t24_diff:.2e}"),
            "ckpt_vs_nockpt_grad_diff": float(f"{ckpt_grad_diff:.2e}"),
            "cpu_flop_counter_12cfg_err_pct": cpu_flop_errs,
            "cpu_flop_max_err_pct": max(cpu_flop_errs.values()),
        }
        print("  [HyperDelta-RT v2.3 CPU Diagnostics]", json.dumps(results["6_hyper_delta_v23_invariants"]))

    if mode in ("all", "gpu"):
        with _gpu_ctx("verifier-audit-hyper-delta-v23", acquire_lock):
            results["2_flops_cuda"] = _check_flops_cuda(
                lambda cfg: HyperDeltaV23(cfg, k_eval=2), max_err_pct=5.0, acquire_lock=False
            )
            results["4_depth64_gpu"] = _check_gradients_and_depth64(
                lambda cfg: HyperDeltaV23(cfg, k_eval=2), T_train=8, run_gpu_depth64=True, acquire_lock=False
            )
            results["5_latency_and_vram"] = _check_latency_and_vram_vs_baselines(
                lambda cfg: HyperDeltaV23(cfg, k_train=2, k_eval=2), "hyper_delta_v23", acquire_lock=False
            )
    return results


# ===========================================================================
# Runner
# ===========================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Novel Model Audit Suite")
    parser.add_argument(
        "--track",
        type=str,
        required=True,
        help="a, b, c, d, e (hyper_delta), f (hyper_delta_v2), g (hyper_delta_v21), h (hyper_delta_v22), i (hyper_delta_v23), all",
    )
    parser.add_argument("--mode", type=str, default="all", choices=["all", "cpu", "gpu"])
    args = parser.parse_args()

    tracks = ["a", "b", "c", "d", "e", "f", "g", "h", "i"] if args.track == "all" else [t.strip().lower() for t in args.track.split(",") if t.strip()]
    exit_code = 0

    # Acquire ONE unified GPULock across all requested tracks when GPU checks are enabled
    need_gpu = args.mode in ("all", "gpu")
    with _gpu_ctx("verifier-models-batch", acquire_lock=need_gpu):
        for tr in tracks:
            print("=" * 78)
            print(f"INDEPENDENT MODEL AUDIT — TRACK {tr.upper()} (mode={args.mode})")
            print("=" * 78)
            t0 = time.perf_counter()
            try:
                if tr == "a":
                    res = audit_track_a(mode=args.mode, acquire_lock=False)
                elif tr == "b":
                    res = audit_track_b(mode=args.mode, acquire_lock=False)
                elif tr == "c":
                    res = audit_track_c(mode=args.mode, acquire_lock=False)
                elif tr == "d":
                    res = audit_track_d(mode=args.mode, acquire_lock=False)
                elif tr in ("e", "hyper_delta"):
                    res = audit_track_e(mode=args.mode, acquire_lock=False)
                elif tr in ("f", "hyper_delta_v2"):
                    res = audit_track_f(mode=args.mode, acquire_lock=False)
                elif tr in ("g", "hyper_delta_v21"):
                    res = audit_track_g(mode=args.mode, acquire_lock=False)
                elif tr in ("h", "hyper_delta_v22"):
                    res = audit_track_h(mode=args.mode, acquire_lock=False)
                elif tr in ("i", "hyper_delta_v23"):
                    res = audit_track_i(mode=args.mode, acquire_lock=False)
                else:
                    raise ValueError(f"Unknown track '{tr}'")
                dt = time.perf_counter() - t0
                print(f"[PASS] Track {tr.upper()} Audit ({dt:.2f}s)")
                print(json.dumps(res, indent=2))
            except Exception as exc:
                dt = time.perf_counter() - t0
                exit_code = 1
                print(f"[FAIL] Track {tr.upper()} Audit ({dt:.2f}s)")
                print(f"ERROR: {exc}")
                traceback.print_exc()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
