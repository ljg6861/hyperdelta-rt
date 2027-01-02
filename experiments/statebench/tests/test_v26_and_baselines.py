"""Comprehensive CPU Test Suite for HyperDelta-RT v2.6, triton_h_deltascan_v26, and StateBench Baselines.

Run strictly on CPU with 0 MB local GPU VRAM:
    $env:CUDA_VISIBLE_DEVICES="-1"; pytest experiments/statebench/tests/test_v26_and_baselines.py -v
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch
import torch.nn.functional as F

# Ensure repo root is on sys.path cleanly
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.statebench.baselines import (
    StateBenchTransformer,
    StateBenchTransformerConfig,
    VanillaGDN,
    VanillaGDNConfig,
    build_matched_model,
    chunked_cross_entropy_loss,
    count_parameters,
    resolve_matched_geometry,
)
from experiments.statebench.kernels.triton_h_deltascan_v26 import (
    V26_MEMORY_AUDIT,
    triton_h_deltascan_step,
    triton_h_deltascan_streamed,
    triton_h_deltascan_v26,
    verify_triton_v26_parity,
)
from src.models.hyper_delta_v26 import (
    VALID_ATTN_MODES,
    HyperDeltaRTv26,
    HyperDeltaV26Config,
    build_v26_config,
)


# =============================================================================
# 0. Safety Guard: Verify CPU-Only Execution (0 MB Local GPU VRAM)
# =============================================================================


def test_cpu_only_guard() -> None:
    """Confirm tests run strictly on CPU (CUDA_VISIBLE_DEVICES=-1 -> zero local GPU allocation)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        assert not torch.cuda.is_available(), "CUDA must remain unavailable when CUDA_VISIBLE_DEVICES=-1"


# =============================================================================
# 1. Exact Parameter Count Parity Across All Model Families (~15M-25M & ~50M)
# =============================================================================


@pytest.mark.parametrize(
    "vocab_size,target_params",
    [
        (512, 15_000_000),       # Compact StateBench vocab @ 15M
        (512, 25_000_000),       # Compact StateBench vocab @ 25M
        (32_768, 25_000_000),    # BPE 32K vocab @ 25M
        (32_768, 50_000_000),    # BPE 32K vocab @ 50M
        (100_352, 50_000_000),   # Official Olmo-3 Dolma2 vocab (100,352) @ 50M
    ],
)
def test_iso_parameter_parity_all_families(vocab_size: int, target_params: int) -> None:
    """Verify total AND non-embedding param parity <= 2% across all 4 families + key variants."""
    specs: List[tuple[str, Dict[str, object]]] = [
        ("standard_transformer", {}),
        ("standard_transformer_nope", {}),
        ("vanilla_gdn", {"beta_max": 1.0}),
        ("vanilla_gdn_pm", {}),
        ("hyperdelta_v25_control", {}),
        ("hyperdelta_v26", {"attn_mode": "pure_delta"}),
        ("hyperdelta_v26", {"attn_mode": "horizon_split", "window_size": 32}),
        ("hyperdelta_v26", {"attn_mode": "delta_veto", "window_size": 512}),
    ]

    totals: Dict[str, int] = {}
    non_embeds: Dict[str, int] = {}
    embeds: Dict[str, int] = {}

    for arch, kw in specs:
        label = f"{arch}:{kw.get('attn_mode', 'default')}"
        model = build_matched_model(arch, vocab_size=vocab_size, target_params=target_params, **kw)
        counts = count_parameters(model)
        totals[label] = counts["total"]
        non_embeds[label] = counts["non_embed"]
        embeds[label] = counts["embed"]

        # Each family hits target_params within <= 2%
        rel_target_err = abs(counts["total"] - target_params) / float(target_params)
        assert rel_target_err <= 0.02, (
            f"{label} @ V={vocab_size}, target={target_params:,}: total={counts['total']:,} ({rel_target_err:.2%})"
        )
        del model

    # All families share IDENTICAL embedding table count (same d_model & tie_embeddings)
    unique_embeds = set(embeds.values())
    assert len(unique_embeds) == 1, f"Expected identical embed params across families, got {embeds}"

    # Pairwise spread across ALL families <= 2% on BOTH total AND non-embedding params
    min_tot, max_tot = min(totals.values()), max(totals.values())
    min_ne, max_ne = min(non_embeds.values()), max(non_embeds.values())
    tot_spread = (max_tot - min_tot) / float(min_tot)
    ne_spread = (max_ne - min_ne) / float(min_ne)
    assert tot_spread <= 0.02, f"Total param spread {tot_spread:.2%} > 2%: {totals}"
    assert ne_spread <= 0.02, f"Non-embed param spread {ne_spread:.2%} > 2%: {non_embeds}"


# =============================================================================
# 2. Forward + Backward Gradient Flow to EVERY Parameter (All Modes & Ablations)
# =============================================================================


@pytest.mark.parametrize("attn_mode", VALID_ATTN_MODES)
def test_v26_gradient_flow_all_attn_modes(attn_mode: str) -> None:
    """Every trainable parameter receives finite non-zero gradients in all 4 attn_modes."""
    torch.manual_seed(101)
    cfg = HyperDeltaV26Config(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        attn_mode=attn_mode,
        window_size=(0 if attn_mode == "pure_delta" else (16 if attn_mode == "horizon_split" else 64)),
        chunk_size=16,
        thinking_steps=2,
        use_lyapunov_brake=True,
        z_loss_weight=1e-4,
    )
    model = HyperDeltaRTv26(cfg)
    model.train()

    B, N = 2, 37  # Non-multiple of chunk_size & window_size
    ids = torch.randint(0, cfg.vocab_size, (B, N))
    targets = torch.randint(0, cfg.vocab_size, (B, N))
    mask = torch.ones((B, N), dtype=torch.bool)
    mask[1, -5:] = False

    out = model(ids, attention_mask=mask)
    assert out.logits.shape == (B, N, cfg.vocab_size)
    assert torch.isfinite(out.logits).all()
    assert out.aux_loss is not None and torch.isfinite(out.aux_loss)

    loss = F.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), targets.reshape(-1)) + out.aux_loss
    loss.backward()

    zero_grad_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"[{attn_mode}] Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"[{attn_mode}] Non-finite grad on {name}"
        if float(p.grad.abs().max().item()) == 0.0:
            zero_grad_params.append(name)

    assert not zero_grad_params, f"[{attn_mode}] Zero-grad parameters: {zero_grad_params}"

    if attn_mode == "delta_veto":
        for k in ("veto_gate_mean", "veto_rate", "delta_norm_mean", "delta_norm_max"):
            assert k in out.metrics, f"Missing veto metric '{k}'"
            assert 0.0 <= out.metrics["veto_gate_mean"] <= 1.0
            assert 0.0 <= out.metrics["veto_rate"] <= 1.0


def test_v26_gradient_flow_golden_angle_k2_and_lyapunov_toggle() -> None:
    """Verify K=2 Golden-Angle branch generator gradients AND Ablation B Lyapunov brake toggle."""
    torch.manual_seed(202)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        attn_mode="horizon_split",
        window_size=16,
        chunk_size=16,
        thinking_steps=2,
        num_worlds=2,
        use_lyapunov_brake=True,
    )
    model = HyperDeltaRTv26(cfg)
    model.train()

    ids = torch.randint(0, cfg.vocab_size, (2, 24))
    out = model(ids, num_steps=2, num_worlds=2)
    loss = out.logits.pow(2).mean()
    loss.backward()

    for name in ("branch_h_norm.weight", "branch_h_1.weight", "branch_h_2.weight", "sigma_h_raw", "recur_gate.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on {name}"

    # Ablation B: toggling `use_lyapunov_brake` genuinely changes core dynamics while keeping weights identical
    model.eval()
    with torch.no_grad():
        logits_brake_on = model(ids, num_steps=3, num_worlds=1).logits
        model.use_lyapunov_brake = False
        logits_brake_off = model(ids, num_steps=3, num_worlds=1).logits
    assert float((logits_brake_on - logits_brake_off).abs().max().item()) > 1e-4


def test_baselines_gradient_flow_and_split_muon_compat() -> None:
    """Verify full gradient flow on StandardTransformer (RoPE/NoPE) & VanillaGDN (+/+-) and split_muon_qkv."""
    from experiments.babylm_v2.train_v2 import _infer_muon_param_splits

    torch.manual_seed(303)
    B, N, V = 2, 29, 96
    ids = torch.randint(0, V, (B, N))
    mask = torch.ones((B, N), dtype=torch.bool)
    mask[0, -4:] = False

    models = [
        StateBenchTransformer(StateBenchTransformerConfig(vocab_size=V, d_model=64, n_heads=4, n_layers=2, d_ff=128, use_rope=True)),
        StateBenchTransformer(StateBenchTransformerConfig(vocab_size=V, d_model=64, n_heads=4, n_layers=2, d_ff=128, use_rope=False)),
        VanillaGDN(VanillaGDNConfig(vocab_size=V, d_model=64, n_heads=4, n_layers=2, d_ff=128, beta_max=1.0, chunk_size=16)),
        VanillaGDN(VanillaGDNConfig(vocab_size=V, d_model=64, n_heads=4, n_layers=2, d_ff=128, beta_max=2.0, chunk_size=16)),
        HyperDeltaRTv26(HyperDeltaV26Config(vocab_size=V, d_model=64, n_heads=4, d_ff=128, n_prelude_layers=1, n_core_layers=1, n_coda_layers=1, attn_mode="horizon_split", window_size=16, chunk_size=16, thinking_steps=2)),
    ]

    for m in models:
        m.train()
        out = m(ids, attention_mask=mask)
        assert out.logits.shape == (B, N, V)
        assert torch.isfinite(out.logits).all()
        out.logits.pow(2).mean().backward()
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{type(m).__name__}.{name} bad grad"
            assert float(p.grad.abs().max().item()) > 0.0, f"{type(m).__name__}.{name} zero grad"

        # Verify split_muon_qkv detects fused QKV & SwiGLU weights cleanly
        splits = _infer_muon_param_splits(m)
        assert len(splits) > 0, f"Expected split_muon_qkv splits for {type(m).__name__}"


def test_v251_clean_room_upgrades_preserved() -> None:
    """Verify head_o_norm (per-head RMS=1.0), emb_scale_sqrt_d, long_overwrite biases, and monotone-right-pad equivalence."""
    torch.manual_seed(404)
    cfg = HyperDeltaV26Config(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        attn_mode="horizon_split",
        window_size=32,
        chunk_size=16,
        head_o_norm=True,
        emb_scale_sqrt_d=True,
        delta_gate_init="long_overwrite",
    )
    model = HyperDeltaRTv26(cfg)
    model.eval()

    blk = model.core_blocks[0]
    # 1. head_o_norm produces unit RMS per head when weights == 1
    x = torch.randn(2, 10, blk.d_delta)
    y = blk._apply_branch_o_norm(x, blk.delta_o_norm, blk.h_delta)
    head_rms = y.view(2, 10, blk.h_delta, blk.head_dim).pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(head_rms, torch.ones_like(head_rms), atol=1e-4)

    # 2. long_overwrite alpha bias in [1.5, 5.5]
    a_bias = blk.delta_gate_proj.bias[: blk.h_delta]
    assert float(a_bias.min().item()) >= 1.49 and float(a_bias.max().item()) <= 5.51

    # 3. Monotone right-pad fast path matches explicit boolean mask exactly
    ids = torch.randint(0, cfg.vocab_size, (2, 20))
    vm = torch.ones((2, 20), dtype=torch.bool)
    vm[1, 13:] = False
    x_in = torch.randn(2, 20, cfg.d_model)
    with torch.no_grad():
        out_fast = blk._forward_branch_a(x_in, vm=vm, vm_is_right_pad=True)
        out_slow = blk._forward_branch_a(x_in, vm=vm, vm_is_right_pad=False)
    assert torch.allclose(out_fast, out_slow, atol=1e-5), f"max diff={(out_fast - out_slow).abs().max().item()}"


# =============================================================================
# 3. Streaming Chunk-Wise Inference Matches Full Parallel Forward (atol <= 1e-4)
# =============================================================================


@pytest.mark.parametrize("attn_mode", VALID_ATTN_MODES)
@pytest.mark.parametrize("stream_chunk", [1, 17, 32])
def test_v26_streaming_matches_parallel_fp32(attn_mode: str, stream_chunk: int) -> None:
    """Chunk-wise streaming matches full parallel forward within atol <= 1e-4 across all modes & chunk sizes."""
    torch.manual_seed(505)
    w = 0 if attn_mode == "pure_delta" else (16 if attn_mode == "horizon_split" else 32)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        attn_mode=attn_mode,
        window_size=w,
        chunk_size=16,
        thinking_steps=2,
    )
    model = HyperDeltaRTv26(cfg)
    model.eval()

    B, N = 2, 53  # Deliberately > window_size and non-multiple of chunk_size
    ids = torch.randint(0, cfg.vocab_size, (B, N))
    vm = torch.ones((B, N), dtype=torch.bool)
    vm[1, -6:] = False

    with torch.no_grad():
        par_out = model(ids, num_steps=2, attention_mask=vm)
        str_out = model.forward_streaming(
            ids, chunk_size=stream_chunk, num_steps=2, attention_mask=vm, return_state=True
        )

    max_diff = float((par_out.logits - str_out.logits).abs().max().item())
    assert max_diff <= 1e-4, f"[{attn_mode}, cs={stream_chunk}] max_diff={max_diff:.2e} > 1e-4"

    # Verify bounded KV ring buffer len <= W - 1 and strictly float32 delta state
    st = str_out.metrics["stream_state"]
    assert st.summary()["max_kv_ring_len"] <= max(0, w - 1)
    for blk_st in st.core_states[0]:
        assert blk_st.delta_state is not None
        assert blk_st.delta_state.dtype == torch.float32


def test_v26_streaming_k2_and_mc_prefix_forking() -> None:
    """Verify K=2 parallel-world streaming parity AND prefix-prefill state cloning across 5 MC continuations."""
    torch.manual_seed(606)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        attn_mode="delta_veto",
        window_size=24,
        chunk_size=16,
        thinking_steps=2,
        num_worlds=2,
    )
    model = HyperDeltaRTv26(cfg)
    model.eval()

    ids = torch.randint(0, cfg.vocab_size, (1, 45))
    with torch.no_grad():
        par_k2 = model(ids, num_steps=2, num_worlds=2).logits
        str_k2 = model.forward_streaming(ids, chunk_size=13, num_steps=2, num_worlds=2).logits
    assert float((par_k2 - str_k2).abs().max().item()) <= 1e-4

    # Prefix prefill once -> fork cloned O(1) state across 5 continuations (StateBench 5-way MC pattern!)
    prefix = ids[:, :35]
    with torch.no_grad():
        _, prefix_state = model.prefill_streaming(prefix, chunk_size=16, num_steps=2, num_worlds=1)
        snap_before = prefix_state.core_states[0][0].delta_state.clone()
        for c_idx in range(5):
            cont = torch.randint(0, cfg.vocab_size, (1, 6))
            full_seq = torch.cat([prefix, cont], dim=1)
            full_logits = model(full_seq, num_steps=2, num_worlds=1).logits[:, 35:, :]
            fork_logits, _, _ = model.forward_chunk(cont, state=prefix_state.clone(), return_logits=True)
            assert fork_logits is not None
            diff = float((full_logits - fork_logits).abs().max().item())
            assert diff <= 1e-4, f"Choice {c_idx} fork mismatch: {diff:.2e}"
        # Original prefix_state untouched
        assert torch.equal(snap_before, prefix_state.core_states[0][0].delta_state)


def test_vanilla_gdn_streaming_matches_parallel_and_bf16_keeps_fp32_state() -> None:
    """Verify VanillaGDN streaming parity AND mandatory float32 recurrent state S under bfloat16."""
    torch.manual_seed(707)
    cfg = VanillaGDNConfig(vocab_size=96, d_model=64, n_heads=4, n_layers=2, d_ff=128, beta_max=1.0, chunk_size=16)
    gdn = VanillaGDN(cfg)
    gdn.eval()

    ids = torch.randint(0, 96, (2, 43))
    with torch.no_grad():
        par = gdn(ids).logits
        streamed = gdn.forward_streaming(ids, chunk_size=11, return_state=True)
    assert float((par - streamed.logits).abs().max().item()) <= 1e-4

    # Mandatory fp32 state carry even under bfloat16 weights (olmicro / PROTOCOL_LOCK Rule 4!)
    gdn_bf16 = VanillaGDN(cfg).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        _, gdn_st = gdn_bf16.prefill_streaming(ids, chunk_size=16)
    for lst in gdn_st.layer_states:
        assert lst.delta_state is not None
        assert lst.delta_state.dtype == torch.float32, f"GDN state must stay fp32, got {lst.delta_state.dtype}"

    v26_bf16 = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=64, n_heads=4, d_ff=128,
            n_prelude_layers=1, n_core_layers=1, n_coda_layers=1,
            attn_mode="pure_delta", chunk_size=16,
        )
    ).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        _, v26_st = v26_bf16.prefill_streaming(ids, chunk_size=16)
    for st in v26_st.core_states[0]:
        assert st.delta_state is not None
        assert st.delta_state.dtype == torch.float32, f"v2.6 state must stay fp32, got {st.delta_state.dtype}"


# =============================================================================
# 4. Householder beta_max=2.0 (Eigenvalue -1) vs Vanilla GDN beta_max=1.0 ((0, 1])
# =============================================================================


def test_householder_beta2_involutive_permutation_vs_beta1_positive_eigenvalues() -> None:
    """Prove beta_max=2.0 implements exact eigenvalue -1 involutions (swaps), while beta_max=1.0 is strictly > 0."""
    torch.manual_seed(808)
    dh = 8
    # Construct unit Householder reflection vector u = (e_0 - e_1) / sqrt(2) -> I - 2 u u^T swaps rows 0 <-> 1!
    u = torch.zeros(dh, dtype=torch.float64)
    u[0] = 1.0 / (2.0 ** 0.5)
    u[1] = -1.0 / (2.0 ** 0.5)

    # 1. Exact spectral proof on transition matrix T(beta) = I - beta * u u^T
    T_householder = torch.eye(dh, dtype=torch.float64) - 2.0 * torch.outer(u, u)
    eigs_h = torch.linalg.eigvalsh(T_householder)
    assert torch.isclose(eigs_h.min(), torch.tensor(-1.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(T_householder @ T_householder, torch.eye(dh, dtype=torch.float64), atol=1e-12)

    # Execute exact 1-step & 2-step permutation through `triton_h_deltascan_v26` with alpha=1, beta=2, v=0!
    S0 = torch.randn(1, 1, dh, dh, dtype=torch.float64)
    q = torch.eye(dh, dtype=torch.float64)[:2].view(1, 1, 2, dh)
    k = u.view(1, 1, 1, dh).expand(1, 1, 2, dh).contiguous()
    v = torch.zeros(1, 1, 2, dh, dtype=torch.float64)
    log_a = torch.zeros(1, 1, 2, dtype=torch.float64)  # alpha = 1.0
    beta_2 = torch.full((1, 1, 2), 2.0, dtype=torch.float64)  # beta = 2.0 (Householder!)

    # Step 1 (single reflection): S_1 = (I - 2 u u^T) S_0 -> exact swap of rows 0 and 1!
    _, S1, _ = triton_h_deltascan_v26(
        q[:, :, :1], k[:, :, :1], v[:, :, :1], log_a[:, :, :1], beta_2[:, :, :1],
        init_state=S0, return_final_state=True, chunk_size=16, use_triton=False,
    )
    assert S1 is not None
    expected_S1 = S0.clone()
    expected_S1[0, 0, 0] = S0[0, 0, 1]
    expected_S1[0, 0, 1] = S0[0, 0, 0]
    assert torch.allclose(S1, expected_S1, atol=1e-10), "beta=2.0 must execute exact row 0<->1 swap!"

    # Step 2 (double reflection): S_2 = T^2 S_0 == S_0 (exact involution!)
    _, S2, _ = triton_h_deltascan_v26(
        q, k, v, log_a, beta_2,
        init_state=S0, return_final_state=True, chunk_size=16, use_triton=False,
    )
    assert S2 is not None
    assert torch.allclose(S2, S0, atol=1e-10), "Two identical beta=2.0 reflections must be an exact involution!"

    # 2. Prove beta_max=1.0 strictly constrains eigenvalues to (0, 1] across extreme logits [-50, +50]
    extreme_logits = torch.linspace(-50.0, 50.0, 200, dtype=torch.float64)
    beta_gdn_plus = 1.0 * torch.sigmoid(extreme_logits)
    assert float(beta_gdn_plus.min().item()) >= 0.0 and float(beta_gdn_plus.max().item()) <= 1.0
    for b_val in (0.01, 0.5, 0.999999, 1.0):
        T_pos = torch.eye(dh, dtype=torch.float64) - b_val * torch.outer(u, u)
        eigs_pos = torch.linalg.eigvalsh(T_pos)
        assert float(eigs_pos.min().item()) >= -1e-12, f"beta_max=1.0 produced negative eigenvalue {eigs_pos.min()}"
        assert float(eigs_pos.max().item()) <= 1.0 + 1e-12

    # 3. Verify model-level parameterization: beta_max=2.0 reaches > 1.0, beta_max=1.0 stays <= 1.0
    m_h = HyperDeltaRTv26(HyperDeltaV26Config(vocab_size=64, d_model=64, n_heads=4, d_ff=128, n_prelude_layers=0, n_core_layers=1, n_coda_layers=0, attn_mode="pure_delta", beta_max=2.0))
    m_p = HyperDeltaRTv26(HyperDeltaV26Config(vocab_size=64, d_model=64, n_heads=4, d_ff=128, n_prelude_layers=0, n_core_layers=1, n_coda_layers=0, attn_mode="pure_delta", beta_max=1.0))
    with torch.no_grad():
        m_h.core_blocks[0].delta_gate_proj.bias[4:].fill_(6.0)
        m_p.core_blocks[0].delta_gate_proj.bias[4:].fill_(6.0)
        x = torch.zeros(1, 4, 64)
        b_h = m_h.core_blocks[0].beta_max * torch.sigmoid(m_h.core_blocks[0].delta_gate_proj(x)[..., 4:])
        b_p = m_p.core_blocks[0].beta_max * torch.sigmoid(m_p.core_blocks[0].delta_gate_proj(x)[..., 4:])
    assert float(b_h.min().item()) > 1.99
    assert float(b_p.max().item()) <= 1.0


# =============================================================================
# 5. Runtime T Scaling (T = 1, 2, 4, 8) With Flat State Shape & O(1) Memory in N
# =============================================================================


def test_runtime_T_scaling_and_flat_O1_state_shape() -> None:
    """Runtime T=1, 2, 4, 8 scaling works seamlessly with flat latent/state shapes & O(1) memory in N."""
    torch.manual_seed(909)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        attn_mode="horizon_split",
        window_size=16,
        chunk_size=16,
        thinking_steps=1,
        use_lyapunov_brake=True,
    )
    model = HyperDeltaRTv26(cfg)
    model.eval()

    B, N_short, N_long = 2, 32, 128
    ids_short = torch.randint(0, cfg.vocab_size, (B, N_short))
    ids_long = torch.randint(0, cfg.vocab_size, (B, N_long))

    prev_logits = None
    expected_delta_shape = (B, 2, 16, 16)  # (B*K, h_delta, dh, dh)

    with torch.no_grad():
        for T in (1, 2, 4, 8):
            out = model(ids_short, num_steps=T, return_latents=True)
            assert out.logits.shape == (B, N_short, cfg.vocab_size)
            assert out.latents is not None and len(out.latents) == T
            for lat in out.latents:
                assert lat.shape == (B, N_short, cfg.d_model)
            assert out.metrics["effective_layers"] == 1 + 2 * T + 1
            assert torch.isfinite(out.logits).all()

            # Ensure deeper T actually refines predictions
            if prev_logits is not None:
                assert float((out.logits - prev_logits).abs().max().item()) > 1e-5
            prev_logits = out.logits

            # Streaming state shape is IDENTICAL across T and strictly O(1) across N_short vs N_long!
            _, st_short = model.prefill_streaming(ids_short, chunk_size=16, num_steps=T)
            _, st_long = model.prefill_streaming(ids_long, chunk_size=16, num_steps=T)
            assert st_short.delta_state_shape == expected_delta_shape
            assert st_long.delta_state_shape == expected_delta_shape
            assert st_short.memory_bytes() == st_long.memory_bytes(), (
                f"O(1) state memory grew with N at T={T}: {st_short.memory_bytes()} vs {st_long.memory_bytes()}"
            )


# =============================================================================
# 6. triton_h_deltascan_v26 Kernel Reference, Streamed O(1), & Backward Parity
# =============================================================================


def test_triton_h_deltascan_v26_parity_and_audit() -> None:
    """Verify v2.6 kernel parallel, streamed O(1) eval, checkpointed train, optional delta_norm, and analytical bwd."""
    assert V26_MEMORY_AUDIT["v26_fixes"]["store_A_skipped_in_no_grad"] is True
    assert V26_MEMORY_AUDIT["v26_fixes"]["persistent_state_S_fp32_mb"] < 1.0

    res = verify_triton_v26_parity(dh_list=(32, 64, 96), seq_len=97, chunk_size=32, stream_chunk_tokens=32)
    for dh, errs in res.items():
        for k, v in errs.items():
            if k == "used_triton":
                continue
            assert v <= 1e-4, f"dh={dh} metric '{k}' error {v:.2e} > 1e-4"

    # Verify return_delta_norm=False returns None cleanly with identical outputs
    torch.manual_seed(1010)
    B, H, N, dh = 2, 3, 73, 32
    q = F.normalize(torch.randn(B, H, N, dh), dim=-1)
    k = F.normalize(torch.randn(B, H, N, dh), dim=-1)
    v = torch.randn(B, H, N, dh) * 0.5
    la = F.logsigmoid(torch.randn(B, H, N) + 2.0)
    b = 2.0 * torch.sigmoid(torch.randn(B, H, N))
    with torch.no_grad():
        o1, s1, dn1 = triton_h_deltascan_streamed(q, k, v, la, b, return_final_state=True, return_delta_norm=True, stream_chunk_tokens=32, chunk_size=16)
        o2, s2, dn2 = triton_h_deltascan_streamed(q, k, v, la, b, return_final_state=True, return_delta_norm=False, stream_chunk_tokens=32, chunk_size=16)
    assert dn1 is not None and dn2 is None
    assert s1 is not None and s2 is not None
    assert torch.allclose(o1, o2, atol=1e-6)
    assert torch.allclose(s1, s2, atol=1e-6)

    # Verify bf16 streamed eval still returns strictly fp32 S_final
    with torch.no_grad():
        o_bf, s_bf, _ = triton_h_deltascan_streamed(
            q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
            la, b, return_final_state=True, return_delta_norm=False, stream_chunk_tokens=32, chunk_size=16,
        )
    assert o_bf.dtype == torch.bfloat16
    assert s_bf is not None and s_bf.dtype == torch.float32


def test_d1_d3_audit_regressions_fp32_stage2_and_gdn_conv_init() -> None:
    """Regression gates for Audit D1 (no bf16 dot on fp32 S) & D3 (healthy Kaiming init on VanillaGDN qkv_conv)."""
    from experiments.statebench.kernels.triton_h_deltascan_v26 import verify_long_horizon_fp32_state_carry

    # 1. D1 source + numerical gate: Stage 2 forward/backward & Stage 3 Q@S never use _dot_fp32(..., USE_BF16_DOT)
    kernel_src = (REPO_ROOT / "experiments" / "statebench" / "kernels" / "triton_h_deltascan_v26.py").read_text(
        encoding="utf-8"
    )
    assert "_dot_fp32(P_c, S" not in kernel_src, "D1 regression: Stage 2 P_c @ S must use IEEE fp32!"
    assert "_dot_fp32(tl.trans(K_tilde), W_c" not in kernel_src, "D1 regression: Stage 2 K^T @ W must use IEEE fp32!"
    assert "_dot_fp32(Q_c, S_v" not in kernel_src, "D1 regression: Stage 3 Q @ S must use IEEE fp32!"
    assert "_dot_fp32(K_tilde, dS" not in kernel_src, "D1 regression: Bwd Stage 2 K @ dS must use IEEE fp32!"

    # Long-horizon Householder beta=2.0 orthogonal reflection carry (256 chunks = 16K on CPU -> < 1e-4 drift!)
    lh = verify_long_horizon_fp32_state_carry(n_chunks=256, chunk_size=64, dh=32)
    assert lh["rel_err"] < 1e-4, f"D1 long-horizon fp32 state drift too high: {lh}"
    assert lh["norm_drift"] < 1e-4, f"D1 orthogonal norm drift too high: {lh}"

    # 2. D3 gate: VanillaGDN non-residual qkv_conv preserves healthy activation variance (not crushed by std=0.02!)
    torch.manual_seed(3303)
    gdn = VanillaGDN(VanillaGDNConfig(vocab_size=128, d_model=384, n_heads=6, n_layers=2, d_ff=768, beta_max=2.0, chunk_size=16))
    blk = gdn.blocks[0]
    assert blk.qkv_conv is not None
    w_std = float(blk.qkv_conv.conv.weight.std().item())
    assert w_std > 0.15, f"D3 regression: VanillaGDN qkv_conv weight std={w_std:.4f} too small (expected Kaiming ~0.29)"
    x = torch.randn(2, 32, 384)
    with torch.no_grad():
        qkv = blk.qkv_conv(blk.delta_qkv_proj(blk.norm1(x)))
    v_rms = float(qkv.pow(2).mean().sqrt().item())
    assert v_rms > 0.10, f"D3 regression: VanillaGDN post-conv v_rms={v_rms:.5f} crushed!"


# =============================================================================
# 7. Factorized Tied Embeddings (d_emb), Chunked CE, & Unified Streaming Fork
# =============================================================================


@pytest.mark.parametrize("target_params", [30_000_000, 45_000_000])
def test_factorized_d_emb_olmo3_vocab_iso_param_parity(target_params: int) -> None:
    """Verify d_emb=128 tied factorized embeddings with official Olmo-3 V=100,352 across all 4 families."""
    V = 100_352
    d_emb = 128
    archs = [
        ("standard_transformer", {}),
        ("vanilla_gdn", {"beta_max": 1.0}),
        ("vanilla_gdn_pm", {}),
        ("hyperdelta_v25_control", {}),
        ("hyperdelta_v26", {"attn_mode": "horizon_split", "window_size": 32}),
        ("hyperdelta_v26", {"attn_mode": "pure_delta"}),
    ]
    totals, non_embeds, embeds = {}, {}, {}
    for arch, kw in archs:
        m = build_matched_model(arch, vocab_size=V, target_params=target_params, d_emb=d_emb, **kw)
        assert m.tok_emb.weight.shape == (V, d_emb)
        assert m.lm_head.weight is m.tok_emb.weight
        assert m.emb_in_proj is not None and m.emb_out_proj is not None
        c = count_parameters(m)
        label = f"{arch}:{kw.get('attn_mode', 'def')}"
        totals[label] = c["total"]
        non_embeds[label] = c["non_embed"]
        embeds[label] = c["embed"]
        assert c["embed"] == V * d_emb
        assert abs(c["total"] - target_params) / float(target_params) <= 0.02
        del m

    assert len(set(embeds.values())) == 1
    assert (max(totals.values()) - min(totals.values())) / float(min(totals.values())) <= 0.02
    assert (max(non_embeds.values()) - min(non_embeds.values())) / float(min(non_embeds.values())) <= 0.02


def test_factorized_d_emb_and_chunked_ce_exact_grad_parity() -> None:
    """Verify chunked_cross_entropy_loss + skip_lm_head matches full CE + z_loss in fwd & bwd (atol <= 1e-5)."""
    torch.manual_seed(1111)
    B, N, V, d, d_emb = 2, 23, 256, 64, 32

    models = [
        HyperDeltaRTv26(HyperDeltaV26Config(vocab_size=V, d_model=d, d_emb=d_emb, n_heads=4, d_ff=128, n_prelude_layers=1, n_core_layers=1, n_coda_layers=1, attn_mode="horizon_split", window_size=16, chunk_size=16, thinking_steps=2, z_loss_weight=1e-3)),
        StateBenchTransformer(StateBenchTransformerConfig(vocab_size=V, d_model=d, d_emb=d_emb, n_heads=4, n_layers=2, d_ff=128, z_loss_weight=1e-3)),
        VanillaGDN(VanillaGDNConfig(vocab_size=V, d_model=d, d_emb=d_emb, n_heads=4, n_layers=2, d_ff=128, chunk_size=16, z_loss_weight=1e-3)),
    ]

    ids = torch.randint(0, V, (B, N))
    targets = torch.randint(0, V, (B, N))
    targets[1, -4:] = -100
    loss_mask = torch.ones((B, N), dtype=torch.float32)
    loss_mask[:, :5] = 0.25  # Weighted mask (e.g. prefix vs completion)

    for m in models:
        m.train()
        # 1. Non-chunked reference
        m.zero_grad()
        out_full = m(ids, return_hidden=True, skip_lm_head=False)
        raw_logits = m.project_lm_head(out_full.metrics["hidden"]).float()
        valid = targets != -100
        t_safe = torch.where(valid, targets, torch.zeros_like(targets))
        w = loss_mask * valid.float()
        ce_ref = (F.cross_entropy(out_full.logits.float().reshape(-1, V), t_safe.reshape(-1), reduction="none") * w.reshape(-1)).sum() / w.sum().clamp_min(1.0)
        z_ref = (torch.logsumexp(raw_logits, dim=-1).pow(2) * valid.float()).sum() / valid.float().sum().clamp_min(1.0) * 1e-3
        (ce_ref + z_ref).backward()
        ref_grads = {name: p.grad.detach().clone() for name, p in m.named_parameters() if p.grad is not None}

        # 2. Memory-efficient chunked CE with skip_lm_head=True
        m.zero_grad()
        out_skip = m(ids, return_hidden=True, skip_lm_head=True)
        assert out_skip.logits.shape[1] == 0
        ce_chk, z_chk = m.compute_chunked_loss(
            out_skip.metrics["hidden"], targets, ignore_index=-100, loss_mask=loss_mask, chunk_tokens=7
        )
        assert z_chk is not None
        assert torch.allclose(ce_ref.detach(), ce_chk.detach(), atol=1e-5)
        assert torch.allclose(z_ref.detach(), z_chk.detach(), atol=1e-5)
        (ce_chk + z_chk).backward()

        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{type(m).__name__}.{name} missing/non-finite grad"
            assert float(p.grad.abs().max().item()) > 0.0, f"{type(m).__name__}.{name} zero grad"
            diff = float((p.grad - ref_grads[name]).abs().max().item())
            assert diff <= 1e-4, f"{type(m).__name__}.{name} chunked CE grad mismatch: {diff:.2e}"


def test_unified_prefill_clone_fork_all_model_classes() -> None:
    """Verify StandardTransformer, VanillaGDN, and HyperDeltaRTv26 share identical prefix-prefill -> clone -> fork MC API."""
    torch.manual_seed(1212)
    V = 96
    prefix = torch.randint(0, V, (1, 31))
    choices = [torch.randint(0, V, (1, 7)) for _ in range(5)]

    models = [
        StateBenchTransformer(StateBenchTransformerConfig(vocab_size=V, d_model=64, d_emb=32, n_heads=4, n_layers=2, d_ff=128)),
        VanillaGDN(VanillaGDNConfig(vocab_size=V, d_model=64, d_emb=32, n_heads=4, n_layers=2, d_ff=128, chunk_size=16)),
        HyperDeltaRTv26(HyperDeltaV26Config(vocab_size=V, d_model=64, d_emb=32, n_heads=4, d_ff=128, n_prelude_layers=1, n_core_layers=1, n_coda_layers=1, attn_mode="horizon_split", window_size=16, chunk_size=16, thinking_steps=2)),
    ]

    for m in models:
        m.eval()
        with torch.no_grad():
            last_l, st = m.prefill_streaming(prefix, chunk_size=13, compute_last_logits=True)
            assert last_l is not None and last_l.shape == (1, 1, V)
            for c in choices:
                full = torch.cat([prefix, c], dim=1)
                ref_logits = m(full).logits[:, 30:, :]  # includes last prefix token + continuation tokens
                cont_logits, _, _ = m.forward_chunk(c, state=st.clone(), return_logits=True)
                assert cont_logits is not None
                fork_all = torch.cat([last_l, cont_logits], dim=1)
                diff = float((ref_logits - fork_all).abs().max().item())
                assert diff <= 1e-4, f"{type(m).__name__} unified MC fork mismatch: {diff:.2e}"


# =============================================================================
# 8. v2.6.1 Clean-Room Upgrade (Branch B k=4 SiLU QKV Conv + Out Gate) & d_emb=None Parity
# =============================================================================


def test_v261_qkv_short_conv_and_out_gate_init_and_legacy_compat() -> None:
    """Verify v2.6.1 Kaiming k=4 QKV conv + SiLU output gate, O(1) streaming state, Muon routing, & legacy ckpt load."""
    from experiments.statebench.train_statebench import build_statebench_optimizer

    torch.manual_seed(2610)
    cfg = HyperDeltaV26Config(
        vocab_size=128,
        d_model=128,
        n_heads=4,
        d_ff=256,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        attn_mode="horizon_split",
        window_size=16,
        chunk_size=16,
    )
    assert cfg.delta_qkv_conv_kernel == 4
    assert cfg.use_delta_out_gate is True
    model = HyperDeltaRTv26(cfg)

    blk = model.core_blocks[0]
    assert blk.delta_qkv_conv is not None and blk.delta_g_proj is not None
    w_std = float(blk.delta_qkv_conv.conv.weight.std().item())
    assert w_std > 0.15, f"v2.6.1 delta_qkv_conv must use Kaiming init (std ~0.29), got {w_std:.4f}"
    assert float(blk.delta_qkv_conv.conv.bias.abs().max().item()) == 0.0

    # Verify post-conv QKV activation variance is healthy (~0.065 at d=128, vs ~0.002 if crushed by std=0.02!)
    x = torch.randn(2, 24, 128)
    with torch.no_grad():
        qkv = blk.delta_qkv_conv(blk.delta_qkv_proj(blk.norm1(x)))
    assert float(qkv.pow(2).mean().sqrt().item()) > 0.05

    # Verify delta_conv_state shape & strictly O(1) memory across sequence lengths
    model.eval()
    ids_short = torch.randint(0, 128, (2, 20))
    ids_long = torch.randint(0, 128, (2, 73))
    with torch.no_grad():
        _, st_s = model.prefill_streaming(ids_short, chunk_size=16)
        _, st_l = model.prefill_streaming(ids_long, chunk_size=16)
    dc_st = st_s.core_states[0][0].delta_conv_state
    assert dc_st is not None and tuple(dc_st.shape) == (2, 3 * blk.d_delta, 3)
    assert st_s.memory_bytes() == st_l.memory_bytes()

    # Verify Muon split_muon_qkv routes delta_g_proj cleanly to muon_hidden (no shape crash!)
    opt, summary = build_statebench_optimizer(model, optimizer_name="muon_adamw", lr=1e-3, split_muon_qkv=True)
    assert summary["muon_params"] > 0 and summary["split_muon_tensors"] > 0
    model.train()
    out = model(ids_short)
    out.logits.pow(2).mean().backward()
    opt.step()

    # Verify backwards-compatible loading of pre-v2.6.1 / pre-v2.6.2 / pre-v2.6.3 serialized configs (missing new keys)
    legacy_cfg = HyperDeltaV26Config(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        attn_mode="pure_delta",
        delta_qkv_conv_kernel=0,
        use_delta_out_gate=False,
        residual_core_mode=False,
        input_inject_mode=False,
    )
    legacy_model = HyperDeltaRTv26(legacy_cfg)
    legacy_dict = legacy_cfg.to_dict()
    legacy_dict.pop("delta_qkv_conv_kernel")
    legacy_dict.pop("use_delta_out_gate")
    legacy_dict.pop("residual_core_mode")
    legacy_dict.pop("input_inject_mode")
    reloaded_cfg = HyperDeltaV26Config.from_dict(legacy_dict)
    assert reloaded_cfg.delta_qkv_conv_kernel == 0
    assert reloaded_cfg.use_delta_out_gate is False
    assert reloaded_cfg.residual_core_mode is False
    assert reloaded_cfg.input_inject_mode is False
    reloaded_model = HyperDeltaRTv26(reloaded_cfg)
    reloaded_model.load_state_dict(legacy_model.state_dict(), strict=True)


def test_v262_residual_core_mode_lyapunov_streaming_and_gradient_flow() -> None:
    """Verify v2.6.2 unbroken Pre-RMSNorm residual core (input_inject_mode=False), scale-invariant brake, & legacy compat."""
    torch.manual_seed(2620)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        attn_mode="pure_delta",
        chunk_size=16,
        thinking_steps=4,
        num_worlds=2,
        input_inject_mode=False,
        residual_core_mode=True,
        use_lyapunov_brake=True,
    )
    assert cfg.residual_core_mode is True
    assert cfg.resolved_recur_gate_bias_init() == 0.0
    m = HyperDeltaRTv26(cfg)
    assert m.prelude_norm is None and m.core_out_norm is None and m.anc_scale is not None
    assert float(m.recur_gate.bias.abs().max().item()) == 0.0

    # 1. Exact scale-invariant Law #7 Lyapunov contraction check
    h_test = torch.randn(2, 8, 64) * 0.35
    u_small = h_test + torch.randn_like(h_test) * 0.01
    u_huge = h_test + torch.randn_like(h_test) * 100.0
    with torch.no_grad():
        h_s_braked = m._outer_residual_lyapunov_update(h_test, u_small, mask=None)
        h_h_braked = m._outer_residual_lyapunov_update(h_test, u_huge, mask=None)
        m.use_lyapunov_brake = False
        h_s_raw = m._outer_residual_lyapunov_update(h_test, u_small, mask=None)
        h_h_raw = m._outer_residual_lyapunov_update(h_test, u_huge, mask=None)
        m.use_lyapunov_brake = True

    ratio_small = float((h_s_braked - h_test).norm().item() / max((h_s_raw - h_test).norm().item(), 1e-8))
    assert ratio_small > 0.98, f"Small-step brake should be ~1.0, got {ratio_small:.4f}"
    step_huge_rms = (h_h_braked - h_test).pow(2).mean(dim=-1).sqrt()
    h_rms = h_test.pow(2).mean(dim=-1).sqrt()
    assert bool((step_huge_rms <= (m.lyapunov_r_max * h_rms + 1e-4)).all().item())
    assert float((h_h_raw - h_test).norm().item()) > 10.0 * float((h_h_braked - h_test).norm().item())

    # 2. Exact streaming-vs-parallel equivalence (<= 1e-4)
    m.eval()
    ids = torch.randint(0, 96, (1, 39))
    with torch.no_grad():
        for brake_on in (True, False):
            m.use_lyapunov_brake = brake_on
            for T in (1, 2, 4):
                for K in (1, 2):
                    par = m(ids, num_steps=T, num_worlds=K, return_latents=True)
                    assert par.latents is not None and len(par.latents) == T
                    streamed = m.forward_streaming(ids, chunk_size=13, num_steps=T, num_worlds=K)
                    diff = float((par.logits - streamed.logits).abs().max().item())
                    assert diff <= 1e-4, f"v2.6.2 stream mismatch (T={T}, K={K}, brake={brake_on}): {diff:.2e}"
    m.use_lyapunov_brake = True

    # 3. Unattenuated core gradient flow vs legacy unit-sphere wall
    torch.manual_seed(2621)
    m_res = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=128, n_heads=4, d_ff=256,
            n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
            attn_mode="pure_delta", chunk_size=16, thinking_steps=1,
            input_inject_mode=False, residual_core_mode=True,
        )
    )
    m_leg = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=128, n_heads=4, d_ff=256,
            n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
            attn_mode="pure_delta", chunk_size=16, thinking_steps=1,
            input_inject_mode=False, residual_core_mode=False,
        )
    )
    x_ids = torch.randint(0, 96, (2, 32))
    y_tgt = torch.randint(0, 96, (2, 32))
    for mod in (m_res, m_leg):
        mod.train()
        out = mod(x_ids, num_steps=1)
        F.cross_entropy(out.logits.reshape(-1, 96), y_tgt.reshape(-1)).backward()
    g_res = float(m_res.core_blocks[0].delta_qkv_proj.weight.grad.norm().item())
    g_leg = float(m_leg.core_blocks[0].delta_qkv_proj.weight.grad.norm().item())
    assert g_res > 3.0 * g_leg, f"Expected v2.6.2 residual core grad >> legacy wall: {g_res:.4f} vs {g_leg:.4f}"

    # 4. v2.6.1 & v2.6.2 legacy checkpoint dicts (missing input_inject_mode) load cleanly with strict=True!
    for res_flag in (False, True):
        leg_cfg = HyperDeltaV26Config(
            vocab_size=96, d_model=64, n_heads=4, d_ff=128,
            n_prelude_layers=1, n_core_layers=1, n_coda_layers=1,
            attn_mode="pure_delta", delta_qkv_conv_kernel=4, use_delta_out_gate=True,
            residual_core_mode=res_flag, input_inject_mode=False,
        )
        leg_model = HyperDeltaRTv26(leg_cfg)
        leg_dict = leg_cfg.to_dict()
        leg_dict.pop("input_inject_mode")
        if not res_flag:
            leg_dict.pop("residual_core_mode")
        loaded_cfg = HyperDeltaV26Config.from_dict(leg_dict)
        assert loaded_cfg.input_inject_mode is False
        assert loaded_cfg.residual_core_mode is res_flag
        HyperDeltaRTv26(loaded_cfg).load_state_dict(leg_model.state_dict(), strict=True)


def test_v263_input_inject_mode_lyapunov_streaming_delta_ratio_and_iso_38m() -> None:
    """Verify v2.6.3 input-injected latent recurrence, Law #7 brake, streaming parity, delta_head_ratio=0.75, & 38M L=8/10/12 parity."""
    torch.manual_seed(2630)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        attn_mode="horizon_split",
        window_size=16,
        delta_head_ratio=0.75,  # 3 Delta + 1 local W=16 Attention head at H=4!
        chunk_size=16,
        thinking_steps=4,
        num_worlds=2,
        use_lyapunov_brake=True,
    )
    assert cfg.input_inject_mode is True
    m = HyperDeltaRTv26(cfg)
    assert m.inject_norm is not None and m.inject_proj is not None
    assert m.anc_norm is None and m.anc_proj is None and m.anc_scale is None
    assert m.prelude_norm is None and m.core_out_norm is None
    assert m.core_blocks[0].h_delta == 3 and m.core_blocks[0].h_attn == 1
    assert float(m.recur_gate.bias.abs().max().item()) == 0.0

    # 1. Scale-invariant Law #7 Lyapunov contraction in `_outer_input_inject_lyapunov_update`
    x_pre = torch.randn(2, 8, 64) * 0.35
    z_cur = torch.randn(2, 8, 64) * 0.25
    dz_small = torch.randn_like(z_cur) * 0.01
    dz_huge = torch.randn_like(z_cur) * 100.0
    with torch.no_grad():
        z_s_braked = m._outer_input_inject_lyapunov_update(z_cur, dz_small, x_pre, mask=None)
        z_h_braked = m._outer_input_inject_lyapunov_update(z_cur, dz_huge, x_pre, mask=None)
        m.use_lyapunov_brake = False
        z_s_raw = m._outer_input_inject_lyapunov_update(z_cur, dz_small, x_pre, mask=None)
        z_h_raw = m._outer_input_inject_lyapunov_update(z_cur, dz_huge, x_pre, mask=None)
        m.use_lyapunov_brake = True

    ratio_s = float((z_s_braked - z_cur).norm().item() / max((z_s_raw - z_cur).norm().item(), 1e-8))
    assert ratio_s > 0.98, f"v2.6.3 small-step brake should be ~1.0, got {ratio_s:.4f}"
    step_h_rms = (z_h_braked - z_cur).pow(2).mean(dim=-1).sqrt()
    bound_rms = m.lyapunov_r_max * (z_cur.pow(2).mean(dim=-1).sqrt() + x_pre.pow(2).mean(dim=-1).sqrt())
    assert bool((step_h_rms <= (bound_rms + 1e-4)).all().item())
    assert float((z_h_raw - z_cur).norm().item()) > 10.0 * float((z_h_braked - z_cur).norm().item())

    # 2. Exact streaming-vs-parallel parity (<= 1e-4) across T in {1, 2, 4}, K in {1, 2}, brake in {True, False}
    m.eval()
    ids = torch.randint(0, 96, (1, 39))
    with torch.no_grad():
        for brake_on in (True, False):
            m.use_lyapunov_brake = brake_on
            for T in (1, 2, 4):
                for K in (1, 2):
                    par = m(ids, num_steps=T, num_worlds=K, return_latents=True)
                    assert par.latents is not None and len(par.latents) == T
                    streamed = m.forward_streaming(ids, chunk_size=13, num_steps=T, num_worlds=K)
                    diff = float((par.logits - streamed.logits).abs().max().item())
                    assert diff <= 1e-4, f"v2.6.3 stream mismatch (T={T}, K={K}, brake={brake_on}): {diff:.2e}"
    m.use_lyapunov_brake = True

    # 3. DDP-safe T=1 grad (all params get finite non-None grad) AND non-zero T=2 grads on inject_proj & recur_gate
    m.train()
    for T_chk in (1, 2):
        m.zero_grad()
        out = m(ids, num_steps=T_chk, num_worlds=2)
        out.logits.pow(2).mean().backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"T={T_chk} bad grad on {name}"
            if T_chk == 2:
                assert float(p.grad.abs().max().item()) > 0.0, f"T=2 zero grad on {name}"

    # 4. Exact 38M (d=256, H=4, d_emb=None, V=100,352) iso-param parity <= 0.5% across L=8, 10, 12 & delta_head_ratio=0.75!
    V = 100_352
    gdn_ref = build_matched_model(
        "vanilla_gdn_pm", vocab_size=V, target_params=38_000_000, d_model=256, n_heads=4, n_layers=12, d_emb=None
    )
    c_ref = count_parameters(gdn_ref)
    del gdn_ref

    for n_layers in (8, 10, 12):
        for kw in (
            {"attn_mode": "pure_delta"},
            {"attn_mode": "horizon_split", "window_size": 32, "delta_head_ratio": 0.75},
            {"attn_mode": "delta_veto", "window_size": 512, "delta_head_ratio": 0.75},
        ):
            mv = build_matched_model(
                "hyperdelta_v26", vocab_size=V, target_params=38_000_000,
                d_model=256, n_heads=4, n_layers=n_layers, d_emb=None, **kw,
            )
            c = count_parameters(mv)
            tgt_ne = 38_000_000 - c["embed"]
            tot_tgt_err = abs(c["total"] - 38_000_000) / 38_000_000.0
            ne_tgt_err = abs(c["non_embed"] - tgt_ne) / float(tgt_ne)
            tot_err = abs(c["total"] - c_ref["total"]) / float(c_ref["total"])
            ne_err = abs(c["non_embed"] - c_ref["non_embed"]) / float(c_ref["non_embed"])
            assert tot_tgt_err <= 0.002, f"L={n_layers} {kw} tot_tgt_err={tot_tgt_err:.3%} > 0.2%"
            assert ne_tgt_err <= 0.003, f"L={n_layers} {kw} ne_tgt_err={ne_tgt_err:.3%} > 0.3%"
            assert tot_err <= 0.0025, f"L={n_layers} {kw} tot_err={tot_err:.3%} > 0.25%"
            assert ne_err <= 0.006, f"L={n_layers} {kw} ne_err={ne_err:.3%} > 0.6%"
            if kw["attn_mode"] != "pure_delta":
                assert mv.core_blocks[0].h_delta == 3 and mv.core_blocks[0].h_attn == 1
            del mv


@pytest.mark.parametrize(
    "target_params,d_model,n_heads,n_layers",
    [
        (38_000_000, 256, 4, 12),   # Full-rank V=100,352 d_emb=None @ 38M (12.3M non-embed)
        (48_000_000, 384, 6, 6),    # Full-rank V=100,352 d_emb=None @ 48M (9.5M non-embed)
        (40_000_000, None, None, None),  # Auto-resolved full-rank V=100,352 @ 40M
    ],
)
def test_olmo3_d_emb_none_iso_param_parity_38m_to_48m(
    target_params: int, d_model: int | None, n_heads: int | None, n_layers: int | None
) -> None:
    """Verify exact <= 1% iso-param parity on BOTH total and non-embed params with V=100,352 and d_emb=None."""
    V = 100_352
    specs: List[tuple[str, Dict[str, object]]] = [
        ("standard_transformer", {}),
        ("standard_transformer_nope", {}),
        ("vanilla_gdn", {"beta_max": 1.0}),
        ("vanilla_gdn_pm", {}),
        ("hyperdelta_v25_control", {}),
        ("hyperdelta_v26", {"attn_mode": "pure_delta"}),
        ("hyperdelta_v26", {"attn_mode": "horizon_split", "window_size": 32}),
        ("hyperdelta_v26", {"attn_mode": "delta_veto", "window_size": 512}),
    ]
    totals, non_embeds, embeds = {}, {}, {}
    for arch, kw in specs:
        m = build_matched_model(
            arch,
            vocab_size=V,
            target_params=target_params,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_emb=None,
            **kw,
        )
        assert m.emb_in_proj is None and m.emb_out_proj is None
        c = count_parameters(m)
        lbl = f"{arch}:{kw.get('attn_mode', 'def')}"
        totals[lbl] = c["total"]
        non_embeds[lbl] = c["non_embed"]
        embeds[lbl] = c["embed"]
        del m

    assert len(set(embeds.values())) == 1
    tot_spread = (max(totals.values()) - min(totals.values())) / float(min(totals.values()))
    ne_spread = (max(non_embeds.values()) - min(non_embeds.values())) / float(min(non_embeds.values()))
    assert tot_spread <= 0.01, f"Total spread {tot_spread:.2%} > 1%: {totals}"
    assert ne_spread <= 0.01, f"Non-embed spread {ne_spread:.2%} > 1%: {non_embeds}"


def test_v264_banach_contraction_norm_stability_and_streaming_parity() -> None:
    """Verify v2.6.4 Fix #1: Banach contraction bounds ||z_16|| <= 1.25 * ||z_1||, parallel==streaming <= 1e-5 for T=1,4,8,16, and legacy compat."""
    torch.manual_seed(2640)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        d_ff=160,
        n_prelude_layers=2,
        n_core_layers=4,
        n_coda_layers=2,
        attn_mode="pure_delta",
        chunk_size=16,
        thinking_steps=4,
        banach_contraction=True,
        use_dw_conv=False,
        delta_gate_init="spectral",
        triton_save_fp32=True,
        use_lyapunov_brake=True,
    )
    m = HyperDeltaRTv26(cfg)
    m.eval()

    # 1. Measure actual ||z_t||_rms = ||h_t - x_pre||_rms across T = 1..16 on real forward pass!
    ids = torch.randint(0, 96, (2, 37))
    with torch.no_grad():
        x_pre = m._embed_tokens(ids)
        for blk in m.prelude_blocks:
            x_pre = blk(x_pre)
        out16 = m(ids, num_steps=16, return_latents=True)
        assert out16.latents is not None and len(out16.latents) == 16
        z_rms_list = [float((h_t - x_pre).pow(2).mean().sqrt().item()) for h_t in out16.latents]
        z1_rms, z4_rms, z8_rms, z16_rms = z_rms_list[0], z_rms_list[3], z_rms_list[7], z_rms_list[15]
        assert z1_rms > 0.0
        assert z16_rms <= 1.25 * z1_rms, (
            f"Banach contraction failed norm bound: z1={z1_rms:.4f}, z4={z4_rms:.4f}, z8={z8_rms:.4f}, z16={z16_rms:.4f}"
        )

        # Also directly test repeated aligned delta_z (the exact pathological case that blew up v2.6.3 7.9x!)
        # Under Banach contraction z_{t+1} = (1 - alpha) z_t + alpha * delta_z_const -> converges to delta_z_const!
        z_cur = torch.randn(2, 12, 64) * 0.25
        dz_const = z_cur.clone() * 1.05 + torch.randn_like(z_cur) * 0.02
        z_start_rms = float(z_cur.pow(2).mean().sqrt().item())
        for _ in range(15):
            z_cur = m._outer_input_inject_lyapunov_update(z_cur, dz_const, x_pre[:, :12, :], mask=None)
        z_end_rms = float(z_cur.pow(2).mean().sqrt().item())
        assert z_end_rms <= 1.25 * z_start_rms, f"Fixed-point Banach stress grew: {z_start_rms:.4f} -> {z_end_rms:.4f}"
        # Contrast: exact fixed point z* == dz_const yields zero update!
        z_fp = m._outer_input_inject_lyapunov_update(dz_const, dz_const, x_pre[:, :12, :], mask=None)
        assert float((z_fp - dz_const).abs().max().item()) == 0.0

    # 2. Exact parallel == streaming parity <= 1e-5 across T in {1, 4, 8, 16} (with & without Lyapunov brake)
    ids_stream = torch.randint(0, 96, (1, 41))
    with torch.no_grad():
        for brake_on in (True, False):
            m.use_lyapunov_brake = brake_on
            for T in (1, 4, 8, 16):
                par = m(ids_stream, num_steps=T)
                streamed = m.forward_streaming(ids_stream, chunk_size=13, num_steps=T)
                diff = float((par.logits - streamed.logits).abs().max().item())
                assert diff <= 1e-5, f"v2.6.4 Banach parallel vs streaming mismatch (T={T}, brake={brake_on}): {diff:.2e}"
    m.use_lyapunov_brake = True

    # 3. Clean gradients on all parameters for T=1 (DDP-safe) and T=4 (non-zero on inject_proj & recur_gate)
    m.train()
    for T_chk in (1, 4):
        m.zero_grad()
        out = m(ids_stream, num_steps=T_chk)
        out.logits.pow(2).mean().backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"T={T_chk} bad grad on {name}"
            if T_chk == 4:
                assert float(p.grad.abs().max().item()) > 0.0, f"T=4 zero grad on {name}"

    # 4. 100% backwards-compatibility: v2.6.3 serialized dict (missing banach_contraction & triton_save_fp32) loads bit-identically
    v263_cfg = HyperDeltaV26Config(
        vocab_size=96, d_model=64, n_heads=4, d_ff=128,
        n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
        attn_mode="pure_delta", chunk_size=16, thinking_steps=4,
    )
    assert v263_cfg.banach_contraction is False and v263_cfg.triton_save_fp32 is False
    v263_model = HyperDeltaRTv26(v263_cfg).eval()
    v263_dict = v263_cfg.to_dict()
    v263_dict.pop("banach_contraction")
    v263_dict.pop("triton_save_fp32")
    reloaded_cfg = HyperDeltaV26Config.from_dict(v263_dict)
    assert reloaded_cfg.banach_contraction is False and reloaded_cfg.triton_save_fp32 is False
    reloaded = HyperDeltaRTv26(reloaded_cfg).eval()
    reloaded.load_state_dict(v263_model.state_dict(), strict=True)
    with torch.no_grad():
        assert float((v263_model(ids_stream).logits - reloaded(ids_stream).logits).abs().max().item()) == 0.0


def test_v264_no_dw_conv_res_std_spectral_init_custom_242_and_fp32_qk_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify v2.6.4 Fix #2 & Fix #4: --no-dw-conv, single-pass res_std, spectral/default gate init, 2+4+2 split, and unconditional fp32 QK-norm + triton_save_fp32."""
    # 1. --no-dw-conv removes dw_conv/conv_norm & scales res_std by single-pass depth (not L_pre + L_core*T + L_coda)
    torch.manual_seed(2641)
    m_nodw = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=128, n_heads=4, d_ff=256,
            n_prelude_layers=1, n_core_layers=10, n_coda_layers=1,
            attn_mode="pure_delta", thinking_steps=4, use_dw_conv=False, banach_contraction=True,
        )
    )
    torch.manual_seed(2641)
    m_leg = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=128, n_heads=4, d_ff=256,
            n_prelude_layers=1, n_core_layers=10, n_coda_layers=1,
            attn_mode="pure_delta", thinking_steps=4, use_dw_conv=True, banach_contraction=False,
        )
    )
    for blk in (*m_nodw.prelude_blocks, *m_nodw.core_blocks, *m_nodw.coda_blocks):
        assert blk.dw_conv is None and blk.conv_norm is None
    std_nodw = float(m_nodw.core_blocks[0].o_proj.weight.std().item())
    std_leg = float(m_leg.core_blocks[0].o_proj.weight.std().item())
    expected_nodw = 0.02 / math.sqrt(2.0 * 12.0)  # ~0.004082
    expected_leg = 0.02 / math.sqrt(2.0 * 42.0)   # ~0.002182
    assert abs(std_nodw - expected_nodw) / expected_nodw < 0.08
    assert abs(std_leg - expected_leg) / expected_leg < 0.08
    assert std_nodw > 1.6 * std_leg

    # 2. All 3 delta_gate_init modes ("long_overwrite", "spectral", "default") on both HyperDelta & VanillaGDN
    for mode, exp_a0, exp_b_last in (("long_overwrite", 1.5, 0.5), ("spectral", 1.0, 1.6), ("default", 2.0, 0.0)):
        mh = HyperDeltaRTv26(
            HyperDeltaV26Config(
                vocab_size=64, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=1, n_core_layers=1, n_coda_layers=1,
                attn_mode="pure_delta", delta_gate_init=mode,
            )
        )
        bias_h = mh.core_blocks[0].delta_gate_proj.bias
        assert float(bias_h[0].item()) == pytest.approx(exp_a0, abs=1e-5)
        assert float(bias_h[-1].item()) == pytest.approx(exp_b_last, abs=1e-5)

        mg = VanillaGDN(
            VanillaGDNConfig(
                vocab_size=64, d_model=64, n_heads=4, d_ff=128, n_layers=2, delta_gate_init=mode
            )
        )
        bias_g = mg.blocks[0].delta_gate_proj.bias
        assert float(bias_g[0].item()) == pytest.approx(exp_a0, abs=1e-5)
        assert float(bias_g[-1].item()) == pytest.approx(exp_b_last, abs=1e-5)

    # 3. Custom 2+4+2 split via build_matched_model @ 38M + reclaimed FFN width when use_dw_conv=False
    V = 100_352
    m_242_dw = build_matched_model(
        "hyperdelta_v26", vocab_size=V, target_params=38_000_000, d_model=256, n_heads=4, d_emb=None,
        attn_mode="pure_delta", use_dw_conv=True, n_prelude_layers=2, n_core_layers=4, n_coda_layers=2,
    )
    m_242_nodw = build_matched_model(
        "hyperdelta_v26", vocab_size=V, target_params=38_000_000, d_model=256, n_heads=4, d_emb=None,
        attn_mode="pure_delta", use_dw_conv=False, banach_contraction=True, delta_gate_init="spectral",
        triton_save_fp32=True, n_prelude_layers=2, n_core_layers=4, n_coda_layers=2,
    )
    assert isinstance(m_242_nodw, HyperDeltaRTv26)
    assert (m_242_nodw.n_prelude_layers, m_242_nodw.n_core_layers, m_242_nodw.n_coda_layers) == (2, 4, 2)
    assert m_242_nodw.matched_spec["n_layers"] == 8
    assert m_242_nodw.matched_spec["d_ff"] >= m_242_dw.matched_spec["d_ff"]
    c_242 = count_parameters(m_242_nodw)
    assert abs(c_242["total"] - 38_000_000) / 38_000_000.0 <= 0.002

    # Also verify #152 C2b <=50M champion (49M, d=512, d_emb=256, H=4, dh=128, 2+4+2) matches GDN+- 49M L=8!
    m_c2b = build_matched_model(
        "hyperdelta_v26", vocab_size=V, target_params=49_000_000, d_model=512, n_heads=4, d_emb=256,
        attn_mode="pure_delta", use_dw_conv=False, banach_contraction=True, delta_gate_init="spectral",
        triton_save_fp32=True, n_prelude_layers=2, n_core_layers=4, n_coda_layers=2,
    )
    m_gdn49 = build_matched_model(
        "vanilla_gdn_pm", vocab_size=V, target_params=49_000_000, d_model=512, n_heads=4, n_layers=8, d_emb=256,
    )
    c_c2b, c_g49 = count_parameters(m_c2b), count_parameters(m_gdn49)
    assert c_c2b["total"] <= 50_000_000 and c_c2b["embed"] == c_g49["embed"]
    assert abs(c_c2b["total"] - c_g49["total"]) / float(c_g49["total"]) <= 0.003
    del m_c2b, m_gdn49

    # Conflicting n_layers vs explicit 2+4+2 MUST raise ValueError
    with pytest.raises(ValueError, match="conflicts with"):
        build_matched_model(
            "hyperdelta_v26", vocab_size=256, target_params=400_000, d_model=64, n_heads=4, n_layers=10,
            d_emb=None, attn_mode="pure_delta", n_prelude_layers=2, n_core_layers=4, n_coda_layers=2,
        )

    # 4. P1 fix: Unconditional fp32 QK-norm (exact ||k||_2 == 1.0000000 in BOTH bf16 training & eval) + triton_save_fp32 plumbing
    import src.models.hyper_delta_v26 as hd_mod
    import experiments.statebench.baselines as base_mod

    orig_hd_scan = hd_mod.triton_h_deltascan_v26
    orig_base_scan = base_mod.triton_h_deltascan_v26
    captured: List[Dict[str, Any]] = []

    def _spy_hd_scan(q, k, v, log_a, beta, **kw):
        k_norm_err = float((k.norm(dim=-1) - 1.0).abs().max().item())
        captured.append({"src": "hd", "q_dtype": q.dtype, "k_dtype": k.dtype, "k_norm_err": k_norm_err, "save_bf16": kw.get("save_bf16")})
        return orig_hd_scan(q, k, v, log_a, beta, **kw)

    def _spy_base_scan(q, k, v, log_a, beta, **kw):
        k_norm_err = float((k.norm(dim=-1) - 1.0).abs().max().item())
        captured.append({"src": "gdn", "q_dtype": q.dtype, "k_dtype": k.dtype, "k_norm_err": k_norm_err, "save_bf16": kw.get("save_bf16")})
        return orig_base_scan(q, k, v, log_a, beta, **kw)

    monkeypatch.setattr(hd_mod, "triton_h_deltascan_v26", _spy_hd_scan)
    monkeypatch.setattr(base_mod, "triton_h_deltascan_v26", _spy_base_scan)

    for save_fp32 in (False, True):
        captured.clear()
        blk_hd = HyperDeltaRTv26(
            HyperDeltaV26Config(
                vocab_size=64, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=0, n_core_layers=1, n_coda_layers=0,
                attn_mode="pure_delta", chunk_size=16, triton_save_fp32=save_fp32,
            )
        ).core_blocks[0].to(dtype=torch.bfloat16)
        blk_gdn = VanillaGDN(
            VanillaGDNConfig(
                vocab_size=64, d_model=64, n_heads=4, d_ff=128, n_layers=1, chunk_size=16, triton_save_fp32=save_fp32
            )
        ).blocks[0].to(dtype=torch.bfloat16)

        x_bf16 = torch.randn(1, 24, 64, dtype=torch.bfloat16, requires_grad=True)
        # Training (grad enabled) AND eval (no_grad) MUST BOTH produce strict fp32 q, k with ||k||_2 == 1.0000000!
        blk_hd.train()
        blk_gdn.train()
        blk_hd(x_bf16).float().sum().backward()
        blk_gdn(x_bf16.detach().requires_grad_(True)).float().sum().backward()
        blk_hd.eval()
        blk_gdn.eval()
        with torch.no_grad():
            blk_hd(x_bf16.detach())
            blk_gdn(x_bf16.detach())

        assert len(captured) == 4
        expected_save_bf16 = False if save_fp32 else None
        for rec in captured:
            assert rec["q_dtype"] == torch.float32 and rec["k_dtype"] == torch.float32
            assert rec["k_norm_err"] < 1e-6, f"Expected exact fp32 ||k||_2==1, got err={rec['k_norm_err']:.2e}"
            assert rec["save_bf16"] is expected_save_bf16


def test_v265_prelude_dw_conv_only_pre0_res_std_streaming_and_legacy_compat() -> None:
    """Verify #227 v2.6.5: prelude_dw_conv=True enables res_std-scaled dw_conv ONLY on prelude_blocks[0], exact T=1,4,8 streaming parity <=1e-5, and legacy compat."""
    # 1. With use_dw_conv=False + prelude_dw_conv=True on 2+4+2 (and 1+6+1): ONLY prelude_blocks[0] has dw_conv, initialized at res_std!
    torch.manual_seed(2650)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=256,
        n_heads=4,
        d_ff=512,
        n_prelude_layers=2,
        n_core_layers=4,
        n_coda_layers=2,
        attn_mode="pure_delta",
        chunk_size=16,
        thinking_steps=4,
        banach_contraction=True,
        use_dw_conv=False,
        prelude_dw_conv=True,
    )
    m = HyperDeltaRTv26(cfg)
    assert m.prelude_dw_conv is True and m.use_dw_conv is False
    assert m.prelude_blocks[0].dw_conv is not None and m.prelude_blocks[0].conv_norm is not None
    assert m.prelude_blocks[1].dw_conv is None and m.prelude_blocks[1].conv_norm is None
    for blk in (*m.core_blocks, *m.coda_blocks):
        assert blk.dw_conv is None and blk.conv_norm is None

    # Exact res_std init scale (NOT 0.02!) on prelude_blocks[0].dw_conv.conv.weight
    expected_res_std = 0.02 / math.sqrt(2.0 * 8.0)  # 0.00500 (single-pass depth = 2+4+2 = 8)
    emp_dw_std = float(m.prelude_blocks[0].dw_conv.conv.weight.std().item())
    assert abs(emp_dw_std - expected_res_std) / expected_res_std < 0.12, (
        f"Expected pre0.dw_conv std ~ res_std={expected_res_std:.5f}, got {emp_dw_std:.5f}"
    )
    assert emp_dw_std < 0.01, f"pre0.dw_conv must NOT use legacy std=0.02, got {emp_dw_std:.5f}"
    assert m.prelude_blocks[0].dw_conv.conv.bias is not None
    assert float(m.prelude_blocks[0].dw_conv.conv.bias.abs().max().item()) == 0.0
    # v2.6.5 #245 safeguard: inject_proj also initialized at res_std (NOT 0.02) -> s_1(0) < 0.25!
    assert m.inject_proj is not None
    emp_inj_std = float(m.inject_proj.weight.std().item())
    assert abs(emp_inj_std - expected_res_std) / expected_res_std < 0.08, (
        f"Expected v2.6.5 inject_proj std ~ res_std={expected_res_std:.5f}, got {emp_inj_std:.5f}"
    )
    s1_inj_256 = float(torch.linalg.svdvals(m.inject_proj.weight.float())[0].item())
    assert s1_inj_256 < 0.25, f"Expected v2.6.5 inject_proj s_1(0) < 0.25, got {s1_inj_256:.4f}"

    # Verify wide+deep d=512 2+8+2 s_1(0) < 0.25 & live step-0 CE grad g_inj > 0.1
    torch.manual_seed(2651)
    m_wd = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=512, n_heads=4, d_ff=408,
            n_prelude_layers=2, n_core_layers=8, n_coda_layers=2,
            attn_mode="pure_delta", chunk_size=16, thinking_steps=4,
            banach_contraction=True, use_dw_conv=False, prelude_dw_conv=True,
        )
    )
    assert m_wd.inject_proj is not None
    s1_wd = float(torch.linalg.svdvals(m_wd.inject_proj.weight.float())[0].item())
    assert s1_wd < 0.25, f"Wide+deep d=512 2+8+2 s_1(0)={s1_wd:.4f} >= 0.25"
    m_wd.train()
    x_wd = torch.randint(0, 96, (2, 16))
    y_wd = torch.randint(0, 96, (2, 16))
    F.cross_entropy(m_wd(x_wd, num_steps=4).logits.reshape(-1, 96), y_wd.reshape(-1)).backward()
    g_inj_wd = float(m_wd.inject_proj.weight.grad.norm().item())
    assert g_inj_wd > 0.1, f"Expected live g_inj > 0.1 at step 0, got {g_inj_wd:.4f}"
    del m_wd

    # 2. Exact parallel == streaming parity <= 1e-5 across T in {1, 4, 8} + heterogeneous conv_state carry!
    m.eval()
    ids = torch.randint(0, 96, (1, 39))
    with torch.no_grad():
        for T in (1, 4, 8):
            par = m(ids, num_steps=T)
            streamed = m.forward_streaming(ids, chunk_size=13, num_steps=T, return_state=True)
            diff = float((par.logits - streamed.logits).abs().max().item())
            assert diff <= 1e-5, f"v2.6.5 prelude_dw_conv stream mismatch (T={T}): {diff:.2e}"
            st = streamed.metrics["stream_state"]
            assert st.prelude_states[0].conv_state is not None
            assert st.prelude_states[1].conv_state is None
            assert all(cs.conv_state is None for pass_s in st.core_states for cs in pass_s)
            assert all(cs.conv_state is None for cs in st.coda_states)

    # 3. Clean gradient flow to pre0.dw_conv + iso-param matching via build_matched_model @ 49M (1+6+1)
    m.train()
    m.zero_grad()
    m(ids, num_steps=2).logits.pow(2).mean().backward()
    assert m.prelude_blocks[0].dw_conv.conv.weight.grad is not None
    assert float(m.prelude_blocks[0].dw_conv.conv.weight.grad.abs().max().item()) > 0.0

    m49 = build_matched_model(
        "hyperdelta_v26", vocab_size=100_352, target_params=49_000_000, d_model=512, n_heads=4, d_emb=256,
        attn_mode="pure_delta", banach_contraction=True, use_dw_conv=False, prelude_dw_conv=True,
        n_prelude_layers=1, n_core_layers=6, n_coda_layers=1,
    )
    assert isinstance(m49, HyperDeltaRTv26)
    assert m49.matched_spec["prelude_dw_conv"] is True
    assert m49.prelude_blocks[0].dw_conv is not None
    assert all(b.dw_conv is None for b in (*m49.core_blocks, *m49.coda_blocks))
    c49 = count_parameters(m49)
    assert abs(c49["total"] - 49_000_000) / 49_000_000.0 <= 0.002
    del m49

    # 4. Exact backwards compatibility: v2.6.4 serialized dict (missing prelude_dw_conv) loads bit-identically with prelude_dw_conv=False!
    v264_cfg = HyperDeltaV26Config(
        vocab_size=96, d_model=64, n_heads=4, d_ff=128,
        n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
        attn_mode="pure_delta", chunk_size=16, thinking_steps=2,
        banach_contraction=True, use_dw_conv=False,
    )
    assert v264_cfg.prelude_dw_conv is False
    v264_m = HyperDeltaRTv26(v264_cfg).eval()
    assert v264_m.inject_proj is not None
    assert abs(float(v264_m.inject_proj.weight.std().item()) - 0.02) < 0.004  # Legacy v2.6.4 init stays 0.02!
    v264_dict = v264_cfg.to_dict()
    v264_dict.pop("prelude_dw_conv")
    loaded_cfg = HyperDeltaV26Config.from_dict(v264_dict)
    assert loaded_cfg.prelude_dw_conv is False
    reloaded = HyperDeltaRTv26(loaded_cfg).eval()
    reloaded.load_state_dict(v264_m.state_dict(), strict=True)
    with torch.no_grad():
        assert float((v264_m(ids).logits - reloaded(ids).logits).abs().max().item()) == 0.0


def test_v27_rank2_multi_householder_so_rotation_3cycle_parity_causality_and_iso_param() -> None:
    """Verify #287 v2.7 Rank-2 Multi-Householder: SO(d) 90-deg rotation & 3-cycle, 0 extra S bytes, par==stream==1tok <=1e-5, causality, 12+0+0 & 10+2+0, iso-param, legacy compat."""
    from experiments.statebench.kernels.triton_h_deltascan_v26 import triton_h_deltascan_v26

    # 1. Mathematical proof: k=2 interleaved reflections represent exact det=+1 90-deg SO(2) rotation & 3-cycle in 1 token!
    # (Impossible for ANY k=1 Householder reflection I - beta*k*k^T, whose det = 1 - beta can only be +1 when beta=0 => I!)
    dh = 4
    S0 = torch.eye(dh, dtype=torch.float32).view(1, 1, dh, dh)
    v_zero = torch.zeros((1, 1, 2, dh), dtype=torch.float32)
    la_zero = torch.zeros((1, 1, 2), dtype=torch.float32)
    beta_two = torch.full((1, 1, 2), 2.0, dtype=torch.float32)

    # 1a. Exact 90-degree SO(2) planar rotation in coordinates (0, 1): k1 = e0, k2 = (e0 + e1)/sqrt(2)
    k_rot = torch.zeros((1, 1, 2, dh), dtype=torch.float32)
    k_rot[0, 0, 0, 0] = 1.0
    k_rot[0, 0, 1, 0] = math.cos(math.pi / 4.0)
    k_rot[0, 0, 1, 1] = math.sin(math.pi / 4.0)
    _, S_rot, _ = triton_h_deltascan_v26(
        k_rot, k_rot, v_zero, la_zero, beta_two, init_state=S0, return_final_state=True, use_triton=False
    )
    assert S_rot is not None
    R = S_rot[0, 0]  # S_1 = (I - 2 k2 k2^T)(I - 2 k1 k1^T) S_0
    assert float(torch.linalg.det(R).item()) == pytest.approx(1.0, abs=1e-5)
    assert float((R @ R.T - torch.eye(dh)).abs().max().item()) <= 1e-5
    # Exact 90-deg rotation: R^2 has -I on (0,1), R^4 == I, and R != I!
    assert float((R[:2, :2] @ R[:2, :2] + torch.eye(2)).abs().max().item()) <= 1e-5
    assert float((R @ R @ R @ R - torch.eye(dh)).abs().max().item()) <= 1e-5

    # 1b. Exact 3-cycle permutation (0 -> 1 -> 2 -> 0), det=+1, order 3:
    k_cyc = torch.zeros((1, 1, 2, dh), dtype=torch.float32)
    s2 = 1.0 / math.sqrt(2.0)
    k_cyc[0, 0, 0, 0], k_cyc[0, 0, 0, 1] = s2, -s2
    k_cyc[0, 0, 1, 1], k_cyc[0, 0, 1, 2] = s2, -s2
    _, S_cyc, _ = triton_h_deltascan_v26(
        k_cyc, k_cyc, v_zero, la_zero, beta_two, init_state=S0, return_final_state=True, use_triton=False
    )
    assert S_cyc is not None
    P3 = S_cyc[0, 0]
    assert float(torch.linalg.det(P3).item()) == pytest.approx(1.0, abs=1e-5)
    assert float((P3 - torch.eye(dh)).abs().max().item()) > 0.5
    assert float((P3 @ P3 @ P3 - torch.eye(dh)).abs().max().item()) <= 1e-5

    # 2. Exact 0 extra recurrent state S bytes (delta_state identical; total state identical when qkv_conv=0)
    torch.manual_seed(2700)
    m_k1_nc = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=64, n_heads=4, d_ff=128,
            n_prelude_layers=4, n_core_layers=0, n_coda_layers=0,
            attn_mode="pure_delta", chunk_size=16, n_householder=1,
            use_dw_conv=False, prelude_dw_conv=True, delta_qkv_conv_kernel=0,
        )
    ).eval()
    m_k2_nc = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=64, n_heads=4, d_ff=128,
            n_prelude_layers=4, n_core_layers=0, n_coda_layers=0,
            attn_mode="pure_delta", chunk_size=16, n_householder=2,
            use_dw_conv=False, prelude_dw_conv=True, delta_qkv_conv_kernel=0,
        )
    ).eval()
    ids = torch.randint(0, 96, (1, 35))
    with torch.no_grad():
        st1 = m_k1_nc.forward_streaming(ids, chunk_size=11, return_state=True).metrics["stream_state"]
        st2 = m_k2_nc.forward_streaming(ids, chunk_size=11, return_state=True).metrics["stream_state"]
        assert st1.delta_state_shape == st2.delta_state_shape
        assert st1.memory_bytes() == st2.memory_bytes()  # Strictly 0 extra state bytes!

    # 3. Verify 12+0+0 (n_core=0, 0 recurrence params) AND 10+2+0 (T=4 Banach) AND delta_veto:
    #    par == chunked streaming == 1-token streaming decode (<= 1e-5 fp32, finite bf16) + strict causality (0.00e+00)!
    for label, cfg_k2, test_Ts in (
        (
            "untied_4+0+0",
            HyperDeltaV26Config(
                vocab_size=96, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=4, n_core_layers=0, n_coda_layers=0,
                attn_mode="pure_delta", chunk_size=16, n_householder=2,
                use_dw_conv=False, prelude_dw_conv=True, delta_qkv_conv_kernel=4,
            ),
            (1,),
        ),
        (
            "coda_core_2+2+0",
            HyperDeltaV26Config(
                vocab_size=96, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=2, n_core_layers=2, n_coda_layers=0,
                attn_mode="pure_delta", chunk_size=16, n_householder=2,
                thinking_steps=4, banach_contraction=True,
                use_dw_conv=False, prelude_dw_conv=True, delta_qkv_conv_kernel=4,
            ),
            (1, 4),
        ),
        (
            "delta_veto_k2",
            HyperDeltaV26Config(
                vocab_size=96, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=1, n_core_layers=1, n_coda_layers=1,
                attn_mode="delta_veto", window_size=16, chunk_size=16, n_householder=2,
                use_dw_conv=False, prelude_dw_conv=True, delta_qkv_conv_kernel=4,
            ),
            (1, 2),
        ),
    ):
        torch.manual_seed(2701)
        m = HyperDeltaRTv26(cfg_k2).eval()
        if cfg_k2.n_core_layers == 0:
            assert m.inject_proj is None and m.recur_gate is None and m.gate_norm is None
            assert m.supports_variable_steps is False
        with torch.no_grad():
            for T in test_Ts:
                par = m(ids, num_steps=T)
                st_chunk = m.forward_streaming(ids, chunk_size=13, num_steps=T, return_state=True)
                st_1tok = m.forward_streaming(ids, chunk_size=1, num_steps=T)
                diff_c = float((par.logits - st_chunk.logits).abs().max().item())
                diff_1 = float((par.logits - st_1tok.logits).abs().max().item())
                assert diff_c <= 1e-5, f"{label} T={T} chunk stream mismatch: {diff_c:.2e}"
                assert diff_1 <= 1e-5, f"{label} T={T} 1-tok decode mismatch: {diff_1:.2e}"
                # Strict fp32 delta_state with identical shape to k=1
                ss = st_chunk.metrics["stream_state"]
                for blk_st in ss.prelude_states:
                    assert blk_st.delta_state is not None and blk_st.delta_state.dtype == torch.float32
                # Strict causality: corrupting suffix token 20 MUST NOT affect positions < 20!
                ids_mod = ids.clone()
                ids_mod[0, 20] = (ids_mod[0, 20] + 7) % 96
                par_mod = m(ids_mod, num_steps=T)
                assert float((par.logits[:, :20] - par_mod.logits[:, :20]).abs().max().item()) == 0.0

        # Backward gradient flow on ALL parameters + bf16 finite check
        m.train()
        m.zero_grad()
        out = m(ids, num_steps=test_Ts[-1])
        out.logits.pow(2).mean().backward()
        for pname, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{label} bad grad on {pname}"
            assert float(p.grad.abs().max().item()) > 0.0, f"{label} zero grad on {pname}"

        m_bf16 = HyperDeltaRTv26(cfg_k2).to(dtype=torch.bfloat16).eval()
        with torch.no_grad():
            o_bf_par = m_bf16(ids, num_steps=test_Ts[0]).logits
            o_bf_1t = m_bf16.forward_streaming(ids, chunk_size=1, num_steps=test_Ts[0]).logits
            assert torch.isfinite(o_bf_par).all() and torch.isfinite(o_bf_1t).all()

    # 4. Exact iso-parameter matching (<= 0.2%) at 38.03M (d=256, 12+0+0 & 10+2+0) and 49.90M (d=512, d_emb=128, 12+0+0)!
    V = 100_352
    for target, dm, demb, pre, core, coda in (
        (38_030_000, 256, None, 12, 0, 0),
        (38_030_000, 256, None, 10, 2, 0),
        (49_900_000, 512, 128, 12, 0, 0),
    ):
        mv = build_matched_model(
            "hyperdelta_v26", vocab_size=V, target_params=target,
            d_model=dm, n_heads=4, d_emb=demb, attn_mode="pure_delta",
            n_householder=2, banach_contraction=True, use_dw_conv=False, prelude_dw_conv=True,
            n_prelude_layers=pre, n_core_layers=core, n_coda_layers=coda,
        )
        assert isinstance(mv, HyperDeltaRTv26)
        assert mv.n_householder == 2 and mv.matched_spec["n_householder"] == 2
        assert (mv.n_prelude_layers, mv.n_core_layers, mv.n_coda_layers) == (pre, core, coda)
        c = count_parameters(mv)
        assert abs(c["total"] - target) / float(target) <= 0.002, f"Iso-param mismatch: {c['total']} vs {target}"
        del mv

    # 5. Legacy v2.6.5 backwards compatibility (missing n_householder defaults to 1, bit-identical!)
    leg_cfg = HyperDeltaV26Config(
        vocab_size=96, d_model=64, n_heads=4, d_ff=128,
        n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
        attn_mode="pure_delta", chunk_size=16, banach_contraction=True,
        use_dw_conv=False, prelude_dw_conv=True,
    )
    leg_m = HyperDeltaRTv26(leg_cfg).eval()
    leg_d = leg_cfg.to_dict()
    leg_d.pop("n_householder")
    reloaded_cfg = HyperDeltaV26Config.from_dict(leg_d)
    assert reloaded_cfg.n_householder == 1
    rel_m = HyperDeltaRTv26(reloaded_cfg).eval()
    rel_m.load_state_dict(leg_m.state_dict(), strict=True)
    with torch.no_grad():
        assert float((leg_m(ids).logits - rel_m(ids).logits).abs().max().item()) == 0.0


def test_v271_sparse_b1_bias_and_selective_householder_layers() -> None:
    """Verify #327 v2.7.1 Surgical Cure: sparse b1_bias_init, layer-selective householder_layers, parity, iso-param, JSON/legacy compat."""
    import json
    from src.models.hyper_delta_v26 import long_overwrite_gate_biases

    # 1. Exact layer-selective k=1/k=2 placement on 12+0+0 (L4..L9 k=2, L0..L3 & L10..L11 k=1) + exact b_0 vs b_1 gate biases!
    torch.manual_seed(2710)
    cfg12 = HyperDeltaV26Config(
        vocab_size=96, d_model=64, n_heads=4, d_ff=128,
        n_prelude_layers=12, n_core_layers=0, n_coda_layers=0,
        attn_mode="pure_delta", chunk_size=16,
        n_householder=2, b1_bias_init=-2.5, householder_layers="4,5,6,7,8,9",
        delta_gate_init="long_overwrite", use_dw_conv=False, prelude_dw_conv=True,
    )
    assert cfg12.householder_layers == (4, 5, 6, 7, 8, 9)
    assert cfg12.b1_bias_init == pytest.approx(-2.5)
    m12 = HyperDeltaRTv26(cfg12).eval()
    exp_a, exp_b0 = long_overwrite_gate_biases(4)
    H, d = 4, 64
    for idx, blk in enumerate(m12.prelude_blocks):
        if idx in (4, 5, 6, 7, 8, 9):
            assert blk.n_householder == 2
            assert blk.delta_qkv_proj.out_features == 5 * d
            assert blk.delta_gate_proj.out_features == 3 * H
            bias = blk.delta_gate_proj.bias.detach()
            assert torch.allclose(bias[:H], exp_a, atol=1e-6)
            assert torch.allclose(bias[H : 2 * H], exp_b0, atol=1e-6)
            assert torch.allclose(bias[2 * H : 3 * H], torch.full((H,), -2.5), atol=1e-6)
            # beta_1(0) = 2 * sigmoid(-2.5) ~= 0.1517
            beta1_0 = float((2.0 * torch.sigmoid(bias[2 * H : 3 * H])).mean().item())
            assert beta1_0 == pytest.approx(2.0 / (1.0 + math.exp(2.5)), abs=1e-5)
        else:
            assert blk.n_householder == 1
            assert blk.delta_qkv_proj.out_features == 3 * d
            assert blk.delta_gate_proj.out_features == 2 * H
            bias = blk.delta_gate_proj.bias.detach()
            assert torch.allclose(bias[:H], exp_a, atol=1e-6)
            assert torch.allclose(bias[H : 2 * H], exp_b0, atol=1e-6)

    # 2. Out-of-range householder_layers raises ValueError
    with pytest.raises(ValueError, match="householder_layers"):
        HyperDeltaV26Config(
            vocab_size=96, d_model=64, n_heads=4, d_ff=128,
            n_prelude_layers=12, n_core_layers=0, n_coda_layers=0,
            attn_mode="pure_delta", n_householder=2, householder_layers=(4, 12),
        )
    with pytest.raises(ValueError, match="householder_layers"):
        HyperDeltaV26Config(
            vocab_size=96, d_model=64, n_heads=4, d_ff=128,
            n_prelude_layers=4, n_core_layers=0, n_coda_layers=0,
            attn_mode="pure_delta", n_householder=2, householder_layers=(-1,),
        )

    # 3. Verify global indexing across prelude + core + coda (1+2+1 with householder_layers=(1, 2))
    cfg_pcc = HyperDeltaV26Config(
        vocab_size=96, d_model=64, n_heads=4, d_ff=128,
        n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
        attn_mode="pure_delta", chunk_size=16, thinking_steps=2,
        banach_contraction=True, use_dw_conv=False, prelude_dw_conv=True,
        n_householder=2, b1_bias_init=-2.5, householder_layers=(1, 2),
    )
    m_pcc = HyperDeltaRTv26(cfg_pcc).eval()
    assert m_pcc.prelude_blocks[0].n_householder == 1
    assert m_pcc.core_blocks[0].n_householder == 2 and m_pcc.core_blocks[1].n_householder == 2
    assert m_pcc.coda_blocks[0].n_householder == 1

    # 4. Exact parallel == chunked streaming == 1-token streaming decode (<= 1e-5 fp32, finite bf16) + strict causality + all grads
    ids = torch.randint(0, 96, (1, 33))
    for label, model_x, T_list in (("12+0+0_L4to9", m12, (1,)), ("1+2+1_core_k2", m_pcc, (1, 2))):
        model_x.eval()
        with torch.no_grad():
            for T in T_list:
                par = model_x(ids, num_steps=T)
                st_chunk = model_x.forward_streaming(ids, chunk_size=11, num_steps=T, return_state=True)
                st_1tok = model_x.forward_streaming(ids, chunk_size=1, num_steps=T)
                diff_c = float((par.logits - st_chunk.logits).abs().max().item())
                diff_1 = float((par.logits - st_1tok.logits).abs().max().item())
                assert diff_c <= 1e-5, f"{label} T={T} chunk stream mismatch: {diff_c:.2e}"
                assert diff_1 <= 1e-5, f"{label} T={T} 1-tok stream mismatch: {diff_1:.2e}"
                # Strict causality: corrupting token 19 must change positions < 19 by 0.00e+00
                ids_mod = ids.clone()
                ids_mod[0, 19] = (ids_mod[0, 19] + 5) % 96
                par_mod = model_x(ids_mod, num_steps=T)
                assert float((par.logits[:, :19] - par_mod.logits[:, :19]).abs().max().item()) == 0.0

        model_x.train()
        model_x.zero_grad()
        model_x(ids, num_steps=T_list[-1]).logits.pow(2).mean().backward()
        for pname, p in model_x.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{label} bad grad on {pname}"
            assert float(p.grad.abs().max().item()) > 0.0, f"{label} zero grad on {pname}"

        m_bf16 = HyperDeltaRTv26(model_x.v26_config).to(dtype=torch.bfloat16).eval()
        with torch.no_grad():
            assert torch.isfinite(m_bf16(ids, num_steps=T_list[0]).logits).all()
            assert torch.isfinite(m_bf16.forward_streaming(ids, chunk_size=1, num_steps=T_list[0]).logits).all()

    # 5. Exact 38.03M iso-param matching (<= 0.2%) + reclaimed FFN width d_ff (~816 > 728 dense k=2!)
    m38 = build_matched_model(
        "hyperdelta_v26", vocab_size=100_352, target_params=38_030_000,
        d_model=256, n_heads=4, d_emb=None, attn_mode="pure_delta",
        n_householder=2, b1_bias_init=-2.5, householder_layers=(4, 5, 6, 7, 8, 9),
        banach_contraction=True, use_dw_conv=False, prelude_dw_conv=True,
        n_prelude_layers=12, n_core_layers=0, n_coda_layers=0,
    )
    assert isinstance(m38, HyperDeltaRTv26)
    c38 = count_parameters(m38)
    assert abs(c38["total"] - 38_030_000) / 38_030_000.0 <= 0.002
    assert m38.matched_spec["d_ff"] > 728  # Reclaims FFN width from dense k=2 (728 -> ~816)!
    assert m38.matched_spec["b1_bias_init"] == pytest.approx(-2.5)
    assert m38.matched_spec["householder_layers"] == [4, 5, 6, 7, 8, 9]
    del m38

    # 6. JSON config round-trip & 0.00e+00 legacy v2.7 checkpoint backwards compatibility
    rt_cfg = HyperDeltaV26Config.from_dict(json.loads(json.dumps(cfg12.to_dict())))
    assert rt_cfg.b1_bias_init == pytest.approx(-2.5)
    assert rt_cfg.householder_layers == (4, 5, 6, 7, 8, 9)

    torch.manual_seed(2719)
    v27_cfg = HyperDeltaV26Config(
        vocab_size=96, d_model=64, n_heads=4, d_ff=128,
        n_prelude_layers=4, n_core_layers=0, n_coda_layers=0,
        attn_mode="pure_delta", chunk_size=16, n_householder=2,
        use_dw_conv=False, prelude_dw_conv=True,
    )
    v27_m = HyperDeltaRTv26(v27_cfg).eval()
    v27_d = v27_cfg.to_dict()
    v27_d.pop("b1_bias_init")
    v27_d.pop("householder_layers")
    v27_loaded_cfg = HyperDeltaV26Config.from_dict(v27_d)
    assert v27_loaded_cfg.b1_bias_init is None and v27_loaded_cfg.householder_layers is None
    v27_rel = HyperDeltaRTv26(v27_loaded_cfg).eval()
    v27_rel.load_state_dict(v27_m.state_dict(), strict=True)
    with torch.no_grad():
        assert float((v27_m(ids).logits - v27_rel(ids).logits).abs().max().item()) == 0.0






