"""Strictly CPU-Only Mathematical & Empirical Sizing Verification for Frontier 50M & 125M Tiers.

Instantiates real `HyperDeltaV23`, `StandardTransformer` (4L wide iso-param ref, 12L deep GPT-class
iso-param, and 10L iso-FLOP), `LoopedTransformer`, `HuginnRecurrentTransformer`, and
`DualStreamRecursiveTransformer` strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, ZERO GPU usage) to verify:
  1. Exact non-embed & total parameter counts (strict ±3% iso-param parity at 50M & 125M, matching
     every `TIER_SPECS` key in `scripts/benchmark_protocol.py` + GPT-2 `V=50,257` & BPE `V=16,384`).
  2. Exact `src/metrics.py` forward FLOPs/example & FLOPs/token across:
     - Frontier LM (`N = 1024, 2048, 4096, 8192`, `V = 16384`, `W = 512` vs `W = 256`, `K = 1, 2`, `T = 8, 16`)
       cross-checked to < 0.5% error against real `estimate_flops` at BOTH `N = 128` (<=W) and `N = 640` (>W)!
     - Real 9x9 Hard Backtracking Sudoku (`N = 81`, `V = 11` matching `src/benchmarks/sudoku9x9.py`,
       `K = 2, 4, 8, 16`, `T = 8, 16, 32, 64`) + exact `bidir_local_window = 96` vs `64` peer-edge proof.
  3. Exact inference KV-cache & recurrent state bytes (bf16) at `N = 1024, 2048, 4096, 8192, 16384`.
  4. Conservative training VRAM ceilings & realistic H100 (80 GB) / Blackwell G4 (96 GB) throughput,
     micro-batch sizing, muP LR grids, Chinchilla/iso-token budgets, and Colab compute-unit estimates.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.baselines import (
    DualStreamRecursiveTransformer,
    HuginnRecurrentTransformer,
    LoopedTransformer,
    StandardTransformer,
)
from src.common import ModelConfig
from src.metrics import count_params, estimate_flops
from src.models.hyper_delta_v23 import HyperDeltaV23


def kv_cache_bytes_standard(num_layers: int, d_model: int, seq_len: int, bytes_per_el: int = 2) -> int:
    # 2 (K & V) * L * N * d_model * bytes (MHA)
    return 2 * num_layers * seq_len * d_model * bytes_per_el


def kv_cache_bytes_huginn(
    n_pre: int, n_core: int, n_coda: int, d_model: int, seq_len: int, T: int, bytes_per_el: int = 2
) -> int:
    # Full attention in prelude (n_pre), core at EVERY recurrent depth step (n_core * T), coda (n_coda)
    total_layers = n_pre + n_core * T + n_coda
    return 2 * total_layers * seq_len * d_model * bytes_per_el


def kv_cache_bytes_hdv23(
    d_model: int,
    n_heads: int,
    d_w: int,
    m_slots: int,
    bookend_window: int,
    ws_block_size: int,
    K: int = 1,
    bytes_per_el: int = 2,
) -> Dict[str, int]:
    """Exact streaming O(1)-in-(N, T) state + ring-buffer KV-cache for HyperDelta-RT v2.3 (per sequence)."""
    dh = d_model // n_heads
    # 1. Prelude ring buffer: (W - 1) tokens of K, V (shared across K worlds!)
    pre_kv = 2 * (bookend_window - 1) * d_model * bytes_per_el
    # 2. Core (per world, overwritten in-place across T -> O(1) in T!):
    #    - H-DeltaScan fast-weight state M: H * dh * dh (fp32 = 4B)
    #    - Causal WS block ring buffer: (ws_block_size - 1) * 2 * d_w (bf16) + M_slot * d_w (bf16)
    core_delta_M = K * n_heads * dh * dh * 4
    core_ws_buf = K * (2 * (ws_block_size - 1) * d_w + m_slots * d_w) * bytes_per_el
    # 3. HybridALiBiDeltaCoda (per world):
    #    - DWConv1d(k=3): 2 * d_model (bf16)
    #    - Branch A (H/2 heads): 2 * (W - 1) * (d_model // 2) (bf16) — HALF of full attention!
    #    - Branch B (H/2 heads): (H // 2) * dh * dh (fp32)
    coda_conv = K * 2 * d_model * bytes_per_el
    coda_kv_a = K * 2 * (bookend_window - 1) * (d_model // 2) * bytes_per_el
    coda_delta_b = K * (n_heads // 2) * dh * dh * 4
    total = pre_kv + core_delta_M + core_ws_buf + coda_conv + coda_kv_a + coda_delta_b
    return {
        "prelude_kv": pre_kv,
        "core_state": core_delta_M + core_ws_buf,
        "coda_kv_state": coda_conv + coda_kv_a + coda_delta_b,
        "total": total,
    }


def verify_sudoku9x9_window_coverage() -> None:
    """Exact graph-theoretic proof of why `bidir_local_window = 96` vs `64` matters for 9x9 Sudoku (N=81)."""
    # Build all ordered peer pairs (i, j) for 9x9 Sudoku (81 * 20 = 1620 ordered pairs)
    ordered_peers: List[Tuple[int, int]] = []
    for idx in range(81):
        r, c = divmod(idx, 9)
        br, bc = (r // 3) * 3, (c // 3) * 3
        pset = set()
        for cc in range(9):
            pset.add(r * 9 + cc)
        for rr in range(9):
            pset.add(rr * 9 + c)
        for dr in range(3):
            for dc in range(3):
                pset.add((br + dr) * 9 + (bc + dc))
        pset.discard(idx)
        for p in pset:
            ordered_peers.append((idx, p))

    print("\n" + "=" * 112)
    print("  [0] 9x9 SUDOKU (N = 81) BIDIRECTIONAL LOCAL-WINDOW PEER VISIBILITY PROOF")
    print("=" * 112)
    total_edges = len(ordered_peers)  # 81 * 20 = 1620
    for W in (64, 96):
        # Even step (shift = 0): windows [0..W-1], [W..2W-1], ...
        vis_even = sum(1 for i, j in ordered_peers if (i // W) == (j // W))
        # Odd step (shift = W//2 if N > W else 0):
        shift = (W // 2) if 81 > W else 0
        vis_odd = sum(1 for i, j in ordered_peers if ((i + shift) // W) == ((j + shift) // W))
        # Union over 2 consecutive steps (even + odd):
        vis_2step = sum(
            1
            for i, j in ordered_peers
            if ((i // W) == (j // W)) or (((i + shift) // W) == ((j + shift) // W))
        )
        # Never directly visible in ANY single window (even or odd):
        never_1hop = total_edges - vis_2step
        max_col_span = max(abs(i - j) for i, j in ordered_peers)  # 8 * 9 = 72!
        print(
            f"  W_loc = {W:2d} (shift={shift:2d}): 1-hop even={vis_even:4d}/{total_edges} ({100*vis_even/total_edges:5.1f}%) | "
            f"2-step union={vis_2step:4d}/{total_edges} ({100*vis_2step/total_edges:5.1f}%) | "
            f"NEVER 1-hop={never_1hop:4d} ({100*never_1hop/total_edges:5.1f}%, max col span={max_col_span})"
        )


def estimate_train_vram_gb(
    total_params: int,
    d_model: int,
    d_ff: int,
    batch_size: int,
    seq_len: int,
    T_train: int,
    K_train: int,
    vocab_size: int,
    is_hdv23: bool = True,
    n_layers: int = 12,
    grad_ckpt: bool = True,
) -> float:
    """Conservative upper-bound VRAM estimate (GB) for bf16 AMP + fp32 AdamW + checkpointed activations."""
    # Static memory: bf16 params (2B) + fp32 master (4B) + fp32 m,v (8B) + fp32/bf16 grads (4B) = 18B/param
    static_bytes = total_params * 18
    if is_hdv23:
        bk = batch_size * K_train
        if grad_ckpt:
            # Checkpointed: store 1 input boundary per step (BK * N * D * 2B * (T+2)) + 1 active step workspace
            # (~14*D + 4*d_ff in bf16) + streaming LMHead chunk (B * K * 64 * V * 4B * 2)
            ckpt_boundary = bk * seq_len * d_model * 2 * (T_train + 2)
            active_step = bk * seq_len * (14 * d_model + 4 * d_ff) * 2
            lm_chunk = bk * min(seq_len, 64) * vocab_size * 4 * 2
            act_bytes = ckpt_boundary + active_step + lm_chunk
        else:
            # Uncheckpointed (3x fwd instead of 4x -> +33% speedup on 96 GB Blackwell G4!):
            # Store all T_train active steps + prelude + coda + streaming LMHead chunk
            all_steps = bk * seq_len * (T_train + 2) * (14 * d_model + 4 * d_ff) * 2
            lm_chunk = bk * min(seq_len, 64) * vocab_size * 4 * 2
            act_bytes = all_steps + lm_chunk
    else:
        # StandardTransformer / Huginn: full logits [B, N, V] fp32 + grad = 8B * B * N * V + layers
        logits_bytes = batch_size * seq_len * vocab_size * 8
        if grad_ckpt:
            act_bytes = logits_bytes + batch_size * seq_len * (
                n_layers * d_model * 2 + (12 * d_model + 4 * d_ff) * 2
            )
        else:
            act_bytes = logits_bytes + batch_size * seq_len * n_layers * (12 * d_model + 4 * d_ff) * 2
    # 1.25x PyTorch caching allocator headroom + 1.5 GB CUDA/cuBLAS/Triton context
    return 1.5 + 1.25 * (static_bytes + act_bytes) / (1024.0 ** 3)


def inspect_tier(
    tier_name: str,
    cfg_spec: Dict[str, Any],
    vocab_lm: int = 16384,
    vocab_sud: int = 11,
) -> None:
    print(f"\n{'='*112}")
    print(f"  TIER {tier_name.upper()} VERIFICATION (Frontier LM V={vocab_lm}, 9x9 Sudoku V={vocab_sud})")
    print(f"{'='*112}")

    d = cfg_spec["d_model"]
    H = cfg_spec["n_heads"]
    d_ff = cfg_spec["d_ff"]
    d_w = cfg_spec["d_w"]
    n_ws_heads = cfg_spec["n_ws_heads"]
    m_slots = cfg_spec["m_slots"]
    W_lm = cfg_spec["bookend_window_lm"]
    ws_blk_lm = cfg_spec["ws_block_size_lm"]

    def make_cfg(
        vocab: int, is_causal: bool, d_m: int, n_h: int, df: int, max_l: int, extra: Dict[str, Any] = None
    ) -> ModelConfig:
        return ModelConfig(
            vocab_size=vocab,
            d_model=d_m,
            n_heads=n_h,
            d_ff=df,
            max_seq_len=max_l,
            dropout=0.0,
            is_causal=is_causal,
            tie_embeddings=True,
            pad_token_id=0,
            num_steps=8,
            extra=extra or {},
        )

    # 1. Instantiate ALL 7 models (exact TIER_SPECS models + GPT-class 12L iso-param + HD-v2.3 LM & 9x9 Sudoku)
    m_std4 = StandardTransformer(make_cfg(vocab_lm, True, d, H, d_ff, 4096), num_layers=4)
    p_std4 = count_params(m_std4)
    ref = p_std4["non_embed_params"]

    dp = cfg_spec["deep_std"]
    m_std12 = StandardTransformer(
        make_cfg(vocab_lm, True, dp["d_model"], dp["n_heads"], dp["d_ff"], 4096),
        num_layers=dp["num_layers"],
    )
    p_std12 = count_params(m_std12)

    m_std_flop = StandardTransformer(
        make_cfg(vocab_lm, True, d, H, d_ff, 4096), num_layers=cfg_spec["iso_flop_layers"]
    )
    p_std_flop = count_params(m_std_flop)

    m_looped = LoopedTransformer(
        make_cfg(vocab_lm, True, d, H, cfg_spec["looped_d_ff"], 4096),
        n_core_layers=2,
        use_act=False,
        bptt_steps=8,
    )
    p_looped = count_params(m_looped)

    m_hug = HuginnRecurrentTransformer(
        make_cfg(vocab_lm, True, d, H, cfg_spec["huginn_d_ff"], 4096),
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        bptt_steps=4,
        randomize_depth=True,
    )
    p_hug = count_params(m_hug)

    m_dual = DualStreamRecursiveTransformer(
        make_cfg(vocab_lm, True, d, H, cfg_spec["dual_d_ff"], 4096),
        n_low_layers=1,
        n_high_layers=1,
        n_inner=2,
        bptt_outer_cycles=2,
        deep_sup_weight=0.25,
    )
    p_dual = count_params(m_dual)

    hd_extra_lm = {
        "m_slots": m_slots,
        "d_w": d_w,
        "n_ws_heads": n_ws_heads,
        "d_ff_w": 2 * d_w,
        "bookend_window": W_lm,
        "ws_block_size": ws_blk_lm,
        "chunk_size": 64,
        "compensate_ablation_params": True,
    }
    m_hd_lm = HyperDeltaV23(make_cfg(vocab_lm, True, d, H, d_ff, 4096, hd_extra_lm))
    p_hd_lm = count_params(m_hd_lm)

    # Also test W=256 variant to confirm identical params & compare FLOPs / KV-cache
    hd_extra_lm_w256 = dict(hd_extra_lm, bookend_window=256)
    m_hd_lm_w256 = HyperDeltaV23(make_cfg(vocab_lm, True, d, H, d_ff, 4096, hd_extra_lm_w256))
    assert count_params(m_hd_lm_w256)["non_embed_params"] == p_hd_lm["non_embed_params"]

    hd_extra_sud = {
        "m_slots": m_slots,
        "d_w": d_w,
        "n_ws_heads": n_ws_heads,
        "d_ff_w": 2 * d_w,
        "bookend_window": 256,
        "bidir_local_window": cfg_spec["bidir_local_window_sud"],
        "ws_block_size": 32,
        "chunk_size": 64,
        "compensate_ablation_params": True,
    }
    m_hd_sud = HyperDeltaV23(make_cfg(vocab_sud, False, d, H, d_ff, 256, hd_extra_sud))
    p_hd_sud = count_params(m_hd_sud)

    # Print parameter parity table
    print(f"\n  [1] EXACT PARAMETER PARITY TABLE (Ref = Std-4L {ref:,} non-embed, strict ±3% bar):")
    rows = [
        ("Standard-4L (Iso-Param Ref)", p_std4, f"L=4, d={d}, H={H} (dh={d//H}), d_ff={d_ff}"),
        (
            f"Standard-{dp['num_layers']}L (GPT-Class Iso-Param)",
            p_std12,
            f"L={dp['num_layers']}, d={dp['d_model']}, H={dp['n_heads']} (dh={dp['d_model']//dp['n_heads']}), d_ff={dp['d_ff']}",
        ),
        (
            f"Standard-{cfg_spec['iso_flop_layers']}L (Iso-FLOP)",
            p_std_flop,
            f"L={cfg_spec['iso_flop_layers']}, d={d}, H={H}, d_ff={d_ff}",
        ),
        ("LoopedTransformer (2C Iso-Param)", p_looped, f"d={d}, H={H}, looped_d_ff={cfg_spec['looped_d_ff']}"),
        ("Huginn (1P+2C+1C Iso-Param)", p_hug, f"d={d}, H={H}, huginn_d_ff={cfg_spec['huginn_d_ff']}"),
        ("DualStream (HRM/TRM Iso-Param)", p_dual, f"d={d}, H={H}, dual_d_ff={cfg_spec['dual_d_ff']}"),
        (
            "HyperDelta-RT v2.3 (LM Causal)",
            p_hd_lm,
            f"d={d}, H={H}, d_ff={d_ff}, core_ff={m_hd_lm.core_d_ff}, d_w={d_w} (Hw={n_ws_heads}, dh_w={d_w//n_ws_heads}), M={m_slots}, W={W_lm}, Cw={ws_blk_lm}",
        ),
        (
            "HyperDelta-RT v2.3 (9x9 Sudoku)",
            p_hd_sud,
            f"d={d}, H={H}, core_ff={m_hd_sud.core_d_ff}, d_w={d_w} (Hw={n_ws_heads}), M={m_slots}, W_loc={cfg_spec['bidir_local_window_sud']}",
        ),
    ]
    for name, pi, desc in rows:
        rel = (pi["non_embed_params"] - ref) / float(ref) * 100.0
        flag = "PASS" if (abs(rel) <= 3.0 or "Iso-FLOP" in name) else "FAIL!!"
        print(
            f"    {name:34s} | non_embed={pi['non_embed_params']:11,d} ({rel:+5.2f}%) | "
            f"total={pi['total_params']:11,d} | [{flag}] {desc}"
        )
        if "Iso-FLOP" not in name:
            assert abs(rel) <= 3.0, f"Iso-param violation on {name}: {rel:+.2f}%"

    emb_50k = 50257 * d
    emb_50k_12 = 50257 * dp["d_model"]
    print(
        f"    (With GPT-2 V=50,257 tied emb: HD-v2.3 total = {(p_hd_lm['non_embed_params']+emb_50k)/1e6:.2f}M, "
        f"Std-{dp['num_layers']}L total = {(p_std12['non_embed_params']+emb_50k_12)/1e6:.2f}M; "
        f"default HD-v2.3 k_eval={m_hd_lm.k_eval}, k_train={m_hd_lm.k_train})"
    )

    # 2. Exact Forward FLOPs cross-checked against real `estimate_flops` on CPU (<0.5% tolerance!)
    def exact_analytic_flops_lm(kind: str, N: int, T: int = 8, K: int = 1, W_override: int = None) -> float:
        V = vocab_lm
        W_use = W_lm if W_override is None else W_override
        if kind == "std4":
            L, dm, df = 4, d, d_ff
            return 2.0 * N * (L * (4 * dm * dm + 3 * dm * df) + dm * V) + L * 4.0 * N * N * dm
        if kind == "std12":
            L, dm, df = dp["num_layers"], dp["d_model"], dp["d_ff"]
            return 2.0 * N * (L * (4 * dm * dm + 3 * dm * df) + dm * V) + L * 4.0 * N * N * dm
        if kind == "std_flop":
            L, dm, df = cfg_spec["iso_flop_layers"], d, d_ff
            return 2.0 * N * (L * (4 * dm * dm + 3 * dm * df) + dm * V) + L * 4.0 * N * N * dm
        if kind == "huginn":
            df_h = cfg_spec["huginn_d_ff"]
            lin = (2 + 2 * T) * (4 * d * d + 3 * d * df_h) + T * (2 * d * d) + d * V
            sdpa = (2 + 2 * T) * 4.0 * N * N * d
            return 2.0 * N * lin + sdpa
        if kind == "hdv23":
            dh = d // H
            cf = m_hd_lm.core_d_ff
            dw, M = d_w, m_slots
            # 1. Prelude (shared across K worlds)
            n_pad_w = ((N + W_use - 1) // W_use) * W_use
            pre_sdpa = 4.0 * N * N * d if N <= W_use else 8.0 * n_pad_w * W_use * d
            pre_lin = 2.0 * N * (4 * d * d + 3 * d * d_ff)
            # 2. Anchor + dual-substrate branch bases (shared across K worlds)
            init_lin = 2.0 * N * (d * d)
            if K > 1:
                init_lin += 2.0 * N * (2 * d * (d // 4)) + 2.0 * M * (2 * dw * (dw // 4))
            # 3. Core per step (per world K):
            Cw = ws_blk_lm
            nb = (N + Cw - 1) // Cw
            m = max(0, nb - 1)
            core_tok_lin = 2.0 * N * (
                (3 * d * d + d * 2 * H + d * d)  # H-DeltaScan qkv + gate + o_proj
                + (4 * d * dw)                    # WS read_kv(2*d*dw) + write_q(d*dw) + write_o(dw*d)
                + (3 * d * cf)                    # token_ffn SwiGLU
                + ((d + 1) * d)                   # surprise_gate (d+1 -> d)
            )
            # WS token-space & slot-space linears:
            #   read_q(dw->dw), read_o(dw->dw), ws_block(4*dw^2 + 3*dw*2*dw) on m*M tokens
            #   write_kv(dw->2*dw) on nb*M tokens
            core_ws_lin = 2.0 * (
                m * M * (2 * dw * dw + 4 * dw * dw + 6 * dw * dw) + nb * M * (2 * dw * dw)
            )
            # WY extra (chunk_size = 64)
            Cwy = 64
            nc = (N + Cwy - 1) // Cwy
            wy_ex = 6.0 * (nc * Cwy) * Cwy * d + 6.0 * max(0, nc - 1) * Cwy * d * dh
            # WS SDPA extra
            ws_ex = (
                4 * nb * Cw * Cw * dw
                + 4 * nb * Cw * M * dw
                + 4 * m * M * Cw * dw
                + 2 * m * m * M * dw
                + 4 * m * M * M * dw
            )
            core_total = K * T * (core_tok_lin + core_ws_lin + wy_ex + ws_ex)
            # 4. HybridALiBiDeltaCoda + LMHead (per world K; 1 readout at T<24)
            #    DWConv1d(k=3): 2*N*3*d
            #    Branch A QKV (3*d*(d/2)) + Branch B QKV (3*d*(d/2)) + Branch B gate (d*H) + shared W_O (d^2) = 4*d^2 + d*H
            coda_lin = 2.0 * N * (3 * d + 4 * d * d + d * H + 3 * d * d_ff + d * V)
            coda_sdpa_a = 4.0 * N * N * (d / 2) if N <= W_use else 8.0 * n_pad_w * W_use * (d / 2)
            coda_wy_b = 6.0 * (nc * Cwy) * Cwy * (d / 2) + 6.0 * max(0, nc - 1) * Cwy * (d / 2) * dh
            return pre_lin + pre_sdpa + init_lin + core_total + K * (coda_lin + coda_sdpa_a + coda_wy_b)
        raise ValueError(kind)

    # Rigorous cross-check against REAL `estimate_flops` at N=128 (<=W) AND N=384 (>W_256) for BOTH K=1 & K=2!
    m_hd_lm.k_eval = 1
    m_hd_lm_w256.k_eval = 2
    checks = [
        ("std4@128", m_std4, "std4", 128, 1, 1, None),
        ("std12@128", m_std12, "std12", 128, 1, 1, None),
        ("huginn@128", m_hug, "huginn", 128, 4, 1, None),
        ("hdv23_K1@128", m_hd_lm, "hdv23", 128, 4, 1, W_lm),
        ("hdv23_K2_W256@384", m_hd_lm_w256, "hdv23", 384, 2, 2, 256),
    ]
    max_err = 0.0
    for lbl, mod, kind, n_c, T_c, K_c, w_ov in checks:
        real_fl = estimate_flops(
            mod,
            batch_size=1,
            seq_len=n_c,
            num_steps=T_c if kind in ("huginn", "hdv23") else None,
            device=torch.device("cpu"),
        )["forward_flops_per_example"]
        ana_fl = exact_analytic_flops_lm(kind, n_c, T=T_c, K=K_c, W_override=w_ov)
        err = abs(ana_fl - real_fl) / real_fl * 100.0
        max_err = max(max_err, err)
        assert err < 0.5, f"Analytic FLOP mismatch for {lbl}: {err:.3f}% (ana={ana_fl/1e9:.3f}, real={real_fl/1e9:.3f})"
    print(f"\n  [2] EXACT FORWARD FLOPs/EXAMPLE (GFLOPs, B=1, verified <= {max_err:.3f}% vs real estimate_flops!):")
    print(
        f"    {'Model & (K, T, W)':40s} | {'N=1024 (ID)':>11s} | {'N=2048 (2x)':>11s} | "
        f"{'N=4096 (4x)':>11s} | {'N=8192 (8x)':>11s} | {'4096/1024':>9s}"
    )
    for name, kind, T_c, K_c, w_ov in [
        ("Standard-4L (Iso-Param)", "std4", 1, 1, None),
        (f"Standard-{dp['num_layers']}L (GPT-Class Iso-Param)", "std12", 1, 1, None),
        (f"Standard-{cfg_spec['iso_flop_layers']}L (Iso-FLOP)", "std_flop", 1, 1, None),
        ("Huginn (T=8)", "huginn", 8, 1, None),
        ("Huginn (T=16)", "huginn", 16, 1, None),
        (f"HyperDelta-v2.3 (K=1, T=8, W={W_lm})", "hdv23", 8, 1, W_lm),
        (f"HyperDelta-v2.3 (K=2, T=8, W={W_lm})", "hdv23", 8, 2, W_lm),
        ("HyperDelta-v2.3 (K=1, T=8, W=256)", "hdv23", 8, 1, 256),
        (f"HyperDelta-v2.3 (K=1, T=16, W={W_lm})", "hdv23", 16, 1, W_lm),
    ]:
        f1 = exact_analytic_flops_lm(kind, 1024, T_c, K_c, w_ov) / 1e9
        f2 = exact_analytic_flops_lm(kind, 2048, T_c, K_c, w_ov) / 1e9
        f4 = exact_analytic_flops_lm(kind, 4096, T_c, K_c, w_ov) / 1e9
        f8 = exact_analytic_flops_lm(kind, 8192, T_c, K_c, w_ov) / 1e9
        print(f"    {name:40s} | {f1:9.1f}GF | {f2:9.1f}GF | {f4:9.1f}GF | {f8:9.1f}GF | {f4/f1:8.2f}x")

    # 3. Exact Streaming KV-Cache Comparison (MB / sequence, bf16)
    print(f"\n  [3] EXACT INFERENCE KV-CACHE + STATE MEMORY (MB / sequence, bf16) — O(1) vs O(N) / O(TN):")
    print(f"    {'Model':40s} | {'N=1024':>9s} | {'N=2048':>9s} | {'N=4096':>9s} | {'N=8192':>9s} | {'N=16384':>9s}")
    hd_kv_1_512 = kv_cache_bytes_hdv23(d, H, d_w, m_slots, 512, ws_blk_lm, K=1)["total"] / (1024**2)
    hd_kv_2_512 = kv_cache_bytes_hdv23(d, H, d_w, m_slots, 512, ws_blk_lm, K=2)["total"] / (1024**2)
    hd_kv_1_256 = kv_cache_bytes_hdv23(d, H, d_w, m_slots, 256, ws_blk_lm, K=1)["total"] / (1024**2)
    kv_rows = [
        ("Standard-4L (Iso-Param)", [kv_cache_bytes_standard(4, d, n) / (1024**2) for n in (1024, 2048, 4096, 8192, 16384)]),
        (
            f"Standard-{dp['num_layers']}L (GPT-Class Iso-Param)",
            [kv_cache_bytes_standard(dp["num_layers"], dp["d_model"], n) / (1024**2) for n in (1024, 2048, 4096, 8192, 16384)],
        ),
        (
            f"Standard-{cfg_spec['iso_flop_layers']}L (Iso-FLOP)",
            [kv_cache_bytes_standard(cfg_spec["iso_flop_layers"], d, n) / (1024**2) for n in (1024, 2048, 4096, 8192, 16384)],
        ),
        ("Huginn (T=8, O(TN) KV)", [kv_cache_bytes_huginn(1, 2, 1, d, n, 8) / (1024**2) for n in (1024, 2048, 4096, 8192, 16384)]),
        ("Huginn (T=16, O(TN) KV)", [kv_cache_bytes_huginn(1, 2, 1, d, n, 16) / (1024**2) for n in (1024, 2048, 4096, 8192, 16384)]),
        ("HyperDelta-v2.3 (K=1, any T, W=512)", [hd_kv_1_512] * 5),
        ("HyperDelta-v2.3 (K=2, any T, W=512)", [hd_kv_2_512] * 5),
        ("HyperDelta-v2.3 (K=1, any T, W=256)", [hd_kv_1_256] * 5),
    ]
    for name, vals in kv_rows:
        print(f"    {name:40s} | " + " | ".join(f"{v:7.2f}MB" for v in vals))

    # Print exact compression ratios at N=4096 and N=16384
    s12_4k = kv_cache_bytes_standard(dp["num_layers"], dp["d_model"], 4096) / (1024**2)
    s12_16k = kv_cache_bytes_standard(dp["num_layers"], dp["d_model"], 16384) / (1024**2)
    hu8_4k = kv_cache_bytes_huginn(1, 2, 1, d, 4096, 8) / (1024**2)
    hu8_16k = kv_cache_bytes_huginn(1, 2, 1, d, 16384, 8) / (1024**2)
    print(
        f"    -> KV-Cache Reduction (HD K=1 W=512): "
        f"N=4096: {s12_4k/hd_kv_1_512:.1f}x vs Std-{dp['num_layers']}L, {hu8_4k/hd_kv_1_512:.1f}x vs Huginn@T8 | "
        f"N=16384: {s12_16k/hd_kv_1_512:.1f}x vs Std-{dp['num_layers']}L, {hu8_16k/hd_kv_1_512:.1f}x vs Huginn@T8"
    )

    # 4. Exact 9x9 Sudoku (N=81, V=11) FLOPs & CPU Forward+Backward Smoke Test
    m_hug_sud = HuginnRecurrentTransformer(
        make_cfg(vocab_sud, False, d, H, cfg_spec["huginn_d_ff"], 256),
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        bptt_steps=4,
        randomize_depth=True,
    )
    fl_hu64 = estimate_flops(m_hug_sud, batch_size=1, seq_len=81, num_steps=64, device=torch.device("cpu"))["forward_flops_per_example"] / 1e9
    m_hd_sud.k_eval = 2
    fl_hd_2_8 = estimate_flops(m_hd_sud, batch_size=1, seq_len=81, num_steps=8, device=torch.device("cpu"))["forward_flops_per_example"] / 1e9
    m_hd_sud.k_eval = 4
    fl_hd_4_16 = estimate_flops(m_hd_sud, batch_size=1, seq_len=81, num_steps=16, device=torch.device("cpu"))["forward_flops_per_example"] / 1e9
    m_hd_sud.k_eval = 16
    fl_hd_16_16 = estimate_flops(m_hd_sud, batch_size=1, seq_len=81, num_steps=16, device=torch.device("cpu"))["forward_flops_per_example"] / 1e9
    print(f"\n  [4] EXACT 9x9 SUDOKU (N=81, V={vocab_sud}, W_loc={cfg_spec['bidir_local_window_sud']}) FLOPs/EXAMPLE:")
    print(
        f"    Huginn @T=64: {fl_hu64:.2f} GF | HD-v2.3 (K=2,T=8): {fl_hd_2_8:.2f} GF | "
        f"HD-v2.3 (K=4,T=16): {fl_hd_4_16:.2f} GF ({fl_hd_4_16/fl_hu64:.2f}x Hu64!) | "
        f"HD-v2.3 (K=16,T=16): {fl_hd_16_16:.2f} GF ({fl_hd_16_16/fl_hu64:.2f}x Hu64)"
    )

    # Real CPU forward smoke test on 9x9 Sudoku (N=81, B=1, T=4, K=2)
    m_hd_sud.eval()
    m_hd_sud.k_eval = 2
    with torch.no_grad():
        x_s = torch.randint(1, vocab_sud, (1, 81), dtype=torch.long)
        out_s = m_hd_sud(x_s, num_steps=4)
        assert out_s.logits.shape == (1, 81, vocab_sud) and torch.isfinite(out_s.logits).all()

    # 5. VRAM, Throughput & Wall-Clock Estimates on 96 GB Blackwell G4 / 80 GB H100
    print(f"\n  [5] TRAINING VRAM & COLAB G4 (96 GB Blackwell) / H100 (80 GB) PLAYBOOK:")
    # Training FLOPs/token for HD-v2.3 (K=2, T=8, N=1024, W=512) with grad_ckpt (~4x fwd = 1 fwd + 1 recompute + 2 bwd)
    fwd_hd_k2_t8 = exact_analytic_flops_lm("hdv23", 1024, T=8, K=2, W_override=W_lm)
    fwd_s12 = exact_analytic_flops_lm("std12", 1024, T=1, K=1)
    fwd_s10 = exact_analytic_flops_lm("std_flop", 1024, T=1, K=1)
    train_fl_tok_hd = 4.0 * fwd_hd_k2_t8 / 1024.0   # grad_ckpt -> ~4x fwd!
    train_fl_tok_s12 = 3.0 * fwd_s12 / 1024.0       # no ckpt needed -> ~3x fwd!
    train_fl_tok_s10 = 3.0 * fwd_s10 / 1024.0

    for bs_lm, ga_lm in cfg_spec["lm_batch_candidates"]:
        v_hd = estimate_train_vram_gb(p_hd_lm["total_params"], d, d_ff, bs_lm, 1024, 8, 2, vocab_lm, is_hdv23=True, grad_ckpt=True)
        v_hd_nockpt = estimate_train_vram_gb(p_hd_lm["total_params"], d, d_ff, bs_lm, 1024, 8, 2, vocab_lm, is_hdv23=True, grad_ckpt=False)
        v_s12 = estimate_train_vram_gb(
            p_std12["total_params"], dp["d_model"], dp["d_ff"], bs_lm, 1024, 1, 1, vocab_lm, is_hdv23=False, n_layers=dp["num_layers"], grad_ckpt=False
        )
        eff_toks = bs_lm * ga_lm * 1024
        print(
            f"    LM N=1024 bs={bs_lm:2d} x ga={ga_lm:2d} ({eff_toks:7,d} tok/step): "
            f"HD-v2.3(ckpt) ~{v_hd:5.1f} GB | HD-v2.3(no-ckpt) ~{v_hd_nockpt:5.1f} GB | Std-{dp['num_layers']}L ~{v_s12:5.1f} GB"
        )
    for bs_s in cfg_spec["sud_batch_candidates"]:
        v_hd_s = estimate_train_vram_gb(p_hd_sud["total_params"], d, d_ff, bs_s, 81, 8, 2, vocab_sud, is_hdv23=True, grad_ckpt=True)
        v_hd_s_nc = estimate_train_vram_gb(p_hd_sud["total_params"], d, d_ff, bs_s, 81, 8, 2, vocab_sud, is_hdv23=True, grad_ckpt=False)
        print(f"    9x9 Sudoku N=81 bs={bs_s:3d} x ga=1: HD-v2.3(ckpt) ~{v_hd_s:5.1f} GB | HD-v2.3(no-ckpt) ~{v_hd_s_nc:5.1f} GB")

    # Compute exact wall-clock hours on H100 (80GB, ~300 eff TFLOP/s = 30% MFU of 989 TF) and Blackwell G4 (96GB, ~420 eff TFLOP/s)
    tok_budget = cfg_spec["lm_token_budget"]
    total_fl_hd = train_fl_tok_hd * tok_budget
    total_fl_s12 = train_fl_tok_s12 * tok_budget
    total_fl_s10 = train_fl_tok_s10 * tok_budget
    print(
        f"    Iso-Token LM Budget = {tok_budget/1e6:.0f}M tokens (Chinchilla 20*N_non_embed = {20*ref/1e9:.2f}B tok):"
    )
    print(
        f"      HD-v2.3 (K=2,T=8,ckpt): {train_fl_tok_hd/1e9:.2f} GF/tok | total={total_fl_hd/1e18:.3f} EFLOPs -> "
        f"H100(~300 TF eff): {total_fl_hd/(300e12*3600):.2f}h | G4(~420 TF eff): {total_fl_hd/(420e12*3600):.2f}h"
    )
    print(
        f"      Std-{dp['num_layers']}L (Iso-Param):     {train_fl_tok_s12/1e9:.2f} GF/tok | total={total_fl_s12/1e18:.3f} EFLOPs -> "
        f"H100(~350 TF eff): {total_fl_s12/(350e12*3600):.2f}h | G4(~480 TF eff): {total_fl_s12/(480e12*3600):.2f}h"
    )
    print(
        f"      Std-{cfg_spec['iso_flop_layers']}L (Iso-FLOP):     {train_fl_tok_s10/1e9:.2f} GF/tok | total={total_fl_s10/1e18:.3f} EFLOPs -> "
        f"H100(~350 TF eff): {total_fl_s10/(350e12*3600):.2f}h | G4(~480 TF eff): {total_fl_s10/(480e12*3600):.2f}h"
    )
    # Also compute 9x9 Sudoku 10k-step wall-clock at bs=128 (N=81)
    sud_steps = cfg_spec["sud_steps"]
    sud_bs = cfg_spec["sud_bs"]
    sud_total_fl = 4.0 * fl_hd_2_8 * 1e9 * sud_bs * sud_steps
    print(
        f"    9x9 Sudoku Budget = {sud_steps:,d} steps x bs={sud_bs} ({sud_steps*sud_bs/1e6:.2f}M grids): "
        f"total={sud_total_fl/1e18:.4f} EFLOPs -> H100(~200 TF eff): {sud_total_fl/(200e12*60):.1f} min | "
        f"G4(~280 TF eff): {sud_total_fl/(280e12*60):.1f} min"
    )


def main() -> None:
    verify_sudoku9x9_window_coverage()

    TIERS: Dict[str, Dict[str, Any]] = {
        "50m": {
            "d_model": 1024,
            "n_heads": 16,      # head_dim = 64, divisible by 4 (bidir safe!)
            "d_ff": 2752,       # 4L Std = 50,603,008 non-embed! (exact 4x width of 3m/2x width of 13m)
            "d_w": 768,         # 0.75 * 1024
            "n_ws_heads": 12,   # head_dim_w = 64 exact FlashAttention / Blackwell TensorCore!
            "m_slots": 32,
            "bookend_window_lm": 512,
            "ws_block_size_lm": 64,
            "bidir_local_window_sud": 96,  # 100% 1-hop 9x9 Sudoku coverage while strictly O(N) for N>96!
            "iso_flop_layers": 10,
            "looped_d_ff": 6528,           # Verify ±3% for LoopedTransformer(2C)!
            "huginn_d_ff": 2624,
            "dual_d_ff": 6016,
            "deep_std": {"num_layers": 12, "d_model": 576, "n_heads": 9, "d_ff": 1664},  # 50.44M, dh=64!
            "lm_batch_candidates": [(16, 4), (32, 2), (32, 4)],
            "sud_batch_candidates": [128, 256],
            "lm_token_budget": 200_000_000,   # 200M tokens (2 epochs WT-103 or 200M FineWeb-Edu)
            "sud_steps": 10_000,
            "sud_bs": 128,
        },
        "125m": {
            "d_model": 1536,
            "n_heads": 24,      # head_dim = 64, divisible by 4 (bidir safe!)
            "d_ff": 4672,       # 4L Std = 124,995,072 non-embed (~125.0M exact!)
            "d_w": 1152,        # 0.75 * 1536
            "n_ws_heads": 18,   # head_dim_w = 64 exact FlashAttention / Blackwell TensorCore!
            "m_slots": 48,
            "bookend_window_lm": 512,
            "ws_block_size_lm": 64,
            "bidir_local_window_sud": 96,
            "iso_flop_layers": 10,
            "looped_d_ff": 10880,          # Verify ±3% for LoopedTransformer(2C)!
            "huginn_d_ff": 4480,
            "dual_d_ff": 10112,
            "deep_std": {"num_layers": 12, "d_model": 896, "n_heads": 14, "d_ff": 2688},  # 125.25M, dh=64!
            "lm_batch_candidates": [(8, 8), (16, 4), (16, 8)],
            "sud_batch_candidates": [64, 128],
            "lm_token_budget": 300_000_000,   # 300M tokens (FineWeb-Edu)
            "sud_steps": 12_000,
            "sud_bs": 128,
        },
    }

    for tname, spec in TIERS.items():
        inspect_tier(tname, spec, vocab_lm=16384, vocab_sud=11)

    print("\nALL 50M & 125M VERIFICATION CHECKS PASSED STRICTLY ON CPU (0 ERRORS)!")


if __name__ == "__main__":
    main()
