"""CPU-Only Mechanistic Autopsy of HyperDelta-RT v2.2 Seed Convergence Variance & S5 T=64 Drift.

Strictly CPU-only (0 GPU usage) and strictly read-only on `src/` and `results/`.
Diagnoses:
  1. Static weight & parameter forensics across s42 vs s137 vs s2025 on:
     - `graph_reasoning` v2 (`11x11` Maze, lr=1e-3)
     - `s5_group` v3.1 (Non-Abelian S_5, lr=3e-4) + `positive_beta_only` (s42)
     - `csp_sudoku` (6x6 Hard, lr=1e-3) as healthy 3/3 convergence control
  2. Runtime activation, Householder spectrum (`1 - beta`), `alpha` retention, `g_t`, `surprise`,
     Coda Branch A vs Branch B contribution norms & ablations, and pre-Coda vs post-Coda accuracy
     across T=1..64 on canonical `dataset_seed=42` splits.
  3. Deep step-by-step `T=1..64` drift forensics & surgical counterfactuals on `s5_group` `s42`
     (both ID L=8 and OOD L=12/L=16).
  4. Step-0 / early-step gradient & signal-to-noise probe on `s5_group` and Maze to identify
     why `s5_group` flatlines at `lr=1e-3` and why `s137/s2025` experience delayed onset.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.benchmark_protocol import load_protocol_splits
from src.common import IGNORE_INDEX, ModelConfig, seed_everything
from src.models.delta_workspace_rt import _unit_sphere_rms
from src.models.hyper_delta_v22 import HybridALiBiDeltaCoda, HyperDeltaV22

import functools
print = functools.partial(print, flush=True)
torch.set_num_threads(8)

CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"
DEVICE = torch.device("cpu")


def load_v22(path: Path) -> Tuple[HyperDeltaV22, Dict[str, Any]]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**blob["model_config"])
    model = HyperDeltaV22(cfg)
    model.load_state_dict(blob["state_dict"], strict=True)
    model.eval()
    return model, blob


def pack_split(ds, pad_id: int = 0, max_n: int = 64):
    recs = ds.records[:max_n]
    n = len(recs)
    Lmax = max(len(r.input_ids) for r in recs)
    inp = torch.full((n, Lmax), pad_id, dtype=torch.long)
    lbl = torch.full((n, Lmax), IGNORE_INDEX, dtype=torch.long)
    msk = torch.zeros((n, Lmax), dtype=torch.bool)
    for i, r in enumerate(recs):
        L = len(r.input_ids)
        inp[i, :L] = torch.tensor(r.input_ids, dtype=torch.long)
        lbl[i, :L] = torch.tensor(r.labels, dtype=torch.long)
        msk[i, :L] = True
    return inp, lbl, msk


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    sup = labels != IGNORE_INDEX
    preds = logits.argmax(dim=-1)
    ok = (preds == labels) & sup
    tok_acc = float(ok.sum().item()) / max(1, int(sup.sum().item()))
    has_sup = sup.any(dim=-1)
    em = float(((ok | (~sup)).all(dim=-1) & has_sup).sum().item()) / max(1, int(has_sup.sum().item()))
    loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=IGNORE_INDEX).item())
    # Logit margins on supervised tokens
    L_sup = logits[sup].float()
    y_sup = labels[sup]
    top2 = L_sup.topk(2, dim=-1).values
    margin_top12 = float((top2[:, 0] - top2[:, 1]).mean().item())
    true_logit = L_sup.gather(-1, y_sup.unsqueeze(-1)).squeeze(-1)
    L_other = L_sup.clone()
    L_other.scatter_(-1, y_sup.unsqueeze(-1), -1e9)
    margin_true = float((true_logit - L_other.max(dim=-1).values).mean().item())
    logit_rms = float(L_sup.pow(2).mean().sqrt().item())
    sat_frac = float((L_sup.abs() > 15.0).float().mean().item())
    return {
        "em": em * 100.0,
        "tok": tok_acc * 100.0,
        "loss": loss,
        "m12": margin_top12,
        "mtrue": margin_true,
        "lrms": logit_rms,
        "sat": sat_frac * 100.0,
    }


def effective_rank(X: torch.Tensor) -> float:
    """Roy-Vetterli Shannon effective rank of 2D matrix [M, D]."""
    Xf = X.float()
    Xf = Xf - Xf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Xf)
    p = s / s.sum().clamp_min(1e-12)
    p = p.clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def static_weight_forensics(name: str, model: HyperDeltaV22) -> Dict[str, Any]:
    d: Dict[str, Any] = {"name": name}
    sh, sw = model.current_sigmas()
    d["sigma_h"] = sh
    d["sigma_W"] = sw

    # Prelude ALiBi slopes
    pa = model.prelude.attn
    if pa.slopes_left_raw is not None:
        d["pre_ml"] = [round(x, 4) for x in F.softplus(pa.slopes_left_raw).tolist()]
    if pa.slopes_right_raw is not None:
        d["pre_mr"] = [round(x, 4) for x in F.softplus(pa.slopes_right_raw).tolist()]

    # Coda ALiBi slopes & Branch A vs B o_proj Frobenius norms
    coda = model.coda
    assert isinstance(coda, HybridALiBiDeltaCoda)
    if coda.slopes_left_raw is not None:
        d["coda_ml"] = [round(x, 4) for x in F.softplus(coda.slopes_left_raw).tolist()]
    if coda.slopes_right_raw is not None:
        d["coda_mr"] = [round(x, 4) for x in F.softplus(coda.slopes_right_raw).tolist()]

    Wo = coda.o_proj.weight.detach().float()  # [d_model, d_model]
    Wo_A = Wo[:, : coda.d_attn]
    Wo_B = Wo[:, coda.d_attn :]
    d["coda_Wo_A"] = float(Wo_A.norm().item())
    d["coda_Wo_B"] = float(Wo_B.norm().item())
    d["coda_Wo_ratio_B_A"] = d["coda_Wo_B"] / max(1e-9, d["coda_Wo_A"])

    # Core H-DeltaScan gate biases & weights
    hds = model.h_delta_scan
    assert hds is not None
    H = hds.n_heads
    gb = hds.gate_proj.bias.detach().float()
    gw = hds.gate_proj.weight.detach().float()
    d["core_a_bias"] = [round(x, 3) for x in gb[:H].tolist()]
    d["core_b_bias"] = [round(x, 3) for x in gb[H:].tolist()]
    d["core_a_wnorm"] = float(gw[:H].norm().item())
    d["core_b_wnorm"] = float(gw[H:].norm().item())
    d["core_hds_o_norm"] = float(hds.o_proj.weight.detach().float().norm().item())
    d["core_anc_norm"] = float(hds.anchor_proj.weight.detach().float().norm().item())

    # Coda Branch B gate biases & weights
    Hb = coda.h_delta
    cgb = coda.delta_gate_proj.bias.detach().float()
    cgw = coda.delta_gate_proj.weight.detach().float()
    d["coda_a_bias"] = [round(x, 3) for x in cgb[:Hb].tolist()]
    d["coda_b_bias"] = [round(x, 3) for x in cgb[Hb:].tolist()]
    d["coda_a_wnorm"] = float(cgw[:Hb].norm().item())
    d["coda_b_wnorm"] = float(cgw[Hb:].norm().item())

    # Surprise gate (step gate g_t)
    sg_b = model.surprise_gate.bias.detach().float()
    sg_w = model.surprise_gate.weight.detach().float()  # [D, D+1]
    d["sg_bias_mean"] = float(sg_b.mean().item())
    d["sg_bias_std"] = float(sg_b.std().item())
    d["sg_w_h_norm"] = float(sg_w[:, :-1].norm().item())
    d["sg_w_s_norm"] = float(sg_w[:, -1].norm().item())
    d["sg_w_s_mean"] = float(sg_w[:, -1].mean().item())

    # Workspace params
    ws = model.workspace
    assert ws is not None and model.W0 is not None
    d["W0_norm"] = float(model.W0.detach().float().norm().item())
    d["W0_erank"] = effective_rank(model.W0.detach())
    d["ws_read_o"] = float(ws.read_o.weight.detach().float().norm().item())
    d["ws_write_o"] = float(ws.write_o.weight.detach().float().norm().item())
    if ws.surprise_gamma is not None:
        sgam = ws.surprise_gamma.detach().float()
        d["ws_sgamma_mean"] = float(sgam.mean().item())
        d["ws_sgamma_min"] = float(sgam.min().item())
        d["ws_sgamma_max"] = float(sgam.max().item())
    if ws.local_decay_raw is not None:
        d["ws_loc_slopes"] = [round(x, 4) for x in F.softplus(ws.local_decay_raw).tolist()]
    if ws.ws_depth_logit is not None:
        gdep = torch.sigmoid(ws.ws_depth_logit.detach().float())
        d["ws_g_depth_mean"] = float(gdep.mean().item())
    if ws.ws_prefix_decay is not None:
        d["ws_pdecay"] = float(torch.sigmoid(ws.ws_prefix_decay.detach().float()).item())

    # Embeddings & Branch generators & Core FFN
    d["emb_norm"] = float(model.tok_emb.weight.detach().float().norm().item())
    d["pre_o_norm"] = float(model.prelude.attn.o_proj.weight.detach().float().norm().item())
    d["core_ffn_norm"] = float(sum(p.detach().float().pow(2).sum().item() for p in model.token_ffn.parameters()) ** 0.5)
    if model.branch_h_2 is not None:
        d["bh_norm"] = float(model.branch_h_2.weight.detach().float().norm().item())
    if model.branch_w_2 is not None:
        d["bw_norm"] = float(model.branch_w_2.weight.detach().float().norm().item())
    return d


@torch.no_grad()
def inspect_runtime_dynamics(
    model: HyperDeltaV22,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    T_max: int = 64,
    K: int = 2,
    probe_Ts: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    detailed_steps: bool = False,
) -> Dict[str, Any]:
    """Exact read-only forward instrumentation of HyperDelta-RT v2.2."""
    B, N = input_ids.shape
    D = model.config.d_model
    H = model.config.n_heads
    vm = attention_mask.to(dtype=torch.bool)
    valid_bool = vm if not vm.all() else None

    emb = model.tok_emb(input_ids)
    x, _ = model.prelude(emb, is_causal=model.config.is_causal, attention_mask=attention_mask)
    x = model.prelude_norm(x)
    if valid_bool is not None:
        x = x * valid_bool.unsqueeze(-1).to(x.dtype)

    h, W_state, W0_step = model._init_parallel_worlds(x, valid_bool, K=K)
    assert model.h_delta_scan is not None and model.workspace is not None
    x_anc_1w = model.h_delta_scan.compute_anchor(x)
    if K > 1:
        x_anc_bk = x_anc_1w.unsqueeze(1).expand(B, K, N, D).reshape(B * K, N, D)
        attn_mask_bk = attention_mask.unsqueeze(1).expand(B, K, N).reshape(B * K, N)
        vm_bk = vm.unsqueeze(1).expand(B, K, N).reshape(B * K, N)
    else:
        x_anc_bk = x_anc_1w
        attn_mask_bk = attention_mask
        vm_bk = vm

    causal_consts = (
        model.workspace.precompute_causal_constants(N, x.device, x.dtype)
        if model.config.is_causal
        else None
    )

    h_hist: Dict[int, torch.Tensor] = {}
    W_hist: Dict[int, torch.Tensor] = {}
    step_logs: Dict[int, Dict[str, Any]] = {}
    probe_set = set(probe_Ts)
    # Also store ref snapshots at 3T/4 for exact H_traj
    ref_needed = {max(1, (3 * t) // 4) for t in probe_Ts if K > 1 and model.use_traj_jsd and t >= model.traj_min_T}

    h_prev_ref8: Optional[torch.Tensor] = None
    W_prev_ref8: Optional[torch.Tensor] = None

    for step in range(1, T_max + 1):
        h_prev = h
        W_prev = W_state

        # Inspect core H-DeltaScan gates directly
        h_in_hds = model.h_delta_scan.pre_norm(h + x_anc_bk)
        gates = model.h_delta_scan.gate_proj(h_in_hds).float()
        alpha_core = torch.sigmoid(gates[..., :H])
        beta_core = model.h_delta_scan.beta_max * torch.sigmoid(gates[..., H:])

        u_mem, surprise, _ = model.h_delta_scan(
            h, x_anc_bk, attention_mask=attn_mask_bk, precomputed_anc=x_anc_bk
        )
        h_mid = h + u_mem

        u_ws, W_next, _ = model.workspace(
            h_mid,
            W_state,
            W0_step,
            surprise=surprise,
            attention_mask=attn_mask_bk,
            causal_consts=causal_consts,
            step_idx=step - 1,
        )
        fused_in = h_mid + u_ws
        u_prop = _unit_sphere_rms(fused_in + model.token_ffn(model.fusion_norm(fused_in)), eps=model.norm_eps)
        h_gn = model.gate_norm(h)
        gate_in = torch.cat([h_gn, surprise.to(h_gn.dtype).unsqueeze(-1)], dim=-1)
        g = torch.sigmoid(model.surprise_gate(gate_in))
        h_next = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=model.norm_eps)
        if valid_bool is not None:
            h_next = h_next * vm_bk.unsqueeze(-1).to(h_next.dtype)

        h = h_next
        W_state = W_next

        if step == 8:
            h_prev_ref8 = h.detach().clone()
            W_prev_ref8 = W_state.detach().clone()

        if step in probe_set or step in ref_needed:
            h_hist[step] = h.detach().clone()

        if step in probe_set or (detailed_steps and step in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)):
            # Compute velocity, drift, gate stats on valid tokens of World 0
            h0 = h.view(B, K, N, D)[:, 0]
            hp0 = h_prev.view(B, K, N, D)[:, 0]
            h_vel = float(((h0 - hp0).norm(dim=-1) / hp0.norm(dim=-1).clamp_min(1e-6))[vm].mean().item())
            cos_step = float(F.cosine_similarity(h0, hp0, dim=-1)[vm].mean().item())

            W0_cur = W_state.view(B, K, -1)[:, 0]
            W0_prv = W_prev.view(B, K, -1)[:, 0]
            W_vel = float(((W0_cur - W0_prv).norm(dim=-1) / W0_prv.norm(dim=-1).clamp_min(1e-6)).mean().item())

            h_d8 = float(((h0 - h_prev_ref8.view(B, K, N, D)[:, 0]).norm(dim=-1) / h_prev_ref8.view(B, K, N, D)[:, 0].norm(dim=-1).clamp_min(1e-6))[vm].mean().item()) if h_prev_ref8 is not None else 0.0
            W_d8 = float(((W0_cur - W_prev_ref8.view(B, K, -1)[:, 0]).norm(dim=-1) / W_prev_ref8.view(B, K, -1)[:, 0].norm(dim=-1).clamp_min(1e-6)).mean().item()) if W_prev_ref8 is not None else 0.0

            a0 = alpha_core.view(B, K, N, H)[:, 0][vm]  # [Mtok, H]
            b0 = beta_core.view(B, K, N, H)[:, 0][vm]   # [Mtok, H]
            g0 = g.view(B, K, N, D)[:, 0][vm]
            s0 = surprise.view(B, K, N)[:, 0][vm]
            um0 = u_mem.view(B, K, N, D)[:, 0][vm]
            uw0 = u_ws.view(B, K, N, D)[:, 0][vm]
            up0 = u_prop.view(B, K, N, D)[:, 0][vm]

            # Effective rank of World-0 hidden states across valid tokens (subsample max 512 rows for speed)
            h_rows = h0[vm]
            if h_rows.size(0) > 512:
                h_rows = h_rows[:: max(1, h_rows.size(0) // 512)]
            er = effective_rank(h_rows)

            # World separation (if K > 1)
            if K > 1:
                h1 = h.view(B, K, N, D)[:, 1]
                w_cos = float(F.cosine_similarity(h0, h1, dim=-1)[vm].mean().item())
            else:
                w_cos = 1.0

            step_logs[step] = {
                "h_vel": h_vel,
                "W_vel": W_vel,
                "cos_step": cos_step,
                "h_d8": h_d8,
                "W_d8": W_d8,
                "erank": er,
                "w_cos": w_cos,
                "a_mean": float(a0.mean().item()),
                "a_heads": [round(x, 3) for x in a0.mean(dim=0).tolist()],
                "b_mean": float(b0.mean().item()),
                "b_std": float(b0.std().item()),
                "b_gt1": float((b0 > 1.0).float().mean().item()) * 100.0,
                "b_gt15": float((b0 > 1.5).float().mean().item()) * 100.0,
                "b_heads": [round(x, 3) for x in b0.mean(dim=0).tolist()],
                "b_heads_gt1": [round(x * 100.0, 1) for x in (b0 > 1.0).float().mean(dim=0).tolist()],
                "g_mean": float(g0.mean().item()),
                "g_std": float(g0.std().item()),
                "s_mean": float(s0.mean().item()),
                "um_norm": float(um0.norm(dim=-1).mean().item()),
                "uw_norm": float(uw0.norm(dim=-1).mean().item()),
                "up_diff": float((up0 - h0[vm]).norm(dim=-1).mean().item()),
            }

    # Evaluate pre-Coda & post-Coda & Coda Branch A/B stats at probe_Ts
    coda = model.coda
    assert isinstance(coda, HybridALiBiDeltaCoda)
    probe_results: Dict[int, Dict[str, Any]] = {}

    for t in probe_Ts:
        ht = h_hist[t]  # [B*K, N, D]
        # 1. Exact full v2.2 readout (K worlds, with H_traj if t >= 24)
        coda_h, _ = model._run_coda_normed(ht, attention_mask=attn_mask_bk)
        coda_w = coda_h.view(B, K, N, D)
        coda_ref_w = None
        if K > 1 and model.use_traj_jsd and t >= model.traj_min_T:
            t_ref = max(1, (3 * t) // 4)
            cref, _ = model._run_coda_normed(h_hist[t_ref], attention_mask=attn_mask_bk)
            coda_ref_w = cref.view(B, K, N, D)

        if K > 1:
            logits_k2, w_sel, H_tok, L_k = model._entropy_free_energy_mix(
                coda_w, coda_ref_w, valid_bool, return_world_logits=True
            )
            m_k2 = compute_metrics(logits_k2, labels)
            m_k1 = compute_metrics(L_k[:, 0], labels)
            m_w1 = compute_metrics(L_k[:, 1], labels)
            # Also check K=2 WITHOUT H_traj (pure H_T)
            logits_no_traj, _, _, _ = model._entropy_free_energy_mix(
                coda_w, None, valid_bool, return_world_logits=False
            )
            m_k2_notraj = compute_metrics(logits_no_traj, labels)
            w0_mean = float(w_sel[:, 0].mean().item())
            sup = labels != IGNORE_INDEX
            w_disagree = float((L_k[:, 0].argmax(-1)[sup] != L_k[:, 1].argmax(-1)[sup]).float().mean().item()) * 100.0
        else:
            logits_k1 = model._apply_softcap(model.lm_head(coda_h))
            m_k2 = compute_metrics(logits_k1, labels)
            m_k1 = m_k2
            m_w1 = m_k2
            m_k2_notraj = m_k2
            w0_mean = 1.0
            w_disagree = 0.0

        # 2. Pre-Coda direct lm_head(final_norm(h_0)) readout on World 0
        h0_t = ht.view(B, K, N, D)[:, 0]
        logits_pre = model._apply_softcap(model.lm_head(model.final_norm(h0_t)))
        m_pre = compute_metrics(logits_pre, labels)

        # 3. Coda Branch A vs Branch B contribution norms & gates (on World 0)
        x_c = h0_t
        if coda.use_dw_conv and coda.dw_conv is not None and coda.conv_norm is not None:
            x_c = x_c + coda.dw_conv(coda.conv_norm(x_c), valid_mask=valid_bool)
        x_in = coda.norm1(x_c)
        out_a, _ = coda._forward_branch_a(x_in, causal=coda.is_causal, vm=valid_bool)
        out_b, _ = coda._forward_branch_b(x_in, causal=coda.is_causal, vm=valid_bool)
        cg = coda.delta_gate_proj(x_in).float()
        Hb = coda.h_delta
        c_alpha = torch.sigmoid(cg[..., :Hb])[vm]
        c_beta = coda.beta_max * torch.sigmoid(cg[..., Hb:])[vm]

        Wo = coda.o_proj.weight
        contrib_a = F.linear(out_a, Wo[:, : coda.d_attn])
        contrib_b = F.linear(out_b, Wo[:, coda.d_attn :])
        ca_norm = float(contrib_a[vm].norm(dim=-1).mean().item())
        cb_norm = float(contrib_b[vm].norm(dim=-1).mean().item())

        # Branch-zeroed post-coda accuracies on World 0
        x_noA = x_c + contrib_b
        x_noA = x_noA + coda.ffn(coda.norm2(x_noA))
        m_noA = compute_metrics(model._apply_softcap(model.lm_head(model.final_norm(x_noA))), labels)

        x_noB = x_c + contrib_a
        x_noB = x_noB + coda.ffn(coda.norm2(x_noB))
        m_noB = compute_metrics(model._apply_softcap(model.lm_head(model.final_norm(x_noB))), labels)

        probe_results[t] = {
            "k2": m_k2,
            "k2_notraj": m_k2_notraj,
            "k1": m_k1,
            "w1": m_w1,
            "pre": m_pre,
            "noA": m_noA,
            "noB": m_noB,
            "w0_weight": w0_mean,
            "w_disagree": w_disagree,
            "ca_norm": ca_norm,
            "cb_norm": cb_norm,
            "coda_a_mean": float(c_alpha.mean().item()),
            "coda_b_mean": float(c_beta.mean().item()),
            "coda_b_gt1": float((c_beta > 1.0).float().mean().item()) * 100.0,
        }

    return {"step_logs": step_logs, "probes": probe_results}


@torch.no_grad()
def s5_drift_counterfactuals(
    model: HyperDeltaV22,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    T: int = 64,
    K: int = 1,
) -> Dict[str, Dict[str, float]]:
    """Surgical T=64 drift counterfactuals on s5_group s42 (zero retraining)."""
    B, N = input_ids.shape
    D = model.config.d_model
    vm = attention_mask.to(dtype=torch.bool)
    valid_bool = vm if not vm.all() else None
    emb = model.tok_emb(input_ids)
    x, _ = model.prelude(emb, is_causal=model.config.is_causal, attention_mask=attention_mask)
    x = model.prelude_norm(x)
    if valid_bool is not None:
        x = x * valid_bool.unsqueeze(-1).to(x.dtype)
    assert model.h_delta_scan is not None and model.workspace is not None
    x_anc_1w = model.h_delta_scan.compute_anchor(x)
    causal_consts = model.workspace.precompute_causal_constants(N, x.device, x.dtype)

    def run_mode(mode: str) -> Dict[str, float]:
        h, W_state, W0_step = model._init_parallel_worlds(x, valid_bool, K=K)
        x_anc_bk = x_anc_1w.unsqueeze(1).expand(B, K, N, D).reshape(B * K, N, D) if K > 1 else x_anc_1w
        am_bk = attention_mask.unsqueeze(1).expand(B, K, N).reshape(B * K, N) if K > 1 else attention_mask
        vm_bk = vm.unsqueeze(1).expand(B, K, N).reshape(B * K, N) if K > 1 else vm

        saved_W = None
        saved_umem = None
        saved_uws = None
        for step in range(1, T + 1):
            u_mem, surprise, _ = model.h_delta_scan(h, x_anc_bk, attention_mask=am_bk, precomputed_anc=x_anc_bk)
            if mode == "freeze_umem_after_8" and step > 8:
                u_mem = saved_umem
            if step == 8:
                saved_umem = u_mem.detach().clone()

            h_mid = h + u_mem
            W_in = saved_W if (mode == "freeze_W_after_8" and step > 8) else W_state
            u_ws, W_next, _ = model.workspace(
                h_mid, W_in, W0_step, surprise=surprise, attention_mask=am_bk,
                causal_consts=causal_consts, step_idx=step - 1
            )
            if mode == "freeze_uws_after_8" and step > 8:
                u_ws = saved_uws
            if mode == "zero_uws_after_8" and step > 8:
                u_ws = torch.zeros_like(u_ws)
            if mode == "zero_umem_after_8" and step > 8:
                u_mem = torch.zeros_like(u_mem)
                h_mid = h
            if step == 8:
                saved_W = W_next.detach().clone()
                saved_uws = u_ws.detach().clone()

            fused_in = h_mid + u_ws
            u_prop = _unit_sphere_rms(fused_in + model.token_ffn(model.fusion_norm(fused_in)), eps=model.norm_eps)
            h_gn = model.gate_norm(h)
            gate_in = torch.cat([h_gn, surprise.to(h_gn.dtype).unsqueeze(-1)], dim=-1)
            g = torch.sigmoid(model.surprise_gate(gate_in))

            if mode == "damp_g_exp_0.15" and step > 8:
                g = g * math.exp(-0.15 * (step - 8))
            elif mode == "damp_g_inv_t" and step > 8:
                g = g * (8.0 / float(step))
            elif mode == "damp_g_half":
                g = g * 0.5
            elif mode == "stop_at_8" and step > 8:
                continue

            h = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=model.norm_eps)
            if valid_bool is not None:
                h = h * vm_bk.unsqueeze(-1).to(h.dtype)
            W_state = saved_W if (mode == "freeze_W_after_8" and step > 8) else W_next

        coda_h, _ = model._run_coda_normed(h, attention_mask=am_bk)
        logits = model._apply_softcap(model.lm_head(coda_h))
        return compute_metrics(logits, labels)

    modes = [
        "stop_at_8",
        "baseline_T64",
        "freeze_W_after_8",
        "freeze_umem_after_8",
        "freeze_uws_after_8",
        "damp_g_exp_0.15",
        "damp_g_inv_t",
        "damp_g_half",
    ]
    return {m: run_mode(m) for m in modes}


def step0_gradient_probe(task_name: str, splits, lr_list=(3e-4, 1e-3), n_steps: int = 12):
    """Fast CPU step-0 gradient & early-step dynamics probe across seeds 42, 137, 2025."""
    from scripts.run_hyper_delta_v22 import build_hyper_delta_v22_model
    from src.trainer import _build_adamw

    inp, lbl, msk = pack_split(splits.train, pad_id=splits.task_spec.pad_token_id, max_n=16)
    print(f"\n--- Step-0 & Early-{n_steps}-Step CPU Gradient/Loss Probe ({task_name}, B=16) ---")
    for lr in lr_list:
        for seed in (42, 137, 2025):
            seed_everything(seed)
            model, _ = build_hyper_delta_v22_model(
                task_name=task_name, task_spec=splits.task_spec, tier="3m", T_train=8, randomize_depth=False
            )
            model.train()
            opt = _build_adamw(model, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
            losses = []
            gnorms = []
            b_grads = []
            a_grads = []
            coda_a_grads = []
            coda_b_grads = []
            logit_stds = []
            for s in range(n_steps):
                opt.zero_grad()
                out = model(inp, num_steps=8, attention_mask=msk)
                L = out.logits.float()
                loss = F.cross_entropy(L.reshape(-1, L.size(-1)), lbl.reshape(-1), ignore_index=IGNORE_INDEX)
                loss.backward()
                sup = lbl != IGNORE_INDEX
                logit_stds.append(float(L[sup].std().item()))
                if s in (0, n_steps // 2, n_steps - 1):
                    bg = model.h_delta_scan.gate_proj.bias.grad[4:].norm().item()
                    ag = model.h_delta_scan.gate_proj.bias.grad[:4].norm().item()
                    cag = model.coda.q_a.weight.grad.norm().item()
                    cbg = model.coda.delta_qkv_proj.weight.grad.norm().item()
                    b_grads.append(bg)
                    a_grads.append(ag)
                    coda_a_grads.append(cag)
                    coda_b_grads.append(cbg)
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                opt.step()
                losses.append(float(loss.item()))
                gnorms.append(gn)
            print(
                f"  lr={lr:.0e} s={seed:4d}: loss {losses[0]:.4f}->{losses[n_steps//2]:.4f}->{losses[-1]:.4f} | "
                f"logit_std {logit_stds[0]:.3f}->{logit_stds[-1]:.3f} | "
                f"gnorm s0={gnorms[0]:.3f} max={max(gnorms):.3f} end={gnorms[-1]:.3f} | "
                f"grad(b_bias)={b_grads[0]:.2e}/{b_grads[-1]:.2e} grad(a_bias)={a_grads[0]:.2e}/{a_grads[-1]:.2e} | "
                f"grad(codaA/B)={coda_a_grads[0]:.2e}/{coda_b_grads[0]:.2e}"
            )


def main():
    t0 = time.perf_counter()
    print("=" * 110)
    print("  HYPERDELTA-RT v2.2 CPU MECHANISTIC AUTOPSY: SEED CONVERGENCE VARIANCE & S5 T=64 DRIFT")
    print("=" * 110)

    # ------------------------------------------------------------------
    # PART 1: STATIC WEIGHT FORENSICS
    # ------------------------------------------------------------------
    groups = {
        "MAZE v2 (lr=1e-3)": [
            ("s42  (ID 99.0, OOD 25.8)", CKPT_DIR / "gen4_hdv22_graph_reasoning_hyper_delta_v22_lr1e-03_s42.pt"),
            ("s137 (ID 92.7, OOD  8.7)", CKPT_DIR / "gen4_hdv22_graph_reasoning_hyper_delta_v22_lr1e-03_s137.pt"),
            ("s2025(ID 92.7, OOD 15.6)", CKPT_DIR / "gen4_hdv22_graph_reasoning_hyper_delta_v22_lr1e-03_s2025.pt"),
        ],
        "S5 GROUP v3.1 (lr=3e-4)": [
            ("s42  (ID 69.2, OOD 9.15)", CKPT_DIR / "gen4_hdv22_s5_group_hyper_delta_v22_lr3e-04_s42.pt"),
            ("s137 (ID  1.1, OOD 0.03)", CKPT_DIR / "gen4_hdv22_s5_group_hyper_delta_v22_lr3e-04_s137.pt"),
            ("s2025(ID  0.0, OOD 0.00)", CKPT_DIR / "gen4_hdv22_s5_group_hyper_delta_v22_lr3e-04_s2025.pt"),
            ("posB (s42 beta<=1, 0.1%)", CKPT_DIR / "gen4_hdv22_ablation_s5_group_positive_beta_only_lr3e-04_s42.pt"),
        ],
        "SUDOKU (Healthy Control, lr=1e-3)": [
            ("s42  (3/3 converged)", CKPT_DIR / "gen4_hdv22_csp_sudoku_hyper_delta_v22_lr1e-03_s42.pt"),
            ("s137 (3/3 converged)", CKPT_DIR / "gen4_hdv22_csp_sudoku_hyper_delta_v22_lr1e-03_s137.pt"),
            ("s2025(3/3 converged)", CKPT_DIR / "gen4_hdv22_csp_sudoku_hyper_delta_v22_lr1e-03_s2025.pt"),
        ],
    }

    loaded: Dict[str, Dict[str, HyperDeltaV22]] = {}
    for gname, items in groups.items():
        print(f"\n{'='*110}\n[PART 1] STATIC WEIGHT FORENSICS — {gname}\n{'='*110}")
        loaded[gname] = {}
        for label, path in items:
            m, _ = load_v22(path)
            loaded[gname][label] = m
            w = static_weight_forensics(label, m)
            print(f"\n  >> {label}")
            print(
                f"     sigma_h={w['sigma_h']:.3f} sigma_W={w['sigma_W']:.3f} | "
                f"W0_norm={w['W0_norm']:.2f} W0_erank={w['W0_erank']:.2f} | "
                f"ws_read_o={w['ws_read_o']:.2f} ws_write_o={w['ws_write_o']:.2f} | "
                f"ws_sgamma={w.get('ws_sgamma_mean',0):.3f}[{w.get('ws_sgamma_min',0):.2f},{w.get('ws_sgamma_max',0):.2f}]"
            )
            print(
                f"     CORE HDS: a_bias={w['core_a_bias']} b_bias={w['core_b_bias']} | "
                f"a_wn={w['core_a_wnorm']:.2f} b_wn={w['core_b_wnorm']:.2f} | "
                f"o_norm={w['core_hds_o_norm']:.2f} anc_norm={w['core_anc_norm']:.2f}"
            )
            print(
                f"     CODA    : Wo_A={w['coda_Wo_A']:.3f} Wo_B={w['coda_Wo_B']:.3f} (B/A={w['coda_Wo_ratio_B_A']:.3f}) | "
                f"coda_a_bias={w['coda_a_bias']} coda_b_bias={w['coda_b_bias']} | "
                f"a_wn={w['coda_a_wnorm']:.2f} b_wn={w['coda_b_wnorm']:.2f}"
            )
            print(
                f"     STEP g_t: bias={w['sg_bias_mean']:.3f}±{w['sg_bias_std']:.3f} | "
                f"W_h_norm={w['sg_w_h_norm']:.2f} W_s_norm={w['sg_w_s_norm']:.3f} (mean={w['sg_w_s_mean']:.4f}) | "
                f"emb={w['emb_norm']:.2f} pre_o={w['pre_o_norm']:.2f} ffn={w['core_ffn_norm']:.2f}"
            )
            print(
                f"     ALiBi   : pre_L={w.get('pre_ml')} pre_R={w.get('pre_mr')} | "
                f"coda_L={w.get('coda_ml')} coda_R={w.get('coda_mr')} | "
                f"ws_loc={w.get('ws_loc_slopes')} | g_depth={w.get('ws_g_depth_mean', 'N/A')} pdecay={w.get('ws_pdecay', 'N/A')}"
            )

    # ------------------------------------------------------------------
    # PART 2: MAZE v2 RUNTIME DYNAMICS (s42 vs s137 vs s2025)
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\n[PART 2] MAZE v2 RUNTIME DYNAMICS & PRE/POST-CODA AUTOPSY (dataset_seed=42, N=32)\n{'='*110}")
    maze_splits = load_protocol_splits("graph_reasoning", seed=42)
    m_id_x, m_id_y, m_id_m = pack_split(maze_splits.id_test, pad_id=maze_splits.task_spec.pad_token_id, max_n=32)
    m_od_x, m_od_y, m_od_m = pack_split(maze_splits.ood_tests["ood_med"], pad_id=maze_splits.task_spec.pad_token_id, max_n=32)

    for label, m in loaded["MAZE v2 (lr=1e-3)"].items():
        print(f"\n  === MAZE {label} ===")
        for sp_name, (xx, yy, mm) in [("ID-Test", (m_id_x, m_id_y, m_id_m)), ("OOD-Med", (m_od_x, m_od_y, m_od_m))]:
            res = inspect_runtime_dynamics(m, xx, yy, mm, T_max=64, K=2, probe_Ts=(1, 4, 8, 16, 32, 64))
            print(f"    [{sp_name}]")
            print(
                "      T  | K2_EM  K1_EM  Pre_EM  noA_EM  noB_EM | PreTok PostTok | "
                "h_vel  W_vel erank |  g_t   s_t  ||um|| ||uw|| | b_mean b>1%  a_mean | cA/cB  cb>1%"
            )
            for t in (1, 4, 8, 16, 32, 64):
                p = res["probes"][t]
                sl = res["step_logs"][t]
                print(
                    f"     {t:2d}  | {p['k2']['em']:5.1f}  {p['k1']['em']:5.1f}   {p['pre']['em']:5.1f}   "
                    f"{p['noA']['em']:5.1f}   {p['noB']['em']:5.1f}  |  {p['pre']['tok']:5.1f}   {p['k1']['tok']:5.1f} | "
                    f"{sl['h_vel']:.3f}  {sl['W_vel']:.3f} {sl['erank']:5.1f} | {sl['g_mean']:.3f} {sl['s_mean']:.2f} "
                    f"{sl['um_norm']:6.2f} {sl['uw_norm']:6.2f} |  {sl['b_mean']:.3f} {sl['b_gt1']:4.1f}%  {sl['a_mean']:.3f} | "
                    f"{p['ca_norm']:.2f}/{p['cb_norm']:.2f} {p['coda_b_gt1']:4.1f}%"
                )
            sl16 = res["step_logs"][16]
            print(f"      Per-head @T=16: alpha={sl16['a_heads']} | beta={sl16['b_heads']} | beta>1%={sl16['b_heads_gt1']}")

    # ------------------------------------------------------------------
    # PART 3: S5 GROUP v3.1 RUNTIME DYNAMICS (s42 vs s137 vs s2025 vs posB)
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\n[PART 3] S5 GROUP v3.1 RUNTIME DYNAMICS & PRE/POST-CODA AUTOPSY (dataset_seed=42, N=96)\n{'='*110}")
    s5_splits = load_protocol_splits("s5_group", seed=42)
    s5_id_x, s5_id_y, s5_id_m = pack_split(s5_splits.id_test, pad_id=s5_splits.task_spec.pad_token_id, max_n=96)
    s5_12_x, s5_12_y, s5_12_m = pack_split(s5_splits.ood_tests["ood_len12"], pad_id=s5_splits.task_spec.pad_token_id, max_n=96)
    s5_16_x, s5_16_y, s5_16_m = pack_split(s5_splits.ood_tests["ood_len16"], pad_id=s5_splits.task_spec.pad_token_id, max_n=96)

    for label, m in loaded["S5 GROUP v3.1 (lr=3e-4)"].items():
        print(f"\n  === S5 {label} ===")
        sp_list = [("ID-L8", (s5_id_x, s5_id_y, s5_id_m)), ("OOD-L12", (s5_12_x, s5_12_y, s5_12_m))]
        if label.startswith("s42"):
            sp_list.append(("OOD-L16", (s5_16_x, s5_16_y, s5_16_m)))
        for sp_name, (xx, yy, mm) in sp_list:
            pts = (1, 2, 4, 8, 16, 32, 64) if label.startswith("s42") else (1, 8, 32, 64)
            res = inspect_runtime_dynamics(m, xx, yy, mm, T_max=64, K=2, probe_Ts=pts, detailed_steps=label.startswith("s42"))
            print(f"    [{sp_name}]")
            print(
                "      T  | K2_EM K2_nT K1_EM  PreEM noA_EM noB_EM | TokAcc  m12   mtrue lrms | "
                "h_vel  W_vel  h_d8   W_d8 erank |  g_t   s_t  ||um|| ||uw|| | b_mean b>1%  a_mean | cA/cB  cb>1%"
            )
            for t in pts:
                p = res["probes"][t]
                sl = res["step_logs"][t]
                print(
                    f"     {t:2d}  | {p['k2']['em']:5.1f} {p['k2_notraj']['em']:5.1f} {p['k1']['em']:5.1f}  "
                    f"{p['pre']['em']:5.1f}  {p['noA']['em']:5.1f}  {p['noB']['em']:5.1f} | "
                    f"{p['k2']['tok']:5.1f}% {p['k2']['m12']:5.2f} {p['k2']['mtrue']:6.2f} {p['k2']['lrms']:4.2f} | "
                    f"{sl['h_vel']:.3f}  {sl['W_vel']:.3f} {sl['h_d8']:.3f}  {sl['W_d8']:.3f} {sl['erank']:5.1f} | "
                    f"{sl['g_mean']:.3f} {sl['s_mean']:.2f} {sl['um_norm']:6.2f} {sl['uw_norm']:6.2f} | "
                    f" {sl['b_mean']:.3f} {sl['b_gt1']:4.1f}%  {sl['a_mean']:.3f} | "
                    f"{p['ca_norm']:.2f}/{p['cb_norm']:.2f} {p['coda_b_gt1']:4.1f}%"
                )
            sl8 = res["step_logs"][8]
            print(
                f"      Per-head @T=8 : alpha={sl8['a_heads']} | beta={sl8['b_heads']} | beta>1%={sl8['b_heads_gt1']}"
            )
            if 64 in res["step_logs"] and label.startswith("s42"):
                sl64 = res["step_logs"][64]
                print(
                    f"      Per-head @T=64: alpha={sl64['a_heads']} | beta={sl64['b_heads']} | beta>1%={sl64['b_heads_gt1']} | "
                    f"cos(h_t,h_t-1)@8={sl8['cos_step']:.4f}, @64={sl64['cos_step']:.4f} | w_cos@8={sl8['w_cos']:.3f}, @64={sl64['w_cos']:.3f}"
                )

    # ------------------------------------------------------------------
    # PART 4: S5 s42 T=64 DRIFT COUNTERFACTUALS
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\n[PART 4] S5 s42 T=64 DRIFT SURGICAL COUNTERFACTUALS (Zero Retraining, K=1, N=128)\n{'='*110}")
    m_s5_42 = loaded["S5 GROUP v3.1 (lr=3e-4)"]["s42  (ID 69.2, OOD 9.15)"]
    for sp_name, (xx, yy, mm) in [("ID-L8", (s5_id_x, s5_id_y, s5_id_m)), ("OOD-L12", (s5_12_x, s5_12_y, s5_12_m))]:
        cf = s5_drift_counterfactuals(m_s5_42, xx, yy, mm, T=64, K=1)
        print(f"  [{sp_name}]")
        for mode, met in cf.items():
            print(
                f"    {mode:22s}: EM={met['em']:5.1f}% | Tok={met['tok']:5.1f}% | Loss={met['loss']:.4f} | "
                f"m12={met['m12']:.2f} | mtrue={met['mtrue']:.2f} | lrms={met['lrms']:.2f}"
            )

    # ------------------------------------------------------------------
    # PART 5: STEP-0 & EARLY-20-STEP CPU GRADIENT PROBE
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\n[PART 5] STEP-0 & EARLY-STEP OPTIMIZATION GEOMETRY PROBE (CPU)\n{'='*110}")
    step0_gradient_probe("s5_group", s5_splits, lr_list=(3e-4, 1e-3), n_steps=12)
    step0_gradient_probe("graph_reasoning", maze_splits, lr_list=(1e-3,), n_steps=6)

    print(f"\nTotal CPU autopsy elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
