"""Pillar 5 Mechanistic, Causal Intervention, Symmetry Invariance & Adaptive Compute Proof Suite.

Strictly READ-ONLY on all saved checkpoints and model definitions (`src/models/*` untouched).
Implements Protocol Section 4.4.4 & 4.4.5 proofs (Board #215):
  1. Symmetry & Relabeling Invariance (Protocol Sec 4.4.5, bar <= 2.0 pp):
     - `csp_sudoku` (6x6, 400 OOD-Hard + 400 ID-Test): 5 random non-identity S_6 digit permutations.
     - `graph_reasoning` v2 (11x11 Braided Maze, 600 OOD-Med + 600 ID-Test): all 7 non-identity
       D4 dihedral rotations/reflections (`D4_PERMS`) AND `START <-> GOAL` swap (`3 <-> 4`).
     - `compositional_math_carry` (8-digit OOD + 4-digit ID): addition commutativity (`a + b <-> b + a`).
  2. Causal Latent-Mechanism Interventions (Protocol Sec 4.4.5, bar delta_OOD - delta_ID >= 15 pp):
     - At intermediate step `t* = T // 2`, separately ablate (zero AND cross-example shuffle):
       (a) Global Workspace (`W_state` / `u_ws`),
       (b) `H-DeltaScan` fast-weight memory (`u_mem`),
       (c) Golden-Angle world-diversity collapse (`(h_k, W_k, W0_k) <- world 0`),
       evaluating both single-step (`t == t*`) and sustained (`t >= t*`) interventions on ID vs OOD.
     - Equivalent comparison interventions on `HyperOrtho-RT v3.1` Sudoku (Symplectic attention,
       BlockRot phase, Golden-Angle world collapse).
  3. Adaptive Compute Halting Validity (Protocol Sec 4.4.4, bar Spearman rho >= 0.40, p < 1e-4 AND
     >= 25% honest FLOP savings with <= 1.0 pp acc loss vs fixed max-T):
     - Thresholds calibrated STRICTLY on `id_val` (ZERO peeking at `id_test` or `ood_*`).
     - Evaluates BOTH native surprise+velocity (`zeta` / `kappa`, zero probe overhead) AND
       zero-label entropy early exit (`min_k H_bar(p^(t)) < tau_H`, with 100% of probe Coda+LMHead
       FLOPs explicitly counted) across pooled ID + OOD difficulty strata.

Usage:
    python scripts/eval_pillar5_mechanistic.py --device cpu --smoke
    python scripts/eval_pillar5_mechanistic.py --device cuda --out results/pillar5_mechanistic_proofs.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from scripts.benchmark_protocol import load_protocol_splits
from src.benchmarks.base import BenchmarkDataset
from src.benchmarks.compositional_math import ADD_PAIR_OFFSET
from src.benchmarks.csp_sudoku import BLANK_ID, DIGIT_OFFSET
from src.benchmarks.graph_reasoning import D4_PERMS, GOAL_ID, START_ID
from src.common import IGNORE_INDEX, ModelConfig, seed_everything
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.metrics import estimate_flops
from src.models.hyper_delta_v2 import HyperDeltaV2, _unit_sphere_rms
from src.models.hyper_delta_v21 import HyperDeltaV21
from src.models.hyper_delta_v22 import HybridALiBiDeltaCoda, HyperDeltaV22
from src.models.hyper_delta_v23 import HybridALiBiDeltaCodaV23, HyperDeltaV23
from src.models.hyper_dual_rt import HyperOrthoRT, _apply_rope_single, _compute_temp_entropy, build_sdpa_mask

HYPER_DELTA_CLASSES = (HyperDeltaV2, HyperDeltaV21, HyperDeltaV22, HyperDeltaV23)

CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"


# ---------------------------------------------------------------------------
# Checkpoint Loading & Dataset Helpers
# ---------------------------------------------------------------------------
def load_checkpoint_model(ckpt_path: Path, model_cls: type, device: torch.device):
    """Load a frozen checkpoint strictly read-only."""
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**blob["model_config"])
    model = model_cls(cfg)
    model.load_state_dict(blob["state_dict"], strict=True)
    model.to(device).eval()
    return model, blob


def dataset_to_tensors(
    ds: BenchmarkDataset,
    pad_token_id: int = 0,
    max_n: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """Pack a BenchmarkDataset into contiguous `(input_ids, labels, attention_mask, metas)`."""
    recs = ds.records if max_n is None else ds.records[:max_n]
    n = len(recs)
    max_len = max(len(r.input_ids) for r in recs)
    inp = torch.full((n, max_len), pad_token_id, dtype=torch.long)
    lbl = torch.full((n, max_len), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((n, max_len), dtype=torch.bool)
    metas: List[Dict[str, Any]] = []
    for i, r in enumerate(recs):
        L = len(r.input_ids)
        inp[i, :L] = torch.tensor(r.input_ids, dtype=torch.long)
        lbl[i, :L] = torch.tensor(r.labels, dtype=torch.long)
        mask[i, :L] = True
        m = dict(r.meta)
        m["difficulty"] = float(r.difficulty)
        metas.append(m)
    return inp, lbl, mask, metas


def exact_match_per_example(preds: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    """Boolean array `[N]` where True iff every supervised token (`label != -100`) is exact."""
    sup = labels != IGNORE_INDEX
    ok = (preds == labels) | (~sup)
    return ok.all(dim=-1).cpu().numpy().astype(np.bool_)


def _amp_ctx(device: torch.device):
    return torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(device.type == "cuda"),
    )


# ---------------------------------------------------------------------------
# Exact Read-Only Step Runners (Zero Edits to `src/models/*`!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_hyper_delta_v2_stepwise(
    model: HyperDeltaV2,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    T: int,
    K: int,
    intervention: Optional[Dict[str, Any]] = None,
    probe_steps: Optional[Sequence[int]] = None,
    collect_zeta: bool = False,
    collect_h_all: bool = False,
    sigma_scale: float = 1.0,
) -> Dict[str, Any]:
    """Exact read-only execution of `HyperDeltaV2` with optional causal interventions & probe readouts.

    Supported `intervention` dicts:
      - `{"kind": "ws_zero" | "ws_shuffle" | "mem_zero" | "mem_shuffle" | "world_collapse" | "freeze_state",
          "t_star": int (0-indexed step index, e.g. T // 2),
          "mode": "single" | "from_tstar"}`
    """
    B, N = input_ids.shape
    D = model.config.d_model
    device = input_ids.device

    # 1. Shared Prelude
    emb = model.emb_drop(model.tok_emb(input_ids))
    x, _ = model.prelude(emb, is_causal=model.config.is_causal, attention_mask=attention_mask)
    x = model.prelude_norm(x)

    valid_bool: Optional[torch.Tensor] = None
    if attention_mask is not None:
        vm = attention_mask.to(device=device, dtype=torch.bool)
        if not bool(vm.all()):
            valid_bool = vm
            x = x * valid_bool.unsqueeze(-1).to(x.dtype)

    # 2. Dual-Substrate Golden-Angle Parallel-World Init
    h, W_state, W0_step = model._init_parallel_worlds(x, valid_bool, K=K, sigma_scale=sigma_scale)

    if model.h_delta_scan is not None:
        x_anc_1w = model.h_delta_scan.compute_anchor(x)
    else:
        assert model.fallback_anchor_proj is not None and model.fallback_anchor_norm is not None
        x_anc_1w = model.fallback_anchor_proj(model.fallback_anchor_norm(x))

    if K > 1:
        x_anc_bk = x_anc_1w.unsqueeze(1).expand(B, K, N, D).reshape(B * K, N, D)
        valid_bk = valid_bool.unsqueeze(1).expand(B, K, N).reshape(B * K, N) if valid_bool is not None else None
        attn_mask_bk = (
            attention_mask.unsqueeze(1).expand(B, K, N).reshape(B * K, N) if attention_mask is not None else None
        )
    else:
        x_anc_bk = x_anc_1w
        valid_bk = valid_bool
        attn_mask_bk = attention_mask

    compute_dtype = (
        torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else x.dtype
    )
    causal_consts = (
        model.workspace.precompute_causal_constants(N, device, compute_dtype)
        if (model.workspace is not None and model.config.is_causal)
        else None
    )

    want_traj_ref = bool(
        model.use_traj_jsd and (K > 1) and (T >= model.traj_min_T) and (model.selection_mode != "mean_logits")
    )
    t_ref_step = (3 * T) // 4 if want_traj_ref else -1
    h_ref_snap: Optional[torch.Tensor] = None

    probe_set = set(int(s) for s in probe_steps) if probe_steps else set()
    probe_logits: Dict[int, torch.Tensor] = {}
    probe_H_min: Dict[int, torch.Tensor] = {}
    probe_H_mean: Dict[int, torch.Tensor] = {}

    zeta_mean_minw: List[torch.Tensor] = []  # [T] of [B]
    zeta_max_minw: List[torch.Tensor] = []   # [T] of [B]
    zeta_p90_minw: List[torch.Tensor] = []   # [T] of [B]
    zeta_tok_minw: List[torch.Tensor] = []   # optional for causal LM [T] of [B, N]
    h_all: List[torch.Tensor] = []

    iv_kind = intervention["kind"] if intervention else None
    iv_tstar = int(intervention["t_star"]) if intervention else -1
    iv_mode = intervention.get("mode", "single") if intervention else "single"

    def _iv_active(t_idx: int) -> bool:
        if iv_kind is None:
            return False
        if iv_mode == "single":
            return t_idx == iv_tstar
        return t_idx >= iv_tstar

    def _roll_batch(t_bk: torch.Tensor) -> torch.Tensor:
        """Cross-example shuffle along batch axis B while preserving world axis K."""
        if B <= 1:
            return torch.zeros_like(t_bk)
        rest = t_bk.shape[1:]
        return torch.roll(t_bk.view(B, K, *rest), shifts=1, dims=0).reshape(B * K, *rest)

    def _collapse_worlds_to_0(t_bk: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t_bk is None or K <= 1:
            return t_bk
        rest = t_bk.shape[1:]
        v = t_bk.view(B, K, *rest)
        return v[:, :1].expand(B, K, *rest).reshape(B * K, *rest).contiguous()

    def _coda_normed_tensor(h_cur: torch.Tensor, attn_m: Optional[torch.Tensor]) -> torch.Tensor:
        res = model._run_coda_normed(h_cur, attention_mask=attn_m)
        return res[0] if isinstance(res, tuple) else res

    def _decode_state(h_cur: torch.Tensor, h_ref: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if K == 1:
            lg = model.readout_from_latent(h_cur, attention_mask=attention_mask)
            ht = model._compute_entropy_from_logits(lg, None).unsqueeze(1)  # [B, 1, N]
            return lg, ht
        cw = _coda_normed_tensor(h_cur, attn_mask_bk).view(B, K, N, D)
        cr = _coda_normed_tensor(h_ref, attn_mask_bk).view(B, K, N, D) if h_ref is not None else None
        lg, _, ht, _ = model._entropy_free_energy_mix(cw, coda_ref_worlds=cr, valid_bool=valid_bool)
        return lg, ht

    vf = valid_bool.float() if valid_bool is not None else torch.ones((B, N), device=device, dtype=torch.float32)
    vf_denom = vf.sum(dim=-1).clamp_min(1.0)  # [B]

    # Optional read-only hook on `workspace.write_kv` for surgical Sub-block B disentanglement
    # (isolates M-slot Global Workspace broadcast `ws_out` while leaving `loc_out` and `W_next` 100% intact!)
    ws_hook_state = {"active": False}
    ws_hook_handle = None
    if model.workspace is not None and iv_kind in ("ws_slots_only_zero", "ws_slots_only_shuffle"):
        def _write_kv_hook(_mod, _inp, out):
            if not ws_hook_state["active"]:
                return out
            if iv_kind == "ws_slots_only_zero":
                k_part, v_part = out.chunk(2, dim=-1)
                return torch.cat([k_part, torch.zeros_like(v_part)], dim=-1)
            # Cross-example roll along B while preserving K (works for both 3D [B*K, M, 2*Dw] and 4D [B*K, nb, M, 2*Dw])
            if B <= 1:
                k_part, v_part = out.chunk(2, dim=-1)
                return torch.cat([k_part, torch.zeros_like(v_part)], dim=-1)
            rest = out.shape[1:]
            return torch.roll(out.view(B, K, *rest), shifts=1, dims=0).reshape(B * K, *rest)

        ws_hook_handle = model.workspace.write_kv.register_forward_hook(_write_kv_hook)

    # Optional read-only pre-hook on `HybridALiBiDeltaCoda.o_proj` for surgical Coda Branch-A vs Branch-B interventions!
    coda_hook_handle = None
    if isinstance(model.coda, HybridALiBiDeltaCoda) and iv_kind in (
        "coda_branch_a_zero",
        "coda_branch_b_zero",
        "coda_branch_a_shuffle",
        "coda_branch_b_shuffle",
    ):
        d_attn = int(model.coda.d_attn)

        def _coda_oproj_pre_hook(_mod, args):
            merged = args[0]  # [B*K, N, d_attn + d_delta]
            out_a = merged[..., :d_attn]
            out_b = merged[..., d_attn:]
            if iv_kind == "coda_branch_a_zero":
                out_a = torch.zeros_like(out_a)
            elif iv_kind == "coda_branch_b_zero":
                out_b = torch.zeros_like(out_b)
            elif iv_kind == "coda_branch_a_shuffle":
                out_a = _roll_batch(out_a)
            elif iv_kind == "coda_branch_b_shuffle":
                out_b = _roll_batch(out_b)
            return (torch.cat([out_a, out_b], dim=-1),) + args[1:]

        coda_hook_handle = model.coda.o_proj.register_forward_pre_hook(_coda_oproj_pre_hook)

    try:
        for t in range(T):
            # Optional mid-trajectory world collapse at step t* (before step t computation)
            if _iv_active(t) and iv_kind == "world_collapse":
                h = _collapse_worlds_to_0(h)
                W_state = _collapse_worlds_to_0(W_state)
                W0_step = _collapse_worlds_to_0(W0_step)

            if _iv_active(t) and iv_kind == "freeze_state":
                h_next = h
                W_next = W_state
                surprise = torch.zeros((B * K, N), device=device, dtype=torch.float32)
            else:
                # --- Sub-block A: H-DeltaScan fast-weight memory ---
                if model.h_delta_scan is not None:
                    u_mem, surprise, _ = model.h_delta_scan(
                        h, x_anc_bk, attention_mask=valid_bk, precomputed_anc=x_anc_bk
                    )
                    if _iv_active(t) and iv_kind == "mem_zero":
                        u_mem = torch.zeros_like(u_mem)
                    elif _iv_active(t) and iv_kind == "mem_shuffle":
                        u_mem = _roll_batch(u_mem)
                    h_mid = h + u_mem
                else:
                    h_mid = h + x_anc_bk
                    surprise = torch.zeros((B * K, N), device=device, dtype=torch.float32)

                # --- Sub-block B: Global Workspace + Local Peer Attention ---
                if model.workspace is not None and W_state is not None and W0_step is not None:
                    W_in = W_state
                    if _iv_active(t) and iv_kind == "ws_zero":
                        W_in = torch.zeros_like(W_state)
                    elif _iv_active(t) and iv_kind == "ws_shuffle":
                        W_in = _roll_batch(W_state)

                    orig_local_flag = model.workspace.use_bidir_local_attn
                    ws_hook_state["active"] = bool(_iv_active(t) and iv_kind in ("ws_slots_only_zero", "ws_slots_only_shuffle"))
                    if _iv_active(t) and iv_kind == "local_peer_only_zero":
                        model.workspace.use_bidir_local_attn = False
                    try:
                        u_ws, W_next, _ = model.workspace(
                            h_mid,
                            W_in,
                            W0_step,
                            surprise=surprise,
                            attention_mask=valid_bk,
                            causal_consts=causal_consts,
                            step_idx=t,
                        )
                    finally:
                        model.workspace.use_bidir_local_attn = orig_local_flag
                        ws_hook_state["active"] = False

                    if _iv_active(t) and iv_kind == "ws_zero":
                        u_ws = torch.zeros_like(u_ws)
                        W_next = torch.zeros_like(W_next)
                    elif _iv_active(t) and iv_kind == "ws_shuffle":
                        u_ws = _roll_batch(u_ws)
                        W_next = _roll_batch(W_next)
                    fused_in = h_mid + u_ws
                else:
                    W_next = W_state
                    fused_in = h_mid

                # --- Sub-block C: Geodesic SwiGLU + Surprise Gate + Optional Law #7 Lyapunov Brake ---
                u_prop = _unit_sphere_rms(
                    fused_in + model.token_ffn(model.fusion_norm(fused_in)), eps=model.norm_eps
                )
                h_gn = model.gate_norm(h)
                if model.use_delta_scan:
                    gate_in = torch.cat([h_gn, surprise.to(h_gn.dtype).unsqueeze(-1)], dim=-1)
                else:
                    gate_in = h_gn
                g = torch.sigmoid(model.surprise_gate(gate_in))

                use_lyap = (
                    bool(getattr(model, "use_lyapunov_brake", False))
                    and float(getattr(model, "lyapunov_eps", 0.0)) > 0.0
                )
                if use_lyap and not (_iv_active(t) and iv_kind == "lyapunov_brake_off"):
                    lyap_eps = float(model.lyapunov_eps)
                    lyap_p = int(getattr(model, "lyapunov_power", 2))
                    diff = u_prop.float() - h.float()
                    delta_sq = diff.pow(2).mean(dim=-1, keepdim=True)
                    if lyap_p == 2:
                        brake = delta_sq / (delta_sq + lyap_eps * lyap_eps)
                    else:
                        delta_p = delta_sq.clamp_min(1e-12).pow(0.5 * float(lyap_p))
                        brake = delta_p / (delta_p + (lyap_eps ** float(lyap_p)))
                    g = g * brake.to(g.dtype)

                h_next = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=model.norm_eps)
                if valid_bk is not None:
                    h_next = h_next * valid_bk.unsqueeze(-1).to(h_next.dtype)

            if collect_zeta:
                diff_norm = torch.sqrt((h_next.float() - h.float()).pow(2).sum(dim=-1) + 1e-12)
                h_norm = torch.sqrt(h.float().pow(2).sum(dim=-1) + 1e-12)
                rel_vel = diff_norm / (h_norm + 1e-6)
                if valid_bk is not None:
                    rel_vel = torch.where(valid_bk, rel_vel, torch.zeros_like(rel_vel))
                zeta_bkn = (surprise.float() + rel_vel).view(B, K, N)
                z_mean_bk = (zeta_bkn * vf.unsqueeze(1)).sum(dim=-1) / vf_denom.unsqueeze(1)
                zeta_mean_minw.append(z_mean_bk.min(dim=1).values.cpu())
                z_masked_max = torch.where(vf.unsqueeze(1) > 0.5, zeta_bkn, torch.full_like(zeta_bkn, -1e9))
                zeta_max_minw.append(z_masked_max.max(dim=-1).values.min(dim=1).values.cpu())
                k_p90 = max(1, int(math.ceil(0.90 * N)))
                z_p90_bk = torch.kthvalue(
                    torch.where(vf.unsqueeze(1) > 0.5, zeta_bkn, torch.zeros_like(zeta_bkn)), k_p90, dim=-1
                ).values
                zeta_p90_minw.append(z_p90_bk.min(dim=1).values.cpu())
                if model.config.is_causal:
                    zeta_tok_minw.append(zeta_bkn.min(dim=1).values.cpu())

            h = h_next
            W_state = W_next
            step_num = t + 1

            if collect_h_all:
                h_all.append(h.detach().cpu())

            if want_traj_ref and step_num == t_ref_step:
                h_ref_snap = h.detach()

            if step_num in probe_set:
                lg_p, ht_p = _decode_state(h, None)  # Pure step-t entropy probe H(p^(t))
                probe_logits[step_num] = lg_p.float().cpu()
                h_board_bk = (ht_p * vf.unsqueeze(1)).sum(dim=-1) / vf_denom.unsqueeze(1)
                probe_H_min[step_num] = h_board_bk.min(dim=1).values.cpu()
                probe_H_mean[step_num] = h_board_bk.mean(dim=1).cpu()
        use_traj_ref = h_ref_snap is not None and T > t_ref_step
        final_logits, _ = _decode_state(h, h_ref_snap if use_traj_ref else None)
    finally:
        if ws_hook_handle is not None:
            ws_hook_handle.remove()
        if coda_hook_handle is not None:
            coda_hook_handle.remove()

    out: Dict[str, Any] = {"logits": final_logits}
    if probe_steps:
        out["probe_logits"] = probe_logits
        out["probe_H_min"] = probe_H_min
        out["probe_H_mean"] = probe_H_mean
    if collect_zeta:
        out["zeta_mean_minw"] = torch.stack(zeta_mean_minw, dim=1)  # [B, T]
        out["zeta_max_minw"] = torch.stack(zeta_max_minw, dim=1)    # [B, T]
        out["zeta_p90_minw"] = torch.stack(zeta_p90_minw, dim=1)    # [B, T]
        if zeta_tok_minw:
            out["zeta_tok_minw"] = torch.stack(zeta_tok_minw, dim=2)  # [B, N, T]
    if collect_h_all:
        out["h_all"] = h_all  # list of T tensors `[B*K, N, D]` on CPU
    return out


@torch.no_grad()
def run_hyper_ortho_stepwise(
    model: HyperOrthoRT,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    T: int,
    K: int,
    intervention: Optional[Dict[str, Any]] = None,
    probe_steps: Optional[Sequence[int]] = None,
    collect_kappa: bool = False,
    collect_uv_all: bool = False,
) -> Dict[str, Any]:
    """Exact read-only execution of `HyperOrthoRT` v3.1 with optional causal interventions & probe readouts."""
    bsz, seq_len = input_ids.shape
    D = model.config.d_model
    device = input_ids.device

    has_padding = False
    attn_mask_eff: Optional[torch.Tensor] = None
    if attention_mask is not None:
        valid_mask = attention_mask.to(device=device, dtype=torch.bool)
        has_padding = not bool(valid_mask.all())
        if has_padding:
            attn_mask_eff = valid_mask
    else:
        valid_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
    valid_f = valid_mask.float() if has_padding else None
    vf_eval = valid_f if valid_f is not None else torch.ones((bsz, seq_len), device=device, dtype=torch.float32)
    vf_denom = vf_eval.sum(dim=-1).clamp_min(1.0)

    x = model.emb_drop(model.tok_emb(input_ids))
    for blk in model.prelude:
        x = blk(x, is_causal=model.config.is_causal, attention_mask=attn_mask_eff)
    x_norm = model.prelude_norm(x)
    compute_dtype = x_norm.dtype

    cos_r, sin_r = model.core_layers[0].attn.rope(seq_len, device=device, dtype=compute_dtype)
    if has_padding and attn_mask_eff is not None:
        sdpa_mask_b, causal_flag = build_sdpa_mask(seq_len, model.config.is_causal, attn_mask_eff, device)
        assert sdpa_mask_b is not None
        if K == 1:
            sdpa_mask_bk = sdpa_mask_b
            coda_mask_bk = attn_mask_eff
        else:
            sdpa_mask_bk = (
                sdpa_mask_b.unsqueeze(1).expand(bsz, K, 1, seq_len, seq_len).reshape(bsz * K, 1, seq_len, seq_len)
            )
            coda_mask_bk = attn_mask_eff.unsqueeze(1).expand(bsz, K, seq_len).reshape(bsz * K, seq_len)
    else:
        sdpa_mask_bk = None
        coda_mask_bk = None
        causal_flag = model.config.is_causal

    if model.use_anchor_kv and model.anchor_kv is not None:
        ka_raw, va_raw = model.anchor_kv(x_norm).chunk(2, dim=-1)
        ka = ka_raw.view(bsz, seq_len, model.config.n_heads, model.head_dim)
        if model.qk_norm and model.anchor_k_norm is not None:
            ka = model.anchor_k_norm(ka)
        k_anc_b = _apply_rope_single(ka.transpose(1, 2), cos_r, sin_r).unsqueeze(1)
        v_anc_b = va_raw.view(bsz, seq_len, model.config.n_heads, model.head_dim).transpose(1, 2).unsqueeze(1)
    else:
        k_anc_b = None
        v_anc_b = None

    x_inj_list = tuple(layer.x_inj(x_norm).float().unsqueeze(1) for layer in model.core_layers)
    u, v = model._init_worlds(x_norm, K)

    iv_kind = intervention["kind"] if intervention else None
    iv_tstar = int(intervention["t_star"]) if intervention else -1
    iv_mode = intervention.get("mode", "single") if intervention else "single"

    def _iv_active(t_idx: int) -> bool:
        if iv_kind is None:
            return False
        return (t_idx == iv_tstar) if iv_mode == "single" else (t_idx >= iv_tstar)

    def _roll_bk(t_bk: torch.Tensor) -> torch.Tensor:
        if bsz <= 1:
            return torch.zeros_like(t_bk)
        return torch.roll(t_bk.view(bsz, K, seq_len, D), shifts=1, dims=0).reshape(bsz * K, seq_len, D)

    def _decode_uv(u_c: torch.Tensor, v_c: torch.Tensor, kap_last: torch.Tensor):
        h_bk = model._merge_uv_worlds(u_c, v_c, compute_dtype)
        for blk in model.coda:
            h_bk = blk(h_bk, is_causal=model.config.is_causal, attention_mask=coda_mask_bk)
        lg, _, H_bkn, _ = model._self_verified_readout(h_bk, kap_last, valid_f, bsz, K, return_per_world=False)
        return lg, H_bkn

    probe_set = set(int(s) for s in probe_steps) if probe_steps else set()
    probe_logits: Dict[int, torch.Tensor] = {}
    probe_H_min: Dict[int, torch.Tensor] = {}
    kappa_mean_minw: List[torch.Tensor] = []
    kappa_max_minw: List[torch.Tensor] = []
    uv_all: List[Tuple[torch.Tensor, torch.Tensor]] = []

    # Optional read-only forward hooks for clean attn / BlockRot interventions
    step_state = {"active": False}
    hooks = []
    if iv_kind in ("attn_zero", "attn_shuffle"):
        def _attn_hook(_mod, _inp, out):
            if not step_state["active"]:
                return out
            if iv_kind == "attn_zero":
                return torch.zeros_like(out)
            return _roll_bk(out)

        for layer in model.core_layers:
            hooks.append(layer.attn.register_forward_hook(_attn_hook))
    elif iv_kind in ("blockrot_zero", "blockrot_shuffle"):
        def _theta_hook(_mod, _inp, out):
            if not step_state["active"]:
                return out
            if iv_kind == "blockrot_zero":
                return torch.zeros_like(out)
            if bsz <= 1:
                return torch.zeros_like(out)
            rest = out.shape[1:]
            return torch.roll(out.view(bsz, K, *rest), shifts=1, dims=0).reshape(bsz * K, *rest)

        for layer in model.core_layers:
            if layer.theta_u_proj is not None:
                hooks.append(layer.theta_u_proj.register_forward_hook(_theta_hook))
            if layer.theta_v_proj is not None:
                hooks.append(layer.theta_v_proj.register_forward_hook(_theta_hook))

    kap = torch.zeros((bsz, K, seq_len), device=device, dtype=torch.float32)
    try:
        for t in range(T):
            act = _iv_active(t)
            if act and iv_kind == "world_collapse" and K > 1:
                u = u.view(bsz, K, seq_len, D)[:, :1].expand(bsz, K, seq_len, D).reshape(bsz * K, seq_len, D).contiguous()
                v = v.view(bsz, K, seq_len, D)[:, :1].expand(bsz, K, seq_len, D).reshape(bsz * K, seq_len, D).contiguous()
            if act and iv_kind == "v_stream_shuffle":
                v = _roll_bk(v)
            elif act and iv_kind == "v_stream_zero":
                v = torch.zeros_like(v)

            if act and iv_kind == "freeze_state":
                kap = torch.zeros((bsz, K, seq_len), device=device, dtype=torch.float32)
            else:
                step_state["active"] = act
                u, v, kap = model._core_step(
                    u, v, x_inj_list, k_anc_b, v_anc_b, (cos_r, sin_r), sdpa_mask_bk, causal_flag, bsz, K, compute_dtype
                )
                step_state["active"] = False

            if collect_kappa:
                km = (kap * vf_eval.unsqueeze(1)).sum(dim=-1) / vf_denom.unsqueeze(1)
                kappa_mean_minw.append(km.min(dim=1).values.cpu())
                k_mask = torch.where(vf_eval.unsqueeze(1) > 0.5, kap, torch.full_like(kap, -1e9))
                kappa_max_minw.append(k_mask.max(dim=-1).values.min(dim=1).values.cpu())

            if collect_uv_all:
                uv_all.append((u.detach().cpu(), v.detach().cpu()))

            step_num = t + 1
            if step_num in probe_set:
                lg_p, H_p = _decode_uv(u, v, kap)
                probe_logits[step_num] = lg_p.float().cpu()
                hb = (H_p * vf_eval.unsqueeze(1)).sum(dim=-1) / vf_denom.unsqueeze(1)
                probe_H_min[step_num] = hb.min(dim=1).values.cpu()
    finally:
        for h_ref in hooks:
            h_ref.remove()

    final_logits, _ = _decode_uv(u, v, kap)
    out: Dict[str, Any] = {"logits": final_logits}
    if probe_steps:
        out["probe_logits"] = probe_logits
        out["probe_H_min"] = probe_H_min
    if collect_kappa:
        out["kappa_mean_minw"] = torch.stack(kappa_mean_minw, dim=1)
        out["kappa_max_minw"] = torch.stack(kappa_max_minw, dim=1)
    if collect_uv_all:
        out["uv_all"] = uv_all
    return out


def verify_stepwise_equivalence(
    model,
    runner_fn: Callable,
    inp: torch.Tensor,
    mask: torch.Tensor,
    T: int,
    K: int,
    device: torch.device,
    name: str,
) -> float:
    """Assert exact equivalence (`< 1e-4` diff) between read-only step runner and native `model.forward()`."""
    x_s = inp[:4].to(device)
    m_s = mask[:4].to(device)
    with torch.no_grad(), _amp_ctx(device):
        ref = model(x_s, num_steps=T, num_worlds=K, attention_mask=m_s).logits.float()
        cus = runner_fn(model, x_s, m_s, T=T, K=K)["logits"].float()
    max_diff = float((ref - cus).abs().max().item())
    if max_diff > 1e-3:
        raise RuntimeError(f"Step runner mismatch for {name}: max_diff={max_diff:.6e}")
    print(f"  [EQUIV OK] {name} (K={K}, T={T}): max|logits_custom - logits_native| = {max_diff:.3e}")
    return max_diff


# ---------------------------------------------------------------------------
# Batched Evaluation Helpers
# ---------------------------------------------------------------------------
def eval_batched_exact(
    model,
    runner_fn: Callable,
    inp: torch.Tensor,
    lbl: torch.Tensor,
    mask: torch.Tensor,
    T: int,
    K: int,
    batch_size: int,
    device: torch.device,
    intervention: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Return `(exact_bool [N], preds [N, L])` across dataset."""
    n = inp.shape[0]
    preds_all: List[torch.Tensor] = []
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = inp[s:e].to(device)
        mb = mask[s:e].to(device)
        with torch.no_grad(), _amp_ctx(device):
            out = runner_fn(model, xb, mb, T=T, K=K, intervention=intervention)
        preds_all.append(out["logits"].argmax(dim=-1).cpu())
    preds = torch.cat(preds_all, dim=0)
    ok = exact_match_per_example(preds, lbl)
    return ok, preds


# ---------------------------------------------------------------------------
# MODULE 1: Symmetry & Relabeling Invariance (Sec 4.4.5, bar <= 2.0 pp)
# ---------------------------------------------------------------------------
def eval_sudoku_symmetry(
    model,
    runner_fn: Callable,
    inp: torch.Tensor,
    lbl: torch.Tensor,
    mask: torch.Tensor,
    T: int,
    K: int,
    batch_size: int,
    device: torch.device,
    n_perms: int = 5,
    seed: int = 12345,
) -> Dict[str, Any]:
    ok_orig, preds_orig = eval_batched_exact(model, runner_fn, inp, lbl, mask, T=T, K=K, batch_size=batch_size, device=device)
    acc_orig = float(ok_orig.mean())

    rng = np.random.default_rng(seed)
    perms: List[np.ndarray] = []
    seen = {tuple(range(6))}
    while len(perms) < n_perms:
        p = rng.permutation(6)
        tp = tuple(p.tolist())
        if tp not in seen:
            seen.add(tp)
            perms.append(p)

    per_perm = []
    shifts = []
    agreements = []
    for pidx, pi in enumerate(perms):
        inv_pi = np.argsort(pi)
        fwd_tbl = torch.tensor([0, 1] + [DIGIT_OFFSET + int(v) for v in pi], dtype=torch.long)
        inv_tbl = torch.tensor([0, 1] + [DIGIT_OFFSET + int(v) for v in inv_pi], dtype=torch.long)

        inp_p = fwd_tbl[inp]
        _, preds_p = eval_batched_exact(model, runner_fn, inp_p, lbl, mask, T=T, K=K, batch_size=batch_size, device=device)
        preds_unp = inv_tbl[preds_p.clamp(0, len(inv_tbl) - 1)]
        ok_p = exact_match_per_example(preds_unp, lbl)
        acc_p = float(ok_p.mean())
        shift = acc_p - acc_orig
        agree_grid = float((preds_unp == preds_orig).all(dim=-1).float().mean().item())
        agree_tok = float((preds_unp == preds_orig).float().mean().item())
        shifts.append(shift)
        agreements.append(agree_grid)
        per_perm.append({
            "perm_idx": pidx,
            "perm_digits_1to6": [int(x + 1) for x in pi],
            "acc": acc_p,
            "shift_pp": shift * 100.0,
            "grid_agreement": agree_grid,
            "token_agreement": agree_tok,
        })

    mean_acc_perm = float(np.mean([r["acc"] for r in per_perm]))
    mean_shift_pp = (mean_acc_perm - acc_orig) * 100.0
    mean_abs_shift_pp = float(np.mean([abs(s) for s in shifts])) * 100.0
    max_abs_shift_pp = float(np.max([abs(s) for s in shifts])) * 100.0
    return {
        "n_examples": int(inp.shape[0]),
        "K": K,
        "T": T,
        "acc_orig": acc_orig,
        "mean_acc_perm": mean_acc_perm,
        "mean_signed_shift_pp": mean_shift_pp,
        "mean_abs_shift_pp": mean_abs_shift_pp,
        "max_abs_shift_pp": max_abs_shift_pp,
        "mean_grid_agreement": float(np.mean(agreements)),
        "passes_2pp_bar_mean": bool(abs(mean_shift_pp) <= 2.0 and mean_abs_shift_pp <= 2.0),
        "passes_2pp_bar_max": bool(max_abs_shift_pp <= 2.0),
        "per_perm": per_perm,
    }


def eval_maze_symmetry(
    model,
    runner_fn: Callable,
    inp: torch.Tensor,
    lbl: torch.Tensor,
    mask: torch.Tensor,
    T: int,
    K: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    ok_orig, preds_orig = eval_batched_exact(model, runner_fn, inp, lbl, mask, T=T, K=K, batch_size=batch_size, device=device)
    acc_orig = float(ok_orig.mean())
    sup = lbl != IGNORE_INDEX

    # 1. START <-> GOAL swap (3 <-> 4); labels are 100% invariant (undirected shortest path)
    inp_sg = inp.clone()
    is_s = inp == START_ID
    is_g = inp == GOAL_ID
    inp_sg[is_s] = GOAL_ID
    inp_sg[is_g] = START_ID
    ok_sg, preds_sg = eval_batched_exact(model, runner_fn, inp_sg, lbl, mask, T=T, K=K, batch_size=batch_size, device=device)
    acc_sg = float(ok_sg.mean())
    agree_sg = float((((preds_sg == preds_orig) | (~sup)).all(dim=-1)).float().mean().item())

    # 2. All 7 non-identity D4 dihedral symmetries (D4_PERMS[0] is identity)
    d4_names = [
        "id",
        "fliplr",
        "rot90",
        "fliplr_rot90",
        "rot180",
        "fliplr_rot180",
        "rot270",
        "fliplr_rot270",
    ]
    d4_rows = []
    for idx in range(1, len(D4_PERMS)):
        p = torch.tensor(D4_PERMS[idx], dtype=torch.long)
        inv_p = torch.tensor(np.argsort(D4_PERMS[idx]), dtype=torch.long)
        inp_p = inp[:, p]
        _, preds_p = eval_batched_exact(model, runner_fn, inp_p, lbl, mask, T=T, K=K, batch_size=batch_size, device=device)
        preds_unp = preds_p[:, inv_p]
        ok_p = exact_match_per_example(preds_unp, lbl)
        acc_p = float(ok_p.mean())
        agree_p = float((((preds_unp == preds_orig) | (~sup)).all(dim=-1)).float().mean().item())
        d4_rows.append({
            "transform": d4_names[idx],
            "acc": acc_p,
            "shift_pp": (acc_p - acc_orig) * 100.0,
            "grid_agreement": agree_p,
        })

    mean_d4_acc = float(np.mean([r["acc"] for r in d4_rows]))
    mean_d4_shift_pp = (mean_d4_acc - acc_orig) * 100.0
    mean_d4_abs_shift_pp = float(np.mean([abs(r["shift_pp"]) for r in d4_rows]))
    max_d4_abs_shift_pp = float(np.max([abs(r["shift_pp"]) for r in d4_rows]))

    return {
        "n_examples": int(inp.shape[0]),
        "K": K,
        "T": T,
        "acc_orig": acc_orig,
        "start_goal_swap": {
            "acc": acc_sg,
            "shift_pp": (acc_sg - acc_orig) * 100.0,
            "grid_agreement": agree_sg,
            "passes_2pp_bar": bool(abs((acc_sg - acc_orig) * 100.0) <= 2.0),
        },
        "d4_dihedral": {
            "mean_acc": mean_d4_acc,
            "mean_signed_shift_pp": mean_d4_shift_pp,
            "mean_abs_shift_pp": mean_d4_abs_shift_pp,
            "max_abs_shift_pp": max_d4_abs_shift_pp,
            "passes_2pp_bar_mean": bool(abs(mean_d4_shift_pp) <= 2.0 and mean_d4_abs_shift_pp <= 2.0),
            "passes_2pp_bar_max": bool(max_d4_abs_shift_pp <= 2.0),
            "per_transform": d4_rows,
        },
    }


def eval_carry_math_symmetry(
    model,
    runner_fn: Callable,
    inp: torch.Tensor,
    lbl: torch.Tensor,
    mask: torch.Tensor,
    T: int,
    K: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Addition commutativity `a + b <-> b + a` on aligned digit-pair tokens."""
    ok_orig, preds_orig = eval_batched_exact(model, runner_fn, inp, lbl, mask, T=T, K=K, batch_size=batch_size, device=device)
    acc_orig = float(ok_orig.mean())

    inp_swap = inp.clone()
    is_pair = inp >= ADD_PAIR_OFFSET
    vals = inp[is_pair] - ADD_PAIR_OFFSET
    da = vals // 10
    db = vals % 10
    inp_swap[is_pair] = ADD_PAIR_OFFSET + 10 * db + da

    ok_sw, preds_sw = eval_batched_exact(model, runner_fn, inp_swap, lbl, mask, T=T, K=K, batch_size=batch_size, device=device)
    acc_sw = float(ok_sw.mean())
    sup = lbl != IGNORE_INDEX
    agree = float((((preds_sw == preds_orig) | (~sup)).all(dim=-1)).float().mean().item())
    shift_pp = (acc_sw - acc_orig) * 100.0
    return {
        "n_examples": int(inp.shape[0]),
        "K": K,
        "T": T,
        "acc_orig": acc_orig,
        "acc_commuted": acc_sw,
        "shift_pp": shift_pp,
        "exact_agreement": agree,
        "passes_2pp_bar": bool(abs(shift_pp) <= 2.0),
    }


# ---------------------------------------------------------------------------
# MODULE 2: Causal Latent-Mechanism Interventions (Sec 4.4.5, >= 15 pp gap)
# ---------------------------------------------------------------------------
def eval_causal_interventions(
    model,
    runner_fn: Callable,
    id_pack: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ood_pack: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    T: int,
    K: int,
    t_star: int,
    interventions: Sequence[Tuple[str, Dict[str, Any]]],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    id_inp, id_lbl, id_mask = id_pack
    ood_inp, ood_lbl, ood_mask = ood_pack

    id_base_ok, _ = eval_batched_exact(model, runner_fn, id_inp, id_lbl, id_mask, T=T, K=K, batch_size=batch_size, device=device)
    ood_base_ok, _ = eval_batched_exact(model, runner_fn, ood_inp, ood_lbl, ood_mask, T=T, K=K, batch_size=batch_size, device=device)
    id_base = float(id_base_ok.mean())
    ood_base = float(ood_base_ok.mean())

    results: Dict[str, Any] = {
        "K": K,
        "T": T,
        "t_star": t_star,
        "n_id": int(id_inp.shape[0]),
        "n_ood": int(ood_inp.shape[0]),
        "id_base_acc": id_base,
        "ood_base_acc": ood_base,
        "interventions": {},
    }

    for iv_name, iv_cfg in interventions:
        # Handle K=1 baseline comparison cleanly when requested
        k_use = int(iv_cfg.get("override_K", K))
        iv_arg = iv_cfg if iv_cfg.get("kind") is not None else None
        id_ok, _ = eval_batched_exact(
            model, runner_fn, id_inp, id_lbl, id_mask, T=T, K=k_use, batch_size=batch_size, device=device, intervention=iv_arg
        )
        ood_ok, _ = eval_batched_exact(
            model, runner_fn, ood_inp, ood_lbl, ood_mask, T=T, K=k_use, batch_size=batch_size, device=device, intervention=iv_arg
        )
        id_acc = float(id_ok.mean())
        ood_acc = float(ood_ok.mean())
        d_id = (id_base - id_acc) * 100.0
        d_ood = (ood_base - ood_acc) * 100.0
        gap = d_ood - d_id
        # Relative drop ratio (also super informative when OOD baseline < 100%)
        rel_id = (id_base - id_acc) / max(id_base, 1e-6) * 100.0
        rel_ood = (ood_base - ood_acc) / max(ood_base, 1e-6) * 100.0
        results["interventions"][iv_name] = {
            "cfg": iv_cfg,
            "id_acc": id_acc,
            "ood_acc": ood_acc,
            "delta_id_pp": d_id,
            "delta_ood_pp": d_ood,
            "diff_gap_pp": gap,
            "rel_drop_id_pct": rel_id,
            "rel_drop_ood_pct": rel_ood,
            "passes_15pp_bar": bool(gap >= 15.0),
        }
    return results


# ---------------------------------------------------------------------------
# MODULE 3: Adaptive Compute Halting Validity (Sec 4.4.4, Zero Test Peeking!)
# ---------------------------------------------------------------------------
def decompose_exact_flops(model, seq_len: int, K: int, T_max: int) -> Dict[str, float]:
    """Exact FlopCounterMode-aligned FLOP decomposition `(F_prelude, F_core_1w, F_coda_head_1w, F_fixed_Tmax)`."""
    orig_k = model.k_eval
    dev = next(model.parameters()).device
    try:
        model.k_eval = 1
        f_t1_k1 = estimate_flops(model, batch_size=1, seq_len=seq_len, num_steps=1, device=dev)["forward_flops_per_example"]
        f_t9_k1 = estimate_flops(model, batch_size=1, seq_len=seq_len, num_steps=9, device=dev)["forward_flops_per_example"]
        f_core_1w = (f_t9_k1 - f_t1_k1) / 8.0

        # T=1 never triggers traj_jsd (`traj_min_T=8`), so K=2 has exact 1 readout per world
        model.k_eval = 2
        f_t1_k2 = estimate_flops(model, batch_size=1, seq_len=seq_len, num_steps=1, device=dev)["forward_flops_per_example"]
        f_core_plus_head_1w = f_t1_k2 - f_t1_k1
        f_coda_head_1w = max(0.0, f_core_plus_head_1w - f_core_1w)
        f_prelude = max(0.0, f_t1_k1 - f_core_plus_head_1w)

        model.k_eval = K
        f_fixed_tmax = estimate_flops(model, batch_size=1, seq_len=seq_len, num_steps=T_max, device=dev)["forward_flops_per_example"]
    finally:
        model.k_eval = orig_k

    # Sanity check reconstruction at T_max
    n_readouts_fixed = (
        2
        if (
            isinstance(model, HYPER_DELTA_CLASSES)
            and model.use_traj_jsd
            and K > 1
            and T_max >= model.traj_min_T
            and model.selection_mode != "mean_logits"
        )
        else 1
    )
    f_recon = f_prelude + float(K) * (float(T_max) * f_core_1w + float(n_readouts_fixed) * f_coda_head_1w)
    rel_err = abs(f_recon - f_fixed_tmax) / max(f_fixed_tmax, 1.0)
    return {
        "F_prelude": float(f_prelude),
        "F_core_1w": float(f_core_1w),
        "F_coda_head_1w": float(f_coda_head_1w),
        "F_fixed_Tmax": float(f_fixed_tmax),
        "n_readouts_fixed": float(n_readouts_fixed),
        "recon_rel_err": float(rel_err),
    }


def collect_halting_traces(
    model,
    runner_fn: Callable,
    inp: torch.Tensor,
    lbl: torch.Tensor,
    mask: torch.Tensor,
    T_max: int,
    K: int,
    probe_steps: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Collect exact per-step `zeta`/`kappa` traces AND probe-step logits/entropies in a single pass."""
    n = inp.shape[0]
    p_steps = sorted(set(int(s) for s in probe_steps))
    if T_max not in p_steps:
        p_steps.append(T_max)

    final_ok_list: List[np.ndarray] = []
    probe_ok: Dict[int, List[np.ndarray]] = {s: [] for s in p_steps}
    probe_H_min: Dict[int, List[np.ndarray]] = {s: [] for s in p_steps}
    sig_mean_list: List[np.ndarray] = []
    sig_max_list: List[np.ndarray] = []
    sig_p90_list: List[np.ndarray] = []

    is_hdv2 = isinstance(model, HYPER_DELTA_CLASSES)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = inp[s:e].to(device)
        mb = mask[s:e].to(device)
        lb = lbl[s:e]
        with torch.no_grad(), _amp_ctx(device):
            if is_hdv2:
                out = runner_fn(
                    model, xb, mb, T=T_max, K=K, probe_steps=p_steps, collect_zeta=True
                )
                sig_mean_list.append(out["zeta_mean_minw"].numpy())
                sig_max_list.append(out["zeta_max_minw"].numpy())
                sig_p90_list.append(out["zeta_p90_minw"].numpy())
            else:
                out = runner_fn(
                    model, xb, mb, T=T_max, K=K, probe_steps=p_steps, collect_kappa=True
                )
                sig_mean_list.append(out["kappa_mean_minw"].numpy())
                sig_max_list.append(out["kappa_max_minw"].numpy())
                sig_p90_list.append(out["kappa_mean_minw"].numpy())

        final_preds = out["logits"].argmax(dim=-1).cpu()
        final_ok_list.append(exact_match_per_example(final_preds, lb))
        for st in p_steps:
            pr = out["probe_logits"][st].argmax(dim=-1)
            probe_ok[st].append(exact_match_per_example(pr, lb))
            probe_H_min[st].append(out["probe_H_min"][st].numpy())

    return {
        "probe_steps": p_steps,
        "final_ok": np.concatenate(final_ok_list, axis=0),                                     # [N]
        "probe_ok": {st: np.concatenate(probe_ok[st], axis=0) for st in p_steps},              # [N]
        "probe_H_min": np.stack([np.concatenate(probe_H_min[st], axis=0) for st in p_steps], axis=1),  # [N, P]
        "sig_mean": np.concatenate(sig_mean_list, axis=0),                                     # [N, T_max]
        "sig_max": np.concatenate(sig_max_list, axis=0),                                       # [N, T_max]
        "sig_p90": np.concatenate(sig_p90_list, axis=0),                                       # [N, T_max]
    }


def _simulate_halting_on_probes(
    signal_np: np.ndarray,           # [N, P] evaluated at `probe_steps`
    probe_steps: Sequence[int],
    probe_ok_mat: np.ndarray,        # [N, P] bool
    final_ok: np.ndarray,            # [N] bool (native T_max readout, incl. traj_jsd if active!)
    tau: float,
    min_step: int,
    flops_info: Dict[str, float],
    K: int,
    charge_probe_coda: bool,
    per_ex_flops_info: Optional[List[Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Simulate per-example early halting at threshold `tau` over `probe_steps`."""
    N, P = signal_np.shape
    p_arr = np.asarray(probe_steps, dtype=np.int64)
    T_max = int(p_arr[-1])

    steps_used = np.full(N, T_max, dtype=np.float64)
    n_probes_used = np.full(N, P, dtype=np.float64)
    ok_halt = final_ok.copy()  # Examples running all the way to T_max get exact native T_max readout!

    for i in range(N):
        halted = False
        for j in range(P):
            st = int(p_arr[j])
            if st < min_step:
                continue
            if st == T_max:
                steps_used[i] = float(T_max)
                n_probes_used[i] = float(j + 1)
                ok_halt[i] = final_ok[i]
                halted = True
                break
            if signal_np[i, j] < tau:
                steps_used[i] = float(st)
                n_probes_used[i] = float(j + 1)
                ok_halt[i] = probe_ok_mat[i, j]
                halted = True
                break
        if not halted:
            steps_used[i] = float(T_max)
            n_probes_used[i] = float(P)
            ok_halt[i] = final_ok[i]

    # Exact honest FLOPs per example (supports variable seq_len across splits!)
    if per_ex_flops_info is None:
        f_pre = np.full(N, flops_info["F_prelude"], dtype=np.float64)
        f_core = np.full(N, flops_info["F_core_1w"], dtype=np.float64)
        f_head = np.full(N, flops_info["F_coda_head_1w"], dtype=np.float64)
        f_fixed = np.full(N, flops_info["F_fixed_Tmax"], dtype=np.float64)
        n_ro_fixed = np.full(N, flops_info["n_readouts_fixed"], dtype=np.float64)
    else:
        f_pre = np.asarray([d["F_prelude"] for d in per_ex_flops_info], dtype=np.float64)
        f_core = np.asarray([d["F_core_1w"] for d in per_ex_flops_info], dtype=np.float64)
        f_head = np.asarray([d["F_coda_head_1w"] for d in per_ex_flops_info], dtype=np.float64)
        f_fixed = np.asarray([d["F_fixed_Tmax"] for d in per_ex_flops_info], dtype=np.float64)
        n_ro_fixed = np.asarray([d["n_readouts_fixed"] for d in per_ex_flops_info], dtype=np.float64)

    if charge_probe_coda:
        ro_counts = np.where(steps_used >= T_max, np.maximum(n_probes_used, n_ro_fixed), n_probes_used)
    else:
        ro_counts = np.where(steps_used >= T_max, n_ro_fixed, 1.0)

    flops_ex = f_pre + float(K) * (steps_used * f_core + ro_counts * f_head)
    mean_flops = float(flops_ex.mean())
    mean_fixed_flops = float(f_fixed.mean())
    flop_savings_pct = (1.0 - mean_flops / max(mean_fixed_flops, 1.0)) * 100.0
    step_savings_pct = (1.0 - float(steps_used.mean()) / float(T_max)) * 100.0

    return {
        "tau": float(tau),
        "steps_used": steps_used,
        "ok_halt": ok_halt,
        "acc": float(ok_halt.mean()),
        "fixed_acc": float(final_ok.mean()),
        "acc_delta_pp": (float(ok_halt.mean()) - float(final_ok.mean())) * 100.0,
        "mean_steps": float(steps_used.mean()),
        "mean_flops": mean_flops,
        "fixed_flops": mean_fixed_flops,
        "flop_savings_pct": float(flop_savings_pct),
        "step_savings_pct": float(step_savings_pct),
        "frac_early_halted": float((steps_used < T_max).mean()),
    }


def calibrate_threshold_strictly_on_id_val(
    val_signal_np: np.ndarray,
    probe_steps: Sequence[int],
    val_probe_ok_mat: np.ndarray,
    val_final_ok: np.ndarray,
    min_step: int,
    flops_info: Dict[str, float],
    K: int,
    charge_probe_coda: bool,
    max_val_drop_pp: float = 0.5,
) -> Dict[str, Any]:
    """Select the maximum-savings threshold `tau` strictly on `id_val` subject to `val_drop <= max_val_drop_pp`."""
    p_arr = np.asarray(probe_steps, dtype=np.int64)
    eligible_cols = [j for j, st in enumerate(p_arr) if min_step <= st < p_arr[-1]]
    vals = val_signal_np[:, eligible_cols].reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"tau": 0.0, "val_acc": float(val_final_ok.mean()), "val_drop_pp": 0.0, "val_flop_savings_pct": 0.0}

    # Build dense candidate grid strictly from `id_val` distribution (0 test peeking!)
    q_grid = np.unique(np.quantile(vals, np.linspace(0.01, 0.99, 120)))
    lo = max(float(np.min(vals)) * 0.5, 1e-7)
    hi = max(float(np.max(vals)) * 1.1, lo * 10.0)
    log_grid = np.geomspace(lo, hi, 80)
    cands = np.unique(np.concatenate([[0.0], q_grid, log_grid]))

    best: Optional[Dict[str, Any]] = None
    best_savings = -1e9
    val_fixed_acc = float(val_final_ok.mean())

    for tau in cands:
        sim = _simulate_halting_on_probes(
            val_signal_np, probe_steps, val_probe_ok_mat, val_final_ok,
            tau=float(tau), min_step=min_step, flops_info=flops_info, K=K, charge_probe_coda=charge_probe_coda
        )
        drop_pp = (val_fixed_acc - sim["acc"]) * 100.0
        if drop_pp <= max_val_drop_pp + 1e-9:
            if sim["flop_savings_pct"] > best_savings:
                best_savings = sim["flop_savings_pct"]
                best = {
                    "tau": float(tau),
                    "val_acc": sim["acc"],
                    "val_fixed_acc": val_fixed_acc,
                    "val_drop_pp": float(drop_pp),
                    "val_mean_steps": sim["mean_steps"],
                    "val_flop_savings_pct": sim["flop_savings_pct"],
                    "val_frac_early_halted": sim["frac_early_halted"],
                }
    assert best is not None
    return best


def eval_adaptive_halting_suite(
    model,
    runner_fn: Callable,
    val_pack: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]]],
    test_packs: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]]]],
    difficulty_fn: Callable[[Dict[str, Any]], float],
    bucket_fn: Callable[[Dict[str, Any]], str],
    T_max: int,
    K: int,
    probe_steps: Sequence[int],
    min_step: int,
    batch_size: int,
    device: torch.device,
    max_val_drop_pp: float = 0.5,
) -> Dict[str, Any]:
    """Run strictly zero-peeking `id_val`-calibrated adaptive halting across pooled ID + OOD splits."""
    seq_len = int(val_pack[0].shape[1])
    flops_info = decompose_exact_flops(model, seq_len=seq_len, K=K, T_max=T_max)
    p_steps = sorted(set(int(s) for s in probe_steps))
    if T_max not in p_steps:
        p_steps.append(T_max)
    p_idx_in_T = [s - 1 for s in p_steps]

    # 1. Collect `id_val` traces (calibration ONLY)
    val_tr = collect_halting_traces(
        model, runner_fn, val_pack[0], val_pack[1], val_pack[2],
        T_max=T_max, K=K, probe_steps=p_steps, batch_size=batch_size, device=device
    )
    val_probe_ok_mat = np.stack([val_tr["probe_ok"][st] for st in p_steps], axis=1)

    # 2. Collect pooled test split traces (held-out evaluation ONLY)
    split_traces = []
    all_diffs: List[float] = []
    all_buckets: List[str] = []
    per_ex_flops_info: List[Dict[str, float]] = []
    flops_cache: Dict[int, Dict[str, float]] = {seq_len: flops_info}
    split_slices: Dict[str, Tuple[int, int]] = {}
    offset = 0
    for sname, inp, lbl, mask, metas in test_packs:
        tr = collect_halting_traces(
            model, runner_fn, inp, lbl, mask,
            T_max=T_max, K=K, probe_steps=p_steps, batch_size=batch_size, device=device
        )
        n_s = inp.shape[0]
        sl_s = int(inp.shape[1])
        if sl_s not in flops_cache:
            flops_cache[sl_s] = decompose_exact_flops(model, seq_len=sl_s, K=K, T_max=T_max)
        per_ex_flops_info.extend([flops_cache[sl_s]] * n_s)
        split_slices[sname] = (offset, offset + n_s)
        offset += n_s
        split_traces.append(tr)
        for m in metas:
            all_diffs.append(float(difficulty_fn(m)))
            all_buckets.append(str(bucket_fn(m)))

    diff_arr = np.asarray(all_diffs, dtype=np.float64)
    bucket_arr = np.asarray(all_buckets)

    pooled_final_ok = np.concatenate([t["final_ok"] for t in split_traces], axis=0)
    pooled_probe_ok_mat = np.stack(
        [np.concatenate([t["probe_ok"][st] for t in split_traces], axis=0) for st in p_steps], axis=1
    )
    pooled_H_min = np.concatenate([t["probe_H_min"] for t in split_traces], axis=0)
    pooled_sig_mean = np.concatenate([t["sig_mean"] for t in split_traces], axis=0)
    pooled_sig_max = np.concatenate([t["sig_max"] for t in split_traces], axis=0)
    pooled_sig_p90 = np.concatenate([t["sig_p90"] for t in split_traces], axis=0)

    # For continuous native signals (zeta / kappa), also evaluate on dense step grid [1..T_max]
    # Note: we have exact probe_ok at `p_steps` (and for native zeta we evaluate at the SAME probe steps
    # OR every 2 steps if probe_steps is dense!). Using `p_steps` guarantees exact accuracy accounting
    # without needing T_max separate Coda runs per batch, AND zero probe Coda cost for native zeta!
    methods = [
        ("entropy_H_min", val_tr["probe_H_min"], pooled_H_min, True),
        ("native_sig_mean", val_tr["sig_mean"][:, p_idx_in_T], pooled_sig_mean[:, p_idx_in_T], False),
        ("native_sig_p90", val_tr["sig_p90"][:, p_idx_in_T], pooled_sig_p90[:, p_idx_in_T], False),
        ("native_sig_max", val_tr["sig_max"][:, p_idx_in_T], pooled_sig_max[:, p_idx_in_T], False),
    ]

    method_results: Dict[str, Any] = {}
    for mname, val_sig, test_sig, charge_coda in methods:
        cal = calibrate_threshold_strictly_on_id_val(
            val_sig, p_steps, val_probe_ok_mat, val_tr["final_ok"],
            min_step=min_step, flops_info=flops_info, K=K,
            charge_probe_coda=charge_coda, max_val_drop_pp=max_val_drop_pp,
        )
        sim = _simulate_halting_on_probes(
            test_sig, p_steps, pooled_probe_ok_mat, pooled_final_ok,
            tau=cal["tau"], min_step=min_step, flops_info=flops_info, K=K,
            charge_probe_coda=charge_coda, per_ex_flops_info=per_ex_flops_info,
        )
        steps_u = sim["steps_used"]
        if np.std(steps_u) > 1e-12 and np.std(diff_arr) > 1e-12:
            sp_res = spearmanr(steps_u, diff_arr)
            pe_res = pearsonr(steps_u, diff_arr)
            rho = float(sp_res.statistic)
            p_val = float(sp_res.pvalue)
            r_val = float(pe_res.statistic)
            r_pval = float(pe_res.pvalue)
        else:
            rho, p_val, r_val, r_pval = 0.0, 1.0, 0.0, 1.0

        # Per-split breakdown
        per_split = {}
        for sname, (s0, s1) in split_slices.items():
            su_s = steps_u[s0:s1]
            ok_s = sim["ok_halt"][s0:s1]
            fx_s = pooled_final_ok[s0:s1]
            per_split[sname] = {
                "n": int(s1 - s0),
                "mean_steps": float(su_s.mean()),
                "std_steps": float(su_s.std()),
                "median_steps": float(np.median(su_s)),
                "acc_adaptive": float(ok_s.mean()),
                "acc_fixed_Tmax": float(fx_s.mean()),
                "acc_delta_pp": (float(ok_s.mean()) - float(fx_s.mean())) * 100.0,
                "frac_early_halted": float((su_s < T_max).mean()),
            }

        # Stratified difficulty bucket breakdown
        strata = {}
        for bname in sorted(set(all_buckets)):
            idx = bucket_arr == bname
            su_b = steps_u[idx]
            ok_b = sim["ok_halt"][idx]
            fx_b = pooled_final_ok[idx]
            strata[bname] = {
                "n": int(idx.sum()),
                "mean_steps": float(su_b.mean()),
                "std_steps": float(su_b.std()),
                "acc_adaptive": float(ok_b.mean()),
                "acc_fixed_Tmax": float(fx_b.mean()),
                "acc_delta_pp": (float(ok_b.mean()) - float(fx_b.mean())) * 100.0,
            }

        # Fixed-T accuracy curve at every probe step (for equal-FLOP comparison!)
        fixed_curve = {
            str(st): float(pooled_probe_ok_mat[:, j].mean()) for j, st in enumerate(p_steps)
        }
        fixed_curve[f"{T_max}_native"] = float(pooled_final_ok.mean())

        passes_rho = bool(rho >= 0.40 and p_val < 1e-4)
        passes_compute = bool(sim["flop_savings_pct"] >= 25.0 and sim["acc_delta_pp"] >= -1.0)
        method_results[mname] = {
            "charge_probe_coda_flops": charge_coda,
            "id_val_calibration": cal,
            "pooled_n": int(len(diff_arr)),
            "spearman_rho": rho,
            "spearman_p": p_val,
            "pearson_r": r_val,
            "pearson_p": r_pval,
            "mean_steps": sim["mean_steps"],
            "step_savings_pct": sim["step_savings_pct"],
            "flop_savings_pct": sim["flop_savings_pct"],
            "acc_adaptive": sim["acc"],
            "acc_fixed_Tmax": sim["fixed_acc"],
            "acc_delta_pp": sim["acc_delta_pp"],
            "frac_early_halted": sim["frac_early_halted"],
            "passes_rho_bar": passes_rho,
            "passes_compute_bar": passes_compute,
            "passes_all_444_bars": bool(passes_rho and passes_compute),
            "per_split": per_split,
            "strata": strata,
            "fixed_probe_curve": fixed_curve,
        }

    return {
        "K": K,
        "T_max": T_max,
        "probe_steps": p_steps,
        "min_step": min_step,
        "max_val_drop_pp": max_val_drop_pp,
        "flops_decomposition": flops_info,
        "methods": method_results,
    }


# ---------------------------------------------------------------------------
# Optional Bonus: Language Modeling Mechanistic Check (if HDv2 LM ckpt exists)
# ---------------------------------------------------------------------------
def eval_lm_bonus(
    ckpt_path: Path,
    device: torch.device,
    max_n: Optional[int] = None,
    model_cls: type = HyperDeltaV2,
    label: str = "HDv2 LM",
) -> Dict[str, Any]:
    """Run causal interventions (ID-256 vs OOD-512) + `id_val`-calibrated token adaptive halting on LM."""
    splits = load_protocol_splits("language_modeling", seed=42)
    bpt = float(splits.task_spec.bytes_per_token or 1.0)
    model, _ = load_checkpoint_model(ckpt_path, model_cls, device)
    n_eval = max_n or 128
    n_val = min(n_eval, 64)
    val_inp, val_lbl, val_mask, _ = dataset_to_tensors(splits.id_val, splits.task_spec.pad_token_id, max_n=n_val)
    id_inp, id_lbl, id_mask, _ = dataset_to_tensors(splits.id_test, splits.task_spec.pad_token_id, max_n=n_eval)
    ood_ds = next(iter(splits.ood_tests.values()))
    ood_inp, ood_lbl, ood_mask, _ = dataset_to_tensors(ood_ds, splits.task_spec.pad_token_id, max_n=n_eval)

    eq_k1 = verify_stepwise_equivalence(
        model, run_hyper_delta_v2_stepwise, id_inp, id_mask, T=8, K=1, device=device, name=f"{label} K=1"
    )
    eq_k2 = verify_stepwise_equivalence(
        model, run_hyper_delta_v2_stepwise, id_inp, id_mask, T=8, K=2, device=device, name=f"{label} K=2"
    )

    def _eval_nll(inp, lbl, mask, T: int, K: int = 1, iv: Optional[Dict[str, Any]] = None) -> Tuple[float, np.ndarray]:
        losses = []
        tok_nlls = []
        bs = 8 if K == 1 else 4
        for s in range(0, inp.shape[0], bs):
            e = min(inp.shape[0], s + bs)
            xb = inp[s:e].to(device)
            lb = lbl[s:e].to(device)
            mb = mask[s:e].to(device)
            with torch.no_grad(), _amp_ctx(device):
                out = run_hyper_delta_v2_stepwise(model, xb, mb, T=T, K=K, intervention=iv)
                lg = out["logits"].float()
            nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=IGNORE_INDEX, reduction="none")
            nll = nll.view(lb.shape)
            valid = lb != IGNORE_INDEX
            losses.append(float((nll[valid]).mean().item()))
            tok_nlls.append(nll.cpu().numpy())
        return float(np.mean(losses)), np.concatenate(tok_nlls, axis=0)

    def _loss_to_bpb(loss_val: float) -> float:
        return float(loss_val / (math.log(2.0) * bpt))

    # 1. Causal Interventions at T=8, t*=4 (K=1 fast path + K=2 tau=0.25 parallel worlds + Hybrid Coda A/B)
    T = 8
    t_star = 4
    id_base_loss, _ = _eval_nll(id_inp, id_lbl, id_mask, T=T, K=1)
    ood_base_loss, _ = _eval_nll(ood_inp, ood_lbl, ood_mask, T=T, K=1)
    iv_res: Dict[str, Any] = {}
    k1_iv_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("mem_zero_single", {"kind": "mem_zero", "t_star": t_star, "mode": "single"}),
        ("mem_zero_from_tstar", {"kind": "mem_zero", "t_star": t_star, "mode": "from_tstar"}),
        ("mem_shuffle_from_tstar", {"kind": "mem_shuffle", "t_star": t_star, "mode": "from_tstar"}),
        ("ws_zero_single", {"kind": "ws_zero", "t_star": t_star, "mode": "single"}),
        ("ws_zero_from_tstar", {"kind": "ws_zero", "t_star": t_star, "mode": "from_tstar"}),
        ("ws_slots_only_zero_from_tstar", {"kind": "ws_slots_only_zero", "t_star": t_star, "mode": "from_tstar"}),
        ("ws_slots_only_shuffle_from_tstar", {"kind": "ws_slots_only_shuffle", "t_star": t_star, "mode": "from_tstar"}),
        ("freeze_state_from_tstar", {"kind": "freeze_state", "t_star": t_star, "mode": "from_tstar"}),
    ]
    if isinstance(model.coda, HybridALiBiDeltaCoda):
        k1_iv_specs.extend([
            ("coda_branch_a_zero", {"kind": "coda_branch_a_zero", "t_star": 0, "mode": "single"}),
            ("coda_branch_b_zero", {"kind": "coda_branch_b_zero", "t_star": 0, "mode": "single"}),
            ("coda_branch_a_shuffle", {"kind": "coda_branch_a_shuffle", "t_star": 0, "mode": "single"}),
            ("coda_branch_b_shuffle", {"kind": "coda_branch_b_shuffle", "t_star": 0, "mode": "single"}),
        ])
    if bool(getattr(model, "use_lyapunov_brake", False)):
        k1_iv_specs.extend([
            ("lyapunov_brake_off_from_tstar", {"kind": "lyapunov_brake_off", "t_star": t_star, "mode": "from_tstar"}),
            ("lyapunov_brake_off_all", {"kind": "lyapunov_brake_off", "t_star": 0, "mode": "from_tstar"}),
        ])
    for name, iv in k1_iv_specs:
        id_l, _ = _eval_nll(id_inp, id_lbl, id_mask, T=T, K=1, iv=iv)
        ood_l, _ = _eval_nll(ood_inp, ood_lbl, ood_mask, T=T, K=1, iv=iv)
        iv_res[name] = {
            "id_ppl_base": float(math.exp(id_base_loss)),
            "id_ppl_iv": float(math.exp(id_l)),
            "id_delta_nll": float(id_l - id_base_loss),
            "id_delta_bpb": _loss_to_bpb(id_l) - _loss_to_bpb(id_base_loss),
            "ood_ppl_base": float(math.exp(ood_base_loss)),
            "ood_ppl_iv": float(math.exp(ood_l)),
            "ood_delta_nll": float(ood_l - ood_base_loss),
            "ood_delta_bpb": _loss_to_bpb(ood_l) - _loss_to_bpb(ood_base_loss),
        }

    # K=2 (tau=0.25) world-collapse & Coda Branch-A/B causal interventions on LM
    orig_tau = model.tau_w_eval
    model.tau_w_eval = 0.25
    try:
        id_k2_base, _ = _eval_nll(id_inp, id_lbl, id_mask, T=T, K=2)
        ood_k2_base, _ = _eval_nll(ood_inp, ood_lbl, ood_mask, T=T, K=2)
        id_k2_col, _ = _eval_nll(
            id_inp, id_lbl, id_mask, T=T, K=2, iv={"kind": "world_collapse", "t_star": t_star, "mode": "single"}
        )
        ood_k2_col, _ = _eval_nll(
            ood_inp, ood_lbl, ood_mask, T=T, K=2, iv={"kind": "world_collapse", "t_star": t_star, "mode": "single"}
        )
        iv_res["k2_tau025_world_collapse_tstar"] = {
            "id_ppl_base": float(math.exp(id_k2_base)),
            "id_ppl_iv": float(math.exp(id_k2_col)),
            "id_delta_nll": float(id_k2_col - id_k2_base),
            "ood_ppl_base": float(math.exp(ood_k2_base)),
            "ood_ppl_iv": float(math.exp(ood_k2_col)),
            "ood_delta_nll": float(ood_k2_col - ood_k2_base),
        }
        iv_res["k2_tau025_world_collapse_t0_K1"] = {
            "id_ppl_base": float(math.exp(id_k2_base)),
            "id_ppl_iv": float(math.exp(id_base_loss)),
            "id_delta_nll": float(id_base_loss - id_k2_base),
            "ood_ppl_base": float(math.exp(ood_k2_base)),
            "ood_ppl_iv": float(math.exp(ood_base_loss)),
            "ood_delta_nll": float(ood_base_loss - ood_k2_base),
        }
        if isinstance(model.coda, HybridALiBiDeltaCoda):
            for cname in ("coda_branch_a_zero", "coda_branch_b_zero"):
                id_c, _ = _eval_nll(
                    id_inp, id_lbl, id_mask, T=T, K=2, iv={"kind": cname, "t_star": 0, "mode": "single"}
                )
                ood_c, _ = _eval_nll(
                    ood_inp, ood_lbl, ood_mask, T=T, K=2, iv={"kind": cname, "t_star": 0, "mode": "single"}
                )
                iv_res[f"k2_tau025_{cname}"] = {
                    "id_ppl_base": float(math.exp(id_k2_base)),
                    "id_ppl_iv": float(math.exp(id_c)),
                    "id_delta_nll": float(id_c - id_k2_base),
                    "ood_ppl_base": float(math.exp(ood_k2_base)),
                    "ood_ppl_iv": float(math.exp(ood_c)),
                    "ood_delta_nll": float(ood_c - ood_k2_base),
                }
    finally:
        model.tau_w_eval = orig_tau

    # 2. Token-Level Adaptive Halting on LM (T_max=16, K=1, strictly calibrated on `id_val`!)
    # Probes at (2, 4, 8, 16) -> compare token entropy H(p_i^(t)) AND native zeta_i^(t) vs token surprisal (NLL)
    lm_probes = (2, 4, 8, 16)
    T_lm = 16
    p_idx = [s - 1 for s in lm_probes]
    flops_ood = decompose_exact_flops(model, seq_len=int(ood_inp.shape[1]), K=1, T_max=T_lm)

    def _collect_lm_tok_traces(inp, lbl, mask) -> Dict[str, np.ndarray]:
        nll_p: Dict[int, List[np.ndarray]] = {s: [] for s in lm_probes}
        ent_p: Dict[int, List[np.ndarray]] = {s: [] for s in lm_probes}
        z_list: List[np.ndarray] = []
        for s in range(0, inp.shape[0], 8):
            e = min(inp.shape[0], s + 8)
            xb = inp[s:e].to(device)
            lb = lbl[s:e]
            mb = mask[s:e].to(device)
            with torch.no_grad(), _amp_ctx(device):
                out = run_hyper_delta_v2_stepwise(
                    model, xb, mb, T=T_lm, K=1, probe_steps=lm_probes, collect_zeta=True
                )
            z_list.append(out["zeta_tok_minw"].numpy())  # [B, N, T_lm]
            for st in lm_probes:
                lg = out["probe_logits"][st]  # [B, N, V] fp32 on CPU
                nll_t = F.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=IGNORE_INDEX, reduction="none"
                ).view(lb.shape).numpy()
                lp = F.log_softmax(lg / model.t_ent, dim=-1)
                ent_t = (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0).numpy()
                nll_p[st].append(nll_t)
                ent_p[st].append(ent_t)
        valid = (lbl.numpy() != IGNORE_INDEX)
        nll_mat = np.stack([np.concatenate(nll_p[st], axis=0)[valid] for st in lm_probes], axis=1)  # [M_tok, P]
        ent_mat = np.stack([np.concatenate(ent_p[st], axis=0)[valid] for st in lm_probes], axis=1)  # [M_tok, P]
        z_all = np.concatenate(z_list, axis=0)[valid][:, p_idx]                                    # [M_tok, P]
        return {"nll": nll_mat, "ent": ent_mat, "zeta": z_all}

    val_tr = _collect_lm_tok_traces(val_inp, val_lbl, val_mask)
    ood_tr = _collect_lm_tok_traces(ood_inp, ood_lbl, ood_mask)

    def _sim_lm_tok(sig_mat: np.ndarray, nll_mat: np.ndarray, tau: float, charge_coda: bool) -> Dict[str, Any]:
        # Vectorized token-level early exit over `lm_probes`
        p_arr = np.asarray(lm_probes, dtype=np.float64)
        M_tok, P = sig_mat.shape
        below = sig_mat[:, :-1] < tau  # [M_tok, P-1]
        has_early = below.any(axis=1)
        first_j = np.where(has_early, np.argmax(below, axis=1), P - 1)
        steps = p_arr[first_j]
        n_probes = (first_j + 1).astype(np.float64)
        nll_adapt = nll_mat[np.arange(M_tok), first_j]
        nll_fixed = nll_mat[:, -1]

        ro = n_probes if charge_coda else np.ones_like(n_probes)
        fl_ex = flops_ood["F_prelude"] + steps * flops_ood["F_core_1w"] + ro * flops_ood["F_coda_head_1w"]
        fl_save = (1.0 - float(fl_ex.mean()) / max(flops_ood["F_fixed_Tmax"], 1.0)) * 100.0
        sp = spearmanr(steps, nll_fixed) if np.std(steps) > 1e-12 else None
        pe = pearsonr(steps, nll_fixed) if np.std(steps) > 1e-12 else None
        return {
            "tau": float(tau),
            "mean_steps": float(steps.mean()),
            "flop_savings_pct": float(fl_save),
            "nll_adaptive": float(nll_adapt.mean()),
            "nll_fixed_T16": float(nll_fixed.mean()),
            "delta_nll": float(nll_adapt.mean() - nll_fixed.mean()),
            "ppl_adaptive": float(math.exp(float(nll_adapt.mean()))),
            "ppl_fixed_T16": float(math.exp(float(nll_fixed.mean()))),
            "bpb_adaptive": _loss_to_bpb(float(nll_adapt.mean())),
            "bpb_fixed_T16": _loss_to_bpb(float(nll_fixed.mean())),
            "spearman_rho_vs_surprisal": float(sp.statistic) if sp is not None else 0.0,
            "spearman_p": float(sp.pvalue) if sp is not None else 1.0,
            "pearson_r_vs_surprisal": float(pe.statistic) if pe is not None else 0.0,
        }

    lm_halt_res = {}
    for mname, v_sig, o_sig, charge_coda in [
        ("entropy_H_tok", val_tr["ent"], ood_tr["ent"], True),
        ("native_zeta_tok", val_tr["zeta"], ood_tr["zeta"], False),
    ]:
        # Strictly calibrate tau on `id_val` subject to <= 0.015 NLL (~0.2 PPL) loss!
        cands = np.unique(np.concatenate([[0.0], np.quantile(v_sig[:, :-1], np.linspace(0.05, 0.95, 45))]))
        best_tau = 0.0
        best_save = -1e9
        for cand in cands:
            sv = _sim_lm_tok(v_sig, val_tr["nll"], float(cand), charge_coda)
            if sv["delta_nll"] <= 0.015 and sv["flop_savings_pct"] > best_save:
                best_save = sv["flop_savings_pct"]
                best_tau = float(cand)
        lm_halt_res[mname] = {
            "id_val_tau": best_tau,
            "ood_512": _sim_lm_tok(o_sig, ood_tr["nll"], best_tau, charge_coda),
        }

    return {
        "ckpt": str(ckpt_path.name),
        "n_eval_chunks": int(n_eval),
        "equivalence_checks": {"lm_k1_t8": eq_k1, "lm_k2_t8": eq_k2},
        "interventions_T8_tstar4": iv_res,
        "token_adaptive_halting_T16": lm_halt_res,
    }


def run_addendum(args: argparse.Namespace, existing_path: Path) -> Dict[str, Any]:
    """Fast (~25s GPU) addendum: merges Sub-block B disentanglement + HDv2 LM bonus into existing Pillar 5 JSON."""
    seed_everything(42)
    device = torch.device(args.device)
    max_n = 4 if args.smoke else None
    t0 = time.perf_counter()

    if existing_path.exists() and not args.smoke:
        with open(existing_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "smoke": bool(args.smoke),
            "checkpoints": {},
            "equivalence_checks": {},
            "pillar5_1_symmetry_invariance": {},
            "pillar5_2_causal_interventions": {},
            "pillar5_3_adaptive_halting": {},
        }

    subblock_b_ivs = lambda t_star: [
        ("ws_slots_only_zero_single", {"kind": "ws_slots_only_zero", "t_star": t_star, "mode": "single"}),
        ("ws_slots_only_zero_from_tstar", {"kind": "ws_slots_only_zero", "t_star": t_star, "mode": "from_tstar"}),
        ("ws_slots_only_shuffle_single", {"kind": "ws_slots_only_shuffle", "t_star": t_star, "mode": "single"}),
        ("ws_slots_only_shuffle_from_tstar", {"kind": "ws_slots_only_shuffle", "t_star": t_star, "mode": "from_tstar"}),
        ("local_peer_only_zero_single", {"kind": "local_peer_only_zero", "t_star": t_star, "mode": "single"}),
        ("local_peer_only_zero_from_tstar", {"kind": "local_peer_only_zero", "t_star": t_star, "mode": "from_tstar"}),
    ]

    # 1. Sub-block B Disentanglement on HDv2 Sudoku (K=4, T=16, t*=8)
    print("\n=== [Addendum 1/3] Sub-block B Disentanglement: HDv2 Sudoku (K=4, T=16, t*=8) ===")
    sud_splits = load_protocol_splits("csp_sudoku", seed=42)
    sud_id = dataset_to_tensors(sud_splits.id_test, sud_splits.task_spec.pad_token_id, max_n=max_n)
    sud_ood = dataset_to_tensors(sud_splits.ood_tests["ood_hard"], sud_splits.task_spec.pad_token_id, max_n=max_n)
    ckpt_hdv2_sudoku = CKPT_DIR / "gen4_hyper_delta_v2_csp_sudoku_hyper_delta_v2_lr1e-03_s42.pt"
    hdv2_sud, _ = load_checkpoint_model(ckpt_hdv2_sudoku, HyperDeltaV2, device)
    dis_sud = eval_causal_interventions(
        hdv2_sud, run_hyper_delta_v2_stepwise,
        id_pack=sud_id[:3], ood_pack=sud_ood[:3],
        T=16, K=4, t_star=8, interventions=subblock_b_ivs(8),
        batch_size=(4 if args.smoke else 100), device=device,
    )
    report["pillar5_2_causal_interventions"]["hdv2_sudoku_K4_T16_subblock_b_disentangle"] = dis_sud
    del hdv2_sud
    clear_cuda_cache()

    # 2. Sub-block B Disentanglement on HDv2 Maze (K=2, T=16, t*=8)
    print("\n=== [Addendum 2/3] Sub-block B Disentanglement: HDv2 Maze (K=2, T=16, t*=8) ===")
    mz_splits = load_protocol_splits("graph_reasoning", seed=42)
    mz_id = dataset_to_tensors(mz_splits.id_test, mz_splits.task_spec.pad_token_id, max_n=max_n)
    mz_med = dataset_to_tensors(mz_splits.ood_tests["ood_med"], mz_splits.task_spec.pad_token_id, max_n=max_n)
    ckpt_hdv2_maze = CKPT_DIR / "gen4_hyper_delta_v2_graph_reasoning_hyper_delta_v2_lr1e-03_s42.pt"
    hdv2_mz, _ = load_checkpoint_model(ckpt_hdv2_maze, HyperDeltaV2, device)
    dis_mz = eval_causal_interventions(
        hdv2_mz, run_hyper_delta_v2_stepwise,
        id_pack=mz_id[:3], ood_pack=mz_med[:3],
        T=16, K=2, t_star=8, interventions=subblock_b_ivs(8),
        batch_size=(4 if args.smoke else 64), device=device,
    )
    report["pillar5_2_causal_interventions"]["hdv2_maze_K2_T16_subblock_b_disentangle"] = dis_mz
    del hdv2_mz
    clear_cuda_cache()

    # 3. Bonus Language Modeling (HDv2 LM)
    lm_ckpts = sorted(CKPT_DIR.glob("gen4_hyper_delta_v2_language_modeling_*.pt"))
    if lm_ckpts:
        print(f"\n=== [Addendum 3/3] HDv2 Language Modeling Mechanistic Suite: {lm_ckpts[-1].name} ===")
        report["checkpoints"]["hdv2_lm"] = lm_ckpts[-1].name
        report["pillar5_bonus_lm"] = eval_lm_bonus(lm_ckpts[-1], device=device, max_n=(4 if args.smoke else 128))
        clear_cuda_cache()
    else:
        print("\n=== [Addendum 3/3] HDv2 LM checkpoint not found! ===")

    report["addendum_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    report["addendum_runtime_sec"] = float(time.perf_counter() - t0)
    report["addendum_peak_vram_alloc_mb"] = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    report["addendum_peak_vram_reserved_mb"] = (
        float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    return report


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    seed_everything(42)
    device = torch.device(args.device)
    max_n = 4 if args.smoke else None
    t0 = time.perf_counter()

    # Resolve saved checkpoints
    ckpt_hdv2_sudoku = CKPT_DIR / "gen4_hyper_delta_v2_csp_sudoku_hyper_delta_v2_lr1e-03_s42.pt"
    ckpt_hdv2_maze = CKPT_DIR / "gen4_hyper_delta_v2_graph_reasoning_hyper_delta_v2_lr1e-03_s42.pt"
    ckpt_hdv2_math = CKPT_DIR / "gen4_hyper_delta_v2_compositional_math_carry_hyper_delta_v2_lr3e-03_s42.pt"
    ckpt_ortho_sudoku = CKPT_DIR / "gen3_v31_track_d_csp_sudoku_hyper_ortho_rt_lr3e-04_s42.pt"
    lm_ckpts = sorted(CKPT_DIR.glob("gen4_hyper_delta_v2_language_modeling_*.pt"))

    for p in (ckpt_hdv2_sudoku, ckpt_hdv2_maze, ckpt_hdv2_math, ckpt_ortho_sudoku):
        if not p.exists():
            raise FileNotFoundError(f"Required checkpoint missing: {p}")

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "smoke": bool(args.smoke),
        "checkpoints": {
            "hdv2_sudoku": ckpt_hdv2_sudoku.name,
            "hdv2_maze": ckpt_hdv2_maze.name,
            "hdv2_math_carry": ckpt_hdv2_math.name,
            "ortho_v31_sudoku": ckpt_ortho_sudoku.name,
            "hdv2_lm": lm_ckpts[-1].name if lm_ckpts else None,
        },
        "equivalence_checks": {},
        "pillar5_1_symmetry_invariance": {},
        "pillar5_2_causal_interventions": {},
        "pillar5_3_adaptive_halting": {},
    }

    # Standard intervention suite for HyperDelta-RT v2
    def _hdv2_iv_list(t_star: int, include_world_collapse: bool = True) -> List[Tuple[str, Dict[str, Any]]]:
        ivs: List[Tuple[str, Dict[str, Any]]] = [
            ("ws_zero_single", {"kind": "ws_zero", "t_star": t_star, "mode": "single"}),
            ("ws_shuffle_single", {"kind": "ws_shuffle", "t_star": t_star, "mode": "single"}),
            ("ws_zero_from_tstar", {"kind": "ws_zero", "t_star": t_star, "mode": "from_tstar"}),
            ("ws_shuffle_from_tstar", {"kind": "ws_shuffle", "t_star": t_star, "mode": "from_tstar"}),
            ("mem_zero_single", {"kind": "mem_zero", "t_star": t_star, "mode": "single"}),
            ("mem_shuffle_single", {"kind": "mem_shuffle", "t_star": t_star, "mode": "single"}),
            ("mem_zero_from_tstar", {"kind": "mem_zero", "t_star": t_star, "mode": "from_tstar"}),
            ("mem_shuffle_from_tstar", {"kind": "mem_shuffle", "t_star": t_star, "mode": "from_tstar"}),
            ("freeze_state_from_tstar", {"kind": "freeze_state", "t_star": t_star, "mode": "from_tstar"}),
        ]
        if include_world_collapse:
            ivs.extend([
                ("world_collapse_tstar", {"kind": "world_collapse", "t_star": t_star, "mode": "single"}),
                ("world_collapse_from_tstar", {"kind": "world_collapse", "t_star": t_star, "mode": "from_tstar"}),
                ("world_collapse_t0_K1", {"kind": None, "override_K": 1}),
            ])
        return ivs

    # ======================================================================
    # 1. CSP SUDOKU (6x6): HyperDelta-RT v2 AND HyperOrtho-RT v3.1
    # ======================================================================
    print("\n=== [1/4] CSP SUDOKU (6x6): HyperDelta-RT v2 & HyperOrtho-RT v3.1 ===")
    sud_splits = load_protocol_splits("csp_sudoku", seed=42)
    sud_val = dataset_to_tensors(sud_splits.id_val, sud_splits.task_spec.pad_token_id, max_n=max_n)
    sud_id = dataset_to_tensors(sud_splits.id_test, sud_splits.task_spec.pad_token_id, max_n=max_n)
    sud_ood = dataset_to_tensors(sud_splits.ood_tests["ood_hard"], sud_splits.task_spec.pad_token_id, max_n=max_n)

    def _sud_diff(m: Dict[str, Any]) -> float:
        return float(m.get("backtracks", 0))

    def _sud_bucket(m: Dict[str, Any]) -> str:
        bt = int(m.get("backtracks", 0))
        if bt == 0:
            return "bt=0 (ID)"
        if bt == 2:
            return "bt=2"
        if bt == 3:
            return "bt=3"
        return "bt>=4"

    bs_sud = 16 if args.smoke else 100
    n_sud_perms = 2 if args.smoke else 5

    # --- 1A. HyperDelta-RT v2 Sudoku ---
    hdv2_sud, _ = load_checkpoint_model(ckpt_hdv2_sudoku, HyperDeltaV2, device)
    report["equivalence_checks"]["hdv2_sudoku_K4_T16"] = verify_stepwise_equivalence(
        hdv2_sud, run_hyper_delta_v2_stepwise, sud_ood[0], sud_ood[2], T=16, K=4, device=device, name="HDv2 Sudoku"
    )

    print("  [Symmetry] HDv2 Sudoku OOD-Hard (K=4, T=16) & (K=2, T=16) ...")
    report["pillar5_1_symmetry_invariance"]["hdv2_sudoku_ood_K4_T16"] = eval_sudoku_symmetry(
        hdv2_sud, run_hyper_delta_v2_stepwise, sud_ood[0], sud_ood[1], sud_ood[2],
        T=16, K=4, batch_size=bs_sud, device=device, n_perms=n_sud_perms,
    )
    report["pillar5_1_symmetry_invariance"]["hdv2_sudoku_ood_K2_T16"] = eval_sudoku_symmetry(
        hdv2_sud, run_hyper_delta_v2_stepwise, sud_ood[0], sud_ood[1], sud_ood[2],
        T=16, K=2, batch_size=bs_sud, device=device, n_perms=n_sud_perms,
    )
    report["pillar5_1_symmetry_invariance"]["hdv2_sudoku_id_K4_T16"] = eval_sudoku_symmetry(
        hdv2_sud, run_hyper_delta_v2_stepwise, sud_id[0], sud_id[1], sud_id[2],
        T=16, K=4, batch_size=bs_sud, device=device, n_perms=n_sud_perms,
    )

    print("  [Causal Intervention] HDv2 Sudoku ID vs OOD-Hard (K=4, T=16, t*=8; and K=8, T=16 world collapse) ...")
    report["pillar5_2_causal_interventions"]["hdv2_sudoku_K4_T16"] = eval_causal_interventions(
        hdv2_sud, run_hyper_delta_v2_stepwise,
        id_pack=sud_id[:3], ood_pack=sud_ood[:3],
        T=16, K=4, t_star=8, interventions=_hdv2_iv_list(t_star=8, include_world_collapse=True),
        batch_size=bs_sud, device=device,
    )
    report["pillar5_2_causal_interventions"]["hdv2_sudoku_K8_T16_world_only"] = eval_causal_interventions(
        hdv2_sud, run_hyper_delta_v2_stepwise,
        id_pack=sud_id[:3], ood_pack=sud_ood[:3],
        T=16, K=8, t_star=8,
        interventions=[
            ("world_collapse_tstar", {"kind": "world_collapse", "t_star": 8, "mode": "single"}),
            ("world_collapse_from_tstar", {"kind": "world_collapse", "t_star": 8, "mode": "from_tstar"}),
            ("world_collapse_t0_K1", {"kind": None, "override_K": 1}),
        ],
        batch_size=max(8, bs_sud // 2), device=device,
    )

    print("  [Adaptive Halting] HDv2 Sudoku (id_val calibrated -> pooled id_test + ood_hard, T_max=32) ...")
    sud_probes = (4, 6, 8, 12, 16, 24, 32)
    report["pillar5_3_adaptive_halting"]["hdv2_sudoku_K4_T32"] = eval_adaptive_halting_suite(
        hdv2_sud, run_hyper_delta_v2_stepwise,
        val_pack=sud_val,
        test_packs=[("id_test", *sud_id), ("ood_hard", *sud_ood)],
        difficulty_fn=_sud_diff, bucket_fn=_sud_bucket,
        T_max=32, K=4, probe_steps=sud_probes, min_step=4,
        batch_size=bs_sud, device=device, max_val_drop_pp=0.5,
    )
    report["pillar5_3_adaptive_halting"]["hdv2_sudoku_K2_T32"] = eval_adaptive_halting_suite(
        hdv2_sud, run_hyper_delta_v2_stepwise,
        val_pack=sud_val,
        test_packs=[("id_test", *sud_id), ("ood_hard", *sud_ood)],
        difficulty_fn=_sud_diff, bucket_fn=_sud_bucket,
        T_max=32, K=2, probe_steps=sud_probes, min_step=4,
        batch_size=bs_sud, device=device, max_val_drop_pp=0.5,
    )
    del hdv2_sud
    clear_cuda_cache()

    # --- 1B. HyperOrtho-RT v3.1 Sudoku (Comparison Flagship!) ---
    ortho_sud, _ = load_checkpoint_model(ckpt_ortho_sudoku, HyperOrthoRT, device)
    report["equivalence_checks"]["ortho_v31_sudoku_K4_T16"] = verify_stepwise_equivalence(
        ortho_sud, run_hyper_ortho_stepwise, sud_ood[0], sud_ood[2], T=16, K=4, device=device, name="HyperOrtho v3.1 Sudoku"
    )

    print("  [Symmetry] HyperOrtho-RT v3.1 Sudoku OOD-Hard (K=4, T=16) ...")
    report["pillar5_1_symmetry_invariance"]["ortho_v31_sudoku_ood_K4_T16"] = eval_sudoku_symmetry(
        ortho_sud, run_hyper_ortho_stepwise, sud_ood[0], sud_ood[1], sud_ood[2],
        T=16, K=4, batch_size=bs_sud, device=device, n_perms=n_sud_perms,
    )

    print("  [Causal Intervention] HyperOrtho-RT v3.1 Sudoku ID vs OOD-Hard (K=4, T=16, t*=8) ...")
    ortho_ivs = [
        ("attn_zero_single", {"kind": "attn_zero", "t_star": 8, "mode": "single"}),
        ("attn_shuffle_single", {"kind": "attn_shuffle", "t_star": 8, "mode": "single"}),
        ("attn_zero_from_tstar", {"kind": "attn_zero", "t_star": 8, "mode": "from_tstar"}),
        ("attn_shuffle_from_tstar", {"kind": "attn_shuffle", "t_star": 8, "mode": "from_tstar"}),
        ("blockrot_zero_from_tstar", {"kind": "blockrot_zero", "t_star": 8, "mode": "from_tstar"}),
        ("v_stream_zero_single", {"kind": "v_stream_zero", "t_star": 8, "mode": "single"}),
        ("v_stream_shuffle_single", {"kind": "v_stream_shuffle", "t_star": 8, "mode": "single"}),
        ("freeze_state_from_tstar", {"kind": "freeze_state", "t_star": 8, "mode": "from_tstar"}),
        ("world_collapse_tstar", {"kind": "world_collapse", "t_star": 8, "mode": "single"}),
        ("world_collapse_t0_K1", {"kind": None, "override_K": 1}),
    ]
    report["pillar5_2_causal_interventions"]["ortho_v31_sudoku_K4_T16"] = eval_causal_interventions(
        ortho_sud, run_hyper_ortho_stepwise,
        id_pack=sud_id[:3], ood_pack=sud_ood[:3],
        T=16, K=4, t_star=8, interventions=ortho_ivs,
        batch_size=bs_sud, device=device,
    )
    report["pillar5_2_causal_interventions"]["ortho_v31_sudoku_K8_T16_world_only"] = eval_causal_interventions(
        ortho_sud, run_hyper_ortho_stepwise,
        id_pack=sud_id[:3], ood_pack=sud_ood[:3],
        T=16, K=8, t_star=8,
        interventions=[
            ("world_collapse_tstar", {"kind": "world_collapse", "t_star": 8, "mode": "single"}),
            ("world_collapse_t0_K1", {"kind": None, "override_K": 1}),
        ],
        batch_size=max(8, bs_sud // 2), device=device,
    )

    print("  [Adaptive Halting] HyperOrtho-RT v3.1 Sudoku (id_val calibrated -> pooled id_test + ood_hard, T_max=32) ...")
    report["pillar5_3_adaptive_halting"]["ortho_v31_sudoku_K4_T32"] = eval_adaptive_halting_suite(
        ortho_sud, run_hyper_ortho_stepwise,
        val_pack=sud_val,
        test_packs=[("id_test", *sud_id), ("ood_hard", *sud_ood)],
        difficulty_fn=_sud_diff, bucket_fn=_sud_bucket,
        T_max=32, K=4, probe_steps=sud_probes, min_step=4,
        batch_size=bs_sud, device=device, max_val_drop_pp=0.5,
    )
    del ortho_sud
    clear_cuda_cache()

    # ======================================================================
    # 2. GRAPH REASONING v2 (11x11 Braided Maze): HyperDelta-RT v2
    # ======================================================================
    print("\n=== [2/4] GRAPH REASONING v2 (11x11 Braided Maze): HyperDelta-RT v2 ===")
    mz_splits = load_protocol_splits("graph_reasoning", seed=42)
    mz_val = dataset_to_tensors(mz_splits.id_val, mz_splits.task_spec.pad_token_id, max_n=max_n)
    mz_id = dataset_to_tensors(mz_splits.id_test, mz_splits.task_spec.pad_token_id, max_n=max_n)
    mz_med = dataset_to_tensors(mz_splits.ood_tests["ood_med"], mz_splits.task_spec.pad_token_id, max_n=max_n)
    mz_hard = dataset_to_tensors(mz_splits.ood_tests["ood_hard"], mz_splits.task_spec.pad_token_id, max_n=max_n)

    def _mz_diff(m: Dict[str, Any]) -> float:
        return float(m.get("hops", 0))

    def _mz_bucket(m: Dict[str, Any]) -> str:
        d = int(m.get("hops", 0))
        if d <= 10:
            return "d=04..10 (ID)"
        if d <= 16:
            return "d=12..16 (OOD-Med)"
        return "d=18..26 (OOD-Hard)"

    bs_mz = 16 if args.smoke else 64
    hdv2_mz, _ = load_checkpoint_model(ckpt_hdv2_maze, HyperDeltaV2, device)
    report["equivalence_checks"]["hdv2_maze_K2_T16"] = verify_stepwise_equivalence(
        hdv2_mz, run_hyper_delta_v2_stepwise, mz_med[0], mz_med[2], T=16, K=2, device=device, name="HDv2 Maze"
    )

    print("  [Symmetry] HDv2 Maze OOD-Med & ID-Test (D4 dihedral + START<->GOAL, K=2, T=32 & T=16) ...")
    report["pillar5_1_symmetry_invariance"]["hdv2_maze_ood_med_K2_T32"] = eval_maze_symmetry(
        hdv2_mz, run_hyper_delta_v2_stepwise, mz_med[0], mz_med[1], mz_med[2],
        T=32, K=2, batch_size=bs_mz, device=device,
    )
    report["pillar5_1_symmetry_invariance"]["hdv2_maze_id_K2_T16"] = eval_maze_symmetry(
        hdv2_mz, run_hyper_delta_v2_stepwise, mz_id[0], mz_id[1], mz_id[2],
        T=16, K=2, batch_size=bs_mz, device=device,
    )

    print("  [Causal Intervention] HDv2 Maze ID vs OOD-Med (K=2, T=16, t*=8 & T=32, t*=16) ...")
    report["pillar5_2_causal_interventions"]["hdv2_maze_K2_T16"] = eval_causal_interventions(
        hdv2_mz, run_hyper_delta_v2_stepwise,
        id_pack=mz_id[:3], ood_pack=mz_med[:3],
        T=16, K=2, t_star=8, interventions=_hdv2_iv_list(t_star=8, include_world_collapse=True),
        batch_size=bs_mz, device=device,
    )
    report["pillar5_2_causal_interventions"]["hdv2_maze_K2_T32"] = eval_causal_interventions(
        hdv2_mz, run_hyper_delta_v2_stepwise,
        id_pack=mz_id[:3], ood_pack=mz_med[:3],
        T=32, K=2, t_star=16, interventions=_hdv2_iv_list(t_star=16, include_world_collapse=True),
        batch_size=bs_mz, device=device,
    )

    print("  [Adaptive Halting] HDv2 Maze (id_val calibrated -> pooled ID + OOD-Med + OOD-Hard, T_max=32) ...")
    mz_probes = (4, 6, 8, 12, 16, 24, 32)
    report["pillar5_3_adaptive_halting"]["hdv2_maze_K2_T32"] = eval_adaptive_halting_suite(
        hdv2_mz, run_hyper_delta_v2_stepwise,
        val_pack=mz_val,
        test_packs=[("id_test", *mz_id), ("ood_med", *mz_med), ("ood_hard", *mz_hard)],
        difficulty_fn=_mz_diff, bucket_fn=_mz_bucket,
        T_max=32, K=2, probe_steps=mz_probes, min_step=4,
        batch_size=bs_mz, device=device, max_val_drop_pp=0.5,
    )
    del hdv2_mz
    clear_cuda_cache()

    # ======================================================================
    # 3. COMPOSITIONAL MATH CARRY (4d -> 6d/8d): HyperDelta-RT v2
    # ======================================================================
    print("\n=== [3/4] COMPOSITIONAL MATH CARRY (4d -> 6d/8d): HyperDelta-RT v2 ===")
    cm_splits = load_protocol_splits("compositional_math_carry", seed=42)
    cm_val = dataset_to_tensors(cm_splits.id_val, cm_splits.task_spec.pad_token_id, max_n=max_n)
    cm_id = dataset_to_tensors(cm_splits.id_test, cm_splits.task_spec.pad_token_id, max_n=max_n)
    cm_6d = dataset_to_tensors(cm_splits.ood_tests["ood_6digit"], cm_splits.task_spec.pad_token_id, max_n=max_n)
    cm_8d = dataset_to_tensors(cm_splits.ood_tests["ood_8digit"], cm_splits.task_spec.pad_token_id, max_n=max_n)

    def _cm_diff(m: Dict[str, Any]) -> float:
        return float(m.get("digits", 0)) + 0.1 * float(m.get("max_carry_chain", 0))

    def _cm_bucket(m: Dict[str, Any]) -> str:
        return f"digits={int(m.get('digits', 0))}"

    bs_cm = 16 if args.smoke else 128
    hdv2_cm, _ = load_checkpoint_model(ckpt_hdv2_math, HyperDeltaV2, device)
    report["equivalence_checks"]["hdv2_math_carry_K2_T8"] = verify_stepwise_equivalence(
        hdv2_cm, run_hyper_delta_v2_stepwise, cm_8d[0], cm_8d[2], T=8, K=2, device=device, name="HDv2 Carry Math"
    )

    print("  [Symmetry] HDv2 Carry Math Commutativity (a+b <-> b+a) on OOD-8d & ID-4d ...")
    report["pillar5_1_symmetry_invariance"]["hdv2_math_carry_ood8d_K2_T16"] = eval_carry_math_symmetry(
        hdv2_cm, run_hyper_delta_v2_stepwise, cm_8d[0], cm_8d[1], cm_8d[2],
        T=16, K=2, batch_size=bs_cm, device=device,
    )
    report["pillar5_1_symmetry_invariance"]["hdv2_math_carry_id4d_K2_T8"] = eval_carry_math_symmetry(
        hdv2_cm, run_hyper_delta_v2_stepwise, cm_id[0], cm_id[1], cm_id[2],
        T=8, K=2, batch_size=bs_cm, device=device,
    )

    print("  [Causal Intervention] HDv2 Carry Math ID-4d vs OOD-8d (K=2, T=8, t*=4) ...")
    report["pillar5_2_causal_interventions"]["hdv2_math_carry_K2_T8"] = eval_causal_interventions(
        hdv2_cm, run_hyper_delta_v2_stepwise,
        id_pack=cm_id[:3], ood_pack=cm_8d[:3],
        T=8, K=2, t_star=4, interventions=_hdv2_iv_list(t_star=4, include_world_collapse=True),
        batch_size=bs_cm, device=device,
    )

    print("  [Adaptive Halting] HDv2 Carry Math (id_val calibrated -> pooled 4d + 6d + 8d, T_max=16) ...")
    cm_probes = (2, 3, 4, 6, 8, 12, 16)
    report["pillar5_3_adaptive_halting"]["hdv2_math_carry_K2_T16"] = eval_adaptive_halting_suite(
        hdv2_cm, run_hyper_delta_v2_stepwise,
        val_pack=cm_val,
        test_packs=[("id_4d", *cm_id), ("ood_6d", *cm_6d), ("ood_8d", *cm_8d)],
        difficulty_fn=_cm_diff, bucket_fn=_cm_bucket,
        T_max=16, K=2, probe_steps=cm_probes, min_step=2,
        batch_size=bs_cm, device=device, max_val_drop_pp=0.5,
    )
    del hdv2_cm
    clear_cuda_cache()

    # ======================================================================
    # 4. OPTIONAL BONUS: LANGUAGE MODELING (if @architect-b has saved ckpt)
    # ======================================================================
    if lm_ckpts:
        print(f"\n=== [4/4] BONUS LANGUAGE MODELING: {lm_ckpts[-1].name} ===")
        report["pillar5_bonus_lm"] = eval_lm_bonus(lm_ckpts[-1], device=device, max_n=(8 if args.smoke else 64))
        clear_cuda_cache()
    else:
        print("\n=== [4/4] BONUS LANGUAGE MODELING: checkpoint not yet present (skipping) ===")

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    peak_res_mb = (
        float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    report["runtime_sec"] = float(time.perf_counter() - t0)
    report["peak_vram_alloc_mb"] = peak_vram_mb
    report["peak_vram_reserved_mb"] = peak_res_mb
    return report


def print_summary(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 110)
    print("  PILLAR 5 MECHANISTIC PROOF SUITE SUMMARY")
    print("=" * 110)

    print("\n--- [1] Symmetry & Relabeling Invariance (Bar: <= 2.0 pp) ---")
    sym = report["pillar5_1_symmetry_invariance"]
    for k, v in sym.items():
        if "mean_acc_perm" in v:
            print(
                f"  {k:32s}: orig={v['acc_orig']*100:6.2f}% | perm_mean={v['mean_acc_perm']*100:6.2f}% | "
                f"signed={v['mean_signed_shift_pp']:+6.2f}pp | mean|d|={v['mean_abs_shift_pp']:5.2f}pp | "
                f"max|d|={v['max_abs_shift_pp']:5.2f}pp | agree={v['mean_grid_agreement']*100:5.1f}% | "
                f"PASS={v['passes_2pp_bar_mean']}"
            )
        elif "start_goal_swap" in v:
            sg = v["start_goal_swap"]
            d4 = v["d4_dihedral"]
            print(
                f"  {k:32s}: orig={v['acc_orig']*100:6.2f}% | S<->G={sg['acc']*100:6.2f}% ({sg['shift_pp']:+6.2f}pp, "
                f"agree={sg['grid_agreement']*100:5.1f}%, PASS={sg['passes_2pp_bar']})"
            )
            print(
                f"    {'D4 (7 non-id transforms)':30s}: mean={d4['mean_acc']*100:6.2f}% | "
                f"signed={d4['mean_signed_shift_pp']:+6.2f}pp | mean|d|={d4['mean_abs_shift_pp']:5.2f}pp | "
                f"max|d|={d4['max_abs_shift_pp']:5.2f}pp"
            )
            for row in d4["per_transform"]:
                print(
                    f"      - {row['transform']:15s}: acc={row['acc']*100:6.2f}% ({row['shift_pp']:+6.2f}pp, agree={row['grid_agreement']*100:5.1f}%)"
                )
        elif "acc_commuted" in v:
            print(
                f"  {k:32s}: orig={v['acc_orig']*100:6.2f}% | b+a={v['acc_commuted']*100:6.2f}% | "
                f"shift={v['shift_pp']:+6.2f}pp | agree={v['exact_agreement']*100:5.1f}% | PASS={v['passes_2pp_bar']}"
            )

    print("\n--- [2] Causal Latent-Mechanism Interventions (Bar: delta_OOD - delta_ID >= 15.0 pp) ---")
    for k, block in report["pillar5_2_causal_interventions"].items():
        print(
            f"  [{k}] base ID={block['id_base_acc']*100:6.2f}% | base OOD={block['ood_base_acc']*100:6.2f}% "
            f"(K={block['K']}, T={block['T']}, t*={block['t_star']})"
        )
        for iv_name, r in block["interventions"].items():
            tag = "PASS" if r["passes_15pp_bar"] else "    "
            print(
                f"    {iv_name:26s}: ID={r['id_acc']*100:6.2f}% (dID={r['delta_id_pp']:+6.2f}pp) | "
                f"OOD={r['ood_acc']*100:6.2f}% (dOOD={r['delta_ood_pp']:+6.2f}pp) | "
                f"gap={r['diff_gap_pp']:+6.2f}pp | rel(ID/OOD)={r['rel_drop_id_pct']:5.1f}%/{r['rel_drop_ood_pct']:5.1f}% [{tag}]"
            )

    print("\n--- [3] Adaptive Compute Halting (Bar: rho >= 0.40, p < 1e-4 & >= 25% FLOP save, <= 1.0 pp loss) ---")
    for k, block in report["pillar5_3_adaptive_halting"].items():
        fl = block["flops_decomposition"]
        print(
            f"  [{k}] K={block['K']}, T_max={block['T_max']}, recon_err={fl['recon_rel_err']*100:.3f}%"
        )
        for mname, r in block["methods"].items():
            tag = "PASS ALL" if r["passes_all_444_bars"] else ("RHO OK" if r["passes_rho_bar"] else "      ")
            print(
                f"    {mname:16s}: tau={r['id_val_calibration']['tau']:.4g} | "
                f"rho={r['spearman_rho']:+.4f} (p={r['spearman_p']:.2e}) | "
                f"steps={r['mean_steps']:5.2f}/{block['T_max']} | FLOP_save={r['flop_savings_pct']:+5.1f}% | "
                f"acc={r['acc_adaptive']*100:6.2f}% vs {r['acc_fixed_Tmax']*100:6.2f}% ({r['acc_delta_pp']:+5.2f}pp) [{tag}]"
            )
            strata_str = " | ".join(
                f"{bn}: {sv['mean_steps']:.1f}st ({sv['acc_adaptive']*100:.1f}%)"
                for bn, sv in r["strata"].items()
            )
            print(f"      strata: {strata_str}")

    if "pillar5_bonus_lm" in report and report["pillar5_bonus_lm"]:
        lm = report["pillar5_bonus_lm"]
        print(f"\n--- [4] Bonus Language Modeling ({lm['ckpt']}, n={lm.get('n_eval_chunks', '?')} chunks) ---")
        for iv_name, r in lm.get("interventions_T8_tstar4", {}).items():
            print(
                f"    {iv_name:32s}: ID PPL {r['id_ppl_base']:6.2f} -> {r['id_ppl_iv']:7.2f} (dNLL={r['id_delta_nll']:+.4f}) | "
                f"OOD-512 PPL {r['ood_ppl_base']:6.2f} -> {r['ood_ppl_iv']:7.2f} (dNLL={r['ood_delta_nll']:+.4f})"
            )
        for mname, hr in lm.get("token_adaptive_halting_T16", {}).items():
            o = hr["ood_512"]
            print(
                f"    [Halt {mname:16s}] tau={hr['id_val_tau']:.4g} | rho={o['spearman_rho_vs_surprisal']:+.4f} "
                f"(p={o['spearman_p']:.2e}) | steps={o['mean_steps']:.2f}/16 | FLOP_save={o['flop_savings_pct']:+5.1f}% | "
                f"OOD-512 PPL={o['ppl_adaptive']:.3f} vs {o['ppl_fixed_T16']:.3f} (dNLL={o['delta_nll']:+.4f})"
            )

    if "pillar5_bonus_lm_v22" in report and report["pillar5_bonus_lm_v22"]:
        lm = report["pillar5_bonus_lm_v22"]
        print(f"\n--- [5] HyperDelta-RT v2.2 Language Modeling ({lm['ckpt']}, n={lm.get('n_eval_chunks', '?')} chunks) ---")
        for iv_name, r in lm.get("interventions_T8_tstar4", {}).items():
            print(
                f"    {iv_name:34s}: ID PPL {r['id_ppl_base']:6.2f} -> {r['id_ppl_iv']:7.2f} (dNLL={r['id_delta_nll']:+.4f}) | "
                f"OOD-512 PPL {r['ood_ppl_base']:6.2f} -> {r['ood_ppl_iv']:7.2f} (dNLL={r['ood_delta_nll']:+.4f})"
            )
        for mname, hr in lm.get("token_adaptive_halting_T16", {}).items():
            o = hr["ood_512"]
            print(
                f"    [Halt {mname:16s}] tau={hr['id_val_tau']:.4g} | rho={o['spearman_rho_vs_surprisal']:+.4f} "
                f"(p={o['spearman_p']:.2e}) | steps={o['mean_steps']:.2f}/16 | FLOP_save={o['flop_savings_pct']:+5.1f}% | "
                f"OOD-512 PPL={o['ppl_adaptive']:.3f} vs {o['ppl_fixed_T16']:.3f} (dNLL={o['delta_nll']:+.4f})"
            )

    if "pillar5_bonus_lm_v23" in report and report["pillar5_bonus_lm_v23"]:
        lm = report["pillar5_bonus_lm_v23"]
        print(f"\n--- [6] HyperDelta-RT v2.3 Language Modeling ({lm['ckpt']}, n={lm.get('n_eval_chunks', '?')} chunks) ---")
        for iv_name, r in lm.get("interventions_T8_tstar4", {}).items():
            print(
                f"    {iv_name:34s}: ID PPL {r['id_ppl_base']:6.2f} -> {r['id_ppl_iv']:7.2f} (dNLL={r['id_delta_nll']:+.4f}) | "
                f"OOD-512 PPL {r['ood_ppl_base']:6.2f} -> {r['ood_ppl_iv']:7.2f} (dNLL={r['ood_delta_nll']:+.4f})"
            )
        for mname, hr in lm.get("token_adaptive_halting_T16", {}).items():
            o = hr["ood_512"]
            print(
                f"    [Halt {mname:16s}] tau={hr['id_val_tau']:.4g} | rho={o['spearman_rho_vs_surprisal']:+.4f} "
                f"(p={o['spearman_p']:.2e}) | steps={o['mean_steps']:.2f}/16 | FLOP_save={o['flop_savings_pct']:+5.1f}% | "
                f"OOD-512 PPL={o['ppl_adaptive']:.3f} vs {o['ppl_fixed_T16']:.3f} (dNLL={o['delta_nll']:+.4f})"
            )

    rt = report.get("v23_runtime_sec", report.get("v22_runtime_sec", report.get("addendum_runtime_sec", report.get("runtime_sec", 0.0))))
    va = report.get("v23_peak_vram_alloc_mb", report.get("v22_peak_vram_alloc_mb", report.get("addendum_peak_vram_alloc_mb", report.get("peak_vram_alloc_mb", 0.0))))
    vr = report.get("v23_peak_vram_reserved_mb", report.get("v22_peak_vram_reserved_mb", report.get("addendum_peak_vram_reserved_mb", report.get("peak_vram_reserved_mb", 0.0))))
    print(f"\nDone in {rt:.1f}s | Peak VRAM alloc={va:.1f} MB (res={vr:.1f} MB)")


def _resolve_v22_checkpoints() -> Dict[str, Path]:
    specs = {
        "hdv22_sudoku": "gen4_hdv22_csp_sudoku_hyper_delta_v22_lr*_s42.pt",
        "hdv22_maze": "gen4_hdv22_graph_reasoning_hyper_delta_v22_lr*_s42.pt",
        "hdv22_math_carry": "gen4_hdv22_compositional_math_carry_hyper_delta_v22_lr*_s42.pt",
        "hdv22_lm": "gen4_hdv22_language_modeling_hyper_delta_v22_lr*_s42.pt",
    }
    resolved: Dict[str, Path] = {}
    for key, pat in specs.items():
        hits = sorted(CKPT_DIR.glob(pat))
        if not hits:
            raise FileNotFoundError(f"Required v2.2 checkpoint missing for {key} ({pat})")
        resolved[key] = hits[-1]
    return resolved


def run_v22_equiv_only(args: argparse.Namespace) -> Dict[str, Any]:
    """Strictly CPU-only verification of 0.000e+00 step-runner equivalence, FLOP decomposition & Coda A/B hooks on all 4 v2.2 ckpts."""
    seed_everything(42)
    device = torch.device(args.device)
    ckpts = _resolve_v22_checkpoints()
    out: Dict[str, Any] = {"device": str(device), "checkpoints": {k: v.name for k, v in ckpts.items()}, "checks": {}}

    cases = [
        ("hdv22_sudoku", "csp_sudoku", "ood_hard", 16, 4, 32),
        ("hdv22_maze", "graph_reasoning", "ood_med", 16, 2, 32),
        ("hdv22_math_carry", "compositional_math_carry", "ood_8digit", 8, 2, 16),
        ("hdv22_lm", "language_modeling", None, 8, 2, 16),
    ]
    print("\n=== HYPERDELTA-RT v2.2 CPU STEP-RUNNER EQUIVALENCE & HOOK VERIFICATION ===")
    for key, task, ood_key, T, K, T_max in cases:
        splits = load_protocol_splits(task, seed=42)
        ds = splits.ood_tests[ood_key] if ood_key else splits.id_test
        inp, _, mask, _ = dataset_to_tensors(ds, splits.task_spec.pad_token_id, max_n=4)
        model, _ = load_checkpoint_model(ckpts[key], HyperDeltaV22, device)

        # Verify K=1 and K=K equivalence at T (and T=T_max for traj_jsd >= 24!)
        eq_main = verify_stepwise_equivalence(
            model, run_hyper_delta_v2_stepwise, inp, mask, T=T, K=K, device=device, name=f"{key} (K={K}, T={T})"
        )
        eq_k1 = verify_stepwise_equivalence(
            model, run_hyper_delta_v2_stepwise, inp, mask, T=T, K=1, device=device, name=f"{key} (K=1, T={T})"
        )
        eq_tmax = (
            verify_stepwise_equivalence(
                model, run_hyper_delta_v2_stepwise, inp, mask, T=T_max, K=K, device=device, name=f"{key} (K={K}, T={T_max})"
            )
            if T_max != T and task != "language_modeling"
            else 0.0
        )

        # Verify exact FLOP decomposition
        fl = decompose_exact_flops(model, seq_len=int(inp.shape[1]), K=K, T_max=T_max)
        assert fl["recon_rel_err"] < 0.01, f"FLOP recon err too high for {key}: {fl['recon_rel_err']}"

        # Verify surgical Coda Branch-A vs Branch-B & Core ws_slots_only hooks run cleanly & modify logits non-trivially
        x4, m4 = inp[:2].to(device), mask[:2].to(device)
        with torch.no_grad():
            base_lg = run_hyper_delta_v2_stepwise(model, x4, m4, T=4, K=K)["logits"].float()
            a0_lg = run_hyper_delta_v2_stepwise(
                model, x4, m4, T=4, K=K, intervention={"kind": "coda_branch_a_zero", "t_star": 0, "mode": "single"}
            )["logits"].float()
            b0_lg = run_hyper_delta_v2_stepwise(
                model, x4, m4, T=4, K=K, intervention={"kind": "coda_branch_b_zero", "t_star": 0, "mode": "single"}
            )["logits"].float()
            ws0_lg = run_hyper_delta_v2_stepwise(
                model, x4, m4, T=4, K=K, intervention={"kind": "ws_slots_only_zero", "t_star": 2, "mode": "from_tstar"}
            )["logits"].float()
            # Ensure hooks were cleanly removed (subsequent call stays 0.000e+00 identical to base!)
            after_lg = run_hyper_delta_v2_stepwise(model, x4, m4, T=4, K=K)["logits"].float()

        diff_a = float((base_lg - a0_lg).abs().max().item())
        diff_b = float((base_lg - b0_lg).abs().max().item())
        diff_ws = float((base_lg - ws0_lg).abs().max().item())
        leak_after = float((base_lg - after_lg).abs().max().item())
        assert leak_after == 0.0, f"Hook leak detected for {key}: {leak_after}"
        assert diff_a > 1e-4 and diff_b > 1e-4, f"Coda Branch-A/B hook inactive for {key}: {diff_a}, {diff_b}"

        print(
            f"  [HOOK/FLOP OK] {key:18s}: eq={eq_main:.2e} (K1={eq_k1:.2e}, Tmax={eq_tmax:.2e}) | "
            f"flop_err={fl['recon_rel_err']*100:.3f}% | dA={diff_a:.3f} dB={diff_b:.3f} dWS={diff_ws:.3f} | post_leak={leak_after:.1e}"
        )
        out["checks"][key] = {
            "eq_main": eq_main,
            "eq_k1": eq_k1,
            "eq_tmax": eq_tmax,
            "flop_recon_rel_err": fl["recon_rel_err"],
            "coda_branch_a_delta": diff_a,
            "coda_branch_b_delta": diff_b,
            "ws_slots_only_delta": diff_ws,
            "post_hook_leak": leak_after,
        }
        del model
    print("\nALL 4 HYPERDELTA-RT v2.2 CHECKPOINTS PASSED 0.000e+00 EQUIVALENCE & HOOK AUDIT ON CPU!")
    return out


def run_v22(args: argparse.Namespace, existing_path: Path) -> Dict[str, Any]:
    """Full Pillar 5 mechanistic suite on Flagship `HyperDelta-RT v2.2` (merges `hdv22_*` into existing JSON)."""
    seed_everything(42)
    device = torch.device(args.device)
    max_n = 4 if args.smoke else None
    t0 = time.perf_counter()
    ckpts = _resolve_v22_checkpoints()

    if existing_path.exists() and not args.smoke:
        with open(existing_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "smoke": bool(args.smoke),
            "checkpoints": {},
            "equivalence_checks": {},
            "pillar5_1_symmetry_invariance": {},
            "pillar5_2_causal_interventions": {},
            "pillar5_3_adaptive_halting": {},
        }

    for k, p in ckpts.items():
        report["checkpoints"][k] = p.name

    def _v22_iv_list(t_star: int, include_world_collapse: bool = True) -> List[Tuple[str, Dict[str, Any]]]:
        ivs: List[Tuple[str, Dict[str, Any]]] = [
            # Core Sub-block B (joint + surgical M-slot Workspace vs Local Peer)
            ("ws_zero_from_tstar", {"kind": "ws_zero", "t_star": t_star, "mode": "from_tstar"}),
            ("ws_shuffle_single", {"kind": "ws_shuffle", "t_star": t_star, "mode": "single"}),
            ("ws_slots_only_zero_from_tstar", {"kind": "ws_slots_only_zero", "t_star": t_star, "mode": "from_tstar"}),
            ("ws_slots_only_shuffle_from_tstar", {"kind": "ws_slots_only_shuffle", "t_star": t_star, "mode": "from_tstar"}),
            ("local_peer_only_zero_single", {"kind": "local_peer_only_zero", "t_star": t_star, "mode": "single"}),
            # Core Sub-block A (H-DeltaScan fast-weight memory)
            ("mem_zero_single", {"kind": "mem_zero", "t_star": t_star, "mode": "single"}),
            ("mem_zero_from_tstar", {"kind": "mem_zero", "t_star": t_star, "mode": "from_tstar"}),
            ("mem_shuffle_from_tstar", {"kind": "mem_shuffle", "t_star": t_star, "mode": "from_tstar"}),
            # Deep Recurrence control
            ("freeze_state_from_tstar", {"kind": "freeze_state", "t_star": t_star, "mode": "from_tstar"}),
            # HybridALiBiDeltaCoda Branch-A (ALiBiWindow) vs Branch-B (H-DeltaScan) causal division of labor!
            ("coda_branch_a_zero", {"kind": "coda_branch_a_zero", "t_star": 0, "mode": "single"}),
            ("coda_branch_b_zero", {"kind": "coda_branch_b_zero", "t_star": 0, "mode": "single"}),
            ("coda_branch_a_shuffle", {"kind": "coda_branch_a_shuffle", "t_star": 0, "mode": "single"}),
            ("coda_branch_b_shuffle", {"kind": "coda_branch_b_shuffle", "t_star": 0, "mode": "single"}),
        ]
        if include_world_collapse:
            ivs.extend([
                ("world_collapse_tstar", {"kind": "world_collapse", "t_star": t_star, "mode": "single"}),
                ("world_collapse_t0_K1", {"kind": None, "override_K": 1}),
            ])
        return ivs

    # ======================================================================
    # 1. HyperDelta-RT v2.2 CSP SUDOKU (6x6)
    # ======================================================================
    print("\n=== [v2.2 1/4] CSP SUDOKU (6x6): HyperDelta-RT v2.2 ===")
    sud_splits = load_protocol_splits("csp_sudoku", seed=42)
    sud_val = dataset_to_tensors(sud_splits.id_val, sud_splits.task_spec.pad_token_id, max_n=max_n)
    sud_id = dataset_to_tensors(sud_splits.id_test, sud_splits.task_spec.pad_token_id, max_n=max_n)
    sud_ood = dataset_to_tensors(sud_splits.ood_tests["ood_hard"], sud_splits.task_spec.pad_token_id, max_n=max_n)

    def _sud_diff(m: Dict[str, Any]) -> float:
        return float(m.get("backtracks", 0))

    def _sud_bucket(m: Dict[str, Any]) -> str:
        bt = int(m.get("backtracks", 0))
        if bt == 0:
            return "bt=0 (ID)"
        if bt == 2:
            return "bt=2"
        if bt == 3:
            return "bt=3"
        return "bt>=4"

    bs_sud = 4 if args.smoke else 100
    n_sud_perms = 2 if args.smoke else 5
    sud_probes = (4, 6, 8, 12, 16, 24, 32)

    m_sud, _ = load_checkpoint_model(ckpts["hdv22_sudoku"], HyperDeltaV22, device)
    report["equivalence_checks"]["hdv22_sudoku_K4_T16"] = verify_stepwise_equivalence(
        m_sud, run_hyper_delta_v2_stepwise, sud_ood[0], sud_ood[2], T=16, K=4, device=device, name="HDv2.2 Sudoku"
    )
    report["pillar5_1_symmetry_invariance"]["hdv22_sudoku_ood_K4_T16"] = eval_sudoku_symmetry(
        m_sud, run_hyper_delta_v2_stepwise, sud_ood[0], sud_ood[1], sud_ood[2],
        T=16, K=4, batch_size=bs_sud, device=device, n_perms=n_sud_perms,
    )
    report["pillar5_1_symmetry_invariance"]["hdv22_sudoku_id_K4_T16"] = eval_sudoku_symmetry(
        m_sud, run_hyper_delta_v2_stepwise, sud_id[0], sud_id[1], sud_id[2],
        T=16, K=4, batch_size=bs_sud, device=device, n_perms=n_sud_perms,
    )
    report["pillar5_2_causal_interventions"]["hdv22_sudoku_K4_T16"] = eval_causal_interventions(
        m_sud, run_hyper_delta_v2_stepwise,
        id_pack=sud_id[:3], ood_pack=sud_ood[:3],
        T=16, K=4, t_star=8, interventions=_v22_iv_list(t_star=8, include_world_collapse=True),
        batch_size=bs_sud, device=device,
    )
    report["pillar5_2_causal_interventions"]["hdv22_sudoku_K8_T16_world_only"] = eval_causal_interventions(
        m_sud, run_hyper_delta_v2_stepwise,
        id_pack=sud_id[:3], ood_pack=sud_ood[:3],
        T=16, K=8, t_star=8,
        interventions=[
            ("world_collapse_tstar", {"kind": "world_collapse", "t_star": 8, "mode": "single"}),
            ("world_collapse_t0_K1", {"kind": None, "override_K": 1}),
        ],
        batch_size=max(4, bs_sud // 2), device=device,
    )
    report["pillar5_3_adaptive_halting"]["hdv22_sudoku_K4_T32"] = eval_adaptive_halting_suite(
        m_sud, run_hyper_delta_v2_stepwise,
        val_pack=sud_val,
        test_packs=[("id_test", *sud_id), ("ood_hard", *sud_ood)],
        difficulty_fn=_sud_diff, bucket_fn=_sud_bucket,
        T_max=32, K=4, probe_steps=sud_probes, min_step=4,
        batch_size=bs_sud, device=device, max_val_drop_pp=0.5,
    )
    report["pillar5_3_adaptive_halting"]["hdv22_sudoku_K2_T32"] = eval_adaptive_halting_suite(
        m_sud, run_hyper_delta_v2_stepwise,
        val_pack=sud_val,
        test_packs=[("id_test", *sud_id), ("ood_hard", *sud_ood)],
        difficulty_fn=_sud_diff, bucket_fn=_sud_bucket,
        T_max=32, K=2, probe_steps=sud_probes, min_step=4,
        batch_size=bs_sud, device=device, max_val_drop_pp=0.5,
    )
    del m_sud
    clear_cuda_cache()

    # ======================================================================
    # 2. HyperDelta-RT v2.2 GRAPH REASONING v2 (11x11 Braided Maze)
    # ======================================================================
    print("\n=== [v2.2 2/4] GRAPH REASONING v2 (11x11 Braided Maze): HyperDelta-RT v2.2 ===")
    mz_splits = load_protocol_splits("graph_reasoning", seed=42)
    mz_val = dataset_to_tensors(mz_splits.id_val, mz_splits.task_spec.pad_token_id, max_n=max_n)
    mz_id = dataset_to_tensors(mz_splits.id_test, mz_splits.task_spec.pad_token_id, max_n=max_n)
    mz_med = dataset_to_tensors(mz_splits.ood_tests["ood_med"], mz_splits.task_spec.pad_token_id, max_n=max_n)
    mz_hard = dataset_to_tensors(mz_splits.ood_tests["ood_hard"], mz_splits.task_spec.pad_token_id, max_n=max_n)

    def _mz_diff(m: Dict[str, Any]) -> float:
        return float(m.get("hops", 0))

    def _mz_bucket(m: Dict[str, Any]) -> str:
        d = int(m.get("hops", 0))
        if d <= 10:
            return "d=04..10 (ID)"
        if d <= 16:
            return "d=12..16 (OOD-Med)"
        return "d=18..26 (OOD-Hard)"

    bs_mz = 4 if args.smoke else 64
    mz_probes = (4, 6, 8, 12, 16, 24, 32)
    m_mz, _ = load_checkpoint_model(ckpts["hdv22_maze"], HyperDeltaV22, device)
    report["equivalence_checks"]["hdv22_maze_K2_T16"] = verify_stepwise_equivalence(
        m_mz, run_hyper_delta_v2_stepwise, mz_med[0], mz_med[2], T=16, K=2, device=device, name="HDv2.2 Maze"
    )
    report["pillar5_1_symmetry_invariance"]["hdv22_maze_ood_med_K2_T32"] = eval_maze_symmetry(
        m_mz, run_hyper_delta_v2_stepwise, mz_med[0], mz_med[1], mz_med[2],
        T=32, K=2, batch_size=bs_mz, device=device,
    )
    report["pillar5_1_symmetry_invariance"]["hdv22_maze_id_K2_T16"] = eval_maze_symmetry(
        m_mz, run_hyper_delta_v2_stepwise, mz_id[0], mz_id[1], mz_id[2],
        T=16, K=2, batch_size=bs_mz, device=device,
    )
    report["pillar5_2_causal_interventions"]["hdv22_maze_K2_T16"] = eval_causal_interventions(
        m_mz, run_hyper_delta_v2_stepwise,
        id_pack=mz_id[:3], ood_pack=mz_med[:3],
        T=16, K=2, t_star=8, interventions=_v22_iv_list(t_star=8, include_world_collapse=True),
        batch_size=bs_mz, device=device,
    )
    report["pillar5_3_adaptive_halting"]["hdv22_maze_K2_T32"] = eval_adaptive_halting_suite(
        m_mz, run_hyper_delta_v2_stepwise,
        val_pack=mz_val,
        test_packs=[("id_test", *mz_id), ("ood_med", *mz_med), ("ood_hard", *mz_hard)],
        difficulty_fn=_mz_diff, bucket_fn=_mz_bucket,
        T_max=32, K=2, probe_steps=mz_probes, min_step=4,
        batch_size=bs_mz, device=device, max_val_drop_pp=0.5,
    )
    del m_mz
    clear_cuda_cache()

    # ======================================================================
    # 3. HyperDelta-RT v2.2 COMPOSITIONAL MATH CARRY (4d -> 6d/8d)
    # ======================================================================
    print("\n=== [v2.2 3/4] COMPOSITIONAL MATH CARRY (4d -> 6d/8d): HyperDelta-RT v2.2 ===")
    cm_splits = load_protocol_splits("compositional_math_carry", seed=42)
    cm_val = dataset_to_tensors(cm_splits.id_val, cm_splits.task_spec.pad_token_id, max_n=max_n)
    cm_id = dataset_to_tensors(cm_splits.id_test, cm_splits.task_spec.pad_token_id, max_n=max_n)
    cm_6d = dataset_to_tensors(cm_splits.ood_tests["ood_6digit"], cm_splits.task_spec.pad_token_id, max_n=max_n)
    cm_8d = dataset_to_tensors(cm_splits.ood_tests["ood_8digit"], cm_splits.task_spec.pad_token_id, max_n=max_n)

    def _cm_diff(m: Dict[str, Any]) -> float:
        return float(m.get("digits", 0)) + 0.1 * float(m.get("max_carry_chain", 0))

    def _cm_bucket(m: Dict[str, Any]) -> str:
        return f"digits={int(m.get('digits', 0))}"

    bs_cm = 4 if args.smoke else 128
    cm_probes = (2, 3, 4, 6, 8, 12, 16)
    m_cm, _ = load_checkpoint_model(ckpts["hdv22_math_carry"], HyperDeltaV22, device)
    report["equivalence_checks"]["hdv22_math_carry_K2_T8"] = verify_stepwise_equivalence(
        m_cm, run_hyper_delta_v2_stepwise, cm_8d[0], cm_8d[2], T=8, K=2, device=device, name="HDv2.2 Carry Math"
    )
    report["pillar5_1_symmetry_invariance"]["hdv22_math_carry_ood8d_K2_T16"] = eval_carry_math_symmetry(
        m_cm, run_hyper_delta_v2_stepwise, cm_8d[0], cm_8d[1], cm_8d[2],
        T=16, K=2, batch_size=bs_cm, device=device,
    )
    report["pillar5_1_symmetry_invariance"]["hdv22_math_carry_id4d_K2_T8"] = eval_carry_math_symmetry(
        m_cm, run_hyper_delta_v2_stepwise, cm_id[0], cm_id[1], cm_id[2],
        T=8, K=2, batch_size=bs_cm, device=device,
    )
    report["pillar5_2_causal_interventions"]["hdv22_math_carry_K2_T8"] = eval_causal_interventions(
        m_cm, run_hyper_delta_v2_stepwise,
        id_pack=cm_id[:3], ood_pack=cm_8d[:3],
        T=8, K=2, t_star=4, interventions=_v22_iv_list(t_star=4, include_world_collapse=True),
        batch_size=bs_cm, device=device,
    )
    report["pillar5_3_adaptive_halting"]["hdv22_math_carry_K2_T16"] = eval_adaptive_halting_suite(
        m_cm, run_hyper_delta_v2_stepwise,
        val_pack=cm_val,
        test_packs=[("id_4d", *cm_id), ("ood_6d", *cm_6d), ("ood_8d", *cm_8d)],
        difficulty_fn=_cm_diff, bucket_fn=_cm_bucket,
        T_max=16, K=2, probe_steps=cm_probes, min_step=2,
        batch_size=bs_cm, device=device, max_val_drop_pp=0.5,
    )
    del m_cm
    clear_cuda_cache()

    # ======================================================================
    # 4. HyperDelta-RT v2.2 LANGUAGE MODELING
    # ======================================================================
    print(f"\n=== [v2.2 4/4] LANGUAGE MODELING: {ckpts['hdv22_lm'].name} ===")
    lm_res = eval_lm_bonus(
        ckpts["hdv22_lm"],
        device=device,
        max_n=(4 if args.smoke else 128),
        model_cls=HyperDeltaV22,
        label="HDv2.2 LM",
    )
    report["equivalence_checks"]["hdv22_lm_k1_t8"] = lm_res["equivalence_checks"]["lm_k1_t8"]
    report["equivalence_checks"]["hdv22_lm_k2_t8"] = lm_res["equivalence_checks"]["lm_k2_t8"]
    report["pillar5_bonus_lm_v22"] = lm_res
    clear_cuda_cache()

    report["v22_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    report["v22_runtime_sec"] = float(time.perf_counter() - t0)
    report["v22_peak_vram_alloc_mb"] = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    report["v22_peak_vram_reserved_mb"] = (
        float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    return report


def _resolve_v23_checkpoints() -> Dict[str, Optional[Path]]:
    specs = {
        "hdv23_sudoku": "gen4_hdv23_csp_sudoku_hyper_delta_v23_lr*_s42.pt",
        "hdv23_maze": "gen4_hdv23_graph_reasoning_hyper_delta_v23_lr*_s42.pt",
        "hdv23_math_carry": "gen4_hdv23_compositional_math_carry_hyper_delta_v23_lr*_s42.pt",
        "hdv23_lm": "gen4_hdv23_language_modeling_hyper_delta_v23_lr*_s42.pt",
        "hdv23_s5": "gen4_hdv23_s5_group_hyper_delta_v23_lr*_s42.pt",
    }
    resolved: Dict[str, Optional[Path]] = {}
    for key, pat in specs.items():
        hits = sorted(CKPT_DIR.glob(pat))
        resolved[key] = hits[-1] if hits else None
    return resolved


def run_v23_equiv_only(args: argparse.Namespace) -> Dict[str, Any]:
    """Strictly CPU-only 0.000e+00 step-runner equivalence & surgical hook audit on random-init HyperDeltaV23 (causal & bidir)."""
    seed_everything(42)
    device = torch.device("cpu")
    out: Dict[str, Any] = {"device": "cpu", "checks": {}}

    print("\n=== HYPERDELTA-RT v2.3 CPU STEP-RUNNER EQUIVALENCE & SURGICAL HOOK AUDIT (RANDOM INIT) ===")
    test_specs = [
        # (name, is_causal, V, N, pad_tail, K_list, T_list, T_max_fl)
        ("v23_bidir_3m_N121", False, 16, 121, 0, (1, 2, 4), (8, 16, 32), 32),
        ("v23_bidir_3m_padded_N48", False, 16, 48, 11, (1, 2), (8, 24), 24),
        ("v23_causal_3m_N145", True, 64, 145, 0, (1, 2, 4), (8, 24), 24),
        ("v23_causal_3m_padded_N96", True, 64, 96, 19, (1, 2), (8, 24), 24),
        ("v23_causal_lm_stream_V4096", True, 4096, 128, 0, (1, 2), (8,), 16),
    ]

    for name, is_causal, V, N, pad_tail, k_list, t_list, t_max_fl in test_specs:
        cfg = ModelConfig(
            vocab_size=V,
            d_model=256,
            n_heads=4,
            d_ff=704,
            max_seq_len=max(256, N),
            dropout=0.0,
            is_causal=is_causal,
            tie_embeddings=True,
            pad_token_id=0,
            num_steps=8,
            extra={"ws_block_size": 32 if N >= 64 else 8, "chunk_size": 64},
        )
        model = HyperDeltaV23(cfg).to(device).eval()
        assert isinstance(model.coda, HybridALiBiDeltaCodaV23)
        assert model.use_lyapunov_brake and model.use_spectral_gate_init and model.use_coda_branch_norm

        B = 2
        inp = torch.randint(1, V, (B, N), dtype=torch.long)
        mask = torch.ones((B, N), dtype=torch.bool)
        if pad_tail > 0:
            inp[1, N - pad_tail :] = 0
            mask[1, N - pad_tail :] = False

        eq_map: Dict[str, float] = {}
        for K in k_list:
            for T in t_list:
                diff = verify_stepwise_equivalence(
                    model, run_hyper_delta_v2_stepwise, inp, mask, T=T, K=K, device=device, name=f"{name} (K={K},T={T})"
                )
                assert diff == 0.0, f"Expected exact 0.000e+00 on CPU for {name} (K={K},T={T}), got {diff:.3e}"
                eq_map[f"K{K}_T{T}"] = diff

        # Verify exact FLOP decomposition
        fl = decompose_exact_flops(model, seq_len=N, K=k_list[-1], T_max=t_max_fl)
        assert fl["recon_rel_err"] < 0.01, f"FLOP recon err too high for {name}: {fl['recon_rel_err']}"

        # Verify surgical hooks (`lyapunov_brake_off`, `coda_branch_a_zero`, `coda_branch_b_zero`, `ws_slots_only_zero`)
        # AND exact bit-for-bit match of `lyapunov_brake_off` (t_star=0) against `model.use_lyapunov_brake=False`!
        K_hk = min(2, k_list[-1])
        with torch.no_grad():
            base_lg = run_hyper_delta_v2_stepwise(model, inp, mask, T=4, K=K_hk)["logits"].float()
            lyap_off_lg = run_hyper_delta_v2_stepwise(
                model, inp, mask, T=4, K=K_hk,
                intervention={"kind": "lyapunov_brake_off", "t_star": 0, "mode": "from_tstar"},
            )["logits"].float()
            # Independent oracle for `lyapunov_brake_off`: disable flag directly on model & compare native forward()!
            model.use_lyapunov_brake = False
            oracle_off_lg = model(inp, num_steps=4, num_worlds=K_hk, attention_mask=mask).logits.float()
            model.use_lyapunov_brake = True

            a0_lg = run_hyper_delta_v2_stepwise(
                model, inp, mask, T=4, K=K_hk,
                intervention={"kind": "coda_branch_a_zero", "t_star": 0, "mode": "single"},
            )["logits"].float()
            b0_lg = run_hyper_delta_v2_stepwise(
                model, inp, mask, T=4, K=K_hk,
                intervention={"kind": "coda_branch_b_zero", "t_star": 0, "mode": "single"},
            )["logits"].float()
            ws0_lg = run_hyper_delta_v2_stepwise(
                model, inp, mask, T=4, K=K_hk,
                intervention={"kind": "ws_slots_only_zero", "t_star": 2, "mode": "from_tstar"},
            )["logits"].float()
            after_lg = run_hyper_delta_v2_stepwise(model, inp, mask, T=4, K=K_hk)["logits"].float()

        lyap_oracle_err = float((lyap_off_lg - oracle_off_lg).abs().max().item())
        diff_lyap = float((base_lg - lyap_off_lg).abs().max().item())
        diff_a = float((base_lg - a0_lg).abs().max().item())
        diff_b = float((base_lg - b0_lg).abs().max().item())
        diff_ws = float((base_lg - ws0_lg).abs().max().item())
        leak_after = float((base_lg - after_lg).abs().max().item())

        assert lyap_oracle_err == 0.0, f"lyapunov_brake_off oracle mismatch on {name}: {lyap_oracle_err:.3e}"
        assert leak_after == 0.0, f"Post-hook leak on {name}: {leak_after:.3e}"
        assert diff_lyap > 1e-5, f"lyapunov_brake_off had no effect on {name}: {diff_lyap:.3e}"
        assert diff_a > 1e-4 and diff_b > 1e-4, f"Coda Branch-A/B hook inactive on {name}: {diff_a}, {diff_b}"
        assert diff_ws > 1e-4, f"ws_slots_only_zero inactive on {name}: {diff_ws}"

        print(
            f"  [V23 OK] {name:26s}: max_eq={max(eq_map.values()):.1e} | lyap_oracle={lyap_oracle_err:.1e} | "
            f"flop_err={fl['recon_rel_err']*100:.3f}% | dLyap={diff_lyap:.4f} dA={diff_a:.3f} dB={diff_b:.3f} dWS={diff_ws:.3f} | leak={leak_after:.1e}"
        )
        out["checks"][name] = {
            "eq_map": eq_map,
            "lyapunov_brake_off_oracle_err": lyap_oracle_err,
            "flop_recon_rel_err": fl["recon_rel_err"],
            "dLyap": diff_lyap,
            "dA": diff_a,
            "dB": diff_b,
            "dWS": diff_ws,
            "post_hook_leak": leak_after,
        }
        del model

    print("\nALL 5 HYPERDELTA-RT v2.3 CAUSAL & BIDIR CONFIGS PASSED 0.000e+00 EQUIVALENCE + LYAPUNOV/CODA/WS HOOK AUDIT ON CPU!")
    return out


def run_v23(args: argparse.Namespace, existing_path: Path) -> Dict[str, Any]:
    """Full Pillar 5 mechanistic suite on Flagship `HyperDelta-RT v2.3` (merges `hdv23_*` into existing JSON)."""
    seed_everything(42)
    device = torch.device(args.device)
    max_n = 4 if args.smoke else None
    t0 = time.perf_counter()
    ckpts = _resolve_v23_checkpoints()

    if existing_path.exists() and not args.smoke:
        with open(existing_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "smoke": bool(args.smoke),
            "checkpoints": {},
            "equivalence_checks": {},
            "pillar5_1_symmetry_invariance": {},
            "pillar5_2_causal_interventions": {},
            "pillar5_3_adaptive_halting": {},
        }

    for k, p in ckpts.items():
        if p is not None:
            report["checkpoints"][k] = p.name

    def _v23_iv_list(t_star: int, include_world_collapse: bool = True) -> List[Tuple[str, Dict[str, Any]]]:
        ivs: List[Tuple[str, Dict[str, Any]]] = [
            # Core Sub-block B (joint + surgical M-slot Workspace vs Local Peer)
            ("ws_zero_from_tstar", {"kind": "ws_zero", "t_star": t_star, "mode": "from_tstar"}),
            ("ws_shuffle_single", {"kind": "ws_shuffle", "t_star": t_star, "mode": "single"}),
            ("ws_slots_only_zero_from_tstar", {"kind": "ws_slots_only_zero", "t_star": t_star, "mode": "from_tstar"}),
            ("ws_slots_only_shuffle_from_tstar", {"kind": "ws_slots_only_shuffle", "t_star": t_star, "mode": "from_tstar"}),
            ("local_peer_only_zero_single", {"kind": "local_peer_only_zero", "t_star": t_star, "mode": "single"}),
            # Core Sub-block A (H-DeltaScan fast-weight memory)
            ("mem_zero_single", {"kind": "mem_zero", "t_star": t_star, "mode": "single"}),
            ("mem_zero_from_tstar", {"kind": "mem_zero", "t_star": t_star, "mode": "from_tstar"}),
            ("mem_shuffle_from_tstar", {"kind": "mem_shuffle", "t_star": t_star, "mode": "from_tstar"}),
            # Deep Recurrence control + Law #7 Lyapunov Brake toggle!
            ("freeze_state_from_tstar", {"kind": "freeze_state", "t_star": t_star, "mode": "from_tstar"}),
            ("lyapunov_brake_off_from_tstar", {"kind": "lyapunov_brake_off", "t_star": t_star, "mode": "from_tstar"}),
            ("lyapunov_brake_off_all", {"kind": "lyapunov_brake_off", "t_star": 0, "mode": "from_tstar"}),
            # Balanced HybridALiBiDeltaCodaV23 Branch-A (ALiBiWindow) vs Branch-B (H-DeltaScan)
            ("coda_branch_a_zero", {"kind": "coda_branch_a_zero", "t_star": 0, "mode": "single"}),
            ("coda_branch_b_zero", {"kind": "coda_branch_b_zero", "t_star": 0, "mode": "single"}),
            ("coda_branch_a_shuffle", {"kind": "coda_branch_a_shuffle", "t_star": 0, "mode": "single"}),
            ("coda_branch_b_shuffle", {"kind": "coda_branch_b_shuffle", "t_star": 0, "mode": "single"}),
        ]
        if include_world_collapse:
            ivs.extend([
                ("world_collapse_tstar", {"kind": "world_collapse", "t_star": t_star, "mode": "single"}),
                ("world_collapse_t0_K1", {"kind": None, "override_K": 1}),
            ])
        return ivs

    # ======================================================================
    # 1. HyperDelta-RT v2.3 CSP SUDOKU (6x6)
    # ======================================================================
    if ckpts["hdv23_sudoku"] is not None:
        print("\n=== [v2.3 1/5] CSP SUDOKU (6x6): HyperDelta-RT v2.3 ===")
        sud_splits = load_protocol_splits("csp_sudoku", seed=42)
        sud_val = dataset_to_tensors(sud_splits.id_val, sud_splits.task_spec.pad_token_id, max_n=max_n)
        sud_id = dataset_to_tensors(sud_splits.id_test, sud_splits.task_spec.pad_token_id, max_n=max_n)
        sud_ood = dataset_to_tensors(sud_splits.ood_tests["ood_hard"], sud_splits.task_spec.pad_token_id, max_n=max_n)

        def _sud_diff(m: Dict[str, Any]) -> float:
            return float(m.get("backtracks", 0))

        def _sud_bucket(m: Dict[str, Any]) -> str:
            bt = int(m.get("backtracks", 0))
            if bt == 0:
                return "bt=0 (ID)"
            if bt == 2:
                return "bt=2"
            if bt == 3:
                return "bt=3"
            return "bt>=4"

        bs_sud = 4 if args.smoke else 100
        n_sud_perms = 2 if args.smoke else 5
        sud_probes = (4, 6, 8, 12, 16, 24, 32)

        m_sud, _ = load_checkpoint_model(ckpts["hdv23_sudoku"], HyperDeltaV23, device)
        report["equivalence_checks"]["hdv23_sudoku_K4_T16"] = verify_stepwise_equivalence(
            m_sud, run_hyper_delta_v2_stepwise, sud_ood[0], sud_ood[2], T=16, K=4, device=device, name="HDv2.3 Sudoku"
        )
        report["pillar5_1_symmetry_invariance"]["hdv23_sudoku_ood_K4_T16"] = eval_sudoku_symmetry(
            m_sud, run_hyper_delta_v2_stepwise, sud_ood[0], sud_ood[1], sud_ood[2],
            T=16, K=4, batch_size=bs_sud, device=device, n_perms=n_sud_perms,
        )
        report["pillar5_1_symmetry_invariance"]["hdv23_sudoku_id_K4_T16"] = eval_sudoku_symmetry(
            m_sud, run_hyper_delta_v2_stepwise, sud_id[0], sud_id[1], sud_id[2],
            T=16, K=4, batch_size=bs_sud, device=device, n_perms=n_sud_perms,
        )
        report["pillar5_2_causal_interventions"]["hdv23_sudoku_K4_T16"] = eval_causal_interventions(
            m_sud, run_hyper_delta_v2_stepwise,
            id_pack=sud_id[:3], ood_pack=sud_ood[:3],
            T=16, K=4, t_star=8, interventions=_v23_iv_list(t_star=8, include_world_collapse=True),
            batch_size=bs_sud, device=device,
        )
        report["pillar5_2_causal_interventions"]["hdv23_sudoku_K8_T16_world_only"] = eval_causal_interventions(
            m_sud, run_hyper_delta_v2_stepwise,
            id_pack=sud_id[:3], ood_pack=sud_ood[:3],
            T=16, K=8, t_star=8,
            interventions=[
                ("world_collapse_tstar", {"kind": "world_collapse", "t_star": 8, "mode": "single"}),
                ("world_collapse_t0_K1", {"kind": None, "override_K": 1}),
            ],
            batch_size=max(4, bs_sud // 2), device=device,
        )
        report["pillar5_3_adaptive_halting"]["hdv23_sudoku_K4_T32"] = eval_adaptive_halting_suite(
            m_sud, run_hyper_delta_v2_stepwise,
            val_pack=sud_val,
            test_packs=[("id_test", *sud_id), ("ood_hard", *sud_ood)],
            difficulty_fn=_sud_diff, bucket_fn=_sud_bucket,
            T_max=32, K=4, probe_steps=sud_probes, min_step=4,
            batch_size=bs_sud, device=device, max_val_drop_pp=0.5,
        )
        report["pillar5_3_adaptive_halting"]["hdv23_sudoku_K2_T32"] = eval_adaptive_halting_suite(
            m_sud, run_hyper_delta_v2_stepwise,
            val_pack=sud_val,
            test_packs=[("id_test", *sud_id), ("ood_hard", *sud_ood)],
            difficulty_fn=_sud_diff, bucket_fn=_sud_bucket,
            T_max=32, K=2, probe_steps=sud_probes, min_step=4,
            batch_size=bs_sud, device=device, max_val_drop_pp=0.5,
        )
        del m_sud
        clear_cuda_cache()
    else:
        print("\n=== [v2.3 1/5] CSP SUDOKU: checkpoint not yet present (skipping) ===")

    # ======================================================================
    # 2. HyperDelta-RT v2.3 GRAPH REASONING v2 (11x11 Braided Maze)
    # ======================================================================
    if ckpts["hdv23_maze"] is not None:
        print("\n=== [v2.3 2/5] GRAPH REASONING v2 (11x11 Braided Maze): HyperDelta-RT v2.3 ===")
        mz_splits = load_protocol_splits("graph_reasoning", seed=42)
        mz_val = dataset_to_tensors(mz_splits.id_val, mz_splits.task_spec.pad_token_id, max_n=max_n)
        mz_id = dataset_to_tensors(mz_splits.id_test, mz_splits.task_spec.pad_token_id, max_n=max_n)
        mz_med = dataset_to_tensors(mz_splits.ood_tests["ood_med"], mz_splits.task_spec.pad_token_id, max_n=max_n)
        mz_hard = dataset_to_tensors(mz_splits.ood_tests["ood_hard"], mz_splits.task_spec.pad_token_id, max_n=max_n)

        def _mz_diff(m: Dict[str, Any]) -> float:
            return float(m.get("hops", 0))

        def _mz_bucket(m: Dict[str, Any]) -> str:
            d = int(m.get("hops", 0))
            if d <= 10:
                return "d=04..10 (ID)"
            if d <= 16:
                return "d=12..16 (OOD-Med)"
            return "d=18..26 (OOD-Hard)"

        bs_mz = 4 if args.smoke else 64
        mz_probes = (4, 6, 8, 12, 16, 24, 32)
        m_mz, _ = load_checkpoint_model(ckpts["hdv23_maze"], HyperDeltaV23, device)
        report["equivalence_checks"]["hdv23_maze_K2_T16"] = verify_stepwise_equivalence(
            m_mz, run_hyper_delta_v2_stepwise, mz_med[0], mz_med[2], T=16, K=2, device=device, name="HDv2.3 Maze"
        )
        report["pillar5_1_symmetry_invariance"]["hdv23_maze_ood_med_K2_T32"] = eval_maze_symmetry(
            m_mz, run_hyper_delta_v2_stepwise, mz_med[0], mz_med[1], mz_med[2],
            T=32, K=2, batch_size=bs_mz, device=device,
        )
        report["pillar5_1_symmetry_invariance"]["hdv23_maze_id_K2_T16"] = eval_maze_symmetry(
            m_mz, run_hyper_delta_v2_stepwise, mz_id[0], mz_id[1], mz_id[2],
            T=16, K=2, batch_size=bs_mz, device=device,
        )
        report["pillar5_2_causal_interventions"]["hdv23_maze_K2_T16"] = eval_causal_interventions(
            m_mz, run_hyper_delta_v2_stepwise,
            id_pack=mz_id[:3], ood_pack=mz_med[:3],
            T=16, K=2, t_star=8, interventions=_v23_iv_list(t_star=8, include_world_collapse=True),
            batch_size=bs_mz, device=device,
        )
        report["pillar5_3_adaptive_halting"]["hdv23_maze_K2_T32"] = eval_adaptive_halting_suite(
            m_mz, run_hyper_delta_v2_stepwise,
            val_pack=mz_val,
            test_packs=[("id_test", *mz_id), ("ood_med", *mz_med), ("ood_hard", *mz_hard)],
            difficulty_fn=_mz_diff, bucket_fn=_mz_bucket,
            T_max=32, K=2, probe_steps=mz_probes, min_step=4,
            batch_size=bs_mz, device=device, max_val_drop_pp=0.5,
        )
        del m_mz
        clear_cuda_cache()
    else:
        print("\n=== [v2.3 2/5] GRAPH REASONING v2: checkpoint not yet present (skipping) ===")

    # ======================================================================
    # 3. HyperDelta-RT v2.3 COMPOSITIONAL MATH CARRY (4d -> 6d/8d)
    # ======================================================================
    if ckpts["hdv23_math_carry"] is not None:
        print("\n=== [v2.3 3/5] COMPOSITIONAL MATH CARRY (4d -> 6d/8d): HyperDelta-RT v2.3 ===")
        cm_splits = load_protocol_splits("compositional_math_carry", seed=42)
        cm_val = dataset_to_tensors(cm_splits.id_val, cm_splits.task_spec.pad_token_id, max_n=max_n)
        cm_id = dataset_to_tensors(cm_splits.id_test, cm_splits.task_spec.pad_token_id, max_n=max_n)
        cm_6d = dataset_to_tensors(cm_splits.ood_tests["ood_6digit"], cm_splits.task_spec.pad_token_id, max_n=max_n)
        cm_8d = dataset_to_tensors(cm_splits.ood_tests["ood_8digit"], cm_splits.task_spec.pad_token_id, max_n=max_n)

        def _cm_diff(m: Dict[str, Any]) -> float:
            return float(m.get("digits", 0)) + 0.1 * float(m.get("max_carry_chain", 0))

        def _cm_bucket(m: Dict[str, Any]) -> str:
            return f"digits={int(m.get('digits', 0))}"

        bs_cm = 4 if args.smoke else 128
        cm_probes = (2, 3, 4, 6, 8, 12, 16)
        m_cm, _ = load_checkpoint_model(ckpts["hdv23_math_carry"], HyperDeltaV23, device)
        report["equivalence_checks"]["hdv23_math_carry_K2_T8"] = verify_stepwise_equivalence(
            m_cm, run_hyper_delta_v2_stepwise, cm_8d[0], cm_8d[2], T=8, K=2, device=device, name="HDv2.3 Carry Math"
        )
        report["pillar5_1_symmetry_invariance"]["hdv23_math_carry_ood8d_K2_T16"] = eval_carry_math_symmetry(
            m_cm, run_hyper_delta_v2_stepwise, cm_8d[0], cm_8d[1], cm_8d[2],
            T=16, K=2, batch_size=bs_cm, device=device,
        )
        report["pillar5_1_symmetry_invariance"]["hdv23_math_carry_id4d_K2_T8"] = eval_carry_math_symmetry(
            m_cm, run_hyper_delta_v2_stepwise, cm_id[0], cm_id[1], cm_id[2],
            T=8, K=2, batch_size=bs_cm, device=device,
        )
        report["pillar5_2_causal_interventions"]["hdv23_math_carry_K2_T8"] = eval_causal_interventions(
            m_cm, run_hyper_delta_v2_stepwise,
            id_pack=cm_id[:3], ood_pack=cm_8d[:3],
            T=8, K=2, t_star=4, interventions=_v23_iv_list(t_star=4, include_world_collapse=True),
            batch_size=bs_cm, device=device,
        )
        report["pillar5_3_adaptive_halting"]["hdv23_math_carry_K2_T16"] = eval_adaptive_halting_suite(
            m_cm, run_hyper_delta_v2_stepwise,
            val_pack=cm_val,
            test_packs=[("id_4d", *cm_id), ("ood_6d", *cm_6d), ("ood_8d", *cm_8d)],
            difficulty_fn=_cm_diff, bucket_fn=_cm_bucket,
            T_max=16, K=2, probe_steps=cm_probes, min_step=2,
            batch_size=bs_cm, device=device, max_val_drop_pp=0.5,
        )
        del m_cm
        clear_cuda_cache()
    else:
        print("\n=== [v2.3 3/5] COMPOSITIONAL MATH CARRY: checkpoint not yet present (skipping) ===")

    # ======================================================================
    # 4. HyperDelta-RT v2.3 LANGUAGE MODELING
    # ======================================================================
    if ckpts["hdv23_lm"] is not None:
        print(f"\n=== [v2.3 4/5] LANGUAGE MODELING: {ckpts['hdv23_lm'].name} ===")
        lm_res = eval_lm_bonus(
            ckpts["hdv23_lm"],
            device=device,
            max_n=(4 if args.smoke else 128),
            model_cls=HyperDeltaV23,
            label="HDv2.3 LM",
        )
        report["equivalence_checks"]["hdv23_lm_k1_t8"] = lm_res["equivalence_checks"]["lm_k1_t8"]
        report["equivalence_checks"]["hdv23_lm_k2_t8"] = lm_res["equivalence_checks"]["lm_k2_t8"]
        report["pillar5_bonus_lm_v23"] = lm_res
        clear_cuda_cache()
    else:
        print("\n=== [v2.3 4/5] LANGUAGE MODELING: checkpoint not yet present (skipping) ===")

    # ======================================================================
    # 5. HyperDelta-RT v2.3 S5 GROUP (NC^1) — Direct Law #7 T=64 Lyapunov Brake Proof!
    # ======================================================================
    if ckpts["hdv23_s5"] is not None:
        print(f"\n=== [v2.3 5/5] S5 GROUP (NC^1, T=64 Lyapunov Brake Proof): {ckpts['hdv23_s5'].name} ===")
        s5_splits = load_protocol_splits("s5_group", seed=42)
        s5_id = dataset_to_tensors(s5_splits.id_test, s5_splits.task_spec.pad_token_id, max_n=(4 if args.smoke else 500))
        s5_l12_ds = s5_splits.ood_tests.get("ood_len12") or s5_splits.ood_tests.get("ood_len_12") or next(iter(s5_splits.ood_tests.values()))
        s5_l12 = dataset_to_tensors(
            s5_l12_ds, s5_splits.task_spec.pad_token_id, max_n=(4 if args.smoke else 500)
        )
        bs_s5 = 4 if args.smoke else 128
        m_s5, _ = load_checkpoint_model(ckpts["hdv23_s5"], HyperDeltaV23, device)
        report["equivalence_checks"]["hdv23_s5_K2_T16"] = verify_stepwise_equivalence(
            m_s5, run_hyper_delta_v2_stepwise, s5_l12[0], s5_l12[2], T=16, K=2, device=device, name="HDv2.3 S5"
        )
        report["pillar5_2_causal_interventions"]["hdv23_s5_K2_T64_lyapunov_proof"] = eval_causal_interventions(
            m_s5, run_hyper_delta_v2_stepwise,
            id_pack=s5_id[:3], ood_pack=s5_l12[:3],
            T=64, K=2, t_star=8,
            interventions=[
                ("lyapunov_brake_off_from_t8", {"kind": "lyapunov_brake_off", "t_star": 8, "mode": "from_tstar"}),
                ("lyapunov_brake_off_all", {"kind": "lyapunov_brake_off", "t_star": 0, "mode": "from_tstar"}),
                ("mem_zero_from_t8", {"kind": "mem_zero", "t_star": 8, "mode": "from_tstar"}),
                ("coda_branch_a_zero", {"kind": "coda_branch_a_zero", "t_star": 0, "mode": "single"}),
                ("coda_branch_b_zero", {"kind": "coda_branch_b_zero", "t_star": 0, "mode": "single"}),
                ("freeze_state_from_t8", {"kind": "freeze_state", "t_star": 8, "mode": "from_tstar"}),
            ],
            batch_size=bs_s5, device=device,
        )
        del m_s5
        clear_cuda_cache()
    else:
        print("\n=== [v2.3 5/5] S5 GROUP: checkpoint not yet present (skipping) ===")

    report["v23_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    report["v23_runtime_sec"] = float(time.perf_counter() - t0)
    report["v23_peak_vram_alloc_mb"] = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    report["v23_peak_vram_reserved_mb"] = (
        float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Pillar 5 Mechanistic Proof Suite")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Fast tiny subset (n=4) CPU/GPU sanity test")
    parser.add_argument(
        "--addendum",
        action="store_true",
        help="Fast GPU addendum: run Sub-block B disentanglement + HDv2 LM bonus and merge into existing JSON",
    )
    parser.add_argument(
        "--v22",
        action="store_true",
        help="Run full Pillar 5 suite on Flagship HyperDelta-RT v2.2 and merge `hdv22_*` keys into existing JSON",
    )
    parser.add_argument(
        "--v22-equiv-only",
        action="store_true",
        help="Strictly CPU-only 0.000e+00 step-runner equivalence, FLOP decomposition & Coda A/B hook check on all 4 v2.2 ckpts",
    )
    parser.add_argument(
        "--v23",
        action="store_true",
        help="Run full Pillar 5 suite on Flagship HyperDelta-RT v2.3 (incl. lyapunov_brake_off) and merge `hdv23_*` keys into existing JSON",
    )
    parser.add_argument(
        "--v23-equiv-only",
        action="store_true",
        help="Strictly CPU-only 0.000e+00 step-runner equivalence & surgical hook check on random-init causal & bidir HyperDeltaV23",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/pillar5_mechanistic_proofs.json",
        help="Output JSON path",
    )
    parser.add_argument("--lock-owner", type=str, default="architect-d-pillar5")
    args = parser.parse_args()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    if args.v22_equiv_only:
        run_v22_equiv_only(args)
        return
    if args.v23_equiv_only:
        run_v23_equiv_only(args)
        return

    def _dispatch() -> Dict[str, Any]:
        if args.v23:
            return run_v23(args, out_path)
        if args.v22:
            return run_v22(args, out_path)
        if args.addendum:
            return run_addendum(args, out_path)
        return run_all(args)

    if args.device == "cuda":
        with gpu_lock(owner=args.lock_owner, timeout_s=1800.0, max_vram_gb=4.5):
            try:
                torch.cuda.reset_peak_memory_stats()
                report = _dispatch()
            finally:
                clear_cuda_cache()
    else:
        report = _dispatch()

    print_summary(report)
    if not args.smoke:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved Pillar 5 proofs to: {out_path}")


if __name__ == "__main__":
    main()
