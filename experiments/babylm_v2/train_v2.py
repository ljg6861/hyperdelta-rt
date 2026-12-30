"""BabyLM Challenge 2026 (`Strict-Small` Track) v2.4 Training Harness for HyperDelta-RT v2.4.

Isolated training script (`experiments/babylm_v2/train_v2.py`) — NEVER modifies Run #1 scripts.
Runs seamlessly on 1x H100/A100/G4 (Colab/RunPod), 2x RTX 3090 DDP (Linux), or CPU (`CUDA_VISIBLE_DEVICES=-1`).

Key Capabilities:
1. **HyperDelta-RT v2.4 Architecture (`src/models/hyper_delta_v24.py`)**:
   - Supports `dh in {64, 96, 128}` (`55m_dh96`, `58m_dh128`, `58m_dh96`, `58m_dh64`, `59m_dh128`,
     `63m_dh128`, `67m_dh64`, `67m_dh128`, `52m_dh64`, `tiny`), `bookend_window in {256, 512}`,
     `seq_len in {512, 1024}`, `K in {1, 2}` Golden-Angle parallel worlds (checkpointed streaming LMHead),
     independent `dropout`, `emb_dropout`, `attn_dropout`, and PaLM/Gemma logit `z_loss_weight`.
2. **Optimizers & Schedules**:
   - `adamuon_adamw` (AdaMuon adaptive second-moment RMS matching + AdamW), `muon_adamw`, `adamw`.
   - Decoupled weight decay controls: `--weight-decay` (default `0.1`), optional `--muon-wd`,
     and independent `--emb-weight-decay` (default `0.0` for 25M-param 32K tied embeddings!).
   - `--lr-schedule wsd | cosine` (Warmup-Stable-Decay with `--wsd-decay-frac 0.20`,
     `--wsd-decay-shape cosine|linear|sqrt`, `--min-lr-ratio 0.0` landing cleanly at 100M words).
3. **Variance Reduction & Dev-Only Model Selection**:
   - Continuous FP32 EMA (`--ema 0.998`) + Cooldown Tail Weight Averaging SWA (`--swa-tail-frac 0.20`).
   - Saves `best.pt`, `best_ema.pt`, `final.pt`, `final_ema.pt`, `final_swa.pt`, and `latest.pt`.
   - Evaluates ALL candidates on domain-proportional `BabyLM-dev` chunks and exports the strictly best
     one via `experiments/babylm_v2/hf_export_v2.py` (standalone `python -I` HF v2.4 dir with `LRT_EVAL_T`).
4. **Native Integration with `experiments/babylm_v2/data/curriculum_dataset.py`**:
   - Per-file tokenized binary cache (`episode_bos_eos` preserving trained `\\n`, `<|bos|>`, `<|eos|>`).
   - Stratified low-discrepancy shifted epoch offsets across epochs 0..9 + all 5 legal curriculum modes.
   - Exact `WordBudgetTracker` charging `seq_len + 1` tokens/block (`words_exposed <= 100,000,000`,
     `hard_max_epochs <= 10`, AND every individual file `<= 10.0x`, `legal_cap_ok == True`).
5. **Apples-to-Apples Multi-Depth Dev Metrics (`eval_T in {1, 2, 4, 8, 12, 16}`)**:
   - Reports token-level dev PPL, **word-level dev PPL (`exp(total_nll / total_dev_words)`)**,
     and **bits-per-byte (`bpb`)** across every depth `T`!
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from src.common import ModelConfig, seed_everything
from src.metrics import count_params
from src.models.hyper_delta_v24 import HyperDeltaV24, V24_PRESETS, build_v24_config
from src.models.hyper_delta_v25 import HyperDeltaV25, V25_PRESETS, build_v25_config
from experiments.babylm_v2.data.curriculum_dataset import (
    BabyLMCurriculumPlanner,
    DevEvalSet,
    PerFileCorpusCache,
    VALID_CURRICULUM_MODES,
    VALID_DOC_MODES,
    WordBudgetTracker,
    prepare_or_load_v2_cache,
)
from experiments.babylm_v2.hf_export_v2 import export_hf_model_auto_dir, export_hf_model_v24_dir, export_hf_model_v25_dir


OFFICIAL_MILESTONES_WORDS: Tuple[Tuple[str, int], ...] = (
    ("1M", 1_000_000),
    ("2M", 2_000_000),
    ("3M", 3_000_000),
    ("4M", 4_000_000),
    ("5M", 5_000_000),
    ("6M", 6_000_000),
    ("7M", 7_000_000),
    ("8M", 8_000_000),
    ("9M", 9_000_000),
    ("10M", 10_000_000),
    ("20M", 20_000_000),
    ("30M", 30_000_000),
    ("40M", 40_000_000),
    ("50M", 50_000_000),
    ("60M", 60_000_000),
    ("70M", 70_000_000),
    ("80M", 80_000_000),
    ("90M", 90_000_000),
    ("100M", 100_000_000),
)


# ---------------------------------------------------------------------------
# Muon / AdaMuon + AdamW Hybrid Optimizer (Decoupled WD + Safe BF16 NS5)
# ---------------------------------------------------------------------------


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz matrix orthogonalization with safe FP32 norm guard."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    norm = G.float().norm().clamp_min(eps)
    X = (G.float() / norm).to(dtype=work_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)
    for _ in range(int(steps)):
        A = X @ X.transpose(0, 1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(0, 1)
    return X.to(dtype=G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid AdaMuon / Muon + AdamW optimizer with independent decoupled weight decay per group."""

    def __init__(
        self,
        param_groups: List[Dict[str, Any]],
        *,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        adamuon: bool = False,
        adamuon_beta2: float = 0.95,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=1e-3,
            weight_decay=0.1,
            kind="adamw",
            muon_momentum=float(muon_momentum),
            muon_nesterov=bool(muon_nesterov),
            muon_ns_steps=int(muon_ns_steps),
            adamuon=bool(adamuon),
            adamuon_beta2=float(adamuon_beta2),
            adam_betas=tuple(adam_betas),
            adam_eps=float(adam_eps),
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            kind = group.get("kind", "adamw")
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))

            if kind == "muon":
                beta = float(group["muon_momentum"])
                nesterov = bool(group["muon_nesterov"])
                ns_steps = int(group["muon_ns_steps"])
                use_adamuon = bool(group["adamuon"])
                beta2 = float(group["adamuon_beta2"])
                eps = float(group["adam_eps"])
                param_splits = group.get("param_splits", None)
                wide_fix = bool(group.get("wide_matrix_scale", False))

                for p_idx, p in enumerate(group["params"]):
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim != 2:
                        raise ValueError(f"Muon param must be 2D, got shape {tuple(p.shape)}")

                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                        if use_adamuon:
                            state["v_buf"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    buf = state["momentum_buffer"]
                    gf = g.float()
                    buf.mul_(beta).add_(gf)
                    update_in = gf.add(buf, alpha=beta) if nesterov else buf

                    split_spec = param_splits[p_idx] if (param_splits is not None and p_idx < len(param_splits)) else None
                    rows, cols = p.shape[0], p.shape[1]

                    if split_spec is not None:
                        s_dim, s_sizes = split_spec
                        in_chunks = torch.split(update_in, s_sizes, dim=s_dim)
                        orth_chunks = [zeropower_via_newtonschulz5(ch, steps=ns_steps) for ch in in_chunks]
                        if use_adamuon:
                            orth_full = torch.cat(orth_chunks, dim=s_dim)
                            v = state["v_buf"]
                            v.mul_(beta2).addcmul_(orth_full, orth_full, value=1.0 - beta2)
                            bc2 = 1.0 - (beta2 ** state["step"])
                            denom_full = (v / bc2).sqrt().add_(eps)
                            u_full = orth_full / denom_full
                            u_chunks = torch.split(u_full, s_sizes, dim=s_dim)
                            upd_chunks: List[torch.Tensor] = []
                            for ch_u in u_chunks:
                                r_sub, c_sub = ch_u.shape[0], ch_u.shape[1]
                                eff_c = cols if s_dim == 1 else c_sub
                                u_rms = ch_u.pow(2).mean().sqrt().clamp_min(eps)
                                w_fac = min(1.0, math.sqrt(float(r_sub) / float(eff_c))) if wide_fix else 1.0
                                upd_chunks.append(ch_u * (w_fac / (u_rms * math.sqrt(float(eff_c)))))
                            step_update = torch.cat(upd_chunks, dim=s_dim)
                        else:
                            upd_chunks = []
                            for ch_o in orth_chunks:
                                r_sub, c_sub = ch_o.shape[0], ch_o.shape[1]
                                eff_c = cols if s_dim == 1 else c_sub
                                scale = math.sqrt(float(r_sub) / float(eff_c)) if wide_fix else math.sqrt(max(1.0, float(r_sub) / float(eff_c)))
                                upd_chunks.append(ch_o * scale)
                            step_update = torch.cat(upd_chunks, dim=s_dim)
                    else:
                        orth = zeropower_via_newtonschulz5(update_in, steps=ns_steps)
                        if use_adamuon:
                            v = state["v_buf"]
                            v.mul_(beta2).addcmul_(orth, orth, value=1.0 - beta2)
                            bc2 = 1.0 - (beta2 ** state["step"])
                            denom = (v / bc2).sqrt().add_(eps)
                            u = orth / denom
                            u_rms = u.pow(2).mean().sqrt().clamp_min(eps)
                            w_fac = min(1.0, math.sqrt(float(rows) / float(cols))) if wide_fix else 1.0
                            step_update = u * (w_fac / (u_rms * math.sqrt(float(cols))))
                        else:
                            scale = math.sqrt(float(rows) / float(cols)) if wide_fix else math.sqrt(max(1.0, float(rows) / float(cols)))
                            step_update = orth * scale

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(step_update.to(dtype=p.dtype), alpha=-lr)
            else:
                beta1, beta2 = group["adam_betas"]
                eps = float(group["adam_eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - (beta1 ** state["step"])
                    bc2 = 1.0 - (beta2 ** state["step"])
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m.to(dtype=p.dtype), denom.to(dtype=p.dtype), value=-step_size)

        return loss


class _MTP2Adapter(nn.Module):
    """Training-only causal lookahead (t+2) adapter; discarded cleanly at HF export (0 eval cost/params)."""

    def __init__(self, d_model: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.norm_eps = float(norm_eps)
        self.norm_w = nn.Parameter(torch.ones(int(d_model)))
        self.proj = nn.Linear(int(d_model), int(d_model), bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = self.norm_w if self.norm_w.dtype == h.dtype else self.norm_w.to(h.dtype)
        hn = F.rms_norm(h, (h.size(-1),), w, self.norm_eps)
        return h + self.proj(hn)


def _load_frozen_self_distill_teacher(
    teacher_dir: Path,
    *,
    expected_vocab_size: int,
    device: torch.device,
    use_bf16: bool,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load our own frozen HyperDelta HF checkpoint for closed-system Born-Again Self-Distillation.

    Enforces BabyLM 2026 §4.1 / §6 closed-system rule: ONLY permits our own `hyperdelta_v24` /
    `hyperdelta_v25` architectures sharing the exact same `train_10M` vocabulary size.
    """
    cfg_path = teacher_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Self-distillation teacher missing config.json: {cfg_path}")
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_type = str(cfg_raw.get("model_type", "")).lower()
    if model_type not in ("hyperdelta_v25", "hyperdelta_v24"):
        raise ValueError(
            f"Refusing non-HyperDelta self-distillation teacher model_type='{model_type}' "
            f"(only closed-system hyperdelta_v24/hyperdelta_v25 allowed under BabyLM 2026 rules!)"
        )
    t_vocab = int(cfg_raw.get("vocab_size", -1))
    if t_vocab != int(expected_vocab_size):
        raise ValueError(
            f"Self-distillation teacher vocab_size={t_vocab} != student vocab_size={expected_vocab_size}"
        )

    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    teacher = AutoModelForCausalLM.from_pretrained(str(teacher_dir), trust_remote_code=True)
    teacher = teacher.to(device=device, dtype=dtype).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    info = {
        "teacher_dir": str(teacher_dir),
        "teacher_model_type": model_type,
        "teacher_vocab_size": t_vocab,
        "teacher_default_T": int(cfg_raw.get("default_num_steps", cfg_raw.get("eval_num_steps", 2))),
        "teacher_eval_k": int(cfg_raw.get("eval_k", 1)),
        "teacher_dtype": str(dtype),
    }
    return teacher, info


def _compute_self_distill_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 2.0,
    topk: int = 64,
    chunk_tokens: int = 128,
) -> torch.Tensor:
    """Memory-safe fp32 KL(p_T(tau) || p_S(tau)) * tau^2 supporting top-k (fast) or chunked full-vocab."""
    tau = max(1e-3, float(temperature))
    inv_tau = 1.0 / tau
    B, N, V = student_logits.shape
    k_eff = min(int(topk), V) if int(topk) > 0 else 0

    if k_eff > 0:
        with torch.no_grad():
            t_top_vals, t_top_idx = torch.topk(teacher_logits.float(), k=k_eff, dim=-1)
            t_scaled = t_top_vals * inv_tau
            p_t = F.softmax(t_scaled, dim=-1)
            log_p_t = F.log_softmax(t_scaled, dim=-1)
        s_top = student_logits.gather(dim=-1, index=t_top_idx).float() * inv_tau
        log_p_s = F.log_softmax(s_top, dim=-1)
        kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
        return kl * (tau * tau)

    # Full-vocab sequence-chunked KL (bounded VRAM even at seq_len=1024, V=32K)
    kl_sum = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    cs = max(1, int(chunk_tokens))
    for s in range(0, N, cs):
        e = min(N, s + cs)
        with torch.no_grad():
            t_c = teacher_logits[:, s:e, :].float() * inv_tau
            p_t = F.softmax(t_c, dim=-1)
            log_p_t = F.log_softmax(t_c, dim=-1)
        s_c = student_logits[:, s:e, :].float() * inv_tau
        log_p_s = F.log_softmax(s_c, dim=-1)
        kl_sum = kl_sum + (p_t * (log_p_t - log_p_s)).sum(dim=-1).sum()
    return (kl_sum / float(max(1, B * N))) * (tau * tau)


def _infer_muon_param_splits(model: nn.Module) -> Dict[int, Tuple[int, Tuple[int, ...]]]:
    """Map fused 2D parameter `id(p)` -> `(split_dim, split_sizes)` for clean per-projection NS5."""
    splits: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
    for mod in model.modules():
        if hasattr(mod, "attn_qkv_proj") and isinstance(mod.attn_qkv_proj, nn.Linear):
            w = mod.attn_qkv_proj.weight
            if w.shape[0] % 3 == 0:
                c = w.shape[0] // 3
                splits[id(w)] = (0, (c, c, c))
        if hasattr(mod, "delta_qkv_proj") and isinstance(mod.delta_qkv_proj, nn.Linear):
            w = mod.delta_qkv_proj.weight
            if w.shape[0] % 3 == 0:
                c = w.shape[0] // 3
                splits[id(w)] = (0, (c, c, c))
        if hasattr(mod, "w_gate_up") and isinstance(mod.w_gate_up, nn.Linear):
            w = mod.w_gate_up.weight
            if w.shape[0] % 2 == 0:
                c = w.shape[0] // 2
                splits[id(w)] = (0, (c, c))
        if (
            hasattr(mod, "o_proj")
            and isinstance(mod.o_proj, nn.Linear)
            and hasattr(mod, "d_attn")
            and hasattr(mod, "d_delta")
        ):
            w = mod.o_proj.weight
            da, dd = int(mod.d_attn), int(mod.d_delta)
            if da > 0 and dd > 0 and (da + dd == w.shape[1]):
                splits[id(w)] = (1, (da, dd))
    return splits


def build_v2_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str,
    muon_lr: float,
    adam_lr: float,
    weight_decay: float,
    muon_wd: Optional[float] = None,
    embed_wd: float = 0.0,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    adamuon_beta2: float = 0.95,
    muon_min_dim: int = 64,
    split_muon_qkv: bool = False,
    extra_modules: Optional[Sequence[nn.Module]] = None,
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    opt_key = optimizer_name.lower()
    if opt_key not in ("muon_adamw", "adamuon_adamw", "adamw"):
        raise ValueError(f"Unknown --optimizer '{optimizer_name}'; choose adamuon_adamw|muon_adamw|adamw")

    eff_muon_wd = float(weight_decay if muon_wd is None else muon_wd)
    eff_embed_wd = float(embed_wd)

    split_map = _infer_muon_param_splits(model) if split_muon_qkv else {}
    muon_params: List[nn.Parameter] = []
    muon_param_splits: List[Optional[Tuple[int, Tuple[int, ...]]]] = []
    embed_params: List[nn.Parameter] = []
    adam_decay_params: List[nn.Parameter] = []
    adam_nodecay_params: List[nn.Parameter] = []
    seen_ids: set[int] = set()

    named_iter: List[Tuple[str, nn.Parameter]] = list(model.named_parameters())
    if extra_modules:
        for idx_em, em in enumerate(extra_modules):
            for ename, ep in em.named_parameters():
                named_iter.append((f"_aux_mod_{idx_em}.{ename}", ep))

    for name, p in named_iter:
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        is_emb_or_head = ("tok_emb" in name) or ("lm_head" in name)
        is_aux_mod = name.startswith("_aux_mod_")
        is_muon_eligible = (
            opt_key in ("muon_adamw", "adamuon_adamw")
            and (p.ndim == 2)
            and (not is_emb_or_head)
            and (not is_aux_mod)
            and (min(p.shape) >= int(muon_min_dim))
        )
        if is_muon_eligible:
            muon_params.append(p)
            muon_param_splits.append(split_map.get(pid, None))
        elif is_emb_or_head:
            embed_params.append(p)
        elif p.ndim >= 2:
            adam_decay_params.append(p)
        else:
            adam_nodecay_params.append(p)

    groups: List[Dict[str, Any]] = []
    if muon_params:
        groups.append(
            {
                "name": "muon_hidden",
                "params": muon_params,
                "param_splits": muon_param_splits if split_muon_qkv else None,
                "wide_matrix_scale": bool(split_muon_qkv),
                "kind": "muon",
                "lr": float(muon_lr),
                "base_lr": float(muon_lr),
                "weight_decay": eff_muon_wd,
            }
        )
    if embed_params:
        groups.append(
            {
                "name": "adam_embed",
                "params": embed_params,
                "kind": "adamw",
                "lr": float(adam_lr),
                "base_lr": float(adam_lr),
                "weight_decay": eff_embed_wd,
            }
        )
    if adam_decay_params:
        groups.append(
            {
                "name": "adam_decay",
                "params": adam_decay_params,
                "kind": "adamw",
                "lr": float(adam_lr),
                "base_lr": float(adam_lr),
                "weight_decay": float(weight_decay),
            }
        )
    if adam_nodecay_params:
        groups.append(
            {
                "name": "adam_nodecay",
                "params": adam_nodecay_params,
                "kind": "adamw",
                "lr": float(adam_lr),
                "base_lr": float(adam_lr),
                "weight_decay": 0.0,
            }
        )

    opt = MuonAdamW(
        groups,
        muon_momentum=muon_momentum,
        muon_nesterov=True,
        muon_ns_steps=muon_ns_steps,
        adamuon=(opt_key == "adamuon_adamw"),
        adamuon_beta2=adamuon_beta2,
    )
    summary: Dict[str, Any] = {
        "muon_tensors": len(muon_params),
        "muon_params": sum(p.numel() for p in muon_params),
        "muon_wd": eff_muon_wd,
        "embed_tensors": len(embed_params),
        "embed_params": sum(p.numel() for p in embed_params),
        "embed_wd": eff_embed_wd,
        "adam_decay_tensors": len(adam_decay_params),
        "adam_decay_params": sum(p.numel() for p in adam_decay_params),
        "adam_decay_wd": float(weight_decay),
        "adam_nodecay_tensors": len(adam_nodecay_params),
        "adam_nodecay_params": sum(p.numel() for p in adam_nodecay_params),
    }
    return opt, summary


# ---------------------------------------------------------------------------
# Synchronized Depth Sampling, Cosine/WSD LR Schedule, EMA, SWA, Multi-T Eval
# ---------------------------------------------------------------------------


def sample_synced_depth(
    step_idx: int,
    micro_idx: int,
    seed: int,
    t_mean: int,
    t_min: int,
    t_max: int,
    depth_sigma: float,
) -> int:
    if t_min >= t_max:
        return int(t_min)
    rng = random.Random(int(seed) * 1_000_003 + int(step_idx) * 1009 + int(micro_idx) * 37)
    mu = math.log(max(1.0, float(t_mean))) - 0.5 * (depth_sigma ** 2)
    rate = max(0.1, math.exp(mu + depth_sigma * rng.gauss(0.0, 1.0)))
    L = math.exp(-rate)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= rng.random()
    return max(int(t_min), min(int(t_max), k))


def lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    schedule: str = "wsd",
    min_lr_ratio: float = 0.0,
    wsd_decay_frac: float = 0.20,
    wsd_decay_shape: str = "cosine",
) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = max(0.0, min(1.0, prog))
    if schedule == "wsd":
        stable_end = max(0.0, 1.0 - float(wsd_decay_frac))
        if prog < stable_end:
            return 1.0
        d_prog = (prog - stable_end) / max(1e-8, 1.0 - stable_end)
        if wsd_decay_shape == "linear":
            decay = 1.0 - d_prog
        elif wsd_decay_shape == "sqrt":
            decay = 1.0 - math.sqrt(max(0.0, d_prog))
        else:
            decay = 0.5 * (1.0 + math.cos(math.pi * d_prog))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * decay)
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


class ModelEMA:
    """FP32-accumulated Exponential Moving Average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.998) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().float().clone()
            for k, v in model.state_dict().items()
            if torch.is_floating_point(v)
        }

    @torch.no_grad()
    def update(self, model: nn.Module, lr_mult: Optional[float] = None) -> None:
        self.num_updates += 1
        d = min(self.decay, float(1 + self.num_updates) / float(10 + self.num_updates))
        if lr_mult is not None:
            m = max(0.0, min(1.0, float(lr_mult)))
            d = 1.0 - (1.0 - d) * m
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> None:
        with torch.no_grad():
            sd = model.state_dict()
            for k, v in self.shadow.items():
                if k in sd:
                    sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))

    def cpu_state_dict(self, ref_model: nn.Module) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in ref_model.state_dict().items():
            if k in self.shadow:
                out[k] = self.shadow[k].detach().to(device="cpu", dtype=v.dtype)
            else:
                out[k] = v.detach().cpu()
        return out


class ModelSWA:
    """Cooldown Tail Weight Averaging (SWA over the final decay phase, e.g. last 20% of steps)."""

    def __init__(self, model: nn.Module) -> None:
        self.num_averaged = 0
        self.avg: Dict[str, torch.Tensor] = {
            k: torch.zeros_like(v.detach(), dtype=torch.float32)
            for k, v in model.state_dict().items()
            if torch.is_floating_point(v)
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_averaged += 1
        inv_n = 1.0 / float(self.num_averaged)
        for k, v in model.state_dict().items():
            if k in self.avg:
                self.avg[k].add_(v.detach().float() - self.avg[k], alpha=inv_n)

    def copy_to(self, model: nn.Module) -> None:
        if self.num_averaged <= 0:
            return
        with torch.no_grad():
            sd = model.state_dict()
            for k, v in self.avg.items():
                if k in sd:
                    sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))

    def cpu_state_dict(self, ref_model: nn.Module) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in ref_model.state_dict().items():
            if k in self.avg and self.num_averaged > 0:
                out[k] = self.avg[k].detach().to(device="cpu", dtype=v.dtype)
            else:
                out[k] = v.detach().cpu()
        return out


@torch.no_grad()
def evaluate_dev_multi_T(
    raw_model: nn.Module,
    dev_set: DevEvalSet,
    eval_Ts: Sequence[int],
    eval_k: int,
    eval_bs: int,
    device: torch.device,
    use_bf16: bool,
    rank: int,
    world_size: int,
) -> Dict[str, Any]:
    """Evaluate domain-proportional `BabyLM-dev` token PPL, word PPL, and BPB across all `T`."""
    was_training = raw_model.training
    raw_model.eval()

    my_chunks = dev_set.chunks[rank::world_size]
    tok_ppl_by_T: Dict[str, float] = {}
    word_ppl_by_T: Dict[str, float] = {}
    bpb_by_T: Dict[str, float] = {}
    best_tok_ppl = float("inf")
    best_word_ppl = float("inf")
    best_bpb = float("inf")
    best_T = int(eval_Ts[0])

    for T in eval_Ts:
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        tok_sum = torch.zeros((), device=device, dtype=torch.float64)

        for start in range(0, len(my_chunks), eval_bs):
            batch_np = my_chunks[start : start + eval_bs]
            batch = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
            x = batch[:, :-1]
            y = batch[:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = raw_model(x, num_steps=int(T), num_worlds=int(eval_k))
                loss = F.cross_entropy(
                    out.logits.reshape(-1, out.logits.size(-1)).float(),
                    y.reshape(-1),
                    reduction="sum",
                )
            loss_sum += loss.double()
            tok_sum += float(y.numel())

        if world_size > 1 and dist.is_initialized():
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(tok_sum, op=dist.ReduceOp.SUM)

        m = dev_set.metrics_from_total_nll(
            total_nll=float(loss_sum.item()),
            evaluated_tokens=int(tok_sum.item()),
        )
        key = str(int(T))
        tok_ppl_by_T[key] = float(m["token_ppl"])
        word_ppl_by_T[key] = float(m["word_ppl"])
        bpb_by_T[key] = float(m["bits_per_byte"])
        if float(m["word_ppl"]) < best_word_ppl:
            best_word_ppl = float(m["word_ppl"])
            best_tok_ppl = float(m["token_ppl"])
            best_bpb = float(m["bits_per_byte"])
            best_T = int(T)

    if was_training:
        raw_model.train()
    return {
        "dev_ppl_by_T": tok_ppl_by_T,
        "dev_word_ppl_by_T": word_ppl_by_T,
        "dev_bpb_by_T": bpb_by_T,
        "best_dev_ppl": best_tok_ppl,
        "best_dev_word_ppl": best_word_ppl,
        "best_dev_bpb": best_bpb,
        "best_T": best_T,
    }


def save_checkpoint(
    path: Path,
    state_dict: Dict[str, torch.Tensor],
    model_cfg: ModelConfig,
    meta: Dict[str, Any],
    optimizer: Optional[torch.optim.Optimizer] = None,
    ema_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    ema_meta: Optional[Dict[str, Any]] = None,
    swa_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    swa_num: int = 0,
    mtp_state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": state_dict,
        "model_config": asdict(model_cfg),
        "meta": meta,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if ema_state_dict is not None:
        payload["ema_state_dict"] = ema_state_dict
        if ema_meta is not None:
            payload["ema_meta"] = ema_meta
    if swa_state_dict is not None and swa_num > 0:
        payload["swa_state_dict"] = swa_state_dict
        payload["swa_meta"] = {"num_averaged": int(swa_num)}
    if mtp_state_dict is not None:
        payload["mtp_adapter_state_dict"] = mtp_state_dict
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(path)


def _format_progress_row(
    *,
    status: str,
    run_name: str,
    model_name: str,
    params_m: float,
    non_embed_m: float,
    optimizer_label: str,
    vocab_size: int,
    step: int,
    max_steps: int,
    epoch: float,
    max_epochs: float,
    tokens_seen: int,
    words_exposed: int,
    max_words: int,
    legal_cap_ok: bool,
    train_loss: float,
    ce_loss: float,
    z_loss: float,
    lr_muon: float,
    lr_adam: float,
    tok_per_sec: float,
    eta_sec: float,
    eval_res: Optional[Dict[str, Any]] = None,
    best_dev_ppl: Optional[float] = None,
    best_dev_word_ppl: Optional[float] = None,
    best_T: Optional[int] = None,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "status": status,
        "run_name": run_name,
        "model_name": model_name,
        "params_m": round(params_m, 3),
        "non_embed_m": round(non_embed_m, 3),
        "optimizer": optimizer_label,
        "vocab_size": int(vocab_size),
        "step": int(step),
        "max_steps": int(max_steps),
        "epoch": round(float(epoch), 4),
        "max_epochs": round(float(max_epochs), 2),
        "tokens_seen": int(tokens_seen),
        "words_exposed": int(words_exposed),
        "max_words": int(max_words),
        "progress_pct": round(100.0 * float(words_exposed) / float(max(1, max_words)), 3),
        "legal_cap_ok": bool(legal_cap_ok),
        "train_loss": round(float(train_loss), 5),
        "ce_loss": round(float(ce_loss), 5),
        "z_loss": round(float(z_loss), 5),
        "lr_muon": float(lr_muon),
        "lr_adam": float(lr_adam),
        "lr": float(lr_adam),
        "tokens_per_sec": round(float(tok_per_sec), 1),
        "eta_sec": round(float(max(0.0, eta_sec)), 1),
    }
    if eval_res is not None:
        row["dev_ppl_by_T"] = eval_res["dev_ppl_by_T"]
        row["dev_word_ppl_by_T"] = eval_res["dev_word_ppl_by_T"]
        row["dev_bpb_by_T"] = eval_res["dev_bpb_by_T"]
    if best_dev_ppl is not None and math.isfinite(best_dev_ppl):
        row["best_dev_ppl"] = round(float(best_dev_ppl), 4)
    if best_dev_word_ppl is not None and math.isfinite(best_dev_word_ppl):
        row["best_dev_word_ppl"] = round(float(best_dev_word_ppl), 4)
    if best_T is not None:
        row["best_T"] = int(best_T)
    return row


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BabyLM 2026 Strict-Small v2.4 Trainer for HyperDelta-RT v2.4")
    # Paths
    p.add_argument("--train-dir", type=str, required=True)
    p.add_argument("--dev-dir", type=str, required=True)
    p.add_argument("--tokenizer-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--run-name", type=str, default=None)

    # Architecture (HyperDelta-RT v2.4 & v2.5)
    all_presets = sorted(set(V24_PRESETS.keys()) | set(V25_PRESETS.keys()))
    p.add_argument("--arch", type=str, default="auto", choices=("auto", "v24", "v25"))
    p.add_argument("--preset", "--size", dest="preset", type=str, default="58m_dh128", choices=all_presets)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--dh", type=int, default=None, help="Optional head_dim override (sets n_heads = d_model // dh)")
    p.add_argument("--d-ff", type=int, default=None)
    p.add_argument("--n-prelude-layers", type=int, default=None, help="v2.5 prelude block count override")
    p.add_argument("--n-core-layers", type=int, default=None, help="v2.5 distinct recurrent core block count override")
    p.add_argument("--n-coda-layers", type=int, default=None, help="v2.5 coda block count override")
    p.add_argument("--delta-head-ratio", type=float, default=None, help="v2.5 fraction of heads assigned to H-DeltaScan")
    p.add_argument("--pos-encoding", type=str, default=None, choices=("alibi", "rope", "rope_alibi"), help="v2.5 Branch A window pos encoding (alibi|rope|rope_alibi)")
    p.add_argument("--rope-base", type=float, default=None, help="v2.5 RoPE theta base (default 10000.0)")
    p.add_argument("--delta-gate-init", type=str, default=None, choices=("spectral", "long_overwrite"), help="v2.5 H-DeltaScan gate bias init")
    p.add_argument("--dw-conv-mode", type=str, default=None, choices=("shared", "delta_only"), help="v2.5 DW-conv routing (shared|delta_only)")
    p.add_argument("--head-o-norm", action="store_true", help="v2.5.1 per-head RMSNorm on Branch A & B outputs (fixes multi-timescale head crushing)")
    p.add_argument("--emb-scale-sqrt-d", action="store_true", help="v2.5.1 scale tok_emb entering Prelude by sqrt(d_model) (fixes Prelude grad spike)")
    p.add_argument("--qk-norm-init", type=float, default=None, help="v2.5.1 initial QK-RMSNorm weight gain (default 1.0; e.g. 1.4 for sharp early pointers)")
    p.add_argument("--lyapunov-eps", type=float, default=None, help="v2.5.1 Lyapunov brake eps (default 0.10; 0.0 disables brake)")
    p.add_argument("--clean-t0-core", action="store_true", help="v2.5.1 pass t=0 cleanly through core_blocks without outer gate dampening")
    p.add_argument("--mtp-weight", type=float, default=0.0, help="Training-only causal lookahead t+2 MTP loss weight (0 disables; annealed to 0 over cooldown)")
    p.add_argument("--mtp-anneal-start", type=float, default=None, help="Step fraction at which --mtp-weight begins linear decay to 0.0 (e.g. 0.80; overrides --mtp-decay-frac)")
    p.add_argument("--mtp-decay-frac", type=float, default=0.20, help="Final step fraction over which --mtp-weight linearly anneals to 0.0 (used when --mtp-anneal-start is omitted)")
    p.add_argument("--self-distill-teacher", type=str, default=None, help="'ema' (100% single-run <=100M online EMA self-distillation) or path to own frozen HyperDelta HF teacher dir")
    p.add_argument("--self-distill-weight", type=float, default=0.0, help="KL self-distillation loss weight (0 disables; linearly annealed to 0 from --self-distill-anneal-start)")
    p.add_argument("--self-distill-temp", type=float, default=2.0, help="Self-distillation softmax temperature tau")
    p.add_argument("--self-distill-topk", type=int, default=64, help="Top-k teacher logits for KL (64 fast/low-VRAM; 0 = chunked full-vocab)")
    p.add_argument("--self-distill-start-frac", type=float, default=0.25, help="Step fraction where online 'ema' self-distillation activates (ignored for frozen HF teacher unless >0)")
    p.add_argument("--self-distill-anneal-start", type=float, default=0.80, help="Step fraction where --self-distill-weight begins linear anneal to 0.0")
    p.add_argument("--self-distill-ema-sync", type=int, default=25, help="Sync online EMA teacher weights every N steps when --self-distill-teacher ema")
    p.add_argument("--self-distill-teacher-T", type=int, default=None, help="Optional recurrent depth override for self-distill teacher")
    p.add_argument("--self-distill-teacher-K", type=int, default=None, help="Optional parallel worlds override for self-distill teacher")
    p.add_argument("--self-distill-teacher-words", type=int, default=0, help="Reported teacher_words_exposed for split-budget HF teacher compliance accounting")
    p.add_argument("--d-w", type=int, default=None)
    p.add_argument("--n-ws-heads", type=int, default=None)
    p.add_argument("--m-slots", type=int, default=None)
    p.add_argument("--bookend-window", type=int, default=None)
    p.add_argument("--ws-block-size", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--emb-dropout", type=float, default=None, help="Independent embedding dropout (default: --dropout)")
    p.add_argument("--attn-dropout", type=float, default=None, help="Independent SDPA attn dropout (default: --dropout)")
    p.add_argument("--z-loss-weight", type=float, default=1e-4, help="Logit z-loss weight (0 disables)")
    p.add_argument("--k-train", type=int, default=1, help="Parallel worlds during training (1 or 2)")
    p.add_argument("--k-eval", type=int, default=1, help="Parallel worlds during eval & export (1 or 2)")
    p.add_argument("--T-mean", type=int, default=4, help="Mean recurrent depth during training")
    p.add_argument("--T-train-min", type=int, default=1)
    p.add_argument("--T-train-max", type=int, default=8)
    p.add_argument("--depth-sigma", type=float, default=0.35)
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--max-seq-len", type=int, default=2048)

    # Strict BabyLM 2026 Budget, Curriculum & Batching
    p.add_argument("--seq-len", type=int, default=512, help="Packed sequence length (512 or 1024)")
    p.add_argument("--micro-bs", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-words", type=int, default=100_000_000)
    p.add_argument("--hard-max-epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--doc-mode", type=str, default="episode_bos_eos", choices=VALID_DOC_MODES)
    p.add_argument("--gutenberg-episode-lines", type=int, default=1, help="Consecutive lines per Gutenberg episode (default 1; e.g. 6 for multi-paragraph continuity)")
    p.add_argument("--curriculum-mode", type=str, default="uniform", choices=VALID_CURRICULUM_MODES)
    p.add_argument("--curriculum-strength", type=float, default=0.7)

    # Optimizer, LR Schedule, EMA & Cooldown Tail SWA
    p.add_argument("--optimizer", type=str, default="adamuon_adamw", choices=("adamuon_adamw", "muon_adamw", "adamw"))
    p.add_argument("--muon-lr", type=float, default=0.015)
    p.add_argument("--adam-lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.10)
    p.add_argument("--muon-wd", type=float, default=None, help="Optional separate WD for Muon 2D matrices")
    p.add_argument(
        "--emb-weight-decay",
        "--embed-wd",
        dest="embed_wd",
        type=float,
        default=0.0,
        help="Decoupled WD for token embeddings (default 0.0 for 25M-param 32K tied emb)",
    )
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--adamuon-beta2", type=float, default=0.95)
    p.add_argument("--split-muon-qkv", action="store_true", help="v2.5.1 split fused QKV/GLU/o_proj before NS5 + fix wide-matrix AdaMuon scaling")
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=("cosine", "wsd"))
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--wsd-decay-frac", type=float, default=0.20)
    p.add_argument("--wsd-decay-shape", type=str, default="cosine", choices=("cosine", "linear", "sqrt"))
    p.add_argument("--min-lr-ratio", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.998, help="EMA decay (0.995..0.9995; 0 disables)")
    p.add_argument("--lr-gated-ema", action="store_true", help="v2.5.1 scale EMA update rate by lr/base_lr so EMA freezes as lr->0")
    p.add_argument("--swa-tail-frac", type=float, default=0.20, help="Final step fraction for SWA tail averaging (0 disables)")
    p.add_argument("--swa-every-steps", type=int, default=10, help="Sample weights into SWA every N tail steps")

    # Evaluation, Milestones, Resume & Standalone HF Export
    p.add_argument("--eval-T", type=str, default="1,2,4,8,12,16")
    p.add_argument("--eval-every-steps", type=int, default=250)
    p.add_argument("--late-eval-every", type=int, default=0, help="v2.5.1 finer eval cadence (e.g. 100) after --late-eval-start-frac of steps (0 disables)")
    p.add_argument("--late-eval-start-frac", type=float, default=0.70, help="Step fraction where --late-eval-every activates")
    p.add_argument("--export-dropout", type=float, default=None, help="Optional dropout override in exported HF config.json (e.g. 0.05 for GLUE)")
    p.add_argument("--export-emb-dropout", type=float, default=None, help="Optional emb_dropout override in exported HF config.json (e.g. 0.0 for GLUE)")
    p.add_argument("--export-attn-dropout", type=float, default=None, help="Optional attn_dropout override in exported HF config.json")
    p.add_argument("--eval-chunks", type=int, default=128)
    p.add_argument("--final-eval-chunks", type=int, default=512)
    p.add_argument("--eval-bs", type=int, default=16)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every-steps", type=int, default=500)
    p.add_argument("--save-milestones", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--export-hf", type=str, default=None)

    # Runtime
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args(argv)


def _init_distributed(device_arg: str) -> Tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if device_arg == "cpu" or (device_arg == "auto" and not torch.cuda.is_available()):
        if world_size > 1:
            dist.init_process_group(backend="gloo")
        return rank, local_rank, world_size, torch.device("cpu")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size, device


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    rank, local_rank, world_size, device = _init_distributed(args.device)
    is_main = rank == 0
    use_bf16 = bool((device.type == "cuda") and (not args.no_bf16))

    seed_everything(int(args.seed) + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else (out_dir / "cache")
    run_name = args.run_name or out_dir.name
    progress_path = out_dir / f"{run_name}_progress.jsonl"
    eval_Ts = [int(x.strip()) for x in args.eval_T.split(",") if x.strip()]

    # 1. Load / build strictly compliant per-file v2 cache + curriculum planner + exact word-budget tracker
    train_dir_p = Path(args.train_dir).expanduser().resolve()
    dev_dir_p = Path(args.dev_dir).expanduser().resolve()
    tok_dir_p = Path(args.tokenizer_dir).expanduser().resolve()

    cache: PerFileCorpusCache = prepare_or_load_v2_cache(
        train_dir=train_dir_p,
        dev_dir=dev_dir_p,
        tokenizer_dir=tok_dir_p,
        cache_dir=cache_dir,
        rank=rank,
        world_size=world_size,
        doc_mode=args.doc_mode,
        gutenberg_episode_lines=int(args.gutenberg_episode_lines),
    )
    data_manifest = cache.manifest
    vocab_size = int(cache.vocab_size)
    pad_id = int(cache.pad_token_id)
    train_corpus_words = int(cache.train_total_words)
    max_epochs_budget = float(args.max_words) / float(max(1, train_corpus_words))
    hard_max_epochs = min(int(args.hard_max_epochs), max(1, int(math.floor(max_epochs_budget + 1e-9))))

    planner = BabyLMCurriculumPlanner(
        cache,
        seq_len=int(args.seq_len),
        mode=args.curriculum_mode,
        hard_max_epochs=hard_max_epochs,
        seed=int(args.seed),
        curriculum_strength=float(args.curriculum_strength),
        tokenizer_dir=tok_dir_p,
    )
    tracker = WordBudgetTracker(
        cache.train_stats,
        max_words=int(args.max_words),
        hard_max_epochs=hard_max_epochs,
    )

    # Exact dry-run step budget so WSD/Cosine LR schedule hits min_lr_ratio at the EXACT final legal step!
    est_legal_steps, est_final_words = planner.estimate_total_steps(
        world_size=world_size,
        micro_bs=int(args.micro_bs),
        grad_accum=int(args.grad_accum),
        max_words=int(args.max_words),
    )
    global_tokens_per_step = int(world_size * args.micro_bs * args.grad_accum * (args.seq_len + 1))
    total_steps = min(est_legal_steps, int(args.max_steps)) if args.max_steps is not None else est_legal_steps
    total_steps = max(1, total_steps)
    warmup_steps = max(1, int(round(float(args.warmup_frac) * total_steps))) if total_steps >= 20 else 0

    # 2. Build HyperDeltaV24 or HyperDeltaV25 model
    is_v25 = (args.arch == "v25") or (args.arch == "auto" and args.preset in V25_PRESETS)
    arch_version = "v2.5" if is_v25 else "v2.4"
    preset_table = V25_PRESETS if is_v25 else V24_PRESETS
    if args.preset not in preset_table:
        raise ValueError(f"Preset '{args.preset}' does not belong to --arch {arch_version}")

    ov: Dict[str, Any] = {}
    if args.d_model is not None:
        ov["d_model"] = int(args.d_model)
    if args.n_heads is not None:
        ov["n_heads"] = int(args.n_heads)
    elif args.dh is not None:
        eff_d = int(args.d_model or preset_table[args.preset]["d_model"])
        if eff_d % int(args.dh) != 0:
            raise ValueError(f"d_model={eff_d} not divisible by --dh={args.dh}")
        ov["n_heads"] = eff_d // int(args.dh)
    if is_v25:
        for key_arg, key_cfg in (
            ("d_ff", "d_ff"),
            ("n_prelude_layers", "n_prelude_layers"),
            ("n_core_layers", "n_core_layers"),
            ("n_coda_layers", "n_coda_layers"),
            ("bookend_window", "bookend_window"),
            ("chunk_size", "chunk_size"),
        ):
            val = getattr(args, key_arg, None)
            if val is not None:
                ov[key_cfg] = int(val)
        if args.delta_head_ratio is not None:
            ov["delta_head_ratio"] = float(args.delta_head_ratio)
        if args.pos_encoding is not None:
            ov["pos_encoding"] = str(args.pos_encoding)
        if args.rope_base is not None:
            ov["rope_base"] = float(args.rope_base)
        if args.delta_gate_init is not None:
            ov["delta_gate_init"] = str(args.delta_gate_init)
        if args.dw_conv_mode is not None:
            ov["dw_conv_mode"] = str(args.dw_conv_mode)
        if bool(args.head_o_norm):
            ov["head_o_norm"] = True
        if bool(args.emb_scale_sqrt_d):
            ov["emb_scale_sqrt_d"] = True
        if args.qk_norm_init is not None:
            ov["qk_norm_init"] = float(args.qk_norm_init)
        if args.lyapunov_eps is not None:
            ov["lyapunov_eps"] = float(args.lyapunov_eps)
        if bool(args.clean_t0_core):
            ov["clean_t0_core"] = True
        model_cfg = build_v25_config(
            preset_name=args.preset,
            vocab_size=vocab_size,
            pad_token_id=pad_id,
            max_seq_len=max(int(args.max_seq_len), int(args.seq_len)),
            dropout=float(args.dropout),
            emb_dropout=args.emb_dropout,
            attn_dropout=args.attn_dropout,
            z_loss_weight=float(args.z_loss_weight),
            num_steps=int(args.T_mean),
            k_train=int(args.k_train),
            k_eval=int(args.k_eval),
            t_train_min=int(args.T_train_min),
            t_train_max=int(args.T_train_max),
            depth_sigma=float(args.depth_sigma),
            gradient_checkpointing=not bool(args.no_grad_ckpt),
            overrides=ov,
        )
        raw_model: nn.Module = HyperDeltaV25(model_cfg).to(device)
    else:
        for key_arg, key_cfg in (
            ("d_ff", "d_ff"),
            ("d_w", "d_w"),
            ("n_ws_heads", "n_ws_heads"),
            ("m_slots", "m_slots"),
            ("bookend_window", "bookend_window"),
            ("ws_block_size", "ws_block_size"),
            ("chunk_size", "chunk_size"),
        ):
            val = getattr(args, key_arg, None)
            if val is not None:
                ov[key_cfg] = int(val)

        model_cfg = build_v24_config(
            preset_name=args.preset,
            vocab_size=vocab_size,
            pad_token_id=pad_id,
            max_seq_len=max(int(args.max_seq_len), int(args.seq_len)),
            dropout=float(args.dropout),
            emb_dropout=args.emb_dropout,
            attn_dropout=args.attn_dropout,
            z_loss_weight=float(args.z_loss_weight),
            num_steps=int(args.T_mean),
            k_train=int(args.k_train),
            k_eval=int(args.k_eval),
            t_train_min=int(args.T_train_min),
            t_train_max=int(args.T_train_max),
            depth_sigma=float(args.depth_sigma),
            gradient_checkpointing=not bool(args.no_grad_ckpt),
            overrides=ov,
        )
        raw_model = HyperDeltaV24(model_cfg).to(device)
    p_stats = count_params(raw_model)
    params_m = float(p_stats["total_params"]) / 1e6
    non_embed_m = float(p_stats["non_embed_params"]) / 1e6

    mtp_adapter: Optional[_MTP2Adapter] = (
        _MTP2Adapter(model_cfg.d_model, norm_eps=model_cfg.norm_eps).to(device)
        if float(args.mtp_weight) > 0.0
        else None
    )
    if mtp_adapter is not None and world_size > 1 and dist.is_initialized():
        for p_m in mtp_adapter.parameters():
            dist.broadcast(p_m.data, src=0)

    optimizer, opt_summary = build_v2_optimizer(
        raw_model,
        optimizer_name=args.optimizer,
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
        weight_decay=args.weight_decay,
        muon_wd=args.muon_wd,
        embed_wd=float(args.embed_wd),
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        adamuon_beta2=args.adamuon_beta2,
        split_muon_qkv=bool(args.split_muon_qkv),
        extra_modules=[mtp_adapter] if mtp_adapter is not None else None,
    )
    ema = ModelEMA(raw_model, decay=float(args.ema)) if args.ema > 0.0 else None
    swa = ModelSWA(raw_model) if args.swa_tail_frac > 0.0 else None
    swa_start_step = int(math.floor((1.0 - float(args.swa_tail_frac)) * total_steps)) if swa is not None else total_steps + 1
    swa_every = max(1, min(int(args.swa_every_steps), max(1, (total_steps - swa_start_step) // 5)))

    opt_label_map = {
        "adamuon_adamw": "AdaMuon + AdamW",
        "muon_adamw": "Muon + AdamW",
        "adamw": "AdamW",
    }
    opt_label = opt_label_map[args.optimizer]
    dh_val = model_cfg.d_model // model_cfg.n_heads
    if is_v25:
        ex_m = model_cfg.extra or {}
        model_display_name = (
            f"HyperDelta-RT v2.5 ({params_m:.1f}M, d={model_cfg.d_model}, H={model_cfg.n_heads}, dh={dh_val}, "
            f"L={ex_m.get('n_prelude_layers')}+{ex_m.get('n_core_layers')}+{ex_m.get('n_coda_layers')}, "
            f"pos={ex_m.get('pos_encoding', 'alibi')}, W={ex_m.get('bookend_window')}, K={args.k_train})"
        )
    else:
        model_display_name = (
            f"HyperDelta-RT v2.4 ({params_m:.1f}M, d={model_cfg.d_model}, H={model_cfg.n_heads}, dh={dh_val}, "
            f"W={model_cfg.extra.get('bookend_window')}, K={args.k_train})"
        )

    # Optional resume
    step = 0
    epoch_idx = 0
    resume_local_s = 0
    best_dev_word_ppl = float("inf")
    best_dev_tok_ppl = float("inf")
    best_T = int(eval_Ts[-1] if eval_Ts else args.T_mean)
    best_ema_word_ppl = float("inf")
    best_ema_T = best_T
    saved_milestones: set[str] = set()

    if args.resume:
        ckpt = torch.load(str(Path(args.resume).expanduser()), map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ema is not None and "ema_state_dict" in ckpt:
            ema.shadow = {k: v.float().to(device) for k, v in ckpt["ema_state_dict"].items() if torch.is_floating_point(v)}
            if "ema_meta" in ckpt:
                ema.num_updates = int(ckpt["ema_meta"].get("num_updates", 0))
        if swa is not None and "swa_state_dict" in ckpt:
            swa.avg = {k: v.float().to(device) for k, v in ckpt["swa_state_dict"].items() if torch.is_floating_point(v)}
            if "swa_meta" in ckpt:
                swa.num_averaged = int(ckpt["swa_meta"].get("num_averaged", 0))
        if mtp_adapter is not None and "mtp_adapter_state_dict" in ckpt:
            mtp_adapter.load_state_dict(ckpt["mtp_adapter_state_dict"], strict=True)
        meta_r = ckpt.get("meta", {})
        step = int(meta_r.get("step", 0))
        epoch_idx = int(meta_r.get("epoch_idx", 0))
        resume_local_s = int(meta_r.get("local_s", -1)) + 1
        if "budget_tracker_state" in meta_r:
            tracker.load_state_dict(meta_r["budget_tracker_state"])
        best_dev_word_ppl = float(meta_r.get("best_dev_word_ppl", float("inf")))
        best_dev_tok_ppl = float(meta_r.get("best_dev_ppl", float("inf")))
        best_T = int(meta_r.get("best_T", best_T))
        best_ema_word_ppl = float(meta_r.get("best_ema_word_ppl", float("inf")))
        best_ema_T = int(meta_r.get("best_ema_T", best_T))
        saved_milestones = set(meta_r.get("saved_milestones", []))

    # Optional closed-system Self-Distillation (placed AFTER --resume so online EMA teacher syncs resumed shadow!)
    sd_teacher: Optional[nn.Module] = None
    sd_teacher_is_ema = False
    sd_teacher_info: Optional[Dict[str, Any]] = None
    if args.self_distill_teacher and float(args.self_distill_weight) > 0.0:
        if str(args.self_distill_teacher).strip().lower() == "ema":
            if ema is None:
                raise ValueError("--self-distill-teacher ema requires --ema > 0")
            sd_teacher_is_ema = True
            t_dtype = torch.bfloat16 if use_bf16 else torch.float32
            sd_teacher = (HyperDeltaV25(model_cfg) if is_v25 else HyperDeltaV24(model_cfg)).to(device=device, dtype=t_dtype).eval()
            for p_t in sd_teacher.parameters():
                p_t.requires_grad_(False)
            ema.copy_to(sd_teacher)
            sd_teacher_info = {
                "mode": "online_ema",
                "teacher_model_type": f"hyperdelta_{arch_version.replace('.', '')}",
                "teacher_words_exposed": 0,
                "start_frac": float(args.self_distill_start_frac),
                "anneal_start": float(args.self_distill_anneal_start),
                "ema_sync_steps": int(args.self_distill_ema_sync),
                "temperature": float(args.self_distill_temp),
                "topk": int(args.self_distill_topk),
                "weight": float(args.self_distill_weight),
                "teacher_dtype": str(t_dtype),
            }
        else:
            t_dir = Path(args.self_distill_teacher).expanduser().resolve()
            sd_teacher, sd_teacher_info = _load_frozen_self_distill_teacher(
                t_dir,
                expected_vocab_size=vocab_size,
                device=device,
                use_bf16=use_bf16,
            )
            t_words = int(args.self_distill_teacher_words)
            if t_words <= 0:
                t_sum_path = t_dir.parent / "train_summary.json"
                if t_sum_path.is_file():
                    try:
                        t_sum = json.loads(t_sum_path.read_text(encoding="utf-8"))
                        t_words = int(t_sum.get("total_system_words_exposed", t_sum.get("words_exposed", 0)))
                    except Exception:
                        t_words = 0
            if t_words + int(args.max_words) > 100_000_000:
                raise ValueError(
                    f"BabyLM 2026 §4.1/§4.2 split-budget violation: frozen teacher_words_exposed ({t_words:,}) + "
                    f"student --max-words ({int(args.max_words):,}) = {t_words + int(args.max_words):,} > 100,000,000! "
                    f"Use --self-distill-teacher ema for 100% legal single-run <=100M self-distillation, "
                    f"or split budget so teacher_words + max_words <= 100,000,000."
                )
            sd_teacher_info["mode"] = "frozen_hf"
            sd_teacher_info["teacher_words_exposed"] = int(t_words)
            sd_teacher_info["anneal_start"] = float(args.self_distill_anneal_start)
            sd_teacher_info["temperature"] = float(args.self_distill_temp)
            sd_teacher_info["topk"] = int(args.self_distill_topk)
            sd_teacher_info["weight"] = float(args.self_distill_weight)
    elif float(args.self_distill_weight) > 0.0 and not args.self_distill_teacher:
        raise ValueError("--self-distill-weight > 0 requires --self-distill-teacher ema|<hf_dir>")
    teacher_words_exposed = int(sd_teacher_info.get("teacher_words_exposed", 0)) if sd_teacher_info is not None else 0

    if world_size > 1:
        need_unused = bool(raw_model.has_branch_gen and int(args.k_train) == 1)
        ddp_kwargs: Dict[str, Any] = {"find_unused_parameters": need_unused}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        train_model: nn.Module = DDP(raw_model, **ddp_kwargs)
    else:
        train_model = raw_model

    dev_set_periodic = cache.build_dev_eval_chunks(args.seq_len, args.eval_chunks, proportional_by_domain=True)
    dev_set_final = cache.build_dev_eval_chunks(args.seq_len, args.final_eval_chunks, proportional_by_domain=True)

    if is_main:
        run_cfg_dump = {
            "run_name": run_name,
            "model_name": model_display_name,
            "arch_version": arch_version,
            "params": p_stats,
            "optimizer": opt_label,
            "optimizer_summary": opt_summary,
            "model_config": asdict(model_cfg),
            "args": vars(args),
            "data_manifest": data_manifest,
            "curriculum_source": "experiments/babylm_v2/data/curriculum_dataset.py",
            "global_tokens_per_step": global_tokens_per_step,
            "total_steps_budget": total_steps,
            "est_final_words_budget": est_final_words,
            "warmup_steps": warmup_steps,
            "hard_max_epochs": hard_max_epochs,
            "swa_start_step": swa_start_step,
            "world_size": world_size,
            "device": str(device),
            "bf16": use_bf16,
            "triton_scan_env": os.environ.get("LRT_TRITON_SCAN", "0"),
            "gutenberg_episode_lines": int(args.gutenberg_episode_lines),
            "self_distill": sd_teacher_info,
            "teacher_words_exposed": int(teacher_words_exposed),
            "max_total_system_words": int(teacher_words_exposed + int(args.max_words)),
        }
        (out_dir / "run_config.json").write_text(json.dumps(run_cfg_dump, indent=2), encoding="utf-8")
        print(
            f"[init] {model_display_name} | total={params_m:.2f}M non_embed={non_embed_m:.2f}M | "
            f"opt={opt_label} (emb_wd={args.embed_wd}) sched={args.lr_schedule}({args.wsd_decay_shape}->min={args.min_lr_ratio}) | "
            f"drop={args.dropout} emb_drop={model_cfg.extra['emb_dropout']} attn_drop={model_cfg.extra['attn_dropout']} z={args.z_loss_weight} | "
            f"V={vocab_size} seq={args.seq_len}(+1) gtok/step={global_tokens_per_step:,} | "
            f"steps={total_steps:,} max_words={args.max_words:,} hard_ep<={hard_max_epochs} | curr={args.curriculum_mode}",
            flush=True,
        )

    def _append_progress(row: Dict[str, Any]) -> None:
        if not is_main:
            return
        with progress_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def _maybe_save_milestones(cur_words: int, cur_step: int, cur_epoch: float, cur_toks: int) -> None:
        if (not args.save_milestones) or (not is_main):
            return
        ms_dir = out_dir / "milestones"
        for label, threshold in OFFICIAL_MILESTONES_WORDS:
            if label in saved_milestones:
                continue
            if cur_words >= threshold:
                save_checkpoint(
                    ms_dir / f"chck_{label}.pt",
                    {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                    model_cfg,
                    meta={
                        "milestone": label,
                        "step": cur_step,
                        "epoch": cur_epoch,
                        "tokens_seen": cur_toks,
                        "words_exposed": cur_words,
                        "best_dev_word_ppl": best_dev_word_ppl,
                        "best_T": best_T,
                    },
                    ema_state_dict=ema.cpu_state_dict(raw_model) if ema is not None else None,
                )
                saved_milestones.add(label)

    # 3. Main Epoch-Packed Training Loop with Exact `WordBudgetTracker` Guard
    t_train_start = time.time()
    t_window_start = t_train_start
    toks_window = 0
    latest_loss = latest_ce = latest_z = float("nan")
    latest_kd = 0.0

    train_model.train()
    stop_training = False

    while (step < total_steps) and (not stop_training) and (epoch_idx < hard_max_epochs):
        plan = planner.build_epoch_plan(
            epoch_idx,
            world_size=world_size,
            rank=rank,
            micro_bs=int(args.micro_bs),
            grad_accum=int(args.grad_accum),
        )
        n_epoch_steps = plan.num_steps
        start_s = resume_local_s if resume_local_s < n_epoch_steps else 0
        resume_local_s = 0

        for local_s in range(start_s, n_epoch_steps):
            if step >= total_steps:
                stop_training = True
                break

            step_ft = plan.step_global_file_tokens[local_s]
            if not tracker.can_take_step(plan.step_global_blocks, step_ft):
                if is_main:
                    cur_snap = tracker.snapshot()
                    print(
                        f"[cap] Hard BabyLM word/file-epoch cap reached BEFORE step {step + 1}: "
                        f"words={cur_snap.words_exposed:,}/{args.max_words:,}, max_file_ep={max(cur_snap.per_file_epochs.values()):.4f}. Stopping cleanly!",
                        flush=True,
                    )
                stop_training = True
                break

            mult = lr_multiplier(
                step=step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                schedule=args.lr_schedule,
                min_lr_ratio=args.min_lr_ratio,
                wsd_decay_frac=args.wsd_decay_frac,
                wsd_decay_shape=args.wsd_decay_shape,
            )
            cur_lr_muon = 0.0
            cur_lr_adam = 0.0
            for g in optimizer.param_groups:
                g["lr"] = float(g["base_lr"]) * mult
                if g.get("kind") == "muon":
                    cur_lr_muon = float(g["lr"])
                else:
                    cur_lr_adam = float(g["lr"])

            optimizer.zero_grad(set_to_none=True)
            loss_accum = ce_accum = z_accum = kd_accum = 0.0

            for m_idx in range(args.grad_accum):
                batch_np = plan.fetch_microbatch(cache, local_s, m_idx)
                batch_t = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
                x = batch_t[:, :-1]
                y = batch_t[:, 1:]

                T_micro = sample_synced_depth(
                    step_idx=step,
                    micro_idx=m_idx,
                    seed=args.seed,
                    t_mean=args.T_mean,
                    t_min=args.T_train_min,
                    t_max=args.T_train_max,
                    depth_sigma=args.depth_sigma,
                )

                cur_mtp_w = 0.0
                if mtp_adapter is not None and float(args.mtp_weight) > 0.0:
                    prog_m = float(step) / float(max(1, total_steps))
                    decay_start_m = (
                        float(args.mtp_anneal_start)
                        if args.mtp_anneal_start is not None
                        else max(0.0, 1.0 - float(args.mtp_decay_frac))
                    )
                    if prog_m < decay_start_m:
                        cur_mtp_w = float(args.mtp_weight)
                    else:
                        frac_rem = max(0.0, 1.0 - (prog_m - decay_start_m) / max(1e-8, 1.0 - decay_start_m))
                        cur_mtp_w = float(args.mtp_weight) * frac_rem

                cur_kd_w = 0.0
                if sd_teacher is not None and float(args.self_distill_weight) > 0.0:
                    prog_k = float(step) / float(max(1, total_steps))
                    kd_begin = float(args.self_distill_start_frac) if sd_teacher_is_ema else 0.0
                    kd_start = max(kd_begin, float(args.self_distill_anneal_start))
                    if prog_k < kd_begin:
                        cur_kd_w = 0.0
                    elif prog_k < kd_start:
                        cur_kd_w = float(args.self_distill_weight)
                    else:
                        kd_rem = max(0.0, 1.0 - (prog_k - kd_start) / max(1e-8, 1.0 - kd_start))
                        cur_kd_w = float(args.self_distill_weight) * kd_rem

                t_logits_kd: Optional[torch.Tensor] = None
                if cur_kd_w > 0.0 and sd_teacher is not None:
                    with torch.no_grad():
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            if sd_teacher_is_ema:
                                t_T = int(args.self_distill_teacher_T) if args.self_distill_teacher_T is not None else int(args.T_train_max)
                                t_K = int(args.self_distill_teacher_K) if args.self_distill_teacher_K is not None else int(args.k_eval)
                                t_logits_kd = sd_teacher(x, num_steps=t_T, num_worlds=t_K).logits.detach()
                            else:
                                t_kw: Dict[str, Any] = {}
                                if args.self_distill_teacher_T is not None:
                                    t_kw["num_steps"] = int(args.self_distill_teacher_T)
                                if args.self_distill_teacher_K is not None:
                                    t_kw["num_worlds"] = int(args.self_distill_teacher_K)
                                t_logits_kd = sd_teacher(input_ids=x, **t_kw).logits.detach()

                sync_ctx = (
                    train_model.no_sync()
                    if (world_size > 1 and isinstance(train_model, DDP) and m_idx < args.grad_accum - 1)
                    else torch.enable_grad()
                )
                with sync_ctx:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out = train_model(
                            x,
                            num_steps=T_micro,
                            num_worlds=int(args.k_train),
                            return_hidden=(cur_mtp_w > 0.0),
                        )
                        ce_loss = F.cross_entropy(
                            out.logits.reshape(-1, out.logits.size(-1)).float(),
                            y.reshape(-1),
                        )
                        tot_loss = ce_loss + out.aux_loss if out.aux_loss is not None else ce_loss
                        if cur_kd_w > 0.0 and t_logits_kd is not None:
                            kd_loss = _compute_self_distill_kl(
                                out.logits,
                                t_logits_kd,
                                temperature=float(args.self_distill_temp),
                                topk=int(args.self_distill_topk),
                            )
                            tot_loss = tot_loss + float(cur_kd_w) * kd_loss
                            kd_accum += float(kd_loss.detach().item()) / float(args.grad_accum)
                            del t_logits_kd
                        if cur_mtp_w > 0.0 and mtp_adapter is not None and ("hidden" in out.metrics) and y.size(1) > 1:
                            # `out.metrics["hidden"]` is ALREADY post-`final_norm` — no 2nd `final_norm`!
                            h_mtp = mtp_adapter(out.metrics["hidden"][:, :-1])
                            lm_w_det = raw_model.lm_head.weight.detach()
                            logits_mtp = raw_model._apply_softcap(F.linear(h_mtp, lm_w_det))
                            mtp_loss = F.cross_entropy(
                                logits_mtp.reshape(-1, logits_mtp.size(-1)).float(),
                                y[:, 1:].reshape(-1),
                            )
                            tot_loss = tot_loss + float(cur_mtp_w) * mtp_loss
                        loss_scaled = tot_loss / float(args.grad_accum)
                    loss_scaled.backward()

                ce_accum += float(ce_loss.detach().item()) / float(args.grad_accum)
                loss_accum += float(tot_loss.detach().item()) / float(args.grad_accum)
                z_accum += float(out.metrics.get("z_loss", 0.0)) / float(args.grad_accum)

            if mtp_adapter is not None and world_size > 1 and dist.is_initialized():
                for p_m in mtp_adapter.parameters():
                    if p_m.grad is not None:
                        dist.all_reduce(p_m.grad, op=dist.ReduceOp.SUM)
                        p_m.grad.div_(float(world_size))

            if args.grad_clip > 0.0:
                clip_params = list(raw_model.parameters()) + (list(mtp_adapter.parameters()) if mtp_adapter is not None else [])
                torch.nn.utils.clip_grad_norm_(clip_params, float(args.grad_clip))
            optimizer.step()
            if ema is not None:
                ema.update(raw_model, lr_mult=(mult if args.lr_gated_ema else None))
                if sd_teacher_is_ema and sd_teacher is not None:
                    sync_every = max(1, int(args.self_distill_ema_sync))
                    if ((step + 1) % sync_every == 0) or (step == 0):
                        ema.copy_to(sd_teacher)

            step += 1
            if swa is not None and step >= swa_start_step and ((step - swa_start_step) % swa_every == 0 or step == total_steps):
                swa.update(raw_model)

            snap = tracker.record_step(plan.step_global_blocks, step_ft)
            assert snap.legal_cap_ok and snap.words_exposed <= int(args.max_words)

            toks_window += global_tokens_per_step
            latest_loss, latest_ce, latest_z, latest_kd = loss_accum, ce_accum, z_accum, kd_accum

            _maybe_save_milestones(snap.words_exposed, step, snap.epoch, snap.tokens_seen)

            # Periodic BabyLM-dev multi-T evaluation (raw + EMA if enabled; finer cadence after late_eval_start_frac)
            did_eval = False
            eval_res: Optional[Dict[str, Any]] = None
            eff_eval_every = int(args.eval_every_steps)
            if int(args.late_eval_every) > 0 and (float(step) / float(max(1, total_steps))) >= float(args.late_eval_start_frac):
                eff_eval_every = int(args.late_eval_every)
            if (eff_eval_every > 0) and (step % eff_eval_every == 0):
                eval_res = evaluate_dev_multi_T(
                    raw_model=raw_model,
                    dev_set=dev_set_periodic,
                    eval_Ts=eval_Ts,
                    eval_k=args.k_eval,
                    eval_bs=args.eval_bs,
                    device=device,
                    use_bf16=use_bf16,
                    rank=rank,
                    world_size=world_size,
                )
                did_eval = True
                if eval_res["best_dev_word_ppl"] < best_dev_word_ppl:
                    best_dev_word_ppl = eval_res["best_dev_word_ppl"]
                    best_dev_tok_ppl = eval_res["best_dev_ppl"]
                    best_T = eval_res["best_T"]
                    if is_main:
                        save_checkpoint(
                            out_dir / "best.pt",
                            {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                            model_cfg,
                            meta={
                                "step": step,
                                "epoch_idx": epoch_idx,
                                "epoch": snap.epoch,
                                "tokens_seen": snap.tokens_seen,
                                "words_exposed": snap.words_exposed,
                                **eval_res,
                                "saved_milestones": sorted(saved_milestones),
                            },
                            ema_state_dict=ema.cpu_state_dict(raw_model) if ema is not None else None,
                        )

                if ema is not None:
                    orig_sd = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
                    ema.copy_to(raw_model)
                    eval_ema = evaluate_dev_multi_T(
                        raw_model=raw_model,
                        dev_set=dev_set_periodic,
                        eval_Ts=eval_Ts,
                        eval_k=args.k_eval,
                        eval_bs=args.eval_bs,
                        device=device,
                        use_bf16=use_bf16,
                        rank=rank,
                        world_size=world_size,
                    )
                    raw_model.load_state_dict(orig_sd, strict=True)
                    if eval_ema["best_dev_word_ppl"] < best_ema_word_ppl:
                        best_ema_word_ppl = eval_ema["best_dev_word_ppl"]
                        best_ema_T = eval_ema["best_T"]
                        if is_main:
                            save_checkpoint(
                                out_dir / "best_ema.pt",
                                ema.cpu_state_dict(raw_model),
                                model_cfg,
                                meta={
                                    "step": step,
                                    "epoch_idx": epoch_idx,
                                    "epoch": snap.epoch,
                                    "tokens_seen": snap.tokens_seen,
                                    "words_exposed": snap.words_exposed,
                                    "is_ema": True,
                                    **eval_ema,
                                },
                            )
                    if eval_ema["best_dev_word_ppl"] < eval_res["best_dev_word_ppl"]:
                        eval_res = eval_ema

            if (step % args.log_every == 0) or did_eval or step == 1 or step == total_steps:
                now = time.time()
                dt_win = max(1e-6, now - t_window_start)
                tok_s = float(toks_window) / dt_win
                rem_steps = max(0, total_steps - step)
                sec_per_step = (now - t_train_start) / float(max(1, step))
                eta_sec = rem_steps * sec_per_step

                if is_main:
                    dev_str = ""
                    if did_eval and eval_res is not None:
                        dev_str = (
                            " | dev_wPPL="
                            + ",".join(f"T{k}:{v:.2f}" for k, v in eval_res["dev_word_ppl_by_T"].items())
                            + f" (bpb={eval_res['best_dev_bpb']:.3f}@T{eval_res['best_T']})"
                        )
                    kd_str = f" kd {latest_kd:.4f}" if sd_teacher is not None else ""
                    print(
                        f"step {step:5d}/{total_steps} | ep {snap.epoch:5.2f} | "
                        f"words {snap.words_exposed/1e6:6.2f}M/{args.max_words/1e6:.0f}M | "
                        f"ce {latest_ce:.4f} z {latest_z:.2f}{kd_str} | {tok_s/1e3:5.1f}k tok/s | "
                        f"lr_m={cur_lr_muon:.2e} lr_a={cur_lr_adam:.2e} | eta={eta_sec/60:.1f}m{dev_str}",
                        flush=True,
                    )
                    _append_progress(
                        _format_progress_row(
                            status="training",
                            run_name=run_name,
                            model_name=model_display_name,
                            params_m=params_m,
                            non_embed_m=non_embed_m,
                            optimizer_label=opt_label,
                            vocab_size=vocab_size,
                            step=step,
                            max_steps=total_steps,
                            epoch=snap.epoch,
                            max_epochs=max_epochs_budget,
                            tokens_seen=snap.tokens_seen,
                            words_exposed=snap.words_exposed,
                            max_words=args.max_words,
                            legal_cap_ok=snap.legal_cap_ok,
                            train_loss=latest_loss,
                            ce_loss=latest_ce,
                            z_loss=latest_z,
                            lr_muon=cur_lr_muon,
                            lr_adam=cur_lr_adam,
                            tok_per_sec=tok_s,
                            eta_sec=eta_sec,
                            eval_res=eval_res if did_eval else None,
                            best_dev_ppl=best_dev_tok_ppl if math.isfinite(best_dev_tok_ppl) else None,
                            best_dev_word_ppl=min(best_dev_word_ppl, best_ema_word_ppl)
                            if math.isfinite(min(best_dev_word_ppl, best_ema_word_ppl))
                            else None,
                            best_T=best_ema_T if best_ema_word_ppl < best_dev_word_ppl else best_T,
                        )
                    )
                t_window_start = now
                toks_window = 0

            if (args.save_every_steps > 0) and (step % args.save_every_steps == 0) and is_main:
                save_checkpoint(
                    out_dir / "latest.pt",
                    {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                    model_cfg,
                    meta={
                        "step": step,
                        "epoch_idx": epoch_idx,
                        "local_s": local_s,
                        "epoch": snap.epoch,
                        "tokens_seen": snap.tokens_seen,
                        "words_exposed": snap.words_exposed,
                        "budget_tracker_state": tracker.state_dict(),
                        "best_dev_ppl": best_dev_tok_ppl,
                        "best_dev_word_ppl": best_dev_word_ppl,
                        "best_T": best_T,
                        "best_ema_word_ppl": best_ema_word_ppl,
                        "best_ema_T": best_ema_T,
                        "saved_milestones": sorted(saved_milestones),
                    },
                    optimizer=optimizer,
                    ema_state_dict=ema.cpu_state_dict(raw_model) if ema is not None else None,
                    ema_meta={"decay": ema.decay, "num_updates": ema.num_updates} if ema is not None else None,
                    swa_state_dict=swa.cpu_state_dict(raw_model) if (swa is not None and swa.num_averaged > 0) else None,
                    swa_num=swa.num_averaged if swa is not None else 0,
                    mtp_state_dict={k: v.detach().cpu() for k, v in mtp_adapter.state_dict().items()} if mtp_adapter is not None else None,
                )

        epoch_idx += 1

    # 4. Final Multi-Depth BabyLM-dev Evaluation (Final Raw vs Final EMA vs Final SWA vs Best EMA vs Best Raw)
    final_snap = tracker.snapshot()
    per_file_exposure = {k: round(float(v), 5) for k, v in final_snap.per_file_epochs.items()}
    orig_final_sd = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}

    candidates: Dict[str, Tuple[Dict[str, Any], Optional[Path]]] = {}

    eval_final_raw = evaluate_dev_multi_T(
        raw_model=raw_model,
        dev_set=dev_set_final,
        eval_Ts=eval_Ts,
        eval_k=args.k_eval,
        eval_bs=args.eval_bs,
        device=device,
        use_bf16=use_bf16,
        rank=rank,
        world_size=world_size,
    )
    candidates["final_raw"] = (eval_final_raw, out_dir / "final.pt")

    eval_final_ema: Optional[Dict[str, Any]] = None
    if ema is not None:
        ema.copy_to(raw_model)
        eval_final_ema = evaluate_dev_multi_T(
            raw_model=raw_model,
            dev_set=dev_set_final,
            eval_Ts=eval_Ts,
            eval_k=args.k_eval,
            eval_bs=args.eval_bs,
            device=device,
            use_bf16=use_bf16,
            rank=rank,
            world_size=world_size,
        )
        candidates["final_ema"] = (eval_final_ema, out_dir / "final_ema.pt")
        raw_model.load_state_dict(orig_final_sd, strict=True)

    eval_final_swa: Optional[Dict[str, Any]] = None
    if swa is not None and swa.num_averaged > 0:
        swa.copy_to(raw_model)
        eval_final_swa = evaluate_dev_multi_T(
            raw_model=raw_model,
            dev_set=dev_set_final,
            eval_Ts=eval_Ts,
            eval_k=args.k_eval,
            eval_bs=args.eval_bs,
            device=device,
            use_bf16=use_bf16,
            rank=rank,
            world_size=world_size,
        )
        candidates["final_swa"] = (eval_final_swa, out_dir / "final_swa.pt")
        raw_model.load_state_dict(orig_final_sd, strict=True)

    if is_main:
        base_meta = {
            "step": step,
            "epoch_idx": epoch_idx,
            "epoch": final_snap.epoch,
            "hard_max_epochs": hard_max_epochs,
            "tokens_seen": final_snap.tokens_seen,
            "words_exposed": final_snap.words_exposed,
            "teacher_words_exposed": int(teacher_words_exposed),
            "total_system_words_exposed": int(final_snap.words_exposed + teacher_words_exposed),
            "max_words": int(args.max_words),
            "legal_cap_ok": bool(final_snap.legal_cap_ok and (final_snap.words_exposed + teacher_words_exposed <= 100_000_000)),
            "gutenberg_episode_lines": int(args.gutenberg_episode_lines),
            "self_distill": sd_teacher_info,
            "per_file_exposure": per_file_exposure,
            "saved_milestones": sorted(saved_milestones),
        }
        save_checkpoint(
            out_dir / "final.pt",
            {k: v.detach().cpu() for k, v in orig_final_sd.items()},
            model_cfg,
            meta={**base_meta, **eval_final_raw},
            optimizer=optimizer,
            ema_state_dict=ema.cpu_state_dict(raw_model) if ema is not None else None,
            ema_meta={"decay": ema.decay, "num_updates": ema.num_updates} if ema is not None else None,
            swa_state_dict=swa.cpu_state_dict(raw_model) if (swa is not None and swa.num_averaged > 0) else None,
            swa_num=swa.num_averaged if swa is not None else 0,
        )
        if ema is not None and eval_final_ema is not None:
            save_checkpoint(
                out_dir / "final_ema.pt",
                ema.cpu_state_dict(raw_model),
                model_cfg,
                meta={**base_meta, "is_ema": True, **eval_final_ema},
            )
        if swa is not None and swa.num_averaged > 0 and eval_final_swa is not None:
            save_checkpoint(
                out_dir / "final_swa.pt",
                swa.cpu_state_dict(raw_model),
                model_cfg,
                meta={**base_meta, "is_swa": True, "swa_num_averaged": swa.num_averaged, **eval_final_swa},
            )

        for cname, cpath in (("best_raw", out_dir / "best.pt"), ("best_ema", out_dir / "best_ema.pt")):
            if cpath.exists():
                pl = torch.load(str(cpath), map_location="cpu", weights_only=False)
                raw_model.load_state_dict(pl["model_state_dict"], strict=True)
                ev_c = evaluate_dev_multi_T(
                    raw_model=raw_model,
                    dev_set=dev_set_final,
                    eval_Ts=eval_Ts,
                    eval_k=args.k_eval,
                    eval_bs=args.eval_bs,
                    device=device,
                    use_bf16=use_bf16,
                    rank=0,
                    world_size=1,
                )
                candidates[cname] = (ev_c, cpath)
        raw_model.load_state_dict(orig_final_sd, strict=True)

        best_cand_name = min(candidates.keys(), key=lambda k: float(candidates[k][0]["best_dev_word_ppl"]))
        best_cand_eval, best_cand_path = candidates[best_cand_name]

        elapsed_total = max(1e-6, time.time() - t_train_start)
        _append_progress(
            _format_progress_row(
                status="complete",
                run_name=run_name,
                model_name=model_display_name,
                params_m=params_m,
                non_embed_m=non_embed_m,
                optimizer_label=opt_label,
                vocab_size=vocab_size,
                step=step,
                max_steps=step,
                epoch=final_snap.epoch,
                max_epochs=max_epochs_budget,
                tokens_seen=final_snap.tokens_seen,
                words_exposed=final_snap.words_exposed,
                max_words=args.max_words,
                legal_cap_ok=final_snap.legal_cap_ok,
                train_loss=latest_loss if math.isfinite(latest_loss) else 0.0,
                ce_loss=latest_ce if math.isfinite(latest_ce) else 0.0,
                z_loss=latest_z if math.isfinite(latest_z) else 0.0,
                lr_muon=0.0,
                lr_adam=0.0,
                tok_per_sec=float(final_snap.tokens_seen) / elapsed_total,
                eta_sec=0.0,
                eval_res=best_cand_eval,
                best_dev_ppl=best_cand_eval["best_dev_ppl"],
                best_dev_word_ppl=best_cand_eval["best_dev_word_ppl"],
                best_T=best_cand_eval["best_T"],
            )
        )

        run_cfg_path = out_dir / "run_config.json"
        if run_cfg_path.exists():
            rc = json.loads(run_cfg_path.read_text(encoding="utf-8"))
            rc["per_file_exposure"] = per_file_exposure
            run_cfg_path.write_text(json.dumps(rc, indent=2), encoding="utf-8")

        summary_out: Dict[str, Any] = {
            "status": "complete",
            "run_name": run_name,
            "model_name": model_display_name,
            "arch_version": arch_version,
            "params_m": round(params_m, 3),
            "non_embed_m": round(non_embed_m, 3),
            "optimizer": opt_label,
            "step": step,
            "epoch": round(final_snap.epoch, 4),
            "hard_max_epochs": hard_max_epochs,
            "tokens_seen": final_snap.tokens_seen,
            "words_exposed": final_snap.words_exposed,
            "teacher_words_exposed": int(teacher_words_exposed),
            "total_system_words_exposed": int(final_snap.words_exposed + teacher_words_exposed),
            "max_words": int(args.max_words),
            "legal_cap_ok": bool(final_snap.legal_cap_ok and (final_snap.words_exposed + teacher_words_exposed <= 100_000_000)),
            "gutenberg_episode_lines": int(args.gutenberg_episode_lines),
            "self_distill": sd_teacher_info,
            "per_file_exposure": per_file_exposure,
            "elapsed_sec": round(elapsed_total, 2),
            "avg_tok_per_sec": round(float(final_snap.tokens_seen) / elapsed_total, 1),
            "selected_candidate": best_cand_name,
            "selected_ckpt": str(best_cand_path),
            "dev_ppl_by_T": best_cand_eval["dev_ppl_by_T"],
            "dev_word_ppl_by_T": best_cand_eval["dev_word_ppl_by_T"],
            "dev_bpb_by_T": best_cand_eval["dev_bpb_by_T"],
            "best_dev_ppl": round(float(best_cand_eval["best_dev_ppl"]), 4),
            "best_dev_word_ppl": round(float(best_cand_eval["best_dev_word_ppl"]), 4),
            "best_dev_bpb": round(float(best_cand_eval["best_dev_bpb"]), 5),
            "best_T": int(best_cand_eval["best_T"]),
            "candidates_eval": {
                k: {
                    "best_dev_word_ppl": round(float(v[0]["best_dev_word_ppl"]), 4),
                    "best_dev_ppl": round(float(v[0]["best_dev_ppl"]), 4),
                    "best_dev_bpb": round(float(v[0]["best_dev_bpb"]), 5),
                    "best_T": int(v[0]["best_T"]),
                    "ckpt": str(v[1]),
                }
                for k, v in candidates.items()
            },
            "final_ckpt": str(out_dir / "final.pt"),
            "final_ema_ckpt": str(out_dir / "final_ema.pt") if ema is not None else None,
            "final_swa_ckpt": str(out_dir / "final_swa.pt") if (swa is not None and swa.num_averaged > 0) else None,
            "best_ema_ckpt": str(out_dir / "best_ema.pt") if (out_dir / "best_ema.pt").exists() else None,
        }

        if args.export_hf and best_cand_path is not None:
            # Cap default exported T* to in-distribution T <= T_train_max (avoids OOD T extrapolation hurt on ZS;
            # all eval_T depths remain logged & selectable at runtime via LRT_EVAL_T).
            in_dist_Ts = [
                (int(k), float(v))
                for k, v in best_cand_eval["dev_word_ppl_by_T"].items()
                if int(k) <= int(args.T_train_max)
            ]
            export_T = (
                min(in_dist_Ts, key=lambda kv: kv[1])[0]
                if in_dist_Ts
                else min(int(best_cand_eval["best_T"]), int(args.T_train_max))
            )
            hf_dir = export_hf_model_auto_dir(
                ckpt_path=best_cand_path,
                tokenizer_dir=tok_dir_p,
                out_dir=Path(args.export_hf).expanduser().resolve(),
                default_num_steps=int(export_T),
                eval_k=int(args.k_eval),
                use_ema=False,
                export_dropout=args.export_dropout,
                export_emb_dropout=args.export_emb_dropout,
                export_attn_dropout=args.export_attn_dropout,
            )
            summary_out["exported_hf_dir"] = str(hf_dir)
            summary_out["exported_source"] = best_cand_name
            summary_out["exported_eval_T"] = int(export_T)
            print(
                f"[export-hf] Exported standalone HF {arch_version} ({best_cand_name}, T*={export_T} [capped<=T_train_max={args.T_train_max}], K={args.k_eval}) to: {hf_dir}",
                flush=True,
            )

        (out_dir / "train_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
        print(
            f"[done] Training complete in {elapsed_total/60:.2f}m | words={final_snap.words_exposed:,}/{args.max_words:,} (LEGAL={final_snap.legal_cap_ok}) | "
            f"selected={best_cand_name} | dev_wPPL={best_cand_eval['best_dev_word_ppl']:.3f} | bpb={best_cand_eval['best_dev_bpb']:.4f} @ T*={best_cand_eval['best_T']}",
            flush=True,
        )

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
