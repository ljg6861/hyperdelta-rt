"""Exact parameter counting, analytical FLOPs estimation, VRAM/throughput profiling, and task metrics.

Aligned with docs/EVAL_PROTOCOL.md Sections 3 & 4:
- `count_params(model)` returns both `total_params` and `non_embed_params` (deduplicating tied weights).
- `estimate_flops(model, batch_size, seq_len, num_steps)` analytically sums MACs*2 across all
  executed Linear, Conv1d, and MultiHeadAttention SDPA operations (plus optional truncated-BPTT
  training FLOPs) and agrees with PyTorch's CUDA FlopCounterMode within <= 1%.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import IGNORE_INDEX, ModelOutput, MultiHeadAttention


def _head_and_embedding_ptrs(model: nn.Module) -> Tuple[set, bool]:
    """Identify data pointers of token embeddings and output heads (detecting weight tying)."""
    emb_ptrs = set()
    head_ptrs = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            emb_ptrs.add(mod.weight.data_ptr())
        elif isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in ("lm_head", "output_head", "head", "classifier"):
                head_ptrs.add(mod.weight.data_ptr())
                if mod.bias is not None:
                    head_ptrs.add(mod.bias.data_ptr())
    weight_tied = bool(emb_ptrs & head_ptrs)
    return emb_ptrs | head_ptrs, weight_tied


def count_params(model: nn.Module, trainable_only: bool = True) -> Dict[str, Any]:
    """Return exact unique parameter counts including `total_params` and `non_embed_params`.

    Deduplicates tied weights via `data_ptr()` so tied embeddings / LM heads are counted once.
    `non_embed_params` excludes token embeddings and untied LM/classification heads per Protocol 3.1.
    """
    excluded_ptrs, weight_tied = _head_and_embedding_ptrs(model)

    seen_all = set()
    total_all = 0
    seen_train = set()
    total_train = 0
    non_embed_train = 0

    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_all:
            seen_all.add(ptr)
            total_all += p.numel()
        if p.requires_grad and ptr not in seen_train:
            seen_train.add(ptr)
            total_train += p.numel()
            if ptr not in excluded_ptrs:
                non_embed_train += p.numel()

    total_reported = total_train if trainable_only else total_all
    embed_and_head = total_reported - non_embed_train
    return {
        "total_params": int(total_reported),
        "all_params": int(total_all),
        "trainable_params": int(total_train),
        "non_embed_params": int(non_embed_train),
        "embedding_and_head_params": int(embed_and_head),
        "weight_tied": bool(weight_tied),
    }


def param_breakdown(model: nn.Module) -> Dict[str, Any]:
    """Alias for `count_params(model)`."""
    return count_params(model)


def estimate_flops(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    num_steps: Optional[int] = None,
    device: Optional[torch.device] = None,
    include_backward_est: bool = True,
) -> Dict[str, float]:
    """Analytical exact MACs*2 FLOPs estimator via forward execution hooks.

    Counts every executed Linear (`2 * N_elem * in * out`), Conv1d, and
    MultiHeadAttention SDPA (`4 * B * H * L^2 * D_head`) operation during a
    single-sample (`B=1`) pass at `num_steps`, then scales linearly by `batch_size`.
    Works identically on CPU and CUDA and automatically handles arbitrary
    recurrent architectures, adapters, halting heads, and multi-stream blocks.
    """
    was_training = model.training
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    vocab_size = getattr(getattr(model, "config", None), "vocab_size", 64)
    dummy_ids = torch.randint(0, max(2, vocab_size), (1, seq_len), device=device, dtype=torch.long)

    accum = {"linear_flops": 0.0, "attn_sdpa_flops": 0.0, "conv_flops": 0.0, "custom_flops": 0.0}
    handles = []

    def _linear_hook(mod: nn.Linear, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        x = inp[0]
        rows = x.numel() // x.shape[-1]
        accum["linear_flops"] += 2.0 * float(rows) * float(mod.in_features) * float(mod.out_features)

    def _conv1d_hook(mod: nn.Conv1d, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        # out shape: [B, C_out, L_out]
        b, c_out, l_out = out.shape
        k = mod.kernel_size[0]
        c_in_per_group = mod.in_channels // mod.groups
        accum["conv_flops"] += 2.0 * float(b * c_out * l_out * c_in_per_group * k)

    def _mha_hook(mod: MultiHeadAttention, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        x = inp[0]
        bsz, l_seq, _ = x.shape
        # QK^T (2 * B * H * L * L * D_h) + Attn@V (2 * B * H * L * L * D_h)
        accum["attn_sdpa_flops"] += 4.0 * float(bsz) * float(mod.n_heads) * float(l_seq) * float(l_seq) * float(mod.head_dim)

    for m in model.modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook))
        elif isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(_conv1d_hook))
        elif isinstance(m, MultiHeadAttention):
            handles.append(m.register_forward_hook(_mha_hook))

    model.eval()
    steps_exec: Optional[float] = None
    try:
        with torch.no_grad():
            out = model(dummy_ids, num_steps=num_steps, return_latents=False)
            if isinstance(out, ModelOutput):
                if out.steps_used is not None:
                    steps_exec = float(out.steps_used.detach().float().mean().item())
                if out.metrics and "extra_flops_b1" in out.metrics:
                    accum["custom_flops"] += float(out.metrics["extra_flops_b1"])
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    flops_b1 = sum(accum.values())
    fwd_flops = flops_b1 * float(batch_size)
    flops_per_token = flops_b1 / max(1, seq_len)

    # Training FLOPs accounting (accounts for truncated BPTT when exposed by model)
    bptt_steps = getattr(model, "bptt_steps", None)
    effective_T = steps_exec if (steps_exec is not None and steps_exec > 0) else 1.0
    if bptt_steps is not None and bptt_steps > 0 and effective_T > bptt_steps:
        # Forward runs all T steps; backward runs ~2x on differentiated fraction
        bwd_frac = min(1.0, float(bptt_steps) / float(effective_T))
        # Account for prelude/coda (~1 step equivalent) + bptt_steps
        bwd_ratio = min(2.0, 2.0 * min(1.0, (bptt_steps + 1.0) / (effective_T + 1.0)))
        train_mult = 1.0 + bwd_ratio
    else:
        train_mult = 3.0

    res: Dict[str, float] = {
        "forward_flops": fwd_flops,
        "forward_flops_per_example": flops_b1,
        "flops_per_token": flops_per_token,
        "forward_gflops": fwd_flops / 1e9,
        "linear_flops_b1": accum["linear_flops"],
        "attn_sdpa_flops_b1": accum["attn_sdpa_flops"],
        "seq_len": float(seq_len),
        "batch_size": float(batch_size),
    }
    if steps_exec is not None:
        res["steps_used"] = steps_exec
    if include_backward_est:
        res["train_step_flops_est"] = train_mult * fwd_flops
        res["train_flops_per_token_est"] = train_mult * flops_per_token
        res["train_flops_multiplier"] = train_mult
    return res


def measure_flops_pytorch(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    num_steps: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> float:
    """Measure forward FLOPs using PyTorch's native FlopCounterMode (for audit cross-check)."""
    from torch.utils.flop_counter import FlopCounterMode

    was_training = model.training
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    vocab_size = getattr(getattr(model, "config", None), "vocab_size", 64)
    dummy_ids = torch.randint(0, max(2, vocab_size), (1, seq_len), device=device, dtype=torch.long)

    model.eval()
    try:
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                _ = model(dummy_ids, num_steps=num_steps, return_latents=False)
        flops_b1 = float(fc.get_total_flops())
    finally:
        if was_training:
            model.train()
    return flops_b1 * float(batch_size)


def measure_throughput_and_vram(
    model: nn.Module,
    input_ids: torch.Tensor,
    num_steps: Optional[int] = None,
    attention_mask: Optional[torch.Tensor] = None,
    warmup: int = 5,
    iters: int = 20,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    mode: str = "eval",  # "eval" or "train_step"
    labels: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Profile wall-clock latency, token throughput, and peak allocated/reserved VRAM."""
    device = input_ids.device
    is_cuda = device.type == "cuda"
    bsz, seq_len = input_ids.shape
    tokens_per_batch = bsz * seq_len

    was_training = model.training
    if mode == "eval":
        model.eval()
    else:
        model.train()

    def _run_once() -> None:
        if mode == "eval":
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and is_cuda):
                    _ = model(input_ids, num_steps=num_steps, attention_mask=attention_mask)
        else:
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and is_cuda):
                out = model(input_ids, num_steps=num_steps, attention_mask=attention_mask)
                if labels is not None:
                    loss = F.cross_entropy(
                        out.logits.reshape(-1, out.logits.size(-1)),
                        labels.reshape(-1),
                        ignore_index=IGNORE_INDEX,
                    )
                else:
                    loss = out.logits.float().pow(2).mean()
                if out.aux_loss is not None:
                    loss = loss + out.aux_loss
            loss.backward()
            model.zero_grad(set_to_none=True)

    for _ in range(warmup):
        _run_once()

    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        _run_once()
    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    mib = 1024.0 * 1024.0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / mib if is_cuda else 0.0
    peak_res_mb = torch.cuda.max_memory_reserved(device) / mib if is_cuda else 0.0

    if was_training:
        model.train()
    else:
        model.eval()

    sec_per_iter = elapsed_s / max(1, iters)
    ms_per_batch = sec_per_iter * 1000.0
    return {
        "ms_per_batch": ms_per_batch,
        "ms_per_example": ms_per_batch / max(1, bsz),
        "samples_per_sec": bsz / max(sec_per_iter, 1e-9),
        "tokens_per_sec": tokens_per_batch / max(sec_per_iter, 1e-9),
        "peak_vram_mb": peak_alloc_mb,
        "peak_reserved_vram_mb": peak_res_mb,
        "peak_vram_gb": peak_alloc_mb / 1024.0,
    }


def compute_task_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
    bytes_per_token: Optional[float] = None,
) -> Dict[str, float]:
    """Compute cross-entropy loss, token accuracy, sequence exact match, PPL, and BPB."""
    vocab_size = logits.size(-1)
    loss = F.cross_entropy(
        logits.float().reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )
    loss_val = float(loss.item())

    valid = labels != ignore_index  # [B, L]
    preds = logits.argmax(dim=-1)  # [B, L]
    correct = (preds == labels) & valid

    n_valid = int(valid.sum().item())
    token_acc = float(correct.sum().item() / max(1, n_valid))

    has_target = valid.any(dim=-1)  # [B]
    row_correct = (correct | (~valid)).all(dim=-1) & has_target
    n_rows = int(has_target.sum().item())
    exact_match = float(row_correct.sum().item() / max(1, n_rows))

    ppl = math.exp(min(loss_val, 20.0))
    bpt = loss_val / math.log(2.0)

    out: Dict[str, float] = {
        "loss": loss_val,
        "token_acc": token_acc,
        "exact_match": exact_match,
        "acc": exact_match,
        "ppl": ppl,
        "bpt": bpt,
        "n_supervised_tokens": float(n_valid),
        "n_examples": float(n_rows),
    }
    if bytes_per_token is not None and bytes_per_token > 0:
        out["bpb"] = bpt / bytes_per_token
    return out


def compute_latent_diagnostics(latents: Sequence[torch.Tensor]) -> Dict[str, Any]:
    """Mechanistic diagnostics on per-step latent trajectories [h_0, h_1, ..., h_T]."""
    if not latents:
        return {"step_norms": [], "step_deltas": [], "step_cosines": [], "effective_ranks": []}

    step_norms: List[float] = []
    step_deltas: List[float] = []
    step_cosines: List[float] = []
    effective_ranks: List[float] = []

    prev_h: Optional[torch.Tensor] = None
    for h in latents:
        hf = h.detach().float()
        norm = hf.norm(dim=-1).mean().item()
        step_norms.append(float(norm))

        if prev_h is not None:
            diff = (hf - prev_h).norm(dim=-1)
            denom = prev_h.norm(dim=-1).clamp_min(1e-6)
            step_deltas.append(float((diff / denom).mean().item()))
            cos = F.cosine_similarity(hf, prev_h, dim=-1).mean().item()
            step_cosines.append(float(cos))
        prev_h = hf

        mat = hf.reshape(-1, hf.shape[-1])
        if mat.shape[0] > 512:
            mat = mat[:512]
        mat = mat - mat.mean(dim=0, keepdim=True)
        try:
            s = torch.linalg.svdvals(mat)
            s = s[s > 1e-7]
            if s.numel() == 0:
                effective_ranks.append(0.0)
            else:
                p = s / s.sum()
                ent = -(p * torch.log(p + 1e-12)).sum().item()
                effective_ranks.append(float(math.exp(ent)))
        except Exception:
            effective_ranks.append(float("nan"))

    norm_ratio = (
        step_norms[-1] / max(step_norms[0], 1e-8) if len(step_norms) >= 2 else 1.0
    )
    return {
        "step_norms": step_norms,
        "step_deltas": step_deltas,
        "step_cosines": step_cosines,
        "effective_ranks": effective_ranks,
        "final_delta": step_deltas[-1] if step_deltas else 0.0,
        "norm_ratio_last_to_first": float(norm_ratio),
        "max_norm": max(step_norms) if step_norms else 0.0,
        "min_effective_rank": min(effective_ranks) if effective_ranks else 0.0,
    }


def compute_depth_scaling_summary(
    depths: Sequence[int], scores: Sequence[float]
) -> Dict[str, float]:
    """Summarize test-time compute scaling monotonicity across inference depths T_test."""
    if len(depths) < 2 or len(depths) != len(scores):
        return {"spearman_rho": 0.0, "gain_max_over_min": 0.0, "monotone_ratio": 0.0}

    d_arr = np.asarray(depths, dtype=np.float64)
    s_arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(d_arr)
    d_arr = d_arr[order]
    s_arr = s_arr[order]

    def _rankdata(x: np.ndarray) -> np.ndarray:
        temp = x.argsort()
        ranks = np.empty_like(temp, dtype=np.float64)
        ranks[temp] = np.arange(len(x), dtype=np.float64)
        for val in np.unique(x):
            mask = x == val
            if mask.sum() > 1:
                ranks[mask] = ranks[mask].mean()
        return ranks

    rd = _rankdata(d_arr)
    rs = _rankdata(s_arr)
    if np.std(rd) < 1e-12 or np.std(rs) < 1e-12:
        rho = 0.0
    else:
        rho = float(np.corrcoef(rd, rs)[0, 1])

    diffs = np.diff(s_arr)
    monotone_ratio = float(np.mean(diffs >= -1e-6))
    return {
        "spearman_rho": rho,
        "gain_max_over_min": float(s_arr[-1] - s_arr[0]),
        "best_score": float(np.max(s_arr)),
        "best_depth": float(d_arr[int(np.argmax(s_arr))]),
        "monotone_ratio": monotone_ratio,
    }
