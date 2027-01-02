"""Controlled Iso-Parameter Phase 2/3 Trainer for Ai2 StateBench (`HyperDelta-RT v2.6` & Baselines).

Supports 100% fair controlled training across all model families in `baselines.py`:
  - `standard_transformer` (RoPE) & `standard_transformer_nope` (NoPE)
  - `vanilla_gdn` (GDN+, `beta_max=1.0`) & `vanilla_gdn_pm` (GDN±, `beta_max=2.0`)
  - `hyperdelta_v25_control` (`rope_w512` stale-copying baseline)
  - `hyperdelta_v26` (`pure_delta`, `horizon_split`, `delta_veto`, Householder `beta in (0, 2)`,
    Law #7 Lyapunov brake, silent latent thinking depth `T`, Golden-Angle `K`)

Key design invariants:
1. **Zero Cross-Document State Bleed**: Length-bucketed dynamic batching (`LengthBucketBatchSampler`)
   keeps every sequence a clean single StateBench document (right-padded with `labels=-100`,
   `attention_mask=False`), NEVER packing unrelated traces without state resets.
2. **Memory-Efficient Large-Vocab Loss (`V = 100,352` OLMo-3)**: Uses `skip_lm_head=True` +
   `compute_chunked_loss(...)` across `full_lm`, `completion_only`, and `completion_weighted`
   loss modes so `[B, N, 100352]` logits are NEVER materialized during training.
3. **Latent Depth `T` Training Modes (Ablation B)**: `--train-t-mode fixed|sample|deep_supervision`
   (rank-synchronized across DDP workers). `deep_supervision` supervises both the final pass `h_T`
   and a sampled intermediate pass `h_{t_mid}` through `coda_blocks` so the recurrent core learns
   a true Lyapunov-contractive anytime refinement operator.
4. **Strict ID-Val Guard**: Periodic validation runs strictly on ID-val (`max_extra_assignments <= 256`),
   raising `LeakageError` if any OOL example (`n > 256`) is accidentally passed as validation data.
5. **Evaluator-Ready Checkpoints & DDP/Colab Ready**: Saves `best_val.pt` and `last.pt` directly
   loadable by `experiments/statebench/evaluator.py:load_statebench_checkpoint(...)`, supports
   `adamw` and `muon_adamw`/`adamuon_adamw` across all architectures, optional `lr_gated_ema`,
   `--resume-from` (full resume or weights-only fine-tuning), and `torchrun` DDP.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pathlib
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

# Ensure repo root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.babylm_v2.train_v2 import ModelEMA, MuonAdamW, _infer_muon_param_splits
from experiments.statebench.baselines import (
    VALID_ARCHS,
    StateBenchTransformer,
    VanillaGDN,
    build_matched_model,
    count_parameters,
)
from experiments.statebench.data_pipeline import (
    DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS,
    OFFICIAL_PAD_TOKEN_ID,
    OFFICIAL_TOKENIZER_NAME,
    OFFICIAL_VOCAB_SIZE,
    ByteLevelTestTokenizer,
    LeakageError,
    PaddedStateBenchDataset,
    TokenizerProtocol,
    load_statebench_tokenizer,
    tokenize_example,
)
from experiments.statebench.evaluator import EvalConfig, evaluate_records, load_jsonl_records
from src.common import seed_everything
from src.models.hyper_delta_v26 import HyperDeltaRTv26


# =============================================================================
# 1. Zero-Bleed Single-Document Datasets & Length-Bucketed Dynamic Batch Sampler
# =============================================================================


class JsonlDocumentDataset(Dataset[Dict[str, torch.Tensor]]):
    """In-memory tokenized single-document dataset from StateBench JSONL(s) (zero cross-doc bleed)."""

    def __init__(
        self,
        jsonl_paths: Sequence[Path],
        tokenizer: TokenizerProtocol,
        *,
        joiner: str = "\n",
        append_eos: bool = True,
        max_seq_len: Optional[int] = None,
        pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
        max_examples: Optional[int] = None,
        enforce_max_extra_assignments: Optional[int] = None,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.docs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.lengths: List[int] = []
        self.raw_lengths: List[int] = []
        self.raw_max_doc_len: int = 0
        self.num_truncated_docs: int = 0
        self.raw_records: List[Dict[str, Any]] = []

        for fp in jsonl_paths:
            with Path(fp).open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    if max_examples is not None and len(self.docs) >= int(max_examples):
                        break
                    rec = json.loads(line)
                    if enforce_max_extra_assignments is not None:
                        n_ex = rec.get("num_extra_assignments")
                        if n_ex is not None and int(n_ex) > int(enforce_max_extra_assignments):
                            raise LeakageError(
                                f"Validation/train record in {fp} has num_extra_assignments={n_ex} "
                                f"> cap {enforce_max_extra_assignments} (OOL leak blocked!)"
                            )
                    tok = tokenize_example(
                        str(rec["prefix"]),
                        str(rec["completion"]),
                        tokenizer,
                        joiner=joiner,
                        append_eos=append_eos,
                    )
                    ids = tok.input_ids
                    msk = tok.completion_mask
                    raw_len = len(ids)
                    self.raw_lengths.append(raw_len)
                    if raw_len > self.raw_max_doc_len:
                        self.raw_max_doc_len = raw_len
                    if max_seq_len is not None and raw_len > int(max_seq_len):
                        self.num_truncated_docs += 1
                        ids = ids[: int(max_seq_len)]
                        msk = msk[: int(max_seq_len)]
                    if len(ids) < 2:
                        continue
                    t_ids = torch.tensor(ids, dtype=torch.long)
                    t_msk = torch.tensor(msk, dtype=torch.bool)
                    self.docs.append((t_ids, t_msk))
                    self.lengths.append(len(ids))
                    self.raw_records.append(rec)
            if max_examples is not None and len(self.docs) >= int(max_examples):
                break

    def __len__(self) -> int:
        return len(self.docs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids, msk = self.docs[idx]
        return {
            "input_ids": ids,
            "completion_mask": msk,
            "length": torch.tensor(int(ids.numel()), dtype=torch.long),
        }

    def collate_fn(self, batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(int(item["input_ids"].numel()) for item in batch)
        seq_out = max(1, max_len - 1)
        B = len(batch)
        input_ids = torch.full((B, seq_out), self.pad_token_id, dtype=torch.long)
        labels = torch.full((B, seq_out), -100, dtype=torch.long)
        comp_mask = torch.zeros((B, seq_out), dtype=torch.bool)
        attn_mask = torch.zeros((B, seq_out), dtype=torch.bool)

        for i, item in enumerate(batch):
            tok = item["input_ids"]
            msk = item["completion_mask"]
            L = int(tok.numel())
            if L < 2:
                continue
            n = L - 1
            input_ids[i, :n] = tok[:-1]
            labels[i, :n] = tok[1:]
            comp_mask[i, :n] = msk[1:]
            attn_mask[i, :n] = True

        return {
            "input_ids": input_ids,
            "labels": labels,
            "completion_mask": comp_mask,
            "attention_mask": attn_mask,
        }


def get_dataset_doc_lengths(dataset: Dataset[Any]) -> List[int]:
    """Extract per-document lengths in O(N_docs) without touching token payloads for memmap datasets."""
    if isinstance(dataset, PaddedStateBenchDataset):
        lens = np.diff(dataset.offsets)
        if dataset.max_seq_len is not None:
            lens = np.minimum(lens, int(dataset.max_seq_len))
        return [int(x) for x in lens.tolist()]
    if isinstance(dataset, JsonlDocumentDataset):
        return list(dataset.lengths)
    return [int(dataset[i]["input_ids"].numel()) for i in range(len(dataset))]


def check_completion_truncation_guard(
    dataset: Dataset[Any],
    *,
    max_seq_len: int,
    loss_mode: str,
    allow_completion_truncation: bool = False,
    split_name: str = "train",
) -> Tuple[int, int]:
    """P0-1 startup guard: fail fast if `completion_only` would silently truncate completion tokens!

    Returns `(raw_max_doc_len, num_truncated_docs)`.
    """
    seq_cap = int(max_seq_len)
    if isinstance(dataset, PaddedStateBenchDataset):
        raw_lens = np.diff(dataset.offsets) if len(dataset.offsets) > 1 else np.asarray([], dtype=np.int64)
        n_docs = int(raw_lens.size)
        raw_max = int(raw_lens.max()) if n_docs > 0 else int(dataset.meta.get("max_doc_len", 0))
        n_trunc = int((raw_lens > seq_cap).sum()) if n_docs > 0 else int(raw_max > seq_cap)
    elif isinstance(dataset, JsonlDocumentDataset):
        n_docs = len(dataset.raw_lengths)
        raw_max = int(dataset.raw_max_doc_len)
        n_trunc = sum(1 for L in dataset.raw_lengths if L > seq_cap)
    else:
        lens = get_dataset_doc_lengths(dataset)
        n_docs = len(lens)
        raw_max = max(lens) if lens else 0
        n_trunc = sum(1 for L in lens if L > seq_cap)

    if (
        str(loss_mode).strip().lower() == "completion_only"
        and raw_max > seq_cap
        and not bool(allow_completion_truncation)
    ):
        pct = 100.0 * float(n_trunc) / float(max(1, n_docs))
        raise ValueError(
            f"[P0-1 completion_only truncation guard] {split_name} dataset has raw max_doc_len={raw_max} "
            f"> --max-seq-len={seq_cap} ({n_trunc:,}/{n_docs:,} docs = {pct:.2f}% would be right-truncated, "
            f"silently dropping completion tokens and producing zero-gradient batches!). "
            f"Increase --max-seq-len >= {raw_max} (e.g. 4096/6144), or pass --allow-completion-truncation to override."
        )
    return raw_max, n_trunc


def parse_length_curriculum(spec: str) -> List[Tuple[float, int]]:
    """Parse `--length-curriculum` spec like `'0.15:400,0.35:800,1.0:999999'` into `[(end_frac, max_doc_len), ...]`.

    Strictly filters ID training documents (`n <= 256`) by tokenized length `<= max_doc_len` so all
    compared architectures warm up on short ID traces before ramping to full ID traces.
    """
    raw = str(spec or "").strip()
    if not raw:
        return []
    stages: List[Tuple[float, int]] = []
    prev_frac = 0.0
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid --length-curriculum stage '{tok}' (expected '<end_frac>:<max_tokens>')")
        f_str, l_str = tok.split(":", 1)
        frac = float(f_str.strip())
        max_len = int(l_str.strip())
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"Curriculum stage end_frac must be in (0, 1], got {frac}")
        if frac <= prev_frac:
            raise ValueError(f"Curriculum end_frac values must be strictly ascending, got {frac} after {prev_frac}")
        if max_len < 16:
            raise ValueError(f"Curriculum stage max_tokens must be >= 16, got {max_len}")
        stages.append((frac, max_len))
        prev_frac = frac
    return stages


def resolve_curriculum_max_len(stages: Sequence[Tuple[float, int]], progress_frac: float) -> Optional[int]:
    """Return active `max_doc_len` cap for normalized training progress `progress_frac in [0, 1]`."""
    if not stages:
        return None
    p = max(0.0, float(progress_frac))
    for end_frac, max_len in stages:
        if p < end_frac:
            return int(max_len)
    return int(stages[-1][1])


class LengthBucketBatchSampler:
    """DDP-safe length-bucketed dynamic batch sampler (zero cross-doc bleed, minimal pad waste).

    Groups documents of similar token lengths within mega-pools so every batch has near-uniform
    document length, keeping `batch_size * max_len_in_batch <= max_tokens_per_batch` (and
    `batch_size <= max_batch_size`). Deterministically shards batches evenly across DDP ranks.
    Supports an optional ID-only `max_doc_len_filter` for fair short-to-long curriculum warmup.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        *,
        max_tokens_per_batch: int = 8192,
        max_batch_size: int = 32,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        pool_multiplier: int = 32,
        shuffle: bool = True,
        max_doc_len_filter: Optional[int] = None,
    ) -> None:
        self.lengths = [max(2, int(x)) for x in lengths]
        self.max_tokens_per_batch = max(64, int(max_tokens_per_batch))
        self.max_batch_size = max(1, int(max_batch_size))
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.pool_multiplier = max(1, int(pool_multiplier))
        self.shuffle = bool(shuffle)
        self.max_doc_len_filter: Optional[int] = (
            int(max_doc_len_filter) if max_doc_len_filter is not None else None
        )
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_max_doc_len(self, max_doc_len: Optional[int]) -> bool:
        """Update active ID document length filter; return True iff the filter value changed."""
        new_val = int(max_doc_len) if max_doc_len is not None else None
        if new_val == self.max_doc_len_filter:
            return False
        self.max_doc_len_filter = new_val
        return True

    def _build_all_batches(self) -> List[List[int]]:
        n = len(self.lengths)
        if n == 0:
            return []
        rng = random.Random(self.seed + 10_007 * self.epoch)
        if self.max_doc_len_filter is not None:
            indices = [i for i in range(n) if self.lengths[i] <= self.max_doc_len_filter]
            if not indices:
                # Graceful fallback on tiny synthetic datasets where all docs exceed stage cap
                ranked = sorted(range(n), key=lambda i: self.lengths[i])
                indices = ranked[: max(1, len(ranked) // 4)]
        else:
            indices = list(range(n))
        if self.shuffle:
            rng.shuffle(indices)

        pool_size = max(self.max_batch_size * self.pool_multiplier, self.max_batch_size)
        batches: List[List[int]] = []

        for p_start in range(0, len(indices), pool_size):
            pool = indices[p_start : p_start + pool_size]
            pool.sort(key=lambda i: self.lengths[i])

            cur_batch: List[int] = []
            cur_max_len = 0
            for idx in pool:
                L = self.lengths[idx]
                new_max = max(cur_max_len, L)
                new_bsz = len(cur_batch) + 1
                if cur_batch and (new_bsz > self.max_batch_size or new_bsz * new_max > self.max_tokens_per_batch):
                    batches.append(cur_batch)
                    cur_batch = [idx]
                    cur_max_len = L
                else:
                    cur_batch.append(idx)
                    cur_max_len = new_max
            if cur_batch:
                batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)

        # Ensure exact equal batch count across all DDP ranks (prevents allreduce hangs)
        if self.world_size > 1:
            usable = (len(batches) // self.world_size) * self.world_size
            if usable == 0 and batches:
                while len(batches) < self.world_size:
                    batches.append(batches[len(batches) % len(batches)])
                usable = self.world_size
            batches = batches[:usable]
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        all_batches = self._build_all_batches()
        if self.world_size > 1:
            my_batches = all_batches[self.rank :: self.world_size]
        else:
            my_batches = all_batches
        return iter(my_batches)

    def __len__(self) -> int:
        all_batches = self._build_all_batches()
        return len(all_batches) // self.world_size if self.world_size > 1 else len(all_batches)


# =============================================================================
# 2. Fair Cross-Architecture Optimizer (`adamw` | `muon_adamw` | `adamuon_adamw`)
# =============================================================================


def build_statebench_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "adamw",
    lr: float = 3e-4,
    muon_lr: Optional[float] = None,
    weight_decay: float = 0.1,
    muon_wd: Optional[float] = None,
    embed_wd: float = 0.0,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    adamuon_beta2: float = 0.95,
    muon_min_dim: int = 64,
    split_muon_qkv: bool = True,
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    """Build identical fair optimizer routing across ALL StateBench architectures (Transformer, GDN, v2.5, v2.6)."""
    opt_key = str(optimizer_name).strip().lower()
    if opt_key not in ("adamw", "muon_adamw", "adamuon_adamw"):
        raise ValueError(f"Unknown optimizer '{optimizer_name}'; choose adamw|muon_adamw|adamuon_adamw")

    eff_muon_lr = float(muon_lr if muon_lr is not None else max(float(lr) * 5.0, 1.5e-3))
    eff_muon_wd = float(weight_decay if muon_wd is None else muon_wd)
    split_map = _infer_muon_param_splits(model) if (split_muon_qkv and opt_key != "adamw") else {}
    if split_muon_qkv and opt_key != "adamw":
        # v2.7: Ensure rank-k delta_qkv_proj splits cleanly into (1 + 2*k) semantic projections of width d_delta!
        for mod in model.modules():
            k_hh = int(getattr(mod, "n_householder", 1))
            if k_hh > 1 and hasattr(mod, "delta_qkv_proj") and isinstance(mod.delta_qkv_proj, nn.Linear):
                w = mod.delta_qkv_proj.weight
                qkv_m = 1 + 2 * k_hh
                if w.shape[0] % qkv_m == 0:
                    dd = w.shape[0] // qkv_m
                    split_map[id(w)] = (0, (dd,) * qkv_m)

    muon_params: List[nn.Parameter] = []
    muon_splits: List[Optional[Tuple[int, Tuple[int, ...]]]] = []
    embed_params: List[nn.Parameter] = []
    adam_decay_params: List[nn.Parameter] = []
    adam_nodecay_params: List[nn.Parameter] = []
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)

        is_emb_table = ("tok_emb" in name) or ("lm_head" in name)
        is_emb_proj = ("emb_in_proj" in name) or ("emb_out_proj" in name)
        is_muon = (
            opt_key in ("muon_adamw", "adamuon_adamw")
            and (p.ndim == 2)
            and (not is_emb_table)
            and (not is_emb_proj)
            and (min(p.shape) >= int(muon_min_dim))
        )
        if is_muon:
            muon_params.append(p)
            muon_splits.append(split_map.get(pid, None))
        elif is_emb_table:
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
                "param_splits": muon_splits if split_muon_qkv else None,
                "wide_matrix_scale": bool(split_muon_qkv),
                "kind": "muon",
                "lr": eff_muon_lr,
                "base_lr": eff_muon_lr,
                "weight_decay": eff_muon_wd,
            }
        )
    if embed_params:
        groups.append(
            {
                "name": "adam_embed",
                "params": embed_params,
                "kind": "adamw",
                "lr": float(lr),
                "base_lr": float(lr),
                "weight_decay": float(embed_wd),
            }
        )
    if adam_decay_params:
        groups.append(
            {
                "name": "adam_decay",
                "params": adam_decay_params,
                "kind": "adamw",
                "lr": float(lr),
                "base_lr": float(lr),
                "weight_decay": float(weight_decay),
            }
        )
    if adam_nodecay_params:
        groups.append(
            {
                "name": "adam_nodecay",
                "params": adam_nodecay_params,
                "kind": "adamw",
                "lr": float(lr),
                "base_lr": float(lr),
                "weight_decay": 0.0,
            }
        )

    if opt_key == "adamw":
        opt: torch.optim.Optimizer = torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, 0.95), eps=1e-8)
    else:
        opt = MuonAdamW(
            groups,
            muon_momentum=float(muon_momentum),
            muon_nesterov=True,
            muon_ns_steps=int(muon_ns_steps),
            adamuon=(opt_key == "adamuon_adamw"),
            adamuon_beta2=float(adamuon_beta2),
            adam_betas=(0.9, 0.95),
            adam_eps=1e-8,
        )

    summary = {
        "optimizer": opt_key,
        "muon_params": sum(p.numel() for p in muon_params),
        "embed_params": sum(p.numel() for p in embed_params),
        "adam_decay_params": sum(p.numel() for p in adam_decay_params),
        "adam_nodecay_params": sum(p.numel() for p in adam_nodecay_params),
        "split_muon_tensors": sum(1 for s in muon_splits if s is not None),
    }
    return opt, summary


def cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = max(0.0, min(1.0, prog))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


# =============================================================================
# 3. Loss Modes, Deep Supervision, & Evaluator-Compatible Checkpointing
# =============================================================================


def build_loss_mask(
    labels: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    loss_mode: str = "full_lm",
    prefix_loss_weight: float = 1.0,
) -> Optional[torch.Tensor]:
    """Build per-token loss weights matching `--loss-mode full_lm|completion_only|completion_weighted`."""
    mode = str(loss_mode).strip().lower()
    if mode == "full_lm":
        return None
    if mode == "completion_only":
        return completion_mask.to(dtype=torch.float32)
    if mode == "completion_weighted":
        pw = float(prefix_loss_weight)
        return torch.where(
            completion_mask.bool(),
            torch.ones_like(completion_mask, dtype=torch.float32),
            torch.full_like(completion_mask, pw, dtype=torch.float32),
        )
    raise ValueError(f"Unknown loss_mode '{loss_mode}'; choose full_lm|completion_only|completion_weighted")


def _extract_canonical_arch_and_config(raw_model: nn.Module) -> Tuple[str, Dict[str, Any]]:
    """Return `(canonical_arch, config_dict)` compatible with `evaluator.load_statebench_checkpoint`."""
    if isinstance(raw_model, HyperDeltaRTv26):
        arch = "hyperdelta_v25_control" if raw_model.attn_mode == "rope_w512" else "hyperdelta_v26"
        return arch, raw_model.v26_config.to_dict()
    if isinstance(raw_model, VanillaGDN):
        return "vanilla_gdn", raw_model.gdn_config.to_dict()
    if isinstance(raw_model, StateBenchTransformer):
        return "standard_transformer", raw_model.tb_config.to_dict()
    raise TypeError(f"Unsupported model class for checkpointing: {type(raw_model)}")


def _project_capped_logits(raw_model: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Project hidden states `[..., D]` -> softcapped logits `[..., V]` across all StateBench model families."""
    raw = raw_model.project_lm_head(hidden)  # type: ignore[operator]
    cap = float(getattr(raw_model, "logit_softcap", 0.0))
    return cap * torch.tanh(raw / cap) if cap > 0.0 else raw


def _compute_self_distill_weight(
    step: int,
    total_steps: int,
    *,
    base_weight: float,
    start_frac: float,
    anneal_start: float,
    every: int = 1,
) -> float:
    """Piecewise-constant + linear tail-annealed self-distillation schedule (exact `train_v2.py` parity)."""
    if base_weight <= 0.0:
        return 0.0
    if int(every) > 1 and (int(step) % int(every) != 0):
        return 0.0
    prog = float(step) / float(max(1, total_steps))
    kd_begin = max(0.0, float(start_frac))
    kd_anneal = max(kd_begin, float(anneal_start))
    if prog < kd_begin:
        return 0.0
    if prog < kd_anneal or kd_anneal >= 1.0:
        return float(base_weight)
    rem = max(0.0, 1.0 - (prog - kd_anneal) / max(1e-8, 1.0 - kd_anneal))
    return float(base_weight) * rem


def _compute_masked_self_distill_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    temperature: float = 2.0,
    topk: int = 64,
    chunk_tokens: int = 128,
) -> torch.Tensor:
    """Memory-safe fp32 masked KL `KL(p_T(tau) || p_S(tau)) * tau^2` on active (completion) tokens only.

    Accepts either `[B, N, V]` tensors with boolean `mask [B, N]` OR pre-gathered `[M, V]` tensors
    (with `mask=None`) so callers never have to materialize `[B, N, 100352]` logits over long prefixes!
    """
    tau = max(1e-3, float(temperature))
    inv_tau = 1.0 / tau
    if mask is not None:
        m_bool = mask.bool()
        if not bool(m_bool.any().item()):
            return (student_logits.sum() * 0.0).float()
        s_valid = student_logits[m_bool]
        t_valid = teacher_logits[m_bool]
    else:
        s_valid = student_logits.reshape(-1, student_logits.size(-1))
        t_valid = teacher_logits.reshape(-1, teacher_logits.size(-1))
        if s_valid.size(0) == 0:
            return (student_logits.sum() * 0.0).float()

    M, V = s_valid.shape
    k_eff = min(int(topk), V) if int(topk) > 0 else 0
    if k_eff > 0:
        with torch.no_grad():
            t_top_vals, t_top_idx = torch.topk(t_valid.float(), k=k_eff, dim=-1)
            t_scaled = t_top_vals * inv_tau
            p_t = F.softmax(t_scaled, dim=-1)
            log_p_t = F.log_softmax(t_scaled, dim=-1)
        s_top = s_valid.gather(dim=-1, index=t_top_idx).float() * inv_tau
        log_p_s = F.log_softmax(s_top, dim=-1)
        kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
        return kl * (tau * tau)

    kl_sum = torch.zeros((), device=s_valid.device, dtype=torch.float32)
    cs = max(1, int(chunk_tokens))
    for s in range(0, M, cs):
        e = min(M, s + cs)
        with torch.no_grad():
            t_c = t_valid[s:e].float() * inv_tau
            p_t = F.softmax(t_c, dim=-1)
            log_p_t = F.log_softmax(t_c, dim=-1)
        s_c = s_valid[s:e].float() * inv_tau
        log_p_s = F.log_softmax(s_c, dim=-1)
        kl_sum = kl_sum + (p_t * (log_p_t - log_p_s)).sum(dim=-1).sum()
    return (kl_sum / float(max(1, M))) * (tau * tau)


def _load_frozen_statebench_teacher(
    ckpt_path: Path,
    *,
    expected_vocab_size: int,
    device: torch.device,
    use_bf16: bool,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a frozen StateBench `.pt` checkpoint (preferring `ema_state_dict` if present) for Born-Again KD."""
    from dataclasses import fields as dc_fields

    from experiments.statebench.baselines import StateBenchTransformerConfig, VanillaGDNConfig
    from src.models.hyper_delta_v26 import HyperDeltaV26Config

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Self-distillation teacher checkpoint not found: {p}")
    # Python 3.13 -> 3.12 cross-host checkpoint compat
    sys.modules.setdefault("pathlib._local", pathlib)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    arch = str(ckpt.get("arch") or ckpt.get("model_key") or "hyperdelta_v26").lower()
    raw_cfg = ckpt.get("config") or ckpt.get("model_config")
    if not isinstance(raw_cfg, Mapping):
        raise ValueError(f"Teacher checkpoint {p} missing dict `config`")

    t_vocab = int(raw_cfg.get("vocab_size", -1))
    if t_vocab != int(expected_vocab_size):
        raise ValueError(
            f"Self-distillation teacher vocab_size={t_vocab} != student vocab_size={expected_vocab_size}"
        )

    if arch in ("hyperdelta_v26", "hyperdelta_v25_control", "v26"):
        teacher: nn.Module = HyperDeltaRTv26(HyperDeltaV26Config.from_dict(dict(raw_cfg)))
    elif arch in ("vanilla_gdn", "vanilla_gdn_pm"):
        valid = {f.name for f in dc_fields(VanillaGDNConfig)}
        teacher = VanillaGDN(VanillaGDNConfig(**{k: v for k, v in raw_cfg.items() if k in valid}))
    elif arch in ("standard_transformer", "standard_transformer_nope"):
        valid = {f.name for f in dc_fields(StateBenchTransformerConfig)}
        teacher = StateBenchTransformer(StateBenchTransformerConfig(**{k: v for k, v in raw_cfg.items() if k in valid}))
    else:
        raise ValueError(f"Unsupported frozen teacher arch: {arch!r}")

    used_ema = ckpt.get("ema_state_dict") is not None
    sd = ckpt.get("ema_state_dict") if used_ema else (ckpt.get("state_dict") or ckpt.get("model_state_dict"))
    if sd is None:
        raise ValueError(f"Teacher checkpoint {p} missing state_dict")
    cleaned = {(k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    teacher.load_state_dict(cleaned, strict=True)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    teacher = teacher.to(device=device, dtype=dtype).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    info = {
        "mode": "frozen_ckpt",
        "teacher_path": str(p),
        "teacher_arch": arch,
        "teacher_vocab_size": t_vocab,
        "used_ema_weights": bool(used_ema),
        "teacher_dtype": str(dtype),
    }
    return teacher, info


@torch.no_grad()
def _extract_teacher_topk_targets(
    teacher: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    kd_mask: torch.Tensor,
    *,
    teacher_T: Optional[int],
    teacher_K: Optional[int],
    temperature: float,
    topk: int,
    autocast_ctx: Any,
    chunk_tokens: int = 128,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run frozen/EMA teacher once and extract compact `[M, k]` fp32 targets ONLY on `kd_mask` tokens.

    P2-2 memory-safe chunked projection: gathers `hidden[kd_mask]` BEFORE `project_lm_head` AND
    chunks the `[M, V]` projection by `chunk_tokens` (`< 60 MB` extra VRAM even at `M=9K, V=100,352`!).
    Returns `(t_top_idx [M, k], p_t [M, k], log_p_t [M, k])` or `(None, None, None)` if `M == 0`.
    """
    m_bool = kd_mask.bool()
    if not bool(m_bool.any().item()):
        return None, None, None

    is_v26_t = isinstance(teacher, HyperDeltaRTv26)
    eff_k = int(teacher_K) if (is_v26_t and teacher_K is not None) else (teacher.k_eval if is_v26_t else 1)
    if is_v26_t and eff_k > 1 and not teacher.has_branch_gen:
        eff_k = 1

    # Always skip full [B, N, V] lm_head & gather hidden/world_hidden BEFORE mixing/projection (< 100 MB even at K>1, V=100,352!)
    fwd_kw: Dict[str, Any] = {
        "attention_mask": attention_mask,
        "return_hidden": True,
        "skip_lm_head": True,
    }
    if is_v26_t:
        if teacher_T is not None:
            fwd_kw["num_steps"] = int(teacher_T)
        if eff_k > 1:
            fwd_kw["num_worlds"] = int(eff_k)

    tau = max(1e-3, float(temperature))
    inv_tau = 1.0 / tau
    cs = max(1, int(chunk_tokens))

    with autocast_ctx:
        t_out = teacher(input_ids, **fwd_kw)

    idx_parts: List[torch.Tensor] = []
    p_parts: List[torch.Tensor] = []
    lp_parts: List[torch.Tensor] = []

    if is_v26_t and "world_hidden" in t_out.metrics:
        # K > 1 pre-gather onto active kd_mask tokens BEFORE _mix_worlds_flat / project_lm_head!
        t_cw_valid = t_out.metrics["world_hidden"].permute(0, 2, 1, 3)[m_bool]  # [M, K, D]
        M = int(t_cw_valid.size(0))
        K_w = int(t_cw_valid.size(1))
        eff_cs = max(1, cs // max(1, K_w))
        for s in range(0, M, eff_cs):
            e = min(M, s + eff_cs)
            with autocast_ctx:
                logits_c, _ = teacher._mix_worlds_flat(t_cw_valid[s:e], need_z=False)  # [<=eff_cs, V]
                logits_c = logits_c.float()
            V = logits_c.size(-1)
            k_eff = min(int(topk), V) if int(topk) > 0 else V
            if k_eff < V:
                vals_c, idx_c = torch.topk(logits_c, k=k_eff, dim=-1)
            else:
                vals_c = logits_c
                idx_c = torch.arange(V, device=logits_c.device, dtype=torch.long).unsqueeze(0).expand_as(logits_c)
            t_scaled = vals_c * inv_tau
            idx_parts.append(idx_c.detach())
            p_parts.append(F.softmax(t_scaled, dim=-1).detach())
            lp_parts.append(F.log_softmax(t_scaled, dim=-1).detach())
    else:
        t_h_valid = t_out.metrics["hidden"][m_bool]  # [M, D] — tiny!
        M = int(t_h_valid.size(0))
        for s in range(0, M, cs):
            e = min(M, s + cs)
            with autocast_ctx:
                logits_c = _project_capped_logits(teacher, t_h_valid[s:e]).float()  # [<=cs, V]
            V = logits_c.size(-1)
            k_eff = min(int(topk), V) if int(topk) > 0 else V
            if k_eff < V:
                vals_c, idx_c = torch.topk(logits_c, k=k_eff, dim=-1)
            else:
                vals_c = logits_c
                idx_c = torch.arange(V, device=logits_c.device, dtype=torch.long).unsqueeze(0).expand_as(logits_c)
            t_scaled = vals_c * inv_tau
            idx_parts.append(idx_c.detach())
            p_parts.append(F.softmax(t_scaled, dim=-1).detach())
            lp_parts.append(F.log_softmax(t_scaled, dim=-1).detach())

    return torch.cat(idx_parts, dim=0), torch.cat(p_parts, dim=0), torch.cat(lp_parts, dim=0)


class _DDPTrainLossWrapper(nn.Module):
    """Wraps a `BaseModel` so `DDP.forward(...)` returns plain Tensors (never custom `@dataclass`).

    PyTorch `DistributedDataParallel._find_tensors` only traverses Tensors/lists/tuples/dicts,
    NOT custom `@dataclass` objects like `ModelOutput`. Wrapping the full forward + chunked loss
    + optional deep supervision + optional masked self-distillation KL inside this module guarantees
    100% of parameters synchronize gradients bit-identically across all DDP ranks!
    """

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        loss_mask: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
        *,
        use_skip_head: bool,
        ce_chunk_tokens: int,
        num_steps: Optional[int],
        do_deep_sup: bool,
        t_mid_idx: int,
        deep_sup_weight: float,
        kd_weight: float = 0.0,
        kd_temp: float = 2.0,
        kd_mask: Optional[torch.Tensor] = None,
        kd_t_top_idx: Optional[torch.Tensor] = None,
        kd_t_probs: Optional[torch.Tensor] = None,
        kd_t_log_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        need_kd = (
            float(kd_weight) > 0.0
            and kd_mask is not None
            and kd_t_top_idx is not None
            and kd_t_probs is not None
            and kd_t_log_probs is not None
        )
        fwd_kwargs: Dict[str, Any] = {
            "attention_mask": attention_mask,
            "return_hidden": bool(need_kd and use_skip_head),
            "skip_lm_head": use_skip_head,
            "chunked_loss_targets": labels,
            "chunked_loss_mask": loss_mask,
            "ce_chunk_tokens": int(ce_chunk_tokens),
        }
        if isinstance(self.inner, HyperDeltaRTv26) and num_steps is not None:
            fwd_kwargs["num_steps"] = int(num_steps)
            if do_deep_sup:
                fwd_kwargs["deep_sup_step_idx"] = int(t_mid_idx)
                fwd_kwargs["deep_sup_weight"] = float(deep_sup_weight)

        out = self.inner(input_ids, **fwd_kwargs)
        zero = torch.zeros((), device=input_ids.device, dtype=torch.float32)

        if "chunked_total_loss" in out.metrics:
            total_loss = out.metrics["chunked_total_loss"]
            ce_loss = out.metrics["chunked_ce_loss"]
            z_loss = out.aux_loss if out.aux_loss is not None else zero
            mid_ce = out.metrics.get("chunked_mid_ce_loss", zero)
        else:
            V = out.logits.size(-1)
            valid = labels != -100
            t_safe = torch.where(valid, labels, torch.zeros_like(labels))
            w = (loss_mask * valid.float()) if loss_mask is not None else valid.float()
            ce_loss = (
                F.cross_entropy(out.logits.float().reshape(-1, V), t_safe.reshape(-1), reduction="none") * w.reshape(-1)
            ).sum() / w.sum().clamp_min(1.0)
            z_loss = out.aux_loss if out.aux_loss is not None else zero
            total_loss = ce_loss + z_loss
            mid_ce = zero
            if do_deep_sup and "chunked_mid_ce_loss" in out.metrics:
                w_mid = max(0.0, min(0.9, float(deep_sup_weight)))
                mid_ce = out.metrics["chunked_mid_ce_loss"]
                total_loss = (1.0 - w_mid) * total_loss + w_mid * mid_ce

        kd_loss = zero
        if need_kd:
            assert kd_mask is not None and kd_t_top_idx is not None and kd_t_probs is not None and kd_t_log_probs is not None
            m_bool = kd_mask.bool()
            if bool(m_bool.any().item()):
                tau = max(1e-3, float(kd_temp))
                inv_tau = 1.0 / tau
                cs = max(1, int(ce_chunk_tokens))
                if use_skip_head and isinstance(self.inner, HyperDeltaRTv26) and "world_hidden" in out.metrics:
                    # #179 K > 1 pre-gather + chunked world-mixed KD (< 100 MB VRAM at V=100,352!)
                    s_cw_valid = out.metrics["world_hidden"].permute(0, 2, 1, 3)[m_bool]  # [M, K, D]
                    M = int(s_cw_valid.size(0))
                    K_w = int(s_cw_valid.size(1))
                    eff_cs = max(1, cs // max(1, K_w))
                    do_ckpt = bool(torch.is_grad_enabled())
                    kl_sum = torch.zeros((), device=s_cw_valid.device, dtype=torch.float32)
                    for s in range(0, M, eff_cs):
                        e = min(M, s + eff_cs)
                        cw_c = s_cw_valid[s:e]
                        idx_c = kd_t_top_idx[s:e]
                        pt_c = kd_t_probs[s:e]
                        lpt_c = kd_t_log_probs[s:e]

                        def _kd_world_chunk_fn(
                            cw_in: torch.Tensor,
                            _idx: torch.Tensor = idx_c,
                            _pt: torch.Tensor = pt_c,
                            _lpt: torch.Tensor = lpt_c,
                        ) -> torch.Tensor:
                            assert isinstance(self.inner, HyperDeltaRTv26)
                            s_logits_c, _ = self.inner._mix_worlds_flat(cw_in, need_z=False)
                            s_top_c = s_logits_c.gather(dim=-1, index=_idx).float() * inv_tau
                            log_p_s_c = F.log_softmax(s_top_c, dim=-1)
                            return (_pt * (_lpt - log_p_s_c)).sum(dim=-1).sum()

                        if do_ckpt:
                            kl_part = checkpoint(_kd_world_chunk_fn, cw_c, use_reentrant=False)
                        else:
                            kl_part = _kd_world_chunk_fn(cw_c)
                        kl_sum = kl_sum + kl_part
                    kd_loss = (kl_sum / float(max(1, M))) * (tau * tau)
                elif use_skip_head:
                    # P2-2 fix: Chunk student KD lm_head projection by `ce_chunk_tokens` with checkpointing
                    # so 24 GB 3090 runs with m=16 (M~9K) stay < 100 MB extra VRAM!
                    s_h_valid = out.metrics["hidden"][m_bool]  # [M, D]
                    M = int(s_h_valid.size(0))
                    do_ckpt = bool(torch.is_grad_enabled())
                    kl_sum = torch.zeros((), device=s_h_valid.device, dtype=torch.float32)
                    for s in range(0, M, cs):
                        e = min(M, s + cs)
                        h_c = s_h_valid[s:e]
                        idx_c = kd_t_top_idx[s:e]
                        pt_c = kd_t_probs[s:e]
                        lpt_c = kd_t_log_probs[s:e]

                        def _kd_chunk_fn(
                            h_in: torch.Tensor,
                            _idx: torch.Tensor = idx_c,
                            _pt: torch.Tensor = pt_c,
                            _lpt: torch.Tensor = lpt_c,
                        ) -> torch.Tensor:
                            s_logits_c = _project_capped_logits(self.inner, h_in)
                            s_top_c = s_logits_c.gather(dim=-1, index=_idx).float() * inv_tau
                            log_p_s_c = F.log_softmax(s_top_c, dim=-1)
                            return (_pt * (_lpt - log_p_s_c)).sum(dim=-1).sum()

                        if do_ckpt:
                            kl_part = checkpoint(_kd_chunk_fn, h_c, use_reentrant=False)
                        else:
                            kl_part = _kd_chunk_fn(h_c)
                        kl_sum = kl_sum + kl_part
                    kd_loss = (kl_sum / float(max(1, M))) * (tau * tau)
                else:
                    s_valid_logits = out.logits[m_bool]
                    M = int(s_valid_logits.size(0))
                    kl_sum = torch.zeros((), device=s_valid_logits.device, dtype=torch.float32)
                    for s in range(0, M, cs):
                        e = min(M, s + cs)
                        s_top_c = s_valid_logits[s:e].gather(dim=-1, index=kd_t_top_idx[s:e]).float() * inv_tau
                        log_p_s_c = F.log_softmax(s_top_c, dim=-1)
                        kl_sum = kl_sum + (kd_t_probs[s:e] * (kd_t_log_probs[s:e] - log_p_s_c)).sum(dim=-1).sum()
                    kd_loss = (kl_sum / float(max(1, M))) * (tau * tau)
                total_loss = total_loss + float(kd_weight) * kd_loss

        has_veto = 1.0 if "veto_gate_mean" in out.metrics else 0.0
        veto_vec = torch.tensor(
            [
                has_veto,
                float(out.metrics.get("veto_gate_mean", 0.0)),
                float(out.metrics.get("veto_rate", 0.0)),
                float(out.metrics.get("delta_norm_mean", 0.0)),
            ],
            device=input_ids.device,
            dtype=torch.float32,
        )
        return total_loss, ce_loss.detach(), z_loss.detach(), mid_ce.detach(), kd_loss.detach(), veto_vec


def parse_t_sample_probs(spec: str, thinking_steps: int) -> List[float]:
    """Parse `--t-sample-probs` (e.g. `'0.1,0.2,0.3,0.4'`) into normalized probabilities for `T = 1..thinking_steps`."""
    T = max(1, int(thinking_steps))
    raw = str(spec or "").strip()
    if not raw:
        # Default linearly increasing weighting (e.g. T=4 -> [0.1, 0.2, 0.3, 0.4])
        weights = [float(i + 1) for i in range(T)]
    else:
        weights = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
        if len(weights) != T:
            raise ValueError(
                f"--t-sample-probs has {len(weights)} entries, expected thinking_steps={T} (got '{spec}')"
            )
    if any(w < 0.0 for w in weights):
        raise ValueError(f"--t-sample-probs must be non-negative, got {weights}")
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError(f"--t-sample-probs must have positive sum, got {weights}")
    return [w / total for w in weights]


def sample_weighted_thinking_steps(
    probs: Sequence[float],
    *,
    seed: int,
    step_idx: int,
    micro_idx: int,
) -> int:
    """Rank-synchronized weighted draw of `T in {1, ..., len(probs)}` (identical across all DDP ranks)."""
    rng = random.Random(int(seed) * 1_000_003 + int(step_idx) * 997 + int(micro_idx) * 31)
    u = rng.random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += float(p)
        if u <= acc:
            return idx + 1
    return len(probs)


def compute_microbatch_loss(
    model: nn.Module,
    raw_model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    *,
    loss_mode: str,
    prefix_loss_weight: float,
    ce_chunk_tokens: int,
    train_t_mode: str,
    thinking_steps: int,
    deep_sup_weight: float,
    step_idx: int,
    micro_idx: int,
    seed: int,
    autocast_ctx: Any,
    t_sample_probs: Optional[Sequence[float]] = None,
    sd_teacher: Optional[nn.Module] = None,
    kd_weight: float = 0.0,
    kd_temp: float = 2.0,
    kd_topk: int = 64,
    kd_teacher_T: Optional[int] = None,
    kd_teacher_K: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one forward pass via `_DDPTrainLossWrapper` (plain Tensor outputs for 100% DDP parity)."""
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    comp_mask = batch["completion_mask"]
    attn_mask = batch["attention_mask"]
    loss_mask = build_loss_mask(labels, comp_mask, loss_mode=loss_mode, prefix_loss_weight=prefix_loss_weight)

    is_v26 = isinstance(raw_model, HyperDeltaRTv26)
    T_eff = 1
    do_deep_sup = False
    t_mid_idx = 0

    if is_v26 and raw_model.n_core_layers > 0:
        T_cfg = max(1, int(thinking_steps))
        t_mode = str(train_t_mode).strip().lower()
        if t_mode == "sample" and T_cfg > 1:
            rng = random.Random(int(seed) * 1_000_003 + int(step_idx) * 997 + int(micro_idx) * 31)
            T_eff = rng.randint(1, T_cfg)
        elif t_mode == "weighted_sample" and T_cfg > 1:
            probs = list(t_sample_probs) if t_sample_probs is not None else parse_t_sample_probs("", T_cfg)
            T_eff = sample_weighted_thinking_steps(probs, seed=seed, step_idx=step_idx, micro_idx=micro_idx)
        elif t_mode == "deep_supervision" and T_cfg > 1:
            T_eff = T_cfg
            do_deep_sup = True
            rng = random.Random(int(seed) * 1_000_003 + int(step_idx) * 997 + int(micro_idx) * 31)
            t_mid_idx = rng.randint(0, T_cfg - 2)
        else:
            T_eff = T_cfg

    # #179 fix: Always skip full [B, N, V] lm_head (K>1 uses pre-gather compute_chunked_world_loss + chunked world KD!)
    use_skip_head = True

    # Extract compact top-k teacher targets strictly on completion tokens (never materializing [B, N, 100352]!)
    kd_mask: Optional[torch.Tensor] = None
    kd_t_top_idx: Optional[torch.Tensor] = None
    kd_t_probs: Optional[torch.Tensor] = None
    kd_t_log_probs: Optional[torch.Tensor] = None
    if sd_teacher is not None and float(kd_weight) > 0.0:
        valid_labels = labels != -100
        # Restrict KD to completion tokens whenever completion_mask is populated (StateBench completion-only KD!)
        if bool((valid_labels & comp_mask.bool()).any().item()):
            kd_mask = valid_labels & comp_mask.bool()
        elif str(loss_mode).strip().lower() != "completion_only":
            kd_mask = valid_labels
        if kd_mask is not None:
            kd_t_top_idx, kd_t_probs, kd_t_log_probs = _extract_teacher_topk_targets(
                sd_teacher,
                input_ids,
                attn_mask,
                kd_mask,
                teacher_T=kd_teacher_T,
                teacher_K=kd_teacher_K,
                temperature=float(kd_temp),
                topk=int(kd_topk),
                autocast_ctx=autocast_ctx,
                chunk_tokens=int(ce_chunk_tokens),
            )

    with autocast_ctx:
        total_loss, ce_loss, z_loss, mid_ce, kd_loss, veto_vec = model(
            input_ids,
            labels,
            loss_mask,
            attn_mask,
            use_skip_head=use_skip_head,
            ce_chunk_tokens=int(ce_chunk_tokens),
            num_steps=(T_eff if is_v26 else None),
            do_deep_sup=do_deep_sup,
            t_mid_idx=t_mid_idx,
            deep_sup_weight=float(deep_sup_weight),
            kd_weight=float(kd_weight),
            kd_temp=float(kd_temp),
            kd_mask=kd_mask,
            kd_t_top_idx=kd_t_top_idx,
            kd_t_probs=kd_t_probs,
            kd_t_log_probs=kd_t_log_probs,
        )

    stats: Dict[str, float] = {
        "loss": float(total_loss.detach().item()),
        "ce_loss": float(ce_loss.item()),
        "z_loss": float(z_loss.item()),
        "mid_ce_loss": float(mid_ce.item()),
        "kd_loss": float(kd_loss.item()),
        "t_used": float(T_eff),
    }
    if float(veto_vec[0].item()) > 0.5:
        stats["veto_gate_mean"] = float(veto_vec[1].item())
        stats["veto_rate"] = float(veto_vec[2].item())
        stats["delta_norm_mean"] = float(veto_vec[3].item())
    return total_loss, stats


@torch.no_grad()
def evaluate_id_validation(
    raw_model: nn.Module,
    val_loader: Optional[DataLoader[Any]],
    *,
    device: torch.device,
    autocast_ctx: Any,
    ce_chunk_tokens: int,
    num_steps: Optional[int] = None,
    max_batches: int = 32,
    val_mc_records: Optional[Sequence[Dict[str, Any]]] = None,
    tokenizer: Optional[TokenizerProtocol] = None,
    val_mc_joiner: str = "\n",
    val_mc_eval_gen: bool = False,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Run strictly ID-only validation (`n <= 256`): fast loss/completion-acc + optional 5-way MC."""
    was_training = raw_model.training
    raw_model.eval()
    metrics: Dict[str, Any] = {}

    try:
        if val_loader is not None:
            tot_ce = 0.0
            tot_toks = 0.0
            comp_ce = 0.0
            comp_toks = 0.0
            for b_idx, batch in enumerate(val_loader):
                if b_idx >= int(max_batches):
                    break
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                comp_mask = batch["completion_mask"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                valid = labels != -100
                n_val = float(valid.float().sum().item())
                if n_val <= 0:
                    continue

                # #179 fix: Always skip full [B, N, V] lm_head; K > 1 runs exact world-mixed compute_chunked_world_loss!
                fwd_kw: Dict[str, Any] = {
                    "attention_mask": attn_mask,
                    "return_hidden": True,
                    "skip_lm_head": True,
                }
                if isinstance(raw_model, HyperDeltaRTv26) and num_steps is not None:
                    fwd_kw["num_steps"] = int(num_steps)

                with autocast_ctx:
                    out = raw_model(input_ids, **fwd_kw)
                    n_comp = float((comp_mask & valid).float().sum().item())
                    if isinstance(raw_model, HyperDeltaRTv26) and "world_hidden" in out.metrics:
                        world_hidden = out.metrics["world_hidden"]
                        ce_all, _ = raw_model.compute_chunked_world_loss(
                            world_hidden, labels, ignore_index=-100, loss_mask=None, chunk_tokens=ce_chunk_tokens, use_checkpoint=False
                        )
                        if n_comp > 0:
                            ce_c, _ = raw_model.compute_chunked_world_loss(
                                world_hidden,
                                labels,
                                ignore_index=-100,
                                loss_mask=comp_mask.float(),
                                chunk_tokens=ce_chunk_tokens,
                                use_checkpoint=False,
                            )
                            comp_ce += float(ce_c.item()) * n_comp
                            comp_toks += n_comp
                    else:
                        hidden = out.metrics["hidden"]
                        ce_all, _ = raw_model.compute_chunked_loss(
                            hidden, labels, ignore_index=-100, loss_mask=None, chunk_tokens=ce_chunk_tokens, use_checkpoint=False
                        )
                        if n_comp > 0:
                            ce_c, _ = raw_model.compute_chunked_loss(
                                hidden,
                                labels,
                                ignore_index=-100,
                                loss_mask=comp_mask.float(),
                                chunk_tokens=ce_chunk_tokens,
                                use_checkpoint=False,
                            )
                            comp_ce += float(ce_c.item()) * n_comp
                            comp_toks += n_comp

                tot_ce += float(ce_all.item()) * n_val
                tot_toks += n_val

            metrics["val_loss"] = tot_ce / max(1.0, tot_toks)
            metrics["val_ppl"] = math.exp(min(20.0, metrics["val_loss"]))
            if comp_toks > 0:
                metrics["val_comp_loss"] = comp_ce / comp_toks

        if val_mc_records and tokenizer is not None:
            # Strict ID-val guard: never allow OOL test records into checkpoint selection!
            for r in val_mc_records:
                n_ex = r.get("num_extra_assignments")
                if n_ex is not None and int(n_ex) > DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS:
                    raise LeakageError(
                        f"ID-val MC record has num_extra_assignments={n_ex} > {DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS}"
                    )
            rep = evaluate_records(
                raw_model,
                tokenizer,
                val_mc_records,
                config=EvalConfig(
                    joiner=val_mc_joiner,
                    eval_mc=True,
                    eval_generative=val_mc_eval_gen,
                    chunk_size=512,
                    num_steps=num_steps,
                    profile_vram=False,
                ),
                device=device,
                dtype=dtype,
                model_name="id_val",
            )
            ov = rep.get("overall", {})
            if "mc_acc_pct" in ov:
                metrics["val_mc_acc_pct"] = float(ov["mc_acc_pct"])
            if "gen_em_pct" in ov:
                metrics["val_gen_em_pct"] = float(ov["gen_em_pct"])
    finally:
        if was_training:
            raw_model.train()

    return metrics


def _stringify_paths(obj: Any) -> Any:
    """Recursively convert `Path` (incl. nested list/tuple/dict like `--val-jsonl`) to `str` for py3.12/3.13 ckpt portability."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, list):
        return [_stringify_paths(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_stringify_paths(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _stringify_paths(v) for k, v in obj.items()}
    return obj


def save_checkpoint(
    path: Path,
    raw_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    arch_requested: str,
    tokenizer_name: str,
    step: int,
    tokens_seen: int,
    best_val_score: float,
    args_dict: Dict[str, Any],
    ema: Optional[ModelEMA] = None,
) -> Path:
    """Save an evaluator-ready `.pt` checkpoint atomically."""
    canon_arch, cfg_dict = _extract_canonical_arch_and_config(raw_model)
    payload: Dict[str, Any] = {
        "arch": canon_arch,
        "arch_requested": str(arch_requested),
        "config": cfg_dict,
        "state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "ema_state_dict": ema.cpu_state_dict(raw_model) if ema is not None else None,
        "ema_num_updates": int(ema.num_updates) if ema is not None else 0,
        "optimizer_state_dict": optimizer.state_dict(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_val_score": float(best_val_score),
        "tokenizer_name": str(tokenizer_name),
        "matched_spec": getattr(raw_model, "matched_spec", None),
        "param_counts": count_parameters(raw_model),
        "args": _stringify_paths(args_dict),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_resume_checkpoint(
    ckpt_path: Path,
    raw_model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    ema: Optional[ModelEMA] = None,
    *,
    weights_only: bool = False,
) -> Tuple[int, int, float]:
    """Load checkpoint weights (and optionally optimizer/EMA state) cleanly."""
    # Python 3.13 -> 3.12 cross-host checkpoint compat
    sys.modules.setdefault("pathlib._local", pathlib)
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt.get("model")
    if sd is None:
        raise ValueError(f"Checkpoint {ckpt_path} missing `state_dict`")
    cleaned = {(k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    raw_model.load_state_dict(cleaned, strict=True)

    if weights_only:
        return 0, 0, float("-inf")

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if ema is not None and ckpt.get("ema_state_dict") is not None:
        ema_sd = ckpt["ema_state_dict"]
        for k, v in ema_sd.items():
            if k in ema.shadow:
                ema.shadow[k].copy_(v.float().to(ema.shadow[k].device))
        # P2-1 fix: Restore ema.num_updates so --resume-from never resets d=2/11 and wipes 81.8% of EMA!
        if ckpt.get("ema_num_updates") is not None:
            ema.num_updates = int(ckpt["ema_num_updates"])
        else:
            ema.num_updates = int(ckpt.get("step", 0))

    return (
        int(ckpt.get("step", 0)),
        int(ckpt.get("tokens_seen", 0)),
        float(ckpt.get("best_val_score", float("-inf"))),
    )


# =============================================================================
# 4. Main Training Loop & CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fair Controlled Phase 2/3 Trainer for Ai2 StateBench.")

    # Architecture & iso-parameter matching
    p.add_argument("--arch", type=str, required=True, choices=VALID_ARCHS)
    p.add_argument("--target-params", type=int, default=35_000_000)
    p.add_argument("--vocab-size", type=int, default=OFFICIAL_VOCAB_SIZE)
    p.add_argument("--d-emb", type=int, default=128, help="Factorized tied embedding dim (0 or negative = unfactorized).")
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--n-prelude-layers", type=int, default=None, help="Override HyperDelta prelude layer count (e.g. 2 for 2+4+2).")
    p.add_argument("--n-core-layers", type=int, default=None, help="Override HyperDelta recurrent core layer count (e.g. 4 for 2+4+2).")
    p.add_argument("--n-coda-layers", type=int, default=None, help="Override HyperDelta coda layer count (e.g. 2 for 2+4+2).")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--z-loss-weight", type=float, default=1e-4)
    p.add_argument("--gradient-checkpointing", action="store_true")

    # HyperDelta-RT v2.6 & ablation switches
    p.add_argument("--attn-mode", type=str, default="horizon_split", choices=("pure_delta", "horizon_split", "delta_veto", "rope_w512"))
    p.add_argument("--window-size", type=int, default=None)
    p.add_argument("--delta-head-ratio", type=float, default=0.5, help="Fraction of heads for Branch B H-DeltaScan in hybrid modes (e.g. 0.75 = 3 Delta + 1 Attn @ H=4).")
    p.add_argument("--beta-max", type=float, default=None, help="Override beta_max (2.0 Householder vs 1.0 GDN+).")
    p.add_argument("--n-householder", type=int, default=1, help="v2.7: Chained Householder reflections per token (1=standard, 2=rank-2 Cartan-Dieudonne DeltaProduct SO(d)/3-cycles).")
    p.add_argument("--b1-bias-init", type=float, default=None, help="v2.7.1: Sparse residual beta bias init for sub-steps j>=1 (e.g. -2.5 -> beta_1(0)~0.15; None=match b_0).")
    p.add_argument("--householder-layers", type=str, default=None, help="v2.7.1: Comma-separated global layer indices [0..L-1] using --n-householder (others use k=1; e.g. '4,5,6,7,8,9').")
    p.add_argument("--thinking-steps", type=int, default=1)
    p.add_argument("--banach-contraction", action="store_true", help="Enable v2.6.4 convex Banach Law #7 contraction e = delta_z - z (bounded ||z_T|| for all T->inf).")
    p.add_argument("--no-dw-conv", action="store_true", help="Disable redundant pre-block k=3 dw_conv (reclaims FFN width & scales res_std by single-pass depth).")
    p.add_argument("--prelude-dw-conv", action="store_true", help="v2.6.5: Enable res_std-scaled k=3 dw_conv ONLY on prelude_blocks[0] (even with --no-dw-conv!) for [t-2,t-1,t] pre0 gate context.")
    p.add_argument("--delta-gate-init", type=str, default="long_overwrite", choices=("long_overwrite", "spectral", "default"), help="H-DeltaScan gate bias init.")
    p.add_argument("--triton-save-fp32", action="store_true", help="Keep Triton backward saved A/S_all/W_all strictly fp32 even during bf16 training.")
    p.add_argument("--no-input-inject-mode", action="store_true", help="Disable v2.6.3 input-injected latent recurrence.")
    p.add_argument("--no-residual-core-mode", action="store_true", help="Disable v2.6.2 unbroken Pre-RMSNorm residual core (use legacy unit-sphere mode).")
    p.add_argument("--no-lyapunov-brake", action="store_true")
    p.add_argument("--num-worlds", type=int, default=1)
    p.add_argument("--delta-qkv-conv-kernel", type=int, default=4, help="v2.6.1 Branch B QKV short-conv kernel (0 disables).")
    p.add_argument("--no-delta-out-gate", action="store_true", help="Disable v2.6.1 Branch B SiLU output gate.")
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--checkpoint-macro-tokens", type=int, default=None)
    p.add_argument("--train-t-mode", type=str, default="fixed", choices=("fixed", "sample", "weighted_sample", "deep_supervision"))
    p.add_argument("--t-sample-probs", type=str, default="", help="Comma-separated probabilities for T=1..thinking_steps in weighted_sample mode (e.g. '0.1,0.2,0.3,0.4').")
    p.add_argument("--deep-sup-weight", type=float, default=0.30)

    # Data & tokenizer
    p.add_argument("--train-memmap", type=Path, default=None, help="Pre-tokenized memmap prefix from data_pipeline.py.")
    p.add_argument("--val-memmap", type=Path, default=None)
    p.add_argument("--train-jsonl", type=Path, nargs="+", default=None, help="One or more StateBench train JSONL files.")
    p.add_argument("--val-jsonl", type=Path, nargs="+", default=None, help="One or more StateBench ID-val JSONL files.")
    p.add_argument("--val-mc-limit", type=int, default=128, help="Max ID-val records scored with 5-way MC (0 disables).")
    p.add_argument("--val-mc-gen", action="store_true", help="Also score greedy generative EM on ID-val MC slice.")
    p.add_argument("--tokenizer", type=str, default=OFFICIAL_TOKENIZER_NAME, help="HF tokenizer name/path or 'byte_test'.")
    p.add_argument("--tokenizer-cache-dir", type=Path, default=None)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--allow-completion-truncation", action="store_true", help="Allow --max-seq-len < max_doc_len under completion_only (NOT recommended: drops completion tokens!).")

    # Optimization & schedule
    p.add_argument("--optimizer", type=str, default="adamw", choices=("adamw", "muon_adamw", "adamuon_adamw"))
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--embed-wd", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--total-steps", type=int, default=1000)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-tokens-per-batch", type=int, default=8192)
    p.add_argument("--max-batch-size", type=int, default=32)
    p.add_argument(
        "--length-curriculum",
        type=str,
        default="",
        help="Optional fair short-to-long ID length curriculum (e.g. '0.15:400,0.35:800,1.0:999999'; strictly ID n<=256).",
    )
    p.add_argument("--loss-mode", type=str, default="full_lm", choices=("full_lm", "completion_only", "completion_weighted"))
    p.add_argument("--prefix-loss-weight", type=float, default=1.0)
    p.add_argument("--ce-chunk-tokens", type=int, default=128)
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay (0 disables, e.g. 0.998 enables; auto-enabled at 0.998 if --self-distill-teacher ema).")
    p.add_argument("--lr-gated-ema", action="store_true")

    # Closed-system self-distillation (`online_ema` or frozen Born-Again `.pt` teacher; exact `train_v2.py` parity)
    p.add_argument("--self-distill-teacher", type=str, default="", help="'' (off), 'ema'/'online_ema', or path to frozen StateBench .pt checkpoint.")
    p.add_argument("--self-distill-weight", type=float, default=0.0, help="KL weight for completion-only self-distillation (0 disables).")
    p.add_argument("--self-distill-temp", type=float, default=2.0, help="Distillation softmax temperature tau.")
    p.add_argument("--self-distill-topk", type=int, default=64, help="Top-k teacher logits for memory-safe fp32 KL (<=0 for full vocab).")
    p.add_argument("--self-distill-start-frac", type=float, default=None, help="Progress frac to enable KD (default 0.15 for ema, 0.0 for frozen ckpt).")
    p.add_argument("--self-distill-anneal-start", type=float, default=0.85, help="Progress frac to start linear KD anneal down to 0.")
    p.add_argument("--self-distill-ema-sync", type=int, default=50, help="Sync online_ema teacher weights from EMA shadow every N steps.")
    p.add_argument("--self-distill-teacher-T", type=int, default=None, help="Override teacher thinking depth T (default: args.thinking_steps).")
    p.add_argument("--self-distill-teacher-K", type=int, default=None, help="Optional Golden-Angle worlds K for teacher.")
    p.add_argument("--self-distill-every", type=int, default=1, help="Apply KD every N optimizer steps (1 = every step).")

    # Runtime, resume, logging
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("float32", "bfloat16"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--weights-only", action="store_true", help="With --resume-from, load weights only (fine-tuning).")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-max-batches", type=int, default=32)
    return p


def _init_distributed(device_arg: str) -> Tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = (device_arg == "cuda") or (device_arg == "auto" and torch.cuda.is_available())

    if world_size > 1:
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend)
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return True, rank, local_rank, world_size, device

    device = torch.device("cuda" if use_cuda else "cpu")
    return False, 0, 0, 1, device


def train_statebench(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute a complete fair StateBench training run and return the final summary dict."""
    is_ddp, rank, local_rank, world_size, device = _init_distributed(args.device)
    is_main = rank == 0
    seed_everything(int(args.seed) + rank)

    try:
        # 1. Load tokenizer
        if str(args.tokenizer).strip().lower() == "byte_test":
            tokenizer: TokenizerProtocol = ByteLevelTestTokenizer()
            pad_id = tokenizer.pad_token_id
            vocab_size = max(int(args.vocab_size), int(tokenizer.vocab_size))
        else:
            tokenizer = load_statebench_tokenizer(
                args.tokenizer,
                cache_dir=args.tokenizer_cache_dir,
                local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1",
            )
            pad_id = int(getattr(tokenizer, "pad_token_id", OFFICIAL_PAD_TOKEN_ID))
            vocab_size = int(args.vocab_size)

        # 2. Load train & ID-val single-document datasets (zero cross-doc bleed!)
        if args.train_memmap is not None:
            train_ds: Dataset[Any] = PaddedStateBenchDataset(
                args.train_memmap, max_seq_len=args.max_seq_len, pad_token_id=pad_id
            )
            train_collate = train_ds.collate_fn  # type: ignore[attr-defined]
        elif args.train_jsonl is not None:
            train_ds = JsonlDocumentDataset(
                args.train_jsonl,
                tokenizer,
                max_seq_len=args.max_seq_len,
                pad_token_id=pad_id,
                enforce_max_extra_assignments=DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS,
            )
            train_collate = train_ds.collate_fn  # type: ignore[attr-defined]
        else:
            raise ValueError("Provide either --train-memmap or --train-jsonl")

        val_ds: Optional[Dataset[Any]] = None
        val_collate = None
        val_mc_records: Optional[List[Dict[str, Any]]] = None
        if args.val_memmap is not None:
            val_ds = PaddedStateBenchDataset(
                args.val_memmap, max_seq_len=args.max_seq_len, pad_token_id=pad_id
            )
            val_collate = val_ds.collate_fn  # type: ignore[attr-defined]
        elif args.val_jsonl is not None:
            val_ds = JsonlDocumentDataset(
                args.val_jsonl,
                tokenizer,
                max_seq_len=args.max_seq_len,
                pad_token_id=pad_id,
                enforce_max_extra_assignments=DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS,
            )
            val_collate = val_ds.collate_fn  # type: ignore[attr-defined]
            if int(args.val_mc_limit) > 0:
                val_mc_records = val_ds.raw_records[: int(args.val_mc_limit)]  # type: ignore[attr-defined]

        # If val_memmap was used but val_jsonl was ALSO provided for MC scoring
        if val_mc_records is None and args.val_jsonl is not None and int(args.val_mc_limit) > 0:
            loaded_mc: List[Dict[str, Any]] = []
            for fp in args.val_jsonl:
                loaded_mc.extend(load_jsonl_records(fp, limit=max(1, int(args.val_mc_limit) - len(loaded_mc))))
                if len(loaded_mc) >= int(args.val_mc_limit):
                    break
            val_mc_records = loaded_mc[: int(args.val_mc_limit)]

        # P0-1 Startup Guard: never silently truncate completion tokens under `completion_only`!
        check_completion_truncation_guard(
            train_ds,
            max_seq_len=int(args.max_seq_len),
            loss_mode=str(args.loss_mode),
            allow_completion_truncation=bool(getattr(args, "allow_completion_truncation", False)),
            split_name="train",
        )
        if val_ds is not None:
            check_completion_truncation_guard(
                val_ds,
                max_seq_len=int(args.max_seq_len),
                loss_mode=str(args.loss_mode),
                allow_completion_truncation=bool(getattr(args, "allow_completion_truncation", False)),
                split_name="val",
            )

        train_lengths = get_dataset_doc_lengths(train_ds)
        train_sampler = LengthBucketBatchSampler(
            train_lengths,
            max_tokens_per_batch=int(args.max_tokens_per_batch),
            max_batch_size=int(args.max_batch_size),
            seed=int(args.seed),
            rank=rank,
            world_size=world_size,
            shuffle=True,
        )

        val_loader: Optional[DataLoader[Any]] = None
        if val_ds is not None and is_main:
            val_lengths = get_dataset_doc_lengths(val_ds)
            val_sampler = LengthBucketBatchSampler(
                val_lengths,
                max_tokens_per_batch=int(args.max_tokens_per_batch),
                max_batch_size=int(args.max_batch_size),
                seed=int(args.seed),
                rank=0,
                world_size=1,
                shuffle=False,
            )
            val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=val_collate, num_workers=0)

        # 3. Build matched iso-parameter model
        d_emb = int(args.d_emb) if (args.d_emb is not None and int(args.d_emb) > 0) else None
        model_kw: Dict[str, Any] = {
            "z_loss_weight": float(args.z_loss_weight),
            "gradient_checkpointing": bool(args.gradient_checkpointing),
        }
        if args.arch in ("hyperdelta_v26", "hyperdelta_v25_control"):
            if args.arch == "hyperdelta_v26":
                model_kw["attn_mode"] = str(args.attn_mode)
            if args.window_size is not None:
                model_kw["window_size"] = int(args.window_size)
            model_kw["delta_head_ratio"] = float(args.delta_head_ratio)
            if args.beta_max is not None:
                model_kw["beta_max"] = float(args.beta_max)
            model_kw["n_householder"] = int(getattr(args, "n_householder", 1))
            if getattr(args, "b1_bias_init", None) is not None:
                model_kw["b1_bias_init"] = float(args.b1_bias_init)
            raw_hl_arg = getattr(args, "householder_layers", None)
            if raw_hl_arg is not None and str(raw_hl_arg).strip():
                model_kw["householder_layers"] = tuple(
                    sorted(set(int(x.strip()) for x in str(raw_hl_arg).split(",") if x.strip()))
                )
            model_kw["thinking_steps"] = int(args.thinking_steps)
            model_kw["banach_contraction"] = bool(getattr(args, "banach_contraction", False))
            model_kw["use_dw_conv"] = not bool(getattr(args, "no_dw_conv", False))
            model_kw["prelude_dw_conv"] = bool(getattr(args, "prelude_dw_conv", False))
            model_kw["delta_gate_init"] = str(getattr(args, "delta_gate_init", "long_overwrite"))
            model_kw["triton_save_fp32"] = bool(getattr(args, "triton_save_fp32", False))
            if getattr(args, "n_prelude_layers", None) is not None:
                model_kw["n_prelude_layers"] = int(args.n_prelude_layers)
            if getattr(args, "n_core_layers", None) is not None:
                model_kw["n_core_layers"] = int(args.n_core_layers)
            if getattr(args, "n_coda_layers", None) is not None:
                model_kw["n_coda_layers"] = int(args.n_coda_layers)
            model_kw["input_inject_mode"] = not bool(args.no_input_inject_mode)
            model_kw["residual_core_mode"] = not bool(args.no_residual_core_mode)
            model_kw["use_lyapunov_brake"] = not bool(args.no_lyapunov_brake)
            model_kw["num_worlds"] = int(args.num_worlds)
            model_kw["delta_qkv_conv_kernel"] = int(args.delta_qkv_conv_kernel)
            model_kw["use_delta_out_gate"] = not bool(args.no_delta_out_gate)
            model_kw["chunk_size"] = int(args.chunk_size)
            if args.checkpoint_macro_tokens is not None:
                model_kw["checkpoint_macro_tokens"] = int(args.checkpoint_macro_tokens)
        elif args.arch in ("vanilla_gdn", "vanilla_gdn_pm"):
            if args.beta_max is not None:
                model_kw["beta_max"] = float(args.beta_max)
            model_kw["delta_gate_init"] = str(getattr(args, "delta_gate_init", "long_overwrite"))
            model_kw["triton_save_fp32"] = bool(getattr(args, "triton_save_fp32", False))
            model_kw["chunk_size"] = int(args.chunk_size)
            if args.checkpoint_macro_tokens is not None:
                model_kw["checkpoint_macro_tokens"] = int(args.checkpoint_macro_tokens)

        raw_model = build_matched_model(
            args.arch,
            vocab_size=vocab_size,
            target_params=int(args.target_params),
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_emb=d_emb,
            max_seq_len=int(args.max_seq_len),
            pad_token_id=pad_id,
            dropout=float(args.dropout),
            **model_kw,
        )
        raw_model.to(device)
        p_counts = count_parameters(raw_model)

        optimizer, opt_summary = build_statebench_optimizer(
            raw_model,
            optimizer_name=args.optimizer,
            lr=float(args.lr),
            muon_lr=args.muon_lr,
            weight_decay=float(args.weight_decay),
            embed_wd=float(args.embed_wd),
        )
        use_bf16 = (device.type == "cuda") and (args.dtype == "bfloat16")
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        )

        # Setup EMA (auto-enable at 0.998 when online_ema self-distillation is requested)
        sd_spec = str(getattr(args, "self_distill_teacher", "") or "").strip()
        sd_weight = float(getattr(args, "self_distill_weight", 0.0) or 0.0)
        sd_teacher_is_ema = sd_spec.lower() in ("ema", "online_ema")
        ema_decay = float(args.ema)
        if sd_teacher_is_ema and sd_weight > 0.0 and ema_decay <= 0.0:
            ema_decay = 0.998
        ema = ModelEMA(raw_model, decay=ema_decay) if ema_decay > 0.0 else None

        start_step = 0
        tokens_seen = 0
        best_val_score = float("-inf")
        if args.resume_from is not None:
            start_step, tokens_seen, best_val_score = load_resume_checkpoint(
                args.resume_from, raw_model, optimizer=optimizer, ema=ema, weights_only=bool(args.weights_only)
            )

        # Setup closed-system Self-Distillation teacher (`online_ema` or frozen Born-Again `.pt` checkpoint)
        sd_teacher: Optional[nn.Module] = None
        sd_start_frac = (
            float(args.self_distill_start_frac)
            if getattr(args, "self_distill_start_frac", None) is not None
            else (0.15 if sd_teacher_is_ema else 0.0)
        )
        sd_anneal_start = float(getattr(args, "self_distill_anneal_start", 0.85))
        sd_temp = float(getattr(args, "self_distill_temp", 2.0))
        sd_topk = int(getattr(args, "self_distill_topk", 64))
        sd_ema_sync = max(1, int(getattr(args, "self_distill_ema_sync", 50)))
        sd_every = max(1, int(getattr(args, "self_distill_every", 1)))
        sd_teacher_T: Optional[int] = (
            int(args.self_distill_teacher_T)
            if getattr(args, "self_distill_teacher_T", None) is not None
            else (int(args.thinking_steps) if isinstance(raw_model, HyperDeltaRTv26) else None)
        )
        sd_teacher_K: Optional[int] = (
            int(args.self_distill_teacher_K)
            if getattr(args, "self_distill_teacher_K", None) is not None
            else None
        )
        sd_info: Dict[str, Any] = {"mode": "none", "weight": 0.0, "lr_gated_ema": bool(args.lr_gated_ema), "ema_decay": ema_decay}
        if sd_spec and sd_weight > 0.0:
            if sd_teacher_is_ema:
                assert ema is not None
                sd_teacher = copy.deepcopy(raw_model).to(device=device, dtype=amp_dtype).eval()
                for p_t in sd_teacher.parameters():
                    p_t.requires_grad_(False)
                ema.copy_to(sd_teacher)
                sd_info = {
                    "mode": "online_ema",
                    "ema_decay": ema_decay,
                    "lr_gated_ema": bool(args.lr_gated_ema),
                    "weight": sd_weight,
                    "temp": sd_temp,
                    "topk": sd_topk,
                    "start_frac": sd_start_frac,
                    "anneal_start": sd_anneal_start,
                    "ema_sync": sd_ema_sync,
                    "teacher_T": sd_teacher_T,
                    "teacher_K": sd_teacher_K,
                    "every": sd_every,
                }
            else:
                sd_teacher, frozen_meta = _load_frozen_statebench_teacher(
                    Path(sd_spec),
                    expected_vocab_size=vocab_size,
                    device=device,
                    use_bf16=use_bf16,
                )
                sd_info = {
                    **frozen_meta,
                    "ema_decay": ema_decay,
                    "lr_gated_ema": bool(args.lr_gated_ema),
                    "weight": sd_weight,
                    "temp": sd_temp,
                    "topk": sd_topk,
                    "start_frac": sd_start_frac,
                    "anneal_start": sd_anneal_start,
                    "teacher_T": sd_teacher_T,
                    "teacher_K": sd_teacher_K,
                    "every": sd_every,
                }
        sd_ema_synced_active = False

        wrapped_model = _DDPTrainLossWrapper(raw_model)
        if is_ddp:
            # D8 fix: Wrap in `_DDPTrainLossWrapper` (plain Tensor outputs!) + `static_graph=True` for static topologies
            use_static_graph = (
                (args.train_t_mode not in ("sample", "weighted_sample"))
                and (sd_teacher is None)
                or (not isinstance(raw_model, HyperDeltaRTv26) and sd_teacher is None)
            )
            model: nn.Module = DDP(
                wrapped_model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                find_unused_parameters=False,
                static_graph=use_static_graph,
            )
        else:
            model = wrapped_model

        out_dir = Path(args.output_dir)
        log_path = out_dir / "train_log.jsonl"
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[statebench-train] arch={args.arch} params={p_counts['total']:,} "
                f"(non_emb={p_counts['non_embed']:,}, emb={p_counts['embed']:,}) "
                f"opt={args.optimizer} loss={args.loss_mode} t_mode={args.train_t_mode} "
                f"T={args.thinking_steps} device={device} world_size={world_size}",
                flush=True,
            )

        # 4. Training loop
        step = start_step
        epoch = 0
        total_steps = int(args.total_steps)
        grad_accum = max(1, int(args.grad_accum))
        curriculum_stages = parse_length_curriculum(getattr(args, "length_curriculum", ""))
        t_sample_probs: Optional[List[float]] = (
            parse_t_sample_probs(getattr(args, "t_sample_probs", ""), int(args.thinking_steps))
            if str(args.train_t_mode).strip().lower() == "weighted_sample"
            else None
        )
        active_curr_cap = resolve_curriculum_max_len(
            curriculum_stages, float(step) / float(max(1, total_steps))
        )
        train_sampler.set_max_doc_len(active_curr_cap)

        train_sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=train_collate, num_workers=0)
        data_iter = iter(loader)

        def _next_batch() -> Dict[str, torch.Tensor]:
            nonlocal epoch, loader, data_iter
            try:
                return next(data_iter)
            except StopIteration:
                epoch += 1
                train_sampler.set_epoch(epoch)
                loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=train_collate, num_workers=0)
                data_iter = iter(loader)
                return next(data_iter)

        t_window = time.perf_counter()
        toks_window = 0
        last_metrics: Dict[str, Any] = {}
        last_val_metrics: Dict[str, Any] = {}

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        while step < total_steps:
            # Synchronized ID length-curriculum stage transition across all DDP ranks
            if curriculum_stages:
                next_cap = resolve_curriculum_max_len(
                    curriculum_stages, float(step) / float(max(1, total_steps))
                )
                if train_sampler.set_max_doc_len(next_cap):
                    active_curr_cap = next_cap
                    epoch += 1
                    train_sampler.set_epoch(epoch)
                    loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=train_collate, num_workers=0)
                    data_iter = iter(loader)
                    if is_main:
                        print(
                            f"[statebench-train] step={step} length-curriculum stage -> max_doc_len<={active_curr_cap}",
                            flush=True,
                        )

            lr_mult = cosine_lr_multiplier(step, int(args.warmup_steps), total_steps, float(args.min_lr_ratio))
            for pg in optimizer.param_groups:
                pg["lr"] = float(pg["base_lr"]) * lr_mult

            cur_kd_w = (
                _compute_self_distill_weight(
                    step,
                    total_steps,
                    base_weight=sd_weight,
                    start_frac=sd_start_frac,
                    anneal_start=sd_anneal_start,
                    every=sd_every,
                )
                if sd_teacher is not None
                else 0.0
            )
            if cur_kd_w > 0.0 and sd_teacher_is_ema and sd_teacher is not None and ema is not None and not sd_ema_synced_active:
                ema.copy_to(sd_teacher)
                sd_ema_synced_active = True

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_ce = 0.0
            step_z = 0.0
            step_mid = 0.0
            step_kd = 0.0
            step_tokens_local = 0
            step_extra: Dict[str, float] = {}

            for micro in range(grad_accum):
                batch_cpu = _next_batch()
                batch = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch_cpu.items()}
                valid_toks = int((batch["labels"] != -100).sum().item())
                step_tokens_local += valid_toks

                sync_ctx = (
                    model.no_sync()  # type: ignore[operator]
                    if (is_ddp and micro < grad_accum - 1)
                    else nullcontext()
                )
                with sync_ctx:
                    loss, m_stats = compute_microbatch_loss(
                        model,
                        raw_model,
                        batch,
                        loss_mode=args.loss_mode,
                        prefix_loss_weight=float(args.prefix_loss_weight),
                        ce_chunk_tokens=int(args.ce_chunk_tokens),
                        train_t_mode=args.train_t_mode,
                        thinking_steps=int(args.thinking_steps),
                        deep_sup_weight=float(args.deep_sup_weight),
                        step_idx=step,
                        micro_idx=micro,
                        seed=int(args.seed),
                        autocast_ctx=autocast_ctx,
                        t_sample_probs=t_sample_probs,
                        sd_teacher=sd_teacher,
                        kd_weight=cur_kd_w,
                        kd_temp=sd_temp,
                        kd_topk=sd_topk,
                        kd_teacher_T=sd_teacher_T,
                        kd_teacher_K=sd_teacher_K,
                    )
                    (loss / float(grad_accum)).backward()

                step_loss += m_stats["loss"] / float(grad_accum)
                step_ce += m_stats["ce_loss"] / float(grad_accum)
                step_z += m_stats["z_loss"] / float(grad_accum)
                step_mid += m_stats["mid_ce_loss"] / float(grad_accum)
                step_kd += m_stats["kd_loss"] / float(grad_accum)
                for k_ex in ("veto_gate_mean", "veto_rate", "delta_norm_mean"):
                    if k_ex in m_stats:
                        step_extra[k_ex] = step_extra.get(k_ex, 0.0) + m_stats[k_ex] / float(grad_accum)

            if float(args.grad_clip) > 0.0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(args.grad_clip)).item())
            else:
                grad_norm = 0.0

            optimizer.step()
            if ema is not None:
                eff_lr_mult = max(float(lr_mult), 1e-4) if args.lr_gated_ema else None
                ema.update(raw_model, lr_mult=eff_lr_mult)
                if sd_teacher_is_ema and sd_teacher is not None:
                    if ((step + 1) % sd_ema_sync == 0) or (step == 0):
                        ema.copy_to(sd_teacher)

            step += 1
            step_tokens_global = step_tokens_local * world_size
            tokens_seen += step_tokens_global
            toks_window += step_tokens_global

            # Periodic ID-val evaluation (rank 0 only, synchronized via barrier)
            did_eval = False
            if int(args.eval_every) > 0 and (step % int(args.eval_every) == 0 or step == total_steps):
                if is_ddp:
                    dist.barrier()
                if is_main and (val_loader is not None or val_mc_records):
                    did_eval = True
                    eval_res = evaluate_id_validation(
                        raw_model,
                        val_loader,
                        device=device,
                        autocast_ctx=autocast_ctx,
                        ce_chunk_tokens=int(args.ce_chunk_tokens),
                        num_steps=(int(args.thinking_steps) if isinstance(raw_model, HyperDeltaRTv26) else None),
                        max_batches=int(args.eval_max_batches),
                        val_mc_records=val_mc_records,
                        tokenizer=tokenizer,
                        val_mc_joiner="\n",
                        val_mc_eval_gen=bool(args.val_mc_gen),
                        dtype=amp_dtype,
                    )
                    last_val_metrics = eval_res
                    # Higher is better: prefer ID-val MC accuracy if available, else negative comp/full loss
                    if "val_mc_acc_pct" in eval_res:
                        cur_score = float(eval_res["val_mc_acc_pct"])
                    elif "val_comp_loss" in eval_res:
                        cur_score = -float(eval_res["val_comp_loss"])
                    else:
                        cur_score = -float(eval_res.get("val_loss", 1e9))

                    if cur_score > best_val_score:
                        best_val_score = cur_score
                        save_checkpoint(
                            out_dir / "best_val.pt",
                            raw_model,
                            optimizer,
                            arch_requested=args.arch,
                            tokenizer_name=args.tokenizer,
                            step=step,
                            tokens_seen=tokens_seen,
                            best_val_score=best_val_score,
                            args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                            ema=ema,
                        )
                if is_ddp:
                    dist.barrier()

            # Periodic checkpointing
            if is_main and int(args.save_every) > 0 and (step % int(args.save_every) == 0 or step == total_steps):
                save_checkpoint(
                    out_dir / "last.pt",
                    raw_model,
                    optimizer,
                    arch_requested=args.arch,
                    tokenizer_name=args.tokenizer,
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_score=best_val_score,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    ema=ema,
                )

            # Live JSONL logging
            if is_main and (step % max(1, int(args.log_every)) == 0 or did_eval or step == total_steps):
                dt = max(1e-6, time.perf_counter() - t_window)
                tok_s = float(toks_window) / dt
                peak_vram = (
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                    if device.type == "cuda"
                    else 0.0
                )
                entry: Dict[str, Any] = {
                    "step": step,
                    "epoch": epoch,
                    "tokens_seen": tokens_seen,
                    "loss": round(step_loss, 6),
                    "ce_loss": round(step_ce, 6),
                    "z_loss": round(step_z, 6),
                    "mid_ce_loss": round(step_mid, 6),
                    "lr": round(float(args.lr) * lr_mult, 8),
                    "grad_norm": round(grad_norm, 4),
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_mb": round(peak_vram, 1),
                }
                if active_curr_cap is not None:
                    entry["curriculum_max_len"] = int(active_curr_cap)
                if sd_teacher is not None:
                    entry["kd_loss"] = round(step_kd, 6)
                    entry["cur_kd_w"] = round(cur_kd_w, 6)
                entry.update({k: round(v, 5) for k, v in step_extra.items()})
                if did_eval:
                    entry.update(last_val_metrics)
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(entry) + "\n")
                last_metrics = entry
                t_window = time.perf_counter()
                toks_window = 0

        summary: Dict[str, Any] = {
            "arch": args.arch,
            "param_counts": p_counts,
            "matched_spec": getattr(raw_model, "matched_spec", None),
            "optimizer_summary": opt_summary,
            "self_distill": sd_info,
            "final_step": step,
            "tokens_seen": tokens_seen,
            "best_val_score": best_val_score,
            "last_train_metrics": last_metrics,
            "last_val_metrics": last_val_metrics,
            "last_ckpt": str(out_dir / "last.pt"),
            "best_ckpt": str(out_dir / "best_val.pt") if (out_dir / "best_val.pt").is_file() else None,
        }
        if is_main:
            if not (out_dir / "last.pt").is_file():
                save_checkpoint(
                    out_dir / "last.pt",
                    raw_model,
                    optimizer,
                    arch_requested=args.arch,
                    tokenizer_name=args.tokenizer,
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_score=best_val_score,
                    args_dict={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    ema=ema,
                )
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        if is_ddp:
            dist.destroy_process_group()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train_statebench(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
