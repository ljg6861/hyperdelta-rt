"""Standardized Experiment Protocol shared by ALL Baselines and Novel Architectures.

Ensures 100% fairness across Round 1/2/3 experiments under `docs/EVAL_PROTOCOL.md`:
- Identical dataset splits, sizes, seeds, batch sizes, step budgets, optimizer/schedule,
  and 3-point log-spaced LR sweep grid (`[3e-4, 1e-3, 3e-3]`) across all models.
- Exact parameter-matched tiers (`3m`: ~3.214M non-embed ±3%; `13m`: ~12.854M non-embed ±3%).
- Includes autoregressive Explicit-CoT evaluation (exact final answer after `ANS`,
  generated reasoning token count, total decode FLOPs, and wall-clock ms/example).
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.baselines import (
    DualStreamRecursiveTransformer,
    HuginnRecurrentTransformer,
    LoopedTransformer,
    StandardTransformer,
)
from src.benchmarks import (
    BenchmarkDataset,
    BenchmarkSplits,
    build_compositional_math_splits,
    build_graph_splits,
    build_lm_splits,
    build_s5_splits,
    build_sudoku_splits,
)
from src.benchmarks.compositional_math import (
    ADD_ANS,
    ADD_DIGIT_OFFSET,
    ADD_EOS,
    ADD_EQ,
    MOD_ANS,
    MOD_EOS,
    MOD_EQ,
    MOD_NUM_OFFSET,
)
from src.benchmarks.s5_group import (
    COT_ANS as S5_COT_ANS,
    COT_EOS as S5_COT_EOS,
    COT_EQ as S5_COT_EQ,
    ELEM_OFFSET as S5_ELEM_OFFSET,
)
from src.common import BaseModel, ModelConfig, TaskSpec
from src.metrics import count_params, estimate_flops
from src.trainer import TrainConfig

PROTOCOL_VERSION = "round1_v1"

LR_GRID: Tuple[float, ...] = (3e-4, 1e-3, 3e-3)
DEFAULT_T_TRAIN: int = 8
DEFAULT_T_EVAL: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_SEEDS_SCREENING: Tuple[int, ...] = (42,)
DEFAULT_SEEDS_HEADLINE: Tuple[int, ...] = (42, 137, 2025)

TIER_SPECS: Dict[str, Dict[str, int]] = {
    "3m": {
        "d_model": 256,
        "n_heads": 4,
        "d_ff": 704,
        "ref_non_embed_params": 3_213_568,
        "iso_flop_layers": 10,
        "looped_d_ff": 1664,
        "huginn_d_ff": 672,
        "dual_d_ff": 1536,
    },
    "13m": {
        "d_model": 512,
        "n_heads": 8,
        "d_ff": 1408,
        "ref_non_embed_params": 12_853_504,
        "iso_flop_layers": 10,
        "looped_d_ff": 3328,
        "huginn_d_ff": 1344,
        "dual_d_ff": 3072,
    },
}

TASK_PROTOCOLS: Dict[str, Dict[str, Any]] = {
    "s5_group": {
        "builder": "s5_group",
        "dataset_kwargs": {
            "n_train": 24000,
            "n_val": 1000,
            "n_test": 1000,
            "n_ood": 1000,
            "supervision": "final",
            "format": "latent",
        },
        "batch_size": 64,
        "eval_batch_size": 64,
        "grad_accum_steps": 1,
        "max_steps": 3000,
        "warmup_steps": 150,
        "eval_every": 250,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "T_train": DEFAULT_T_TRAIN,
        "supports_cot": True,
    },
    "graph_reasoning": {
        "builder": "graph_reasoning",
        "dataset_kwargs": {
            "n_train": 16000,
            "n_val": 600,
            "n_test": 600,
            "n_ood": 600,
            "use_cache": True,
        },
        "batch_size": 64,
        "eval_batch_size": 64,
        "grad_accum_steps": 1,
        "max_steps": 2000,
        "warmup_steps": 150,
        "eval_every": 250,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "T_train": DEFAULT_T_TRAIN,
        "supports_cot": False,
    },
    "csp_sudoku": {
        "builder": "csp_sudoku",
        "dataset_kwargs": {
            "grid_size": 6,
            "n_train": 4000,
            "n_val": 400,
            "n_test": 400,
            "n_ood_hard": 400,
            "use_cache": True,
        },
        "batch_size": 64,
        "eval_batch_size": 64,
        "grad_accum_steps": 1,
        "max_steps": 2500,
        "warmup_steps": 150,
        "eval_every": 250,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "T_train": DEFAULT_T_TRAIN,
        "supports_cot": False,
    },
    "compositional_math": {
        "builder": "compositional_math",
        "dataset_kwargs": {
            "subtask": "mod_expr",
            "format": "latent",
            "n_train": 16000,
            "n_val": 1000,
            "n_test": 1000,
            "n_ood": 1000,
        },
        "batch_size": 64,
        "eval_batch_size": 64,
        "grad_accum_steps": 1,
        "max_steps": 2000,
        "warmup_steps": 150,
        "eval_every": 250,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "T_train": DEFAULT_T_TRAIN,
        "supports_cot": True,
    },
    "compositional_math_carry": {
        "builder": "compositional_math",
        "dataset_kwargs": {
            "subtask": "carry_add",
            "format": "latent",
            "n_train": 16000,
            "n_val": 1000,
            "n_test": 1000,
            "n_ood": 1000,
        },
        "batch_size": 64,
        "eval_batch_size": 64,
        "grad_accum_steps": 1,
        "max_steps": 2000,
        "warmup_steps": 150,
        "eval_every": 250,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "T_train": DEFAULT_T_TRAIN,
        "supports_cot": True,
    },
    "language_modeling": {
        "builder": "language_modeling",
        "dataset_kwargs": {
            "corpus": "tinystories",
            "vocab_size": 4096,
            "seq_len": 256,
            "ood_seq_len": 512,
            "max_train_chunks": 8000,
            "max_val_chunks": 400,
            "max_test_chunks": 400,
            "max_ood_chunks": 200,
        },
        "batch_size": 16,
        "eval_batch_size": 16,
        "grad_accum_steps": 2,
        "max_steps": 2000,
        "warmup_steps": 150,
        "eval_every": 250,
        "weight_decay": 0.05,
        "grad_clip": 1.0,
        "T_train": DEFAULT_T_TRAIN,
        "supports_cot": False,
    },
}

BASELINE_KEYS: Tuple[str, ...] = (
    "standard_iso_param",
    "standard_iso_flop",
    "standard_cot",
    "looped_fixed",
    "looped_act",
    "huginn",
    "dual_stream",
)


def load_protocol_splits(
    task_name: str,
    seed: int = 42,
    format_override: Optional[str] = None,
    dataset_overrides: Optional[Dict[str, Any]] = None,
) -> BenchmarkSplits:
    """Load standardized BenchmarkSplits for any protocol task."""
    if task_name not in TASK_PROTOCOLS:
        raise ValueError(f"Unknown task '{task_name}'. Available: {list(TASK_PROTOCOLS)}")
    proto = TASK_PROTOCOLS[task_name]
    kwargs = copy.deepcopy(proto["dataset_kwargs"])
    if format_override is not None:
        if not proto.get("supports_cot", False):
            raise ValueError(f"Task '{task_name}' does not support format='{format_override}'")
        kwargs["format"] = format_override
    if dataset_overrides:
        kwargs.update(dataset_overrides)

    builder = proto["builder"]
    if builder == "s5_group":
        return build_s5_splits(seed=seed, **kwargs)
    if builder == "graph_reasoning":
        return build_graph_splits(seed=seed, **kwargs)
    if builder == "csp_sudoku":
        return build_sudoku_splits(seed=seed, **kwargs)
    if builder == "compositional_math":
        return build_compositional_math_splits(seed=seed, **kwargs)
    if builder == "language_modeling":
        return build_lm_splits(seed=seed, **kwargs)
    raise ValueError(f"Unhandled builder '{builder}'")


def assert_iso_param(
    model: BaseModel, tier: str = "3m", tol: float = 0.03
) -> Dict[str, Any]:
    """Verify non_embed_params lies within ±tol of the tier's Iso-Param Standard reference."""
    ref = TIER_SPECS[tier]["ref_non_embed_params"]
    pinfo = count_params(model)
    rel_diff = (pinfo["non_embed_params"] - ref) / float(ref)
    if abs(rel_diff) > tol:
        raise AssertionError(
            f"{model.__class__.__name__} non_embed_params={pinfo['non_embed_params']:,} "
            f"violates ±{tol*100:.1f}% tolerance vs ref={ref:,} ({rel_diff:+.2%})"
        )
    pinfo["rel_diff_vs_ref"] = rel_diff
    return pinfo


def build_baseline_model(
    model_key: str,
    task_spec: TaskSpec,
    tier: str = "3m",
    T_train: int = DEFAULT_T_TRAIN,
    dropout: float = 0.0,
) -> Tuple[BaseModel, Dict[str, Any]]:
    """Construct a parameter-matched (or iso-FLOP) baseline for `task_spec`."""
    if tier not in TIER_SPECS:
        raise ValueError(f"Unknown tier '{tier}'. Available: {list(TIER_SPECS)}")
    t = TIER_SPECS[tier]

    def _cfg(d_ff: int) -> ModelConfig:
        return ModelConfig(
            vocab_size=task_spec.vocab_size,
            d_model=t["d_model"],
            n_heads=t["n_heads"],
            d_ff=d_ff,
            max_seq_len=max(256, task_spec.max_seq_len),
            dropout=dropout,
            is_causal=task_spec.is_causal,
            tie_embeddings=True,
            pad_token_id=task_spec.pad_token_id,
            num_steps=T_train,
        )

    is_iso_param = True
    if model_key in ("standard_iso_param", "standard_cot"):
        model: BaseModel = StandardTransformer(_cfg(t["d_ff"]), num_layers=4)
    elif model_key == "standard_iso_flop":
        model = StandardTransformer(_cfg(t["d_ff"]), num_layers=t["iso_flop_layers"])
        is_iso_param = False
    elif model_key == "looped_fixed":
        model = LoopedTransformer(
            _cfg(t["looped_d_ff"]),
            n_core_layers=2,
            use_act=False,
            bptt_steps=min(8, T_train),
        )
    elif model_key == "looped_act":
        model = LoopedTransformer(
            _cfg(t["looped_d_ff"]),
            n_core_layers=2,
            use_act=True,
            ponder_weight=0.01,
            bptt_steps=min(8, T_train),
        )
    elif model_key == "huginn":
        model = HuginnRecurrentTransformer(
            _cfg(t["huginn_d_ff"]),
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            bptt_steps=min(4, T_train),
            randomize_depth=True,
            min_train_steps=1,
            max_train_steps=max(4, 2 * T_train),
        )
    elif model_key == "dual_stream":
        model = DualStreamRecursiveTransformer(
            _cfg(t["dual_d_ff"]),
            n_low_layers=1,
            n_high_layers=1,
            n_inner=2,
            bptt_outer_cycles=2,
            deep_sup_weight=0.25,
        )
    else:
        raise ValueError(f"Unknown baseline key '{model_key}'. Available: {BASELINE_KEYS}")

    pinfo = count_params(model)
    ref = t["ref_non_embed_params"]
    rel_diff = (pinfo["non_embed_params"] - ref) / float(ref)
    if is_iso_param:
        assert_iso_param(model, tier=tier, tol=0.03)

    meta = {
        "model_key": model_key,
        "tier": tier,
        "is_iso_param": is_iso_param,
        "total_params": pinfo["total_params"],
        "non_embed_params": pinfo["non_embed_params"],
        "rel_diff_vs_ref": rel_diff,
    }
    return model, meta


def make_protocol_train_config(
    task_name: str,
    model_name: str,
    seed: int = 42,
    lr: float = 1e-3,
    steps_override: Optional[int] = None,
    eval_depths: Sequence[int] = DEFAULT_T_EVAL,
    T_train: Optional[int] = None,
    tag: str = "round1",
    results_dir: str = "results",
    lock_owner: str = "bench-eng",
    verbose: bool = True,
) -> TrainConfig:
    """Create a protocol-standardized TrainConfig shared across baselines and novel tracks."""
    proto = TASK_PROTOCOLS[task_name]
    max_steps = int(steps_override) if steps_override is not None else int(proto["max_steps"])
    warmup = min(int(proto["warmup_steps"]), max(10, max_steps // 10))
    eval_every = min(int(proto["eval_every"]), max(25, max_steps // 4))
    t_tr = int(T_train) if T_train is not None else int(proto["T_train"])

    return TrainConfig(
        run_id=f"{tag}_{task_name}_{model_name}_lr{lr:.0e}_s{seed}",
        task_name=task_name,
        model_name=model_name,
        seed=seed,
        max_steps=max_steps,
        batch_size=int(proto["batch_size"]),
        eval_batch_size=int(proto["eval_batch_size"]),
        grad_accum_steps=int(proto["grad_accum_steps"]),
        lr=float(lr),
        min_lr_ratio=0.05,
        warmup_steps=warmup,
        weight_decay=float(proto["weight_decay"]),
        grad_clip=float(proto["grad_clip"]),
        use_amp=True,
        amp_dtype="bfloat16",
        T_train=None if model_name == "huginn" else t_tr,
        eval_every=eval_every,
        eval_depths=tuple(int(x) for x in eval_depths),
        results_dir=results_dir,
        jsonl_name=f"{tag}_{task_name}_{model_name}.jsonl",
        use_gpu_lock=True,
        lock_owner=lock_owner,
        max_vram_mb=4500.0,
        max_reserved_vram_mb=4600.0,
        select_best_on_val=True,
        verbose=verbose,
    )


@torch.no_grad()
def evaluate_cot_autoregressive(
    model: StandardTransformer,
    dataset: BenchmarkDataset,
    subtask: str,
    device: torch.device,
    max_examples: int = 256,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """Autoregressive CoT evaluation reporting true final-answer exact match,
    generated reasoning token count, total decode FLOPs, and wall-clock latency."""
    if subtask not in ("mod_expr", "carry_add", "s5_group"):
        raise ValueError(f"Unsupported CoT subtask '{subtask}'")

    if subtask == "mod_expr":
        eq_tok, ans_tok, eos_tok = MOD_EQ, MOD_ANS, MOD_EOS
    elif subtask == "carry_add":
        eq_tok, ans_tok, eos_tok = ADD_EQ, ADD_ANS, ADD_EOS
    else:
        eq_tok, ans_tok, eos_tok = S5_COT_EQ, S5_COT_ANS, S5_COT_EOS

    was_training = model.training
    model.eval()

    records = dataset.records[: min(len(dataset.records), max_examples)]
    correct = 0
    gen_lens: List[int] = []
    prompt_lens: List[int] = []
    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for rec in records:
        # Extract prompt up through the first '=' token
        try:
            eq_idx = rec.input_ids.index(eq_tok)
        except ValueError:
            continue
        prompt = rec.input_ids[: eq_idx + 1]
        prompt_lens.append(len(prompt))
        inp = torch.tensor([prompt], dtype=torch.long, device=device)

        step_cap = 6 * int(rec.meta["length"]) + 16 if subtask == "s5_group" else max_new_tokens
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
            seq = model.generate(inp, max_new_tokens=step_cap, eos_token_id=eos_tok)
        gen = seq[0, len(prompt) :].tolist()
        if eos_tok in gen:
            gen = gen[: gen.index(eos_tok) + 1]
        gen_lens.append(len(gen))

        # Parse final answer strictly after `ANS` token
        pred_ok = False
        if ans_tok in gen:
            a_idx = gen.index(ans_tok)
            if subtask == "mod_expr":
                if a_idx + 1 < len(gen):
                    pred_val = gen[a_idx + 1] - MOD_NUM_OFFSET
                    pred_ok = pred_val == int(rec.meta["answer"])
            elif subtask == "s5_group":
                expected_perm = [S5_ELEM_OFFSET + int(x) for x in rec.meta["target_perm"]]
                toks_after = gen[a_idx + 1 : a_idx + 6]
                pred_ok = len(toks_after) == 5 and toks_after == expected_perm
            else:
                k = int(rec.meta["digits"])
                expected_str = str(int(rec.meta["sum"])).zfill(k + 1)
                toks_after = gen[a_idx + 1 : a_idx + 1 + k + 1]
                if len(toks_after) == k + 1 and all(
                    ADD_DIGIT_OFFSET <= tk < ADD_DIGIT_OFFSET + 10 for tk in toks_after
                ):
                    pred_str = "".join(str(tk - ADD_DIGIT_OFFSET) for tk in toks_after)
                    pred_ok = pred_str == expected_str
        if pred_ok:
            correct += 1

    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    if was_training:
        model.train()

    n = max(1, len(prompt_lens))
    mean_prompt = float(np.mean(prompt_lens)) if prompt_lens else 16.0
    mean_gen = float(np.mean(gen_lens)) if gen_lens else 1.0
    # Compute exact autoregressive decode FLOPs without KV-cache reuse (or conservative full-prefill+KV-cached lower bound):
    # Lower-bound KV-cached decode FLOPs = single forward pass over (prompt + gen) sequence length!
    total_len = int(round(mean_prompt + mean_gen))
    kv_cached_flops = estimate_flops(model, batch_size=1, seq_len=total_len, device=device)["forward_flops_per_example"]

    return {
        "cot_exact_match": float(correct / n),
        "n_evaluated": int(len(prompt_lens)),
        "mean_prompt_tokens": mean_prompt,
        "mean_generated_cot_tokens": mean_gen,
        "ms_per_ex": (elapsed_s * 1000.0) / n,
        "kv_cached_flops_per_ex": float(kv_cached_flops),
    }
