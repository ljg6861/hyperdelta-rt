"""CPU Smoke Tests for `experiments/statebench/train_statebench.py` (0 MB Local GPU VRAM).

Run strictly on CPU:
    $env:CUDA_VISIBLE_DEVICES="-1"; pytest experiments/statebench/tests/test_trainer_smoke.py -v
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.statebench.baselines import (
    StateBenchTransformer,
    StateBenchTransformerConfig,
    VanillaGDN,
    VanillaGDNConfig,
)
from experiments.statebench.data_pipeline import (
    ByteLevelTestTokenizer,
    LeakageError,
    build_tokenized_memmap,
)
from experiments.babylm_v2.train_v2 import ModelEMA
from experiments.statebench.train_statebench import (
    LengthBucketBatchSampler,
    _DDPTrainLossWrapper,
    _compute_masked_self_distill_kl,
    _compute_self_distill_weight,
    _extract_teacher_topk_targets,
    build_arg_parser,
    check_completion_truncation_guard,
    load_resume_checkpoint,
    parse_length_curriculum,
    parse_t_sample_probs,
    resolve_curriculum_max_len,
    sample_weighted_thinking_steps,
    save_checkpoint,
    train_statebench,
)
from src.models.hyper_delta_v26 import HyperDeltaRTv26, HyperDeltaV26Config


def _make_synthetic_statebench_jsonl(path: Path, n_rows: int = 16, extra_assignments: int = 16) -> Path:
    """Create tiny valid integer-code-modular StateBench JSONL rows (zero network, instant)."""
    rows: List[Dict[str, Any]] = []
    for i in range(n_rows):
        a = (i * 7 + 3) % 100
        b = (i * 11 + 5) % 100
        tmp = a
        # Add variable length prefix to exercise length-bucketed dynamic batching
        reps = 2 + (i % 5) * 3
        ops = [f"a <- {a};", f"b <- {b};", f"TMP <- {tmp};"]
        for r in range(reps):
            ops.append(f"TMP <- a; a <- b; b <- TMP;")
            a, b = b, a
            tmp = b
        prefix = " ".join(ops)
        gold = f"a ?= {a}; b ?= {b}; TMP ?= {tmp};"
        distractors = [
            f"a ?= {(a + 1) % 100}; b ?= {b}; TMP ?= {tmp};",
            f"a ?= {a}; b ?= {(b + 1) % 100}; TMP ?= {tmp};",
            f"a ?= {(a + 2) % 100}; b ?= {(b + 2) % 100}; TMP ?= {tmp};",
            f"a ?= {b}; b ?= {a}; TMP ?= {tmp};",
        ]
        choices = [gold] + distractors
        rows.append(
            {
                "example_id": f"ex_{i}",
                "instance_id": f"inst_{i}",
                "source_instance_id": f"src_{i}",
                "formatter": "integer-code-modular",
                "complexity": "periodic",
                "prefix": prefix,
                "completion": gold,
                "choices": choices,
                "correct_choice_index": 0,
                "num_variables": 2,
                "num_values": 100,
                "num_assignments": 3 + extra_assignments,
                "num_extra_assignments": extra_assignments,
                "surface_variables": ["a", "b", "TMP"],
                "temporary_variable": "TMP",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def _reconstruct_from_ckpt(ckpt_path: Path) -> torch.nn.Module:
    """Reconstruct model identically to `evaluator.load_statebench_checkpoint` (without HF tokenizer download)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    cfg = ckpt["config"]
    if arch in ("hyperdelta_v26", "hyperdelta_v25_control"):
        m: torch.nn.Module = HyperDeltaRTv26(HyperDeltaV26Config.from_dict(dict(cfg)))
    elif arch == "vanilla_gdn":
        m = VanillaGDN(VanillaGDNConfig(**dict(cfg)))
    elif arch == "standard_transformer":
        m = StateBenchTransformer(StateBenchTransformerConfig(**dict(cfg)))
    else:
        raise AssertionError(f"Unexpected canonical arch {arch}")
    m.load_state_dict(ckpt["state_dict"], strict=True)
    return m


def test_trainer_cpu_only_guard() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        assert not torch.cuda.is_available()


@pytest.mark.parametrize(
    "case_name,cli_extra",
    [
        (
            "standard_transformer_adamw",
            [
                "--arch", "standard_transformer",
                "--optimizer", "adamw",
                "--loss-mode", "full_lm",
                "--d-emb", "0",
            ],
        ),
        (
            "vanilla_gdn_pm_muon",
            [
                "--arch", "vanilla_gdn_pm",
                "--optimizer", "muon_adamw",
                "--loss-mode", "completion_only",
                "--d-emb", "0",
            ],
        ),
        (
            "hyperdelta_v26_deep_sup_d_emb",
            [
                "--arch", "hyperdelta_v26",
                "--attn-mode", "horizon_split",
                "--window-size", "16",
                "--thinking-steps", "2",
                "--train-t-mode", "deep_supervision",
                "--deep-sup-weight", "0.3",
                "--optimizer", "muon_adamw",
                "--loss-mode", "completion_weighted",
                "--prefix-loss-weight", "0.1",
                "--d-emb", "32",
                "--ema", "0.99",
                "--lr-gated-ema",
            ],
        ),
        (
            "hyperdelta_v26_delta_veto_sample_t",
            [
                "--arch", "hyperdelta_v26",
                "--attn-mode", "delta_veto",
                "--window-size", "64",
                "--thinking-steps", "2",
                "--train-t-mode", "sample",
                "--optimizer", "adamw",
                "--loss-mode", "full_lm",
                "--d-emb", "32",
            ],
        ),
    ],
)
def test_trainer_2steps_checkpoint_and_resume(tmp_path: Path, case_name: str, cli_extra: List[str]) -> None:
    """Verify 2 training steps, ID-val MC + loss eval, checkpoint save/reload, and resume on CPU."""
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "train.jsonl", n_rows=16, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "val.jsonl", n_rows=6, extra_assignments=16)
    out_dir = tmp_path / case_name

    base_argv = [
        "--train-jsonl", str(train_jsonl),
        "--val-jsonl", str(val_jsonl),
        "--val-mc-limit", "4",
        "--tokenizer", "byte_test",
        "--vocab-size", "258",
        "--target-params", "400000",
        "--d-model", "64",
        "--n-heads", "4",
        "--n-layers", "4",
        "--chunk-size", "16",
        "--ce-chunk-tokens", "32",
        "--max-tokens-per-batch", "512",
        "--max-batch-size", "4",
        "--total-steps", "2",
        "--warmup-steps", "1",
        "--eval-every", "2",
        "--save-every", "2",
        "--log-every", "1",
        "--device", "cpu",
        "--dtype", "float32",
        "--seed", "42",
        "--output-dir", str(out_dir),
    ] + cli_extra

    parser = build_arg_parser()
    args = parser.parse_args(base_argv)
    summary = train_statebench(args)

    assert summary["final_step"] == 2
    assert summary["tokens_seen"] > 0
    assert (out_dir / "last.pt").is_file()
    assert (out_dir / "best_val.pt").is_file()
    assert (out_dir / "train_log.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()

    # Verify JSONL logs contain finite metrics (and veto stats for delta_veto!)
    log_rows = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(log_rows) >= 2
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in log_rows)
    assert "val_loss" in log_rows[-1] and "val_mc_acc_pct" in log_rows[-1]
    if "delta_veto" in case_name:
        assert "veto_gate_mean" in log_rows[-1] and "veto_rate" in log_rows[-1]
    if "deep_sup" in case_name:
        assert log_rows[-1]["mid_ce_loss"] > 0.0

    # Verify evaluator-style checkpoint reconstruction works identically
    reloaded = _reconstruct_from_ckpt(out_dir / "best_val.pt")
    reloaded.eval()
    with torch.no_grad():
        probe = torch.randint(0, 256, (1, 16))
        out = reloaded(probe)
        assert out.logits.shape == (1, 16, 258)
        assert torch.isfinite(out.logits).all()

    # Verify exact full resume (step 2 -> step 3) AND weights-only warm-start
    resume_args = parser.parse_args(
        base_argv + ["--total-steps", "3", "--resume-from", str(out_dir / "last.pt")]
    )
    resume_summary = train_statebench(resume_args)
    assert resume_summary["final_step"] == 3
    assert resume_summary["tokens_seen"] > summary["tokens_seen"]

    ft_dir = tmp_path / f"{case_name}_ft"
    ft_args = parser.parse_args(
        [a if a != str(out_dir) else str(ft_dir) for a in base_argv]
        + ["--total-steps", "1", "--eval-every", "1", "--save-every", "1", "--resume-from", str(out_dir / "best_val.pt"), "--weights-only"]
    )
    ft_summary = train_statebench(ft_args)
    assert ft_summary["final_step"] == 1


def test_memmap_length_bucket_sampler_and_ool_val_guard(tmp_path: Path) -> None:
    """Verify memmap single-doc training, DDP-balanced LengthBucketBatchSampler, and OOL val LeakageError."""
    tok = ByteLevelTestTokenizer()
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "m_train.jsonl", n_rows=20, extra_assignments=16)
    mem_prefix = tmp_path / "mem" / "train"
    build_tokenized_memmap(train_jsonl, mem_prefix, tok)

    # 1. Verify LengthBucketBatchSampler balances ranks identically in DDP simulation
    lengths = [64 + (i % 7) * 32 for i in range(40)]
    s0 = LengthBucketBatchSampler(lengths, max_tokens_per_batch=512, max_batch_size=8, rank=0, world_size=2)
    s1 = LengthBucketBatchSampler(lengths, max_tokens_per_batch=512, max_batch_size=8, rank=1, world_size=2)
    b0, b1 = list(s0), list(s1)
    assert len(b0) == len(b1) and len(b0) > 0
    # Zero overlap between rank 0 and rank 1 document indices
    flat0 = {idx for batch in b0 for idx in batch}
    flat1 = {idx for batch in b1 for idx in batch}
    assert flat0.isdisjoint(flat1)

    # 2. Verify memmap training runs cleanly
    parser = build_arg_parser()
    out_dir = tmp_path / "mem_run"
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--train-memmap", str(mem_prefix),
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--n-layers", "4",
            "--d-emb", "0",
            "--chunk-size", "16",
            "--total-steps", "2",
            "--eval-every", "0",
            "--save-every", "2",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 2

    # 3. Verify OOL validation record (num_extra_assignments=512 > 256) is strictly blocked!
    ool_val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "ool_val.jsonl", n_rows=4, extra_assignments=512)
    bad_args = parser.parse_args(
        [
            "--arch", "standard_transformer",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(ool_val_jsonl),
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--n-layers", "4",
            "--d-emb", "0",
            "--total-steps", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(tmp_path / "bad_run"),
        ]
    )
    with pytest.raises(LeakageError):
        train_statebench(bad_args)


def test_d7_d8_k2_val_and_grad_ckpt_deep_supervision(tmp_path: Path) -> None:
    """D7 + D8 regressions: K=2 eval runs entropy mixing (not skip_lm_head), and deep_supervision + grad_ckpt works cleanly."""
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "t.jsonl", n_rows=12, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v.jsonl", n_rows=4, extra_assignments=16)
    out_dir = tmp_path / "d7_d8"

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "horizon_split",
            "--window-size", "16",
            "--thinking-steps", "2",
            "--num-worlds", "2",
            "--train-t-mode", "deep_supervision",
            "--gradient-checkpointing",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "400000",
            "--d-model", "64",
            "--n-heads", "4",
            "--n-layers", "4",
            "--d-emb", "32",
            "--chunk-size", "16",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "2",
            "--eval-every", "2",
            "--save-every", "2",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 2
    assert "val_loss" in res["last_val_metrics"] and torch.isfinite(torch.tensor(res["last_val_metrics"]["val_loss"]))
    assert "val_comp_loss" in res["last_val_metrics"]
    assert res["last_train_metrics"]["mid_ce_loss"] > 0.0


def _ddp_d8_worker(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from experiments.statebench.train_statebench import _DDPTrainLossWrapper

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    dist.init_process_group(backend="gloo", init_method=f"file:///{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(42)
        cfg = HyperDeltaV26Config(
            vocab_size=64,
            d_model=64,
            d_emb=32,
            n_heads=4,
            d_ff=128,
            n_prelude_layers=1,
            n_core_layers=2,
            n_coda_layers=1,
            attn_mode="horizon_split",
            window_size=16,
            chunk_size=16,
            thinking_steps=2,
            gradient_checkpointing=True,
        )
        raw = HyperDeltaRTv26(cfg)
        ddp = DDP(_DDPTrainLossWrapper(raw), find_unused_parameters=False, static_graph=True)
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
        for step in range(2):
            opt.zero_grad()
            torch.manual_seed(200 + step * 10 + rank)
            ids = torch.randint(0, 64, (2, 20))
            tgt = torch.randint(0, 64, (2, 20))
            am = torch.ones((2, 20), dtype=torch.bool)
            loss, _, _, mid, _, _ = ddp(
                ids,
                tgt,
                None,
                am,
                use_skip_head=True,
                ce_chunk_tokens=16,
                num_steps=2,
                do_deep_sup=True,
                t_mid_idx=0,
                deep_sup_weight=0.3,
            )
            assert float(mid.item()) > 0.0
            loss.backward()
            opt.step()
        for pname, p in raw.named_parameters():
            w_local = p.detach().clone()
            w_list = [torch.zeros_like(w_local) for _ in range(world_size)]
            dist.all_gather(w_list, w_local)
            max_diff = float((w_list[0] - w_list[1]).abs().max().item())
            assert max_diff <= 1e-6, f"DDP rank weight divergence on {pname}: {max_diff}"
    finally:
        dist.destroy_process_group()


def test_d8_real_2rank_ddp_deep_supervision_grad_ckpt(tmp_path: Path) -> None:
    """D8 end-to-end proof: real 2-rank CPU gloo DDP with deep_supervision + grad_ckpt + d_emb keeps ALL weights bit-synced."""
    import torch.multiprocessing as mp

    init_file = str(tmp_path / "ddp_init").replace("\\", "/")
    mp.spawn(_ddp_d8_worker, args=(2, init_file), nprocs=2, join=True)


def test_length_curriculum_stages_sampler_and_trainer_e2e(tmp_path: Path) -> None:
    """Verify --length-curriculum parser, ID-only DDP-safe sampler filtering, and multi-stage trainer switch."""
    stages = parse_length_curriculum("0.15:400,0.35:800,1.0:999999")
    assert stages == [(0.15, 400), (0.35, 800), (1.0, 999999)]
    assert resolve_curriculum_max_len(stages, 0.0) == 400
    assert resolve_curriculum_max_len(stages, 0.149) == 400
    assert resolve_curriculum_max_len(stages, 0.15) == 800
    assert resolve_curriculum_max_len(stages, 0.35) == 999999
    assert resolve_curriculum_max_len(stages, 1.0) == 999999
    assert parse_length_curriculum("") == []

    # Sampler strictly respects max_doc_len_filter and maintains exact DDP rank balance
    lengths = [100, 150, 200, 250, 500, 600, 700, 900, 1100, 1200] * 4
    s0 = LengthBucketBatchSampler(lengths, max_tokens_per_batch=600, max_batch_size=4, rank=0, world_size=2, max_doc_len_filter=300)
    s1 = LengthBucketBatchSampler(lengths, max_tokens_per_batch=600, max_batch_size=4, rank=1, world_size=2, max_doc_len_filter=300)
    b0, b1 = list(s0), list(s1)
    assert len(b0) == len(b1) and len(b0) > 0
    for idx in [i for b in (b0 + b1) for i in b]:
        assert lengths[idx] <= 300

    # End-to-end 4-step trainer run switching across 2 curriculum stages with v2.6.1 defaults + d_emb=0
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "curr_train.jsonl", n_rows=20, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "curr_val.jsonl", n_rows=4, extra_assignments=16)
    out_dir = tmp_path / "curr_run"
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--delta-qkv-conv-kernel", "4",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--n-layers", "4",
            "--chunk-size", "16",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--length-curriculum", "0.5:220,1.0:999999",
            "--total-steps", "4",
            "--warmup-steps", "1",
            "--eval-every", "4",
            "--save-every", "4",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 4
    rows = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    caps = [r.get("curriculum_max_len") for r in rows]
    assert 220 in caps and 999999 in caps, f"Expected curriculum transition 220 -> 999999, got {caps}"
    reloaded = _reconstruct_from_ckpt(out_dir / "best_val.pt")
    assert isinstance(reloaded, HyperDeltaRTv26)
    assert reloaded.delta_qkv_conv_kernel == 4 and reloaded.use_delta_out_gate is True


def test_weighted_sample_t_mode_and_delta_head_ratio_trainer(tmp_path: Path) -> None:
    """Verify v2.6.3 --train-t-mode weighted_sample, --t-sample-probs, and --delta-head-ratio 0.75 end-to-end."""
    probs = parse_t_sample_probs("0.1,0.2,0.3,0.4", 4)
    assert pytest.approx(probs) == [0.1, 0.2, 0.3, 0.4]
    assert pytest.approx(parse_t_sample_probs("", 4)) == [0.1, 0.2, 0.3, 0.4]

    # Deterministic across calls (rank-synchronized in DDP) & skewed toward larger T
    draws = [sample_weighted_thinking_steps(probs, seed=42, step_idx=s, micro_idx=0) for s in range(1000)]
    draws_again = [sample_weighted_thinking_steps(probs, seed=42, step_idx=s, micro_idx=0) for s in range(1000)]
    assert draws == draws_again
    assert set(draws) == {1, 2, 3, 4}
    assert draws.count(4) > draws.count(1) * 2

    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "ws_train.jsonl", n_rows=16, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "ws_val.jsonl", n_rows=4, extra_assignments=16)
    out_dir = tmp_path / "ws_run"
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "horizon_split",
            "--window-size", "16",
            "--delta-head-ratio", "0.75",
            "--thinking-steps", "4",
            "--train-t-mode", "weighted_sample",
            "--t-sample-probs", "0.1,0.2,0.3,0.4",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--n-layers", "4",
            "--chunk-size", "16",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "4",
            "--warmup-steps", "1",
            "--eval-every", "4",
            "--save-every", "4",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 4
    reloaded = _reconstruct_from_ckpt(out_dir / "best_val.pt")
    assert isinstance(reloaded, HyperDeltaRTv26)
    assert reloaded.input_inject_mode is True
    assert reloaded.core_blocks[0].h_delta == 3 and reloaded.core_blocks[0].h_attn == 1


def test_self_distill_online_ema_lr_gated_and_frozen_teacher(tmp_path: Path) -> None:
    """Verify #132 port: masked completion-only KL, schedule, online_ema + lr_gated_ema + deep-T teacher, and frozen .pt teacher."""
    # 1. Exact masked KL unit checks (prefix invariance, zero-mask safety, topk & full-vocab parity)
    torch.manual_seed(1320)
    B, N, V = 2, 16, 128
    s_log = torch.randn(B, N, V, requires_grad=True)
    t_log = torch.randn(B, N, V)
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[:, -4:] = True

    # Prefix perturbation MUST NOT change masked completion-only KL at all!
    kl_a = _compute_masked_self_distill_kl(s_log, t_log, mask=mask, temperature=2.0, topk=32)
    t_log_dirty = t_log.clone()
    t_log_dirty[:, :-4] = 999.0
    kl_b = _compute_masked_self_distill_kl(s_log, t_log_dirty, mask=mask, temperature=2.0, topk=32)
    assert torch.isfinite(kl_a) and float(kl_a.item()) > 0.0
    assert torch.allclose(kl_a, kl_b, atol=1e-6)
    # Pre-gathered [M, V] path matches [B, N, V] + mask path identically
    kl_g = _compute_masked_self_distill_kl(s_log[mask], t_log[mask], mask=None, temperature=2.0, topk=32)
    assert torch.allclose(kl_a, kl_g, atol=1e-6)
    # Full-vocab chunked path works cleanly & zero-mask returns 0 without NaN
    kl_full = _compute_masked_self_distill_kl(s_log, t_log, mask=mask, temperature=2.0, topk=0, chunk_tokens=3)
    assert torch.isfinite(kl_full) and float(kl_full.item()) > 0.0
    kl_empty = _compute_masked_self_distill_kl(s_log, t_log, mask=torch.zeros_like(mask), temperature=2.0, topk=32)
    assert torch.isfinite(kl_empty) and float(kl_empty.item()) == 0.0
    kl_a.backward()
    assert s_log.grad is not None and torch.isfinite(s_log.grad).all()
    assert float(s_log.grad[:, :-4].abs().max().item()) == 0.0  # Zero prefix grad!
    assert float(s_log.grad[:, -4:].abs().max().item()) > 0.0  # Non-zero completion grad!

    # 2. Schedule checks (start_frac, anneal_start, every)
    assert _compute_self_distill_weight(10, 100, base_weight=0.5, start_frac=0.15, anneal_start=0.85) == 0.0
    assert _compute_self_distill_weight(20, 100, base_weight=0.5, start_frac=0.15, anneal_start=0.85) == pytest.approx(0.5)
    assert _compute_self_distill_weight(21, 100, base_weight=0.5, start_frac=0.15, anneal_start=0.85, every=2) == 0.0
    assert _compute_self_distill_weight(92, 100, base_weight=0.5, start_frac=0.15, anneal_start=0.85) < 0.3

    # 3. End-to-end online_ema + lr_gated_ema + completion_only + deep-T teacher (teacher_T=4 -> student T in 1..4)
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "sd_train.jsonl", n_rows=16, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "sd_val.jsonl", n_rows=4, extra_assignments=16)
    out_ema = tmp_path / "sd_online_ema"
    parser = build_arg_parser()
    args_ema = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--thinking-steps", "4",
            "--train-t-mode", "weighted_sample",
            "--t-sample-probs", "0.1,0.2,0.3,0.4",
            "--loss-mode", "completion_only",
            "--lr-gated-ema",
            "--self-distill-teacher", "ema",
            "--self-distill-weight", "0.25",
            "--self-distill-temp", "2.0",
            "--self-distill-topk", "32",
            "--self-distill-start-frac", "0.25",
            "--self-distill-anneal-start", "0.75",
            "--self-distill-ema-sync", "2",
            "--self-distill-teacher-T", "4",
            "--self-distill-every", "1",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--n-layers", "4",
            "--chunk-size", "16",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "4",
            "--warmup-steps", "1",
            "--eval-every", "4",
            "--save-every", "4",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_ema),
        ]
    )
    res_ema = train_statebench(args_ema)
    assert res_ema["final_step"] == 4
    assert res_ema["self_distill"]["mode"] == "online_ema"
    assert res_ema["self_distill"]["ema_decay"] == pytest.approx(0.998)
    assert res_ema["self_distill"]["lr_gated_ema"] is True
    assert res_ema["self_distill"]["teacher_T"] == 4
    ema_rows = [json.loads(line) for line in (out_ema / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert ema_rows[0]["cur_kd_w"] == 0.0  # step 0 < start_frac 0.25
    assert any(r["cur_kd_w"] > 0.0 and torch.isfinite(torch.tensor(r["kd_loss"])) for r in ema_rows[1:])
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in ema_rows)

    # 4. End-to-end Frozen Born-Again `.pt` checkpoint teacher (from round 1 best_val.pt, start_frac=0.0 default)
    out_frozen = tmp_path / "sd_frozen_teacher"
    args_frozen = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--thinking-steps", "4",
            "--train-t-mode", "weighted_sample",
            "--loss-mode", "completion_only",
            "--self-distill-teacher", str(out_ema / "best_val.pt"),
            "--self-distill-weight", "0.2",
            "--self-distill-temp", "2.0",
            "--self-distill-topk", "32",
            "--self-distill-teacher-T", "4",
            "--self-distill-every", "2",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--n-layers", "4",
            "--chunk-size", "16",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "3",
            "--warmup-steps", "1",
            "--eval-every", "3",
            "--save-every", "3",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_frozen),
        ]
    )
    res_frozen = train_statebench(args_frozen)
    assert res_frozen["final_step"] == 3
    assert res_frozen["self_distill"]["mode"] == "frozen_ckpt"
    assert res_frozen["self_distill"]["used_ema_weights"] is True
    assert res_frozen["self_distill"]["start_frac"] == 0.0
    fr_rows = [json.loads(line) for line in (out_frozen / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert fr_rows[0]["cur_kd_w"] == pytest.approx(0.2) and fr_rows[0]["kd_loss"] > 0.0
    assert fr_rows[1]["cur_kd_w"] == 0.0  # self_distill_every=2 skips step 1
    assert fr_rows[2]["cur_kd_w"] > 0.0 and torch.isfinite(torch.tensor(fr_rows[2]["kd_loss"]))


def test_v264_p01_completion_truncation_guard(tmp_path: Path) -> None:
    """Verify P0-1 guard: raises ValueError when max_seq_len < max_doc_len under completion_only (JSONL & memmap)."""
    tok = ByteLevelTestTokenizer()
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "trunc_train.jsonl", n_rows=12, extra_assignments=16)
    mem_prefix = tmp_path / "trunc_mem" / "train"
    build_tokenized_memmap(train_jsonl, mem_prefix, tok)

    parser = build_arg_parser()
    common_args = [
        "--arch", "hyperdelta_v26",
        "--attn-mode", "pure_delta",
        "--tokenizer", "byte_test",
        "--vocab-size", "258",
        "--target-params", "350000",
        "--d-model", "64",
        "--n-heads", "4",
        "--n-layers", "4",
        "--d-emb", "0",
        "--chunk-size", "16",
        "--max-seq-len", "64",  # Synthetic docs are ~100-450 bytes > 64!
        "--total-steps", "1",
        "--eval-every", "0",
        "--save-every", "1",
        "--device", "cpu",
        "--dtype", "float32",
    ]

    # 1. JSONL + completion_only + max_seq_len < raw_max_doc_len -> MUST raise ValueError!
    args_jsonl_bad = parser.parse_args(
        common_args + ["--train-jsonl", str(train_jsonl), "--loss-mode", "completion_only", "--output-dir", str(tmp_path / "bad_j")]
    )
    with pytest.raises(ValueError, match="P0-1 completion_only truncation guard"):
        train_statebench(args_jsonl_bad)

    # 2. Memmap + completion_only + max_seq_len < raw_max_doc_len -> MUST raise ValueError!
    args_mem_bad = parser.parse_args(
        common_args + ["--train-memmap", str(mem_prefix), "--loss-mode", "completion_only", "--output-dir", str(tmp_path / "bad_m")]
    )
    with pytest.raises(ValueError, match="P0-1 completion_only truncation guard"):
        train_statebench(args_mem_bad)

    # 3. Explicitly passing --allow-completion-truncation overrides the guard cleanly
    args_override = parser.parse_args(
        common_args
        + [
            "--train-memmap", str(mem_prefix),
            "--loss-mode", "completion_only",
            "--allow-completion-truncation",
            "--output-dir", str(tmp_path / "ok_override"),
        ]
    )
    assert train_statebench(args_override)["final_step"] == 1

    # 4. full_lm is unaffected (does not drop all supervision tokens)
    args_full = parser.parse_args(
        common_args + ["--train-jsonl", str(train_jsonl), "--loss-mode", "full_lm", "--output-dir", str(tmp_path / "ok_full")]
    )
    assert train_statebench(args_full)["final_step"] == 1


def test_v264_p21_ema_resume_exact_parity(tmp_path: Path) -> None:
    """Verify P2-1 fix: saving & restoring ema.num_updates gives 0.00e+00 post-resume EMA parity (no 81.8% wipe!)."""
    cfg = HyperDeltaV26Config(
        vocab_size=64, d_model=48, n_heads=4, d_ff=96,
        n_prelude_layers=1, n_core_layers=1, n_coda_layers=1,
        attn_mode="pure_delta", chunk_size=16, banach_contraction=True, use_dw_conv=False,
    )
    torch.manual_seed(2100)
    m_full = HyperDeltaRTv26(cfg)
    m_res = HyperDeltaRTv26(cfg)
    m_res.load_state_dict(m_full.state_dict(), strict=True)

    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
    opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
    ema_full = ModelEMA(m_full, decay=0.998)
    ema_res = ModelEMA(m_res, decay=0.998)

    # Fixed sequence of 6 deterministic batches
    torch.manual_seed(2101)
    batches = [(torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))) for _ in range(6)]
    lr_mults = [0.5, 1.0, 0.95, 0.9, 0.85, 0.8]

    def _step_one(mod: torch.nn.Module, opt: torch.optim.Optimizer, ema_obj: ModelEMA, x: torch.Tensor, y: torch.Tensor, lm: float) -> None:
        opt.zero_grad()
        out = mod(x)
        torch.nn.functional.cross_entropy(out.logits.reshape(-1, 64), y.reshape(-1)).backward()
        opt.step()
        ema_obj.update(mod, lr_mult=lm)

    # Run steps 0..2 on both
    for s in range(3):
        _step_one(m_full, opt_full, ema_full, batches[s][0], batches[s][1], lr_mults[s])
        _step_one(m_res, opt_res, ema_res, batches[s][0], batches[s][1], lr_mults[s])

    ckpt_path = tmp_path / "ema_mid.pt"
    save_checkpoint(
        ckpt_path, m_res, opt_res,
        arch_requested="hyperdelta_v26", tokenizer_name="byte_test",
        step=3, tokens_seen=96, best_val_score=-1.0, args_dict={}, ema=ema_res,
    )
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert raw_ckpt["ema_num_updates"] == 3

    # Fresh model/optimizer/EMA instance restored from checkpoint
    m_res2 = HyperDeltaRTv26(cfg)
    opt_res2 = torch.optim.AdamW(m_res2.parameters(), lr=1e-3)
    ema_res2 = ModelEMA(m_res2, decay=0.998)
    st, tok, bv = load_resume_checkpoint(ckpt_path, m_res2, optimizer=opt_res2, ema=ema_res2, weights_only=False)
    assert (st, tok, bv) == (3, 96, -1.0)
    assert ema_res2.num_updates == 3

    # Continue steps 3..5 identically on uninterrupted vs resumed -> MUST be 0.00e+00!
    for s in range(3, 6):
        _step_one(m_full, opt_full, ema_full, batches[s][0], batches[s][1], lr_mults[s])
        _step_one(m_res2, opt_res2, ema_res2, batches[s][0], batches[s][1], lr_mults[s])

    assert ema_res2.num_updates == ema_full.num_updates == 6
    max_diff = max(float((ema_full.shadow[k] - ema_res2.shadow[k]).abs().max().item()) for k in ema_full.shadow)
    assert max_diff == 0.0, f"Expected exact 0.00e+00 EMA resume parity, got {max_diff:.2e}"

    # Verify legacy checkpoint fallback (missing ema_num_updates -> restores step=3 instead of 0)
    raw_ckpt.pop("ema_num_updates")
    legacy_ckpt = tmp_path / "ema_legacy.pt"
    torch.save(raw_ckpt, legacy_ckpt)
    ema_leg = ModelEMA(m_res2, decay=0.998)
    load_resume_checkpoint(legacy_ckpt, m_res2, optimizer=None, ema=ema_leg, weights_only=False)
    assert ema_leg.num_updates == 3


def test_v264_p22_chunked_kd_parity_and_v264_cli_e2e(tmp_path: Path) -> None:
    """Verify P2-2 chunked KD matches unchunked KD in forward+backward AND run full v2.6.4 CLI end-to-end."""
    from contextlib import nullcontext

    torch.manual_seed(2200)
    cfg = HyperDeltaV26Config(
        vocab_size=96, d_model=48, n_heads=4, d_ff=96,
        n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
        attn_mode="pure_delta", chunk_size=16, thinking_steps=2,
        banach_contraction=True, use_dw_conv=False, delta_gate_init="spectral",
    )
    teacher = HyperDeltaRTv26(cfg).eval()
    student_ref = HyperDeltaRTv26(cfg).train()
    student_chk = HyperDeltaRTv26(cfg).train()
    student_chk.load_state_dict(student_ref.state_dict(), strict=True)

    ids = torch.randint(0, 96, (2, 20))
    labels = torch.randint(0, 96, (2, 20))
    am = torch.ones((2, 20), dtype=torch.bool)
    kd_mask = torch.zeros((2, 20), dtype=torch.bool)
    kd_mask[:, 8:] = True  # M = 24 active KD tokens

    for topk_val in (16, 0):  # Both top-k and full-vocab!
        idx_u, p_u, lp_u = _extract_teacher_topk_targets(
            teacher, ids, am, kd_mask, teacher_T=2, teacher_K=1,
            temperature=2.0, topk=topk_val, autocast_ctx=nullcontext(), chunk_tokens=1024,
        )
        idx_c, p_c, lp_c = _extract_teacher_topk_targets(
            teacher, ids, am, kd_mask, teacher_T=2, teacher_K=1,
            temperature=2.0, topk=topk_val, autocast_ctx=nullcontext(), chunk_tokens=5,
        )
        assert idx_u is not None and idx_c is not None and p_u is not None and p_c is not None and lp_u is not None and lp_c is not None
        assert torch.equal(idx_u, idx_c)
        assert float((p_u - p_c).abs().max().item()) <= 1e-6
        assert float((lp_u - lp_c).abs().max().item()) <= 1e-6

        wrap_ref = _DDPTrainLossWrapper(student_ref)
        wrap_chk = _DDPTrainLossWrapper(student_chk)
        student_ref.zero_grad()
        student_chk.zero_grad()

        loss_u, _, _, _, kd_u, _ = wrap_ref(
            ids, labels, kd_mask.float(), am,
            use_skip_head=True, ce_chunk_tokens=1024, num_steps=2,
            do_deep_sup=False, t_mid_idx=0, deep_sup_weight=0.0,
            kd_weight=0.35, kd_temp=2.0, kd_mask=kd_mask,
            kd_t_top_idx=idx_u, kd_t_probs=p_u, kd_t_log_probs=lp_u,
        )
        loss_c, _, _, _, kd_c, _ = wrap_chk(
            ids, labels, kd_mask.float(), am,
            use_skip_head=True, ce_chunk_tokens=5, num_steps=2,
            do_deep_sup=False, t_mid_idx=0, deep_sup_weight=0.0,
            kd_weight=0.35, kd_temp=2.0, kd_mask=kd_mask,
            kd_t_top_idx=idx_c, kd_t_probs=p_c, kd_t_log_probs=lp_c,
        )
        assert float((kd_u - kd_c).abs().item()) <= 1e-6
        assert float((loss_u - loss_c).abs().item()) <= 1e-6
        loss_u.backward()
        loss_c.backward()
        for (n1, p1), (n2, p2) in zip(student_ref.named_parameters(), student_chk.named_parameters()):
            assert n1 == n2 and p1.grad is not None and p2.grad is not None
            g_diff = float((p1.grad - p2.grad).abs().max().item())
            assert g_diff <= 1e-5, f"Chunked KD grad mismatch on {n1} (topk={topk_val}): {g_diff:.2e}"

    # End-to-end v2.6.4 CLI smoke test with ALL new flags (2+4+2, banach, no-dw-conv, spectral, triton-save-fp32, chunked KD)
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v264_train.jsonl", n_rows=16, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v264_val.jsonl", n_rows=4, extra_assignments=16)
    out_dir = tmp_path / "v264_e2e"
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--banach-contraction",
            "--no-dw-conv",
            "--delta-gate-init", "spectral",
            "--triton-save-fp32",
            "--n-prelude-layers", "2",
            "--n-core-layers", "4",
            "--n-coda-layers", "2",
            "--thinking-steps", "4",
            "--train-t-mode", "weighted_sample",
            "--t-sample-probs", "0.1,0.2,0.3,0.4",
            "--loss-mode", "completion_only",
            "--self-distill-teacher", "ema",
            "--self-distill-weight", "0.25",
            "--self-distill-start-frac", "0.0",
            "--self-distill-topk", "32",
            "--lr-gated-ema",
            "--ce-chunk-tokens", "8",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "650000",
            "--d-model", "64",
            "--n-heads", "4",
            "--chunk-size", "16",
            "--max-seq-len", "1024",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "3",
            "--warmup-steps", "1",
            "--eval-every", "3",
            "--save-every", "3",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 3
    reloaded = _reconstruct_from_ckpt(out_dir / "best_val.pt")
    assert isinstance(reloaded, HyperDeltaRTv26)
    assert reloaded.banach_contraction is True
    assert reloaded.use_dw_conv is False
    assert reloaded.delta_gate_init == "spectral"
    assert reloaded.triton_save_fp32 is True
    assert (reloaded.n_prelude_layers, reloaded.n_core_layers, reloaded.n_coda_layers) == (2, 4, 2)
    assert all(blk.dw_conv is None for blk in (*reloaded.prelude_blocks, *reloaded.core_blocks, *reloaded.coda_blocks))


def test_k2_pregather_world_ce_kd_parity_zero_prefix_leakage_and_vram_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify #179: K=2 pre-gather CE + chunked KD match brute-force full logits (<=1e-6), 0 prefix leakage, and never project prefix tokens."""
    from contextlib import nullcontext

    torch.manual_seed(1790)
    cfg = HyperDeltaV26Config(
        vocab_size=96,
        d_model=48,
        n_heads=4,
        d_ff=96,
        n_prelude_layers=1,
        n_core_layers=2,
        n_coda_layers=1,
        attn_mode="pure_delta",
        chunk_size=16,
        thinking_steps=2,
        num_worlds=2,
        banach_contraction=True,
        use_dw_conv=False,
        delta_gate_init="spectral",
        z_loss_weight=0.0,
    )
    teacher = HyperDeltaRTv26(cfg).eval()
    student_ref = HyperDeltaRTv26(cfg).train()
    student_pg = HyperDeltaRTv26(cfg).train()
    student_pg.load_state_dict(student_ref.state_dict(), strict=True)

    B, N, V = 2, 24, 96
    ids = torch.randint(0, V, (B, N))
    labels = torch.randint(0, V, (B, N))
    am = torch.ones((B, N), dtype=torch.bool)
    comp_mask = torch.zeros((B, N), dtype=torch.bool)
    comp_mask[:, -3:] = True  # Only M = 6 active completion tokens out of 48!
    loss_mask = comp_mask.float()

    # 1. Brute-force reference full [B, N, V] teacher & student logits
    with torch.no_grad():
        t_full_logits = teacher(ids, attention_mask=am, num_steps=2, num_worlds=2).logits  # [B, N, V]
        t_valid = t_full_logits[comp_mask].float()
        t_top_vals, t_top_idx_ref = torch.topk(t_valid, k=16, dim=-1)
        p_t_ref = torch.nn.functional.softmax(t_top_vals / 2.0, dim=-1)
        lp_t_ref = torch.nn.functional.log_softmax(t_top_vals / 2.0, dim=-1)

    # Spy on teacher.project_lm_head to PROVE prefix tokens are NEVER projected!
    t_proj_calls: List[int] = []
    orig_t_proj = teacher.project_lm_head

    def _spy_t_proj(h: torch.Tensor) -> torch.Tensor:
        t_proj_calls.append(int(h.reshape(-1, h.size(-1)).size(0)))
        return orig_t_proj(h)

    monkeypatch.setattr(teacher, "project_lm_head", _spy_t_proj)
    idx_pg, p_pg, lp_pg = _extract_teacher_topk_targets(
        teacher, ids, am, comp_mask,
        teacher_T=2, teacher_K=2, temperature=2.0, topk=16,
        autocast_ctx=nullcontext(), chunk_tokens=4,
    )
    assert idx_pg is not None and p_pg is not None and lp_pg is not None
    assert torch.equal(idx_pg, t_top_idx_ref)
    assert float((p_pg - p_t_ref).abs().max().item()) <= 1e-6
    assert float((lp_pg - lp_t_ref).abs().max().item()) <= 1e-6
    # 6 active tokens * K=2 worlds = 12 vectors total (NEVER 48*2 = 96!), each chunk <= 4 vectors!
    assert sum(t_proj_calls) == 12, f"Expected strictly 6*2=12 projected vectors, got {t_proj_calls}"
    assert max(t_proj_calls) <= 4, f"Expected chunk cap <= 4 vectors, got {t_proj_calls}"

    # 2. Brute-force reference K=2 student CE + KD vs pre-gather chunked K=2 CE + KD (same world RNG seed!)
    torch.manual_seed(1791)
    student_ref.zero_grad()
    s_full_out = student_ref(ids, attention_mask=am, num_steps=2, num_worlds=2)
    ce_ref = (
        torch.nn.functional.cross_entropy(s_full_out.logits.float().reshape(-1, V), labels.reshape(-1), reduction="none")
        * loss_mask.reshape(-1)
    ).sum() / loss_mask.sum()
    s_top_ref = s_full_out.logits[comp_mask].gather(dim=-1, index=t_top_idx_ref).float() / 2.0
    kd_ref = (p_t_ref * (lp_t_ref - torch.nn.functional.log_softmax(s_top_ref, dim=-1))).sum(dim=-1).mean() * 4.0
    tot_ref = ce_ref + 0.35 * kd_ref
    tot_ref.backward()

    # Spy on student_pg.project_lm_head (forward only, before backward recomputation)
    s_proj_fwd_calls: List[int] = []
    orig_s_proj = student_pg.project_lm_head
    in_fwd = True

    def _spy_s_proj(h: torch.Tensor) -> torch.Tensor:
        if in_fwd:
            s_proj_fwd_calls.append(int(h.reshape(-1, h.size(-1)).size(0)))
        return orig_s_proj(h)

    monkeypatch.setattr(student_pg, "project_lm_head", _spy_s_proj)
    wrap_pg = _DDPTrainLossWrapper(student_pg)
    torch.manual_seed(1791)
    student_pg.zero_grad()
    tot_pg, ce_pg, _, _, kd_pg, _ = wrap_pg(
        ids, labels, loss_mask, am,
        use_skip_head=True, ce_chunk_tokens=4, num_steps=2,
        do_deep_sup=False, t_mid_idx=0, deep_sup_weight=0.0,
        kd_weight=0.35, kd_temp=2.0, kd_mask=comp_mask,
        kd_t_top_idx=idx_pg, kd_t_probs=p_pg, kd_t_log_probs=lp_pg,
    )
    in_fwd = False
    # Forward calls: 12 vectors for CE + 12 vectors for KD = 24 total (NEVER 96!), every chunk <= 4!
    assert sum(s_proj_fwd_calls) == 24, f"Expected 12 CE + 12 KD = 24 projected vectors, got {s_proj_fwd_calls}"
    assert max(s_proj_fwd_calls) <= 4, f"Expected chunk cap <= 4 vectors, got {s_proj_fwd_calls}"
    assert float((ce_pg - ce_ref.detach()).abs().item()) <= 1e-6
    assert float((kd_pg - kd_ref.detach()).abs().item()) <= 1e-6
    assert float((tot_pg - tot_ref).abs().item()) <= 1e-6

    tot_pg.backward()
    for (n1, p1), (n2, p2) in zip(student_ref.named_parameters(), student_pg.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        g_diff = float((p1.grad - p2.grad).abs().max().item())
        assert g_diff <= 1e-5, f"K=2 pre-gather grad mismatch on {n1}: {g_diff:.2e}"

    # 3. Exact 0.0 prefix leakage: corrupting prefix labels MUST change CE & KD by 0.00e+00!
    monkeypatch.setattr(student_pg, "project_lm_head", orig_s_proj)
    labels_dirty = labels.clone()
    labels_dirty[~comp_mask] = (labels_dirty[~comp_mask] + 17) % V
    torch.manual_seed(1791)
    tot_dirty, ce_dirty, _, _, kd_dirty, _ = wrap_pg(
        ids, labels_dirty, loss_mask, am,
        use_skip_head=True, ce_chunk_tokens=4, num_steps=2,
        do_deep_sup=False, t_mid_idx=0, deep_sup_weight=0.0,
        kd_weight=0.35, kd_temp=2.0, kd_mask=comp_mask,
        kd_t_top_idx=idx_pg, kd_t_probs=p_pg, kd_t_log_probs=lp_pg,
    )
    assert float((ce_dirty - ce_pg).abs().item()) == 0.0
    assert float((kd_dirty - kd_pg).abs().item()) == 0.0
    assert float((tot_dirty - tot_pg).abs().item()) == 0.0

    # 4. Zero-active-token safety (DDP find_unused_parameters=False safe) + z_loss parity with K=2
    empty_mask = torch.zeros_like(loss_mask)
    torch.manual_seed(1791)
    student_pg.zero_grad()
    tot_zero, ce_zero, _, _, _, _ = wrap_pg(
        ids, labels, empty_mask, am,
        use_skip_head=True, ce_chunk_tokens=4, num_steps=2,
        do_deep_sup=False, t_mid_idx=0, deep_sup_weight=0.0,
    )
    assert float(ce_zero.item()) == 0.0 and torch.isfinite(tot_zero)
    tot_zero.backward()
    for pname, p in student_pg.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Zero-active K=2 missing grad on {pname}"

    # 5. End-to-end K=2 online_ema completion_only trainer run with teacher_K=2
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "k2_train.jsonl", n_rows=12, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "k2_val.jsonl", n_rows=4, extra_assignments=16)
    out_dir = tmp_path / "k2_kd_run"
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--banach-contraction",
            "--no-dw-conv",
            "--num-worlds", "2",
            "--thinking-steps", "2",
            "--loss-mode", "completion_only",
            "--z-loss-weight", "0.0",
            "--self-distill-teacher", "ema",
            "--self-distill-weight", "0.25",
            "--self-distill-start-frac", "0.0",
            "--self-distill-teacher-T", "2",
            "--self-distill-teacher-K", "2",
            "--self-distill-topk", "32",
            "--ce-chunk-tokens", "8",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--n-layers", "4",
            "--chunk-size", "16",
            "--max-seq-len", "1024",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "2",
            "--warmup-steps", "1",
            "--eval-every", "2",
            "--save-every", "2",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 2
    assert res["self_distill"]["teacher_K"] == 2
    assert "val_loss" in res["last_val_metrics"] and "val_comp_loss" in res["last_val_metrics"]


def test_v265_prelude_dw_conv_cli_and_colab_launcher_plumbing(tmp_path: Path) -> None:
    """Verify #227 CLI plumbing in train_statebench.py & colab_h100_launcher.py."""
    from experiments.statebench import colab_h100_launcher as cl

    # 1. Colab launcher plumbing: explicit --prelude-dw-conv AND v265 presets inject --prelude-dw-conv (while v264 default omits it!)
    cmds_v264 = cl.build_remote_bootstrap_cmd(preset="phase2_v264_c2b_49M", run_name="r264")
    assert "--prelude-dw-conv" not in cmds_v264["train_cmd"]
    cmds_v264_flag = cl.build_remote_bootstrap_cmd(preset="phase2_v264_c2b_49M", run_name="r264f", prelude_dw_conv=True)
    assert "--prelude-dw-conv" in cmds_v264_flag["train_cmd"]
    for preset_name in ("phase2_v265_c2b_49M", "phase3_v265_c2b_49M"):
        cmds_265 = cl.build_remote_bootstrap_cmd(preset=preset_name, run_name="r265")
        assert "--prelude-dw-conv" in cmds_265["train_cmd"]
        assert "--no-dw-conv" in cmds_265["train_cmd"]
        assert "--banach-contraction" in cmds_265["train_cmd"]
    cargs = cl.build_arg_parser().parse_args(["--plan", "--preset", "phase3_v265_c2b_49M", "--prelude-dw-conv"])
    assert cargs.prelude_dw_conv is True

    # 2. End-to-end train_statebench CLI + checkpoint save/reload with --no-dw-conv --prelude-dw-conv
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v265_train.jsonl", n_rows=12, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v265_val.jsonl", n_rows=4, extra_assignments=16)
    out_dir = tmp_path / "v265_run"
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--banach-contraction",
            "--no-dw-conv",
            "--prelude-dw-conv",
            "--n-prelude-layers", "1",
            "--n-core-layers", "2",
            "--n-coda-layers", "1",
            "--thinking-steps", "2",
            "--loss-mode", "completion_only",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--chunk-size", "16",
            "--max-seq-len", "1024",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "2",
            "--warmup-steps", "1",
            "--eval-every", "2",
            "--save-every", "2",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 2
    reloaded = _reconstruct_from_ckpt(out_dir / "best_val.pt")
    assert isinstance(reloaded, HyperDeltaRTv26)
    assert reloaded.use_dw_conv is False and reloaded.prelude_dw_conv is True
    assert reloaded.prelude_blocks[0].dw_conv is not None
    assert all(b.dw_conv is None for b in (*reloaded.core_blocks, *reloaded.coda_blocks))

    # 3. Verify py3.13 -> py3.12 cross-host checkpoint portability: nested list[Path] args are stringified + pathlib._local shim works
    raw_saved = torch.load(out_dir / "best_val.pt", map_location="cpu", weights_only=False)
    assert all(isinstance(x, str) for x in raw_saved["args"]["train_jsonl"])
    assert all(isinstance(x, str) for x in raw_saved["args"]["val_jsonl"])
    from experiments.statebench.evaluator import load_statebench_checkpoint

    sys.modules.pop("pathlib._local", None)
    loaded_m, _ = load_statebench_checkpoint(out_dir / "best_val.pt", device="cpu", dtype=torch.float32)
    assert "pathlib._local" in sys.modules
    assert isinstance(loaded_m, HyperDeltaRTv26) and loaded_m.prelude_dw_conv is True


def _ddp_v27_worker(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    dist.init_process_group(backend="gloo", init_method=f"file:///{init_file}", rank=rank, world_size=world_size)
    try:
        for pre, core, T_run in ((4, 0, 1), (2, 2, 2)):
            torch.manual_seed(2700 + pre)
            cfg = HyperDeltaV26Config(
                vocab_size=64, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=pre, n_core_layers=core, n_coda_layers=0,
                attn_mode="pure_delta", chunk_size=16, thinking_steps=T_run,
                n_householder=2, banach_contraction=True,
                use_dw_conv=False, prelude_dw_conv=True,
            )
            raw = HyperDeltaRTv26(cfg)
            ddp = DDP(_DDPTrainLossWrapper(raw), find_unused_parameters=False, static_graph=True)
            opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
            for step in range(2):
                opt.zero_grad()
                torch.manual_seed(2750 + step * 10 + rank)
                ids = torch.randint(0, 64, (2, 20))
                tgt = torch.randint(0, 64, (2, 20))
                am = torch.ones((2, 20), dtype=torch.bool)
                loss, _, _, _, _, _ = ddp(
                    ids, tgt, None, am,
                    use_skip_head=True, ce_chunk_tokens=16, num_steps=T_run,
                    do_deep_sup=False, t_mid_idx=0, deep_sup_weight=0.0,
                )
                loss.backward()
                opt.step()
            for pname, p in raw.named_parameters():
                w_local = p.detach().clone()
                w_list = [torch.zeros_like(w_local) for _ in range(world_size)]
                dist.all_gather(w_list, w_local)
                max_diff = float((w_list[0] - w_list[1]).abs().max().item())
                assert max_diff == 0.0, f"v2.7 DDP rank divergence on {pname} ({pre}+{core}): {max_diff}"
    finally:
        dist.destroy_process_group()


def test_v27_n_householder2_cli_muon_colab_and_real_2rank_ddp(tmp_path: Path) -> None:
    """Verify #287 v2.7 CLI, Muon QKV split, Colab launcher plumbing, checkpoint reload, and real 2-rank CPU gloo DDP."""
    import torch.multiprocessing as mp
    from experiments.statebench import colab_h100_launcher as cl
    from experiments.statebench.evaluator import load_statebench_checkpoint

    # 1. Real 2-rank CPU gloo DDP for BOTH 4+0+0 (n_core=0, T=1) and 2+2+0 (T=2 Banach) with n_householder=2!
    init_file = str(tmp_path / "ddp_v27_init").replace("\\", "/")
    mp.spawn(_ddp_v27_worker, args=(2, init_file), nprocs=2, join=True)

    # 2. Colab launcher plumbing for --n-householder 2 (omitted when 1)
    cmds_k1 = cl.build_remote_bootstrap_cmd(preset="phase2_v265_c2b_49M", run_name="r_k1")
    assert "--n-householder" not in cmds_k1["train_cmd"]
    cmds_k2 = cl.build_remote_bootstrap_cmd(preset="phase2_v265_c2b_49M", run_name="r_k2", n_householder=2)
    assert "--n-householder 2" in cmds_k2["train_cmd"]
    cargs = cl.build_arg_parser().parse_args(["--plan", "--preset", "phase2_v265_c2b_49M", "--n-householder", "2"])
    assert cargs.n_householder == 2

    # 3. End-to-end train_statebench CLI with --n-householder 2 --n-prelude-layers 4 --n-core-layers 0 --n-coda-layers 0 + muon_adamw!
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v27_train.jsonl", n_rows=12, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v27_val.jsonl", n_rows=4, extra_assignments=16)
    out_dir = tmp_path / "v27_run"
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--n-householder", "2",
            "--no-dw-conv",
            "--prelude-dw-conv",
            "--n-prelude-layers", "4",
            "--n-core-layers", "0",
            "--n-coda-layers", "0",
            "--thinking-steps", "1",
            "--optimizer", "muon_adamw",
            "--loss-mode", "completion_only",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "350000",
            "--d-model", "64",
            "--n-heads", "4",
            "--chunk-size", "16",
            "--max-seq-len", "1024",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "2",
            "--warmup-steps", "1",
            "--eval-every", "2",
            "--save-every", "2",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 2
    loaded_m, _ = load_statebench_checkpoint(out_dir / "best_val.pt", device="cpu", dtype=torch.float32)
    assert isinstance(loaded_m, HyperDeltaRTv26)
    assert loaded_m.n_householder == 2
    assert (loaded_m.n_prelude_layers, loaded_m.n_core_layers, loaded_m.n_coda_layers) == (4, 0, 0)
    assert loaded_m.inject_proj is None and loaded_m.recur_gate is None


def _ddp_v271_worker(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    dist.init_process_group(backend="gloo", init_method=f"file:///{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(2710)
        cfg = HyperDeltaV26Config(
            vocab_size=64, d_model=64, n_heads=4, d_ff=128,
            n_prelude_layers=6, n_core_layers=0, n_coda_layers=0,
            attn_mode="pure_delta", chunk_size=16, thinking_steps=1,
            n_householder=2, b1_bias_init=-2.5, householder_layers=(2, 3),
            banach_contraction=True, use_dw_conv=False, prelude_dw_conv=True,
        )
        raw = HyperDeltaRTv26(cfg)
        ddp = DDP(_DDPTrainLossWrapper(raw), find_unused_parameters=False, static_graph=True)
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
        for step in range(2):
            opt.zero_grad()
            torch.manual_seed(2760 + step * 10 + rank)
            ids = torch.randint(0, 64, (2, 20))
            tgt = torch.randint(0, 64, (2, 20))
            am = torch.ones((2, 20), dtype=torch.bool)
            loss, _, _, _, _, _ = ddp(
                ids, tgt, None, am,
                use_skip_head=True, ce_chunk_tokens=16, num_steps=1,
                do_deep_sup=False, t_mid_idx=0, deep_sup_weight=0.0,
            )
            loss.backward()
            opt.step()
        for pname, p in raw.named_parameters():
            w_local = p.detach().clone()
            w_list = [torch.zeros_like(w_local) for _ in range(world_size)]
            dist.all_gather(w_list, w_local)
            max_diff = float((w_list[0] - w_list[1]).abs().max().item())
            assert max_diff == 0.0, f"v2.7.1 DDP rank divergence on {pname}: {max_diff}"
    finally:
        dist.destroy_process_group()


def test_v271_sparse_k2_selective_layers_cli_muon_colab_reload_and_ddp(tmp_path: Path) -> None:
    """Verify #327 v2.7.1 CLI, per-block Muon split_map, Colab launcher, strict=True reload parity, and real 2-rank CPU gloo DDP."""
    import torch.multiprocessing as mp
    from experiments.statebench import colab_h100_launcher as cl
    from experiments.statebench.evaluator import load_statebench_checkpoint
    from experiments.statebench.train_statebench import build_statebench_optimizer

    # 1. Real 2-rank CPU gloo DDP with mixed k=1 / k=2 layers + b1_bias_init=-2.5
    init_file = str(tmp_path / "ddp_v271_init").replace("\\", "/")
    mp.spawn(_ddp_v271_worker, args=(2, init_file), nprocs=2, join=True)

    # 2. Verify per-block Muon QKV split_map assigns 3 chunks to k=1 blocks and 5 chunks to k=2 blocks!
    m_mix = HyperDeltaRTv26(
        HyperDeltaV26Config(
            vocab_size=96, d_model=64, n_heads=4, d_ff=128,
            n_prelude_layers=6, n_core_layers=0, n_coda_layers=0,
            attn_mode="pure_delta", chunk_size=16,
            n_householder=2, b1_bias_init=-2.5, householder_layers=(2, 3),
            use_dw_conv=False, prelude_dw_conv=True,
        )
    )
    opt_m, _ = build_statebench_optimizer(m_mix, optimizer_name="muon_adamw", lr=3e-4, split_muon_qkv=True)
    muon_grp = next(g for g in opt_m.param_groups if g.get("name") == "muon_hidden")
    split_by_id = {id(p): sp for p, sp in zip(muon_grp["params"], muon_grp["param_splits"])}
    for idx, blk in enumerate(m_mix.prelude_blocks):
        sp = split_by_id[id(blk.delta_qkv_proj.weight)]
        if idx in (2, 3):
            assert sp == (0, (64, 64, 64, 64, 64)), f"Expected 5-way split on k=2 layer {idx}, got {sp}"
        else:
            assert sp == (0, (64, 64, 64)), f"Expected 3-way split on k=1 layer {idx}, got {sp}"

    # 3. Colab launcher CLI & remote command plumbing (omitted when None, injected when set)
    cmds_def = cl.build_remote_bootstrap_cmd(preset="phase2_v265_c2b_49M", run_name="r_def", n_householder=2)
    assert "--b1-bias-init" not in cmds_def["train_cmd"]
    assert "--householder-layers" not in cmds_def["train_cmd"]
    cmds_271 = cl.build_remote_bootstrap_cmd(
        preset="phase2_v265_c2b_49M", run_name="r_271",
        n_householder=2, b1_bias_init=-2.5, householder_layers="4,5,6,7,8,9",
    )
    assert "--n-householder 2" in cmds_271["train_cmd"]
    assert "--b1-bias-init -2.5" in cmds_271["train_cmd"]
    assert "--householder-layers 4,5,6,7,8,9" in cmds_271["train_cmd"]
    cargs = cl.build_arg_parser().parse_args(
        ["--plan", "--preset", "phase2_v265_c2b_49M", "--n-householder", "2", "--b1-bias-init", "-2.5", "--householder-layers", "4,5,6,7,8,9"]
    )
    assert cargs.b1_bias_init == pytest.approx(-2.5)
    assert cargs.householder_layers == "4,5,6,7,8,9"

    # 4. End-to-end train_statebench CLI with --b1-bias-init -2.5 --householder-layers 2,3 --optimizer muon_adamw + exact reload parity!
    train_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v271_train.jsonl", n_rows=12, extra_assignments=16)
    val_jsonl = _make_synthetic_statebench_jsonl(tmp_path / "v271_val.jsonl", n_rows=4, extra_assignments=16)
    out_dir = tmp_path / "v271_run"
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--arch", "hyperdelta_v26",
            "--attn-mode", "pure_delta",
            "--n-householder", "2",
            "--b1-bias-init", "-2.5",
            "--householder-layers", "2,3",
            "--no-dw-conv",
            "--prelude-dw-conv",
            "--n-prelude-layers", "6",
            "--n-core-layers", "0",
            "--n-coda-layers", "0",
            "--thinking-steps", "1",
            "--optimizer", "muon_adamw",
            "--loss-mode", "completion_only",
            "--d-emb", "0",
            "--train-jsonl", str(train_jsonl),
            "--val-jsonl", str(val_jsonl),
            "--val-mc-limit", "2",
            "--tokenizer", "byte_test",
            "--vocab-size", "258",
            "--target-params", "450000",
            "--d-model", "64",
            "--n-heads", "4",
            "--chunk-size", "16",
            "--max-seq-len", "1024",
            "--max-tokens-per-batch", "512",
            "--max-batch-size", "4",
            "--total-steps", "2",
            "--warmup-steps", "1",
            "--eval-every", "2",
            "--save-every", "2",
            "--log-every", "1",
            "--device", "cpu",
            "--dtype", "float32",
            "--output-dir", str(out_dir),
        ]
    )
    res = train_statebench(args)
    assert res["final_step"] == 2
    loaded_m, _ = load_statebench_checkpoint(out_dir / "best_val.pt", device="cpu", dtype=torch.float32)
    assert isinstance(loaded_m, HyperDeltaRTv26)
    assert loaded_m.n_householder == 2
    assert loaded_m.b1_bias_init == pytest.approx(-2.5)
    assert loaded_m.householder_layers == (2, 3)
    assert [b.n_householder for b in loaded_m.prelude_blocks] == [1, 1, 2, 2, 1, 1]
    # Bit-identical reload parity against _reconstruct_from_ckpt
    reconstructed = _reconstruct_from_ckpt(out_dir / "best_val.pt").eval()
    loaded_m.eval()
    ids_chk = torch.randint(0, 258, (1, 24))
    with torch.no_grad():
        assert float((loaded_m(ids_chk).logits - reconstructed(ids_chk).logits).abs().max().item()) == 0.0











