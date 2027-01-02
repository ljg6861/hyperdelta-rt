"""CPU-only pytest suite for StateBench data_pipeline.py and evaluator.py.

Run with:
    $env:CUDA_VISIBLE_DEVICES="-1"
    .venv/Scripts/python.exe -m pytest experiments/statebench/tests/test_data_and_eval.py -v
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from experiments.statebench.baselines import (
    StateBenchTransformer,
    StateBenchTransformerConfig,
    VanillaGDN,
    VanillaGDNConfig,
)
from experiments.statebench.data_pipeline import (
    ALL_FAMILIES,
    ByteLevelTestTokenizer,
    LeakageError,
    PHASE3_V2_FORMATTERS,
    PackedStateBenchDataset,
    PaddedStateBenchDataset,
    SemanticIdSet,
    SplitBuildConfig,
    StreamingJsonlStateBenchDataset,
    VENDOR_FORMATS,
    build_leak_free_splits,
    build_tokenized_memmap,
    load_v2_formatters,
    tokenize_example,
    verify_zero_leakage,
)
from experiments.statebench.evaluator import (
    EvalConfig,
    InstanceEvalResult,
    StateBenchModelAdapter,
    aggregate_eval_results,
    assign_log2_bucket,
    assign_sensitivity_decile,
    assign_token_stratum,
    compare_against_official_baselines,
    evaluate_records,
    parse_state_assertions,
    score_generative_completion,
    select_mc_choice_per_token,
    wilson_ci,
)
from src.models.hyper_delta_v26 import HyperDeltaRTv26, HyperDeltaV26Config
from state_bench.config import load_formatter
from state_bench.distractors import generate_incorrect_states
from state_bench.generation import derive_variants, generate_periodic_source
from state_bench.model import Complexity
from state_bench.rendering import render_instance


# ---------------------------------------------------------------------------
# 1. Leak-Free Split Generation & Zero-Leakage Gate Tests
# ---------------------------------------------------------------------------


def _make_tiny_test_ids(seed: int = 999, count: int = 24) -> SemanticIdSet:
    """Create a deterministic mini test SemanticIdSet spanning all 4 families."""
    rng = random.Random(seed)
    inst_ids: set[str] = set()
    src_ids: set[str] = set()
    for i in range(count):
        src = generate_periodic_source(
            num_variables=2 + (i % 3) * 2,
            num_values=100,
            min_extra_assignments=8,
            max_extra_assignments=16,
            min_aperiodic_constants=1,
            max_aperiodic_constants=4,
            rng=rng,
        )
        src_ids.add(src.instance_id)
        for v in derive_variants(src, families=ALL_FAMILIES):
            inst_ids.add(v.instance_id)
    return SemanticIdSet(frozenset(inst_ids), frozenset(src_ids), provenance="unit-test")


def test_phase2_leak_free_splits_and_4_family_invariance(tmp_path: Path) -> None:
    test_ids = _make_tiny_test_ids()
    cfg = SplitBuildConfig(
        output_dir=tmp_path / "phase2",
        mode="phase2_formal",
        seed=13,
        train_samples_per_width=12,
        val_samples_per_width=6,
        num_variables=(2, 4),
        min_extra_assignments=8,
        max_extra_assignments=64,
        filler_proportions=(0.0, 0.25),
        filler_distraction_levels=("easy",),
    )
    manifest = build_leak_free_splits(cfg, test_ids=test_ids, run_verification=True)

    assert manifest["leakage_report"]["passed"] is True
    assert manifest["leakage_report"]["overlaps"] == {"train_test": 0, "val_test": 0, "train_val": 0}
    assert manifest["leakage_report"]["train_max_extra_assignments"] <= 64
    assert manifest["leakage_report"]["val_max_extra_assignments"] <= 64

    # All 4 families emitted in unified integer-code-modular ("0".."99")
    expected_cfgs = {
        "integer-code-modular--r-trivial",
        "integer-code-modular--aperiodic",
        "integer-code-modular--solvable",
        "integer-code-modular--periodic",
    }
    assert set(manifest["train_files"].keys()) == expected_cfgs
    assert set(manifest["val_files"].keys()) == expected_cfgs

    # Verify 4-family invariance on val rows: periodic, solvable, aperiodic share final_state & source_instance_id
    val_by_fam = {
        fam: [json.loads(ln) for ln in Path(manifest["val_files"][f"integer-code-modular--{fam}"]).read_text().splitlines()]
        for fam in ("r-trivial", "aperiodic", "solvable", "periodic")
    }
    for i in range(len(val_by_fam["periodic"])):
        p = val_by_fam["periodic"][i]
        s = val_by_fam["solvable"][i]
        a = val_by_fam["aperiodic"][i]
        r = val_by_fam["r-trivial"][i]
        assert p["source_instance_id"] == s["source_instance_id"] == a["source_instance_id"] == r["source_instance_id"]
        assert p["final_state"] == s["final_state"] == a["final_state"]
        assert p["num_assignments"] == s["num_assignments"] == a["num_assignments"] == r["num_assignments"]
        assert "mod 100;" in s["prefix"]
        assert p["text"] == f"{p['prefix']}\n{p['completion']}"
        assert len(p["choices"]) == 5
        assert p["choices"][p["correct_choice_index"]] == p["completion"]


def test_phase3_multiformat_split_generation(tmp_path: Path) -> None:
    test_ids = _make_tiny_test_ids(seed=101, count=8)
    cfg = SplitBuildConfig(
        output_dir=tmp_path / "phase3",
        mode="phase3_multiformat",
        seed=17,
        train_samples_per_width=6,
        val_samples_per_width=6,
        num_variables=(2,),
        min_extra_assignments=8,
        max_extra_assignments=32,
        filler_proportions=(0.0, 0.25),
        filler_distraction_levels=("easy",),
    )
    manifest = build_leak_free_splits(cfg, test_ids=test_ids, run_verification=True)
    assert manifest["leakage_report"]["passed"] is True
    assert tuple(manifest["formatters"]) == PHASE3_V2_FORMATTERS
    # 5 formatters * 3 non-solvable + 2 modular formatters * 1 solvable = 17 configs (exact HF v2 parity!)
    assert len(manifest["train_files"]) == 17
    assert "spreadsheet-cells-modular--solvable" in manifest["train_files"]
    assert "people-in-rooms--solvable" not in manifest["train_files"]


def test_zero_leakage_gate_catches_injected_collisions_and_ool(tmp_path: Path) -> None:
    test_ids = _make_tiny_test_ids(seed=7, count=10)
    cfg = SplitBuildConfig(
        output_dir=tmp_path / "clean",
        mode="phase2_formal",
        seed=13,
        train_samples_per_width=8,
        val_samples_per_width=6,
        num_variables=(2,),
        min_extra_assignments=8,
        max_extra_assignments=32,
    )
    manifest = build_leak_free_splits(cfg, test_ids=test_ids, run_verification=True)
    train_file = Path(manifest["train_files"]["integer-code-modular--periodic"])
    val_file = Path(manifest["val_files"]["integer-code-modular--periodic"])
    orig_train_lines = train_file.read_text(encoding="utf-8").splitlines()
    orig_val_lines = val_file.read_text(encoding="utf-8").splitlines()

    # Case A: Inject a colliding test `instance_id` into train -> MUST fail!
    bad_train_a = tmp_path / "bad_train_inst.jsonl"
    rec = json.loads(orig_train_lines[0])
    rec["instance_id"] = next(iter(test_ids.instance_ids))
    bad_train_a.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(LeakageError, match="TRAIN/TEST leakage"):
        verify_zero_leakage(bad_train_a, val_file, test_ids)

    # Case B: Inject a colliding test `source_instance_id` (cross-family source leak) into val -> MUST fail!
    bad_val_b = tmp_path / "bad_val_src.jsonl"
    vrec = json.loads(orig_val_lines[0])
    vrec["source_instance_id"] = next(iter(test_ids.source_instance_ids))
    bad_val_b.write_text(json.dumps(vrec) + "\n", encoding="utf-8")
    with pytest.raises(LeakageError, match="VAL/TEST leakage"):
        verify_zero_leakage(train_file, bad_val_b, test_ids)

    # Case C: Inject a train/val duplicate `source_instance_id` -> MUST fail!
    bad_train_c = tmp_path / "bad_train_val.jsonl"
    crec = json.loads(orig_train_lines[0])
    crec["source_instance_id"] = json.loads(orig_val_lines[0])["source_instance_id"]
    bad_train_c.write_text(json.dumps(crec) + "\n", encoding="utf-8")
    with pytest.raises(LeakageError, match="TRAIN/VAL leakage"):
        verify_zero_leakage(bad_train_c, val_file, test_ids)

    # Case D: Inject an OOL row (`num_extra_assignments = 512 > 256`) into train -> MUST fail!
    bad_train_d = tmp_path / "bad_train_ool.jsonl"
    drec = json.loads(orig_train_lines[0])
    drec["num_extra_assignments"] = 512
    bad_train_d.write_text(json.dumps(drec) + "\n", encoding="utf-8")
    with pytest.raises(LeakageError, match="TRAIN OOL cap violated"):
        verify_zero_leakage(bad_train_d, val_file, test_ids, max_allowed_extra_assignments=256)


# ---------------------------------------------------------------------------
# 2. Tokenization, Completion Mask, Memmap, Packed/Padded/Streaming Datasets
# ---------------------------------------------------------------------------


def test_tokenization_and_datasets_roundtrip(tmp_path: Path) -> None:
    tok = ByteLevelTestTokenizer()
    prefix = "Track values.\n\na <- 10; b <- 20; TMP <- 5;"
    comp = "a ?= 10; b ?= 20; TMP ?= 5;"

    ex = tokenize_example(prefix, comp, tok, joiner="\n", append_eos=True)
    assert ex.boundary_merged is False
    assert ex.prompt_len == len((prefix + "\n").encode("utf-8"))
    assert ex.input_ids[-1] == tok.eos_token_id
    assert sum(ex.completion_mask[: ex.prompt_len]) == 0
    assert all(m == 1 for m in ex.completion_mask[ex.prompt_len :])
    assert tok.decode(ex.input_ids[: ex.prompt_len]) == prefix + "\n"
    assert tok.decode(ex.input_ids[ex.prompt_len :], skip_special_tokens=True) == comp

    # Write a small JSONL and test memmap + Packed + Padded + Streaming datasets
    jl = tmp_path / "mini.jsonl"
    rows = [{"prefix": prefix, "completion": comp} for _ in range(16)]
    jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    mm_prefix = tmp_path / "mm" / "train"
    meta = build_tokenized_memmap(jl, mm_prefix, tok, joiner="\n", append_eos=True)
    assert meta["num_docs"] == 16
    assert meta["total_tokens"] == 16 * len(ex.input_ids)
    assert meta["total_completion_tokens"] == 16 * sum(ex.completion_mask)

    packed = PackedStateBenchDataset(mm_prefix, seq_len=64)
    assert len(packed) > 0
    item = packed[0]
    assert item["input_ids"].shape == (64,)
    assert item["labels"].shape == (64,)
    assert item["completion_mask"].shape == (64,)
    assert item["attention_mask"].all()
    # Verify exact next-token alignment: labels[i] == next token
    assert torch.equal(item["input_ids"][1:], item["labels"][:-1])

    padded = PaddedStateBenchDataset(mm_prefix)
    assert len(padded) == 16
    batch = padded.collate_fn([padded[0], padded[1]])
    assert batch["input_ids"].shape[0] == 2
    assert batch["labels"].shape == batch["input_ids"].shape
    assert batch["completion_mask"].any()

    stream_ds = StreamingJsonlStateBenchDataset(jl, tok, seq_len=64, shuffle_buffer=4, seed=7)
    stream_items = list(stream_ds)
    assert len(stream_items) == len(packed)
    assert stream_items[0]["input_ids"].shape == (64,)


# ---------------------------------------------------------------------------
# 3. Exact `olmo-eval` MC Per-Token Logprob Parity & Tie-Breaking
# ---------------------------------------------------------------------------


def test_olmo_eval_acc_per_token_normalization_and_tiebreak() -> None:
    # Choice 0: total=-10.0 over 10 tokens -> mean = -1.0
    # Choice 1: total=-3.0  over  2 tokens -> mean = -1.5 (higher raw sum, LOWER per-token!)
    # Choice 2: total=-5.0  over  5 tokens -> mean = -1.0 (EXACT tie with Choice 0!)
    pred, scores = select_mc_choice_per_token([-10.0, -3.0, -5.0], [10, 2, 5])
    assert scores == [-1.0, -1.5, -1.0]
    # Exact Python list.index(max(scores)) returns first index on tie (0, NOT 2)
    assert pred == 0

    # Zero token count safety: max(0, 1) = 1
    pred2, scores2 = select_mc_choice_per_token([-2.0, -0.5], [0, 1])
    assert pred2 == 1
    assert scores2 == [-2.0, -0.5]


# ---------------------------------------------------------------------------
# 4. Exact Multi-Format Generative Parser Across ALL 6 Official Formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmt_name", "complexity"),
    [
        ("integer-code-modular", Complexity.PERIODIC),
        ("integer-code-modular", Complexity.SOLVABLE),
        ("spreadsheet-cells-modular", Complexity.PERIODIC),
        ("spreadsheet-cells-modular", Complexity.SOLVABLE),
        ("people-in-rooms", Complexity.PERIODIC),
        ("cube-painting", Complexity.PERIODIC),
        ("status-lights", Complexity.PERIODIC),
        ("ruler", Complexity.PERIODIC),
    ],
)
def test_generative_parser_all_6_official_formats(fmt_name: str, complexity: Complexity) -> None:
    fmt = load_formatter(VENDOR_FORMATS / f"{fmt_name}.yaml")
    src = generate_periodic_source(
        num_variables=4,
        num_values=100,
        min_extra_assignments=12,
        max_extra_assignments=12,
        rng=random.Random(42),
    )
    inst = dict(zip(ALL_FAMILIES, derive_variants(src, families=ALL_FAMILIES), strict=True))[complexity]
    incorrect = generate_incorrect_states(inst, num_distractors=4, rng=random.Random(99))
    rendered = render_instance(inst, fmt, rng=random.Random(7), incorrect_states=incorrect)

    # 1. Exact gold completion parses all m+1 = 5 registers cleanly and scores 1.0 across all metrics
    gold_parsed = parse_state_assertions(rendered.completion, fmt_name)
    assert len(gold_parsed) == 5  # 4 ordinary + 1 scratch register
    perfect = score_generative_completion(
        rendered.completion,
        rendered.completion,
        fmt_name,
        surface_variables=rendered.surface_variables,
        temporary_variable=rendered.temporary_variable,
    )
    assert perfect.gen_em == 1.0
    assert perfect.gen_em_ord == 1.0
    assert perfect.gen_var_acc == 1.0
    assert perfect.gen_string_em == 1.0

    # 2. Leading/trailing whitespace + extra second line still matches first line cleanly
    noisy = f"  \n  {rendered.completion}  \nExtra trailing text ignored."
    s_noisy = score_generative_completion(
        noisy,
        rendered.completion,
        fmt_name,
        surface_variables=rendered.surface_variables,
        temporary_variable=rendered.temporary_variable,
    )
    assert s_noisy.gen_em == 1.0

    # 3. Every official incorrect distractor must score gen_em == 0.0 and gen_em_ord == 0.0
    for wrong in rendered.incorrect_completions:
        ws = score_generative_completion(
            wrong,
            rendered.completion,
            fmt_name,
            surface_variables=rendered.surface_variables,
            temporary_variable=rendered.temporary_variable,
        )
        assert ws.gen_em == 0.0
        assert ws.gen_em_ord == 0.0
        assert 0.0 < ws.gen_var_acc < 1.0  # TMP is fixed to gold so >= 1/5 matches

    # 4. Perturb ONLY TMP -> gen_em == 0.0, gen_em_ord == 1.0, gen_var_acc == 4/5
    tmp_var = rendered.temporary_variable
    assert tmp_var is not None
    tmp_gold_val = gold_parsed[tmp_var]
    fake_val = "9999999" if tmp_gold_val != "9999999" else "8888888"
    # Replace only the last occurrence (which is TMP's value)
    idx = rendered.completion.rfind(tmp_gold_val)
    tmp_wrong = rendered.completion[:idx] + fake_val + rendered.completion[idx + len(tmp_gold_val) :]
    s_tmp = score_generative_completion(
        tmp_wrong,
        rendered.completion,
        fmt_name,
        surface_variables=rendered.surface_variables,
        temporary_variable=tmp_var,
    )
    assert s_tmp.gen_em == 0.0
    assert s_tmp.gen_em_ord == 1.0
    assert s_tmp.gen_var_acc == pytest.approx(4.0 / 5.0)

    # 5. Malformed empty output -> all zeros
    s_empty = score_generative_completion("", rendered.completion, fmt_name)
    assert s_empty.gen_em == 0.0 and s_empty.gen_var_acc == 0.0


# ---------------------------------------------------------------------------
# 5. Streaming Prefix-Once + 5-Way State Fork Numerical Parity (v2.6 & VanillaGDN)
# ---------------------------------------------------------------------------


def _make_sample_records(n: int = 3) -> list[dict]:
    fmt = load_v2_formatters(("integer-code-modular",))[0]
    recs = []
    for i in range(n):
        src = generate_periodic_source(
            num_variables=2,
            num_values=100,
            min_extra_assignments=8,
            max_extra_assignments=12,
            rng=random.Random(100 + i),
        )
        inc = generate_incorrect_states(src, num_distractors=4, rng=random.Random(200 + i))
        ren = render_instance(src, fmt, rng=random.Random(300 + i), incorrect_states=inc)
        recs.append(
            {
                "example_id": f"ex-{i}",
                "formatter": ren.formatter,
                "complexity": ren.complexity,
                "num_variables": ren.num_variables,
                "num_assignments": ren.num_assignments,
                "num_extra_assignments": ren.num_assignments - 3,
                "prefix": ren.prefix,
                "completion": ren.completion,
                "choices": list(ren.choices),
                "correct_choice_index": ren.correct_choice_index,
                "surface_variables": list(ren.surface_variables),
                "temporary_variable": ren.temporary_variable,
                "sensitivity_coverage": ren.sensitivity_coverage,
                "filler_proportion": ren.filler_proportion,
                "filler_distraction": ren.filler_distraction,
            }
        )
    return recs


@pytest.mark.parametrize("arch", ["hyperdelta_v26_pure", "hyperdelta_v26_veto", "vanilla_gdn", "standard_transformer"])
def test_streaming_prefix_once_matches_full_forward_exact(arch: str) -> None:
    torch.manual_seed(0)
    tok = ByteLevelTestTokenizer()
    V = tok.vocab_size

    if arch == "hyperdelta_v26_pure":
        cfg = HyperDeltaV26Config(
            vocab_size=V,
            d_model=64,
            n_heads=4,
            d_ff=128,
            n_prelude_layers=1,
            n_core_layers=1,
            n_coda_layers=1,
            attn_mode="pure_delta",
            thinking_steps=2,
            chunk_size=16,
            stream_chunk_tokens=16,
        )
        model: nn.Module = HyperDeltaRTv26(cfg).eval()
    elif arch == "hyperdelta_v26_veto":
        cfg = HyperDeltaV26Config(
            vocab_size=V,
            d_model=64,
            n_heads=4,
            d_ff=128,
            n_prelude_layers=1,
            n_core_layers=1,
            n_coda_layers=1,
            attn_mode="delta_veto",
            window_size=16,
            thinking_steps=1,
            chunk_size=16,
            stream_chunk_tokens=16,
        )
        model = HyperDeltaRTv26(cfg).eval()
    elif arch == "vanilla_gdn":
        gcfg = VanillaGDNConfig(
            vocab_size=V,
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            beta_max=2.0,
            chunk_size=16,
            stream_chunk_tokens=16,
        )
        model = VanillaGDN(gcfg).eval()
    else:
        tcfg = StateBenchTransformerConfig(
            vocab_size=V,
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            use_rope=True,
        )
        model = StateBenchTransformer(tcfg).eval()

    rec = _make_sample_records(1)[0]
    prefix_ids = tok.encode(rec["prefix"], add_special_tokens=False)
    cont_lists = [tok.encode("\n" + ch, add_special_tokens=False) for ch in rec["choices"]]

    # Streaming prefix-once + 5-way state fork
    stream_adapter = StateBenchModelAdapter(model, tok, device="cpu", chunk_size=32, enforce_fp32_state=True)
    assert stream_adapter.is_streaming is True
    last_logits, state, state_bytes = stream_adapter.prefill_prefix(prefix_ids)
    assert state_bytes > 0
    stream_lps, stream_cnts = stream_adapter.score_continuations_from_state(
        prefix_ids, cont_lists, last_logits=last_logits, state=state
    )

    # Brute-force full forward (forcing non-streaming path)
    full_adapter = StateBenchModelAdapter(model, tok, device="cpu", chunk_size=32)
    full_adapter.is_streaming = False
    full_lps, full_cnts = full_adapter.score_continuations_from_state(prefix_ids, cont_lists)

    assert stream_cnts == full_cnts
    for slp, flp in zip(stream_lps, full_lps, strict=True):
        assert abs(slp - flp) < 1e-3, f"Streaming vs full logprob mismatch ({arch}): {slp} vs {flp}"

    # Verify greedy_generate_from_state matches full-forward greedy decoding bit-for-bit!
    j_ids = tok.encode("\n", add_special_tokens=False)
    gen_stream = stream_adapter.greedy_generate_from_state(
        prefix_ids, max_new_tokens=12, joiner_ids=j_ids, last_logits=last_logits, state=state
    )
    gen_full = full_adapter.greedy_generate_from_state(prefix_ids, max_new_tokens=12, joiner_ids=j_ids)
    assert gen_stream == gen_full


def test_evaluate_records_end_to_end_and_oom_handling() -> None:
    torch.manual_seed(1)
    tok = ByteLevelTestTokenizer()
    recs = _make_sample_records(3)

    # 1. Standard non-streaming Transformer eval with alt-joiner sanity check
    tcfg = StateBenchTransformerConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=2, d_ff=128)
    tmodel = StateBenchTransformer(tcfg).eval()
    report = evaluate_records(
        tmodel,
        tok,
        recs,
        config=EvalConfig(joiner="\n", eval_mc=True, eval_generative=True, check_alt_joiner_n=2, gen_extra_tokens=4),
        device="cpu",
        model_name="tiny_transformer",
    )
    assert report["overall"]["evaluated"] == 3
    assert report["overall"]["oom"] == 0
    assert report["overall"]["alt_joiner_n"] == 2
    assert "mc_acc_pct" in report["overall"]
    assert "gen_em_pct" in report["overall"]
    assert "periodic" in report["by_tier_and_assignments"]

    # 2. Explicit OOM recording (NEVER silent left-truncation!)
    class _AlwaysOOMModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")

    oom_report = evaluate_records(
        _AlwaysOOMModel(),
        tok,
        recs[:2],
        config=EvalConfig(joiner=" ", eval_mc=True, eval_generative=False),
        device="cpu",
        model_name="oom_model",
    )
    assert oom_report["overall"]["total"] == 2
    assert oom_report["overall"]["evaluated"] == 0
    assert oom_report["overall"]["oom"] == 2
    assert "mc_acc_pct" not in oom_report["overall"]


# ---------------------------------------------------------------------------
# 6. Wilson CI, Bucketing, Max-Across-Formats, and Official Baseline Comparison
# ---------------------------------------------------------------------------


def test_wilson_ci_bucketing_and_official_baseline_comparison() -> None:
    # Exact Wilson CI edge cases
    m0, lo0, hi0 = wilson_ci(0, 30)
    assert m0 == 0.0 and lo0 == 0.0 and 10.0 < hi0 < 12.0
    m1, lo1, hi1 = wilson_ci(30, 30)
    assert m1 == 100.0 and 88.0 < lo1 < 90.0 and hi1 == 100.0
    m5, lo5, hi5 = wilson_ci(15, 30)
    assert m5 == 50.0 and abs((50.0 - lo5) - (hi5 - 50.0)) < 0.05
    mn, _, _ = wilson_ci(0, 0)
    assert math.isnan(mn)

    # Bucketing boundary checks
    assert assign_log2_bucket(8) == "[8, 16)"
    assert assign_log2_bucket(15) == "[8, 16)"
    assert assign_log2_bucket(16) == "[16, 32)"
    assert assign_log2_bucket(256) == "[256, 512)"
    assert assign_log2_bucket(64000) == "[32768, 65536)"

    assert assign_token_stratum(0) == "tokens_under_2k"
    assert assign_token_stratum(2047) == "tokens_under_2k"
    assert assign_token_stratum(2048) == "tokens_4k"
    assert assign_token_stratum(65535) == "tokens_64k"
    assert assign_token_stratum(65536) == "tokens_128k"
    assert assign_token_stratum(1048576) == "tokens_2m_plus"

    assert assign_sensitivity_decile(0.0) == "[0%, 10%)"
    assert assign_sensitivity_decile(0.75) == "[70%, 80%)"
    assert assign_sensitivity_decile(1.0) == "[90%, 100%]"

    # Synthetic multi-format results -> verify max_across_formats + official_baselines.json comparison
    synth = [
        InstanceEvalResult(
            example_id="1", formatter="integer-code-modular", complexity="periodic",
            num_variables=4, num_assignments=4000, num_extra_assignments=3995,
            token_length=12000, token_stratum="tokens_16k", sensitivity_coverage=0.82,
            filler_proportion=0.0, filler_distraction=None, status="ok",
            mc_correct=1.0, gen_em=1.0, gen_em_ord=1.0, gen_var_acc=1.0, gen_string_em=1.0,
        ),
        InstanceEvalResult(
            example_id="2", formatter="spreadsheet-cells-modular", complexity="periodic",
            num_variables=4, num_assignments=4000, num_extra_assignments=3995,
            token_length=12000, token_stratum="tokens_16k", sensitivity_coverage=0.82,
            filler_proportion=0.0, filler_distraction=None, status="ok",
            mc_correct=0.0, gen_em=0.0, gen_em_ord=0.0, gen_var_acc=0.2, gen_string_em=0.0,
        ),
    ]
    agg = aggregate_eval_results(synth, model_name="HyperDelta-RT-v2.6")
    # Max across formats picks integer-code-modular (100.0%) over spreadsheet-cells-modular (0.0%)
    assert agg["max_across_formats"]["periodic"]["tokens_16k"]["mc_acc_pct"] == 100.0
    assert agg["max_across_formats"]["periodic"]["tokens_16k"]["best_formatter"] == "integer-code-modular"

    comp_dt = compare_against_official_baselines(agg, mode="direct_trained")
    assert "periodic" in comp_dt["tiers"]
    row = comp_dt["tiers"]["periodic"][0]
    assert row["assignment_range"] == "[2048, 4096)"
    assert row["official_275m"]["GDN (±, 275M)"] == pytest.approx(97.06)
    assert "HyperDelta-RT-v2.6" in comp_dt["markdown"]

    comp_fr = compare_against_official_baselines(agg, mode="frontier_generative")
    assert comp_fr["tiers"]["periodic"][0]["frontier"]["claude-opus-5-5"] == pytest.approx(83.33)
    assert comp_fr["tiers"]["periodic"][0]["frontier"]["gemini-3.8-flash"] == pytest.approx(13.33)

    comp_pt = compare_against_official_baselines(agg, mode="pretrained_mc")
    assert comp_pt["tiers"]["periodic"][0]["ours_max_mc_pct"] == 100.0


def test_runtime_T_scaling_and_test_ids_file_roundtrip(tmp_path: Path) -> None:
    # 1. Verify SemanticIdSet loads plain `semantics/test.ids` format as well as JSON
    ids_txt = tmp_path / "test.ids"
    ids_txt.write_text("abc123\ndef456\n", encoding="utf-8")
    loaded = SemanticIdSet.load(ids_txt)
    assert loaded.instance_ids == frozenset({"abc123", "def456"})
    assert loaded.source_instance_ids == frozenset({"abc123", "def456"})

    # 2. Verify HyperDeltaRTv26 runtime T=1 vs T=2 eval works with flat O(1) fp32 state
    torch.manual_seed(7)
    tok = ByteLevelTestTokenizer()
    cfg = HyperDeltaV26Config(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_prelude_layers=1,
        n_core_layers=1,
        n_coda_layers=1,
        attn_mode="horizon_split",
        window_size=16,
        thinking_steps=1,
        chunk_size=16,
        stream_chunk_tokens=16,
    )
    model = HyperDeltaRTv26(cfg).eval()
    recs = _make_sample_records(2)
    r1 = evaluate_records(
        model, tok, recs[:1],
        config=EvalConfig(joiner="\n", eval_mc=True, eval_generative=True, num_steps=1, chunk_size=32, gen_extra_tokens=4),
        device="cpu", model_name="v26_T1",
    )
    # Build a 4x-longer sequence to prove strictly flat O(1) state memory independent of N at T=2
    long_rec = dict(recs[0])
    long_rec["prefix"] = recs[0]["prefix"] + " a <- 1; b <- 2;" * 40
    r2_short = evaluate_records(
        model, tok, [recs[0]],
        config=EvalConfig(joiner="\n", eval_mc=True, eval_generative=True, num_steps=2, chunk_size=32, gen_extra_tokens=4),
        device="cpu", model_name="v26_T2_short",
    )
    r2_long = evaluate_records(
        model, tok, [long_rec],
        config=EvalConfig(joiner="\n", eval_mc=True, eval_generative=True, num_steps=2, chunk_size=32, gen_extra_tokens=4),
        device="cpu", model_name="v26_T2_long",
    )
    assert r1["overall"]["evaluated"] == 1 and r2_short["overall"]["evaluated"] == 1 and r2_long["overall"]["evaluated"] == 1
    assert r1["eval_config"]["num_steps"] == 1 and r2_short["eval_config"]["num_steps"] == 2
    # State memory is strictly O(1) independent of sequence length N!
    assert r2_short["overall"]["state_mb"] > 0
    assert r2_long["overall"]["state_mb"] == r2_short["overall"]["state_mb"]


# ---------------------------------------------------------------------------
# 7. Verifier Audit Regression Tests (D2, D4, D5, D6)
# ---------------------------------------------------------------------------


class _MergingBPETestTokenizer:
    """Mock cl100k/Dolma2-style BPE tokenizer that merges `;\\n`, `:\\n`, and forward spaces ` a`/` A`."""

    TOK_SEMI_NL = 260
    TOK_COLON_NL = 261
    TOK_SP_A = 262
    TOK_SP_LOWER_A = 263
    TOK_SP_C = 264
    TOK_SP_L = 265

    def __init__(self) -> None:
        self.vocab_size = 270
        self.eos_token_id = 256
        self.pad_token_id = 257
        self._merges = [
            (";\n", self.TOK_SEMI_NL),
            (":\n", self.TOK_COLON_NL),
            (" A", self.TOK_SP_A),
            (" a", self.TOK_SP_LOWER_A),
            (" c", self.TOK_SP_C),
            (" l", self.TOK_SP_L),
        ]
        self._id_to_str = {tid: s for s, tid in self._merges}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for seq, tid in self._merges:
                if text.startswith(seq, i):
                    out.append(tid)
                    i += len(seq)
                    matched = True
                    break
            if not matched:
                out.append(ord(text[i]))
                i += 1
        if add_special_tokens:
            out.append(self.eos_token_id)
        return out

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        for tid in token_ids:
            t = int(tid)
            if t in (self.eos_token_id, self.pad_token_id):
                if skip_special_tokens:
                    continue
            if t in self._id_to_str:
                parts.append(self._id_to_str[t])
            elif 0 <= t < 256:
                parts.append(chr(t))
        return "".join(parts)


def test_d2_bpe_semicolon_colon_newline_merge_zero_fallbacks() -> None:
    """Regression test for Audit D2: cl100k/Dolma2 `;\n` & `:\n` merges produce 0 fallbacks & exact train parity."""
    from experiments.statebench.evaluator import _prepare_prefill_and_continuations

    tok = _MergingBPETestTokenizer()
    for fmt_name in ("integer-code-modular", "spreadsheet-cells-modular", "people-in-rooms", "cube-painting", "status-lights"):
        fmt = load_formatter(VENDOR_FORMATS / f"{fmt_name}.yaml")
        src = generate_periodic_source(num_variables=2, num_values=100, min_extra_assignments=8, max_extra_assignments=8, rng=random.Random(11))
        inc = generate_incorrect_states(src, num_distractors=4, rng=random.Random(12))
        ren = render_instance(src, fmt, rng=random.Random(13), incorrect_states=inc)

        # Phase 2 DT mode (joiner="\n"): prefill_ids + gold_cont == tokenize_example(prefix, completion)[:-1]
        bare_nl, prefill_nl, conts_nl, fb_nl = _prepare_prefill_and_continuations(
            ren.prefix, ren.choices, "\n", tok
        )
        assert fb_nl == 0, f"Unexpected BPE fallback on {fmt_name} with joiner='\\n'"
        assert prefill_nl[-1] in (tok.TOK_SEMI_NL, tok.TOK_COLON_NL)
        gold_cont = conts_nl[ren.correct_choice_index]
        train_ex = tokenize_example(ren.prefix, ren.completion, tok, joiner="\n", append_eos=False)
        assert prefill_nl + gold_cont == train_ex.input_ids

        # Phase 3 olmo-eval mode (joiner=" "): bare prefix prefilled, forward-space BPE token preserved
        bare_sp, prefill_sp, conts_sp, fb_sp = _prepare_prefill_and_continuations(
            ren.prefix, ren.choices, " ", tok
        )
        assert fb_sp == 0, f"Unexpected BPE fallback on {fmt_name} with joiner=' '"
        assert prefill_sp == bare_sp
        assert prefill_sp + conts_sp[ren.correct_choice_index] == tok.encode(ren.prefix + " " + ren.completion)


def test_d4_assert_fp32_stream_state_catches_nested_bf16_core_state() -> None:
    """Regression test for Audit D4: `_assert_fp32_stream_state` catches bf16 inside nested `core_states[t][l]`."""
    from experiments.statebench.evaluator import _assert_fp32_stream_state

    torch.manual_seed(0)
    cfg = HyperDeltaV26Config(
        vocab_size=64, d_model=32, n_heads=2, d_ff=64,
        n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
        attn_mode="pure_delta", thinking_steps=2, chunk_size=8, stream_chunk_tokens=8,
    )
    model = HyperDeltaRTv26(cfg).eval()
    _, st = model.prefill_streaming(torch.randint(0, 64, (1, 16)), chunk_size=8, num_steps=2)
    assert _assert_fp32_stream_state(st) > 0

    # Corrupt a single nested core block state to bfloat16 -> MUST raise RuntimeError!
    corrupted = st.clone()
    corrupted.core_states[1][1].delta_state = corrupted.core_states[1][1].delta_state.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="PROTOCOL VIOLATION.*core_states"):
        _assert_fp32_stream_state(corrupted)


def test_d5_non_streaming_greedy_allows_leading_newline() -> None:
    """Regression test for Audit D5: non-streaming greedy decode does NOT truncate on leading `\\n`."""
    tok = ByteLevelTestTokenizer()
    target_out = tok.encode("\na ?= 10; b ?= 20;\n", add_special_tokens=False)

    class _ScriptedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.step = 0

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            B, L = input_ids.shape
            logits = torch.full((B, L, tok.vocab_size), -10.0)
            tok_id = target_out[min(self.step, len(target_out) - 1)]
            logits[:, -1, tok_id] = 10.0
            self.step += 1
            return logits

    adapter = StateBenchModelAdapter(_ScriptedModel(), tok, device="cpu")
    assert adapter.is_streaming is False
    out = adapter.greedy_generate_from_state([ord("x")], max_new_tokens=32, stop_on_newline=True)
    assert out.strip() == "a ?= 10; b ?= 20;"


def test_d6_load_statebench_checkpoint_all_valid_archs(tmp_path: Path) -> None:
    """Regression test for Audit D6: `load_statebench_checkpoint` supports ALL `VALID_ARCHS` incl. `_pm` & `_nope`."""
    from experiments.statebench.baselines import VALID_ARCHS, build_matched_model
    from experiments.statebench.evaluator import load_statebench_checkpoint

    tok = ByteLevelTestTokenizer()
    for arch in ("vanilla_gdn_pm", "standard_transformer_nope", "hyperdelta_v26"):
        assert arch in VALID_ARCHS
        model = build_matched_model(arch, vocab_size=tok.vocab_size, target_params=200_000, d_model=64, n_layers=2)
        if hasattr(model, "v26_config"):
            cfg_dict = model.v26_config.to_dict()
        elif hasattr(model, "gdn_config"):
            cfg_dict = model.gdn_config.to_dict()
        else:
            cfg_dict = model.tb_config.to_dict()
        # Include an extraneous metadata key to verify safe filtering
        cfg_dict["extra_metadata_field"] = "ignore_me"
        ckpt_path = tmp_path / f"{arch}.pt"
        torch.save({"arch": arch, "config": cfg_dict, "state_dict": model.state_dict()}, ckpt_path)

        # Monkeypatch tokenizer loader? Better: pass a local check via direct state_dict load + skip HF download
        # Verify architecture instantiation path by temporarily patching load_statebench_tokenizer
        import experiments.statebench.evaluator as ev_mod
        orig_loader = ev_mod.load_statebench_tokenizer
        try:
            ev_mod.load_statebench_tokenizer = lambda *a, **kw: tok  # type: ignore[assignment]
            loaded_model, loaded_tok = load_statebench_checkpoint(ckpt_path, device="cpu", dtype=torch.float32)
        finally:
            ev_mod.load_statebench_tokenizer = orig_loader
        assert loaded_tok is tok
        assert type(loaded_model) is type(model)


