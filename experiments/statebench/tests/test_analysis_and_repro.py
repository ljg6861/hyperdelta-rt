"""CPU-only unit tests for Phase 4 statistical analysis, plotting, and 1-command reproducibility CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest
import torch

from experiments.statebench.analyze_and_plot import (
    PALETTE,
    REPO_ROOT,
    _classify_style,
    _extract_ablations_from_multiseed,
    _format_display_name,
    _strip_seed_suffix,
    _to_portable_path,
    aggregate_multiseed_runs,
    paired_bootstrap_from_predictions,
    paired_bootstrap_test,
    run_analysis_and_plots,
    summarize_seeds,
    unpaired_bootstrap_from_counts,
)
from experiments.statebench.evaluator import EvalConfig, aggregate_eval_results, InstanceEvalResult
from experiments.statebench.train_statebench import build_arg_parser as build_train_parser
from scripts.reproduce_statebench_sota import build_full_gpu_plan


def test_paired_bootstrap_exact_symmetry_and_significance() -> None:
    assert not torch.cuda.is_available()
    # Significant gain: 28/30 vs 12/30 on aligned examples
    a = [1.0] * 28 + [0.0] * 2
    b = [1.0] * 12 + [0.0] * 18
    res = paired_bootstrap_test(a, b, n_resamples=10_000, seed=42)
    assert res.n_paired == 30
    assert res.paired is True
    assert res.delta_pct == pytest.approx((28 - 12) / 30 * 100.0, abs=0.01)
    assert res.ci95_low_pct > 25.0 and res.ci95_high_pct < 80.0
    assert res.p_value_two_sided < 0.001

    # Identical arrays -> delta=0, p=1.0
    eq = paired_bootstrap_test(a, a, n_resamples=2000, seed=42)
    assert eq.delta_pct == 0.0
    assert eq.p_value_two_sided == 1.0


def test_paired_bootstrap_example_id_alignment_ignores_oom_and_order() -> None:
    preds_a = [
        {"example_id": "id_3", "status": "ok", "mc_correct": 1.0},
        {"example_id": "id_1", "status": "ok", "mc_correct": 1.0},
        {"example_id": "id_2", "status": "ok", "mc_correct": 0.0},
        {"example_id": "id_oom", "status": "OOM", "mc_correct": None},
    ]
    preds_b = [
        {"example_id": "id_1", "status": "ok", "mc_correct": 0.0},
        {"example_id": "id_2", "status": "ok", "mc_correct": 0.0},
        {"example_id": "id_3", "status": "ok", "mc_correct": 0.0},
        {"example_id": "id_extra", "status": "ok", "mc_correct": 1.0},
    ]
    res = paired_bootstrap_from_predictions(preds_a, preds_b, metric="mc_correct", n_resamples=2000, seed=7)
    assert res.n_paired == 3
    assert res.mean_a_pct == pytest.approx(66.667, abs=0.01)
    assert res.mean_b_pct == 0.0
    assert res.delta_pct == pytest.approx(66.667, abs=0.01)


def test_unpaired_bootstrap_from_counts() -> None:
    res = unpaired_bootstrap_from_counts(29, 30, 1, 30, n_resamples=5000, seed=99)
    assert res.paired is False
    assert res.delta_pct > 90.0
    assert res.p_value_two_sided < 0.001


def test_multiseed_grouping_and_ablation_extraction() -> None:
    assert _strip_seed_suffix("p2_periodic_v26_pure_delta_T4_s42") == "v26_pure_delta_T4"
    assert _strip_seed_suffix("p2_solvable_v26_pure_delta_T4_seed137") == "v26_pure_delta_T4"
    assert _strip_seed_suffix("p3_r-trivial_v26_horizon_split_s2026") == "v26_horizon_split"

    s = summarize_seeds([90.0, 92.0, 94.0])
    assert s["n_seeds"] == 3
    assert s["mean"] == 92.0
    assert s["std"] == 2.0

    mock_reports = [
        {
            "model_name": f"p2_periodic_v26_pure_delta_T4_s{seed}",
            "eval_config": {"num_steps": 4},
            "by_tier_and_assignments": {
                "periodic": {
                    "[128, 256)": {"mc_acc_pct": 100.0},
                    "[1024, 2048)": {"mc_acc_pct": acc},
                }
            },
        }
        for seed, acc in [(42, 88.0), (137, 90.0), (2026, 92.0)]
    ]
    agg = aggregate_multiseed_runs(mock_reports)
    assert "v26_pure_delta_T4" in agg
    assert agg["v26_pure_delta_T4"]["periodic"]["[1024, 2048)"]["mean"] == 90.0
    assert agg["v26_pure_delta_T4"]["periodic"]["[1024, 2048)"]["std"] == 2.0

    abls = _extract_ablations_from_multiseed(agg, mock_reports)
    assert abls["ablation_c_stale_copy"]["v26_pure_delta_T4"]["mean"] == 90.0
    assert abls["ablation_c_stale_copy"]["v26_pure_delta_T4"]["std"] == 2.0
    assert abls["ablation_b_t_scaling"]["v2.6 (Lyapunov Brake=True)"] == [(4, 90.0)]


def test_evaluator_per_example_and_analysis_slices(tmp_path: Path) -> None:
    rows_a = [
        InstanceEvalResult(
            example_id=f"ex_{i}",
            formatter="integer-code-modular",
            complexity="periodic",
            num_variables=4,
            num_assignments=512 if i >= 5 else 64,
            num_extra_assignments=508 if i >= 5 else 60,
            token_length=1024,
            token_stratum="tokens_under_2k",
            sensitivity_coverage=0.5,
            filler_proportion=0.0,
            filler_distraction=None,
            status="ok",
            mc_correct=1.0,
            gen_em=1.0,
        )
        for i in range(10)
    ]
    rows_b = [
        InstanceEvalResult(
            example_id=f"ex_{i}",
            formatter="integer-code-modular",
            complexity="periodic",
            num_variables=4,
            num_assignments=512 if i >= 5 else 64,
            num_extra_assignments=508 if i >= 5 else 60,
            token_length=1024,
            token_stratum="tokens_under_2k",
            sensitivity_coverage=0.5,
            filler_proportion=0.0,
            filler_distraction=None,
            status="ok",
            mc_correct=0.0 if i >= 5 else 1.0,
            gen_em=0.0,
        )
        for i in range(10)
    ]
    rep_a = aggregate_eval_results(rows_a, model_name="p2_periodic_v26_pure_delta_s42", config=EvalConfig(num_steps=4))
    rep_b = aggregate_eval_results(rows_b, model_name="p2_periodic_vanilla_gdn_pm_s42", config=EvalConfig(num_steps=1))
    assert len(rep_a["per_example"]) == 10

    runs_dir = tmp_path / "runs"
    (runs_dir / "a").mkdir(parents=True)
    (runs_dir / "b").mkdir(parents=True)
    (runs_dir / "a" / "eval_periodic.json").write_text(json.dumps(rep_a), encoding="utf-8")
    (runs_dir / "b" / "eval_periodic.json").write_text(json.dumps(rep_b), encoding="utf-8")

    summary = run_analysis_and_plots(
        runs_dir=runs_dir,
        figures_dir=tmp_path / "figs",
        n_bootstrap=1000,
        seed=42,
    )
    assert summary["runs_discovered"] == 2
    slices_seen = {(x["slice"], x["metric"]) for x in summary["paired_bootstrap_comparisons"]}
    assert ("overall", "mc_correct") in slices_seen
    assert ("ool_gt_256", "mc_correct") in slices_seen
    assert ("tier:periodic", "gen_em") in slices_seen
    figs_dir = tmp_path / "figs"
    for fp in summary["figures"].values():
        assert "\\" not in fp and not Path(fp).is_absolute()
        cand = figs_dir / fp
        assert cand.is_file() and cand.stat().st_size > 20_000
    summary_raw = (figs_dir / "analysis_summary.json").read_text(encoding="utf-8")
    for forbidden in (":\\", ":/", "/Users/", "/home/"):
        assert forbidden not in summary_raw, f"Hardcoded path leaked in analysis_summary.json: {forbidden}"
    assert (
        _to_portable_path(REPO_ROOT / "results" / "statebench" / "figures" / "fig1_statebench_tier1_4_ool_scaling.png")
        == "results/statebench/figures/fig1_statebench_tier1_4_ool_scaling.png"
    )


def test_fig2_ema_live_tsweep_isolation_and_v27_support(tmp_path: Path) -> None:
    """Verify Fig-2 full-population OOL, NL 5-format, EMA shadow, probe, `.live.json`, and T-sweep isolation + v2.7.1 S=2 grouping."""
    def _make_rows(n_id: int, n_ool: int, *, ool_mc_ok: int, ool_em_ok: int, prefix: str = "ex") -> list[InstanceEvalResult]:
        rows: list[InstanceEvalResult] = []
        for i in range(n_id):
            rows.append(
                InstanceEvalResult(
                    example_id=f"{prefix}_id_{i}",
                    formatter="integer-code-modular",
                    complexity="periodic",
                    num_variables=4,
                    num_assignments=64,
                    num_extra_assignments=60,
                    token_length=512,
                    token_stratum="tokens_under_2k",
                    sensitivity_coverage=0.5,
                    filler_proportion=0.0,
                    filler_distraction=None,
                    status="ok",
                    mc_correct=1.0,
                    gen_em=1.0,
                )
            )
        for i in range(n_ool):
            n_asg = 256 if i < (n_ool // 2) else 512
            rows.append(
                InstanceEvalResult(
                    example_id=f"{prefix}_ool_{i}",
                    formatter="integer-code-modular",
                    complexity="periodic",
                    num_variables=4,
                    num_assignments=n_asg,
                    num_extra_assignments=n_asg - 4,
                    token_length=2048,
                    token_stratum="tokens_4k",
                    sensitivity_coverage=0.5,
                    filler_proportion=0.0,
                    filler_distraction="easy",
                    status="ok",
                    mc_correct=1.0 if i < ool_mc_ok else 0.0,
                    gen_em=1.0 if i < ool_em_ok else 0.0,
                )
            )
        return rows

    runs_dir = tmp_path / "runs"

    # 1a) v2.7.1 Flagship s42 + Fig-2 + probe_st9000 (must be skipped!) + EMA + .live.json
    d_v271_42 = runs_dir / "p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42"
    d_v271_42.mkdir(parents=True)
    rep_v271_42 = aggregate_eval_results(
        _make_rows(4, 8, ool_mc_ok=8, ool_em_ok=7),
        model_name="p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42",
        config=EvalConfig(num_steps=1),
    )
    (d_v271_42 / "eval_periodic_last_T1.json").write_text(json.dumps(rep_v271_42), encoding="utf-8")

    rep_v271_fig2 = aggregate_eval_results(
        _make_rows(0, 16, ool_mc_ok=15, ool_em_ok=12, prefix="fig2"),
        model_name="p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42",
        config=EvalConfig(num_steps=1),
    )
    rep_v271_fig2["fig2_ool_slice"] = {
        "n_buckets": 2,
        "macro_mc_acc_pct": 93.75,
        "macro_gen_em_pct": 75.0,
        "by_bucket": {
            "[256, 512)": {"n": 8, "mc_acc_pct": 100.0, "gen_em_pct": 100.0},
            "[512, 1024)": {"n": 8, "mc_acc_pct": 87.5, "gen_em_pct": 50.0},
        },
    }
    (d_v271_42 / "eval_periodic_fig2_full1152_T1.json").write_text(json.dumps(rep_v271_fig2), encoding="utf-8")
    (d_v271_42 / "probe_st9000_periodic_fig2_full1152_T1.json").write_text(json.dumps(rep_v271_fig2), encoding="utf-8")

    rep_v271_ema = dict(rep_v271_42)
    rep_v271_ema["use_ema"] = True
    (d_v271_42 / "eval_periodic_last_ema_T1.json").write_text(json.dumps(rep_v271_ema), encoding="utf-8")
    (d_v271_42 / "eval_periodic_last_T1.json.live.json").write_text(json.dumps(rep_v271_42), encoding="utf-8")

    # 1b) colab_p2i_v271_38M_sparse_k2_L4to9_15k_275M_s2026 must group into the SAME S=2 v2.7.1 group!
    d_v271_2026 = runs_dir / "colab_p2i_v271_38M_sparse_k2_L4to9_15k_275M_s2026"
    d_v271_2026.mkdir(parents=True)
    rep_v271_2026 = aggregate_eval_results(
        _make_rows(4, 8, ool_mc_ok=7, ool_em_ok=6),
        model_name="colab_p2i_v271_38M_sparse_k2_L4to9_15k_275M_s2026",
        config=EvalConfig(num_steps=1),
    )
    (d_v271_2026 / "eval_periodic_T1.json").write_text(json.dumps(rep_v271_2026), encoding="utf-8")

    # 2) colab_p2h v2.6.5 with SAME model_name across T4 (n=12), T1/T8 sub-evals (n=4), EMA (n=12), and Fig-2 (n=16)
    d_p2h = runs_dir / "colab_p2h_v265_38M_1101_lr6e4_325M_s42"
    d_p2h.mkdir(parents=True)
    rep_p2h_t4 = aggregate_eval_results(
        _make_rows(4, 8, ool_mc_ok=6, ool_em_ok=4),
        model_name="colab_p2h_v265_38M_1101_lr6e4_325M_s42",
        config=EvalConfig(num_steps=4),
    )
    (d_p2h / "eval_periodic_T4.json").write_text(json.dumps(rep_p2h_t4), encoding="utf-8")
    rep_p2h_t1 = aggregate_eval_results(
        _make_rows(2, 2, ool_mc_ok=1, ool_em_ok=1),
        model_name="colab_p2h_v265_38M_1101_lr6e4_325M_s42",
        config=EvalConfig(num_steps=1),
    )
    (d_p2h / "eval_periodic_T1.json").write_text(json.dumps(rep_p2h_t1), encoding="utf-8")
    rep_p2h_t8 = aggregate_eval_results(
        _make_rows(2, 2, ool_mc_ok=2, ool_em_ok=1),
        model_name="colab_p2h_v265_38M_1101_lr6e4_325M_s42",
        config=EvalConfig(num_steps=8),
    )
    (d_p2h / "eval_periodic_T8.json").write_text(json.dumps(rep_p2h_t8), encoding="utf-8")
    rep_p2h_ema = dict(rep_p2h_t4)
    rep_p2h_ema["use_ema"] = True
    (d_p2h / "eval_periodic_ema_T4.json").write_text(json.dumps(rep_p2h_ema), encoding="utf-8")
    rep_p2h_fig2 = aggregate_eval_results(
        _make_rows(0, 16, ool_mc_ok=12, ool_em_ok=8, prefix="fig2"),
        model_name="colab_p2h_v265_38M_1101_lr6e4_325M_s42",
        config=EvalConfig(num_steps=4),
    )
    (d_p2h / "eval_periodic_fig2_full1152_T4.json").write_text(json.dumps(rep_p2h_fig2), encoding="utf-8")

    # 3) Matched 38M GDN± + Fig-2 (without fig2_ool_slice key)
    d_gdn = runs_dir / "p2h_gdn_pm_38M_15k_275M_s42"
    d_gdn.mkdir(parents=True)
    rep_gdn = aggregate_eval_results(
        _make_rows(4, 8, ool_mc_ok=5, ool_em_ok=3),
        model_name="p2h_gdn_pm_38M_15k_275M_s42",
        config=EvalConfig(num_steps=1),
    )
    (d_gdn / "eval_periodic_last_T1.json").write_text(json.dumps(rep_gdn), encoding="utf-8")
    rep_gdn_fig2 = aggregate_eval_results(
        _make_rows(0, 16, ool_mc_ok=10, ool_em_ok=6, prefix="fig2"),
        model_name="p2h_gdn_pm_38M_15k_275M_s42_fig2_full1152",
        config=EvalConfig(num_steps=1),
    )
    (d_gdn / "eval_periodic_fig2_full1152_T1.json").write_text(json.dumps(rep_gdn_fig2), encoding="utf-8")

    # 4) Phase 3 NL 5-format run with RAW + EMA Fig-2 (must NOT collide!) and eval_nl_* (must NOT pollute Phase 2!)
    d_p3 = runs_dir / "colab_p3_v271_38M_sparse_k2_L4to9_5fmt_s42"
    d_p3.mkdir(parents=True)
    (d_p3 / "eval_nl_people-in-rooms--periodic_raw_T1.json").write_text(json.dumps(rep_gdn), encoding="utf-8")
    (d_p3 / "eval_periodic_fig2_full1152_T1.json").write_text(json.dumps(rep_p2h_fig2), encoding="utf-8")
    rep_p3_f2_ema = dict(rep_p2h_fig2)
    rep_p3_f2_ema["use_ema"] = True
    (d_p3 / "eval_periodic_fig2_full1152_ema_T1.json").write_text(json.dumps(rep_p3_f2_ema), encoding="utf-8")

    # 5) Intermediate probe report should be excluded from canonical headline stats
    d_probe = runs_dir / "colab_p2f_v264_c2e_49M_161_325M_s42"
    d_probe.mkdir(parents=True)
    (d_probe / "eval_periodic_st10000_probe208_T4.json").write_text(json.dumps(rep_p2h_t1), encoding="utf-8")

    # Style & display name recognition for v2.7.1 + v2.7
    assert _classify_style("p2i_v271_38M_sparse_k2_L4to9_15k_275M") == (PALETTE["v271_sparse"], "*", "-")
    assert _classify_style("p2i_v27_38M_k2_1200_15k_275M") == (PALETTE["v27_k2"], "*", "-")
    assert "v2.7.1" in _format_display_name("p2i_v271_38M_sparse_k2_L4to9_15k_275M")
    assert _strip_seed_suffix("colab_p2i_v271_38M_sparse_k2_L4to9_15k_275M_s2026") == "p2i_v271_38M_sparse_k2_L4to9_15k_275M"

    summary = run_analysis_and_plots(
        runs_dir=runs_dir,
        figures_dir=tmp_path / "figs",
        n_bootstrap=500,
        seed=42,
    )
    assert summary["runs_discovered"] == 4  # v2.7.1 s42 + s2026 + colab_p2h + p2h_gdn_pm
    assert summary["fig2_reports_discovered"] == 5  # v2.7.1 s42 + colab_p2h + gdn + p3 RAW + p3 EMA (probe skipped!)
    assert summary["nl_reports_discovered"] == 1
    assert summary["ema_reports_isolated"] == 2

    # Exact multi-seed grouping: v2.7.1 has n_seeds=2 (s42 + colab s2026), single-seed runs have n_seeds=1!
    for b, st in summary["multiseed_mc_by_assignments"]["p2i_v271_38M_sparse_k2_L4to9_15k_275M"]["periodic"].items():
        assert st["n_seeds"] == 2, f"v2.7.1/{b} expected n_seeds=2, got {st['n_seeds']}"
    for single_g in ("colab_p2h_v265_38M_1101_lr6e4_325M", "p2h_gdn_pm_38M_15k_275M"):
        for b, st in summary["multiseed_mc_by_assignments"][single_g]["periodic"].items():
            assert st["n_seeds"] == 1, f"{single_g}/{b} inflated to n_seeds={st['n_seeds']}"

    # Isolated Fig-2 full-population summary preserves BOTH p3 RAW and p3 EMA without collision!
    assert set(summary["fig2_full_ool"].keys()) == {
        "p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42",
        "colab_p2h_v265_38M_1101_lr6e4_325M_s42",
        "p2h_gdn_pm_38M_15k_275M_s42",
        "colab_p3_v271_38M_sparse_k2_L4to9_5fmt_s42",
        "colab_p3_v271_38M_sparse_k2_L4to9_5fmt_s42_ema",
    }
    assert summary["fig2_full_ool"]["p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42"]["macro_mc_acc_pct"] == 93.75
    assert summary["fig2_full_ool"]["p2h_gdn_pm_38M_15k_275M_s42"]["macro_mc_acc_pct"] == 62.5
    assert "colab_p3_v271_38M_sparse_k2_L4to9_5fmt_s42" in summary["nl_5format_summary"]

    f2_pairs = {
        (x["model_a"], x["model_b"], x["slice"], x["metric"]): x
        for x in summary["fig2_paired_bootstrap"]
    }
    ov_key = (
        "p2h_gdn_pm_38M_15k_275M_s42",
        "p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42",
        "overall_fig2",
        "mc_correct",
    )
    alt_ov_key = (ov_key[1], ov_key[0], ov_key[2], ov_key[3])
    assert ov_key in f2_pairs or alt_ov_key in f2_pairs
    ov_entry = f2_pairs.get(ov_key) or f2_pairs[alt_ov_key]
    assert ov_entry["n_paired"] == 16

    # Built-in fig2_ool_slice present in canonical headline bootstrap comparisons
    hl_slices = {(x["slice"], x["metric"]) for x in summary["paired_bootstrap_comparisons"]}
    assert ("fig2_ool_slice", "mc_correct") in hl_slices

    # Exact Phase 4 figure names & zero path leaks in serialized analysis_summary.json
    assert summary["figures"]["fig1"].endswith("fig1_statebench_tier1_4_ool_scaling.png")
    assert summary["figures"]["fig2"].endswith("fig2_mechanistic_ablations_abc.png")
    assert summary["figures"]["fig3"].endswith("fig3_v271_mechanistic_and_nl_5format.png")
    summary_raw = (tmp_path / "figs" / "analysis_summary.json").read_text(encoding="utf-8")
    for forbidden in (":\\", ":/", "/Users/", "/home/"):
        assert forbidden not in summary_raw, f"Hardcoded path leaked: {forbidden}"


def test_full_gpu_plan_commands_parse_cleanly(tmp_path: Path) -> None:
    cmds = build_full_gpu_plan(
        data_root=tmp_path / "data",
        runs_root=tmp_path / "runs",
        tokenizer_path="allenai/Olmo-3-1025-7B",
        seeds=(42,),
        execute=False,
    )
    train_parser = build_train_parser()
    train_cmds = [c for c in cmds if c[1].endswith("train_statebench.py")]
    eval_cmds = [c for c in cmds if c[1].endswith("evaluator.py")]
    assert len(train_cmds) == 4 * 8  # 4 tiers x 8 model variants (incl. v2.7.1 Sparse k=2 L4..L9)
    assert len(eval_cmds) == 4 * 8
    v271_seen = 0
    for c in train_cmds:
        parsed = train_parser.parse_args(c[2:])
        assert parsed.target_params == 35_000_000
        assert parsed.d_emb == 128
        if "v271_sparse_k2_L4to9_T1" in str(parsed.output_dir):
            v271_seen += 1
            assert parsed.n_householder == 2
            assert parsed.householder_layers == "4,5,6,7,8,9"
            assert parsed.b1_bias_init == pytest.approx(-2.5)
            assert parsed.n_prelude_layers == 12
            assert parsed.n_core_layers == 0
            assert parsed.n_coda_layers == 0
            assert parsed.no_dw_conv is True
            assert parsed.prelude_dw_conv is True
            assert parsed.delta_gate_init == "long_overwrite"
    assert v271_seen == 4
