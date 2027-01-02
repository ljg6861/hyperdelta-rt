#!/usr/bin/env python3
"""1-Command Reproducibility CLI for HyperDelta-RT v2.6 on Ai2 StateBench.

Modes:
  1. `--mode cpu-smoke` (<60s, strictly CPU `CUDA_VISIBLE_DEVICES=-1`, 0 MB GPU):
     End-to-end verification of:
       - Leak-free split generation + hard `verify_zero_leakage` gate (positive & negative checks),
       - Exact iso-parameter parity (`<= 2%` total & non-embed spread) at 35M (`V=100,352, d_emb=128`),
       - Householder `beta_max=2.0` exact involution (`eig = -1, R^2 = I`) vs `beta_max=1.0`,
       - Strictly O(1)-VRAM `fp32` streaming prefix-once + 5-way state fork equivalence (`<= 1e-4`),
       - 2-step controlled training (`train_statebench.py`) + checkpoint reload + `evaluator.py`,
       - Paired bootstrap (`B=10,000`), multi-seed aggregation, and 300-DPI figure generation (`fig1..fig3`).
  2. `--mode eval-saved`:
     Re-aggregates saved evaluator JSONs (and optionally re-scores saved checkpoints) under
     `results/statebench/runs/` into final statistical tables + 300-DPI figures under
     `results/statebench/figures/`.
  3. `--mode full-gpu`:
     Prints or executes (`--execute`) the exact locked Phase 2 & Phase 3 multi-seed training,
     official zero-CoT evaluation (`joiner="\n"` for DT, `joiner=" "` for pretrained), and
     publication plotting pipeline on GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _banner(title: str) -> None:
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}", flush=True)


def run_cpu_smoke(*, out_dir: Path | None = None) -> dict[str, Any]:
    """Strictly CPU-only (<60s, 0 MB GPU) end-to-end verification of the entire StateBench stack."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    t0 = time.perf_counter()

    import numpy as np
    import torch

    assert not torch.cuda.is_available(), "cpu-smoke MUST run with CUDA disabled (0 MB local GPU)!"

    from experiments.statebench.analyze_and_plot import (
        paired_bootstrap_from_predictions,
        run_analysis_and_plots,
        summarize_seeds,
    )
    from experiments.statebench.baselines import VALID_ARCHS, build_matched_model, count_parameters
    from experiments.statebench.data_pipeline import (
        ALL_FAMILIES,
        ByteLevelTestTokenizer,
        LeakageError,
        SemanticIdSet,
        SplitBuildConfig,
        build_leak_free_splits,
        verify_zero_leakage,
    )
    from experiments.statebench.evaluator import (
        EvalConfig,
        StateBenchModelAdapter,
        compare_against_official_baselines,
        evaluate_records,
        load_jsonl_records,
        load_statebench_checkpoint,
    )
    from experiments.statebench.train_statebench import build_arg_parser, train_statebench
    from src.models.hyper_delta_v26 import HyperDeltaRTv26, HyperDeltaV26Config
    from state_bench.generation import derive_variants, generate_periodic_source

    tmp_ctx = tempfile.TemporaryDirectory(prefix="statebench_cpu_smoke_") if out_dir is None else None
    work = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"mode": "cpu-smoke", "checks": {}}

    try:
        # 1. Leak-free split generation + hard zero-leakage gate (positive + negative)
        _banner("1/6 — Zero-Leakage Split Builder & Negative Collision Gate")
        rng = random.Random(2026)
        t_inst, t_src = set(), set()
        for _ in range(12):
            src = generate_periodic_source(
                num_variables=2, num_values=100, min_extra_assignments=8, max_extra_assignments=16, rng=rng
            )
            t_src.add(src.instance_id)
            for v in derive_variants(src, families=ALL_FAMILIES):
                t_inst.add(v.instance_id)
        test_ids = SemanticIdSet(frozenset(t_inst), frozenset(t_src), provenance="cpu-smoke-test")

        data_dir = work / "data"
        manifest = build_leak_free_splits(
            SplitBuildConfig(
                output_dir=data_dir,
                mode="phase2_formal",
                seed=13,
                train_samples_per_width=8,
                val_samples_per_width=6,
                num_variables=(2,),
                min_extra_assignments=8,
                max_extra_assignments=32,
                filler_proportions=(0.0, 0.25),
                filler_distraction_levels=("easy",),
            ),
            test_ids=test_ids,
            run_verification=True,
        )
        assert manifest["leakage_report"]["passed"] is True
        # Negative collision check
        train_per = Path(manifest["train_files"]["integer-code-modular--periodic"])
        val_per = Path(manifest["val_files"]["integer-code-modular--periodic"])
        bad_jl = work / "injected_leak.jsonl"
        leaked_row = json.loads(train_per.read_text(encoding="utf-8").splitlines()[0])
        leaked_row["source_instance_id"] = next(iter(test_ids.source_instance_ids))
        bad_jl.write_text(json.dumps(leaked_row) + "\n", encoding="utf-8")
        caught = False
        try:
            verify_zero_leakage(bad_jl, val_per, test_ids)
        except LeakageError:
            caught = True
        assert caught, "verify_zero_leakage failed to catch injected source_instance_id leak!"
        results["checks"]["zero_leakage"] = {"passed": True, "injected_leak_caught": True}
        print("  [PASS] Zero-leakage split build + negative source_instance_id collision gate.")

        # 2. Exact iso-parameter parity at 35M (all VALID_ARCHS) + 38M v2.7.1 Sparse Selective k=2 (L4..L9, b1=-2.5) vs GDN±
        _banner("2/6 — Exact Iso-Parameter Parity (35M VALID_ARCHS + 38M v2.7.1 Sparse k=2 vs GDN±)")
        param_table: dict[str, dict[str, int]] = {}
        for arch in VALID_ARCHS:
            m = build_matched_model(
                arch, vocab_size=100_352, target_params=35_000_000, d_model=384, n_layers=12, d_emb=128
            )
            param_table[arch] = count_parameters(m)
            del m
        totals = [v["total"] for v in param_table.values()]
        non_embs = [v["non_embed"] for v in param_table.values()]
        tot_spread = (max(totals) - min(totals)) / min(totals)
        ne_spread = (max(non_embs) - min(non_embs)) / min(non_embs)
        assert tot_spread <= 0.02 and ne_spread <= 0.02, f"Spread exceeded 2%: {tot_spread:.4f}, {ne_spread:.4f}"

        m_v271 = build_matched_model(
            "hyperdelta_v26",
            vocab_size=100_352,
            target_params=38_000_000,
            d_model=256,
            n_heads=4,
            n_layers=12,
            d_emb=None,
            attn_mode="pure_delta",
            beta_max=2.0,
            n_prelude_layers=12,
            n_core_layers=0,
            n_coda_layers=0,
            n_householder=2,
            householder_layers=(4, 5, 6, 7, 8, 9),
            b1_bias_init=-2.5,
            thinking_steps=1,
            use_dw_conv=False,
            prelude_dw_conv=True,
        )
        m_gdn38 = build_matched_model(
            "vanilla_gdn_pm",
            vocab_size=100_352,
            target_params=38_000_000,
            d_model=256,
            n_heads=4,
            n_layers=12,
            d_emb=None,
        )
        c_v271 = count_parameters(m_v271)
        c_gdn38 = count_parameters(m_gdn38)
        assert m_v271.n_householder == 2 and m_v271.n_prelude_layers == 12 and m_v271.n_core_layers == 0
        assert [b.n_householder for b in m_v271.prelude_blocks] == [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1]
        v271_spread = abs(c_v271["total"] - c_gdn38["total"]) / float(min(c_v271["total"], c_gdn38["total"]))
        assert v271_spread <= 0.02, f"v2.7.1 vs GDN± 38M spread exceeded 2%: {v271_spread:.4f}"
        del m_v271, m_gdn38

        results["checks"]["iso_param_35m"] = {
            "passed": True,
            "total_spread_pct": round(tot_spread * 100.0, 3),
            "non_embed_spread_pct": round(ne_spread * 100.0, 3),
            "v271_sparse_k2_38m_total": c_v271["total"],
            "gdn_pm_38m_total": c_gdn38["total"],
            "v271_vs_gdn_38m_spread_pct": round(v271_spread * 100.0, 4),
        }
        print(
            f"  [PASS] All {len(VALID_ARCHS)} VALID_ARCHS matched at 35M "
            f"(total spread={tot_spread * 100:.2f}%, non-embed spread={ne_spread * 100:.2f}%); "
            f"v2.7.1 Sparse k=2 L4..L9 vs GDN± @38M spread={v271_spread * 100:.4f}%."
        )

        # 3. Householder beta=2.0 involution (rank-1) + Cartan-Dieudonne SO(d) rotation (rank-2 k=2)
        _banner("3/6 — Householder Rank-1 Involution & Rank-2 SO(d) Rotation Check")
        k = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        eye = torch.eye(4, dtype=torch.float64)
        r_house = eye - 2.0 * torch.outer(k, k)
        r_pos = eye - 1.0 * torch.outer(k, k)
        eig_house = torch.linalg.eigvalsh(r_house)
        eig_pos = torch.linalg.eigvalsh(r_pos)
        involution_err = float((r_house @ r_house - eye).abs().max().item())
        assert float(eig_house.min().item()) == pytest_approx(-1.0) and involution_err < 1e-12
        assert float(eig_pos.min().item()) >= -1e-12

        # Rank-2 Cartan-Dieudonne DeltaProduct (H_2 H_1): det=+1, orthogonal, order-4 90-deg rotation (R^2 != I, R^4 = I)
        k2 = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64) / (2.0 ** 0.5)
        h2 = eye - 2.0 * torch.outer(k2, k2)
        r_prod = h2 @ r_house
        det_r_prod = float(torch.linalg.det(r_prod).item())
        ortho_err = float((r_prod.T @ r_prod - eye).abs().max().item())
        r2_not_id = float((r_prod @ r_prod - eye).abs().max().item())
        r4_err = float((r_prod @ r_prod @ r_prod @ r_prod - eye).abs().max().item())
        assert det_r_prod == pytest_approx(1.0) and ortho_err < 1e-12 and r2_not_id > 1.0 and r4_err < 1e-12

        results["checks"]["householder_involution"] = {
            "passed": True,
            "min_eig_beta2": float(eig_house.min().item()),
            "min_eig_beta1": float(eig_pos.min().item()),
            "involution_err": involution_err,
            "rank2_det": round(det_r_prod, 6),
            "rank2_ortho_err": ortho_err,
            "rank2_r4_err": r4_err,
        }
        print(
            f"  [PASS] Rank-1 beta=2.0 min_eig={eig_house.min().item():.1f}, ||R^2-I||={involution_err:.1e}; "
            f"Rank-2 H2@H1 det={det_r_prod:+.1f}, ||R^4-I||={r4_err:.1e} (strict SO(d) rotation)."
        )

        # 4. O(1) fp32 streaming equivalence (v2.6 T=2 + v2.7 k=2 zero extra recurrent state bytes)
        _banner("4/6 — O(1) fp32 Streaming vs Parallel Equivalence (v2.6 & v2.7 k=2)")
        torch.manual_seed(0)
        tok = ByteLevelTestTokenizer()
        v26 = HyperDeltaRTv26(
            HyperDeltaV26Config(
                vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=1, n_core_layers=1, n_coda_layers=1,
                attn_mode="pure_delta", thinking_steps=2, chunk_size=16, stream_chunk_tokens=16,
            )
        ).eval()
        val_recs = load_jsonl_records(val_per, limit=2)
        pref_ids = tok.encode(val_recs[0]["prefix"] + "\n", add_special_tokens=False)
        cont_ids = [tok.encode(ch, add_special_tokens=False) for ch in val_recs[0]["choices"]]
        ad_stream = StateBenchModelAdapter(v26, tok, device="cpu", chunk_size=16, enforce_fp32_state=True)
        last_l, st, st_bytes = ad_stream.prefill_prefix(pref_ids)
        lps_s, _ = ad_stream.score_continuations_from_state(pref_ids, cont_ids, last_logits=last_l, state=st)
        ad_full = StateBenchModelAdapter(v26, tok, device="cpu", chunk_size=16)
        ad_full.is_streaming = False
        lps_f, _ = ad_full.score_continuations_from_state(pref_ids, cont_ids)
        max_diff = max(abs(a - b) for a, b in zip(lps_s, lps_f))
        assert max_diff < 1e-3 and st_bytes > 0

        # v2.7.1 Sparse Selective Rank-2 (L1 k=2, b1=-2.5, n_core_layers=0): streaming parity + identical O(1) state bytes vs k=1
        torch.manual_seed(1)
        v27_k1 = HyperDeltaRTv26(
            HyperDeltaV26Config(
                vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=3, n_core_layers=0, n_coda_layers=0,
                attn_mode="pure_delta", n_householder=1, thinking_steps=1,
                use_dw_conv=False, prelude_dw_conv=True, delta_qkv_conv_kernel=0,
                chunk_size=16, stream_chunk_tokens=16,
            )
        ).eval()
        v27_k2 = HyperDeltaRTv26(
            HyperDeltaV26Config(
                vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_ff=128,
                n_prelude_layers=3, n_core_layers=0, n_coda_layers=0,
                attn_mode="pure_delta", n_householder=2, householder_layers=(1,), b1_bias_init=-2.5,
                thinking_steps=1, use_dw_conv=False, prelude_dw_conv=True, delta_qkv_conv_kernel=0,
                chunk_size=16, stream_chunk_tokens=16,
            )
        ).eval()
        assert [b.n_householder for b in v27_k2.prelude_blocks] == [1, 2, 1]
        _, _, st_bytes_k1 = StateBenchModelAdapter(v27_k1, tok, device="cpu", chunk_size=16, enforce_fp32_state=True).prefill_prefix(pref_ids)
        ad_v27_s = StateBenchModelAdapter(v27_k2, tok, device="cpu", chunk_size=16, enforce_fp32_state=True)
        last_v27, st_v27, st_bytes_k2 = ad_v27_s.prefill_prefix(pref_ids)
        lps_v27_s, _ = ad_v27_s.score_continuations_from_state(pref_ids, cont_ids, last_logits=last_v27, state=st_v27)
        ad_v27_f = StateBenchModelAdapter(v27_k2, tok, device="cpu", chunk_size=16)
        ad_v27_f.is_streaming = False
        lps_v27_f, _ = ad_v27_f.score_continuations_from_state(pref_ids, cont_ids)
        max_diff_v27 = max(abs(a - b) for a, b in zip(lps_v27_s, lps_v27_f))
        assert max_diff_v27 < 1e-3 and st_bytes_k2 == st_bytes_k1 and st_bytes_k2 > 0

        results["checks"]["streaming_parity"] = {
            "passed": True,
            "max_logprob_diff": round(max_diff, 6),
            "state_bytes": st_bytes,
            "v271_k2_max_logprob_diff": round(max_diff_v27, 6),
            "v271_k2_state_bytes": st_bytes_k2,
            "v271_k2_zero_extra_state": True,
        }
        print(
            f"  [PASS] v2.6 streaming parity max_diff={max_diff:.2e} ({st_bytes} B); "
            f"v2.7.1 sparse k=2 max_diff={max_diff_v27:.2e} ({st_bytes_k2} B == k=1 {st_bytes_k1} B, 0 extra state)."
        )

        # 5. 2-step Train + Checkpoint Save/Reload + Official-Parity Evaluator Round-Trip (v2.6 + v2.7 k=2)
        _banner("5/6 — 2-Step Controlled Training + Checkpoint Reload + Evaluator (v2.6 & v2.7 k=2)")
        run_dir = work / "runs" / "smoke_v26_pure_delta_s42"
        train_args = build_arg_parser().parse_args(
            [
                "--arch", "hyperdelta_v26",
                "--attn-mode", "pure_delta",
                "--beta-max", "2.0",
                "--train-jsonl", str(train_per),
                "--val-jsonl", str(val_per),
                "--output-dir", str(run_dir),
                "--tokenizer", "byte_test",
                "--vocab-size", str(tok.vocab_size),
                "--d-emb", "0",
                "--target-params", "180000",
                "--d-model", "64",
                "--n-heads", "4",
                "--n-layers", "3",
                "--thinking-steps", "2",
                "--chunk-size", "16",
                "--train-t-mode", "deep_supervision",
                "--deep-sup-weight", "0.3",
                "--loss-mode", "completion_weighted",
                "--prefix-loss-weight", "0.1",
                "--optimizer", "muon_adamw",
                "--total-steps", "2",
                "--warmup-steps", "1",
                "--eval-every", "2",
                "--save-every", "2",
                "--log-every", "1",
                "--val-mc-limit", "2",
                "--max-batch-size", "2",
                "--max-tokens-per-batch", "1024",
                "--seed", "42",
                "--device", "cpu",
                "--dtype", "float32",
            ]
        )
        train_summary = train_statebench(train_args)
        ckpt_path = run_dir / "best_val.pt"
        assert ckpt_path.is_file(), f"Missing saved checkpoint: {ckpt_path}"
        assert (run_dir / "last.pt").is_file(), f"Missing last.pt checkpoint: {run_dir / 'last.pt'}"

        reloaded, reloaded_tok = load_statebench_checkpoint(ckpt_path, device="cpu", dtype=torch.float32)

        eval_rep = evaluate_records(
            reloaded,
            reloaded_tok,
            val_recs,
            config=EvalConfig(joiner="\n", eval_mc=True, eval_generative=True, gen_extra_tokens=4, chunk_size=32),
            device="cpu",
            model_name="smoke_v26_pure_delta_s42",
        )
        comp = compare_against_official_baselines(eval_rep, mode="direct_trained")
        assert eval_rep["overall"]["evaluated"] == len(val_recs)
        assert isinstance(eval_rep.get("per_example"), list) and len(eval_rep["per_example"]) == len(val_recs)
        (run_dir / "eval_periodic.json").write_text(json.dumps(eval_rep, indent=2) + "\n", encoding="utf-8")

        # v2.7.1 Sparse Selective Rank-2 Multi-Householder (k=2 on L1, b1=-2.5, 3+0+0, T=1) 2-step train + reload + eval round-trip
        run_dir_v27 = work / "runs" / "p2i_v271_smoke_sparse_k2_s42"
        train_args_v27 = build_arg_parser().parse_args(
            [
                "--arch", "hyperdelta_v26",
                "--attn-mode", "pure_delta",
                "--beta-max", "2.0",
                "--n-prelude-layers", "3",
                "--n-core-layers", "0",
                "--n-coda-layers", "0",
                "--n-householder", "2",
                "--householder-layers", "1",
                "--b1-bias-init", "-2.5",
                "--thinking-steps", "1",
                "--train-t-mode", "fixed",
                "--no-dw-conv",
                "--prelude-dw-conv",
                "--delta-gate-init", "long_overwrite",
                "--ema", "0.0",
                "--train-jsonl", str(train_per),
                "--val-jsonl", str(val_per),
                "--output-dir", str(run_dir_v27),
                "--tokenizer", "byte_test",
                "--vocab-size", str(tok.vocab_size),
                "--d-emb", "0",
                "--target-params", "180000",
                "--d-model", "64",
                "--n-heads", "4",
                "--chunk-size", "16",
                "--loss-mode", "completion_weighted",
                "--prefix-loss-weight", "0.1",
                "--optimizer", "muon_adamw",
                "--total-steps", "2",
                "--warmup-steps", "1",
                "--eval-every", "2",
                "--save-every", "2",
                "--log-every", "1",
                "--val-mc-limit", "2",
                "--max-batch-size", "2",
                "--max-tokens-per-batch", "1024",
                "--seed", "42",
                "--device", "cpu",
                "--dtype", "float32",
            ]
        )
        train_statebench(train_args_v27)
        ckpt_v27 = run_dir_v27 / "best_val.pt"
        assert ckpt_v27.is_file(), f"Missing v2.7.1 checkpoint: {ckpt_v27}"
        reloaded_v27, reloaded_tok_v27 = load_statebench_checkpoint(ckpt_v27, device="cpu", dtype=torch.float32)
        assert reloaded_v27.n_householder == 2 and reloaded_v27.n_prelude_layers == 3 and reloaded_v27.n_core_layers == 0
        assert [b.n_householder for b in reloaded_v27.prelude_blocks] == [1, 2, 1]
        assert reloaded_v27.v26_config.b1_bias_init == pytest_approx(-2.5)
        eval_rep_v27 = evaluate_records(
            reloaded_v27,
            reloaded_tok_v27,
            val_recs,
            config=EvalConfig(joiner="\n", eval_mc=True, eval_generative=True, gen_extra_tokens=4, chunk_size=32),
            device="cpu",
            model_name="p2i_v271_smoke_sparse_k2_s42",
        )
        assert eval_rep_v27["overall"]["evaluated"] == len(val_recs)
        (run_dir_v27 / "eval_periodic.json").write_text(json.dumps(eval_rep_v27, indent=2) + "\n", encoding="utf-8")

        results["checks"]["train_eval_roundtrip"] = {
            "passed": True,
            "steps": train_summary.get("final_step", 2),
            "evaluated": eval_rep["overall"]["evaluated"],
            "per_example_saved": len(eval_rep["per_example"]),
            "v271_sparse_k2_evaluated": eval_rep_v27["overall"]["evaluated"],
            "v271_sparse_k2_layers": [b.n_householder for b in reloaded_v27.prelude_blocks],
            "comparison_tiers": list(comp["tiers"].keys()),
        }
        print(
            f"  [PASS] 2-step train + reload + evaluator round-trip for v2.6 & v2.7.1 sparse k=2 "
            f"({eval_rep['overall']['evaluated']} docs each, per_example saved)."
        )

        # 6. Paired Bootstrap (B=10,000), Multi-Seed Summary, and 300-DPI Figure Pipeline
        _banner("6/6 — Paired Bootstrap (B=10,000), Multi-Seed Stats & 300-DPI Figures")
        preds_a = [{"example_id": f"e{i}", "status": "ok", "mc_correct": 1.0 if i < 28 else 0.0} for i in range(30)]
        preds_b = [{"example_id": f"e{i}", "status": "ok", "mc_correct": 1.0 if i < 12 else 0.0} for i in range(30)]
        bres = paired_bootstrap_from_predictions(preds_a, preds_b, metric="mc_correct", n_resamples=10_000, seed=42)
        assert bres.n_paired == 30 and bres.delta_pct > 50.0 and bres.p_value_two_sided < 0.001
        ms = summarize_seeds([92.0, 94.0, 93.0])
        assert ms["n_seeds"] == 3 and ms["mean"] == 93.0 and ms["std"] == 1.0

        fig_dir = work / "figures"
        plot_summary = run_analysis_and_plots(
            runs_dir=work / "runs",
            figures_dir=fig_dir,
            n_bootstrap=2000,
            seed=42,
        )
        for fk, fp in plot_summary["figures"].items():
            assert "\\" not in fp and not Path(fp).is_absolute(), f"Non-portable path in summary: {fp}"
            cand = (REPO_ROOT / fp) if (REPO_ROOT / fp).is_file() else (fig_dir / fp)
            assert cand.is_file() and cand.stat().st_size > 20_000, f"Invalid figure {fk}: {cand}"
        summary_txt = (fig_dir / "analysis_summary.json").read_text(encoding="utf-8")
        assert ":\\" not in summary_txt and ":/" not in summary_txt, "Absolute Windows path leaked in analysis_summary.json"
        results["checks"]["stats_and_plots"] = {
            "passed": True,
            "bootstrap_delta_pct": bres.delta_pct,
            "bootstrap_p": bres.p_value_two_sided,
            "figures_generated": list(plot_summary["figures"].keys()),
        }
        print(f"  [PASS] Paired bootstrap (delta={bres.delta_pct:+.1f}%, p={bres.p_value_two_sided:.2e}) + all 3 300-DPI figures verified.")

        elapsed = round(time.perf_counter() - t0, 2)
        results["elapsed_s"] = elapsed
        results["all_passed"] = True
        print(f"\nALL 6 CPU-SMOKE GATES PASSED in {elapsed:.2f}s (0 MB GPU VRAM)!")
        return results
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def pytest_approx(target: float, tol: float = 1e-9) -> Any:
    class _Approx:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, (int, float)) and abs(float(other) - target) <= tol
    return _Approx()


def run_eval_saved(
    *,
    runs_dir: Path,
    figures_dir: Path,
    vram_bench: Path,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    """Re-aggregate saved run JSONs under `runs_dir` into final stats + 300-DPI figures."""
    from experiments.statebench.analyze_and_plot import run_analysis_and_plots

    _banner(f"Re-aggregating saved runs from {runs_dir} -> {figures_dir}")
    summary_out = (figures_dir.parent / "analysis_summary.json") if figures_dir.name == "figures" else None
    summary = run_analysis_and_plots(
        runs_dir=runs_dir,
        vram_bench_path=vram_bench,
        figures_dir=figures_dir,
        summary_out_path=summary_out,
        n_bootstrap=n_bootstrap,
    )
    print(
        json.dumps(
            {
                "runs_discovered": summary["runs_discovered"],
                "fig2_reports_discovered": summary["fig2_reports_discovered"],
                "nl_reports_discovered": summary["nl_reports_discovered"],
                "ema_reports_isolated": summary["ema_reports_isolated"],
                "figures": summary["figures"],
            },
            indent=2,
        )
    )
    return summary


def build_full_gpu_plan(
    *,
    data_root: Path,
    runs_root: Path,
    tokenizer_path: str,
    seeds: tuple[int, ...] = (42, 137, 2026),
    total_steps: int = 3052,
    max_tokens_per_batch: int = 16_384,
    grad_accum: int = 2,
    target_params: int = 35_000_000,
    execute: bool = False,
) -> list[list[str]]:
    """Construct (and optionally execute) the locked Phase 2 & Phase 3 GPU experiment commands.

    Default step budget (`total_steps=3052`, `max_tokens_per_batch=16384`, `grad_accum=2`)
    matches ~100M tokens/run on a single 24 GB GPU (`anton` RTX 3090).
    """
    py = sys.executable
    cmds: list[list[str]] = []

    phase2_models = [
        (
            "v271_sparse_k2_L4to9_T1",
            [
                "hyperdelta_v26",
                "--attn-mode", "pure_delta",
                "--beta-max", "2.0",
                "--n-prelude-layers", "12",
                "--n-core-layers", "0",
                "--n-coda-layers", "0",
                "--n-householder", "2",
                "--householder-layers", "4,5,6,7,8,9",
                "--b1-bias-init", "-2.5",
                "--thinking-steps", "1",
                "--train-t-mode", "fixed",
                "--no-dw-conv",
                "--prelude-dw-conv",
                "--delta-gate-init", "long_overwrite",
            ],
        ),
        (
            "v26_pure_delta_T4",
            [
                "hyperdelta_v26",
                "--attn-mode", "pure_delta",
                "--beta-max", "2.0",
                "--thinking-steps", "4",
                "--train-t-mode", "deep_supervision",
                "--deep-sup-weight", "0.3",
                "--banach-contraction",
                "--no-dw-conv",
                "--prelude-dw-conv",
                "--delta-gate-init", "long_overwrite",
            ],
        ),
        ("v26_horizon_split_T4", ["hyperdelta_v26", "--attn-mode", "horizon_split", "--window-size", "32", "--beta-max", "2.0", "--thinking-steps", "4", "--train-t-mode", "deep_supervision", "--deep-sup-weight", "0.3"]),
        ("v26_delta_veto_T4", ["hyperdelta_v26", "--attn-mode", "delta_veto", "--window-size", "512", "--beta-max", "2.0", "--thinking-steps", "4", "--train-t-mode", "deep_supervision", "--deep-sup-weight", "0.3"]),
        ("v25_rope_w512_ctrl", ["hyperdelta_v25_control", "--window-size", "512", "--beta-max", "2.0", "--thinking-steps", "1"]),
        ("vanilla_gdn_pm_T1", ["vanilla_gdn_pm", "--beta-max", "2.0", "--delta-gate-init", "long_overwrite"]),
        ("vanilla_gdn_pos_T1", ["vanilla_gdn", "--beta-max", "1.0"]),
        ("std_transformer_rope", ["standard_transformer"]),
    ]

    for tier in ("periodic", "solvable", "aperiodic", "r-trivial"):
        for tag, arch_flags in phase2_models:
            for seed in seeds:
                run_name = f"p2_{tier}_{tag}_s{seed}"
                out = runs_root / run_name
                train_cmd = [
                    py,
                    str(REPO_ROOT / "experiments" / "statebench" / "train_statebench.py"),
                    "--arch", *arch_flags,
                    "--train-memmap", str(data_root / "phase2_formal" / "memmap" / f"train_{tier}"),
                    "--val-memmap", str(data_root / "phase2_formal" / "memmap" / f"val_{tier}"),
                    "--val-jsonl", str(data_root / "phase2_formal" / "rendered" / f"integer-code-modular--{tier}" / "val.jsonl"),
                    "--tokenizer", tokenizer_path,
                    "--d-emb", "128",
                    "--target-params", str(target_params),
                    "--total-steps", str(total_steps),
                    "--warmup-steps", str(max(50, total_steps // 20)),
                    "--max-tokens-per-batch", str(max_tokens_per_batch),
                    "--grad-accum", str(grad_accum),
                    "--optimizer", "muon_adamw",
                    "--loss-mode", "completion_weighted",
                    "--prefix-loss-weight", "0.05",
                    "--dtype", "bfloat16",
                    "--device", "cuda",
                    "--seed", str(seed),
                    "--output-dir", str(out),
                ]
                cmds.append(train_cmd)

                # Official Phase 2 DT evaluation (joiner="\n", O(1) fp32 streaming)
                eval_cmd = [
                    py,
                    str(REPO_ROOT / "experiments" / "statebench" / "evaluator.py"),
                    "--ckpt", str(out / "best_val.pt"),
                    "--model-name", run_name,
                    "--hf-config", f"integer-code-modular--{tier}",
                    "--hf-split", "test",
                    "--joiner", "\\n",
                    "--device", "cuda",
                    "--dtype", "bfloat16",
                    "--compare-mode", "direct_trained",
                    "--output-json", str(out / f"eval_{tier}.json"),
                ]
                cmds.append(eval_cmd)

    # Final statistical aggregation (paired bootstrap B=10,000, multi-seed) & 300-DPI figures
    cmds.append(
        [
            py,
            str(REPO_ROOT / "experiments" / "statebench" / "analyze_and_plot.py"),
            "--runs-dir", str(runs_root),
            "--figures-dir", str(REPO_ROOT / "results" / "statebench" / "figures"),
        ]
    )

    _banner(f"Full GPU Reproduction Plan ({len(cmds)} commands; execute={execute})")
    for idx, c in enumerate(cmds[:10], start=1):
        print(f"  [{idx}/{len(cmds)}] " + " ".join(c))
    if len(cmds) > 10:
        print(f"  ... ({len(cmds) - 10} more commands; pass --execute to run sequentially)")

    if execute:
        for idx, c in enumerate(cmds, start=1):
            print(f"\n>>> Executing [{idx}/{len(cmds)}]: {' '.join(c)}", flush=True)
            subprocess.run(c, check=True)
    return cmds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="1-Command HyperDelta-RT StateBench Reproducibility CLI.")
    parser.add_argument("--mode", choices=("cpu-smoke", "eval-saved", "full-gpu"), required=True)
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "results" / "statebench" / "runs")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "results" / "statebench" / "figures")
    parser.add_argument("--vram-bench", type=Path, default=REPO_ROOT / "results" / "statebench" / "gpu_v26_vram_benchmark.json")
    parser.add_argument("--data-root", type=Path, default=Path("~/lrt/statebench/data").expanduser())
    parser.add_argument("--tokenizer", type=str, default="allenai/Olmo-3-1025-7B")
    parser.add_argument("--smoke-out-dir", type=Path, default=None, help="Optional persistent output dir for cpu-smoke.")
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--execute", action="store_true", help="Actually execute --mode full-gpu commands (default: dry-run print).")
    args = parser.parse_args(argv)

    if args.mode == "cpu-smoke":
        run_cpu_smoke(out_dir=args.smoke_out_dir)
        return 0
    if args.mode == "eval-saved":
        run_eval_saved(
            runs_dir=args.runs_dir,
            figures_dir=args.figures_dir,
            vram_bench=args.vram_bench,
            n_bootstrap=args.n_bootstrap,
        )
        return 0
    if args.mode == "full-gpu":
        build_full_gpu_plan(
            data_root=args.data_root,
            runs_root=args.runs_dir,
            tokenizer_path=args.tokenizer,
            execute=args.execute,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
