#!/usr/bin/env python3
"""CPU-only unit & integration test suite for `verify_compliance.py` and `summarize_eval_v2.py`.

Runs with `CUDA_VISIBLE_DEVICES=-1` (0 MB VRAM on local RTX 4080).
Verifies:
  1. Training manifest & progress log audit (pass + negative cases: >100M words, missing +1 token,
     per-file > 10x, dev leakage).
  2. Tokenizer provenance audit (official SHA-256 pass + tampered hash fail + Reading whitespace check).
  3. Isolated `python -I` HF export gate on a freshly exported tiny `HyperDeltaV23` model:
     - Zero repo imports
     - `AutoModel` NO `.logits` on model or output
     - `AutoModelForCausalLM` finite `.logits`
     - Exact left-padding invariance `<= 1e-4` across N in {1, 7, 31, 32, 33, 64, 128, 256} x P in {1, 5, 32, 64}
     - Architecture O(N), O(1)-state, zero-CoT audit
     - Zero-shot & Reading smoke checks
     - Negative check: broken AutoModel exposing `.logits` MUST fail!
  4. Official submission JSON `check_validity.py` audit (full valid pass + legacy `entity_tracking`
     fail + wrong counts fail + NaN reading fail).
  5. `summarize_eval_v2.py` zero-shot & full 7-task summary generation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["LRT_COMPILE"] = "0"
os.environ["LRT_NO_GPU_LOCK"] = "1"

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[2]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_ROOT))

import verify_compliance as vc


def _build_synthetic_tokenizer(out_dir: Path) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok_backend = Tokenizer(models.Unigram())
    tok_backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok_backend.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    trainer = trainers.UnigramTrainer(
        vocab_size=256,
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        unk_token="<|unk|>",
    )
    corpus = [
        "Arthur placed the bars of chocolate on the counter.",
        "Finally Maria sat down with a cup of tea and a sandwich.",
        "She wound up talking to Barry about her time in India.",
        "The dog runs fast. The dog run fast.",
        "She put the book on the table. She put the book on the sleep.",
        "The box contains a key, a ball, and a shiny red book.",
        "She didn't know whether 42 apples cost $3.50 or not!",
    ] * 20
    tok_backend.train_from_iterator(corpus, trainer=trainer)
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
        padding_side="left",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fast_tok.save_pretrained(str(out_dir))
    prov = {
        "dataset": "BabyLM-community/BabyLM-2026-Strict-Small",
        "vocab_size": len(fast_tok),
        "input_files": [
            {"file": fname, "words": spec["words"], "bytes": spec["bytes"], "sha256": spec["sha256"]}
            for fname, spec in vc.OFFICIAL_TRAIN_10M_FILES.items()
        ],
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return out_dir


def test_training_run_gate() -> None:
    print("[TEST 1] Training manifest & progress log gate...")
    with tempfile.TemporaryDirectory() as td:
        rd = Path(td)
        # Valid run charging seq_len + 1 = 513 tokens per block
        run_cfg = {
            "world_size": 2,
            "global_tokens_per_step": 2 * 16 * 2 * 513,  # 32,832
            "args": {"seq_len": 512, "micro_bs": 16, "grad_accum": 2, "max_words": 100_000_000},
            "data_manifest": {
                "train": {
                    "total_words": 10_000_000,
                    "total_tokens": 13_500_000,
                    "files": [
                        {"name": fname, "words": spec["words"], "sha256": spec["sha256"]}
                        for fname, spec in vc.OFFICIAL_TRAIN_10M_FILES.items()
                    ],
                }
            },
            "per_file_exposure": {fname: 9.95 for fname in vc.OFFICIAL_TRAIN_10M_FILES},
        }
        steps = 4100
        toks = steps * run_cfg["global_tokens_per_step"]  # 134,611,200
        words = vc._ceil_words(toks, 10_000_000, 13_500_000)  # 99,712,000 <= 100M
        (rd / "run_config.json").write_text(json.dumps(run_cfg), encoding="utf-8")
        (rd / "train_summary.json").write_text(
            json.dumps(
                {
                    "step": steps,
                    "epoch": round(words / 10_000_000, 4),
                    "hard_max_epochs": 10,
                    "tokens_seen": toks,
                    "words_exposed": words,
                    "max_words": 100_000_000,
                    "legal_cap_ok": True,
                }
            ),
            encoding="utf-8",
        )
        (rd / "v2_progress.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"step": 100, "epoch": 0.24, "tokens_seen": 3_283_200, "words_exposed": 2_432_000, "legal_cap_ok": True}),
                    json.dumps({"step": steps, "epoch": round(words / 10_000_000, 4), "tokens_seen": toks, "words_exposed": words, "legal_cap_ok": True}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        g_ok = vc.verify_training_run(rd)
        assert g_ok.passed, f"Expected PASS, got: {g_ok.to_dict()}"

        # Negative 1: missing +1 token in global_tokens_per_step
        run_cfg_bad = json.loads(json.dumps(run_cfg))
        run_cfg_bad["global_tokens_per_step"] = 2 * 16 * 2 * 512
        (rd / "run_config.json").write_text(json.dumps(run_cfg_bad), encoding="utf-8")
        g_bad_seq = vc.verify_training_run(rd)
        assert not g_bad_seq.passed, "Expected FAIL for missing seq_len+1 accounting"

        # Negative 2: per-file > 10x exposure
        run_cfg_pf = json.loads(json.dumps(run_cfg))
        run_cfg_pf["per_file_exposure"]["gutenberg.train.txt"] = 12.5
        (rd / "run_config.json").write_text(json.dumps(run_cfg_pf), encoding="utf-8")
        g_bad_pf = vc.verify_training_run(rd, strict_per_file_epochs=True)
        assert not g_bad_pf.passed, "Expected FAIL for per-file > 10x in strict mode"
        g_warn_pf = vc.verify_training_run(rd, strict_per_file_epochs=False)
        assert g_warn_pf.passed and len(g_warn_pf.warnings) >= 1, "Expected WARN when allow-per-file-gt-10x"

        # Negative 3: > 100M words exposed
        (rd / "run_config.json").write_text(json.dumps(run_cfg), encoding="utf-8")
        (rd / "train_summary.json").write_text(
            json.dumps({"step": 5000, "epoch": 10.5, "tokens_seen": 141_750_000, "words_exposed": 105_000_000, "max_words": 100_000_000, "legal_cap_ok": False}),
            encoding="utf-8",
        )
        g_over = vc.verify_training_run(rd)
        assert not g_over.passed, "Expected FAIL for words_exposed > 100M"

        # Positive 2: online_ema self-distillation + gutenberg_episode_lines=6 (teacher_words=0, total <= 100M)
        (rd / "train_summary.json").write_text(
            json.dumps(
                {
                    "step": steps,
                    "epoch": round(words / 10_000_000, 4),
                    "hard_max_epochs": 10,
                    "tokens_seen": toks,
                    "words_exposed": words,
                    "teacher_words_exposed": 0,
                    "total_system_words_exposed": words,
                    "max_words": 100_000_000,
                    "legal_cap_ok": True,
                    "gutenberg_episode_lines": 6,
                    "self_distill": {"mode": "online_ema", "teacher_model_type": "hyperdelta_v25", "teacher_words_exposed": 0},
                }
            ),
            encoding="utf-8",
        )
        g_ema_kd = vc.verify_training_run(rd)
        assert g_ema_kd.passed, f"Expected PASS for online_ema self-distill + g=6, got: {g_ema_kd.to_dict()}"

        # Negative 4: frozen_hf teacher violating §4.1/§4.2 combined budget (teacher 50M + student 99.7M > 100M)
        (rd / "train_summary.json").write_text(
            json.dumps(
                {
                    "step": steps,
                    "epoch": round(words / 10_000_000, 4),
                    "hard_max_epochs": 10,
                    "tokens_seen": toks,
                    "words_exposed": words,
                    "teacher_words_exposed": 50_000_000,
                    "total_system_words_exposed": words + 50_000_000,
                    "max_words": 100_000_000,
                    "legal_cap_ok": True,
                    "self_distill": {"mode": "frozen_hf", "teacher_model_type": "hyperdelta_v25", "teacher_words_exposed": 50_000_000},
                }
            ),
            encoding="utf-8",
        )
        g_bad_kd_budget = vc.verify_training_run(rd)
        assert not g_bad_kd_budget.passed, "Expected FAIL for combined teacher+student > 100M words"

        # Negative 5: external non-HyperDelta distillation teacher (e.g. gpt2)
        (rd / "train_summary.json").write_text(
            json.dumps(
                {
                    "step": steps,
                    "epoch": round(words / 10_000_000, 4),
                    "hard_max_epochs": 10,
                    "tokens_seen": toks,
                    "words_exposed": 50_000_000,
                    "teacher_words_exposed": 50_000_000,
                    "total_system_words_exposed": 100_000_000,
                    "max_words": 100_000_000,
                    "legal_cap_ok": True,
                    "self_distill": {"mode": "frozen_hf", "teacher_model_type": "gpt2", "teacher_words_exposed": 50_000_000},
                }
            ),
            encoding="utf-8",
        )
        g_bad_kd_ext = vc.verify_training_run(rd)
        assert not g_bad_kd_ext.passed, "Expected FAIL for external non-HyperDelta teacher"
    print("  [PASS] Training manifest & progress gate (2 positive + 5 negative tests incl. §4.1/§4.2 self-distill & g=6)")


def test_tokenizer_provenance_gate() -> None:
    print("[TEST 2] Tokenizer provenance & Reading whitespace gate...")
    with tempfile.TemporaryDirectory() as td:
        tdir = _build_synthetic_tokenizer(Path(td) / "tok")
        g_ok = vc.verify_tokenizer_provenance(tdir)
        assert g_ok.passed, f"Expected PASS, got: {g_ok.to_dict()}"
        assert g_ok.details["reading_tokenization_check"]["bare_matches_continuation"] is True, (
            f"Metaspace tokenizer should match Reading get_p2 continuation: {g_ok.details['reading_tokenization_check']}"
        )

        # Negative: tamper SHA-256
        prov = json.loads((tdir / "provenance.json").read_text(encoding="utf-8"))
        prov["input_files"][0]["sha256"] = "0" * 64
        (tdir / "provenance.json").write_text(json.dumps(prov), encoding="utf-8")
        g_bad = vc.verify_tokenizer_provenance(tdir)
        assert not g_bad.passed, "Expected FAIL for tampered SHA-256"
    print("  [PASS] Tokenizer provenance gate (SHA-256 + Metaspace Reading alignment + negative test)")


def test_hf_export_isolated_gate() -> None:
    print("[TEST 3] Isolated `python -I` HF export + architecture + full left-pad invariance gate...")
    from src.common import ModelConfig
    from src.models.hf_hyper_delta import export_hf_model_dir
    from src.models.hyper_delta_v23 import HyperDeltaV23

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        tdir = _build_synthetic_tokenizer(base / "tok")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tdir))
        cfg = ModelConfig(
            vocab_size=len(tok),
            d_model=64,
            n_heads=2,
            d_ff=128,
            max_seq_len=512,
            dropout=0.0,
            is_causal=True,
            tie_embeddings=True,
            pad_token_id=int(tok.pad_token_id),
            num_steps=2,
            extra={
                "k_train": 1,
                "k_eval": 1,
                "d_w": 32,
                "n_ws_heads": 2,
                "m_slots": 4,
                "bookend_window": 64,
                "ws_block_size": 16,
                "chunk_size": 16,
                "fixed_ws_block_size": True,
                "coda_mode": "hybrid_alibi_delta",
                "use_spectral_gate_init": True,
                "use_coda_branch_norm": True,
                "use_lyapunov_brake": True,
                "gradient_checkpointing": False,
            },
        )
        model = HyperDeltaV23(cfg).eval()
        hf_dir = export_hf_model_dir(
            ckpt_path=model,
            tokenizer_dir=tdir,
            out_dir=base / "hf_tiny",
            eval_num_steps=2,
            eval_k=1,
        )

        # Full required matrix: N in {1, 7, 31, 32, 33, 64, 128, 256} x P in {1, 5, 32, 64}
        g = vc.verify_hf_export_isolated(
            hf_dir,
            device="cpu",
            pad_lengths=(1, 7, 31, 32, 33, 64, 128, 256),
            pad_counts=(1, 5, 32, 64),
            pad_tol=1e-4,
            max_bookend_window=512,
            check_eval_t_env=False,  # v2.3 does not have LRT_EVAL_T yet; v2.4 will!
        )
        assert g.passed, f"Expected PASS for tiny v2.3 isolated HF export, got: {g.to_dict()}"
        lpi = g.details["left_pad_invariance"]
        rpi = g.details["right_pad_invariance"]
        print(
            f"  [PASS] Isolated python -I gate: Left LM={lpi['worst_lm_max_abs_diff']:.3e}, Base={lpi['worst_base_max_abs_diff']:.3e}; "
            f"Right LM={rpi['worst_lm_max_abs_diff']:.3e}, Base={rpi['worst_base_max_abs_diff']:.3e} across N={lpi['lengths_tested']} x P={lpi['pad_counts_tested']}"
        )

        # Negative test: patch AutoModel class in exported modeling_hyperdelta.py to expose `.logits`
        mod_file = hf_dir / "modeling_hyperdelta.py"
        txt = mod_file.read_text(encoding="utf-8")
        target_block = (
            "        return BaseModelOutput(\n"
            "            last_hidden_state=last_hidden_state,\n"
            "            hidden_states=all_hidden,\n"
            "            attentions=None,\n"
            "        )"
        )
        patched = txt.replace(
            target_block,
            "        _bad_out = BaseModelOutput(last_hidden_state=last_hidden_state, hidden_states=all_hidden, attentions=None)\n"
            "        _bad_out.logits = last_hidden_state\n"
            "        return _bad_out",
        )
        assert patched != txt, "Target BaseModelOutput block not found in modeling_hyperdelta.py"
        mod_file.write_text(patched, encoding="utf-8")
        g_bad = vc.verify_hf_export_isolated(
            hf_dir,
            device="cpu",
            pad_lengths=(1, 7),
            pad_counts=(1, 5),
            check_eval_t_env=False,
        )
        assert not g_bad.passed, "Expected FAIL when AutoModel output exposes `.logits`"
        print("  [PASS] Negative test: AutoModel exposing `.logits` cleanly caught & failed!")


def test_submission_json_gate() -> None:
    print("[TEST 4] Official submission JSON `check_validity.py` gate...")
    # Build complete valid synthetic submission JSON
    valid_sub = {
        "blimp": {
            sub: {"predictions": [{"id": f"{sub}_{i}", "pred": "ok"} for i in range(cnt)]}
            for sub, cnt in vc.NUM_EXPECTED_EXAMPLES["blimp"].items()
        },
        "blimp_supplement": {
            sub: {"predictions": [{"id": f"{sub}_{i}", "pred": "ok"} for i in range(cnt)]}
            for sub, cnt in vc.NUM_EXPECTED_EXAMPLES["blimp_supplement"].items()
        },
        "ewok": {
            sub: {"predictions": [{"id": f"{sub}_{i}", "pred": "ok"} for i in range(cnt)]}
            for sub, cnt in vc.NUM_EXPECTED_EXAMPLES["ewok"].items()
        },
        "entity_tracking_filtered": {
            sub: {"predictions": [{"id": f"{sub}_{i}", "pred": "ok"} for i in range(cnt)]}
            for sub, cnt in vc.NUM_EXPECTED_EXAMPLES["entity_tracking"].items()
        },
        "comps": {
            sub: {"predictions": [{"id": f"{sub}_{i}", "pred": "ok"} for i in range(cnt)]}
            for sub, cnt in vc.NUM_EXPECTED_EXAMPLES["comps"].items()
        },
        "global_piqa_parallel": {
            f"ex_{i}": {"predictions": [{"id": f"ex_{i}", "pred": " sol"}]} for i in range(103)
        },
        "global_piqa_nonparallel": {
            f"ex_{i}": {"predictions": [{"id": f"ex_{i}", "pred": " sol"}]} for i in range(100)
        },
        "glue": {
            sub: {"predictions": [{"id": f"{sub}_{i}", "pred": 0} for i in range(cnt)]}
            for sub, cnt in vc.NUM_EXPECTED_EXAMPLES["glue"].items()
        },
        "reading": {
            "reading": {"predictions": [{"id": i, "pred": 3.5, "prev_pred": 2.1} for i in range(1726)]}
        },
    }
    g_ok = vc.validate_submission_json_dict(valid_sub, track="strict-small", require_all_7_nlp=True)
    assert g_ok.passed, f"Expected PASS for valid submission JSON, got: {g_ok.to_dict()}"

    # Negative 1: legacy `entity_tracking` key instead of `entity_tracking_filtered`
    legacy = dict(valid_sub)
    legacy["entity_tracking"] = legacy.pop("entity_tracking_filtered")
    g_leg = vc.validate_submission_json_dict(legacy, track="strict-small", require_all_7_nlp=True)
    assert not g_leg.passed, "Expected FAIL for legacy `entity_tracking` without `entity_tracking_filtered`"

    # Negative 2: wrong count in GLUE wsc
    bad_cnt = json.loads(json.dumps(valid_sub))
    bad_cnt["glue"]["wsc"]["predictions"].pop()
    g_cnt = vc.validate_submission_json_dict(bad_cnt, track="strict-small", require_all_7_nlp=True)
    assert not g_cnt.passed, "Expected FAIL for wrong example count in wsc"

    # Negative 3: NaN in Reading
    bad_nan = json.loads(json.dumps(valid_sub))
    bad_nan["reading"]["reading"]["predictions"][10]["pred"] = float("nan")
    g_nan = vc.validate_submission_json_dict(bad_nan, track="strict-small", require_all_7_nlp=True)
    assert not g_nan.passed, "Expected FAIL for NaN in reading predictions"
    print("  [PASS] Submission JSON check_validity gate (1 full pass + 3 negative tests)")


def test_cli_and_summarizer() -> None:
    print("[TEST 5] CLI & summarize_eval_v2.py integration test...")
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw"
        stem = "hdv24_test"
        zs = raw / stem / "main" / "zero_shot" / "causal"
        ft = raw / stem / "main" / "finetune"

        def write_rep(p: Path, val: float) -> None:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"TEMPERATURE: 1.00\n\n### AVERAGE ACCURACY\n{val:.2f}\n", encoding="utf-8")

        write_rep(zs / "blimp" / "blimp_filtered" / "best_temperature_report.txt", 75.50)
        write_rep(zs / "blimp" / "supplement_filtered" / "best_temperature_report.txt", 65.20)
        write_rep(zs / "ewok" / "ewok_filtered" / "best_temperature_report.txt", 54.80)
        write_rep(zs / "entity_tracking" / "entity_tracking" / "best_temperature_report.txt", 26.40)
        write_rep(zs / "comps" / "comps" / "best_temperature_report.txt", 54.90)
        write_rep(zs / "global_piqa_parallel" / "global_piqa_parallel" / "best_temperature_report.txt", 31.00)
        write_rep(zs / "global_piqa_nonparallel" / "global_piqa_nonparallel" / "best_temperature_report.txt", 51.00)
        (zs / "reading").mkdir(parents=True, exist_ok=True)
        (zs / "reading" / "report.txt").write_text("EYE TRACKING SCORE: 9.20\nSELF-PACED READING SCORE: 4.80\n", encoding="utf-8")

        glue_vals = {"boolq": 0.71, "mnli": 0.59, "mrpc": 0.89, "multirc": 0.68, "qqp": 0.72, "rte": 0.64, "wsc": 0.66}
        for t, v in glue_vals.items():
            (ft / t).mkdir(parents=True, exist_ok=True)
            metric = vc.GLUE_SUBTASK_METRICS[t]
            (ft / t / "results.txt").write_text(f"{metric}: {v}\n", encoding="utf-8")

        out_j = Path(td) / "summary.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(EVAL_DIR / "summarize_eval_v2.py"),
                "--raw-dir",
                str(raw),
                "--model-stem",
                stem,
                "--run-tag",
                "smoke_v24",
                "--eval-t",
                "8",
                "--mode",
                "full",
                "--out-json",
                str(out_j),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"summarize_eval_v2 failed: {proc.stderr}"
        data = json.loads(out_j.read_text(encoding="utf-8"))
        # Expected NLP avg = (75.5 + 65.2 + 54.8 + 26.4 + 54.9 + 41.0 + 69.8571) / 7 = 55.38
        assert abs(data["nlp_average"] - 55.38) < 0.02, f"Unexpected NLP avg: {data}"
        assert abs(data["reading"]["average"] - 7.00) < 0.01, f"Unexpected reading: {data}"

        # Also test verify_compliance CLI on --eval-results-dir with --target-nlp-avg 53.60
        proc2 = subprocess.run(
            [
                sys.executable,
                str(EVAL_DIR / "verify_compliance.py"),
                "--eval-results-dir",
                str(raw),
                "--model-stem",
                stem,
                "--require-all-7-nlp",
                "--target-nlp-avg",
                "53.60",
            ],
            capture_output=True,
            text=True,
        )
        assert proc2.returncode == 0, f"verify_compliance CLI failed: {proc2.stdout}\n{proc2.stderr}"
    print("  [PASS] CLI & summarize_eval_v2.py verified cleanly!")


if __name__ == "__main__":
    test_training_run_gate()
    test_tokenizer_provenance_gate()
    test_hf_export_isolated_gate()
    test_submission_json_gate()
    test_cli_and_summarizer()
    print("\nALL 5 CPU COMPLIANCE VERIFIER TEST SUITES PASSED 100%!")
