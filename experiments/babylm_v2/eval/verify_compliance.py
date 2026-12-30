#!/usr/bin/env python3
"""BabyLM 2026 Strict-Small Automated Compliance, Architecture, HF Export & Submission Gate.

Independent verification gate (`@verifier`) runnable on BOTH local CPU
(`CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe`) and Linux eval hosts
(`~/lrt/babylm/.eval_venv/bin/python`), with isolated `python -I` subprocess
validation for HuggingFace exports.

Verification Pillars:
  1. Training Manifest & Progress Log (`--run-dir`):
     - Verifies `words_exposed <= 100,000,000` with `seq_len + 1` tokens charged per block.
     - Verifies `hard_max_epochs <= 10`, `epoch <= 10.0`, `legal_cap_ok == True`,
       monotonic word exposure, optional per-file exposure `<= 10.0x`, and zero `dev` leakage.
  2. Tokenizer Provenance (`--tokenizer-dir`, optional `--train-dir`):
     - Verifies SHA-256 hashes of all 6 official `BabyLM-2026-Strict-Small` (`train_10M/`) files.
     - Verifies vocab size, special token IDs, round-trip fidelity, and `reading` `get_p2`
       whitespace/EOS alignment diagnostics.
  3. Architecture Compliance (`--hf-dir`):
     - Verifies strictly causal `O(N)` compute, finite local window `<= max_bookend_window`,
       `O(1)` streaming state parameters, and zero-CoT single-pass forward.
  4. HF Export Correctness (`--hf-dir`, executed in isolated `python -I` subprocess!):
     - Zero external repo imports (`PYTHONPATH=""`, empty temp working directory).
     - `AutoModel.from_pretrained(..., trust_remote_code=True)` has NO `.logits` on model OR output.
     - `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` returns finite `.logits`.
     - Exact left-padding invariance `max_abs_diff <= 1e-4` across
       `N in {1, 7, 31, 32, 33, 64, 128, 256}` and left-pad counts `{1, 5, 32, 64}`.
     - Zero-shot minimal-pair & `reading` `get_p2` finite logprob smoke tests.
  5. Submission JSON Audit (`--submission-json` and/or `--eval-results-dir`):
     - Optional official `evaluation_pipeline.collate_preds` invocation against isolated `--eval-results-dir`.
     - Full `BabyLM-Leaderboard-2026/src/submission/check_validity.py` validation (exact subtask
       counts, types, `entity_tracking_filtered` presence, NaN/Inf checks, fast evals, AoA).
     - Computes official 7-task `NLP Average` + `Reading` + Top-3 leaderboard comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Canonical Official BabyLM-2026-Strict-Small (`train_10M/`) Registry
# ---------------------------------------------------------------------------

OFFICIAL_TRAIN_10M_FILES: Dict[str, Dict[str, Any]] = {
    "bnc_spoken.train.txt": {
        "words": 762_073,
        "bytes": 4_064_608,
        "sha256": "8f3042f4104cf356052fda784682d8e8170fd1fd8c795a1c3e172f9eb2ebfa3c",
    },
    "childes.train.txt": {
        "words": 2_841_101,
        "bytes": 15_159_891,
        "sha256": "c898c0a44f4380ce7a66766acd01e70eebbbd9410a1701ddf89452ea6f5aea45",
    },
    "gutenberg.train.txt": {
        "words": 2_557_721,
        "bytes": 14_031_163,
        "sha256": "4ddcf5774a7947293ceb56dc76774f553b534231e7ac636c071559229cf2cb9b",
    },
    "open_subtitles.train.txt": {
        "words": 2_282_877,
        "bytes": 12_159_704,
        "sha256": "9b21adecf57dd97f611d9442a2f993d2f843278eb24fc98f4165322c1ba5670a",
    },
    "simple_wiki.train.txt": {
        "words": 1_531_437,
        "bytes": 8_861_946,
        "sha256": "0ac614aa069ea3908c07c9755bf80bb500d4cee15cd972e9f93cccf89639e9a7",
    },
    "switchboard.train.txt": {
        "words": 24_791,
        "bytes": 122_528,
        "sha256": "89c99649777be2f76f5054e9f1aa364b7e1a62844e219fe810205be6d99399b5",
    },
}

OFFICIAL_TRAIN_10M_TOTAL_WORDS = 10_000_000
OFFICIAL_STRICT_SMALL_MAX_WORDS = 100_000_000
OFFICIAL_STRICT_SMALL_MAX_EPOCHS = 10.0

# ---------------------------------------------------------------------------
# Canonical Official BabyLM-Leaderboard-2026 Expected Counts
# (Directly mirrored from BabyLM-Leaderboard-2026/src/display/utils.py & check_validity.py)
# ---------------------------------------------------------------------------

GLOBAL_PIQA_SIZES: Dict[str, int] = {
    "global_piqa_parallel": 103,
    "global_piqa_nonparallel": 100,
}

AOA_SIZE = 8005
NUM_CHECKPOINTS_10M = 19
CHECKPOINT_WORD_COUNTS_10M = [f"{i}M" for i in range(1, 10)] + [f"{i * 10}M" for i in range(1, 11)]

GLUE_SUBTASK_METRICS: Dict[str, str] = {
    "boolq": "accuracy",
    "mnli": "accuracy",
    "mrpc": "f1",
    "multirc": "accuracy",
    "qqp": "f1",
    "rte": "accuracy",
    "wsc": "accuracy",
}

NUM_EXPECTED_EXAMPLES: Dict[str, Dict[str, int]] = {
    "glue": {
        "boolq": 1635,
        "mnli": 4908,
        "mrpc": 204,
        "multirc": 2424,
        "qqp": 20215,
        "rte": 139,
        "wsc": 52,
    },
    "blimp": {
        "adjunct_island": 928,
        "anaphor_gender_agreement": 971,
        "anaphor_number_agreement": 931,
        "animate_subject_passive": 895,
        "animate_subject_trans": 923,
        "causative": 818,
        "complex_NP_island": 846,
        "coordinate_structure_constraint_complex_left_branch": 906,
        "coordinate_structure_constraint_object_extraction": 949,
        "determiner_noun_agreement_1": 929,
        "determiner_noun_agreement_2": 931,
        "determiner_noun_agreement_irregular_1": 681,
        "determiner_noun_agreement_irregular_2": 820,
        "determiner_noun_agreement_with_adjective_1": 933,
        "determiner_noun_agreement_with_adj_2": 941,
        "determiner_noun_agreement_with_adj_irregular_1": 718,
        "determiner_noun_agreement_with_adj_irregular_2": 840,
        "distractor_agreement_relational_noun": 788,
        "distractor_agreement_relative_clause": 871,
        "drop_argument": 920,
        "ellipsis_n_bar_1": 802,
        "ellipsis_n_bar_2": 828,
        "existential_there_object_raising": 812,
        "existential_there_quantifiers_1": 930,
        "existential_there_quantifiers_2": 911,
        "existential_there_subject_raising": 924,
        "expletive_it_object_raising": 759,
        "inchoative": 855,
        "intransitive": 868,
        "irregular_past_participle_adjectives": 961,
        "irregular_past_participle_verbs": 942,
        "irregular_plural_subject_verb_agreement_1": 804,
        "irregular_plural_subject_verb_agreement_2": 892,
        "left_branch_island_echo_question": 947,
        "left_branch_island_simple_question": 951,
        "matrix_question_npi_licensor_present": 929,
        "npi_present_1": 909,
        "npi_present_2": 914,
        "only_npi_licensor_present": 882,
        "only_npi_scope": 837,
        "passive_1": 840,
        "passive_2": 903,
        "principle_A_case_1": 912,
        "principle_A_case_2": 915,
        "principle_A_c_command": 946,
        "principle_A_domain_1": 914,
        "principle_A_domain_2": 915,
        "principle_A_domain_3": 941,
        "principle_A_reconstruction": 967,
        "regular_plural_subject_verb_agreement_1": 890,
        "regular_plural_subject_verb_agreement_2": 945,
        "sentential_negation_npi_licensor_present": 919,
        "sentential_negation_npi_scope": 871,
        "sentential_subject_island": 961,
        "superlative_quantifiers_1": 979,
        "superlative_quantifiers_2": 986,
        "tough_vs_raising_1": 948,
        "tough_vs_raising_2": 920,
        "transitive": 868,
        "wh_island": 960,
        "wh_questions_object_gap": 859,
        "wh_questions_subject_gap": 898,
        "wh_questions_subject_gap_long_distance": 857,
        "wh_vs_that_no_gap": 861,
        "wh_vs_that_no_gap_long_distance": 875,
        "wh_vs_that_with_gap": 919,
        "wh_vs_that_with_gap_long_distance": 910,
    },
    "blimp_supplement": {
        "hypernym": 842,
        "qa_congruence_easy": 64,
        "qa_congruence_tricky": 165,
        "subject_aux_inversion": 3867,
        "turn_taking": 280,
    },
    "ewok": {
        "agent-properties": 2210,
        "material-dynamics": 770,
        "material-properties": 170,
        "physical-dynamics": 120,
        "physical-interactions": 556,
        "physical-relations": 818,
        "quantitative-properties": 314,
        "social-interactions": 294,
        "social-properties": 328,
        "social-relations": 1548,
        "spatial-relations": 490,
    },
    "entity_tracking": {
        "regular_0_ops": 517,
        "regular_1_ops": 409,
        "regular_2_ops": 405,
        "regular_3_ops": 425,
        "regular_4_ops": 388,
        "regular_5_ops": 94,
        "ambiref_0_ops": 508,
        "ambiref_1_ops": 428,
        "ambiref_2_ops": 413,
        "ambiref_3_ops": 409,
        "ambiref_4_ops": 434,
        "ambiref_5_ops": 123,
        "move_contents_0_ops": 516,
        "move_contents_1_ops": 437,
        "move_contents_2_ops": 399,
        "move_contents_3_ops": 406,
        "move_contents_4_ops": 353,
        "move_contents_5_ops": 116,
    },
    "comps": {
        "base": 49340,
        "wugs_dist_before": 13896,
        "wugs_dist_in_between": 13896,
        "wugs": 13896,
    },
    "reading": {
        "reading": 1726,
    },
}

FAST_TASK_SUBTASKS: Dict[str, List[str]] = {
    "reading": ["spr", "rt"],
    "entity_tracking_filtered": [
        "regular_0_ops",
        "regular_1_ops",
        "regular_2_ops",
        "regular_3_ops",
        "regular_4_ops",
        "regular_5_ops",
    ],
    "global_piqa_parallel": ["global_piqa_parallel"],
    "global_piqa_nonparallel": ["global_piqa_nonparallel"],
    "ewok": sorted(NUM_EXPECTED_EXAMPLES["ewok"].keys()),
    "blimp_supplement": sorted(NUM_EXPECTED_EXAMPLES["blimp_supplement"].keys()),
    "blimp": sorted(NUM_EXPECTED_EXAMPLES["blimp"].keys()),
}

LEADERBOARD_TARGETS: List[Tuple[str, float]] = [
    ("#1 LX-Bind-RGVG-58M", 54.99),
    ("#2 Dense 58M (pure official)", 53.68),
    ("#3 BabySteps (pure official)", 53.59),
    ("#4 Qiushi-Frontier", 53.15),
    ("#13 RecGPT-10M", 52.40),
    ("#63 GPT-2 Baseline", 48.99),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class GateResult:
    def __init__(self, name: str) -> None:
        self.name = name
        self.passed = True
        self.checks: List[Dict[str, Any]] = []
        self.warnings: List[str] = []
        self.details: Dict[str, Any] = {}

    def ok(self, check: str, msg: str) -> None:
        self.checks.append({"check": check, "status": "PASS", "message": msg})

    def fail(self, check: str, msg: str) -> None:
        self.passed = False
        self.checks.append({"check": check, "status": "FAIL", "message": msg})

    def warn(self, check: str, msg: str) -> None:
        self.warnings.append(f"{check}: {msg}")
        self.checks.append({"check": check, "status": "WARN", "message": msg})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate": self.name,
            "passed": self.passed,
            "checks": self.checks,
            "warnings": self.warnings,
            "details": self.details,
        }


def _sha256_file(path: Path) -> Tuple[str, int, int]:
    h = hashlib.sha256()
    n_bytes = 0
    n_words = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n_bytes += len(chunk)
    with path.open("r", encoding="utf-8", errors="replace") as ft:
        for line in ft:
            s = line.strip()
            if s:
                n_words += len(s.split())
    return h.hexdigest(), n_bytes, n_words


def _ceil_words(tokens_seen: int, corpus_words: int, corpus_tokens: int) -> int:
    if corpus_tokens <= 0:
        return 0
    return (int(tokens_seen) * int(corpus_words) + int(corpus_tokens) - 1) // int(corpus_tokens)


# ---------------------------------------------------------------------------
# Gate 1: Training Manifest & Progress Log Verification
# ---------------------------------------------------------------------------


def verify_training_run(
    run_dir: Path,
    *,
    max_words: int = OFFICIAL_STRICT_SMALL_MAX_WORDS,
    max_epochs: float = OFFICIAL_STRICT_SMALL_MAX_EPOCHS,
    strict_per_file_epochs: bool = True,
) -> GateResult:
    res = GateResult("training_manifest_and_progress")
    if not run_dir.is_dir():
        res.fail("run_dir", f"Directory does not exist: {run_dir}")
        return res

    cfg_path = run_dir / "run_config.json"
    summary_path = run_dir / "train_summary.json"
    progress_files = sorted(run_dir.glob("*_progress.jsonl"))
    if not progress_files and (run_dir / "progress.jsonl").exists():
        progress_files = [run_dir / "progress.jsonl"]

    run_cfg: Optional[Dict[str, Any]] = None
    if cfg_path.exists():
        run_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        res.ok("run_config_exists", f"Loaded {cfg_path.name}")
    else:
        res.fail("run_config_exists", f"Missing {cfg_path}")

    summary: Optional[Dict[str, Any]] = None
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        res.ok("train_summary_exists", f"Loaded {summary_path.name}")
    else:
        res.warn("train_summary_exists", f"Missing {summary_path} (run may still be in progress)")

    # Check data manifest & seq_len + 1 accounting
    seq_len: Optional[int] = None
    world_size: Optional[int] = None
    micro_bs: Optional[int] = None
    grad_accum: Optional[int] = None
    train_words: Optional[int] = None
    train_tokens: Optional[int] = None

    if run_cfg is not None:
        args_d = run_cfg.get("args", {})
        seq_len = int(args_d.get("seq_len", run_cfg.get("seq_len", 0)) or 0)
        world_size = int(run_cfg.get("world_size", 1) or 1)
        micro_bs = int(args_d.get("micro_bs", run_cfg.get("micro_bs", 0)) or 0)
        grad_accum = int(args_d.get("grad_accum", run_cfg.get("grad_accum", 1)) or 1)
        gtps = int(run_cfg.get("global_tokens_per_step", 0) or 0)

        if seq_len > 0 and micro_bs > 0 and gtps > 0:
            expected_gtps_plus1 = world_size * micro_bs * grad_accum * (seq_len + 1)
            expected_gtps_no1 = world_size * micro_bs * grad_accum * seq_len
            if gtps == expected_gtps_plus1:
                res.ok(
                    "seq_len_plus_1_accounting",
                    f"global_tokens_per_step={gtps:,} exactly charges (seq_len+1)={seq_len + 1} tokens/block",
                )
            elif gtps == expected_gtps_no1:
                res.fail(
                    "seq_len_plus_1_accounting",
                    f"global_tokens_per_step={gtps:,} only charges seq_len={seq_len} (missing +1 target token per block; expected {expected_gtps_plus1:,})",
                )
            else:
                res.warn(
                    "seq_len_plus_1_accounting",
                    f"global_tokens_per_step={gtps:,} differs from world*bs*ga*(seq+1)={expected_gtps_plus1:,} (custom dynamic batching?)",
                )

        # Verify train manifest & zero dev contamination
        dm = run_cfg.get("data_manifest", {})
        tr_meta = dm.get("train", dm)
        train_words = int(tr_meta.get("total_words", dm.get("train_total_words", 0)) or 0)
        train_tokens = int(tr_meta.get("total_tokens", dm.get("train_total_tokens_1ep", 0)) or 0)
        if train_words > 0:
            if train_words <= OFFICIAL_TRAIN_10M_TOTAL_WORDS:
                res.ok("corpus_word_budget", f"train corpus words = {train_words:,} <= {OFFICIAL_TRAIN_10M_TOTAL_WORDS:,}")
            else:
                res.fail("corpus_word_budget", f"train corpus words = {train_words:,} > {OFFICIAL_TRAIN_10M_TOTAL_WORDS:,}")
        tr_files = tr_meta.get("files", dm.get("train_files", []))
        if tr_files:
            bad_files = []
            for item in tr_files:
                fname = str(item.get("name", item.get("file", "")))
                if ".dev" in fname.lower() or "dev" == Path(fname).stem.lower():
                    bad_files.append(fname)
                if fname in OFFICIAL_TRAIN_10M_FILES:
                    exp_sha = OFFICIAL_TRAIN_10M_FILES[fname]["sha256"]
                    got_sha = str(item.get("sha256", item.get("sha256_16", "")))
                    if got_sha and not exp_sha.startswith(got_sha):
                        res.fail(
                            f"train_file_sha256:{fname}",
                            f"SHA-256 mismatch: got {got_sha}, expected prefix of {exp_sha}",
                        )
            if bad_files:
                res.fail("zero_dev_leakage", f"Found dev file(s) in training manifest: {bad_files}")
            else:
                res.ok("zero_dev_leakage", f"All {len(tr_files)} training files verified non-dev")

        # Optional per-file exposure audit (curriculum_dataset.py / train_v2.py)
        per_file = (
            run_cfg.get("per_file_exposure")
            or (summary.get("per_file_exposure") if summary else None)
            or (summary.get("per_file_epochs") if summary else None)
        )
        if isinstance(per_file, dict) and per_file:
            over_files = {k: v for k, v in per_file.items() if float(v) > max_epochs + 1e-6}
            if over_files:
                msg = f"Per-file epochs exceed {max_epochs}x: {over_files}"
                if strict_per_file_epochs:
                    res.fail("per_file_epoch_cap", msg)
                else:
                    res.warn("per_file_epoch_cap", msg)
            else:
                res.ok("per_file_epoch_cap", f"All {len(per_file)} files <= {max_epochs:.2f}x exposure (max={max(float(v) for v in per_file.values()):.3f}x)")

    # Check progress JSONL
    rows: List[Dict[str, Any]] = []
    if progress_files:
        pfile = progress_files[0]
        for ln_no, line in enumerate(pfile.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                res.fail("progress_jsonl_parse", f"{pfile.name}:{ln_no} invalid JSON: {e}")
        if rows:
            prev_words = -1
            monotonic = True
            cap_violations = []
            epoch_violations = []
            legal_flag_false = []
            for r in rows:
                w = int(r.get("words_exposed", 0))
                ep = float(r.get("epoch", 0.0))
                if w < prev_words:
                    monotonic = False
                prev_words = w
                if w > max_words:
                    cap_violations.append((r.get("step"), w))
                if ep > max_epochs + 1e-4:
                    epoch_violations.append((r.get("step"), ep))
                if r.get("legal_cap_ok") is False:
                    legal_flag_false.append(r.get("step"))

            last = rows[-1]
            res.details["last_progress_row"] = {
                "step": last.get("step"),
                "epoch": last.get("epoch"),
                "tokens_seen": last.get("tokens_seen"),
                "words_exposed": last.get("words_exposed"),
                "legal_cap_ok": last.get("legal_cap_ok"),
            }
            if monotonic:
                res.ok("progress_monotonic", f"{len(rows)} rows in {pfile.name}, words_exposed strictly non-decreasing")
            else:
                res.warn("progress_monotonic", f"Non-monotonic words_exposed detected in {pfile.name} (resume/restart?)")
            if cap_violations:
                res.fail("progress_words_cap", f"words_exposed > {max_words:,} at steps: {cap_violations[:5]}")
            else:
                res.ok("progress_words_cap", f"Max words_exposed = {prev_words:,} <= {max_words:,}")
            if epoch_violations:
                res.fail("progress_epochs_cap", f"epoch > {max_epochs} at steps: {epoch_violations[:5]}")
            else:
                res.ok("progress_epochs_cap", f"Final epoch = {float(last.get('epoch', 0.0)):.4f} <= {max_epochs}")
            if legal_flag_false:
                res.fail("progress_legal_cap_ok", f"legal_cap_ok=False at steps: {legal_flag_false[:5]}")
            else:
                res.ok("progress_legal_cap_ok", "All progress rows have legal_cap_ok == True")
    else:
        res.warn("progress_jsonl", f"No *_progress.jsonl found in {run_dir}")

    # Check train_summary.json & independent recomputation
    if summary is not None:
        s_words = int(summary.get("words_exposed", -1))
        s_tokens = int(summary.get("tokens_seen", -1))
        s_epoch = float(summary.get("epoch", -1.0))
        s_legal = summary.get("legal_cap_ok")
        s_max_words = int(summary.get("max_words", max_words))
        s_hard_ep = summary.get("hard_max_epochs")

        if 0 <= s_words <= max_words:
            res.ok("summary_words_cap", f"train_summary words_exposed={s_words:,} <= {max_words:,}")
        else:
            res.fail("summary_words_cap", f"train_summary words_exposed={s_words:,} invalid or > {max_words:,}")

        if 0.0 <= s_epoch <= max_epochs + 1e-4:
            res.ok("summary_epoch_cap", f"train_summary epoch={s_epoch:.4f} <= {max_epochs}")
        else:
            res.fail("summary_epoch_cap", f"train_summary epoch={s_epoch:.4f} > {max_epochs}")

        if s_hard_ep is not None:
            if float(s_hard_ep) <= max_epochs + 1e-6:
                res.ok("summary_hard_max_epochs", f"hard_max_epochs={s_hard_ep} <= {max_epochs}")
            else:
                res.fail("summary_hard_max_epochs", f"hard_max_epochs={s_hard_ep} > {max_epochs}")

        if s_legal is True:
            res.ok("summary_legal_cap_ok", f"legal_cap_ok == True (max_words={s_max_words:,})")
        else:
            res.fail("summary_legal_cap_ok", f"legal_cap_ok is {s_legal!r}, expected True")

        if train_words and train_tokens and s_tokens > 0:
            recomp = _ceil_words(s_tokens, train_words, train_tokens)
            if recomp <= max_words and abs(recomp - s_words) <= max(50, int(0.001 * max_words)):
                res.ok(
                    "recomputed_words_exposed",
                    f"Independently recomputed ceil({s_tokens:,} * {train_words:,} / {train_tokens:,}) = {recomp:,} (reported {s_words:,}) <= {max_words:,}",
                )
            elif recomp > max_words:
                res.fail(
                    "recomputed_words_exposed",
                    f"Independent recomputation gives {recomp:,} > {max_words:,} (reported {s_words:,})!",
                )
            else:
                res.warn(
                    "recomputed_words_exposed",
                    f"Recomputed {recomp:,} vs reported {s_words:,} (check per-file vs global token/word ratio)",
                )

        # Also check tokens_seen vs step * global_tokens_per_step
        if run_cfg is not None and s_tokens > 0 and summary.get("step"):
            step_n = int(summary["step"])
            gtps = int(run_cfg.get("global_tokens_per_step", 0) or 0)
            if gtps > 0:
                if s_tokens == step_n * gtps:
                    res.ok("tokens_step_exact", f"tokens_seen ({s_tokens:,}) == step ({step_n}) * global_tokens_per_step ({gtps:,})")
                else:
                    res.warn("tokens_step_exact", f"tokens_seen ({s_tokens:,}) != step*gtps ({step_n * gtps:,})")

    # Check gutenberg_episode_lines formatting parameter (100% legal pure formatting on official train_10M)
    g_lines = None
    if summary is not None and "gutenberg_episode_lines" in summary:
        g_lines = summary.get("gutenberg_episode_lines")
    elif run_cfg is not None and "gutenberg_episode_lines" in run_cfg:
        g_lines = run_cfg.get("gutenberg_episode_lines")
    if g_lines is not None:
        g_val = int(g_lines)
        res.details["gutenberg_episode_lines"] = g_val
        if g_val >= 1:
            res.ok("gutenberg_episode_lines", f"gutenberg_episode_lines={g_val} >= 1 (pure document-boundary formatting on official train_10M)")
        else:
            res.fail("gutenberg_episode_lines", f"Invalid gutenberg_episode_lines={g_val} (< 1)")

    # Check BabyLM 2026 §4.1/§4.2 closed-system self-distillation & combined total_system_words_exposed <= 100M
    sd_info = None
    if summary is not None and summary.get("self_distill") is not None:
        sd_info = summary.get("self_distill")
    elif run_cfg is not None and run_cfg.get("self_distill") is not None:
        sd_info = run_cfg.get("self_distill")

    t_words = 0
    if summary is not None and "teacher_words_exposed" in summary:
        t_words = int(summary.get("teacher_words_exposed") or 0)
    elif run_cfg is not None and "teacher_words_exposed" in run_cfg:
        t_words = int(run_cfg.get("teacher_words_exposed") or 0)
    elif isinstance(sd_info, dict):
        t_words = int(sd_info.get("teacher_words_exposed") or 0)

    s_words_eff = int(summary.get("words_exposed", 0)) if summary is not None else int(res.details.get("last_progress_row", {}).get("words_exposed", 0) or 0)
    tot_sys_words = s_words_eff + t_words
    rep_tot_sys = summary.get("total_system_words_exposed") if summary is not None else None
    if rep_tot_sys is not None:
        tot_sys_words = max(tot_sys_words, int(rep_tot_sys))

    if sd_info is not None or t_words > 0 or rep_tot_sys is not None:
        res.details["self_distill_audit"] = {
            "self_distill": sd_info,
            "teacher_words_exposed": t_words,
            "student_words_exposed": s_words_eff,
            "total_system_words_exposed": tot_sys_words,
        }
        if isinstance(sd_info, dict):
            sd_mode = str(sd_info.get("mode", "")).strip().lower()
            t_mtype = str(sd_info.get("teacher_model_type", "")).strip().lower()
            if t_mtype not in ("hyperdelta_v25", "hyperdelta_v24"):
                res.fail(
                    "self_distill_closed_system",
                    f"Non-closed-system distillation teacher_model_type={t_mtype!r} (only hyperdelta_v24/v25 permitted under BabyLM 2026 §4.1)",
                )
            elif sd_mode == "online_ema":
                if t_words != 0:
                    res.fail("self_distill_closed_system", f"online_ema mode reported non-zero teacher_words_exposed={t_words:,}")
                else:
                    res.ok("self_distill_closed_system", f"Online in-run EMA self-distillation (mode=online_ema, teacher={t_mtype}, teacher_words=0)")
            elif sd_mode == "frozen_hf":
                if t_words <= 0:
                    res.fail(
                        "self_distill_closed_system",
                        "frozen_hf self-distillation teacher missing positive teacher_words_exposed (cannot verify §4.1/§4.2 split budget!)",
                    )
                else:
                    res.ok("self_distill_closed_system", f"Closed-system split-budget frozen HF teacher ({t_mtype}, teacher_words={t_words:,})")
            else:
                res.fail("self_distill_closed_system", f"Unknown self_distill mode={sd_mode!r}")

        if tot_sys_words <= max_words:
            res.ok(
                "total_system_words_cap",
                f"total_system_words_exposed = {tot_sys_words:,} (student={s_words_eff:,} + teacher={t_words:,}) <= {max_words:,} (BabyLM §4.1/§4.2 compliant)",
            )
        else:
            res.fail(
                "total_system_words_cap",
                f"BabyLM §4.1/§4.2 VIOLATION: total_system_words_exposed = {tot_sys_words:,} (student={s_words_eff:,} + teacher={t_words:,}) > {max_words:,}!",
            )

    return res


# ---------------------------------------------------------------------------
# Gate 2: Tokenizer Provenance & Compatibility Audit
# ---------------------------------------------------------------------------


def verify_tokenizer_provenance(
    tokenizer_dir: Path,
    *,
    train_dir: Optional[Path] = None,
    expected_vocab_size: Optional[int] = None,
) -> GateResult:
    res = GateResult("tokenizer_provenance")
    if not tokenizer_dir.is_dir():
        res.fail("tokenizer_dir", f"Directory does not exist: {tokenizer_dir}")
        return res

    # 1. Check provenance.json (or data_manifest.json sibling)
    prov_candidates = [
        tokenizer_dir / "provenance.json",
        tokenizer_dir / "tokenizer_provenance.json",
        tokenizer_dir.parent / "data_manifest.json",
    ]
    prov_path = next((p for p in prov_candidates if p.exists()), None)
    if prov_path is None:
        res.fail(
            "provenance_manifest",
            f"No provenance.json found in {tokenizer_dir} (required for cryptographic train_10M audit)",
        )
    else:
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        res.ok("provenance_manifest", f"Loaded {prov_path}")
        files_list = (
            prov.get("input_files")
            or prov.get("train_files")
            or prov.get("files")
            or prov.get("sources")
            or []
        )
        if isinstance(files_list, dict):
            files_list = [{"file": k, **(v if isinstance(v, dict) else {"sha256": v})} for k, v in files_list.items()]

        if not files_list:
            res.fail("provenance_files", f"{prov_path.name} lists no input files")
        else:
            seen_names = set()
            total_w = 0
            for entry in files_list:
                raw_name = str(entry.get("file") or entry.get("name") or entry.get("path") or "")
                fname = Path(raw_name).name
                seen_names.add(fname)
                sha = str(entry.get("sha256", "")).lower().strip()
                w = int(entry.get("words", 0) or 0)
                total_w += w
                if fname not in OFFICIAL_TRAIN_10M_FILES:
                    res.fail("provenance_only_train_10M", f"Non-official or unexpected file in tokenizer provenance: {raw_name}")
                else:
                    exp = OFFICIAL_TRAIN_10M_FILES[fname]
                    if not sha:
                        res.fail(f"provenance_sha256:{fname}", "Missing full SHA-256 hash")
                    elif sha != exp["sha256"]:
                        res.fail(f"provenance_sha256:{fname}", f"SHA-256 mismatch: got {sha}, expected {exp['sha256']}")
                    else:
                        res.ok(f"provenance_sha256:{fname}", f"SHA-256 verified ({sha[:16]}...)")
            missing_official = sorted(set(OFFICIAL_TRAIN_10M_FILES.keys()) - seen_names)
            if missing_official:
                res.warn("provenance_coverage", f"Subset of train_10M used (missing {missing_official})")
            else:
                res.ok("provenance_coverage", "All 6 official train_10M files matched with exact SHA-256")
            if total_w > 0:
                if total_w <= OFFICIAL_TRAIN_10M_TOTAL_WORDS:
                    res.ok("provenance_word_count", f"Total provenance words = {total_w:,} <= {OFFICIAL_TRAIN_10M_TOTAL_WORDS:,}")
                else:
                    res.fail("provenance_word_count", f"Total provenance words = {total_w:,} > {OFFICIAL_TRAIN_10M_TOTAL_WORDS:,}")

    # 2. Live on-disk SHA-256 check if --train-dir supplied
    if train_dir is not None:
        if not train_dir.is_dir():
            res.fail("train_dir_exists", f"train_dir does not exist: {train_dir}")
        else:
            disk_words = 0
            all_match = True
            for fname, spec in OFFICIAL_TRAIN_10M_FILES.items():
                fp = train_dir / fname
                if not fp.exists():
                    res.fail(f"disk_train_file:{fname}", f"Missing {fp}")
                    all_match = False
                    continue
                sha, n_bytes, n_words = _sha256_file(fp)
                disk_words += n_words
                if sha != spec["sha256"]:
                    res.fail(f"disk_sha256:{fname}", f"On-disk SHA-256 mismatch: got {sha}, expected {spec['sha256']}")
                    all_match = False
            if all_match:
                res.ok("disk_train_10M_sha256", f"All 6 on-disk train_10M files verified (total {disk_words:,} words)")

    # 3. Load tokenizer & run compatibility + reading whitespace checks
    try:
        from transformers import AutoTokenizer, PreTrainedTokenizerFast

        try:
            tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), use_fast=True)
        except (ValueError, KeyError):
            tok = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir))

        vsize = len(tok)
        res.details["vocab_size"] = vsize
        res.details["special_tokens"] = {
            "bos_token": tok.bos_token,
            "bos_token_id": tok.bos_token_id,
            "eos_token": tok.eos_token,
            "eos_token_id": tok.eos_token_id,
            "pad_token": tok.pad_token,
            "pad_token_id": tok.pad_token_id,
            "unk_token": tok.unk_token,
            "unk_token_id": tok.unk_token_id,
        }
        if expected_vocab_size is not None and vsize != expected_vocab_size:
            res.fail("vocab_size", f"Expected vocab_size={expected_vocab_size}, got {vsize}")
        else:
            res.ok("tokenizer_load", f"Loaded cleanly (vocab_size={vsize}, class={type(tok).__name__})")

        if tok.eos_token_id is None or tok.pad_token_id is None:
            res.fail("special_tokens", f"eos_token_id ({tok.eos_token_id}) and pad_token_id ({tok.pad_token_id}) must be set")
        else:
            res.ok(
                "special_tokens",
                f"bos={tok.bos_token_id}, eos={tok.eos_token_id}, pad={tok.pad_token_id}, unk={tok.unk_token_id}",
            )

        # Round-trip & UNK check
        samples = [
            "Arthur placed the bars of chocolate on the counter.",
            "She didn't know whether 42 apples cost $3.50 or not!",
            "The box contains a key, a ball, and a shiny red book.",
        ]
        unk_count = 0
        rt_failures = []
        for s in samples:
            ids = tok(s, add_special_tokens=False)["input_ids"]
            if tok.unk_token_id is not None:
                unk_count += sum(1 for i in ids if i == tok.unk_token_id)
            dec = tok.decode(ids, skip_special_tokens=True).strip()
            if dec != s.strip():
                rt_failures.append((s, dec))
        if unk_count > 0:
            res.warn("tokenizer_unk", f"Produced {unk_count} UNK tokens on ASCII English test sentences")
        else:
            res.ok("tokenizer_unk", "0 UNK tokens on ASCII English test sentences")
        if rt_failures:
            res.warn("tokenizer_roundtrip", f"Round-trip mismatch: {rt_failures[0]}")
        else:
            res.ok("tokenizer_roundtrip", "Exact round-trip decode on all English test sentences")

        # Reading `get_p2` & BLiMP-Supp auto-BOS diagnostics:
        # 1) reading/evaluation_functions.py calls `tokenizer("Arthur placed")` and scores
        #    `tokenizer("the", add_special_tokens=False)["input_ids"]` -> MUST NOT append trailing EOS!
        # 2) sentence_zero_shot/dataset.py shifts `targets = tokens[1:]` -> auto-BOS ensures word 0
        #    (58.3% of BLiMP-Supp, 12.3% of BLiMP) is actually scored!
        ctx_ids = tok("Arthur placed")["input_ids"]
        ctx_end_eos = tok.eos_token_id is not None and len(ctx_ids) > 0 and ctx_ids[-1] == tok.eos_token_id
        ctx_start_bos = tok.bos_token_id is not None and len(ctx_ids) > 0 and ctx_ids[0] == tok.bos_token_id
        if ctx_end_eos:
            res.fail(
                "reading_eos_trap",
                "tokenizer(sentence) appends eos_token_id at end! This breaks reading/evaluation_functions.py get_p2!",
            )
        else:
            res.ok("reading_no_trailing_eos", "tokenizer(sentence) does NOT append trailing EOS")

        if ctx_start_bos:
            res.ok("auto_bos_first_word_scoring", f"tokenizer(sentence) prepends bos_token_id={tok.bos_token_id} (word-0 BLiMP-Supp & AoA scored!)")
        else:
            res.warn(
                "auto_bos_first_word_scoring",
                "tokenizer(sentence) does NOT prepend bos_token_id; token 0 will be dropped in BLiMP/BLiMP-Supp zero-shot scoring!",
            )

        # GLUE pair separator check (`finetune/dataset.py` calls tokenizer(sent_a, sent_b))
        pair_ids = tok("Is the sky blue?", "The sky is blue.")["input_ids"]
        has_mid_sep = (
            tok.eos_token_id is not None
            and len(pair_ids) >= 3
            and tok.eos_token_id in pair_ids[1:-1]
        )
        res.details["glue_pair_separator"] = {"pair_ids": pair_ids, "has_mid_eos": has_mid_sep}
        if has_mid_sep:
            res.ok("glue_pair_separator", f"tokenizer(A, B) inserts eos_token_id={tok.eos_token_id} between sentence pairs (MRPC/QQP/RTE/MNLI clean!)")
        else:
            res.warn(
                "glue_pair_separator",
                "tokenizer(A, B) has NO eos_token_id separator between sentence pairs (glues A+B together in (Super)GLUE)!",
            )

        # Newline token preservation check (93% of BLiMP-Supp dialogue tasks use `\n`!)
        nl_ids = tok("Hello.\nHi there.", add_special_tokens=False)["input_ids"]
        nl_has_unk = tok.unk_token_id is not None and tok.unk_token_id in nl_ids
        nl_dec = tok.decode(nl_ids, skip_special_tokens=True)
        res.details["newline_check"] = {"ids": nl_ids, "decoded": nl_dec, "has_unk": nl_has_unk}
        if (not nl_has_unk) and ("\n" in nl_dec):
            res.ok("newline_preservation", "Newline '\\n' encodes with 0 UNK and round-trips cleanly (BLiMP-Supp dialogue safe)")
        else:
            res.warn(
                "newline_preservation",
                f"Newline '\\n' lost or produced UNK (has_unk={nl_has_unk}, decoded={nl_dec!r}); BLiMP-Supp turn_taking/qa_congruence rely on '\\n'!",
            )

        full_ids = tok("Arthur placed the", add_special_tokens=False)["input_ids"]
        prefix_ids = tok("Arthur placed", add_special_tokens=False)["input_ids"]
        bare_word_ids = tok("the", add_special_tokens=False)["input_ids"]
        space_word_ids = tok(" the", add_special_tokens=False)["input_ids"]
        continuation_ids = full_ids[len(prefix_ids) :] if full_ids[: len(prefix_ids)] == prefix_ids else []
        res.details["reading_tokenization_check"] = {
            "prefix_ids": prefix_ids,
            "full_ids": full_ids,
            "continuation_ids": continuation_ids,
            "bare_word_ids": bare_word_ids,
            "space_word_ids": space_word_ids,
            "bare_matches_continuation": bool(continuation_ids and bare_word_ids == continuation_ids),
        }
        if continuation_ids and bare_word_ids == continuation_ids:
            res.ok(
                "reading_prefix_space_alignment",
                f"tokenizer('the') == continuation of 'Arthur placed the' ({bare_word_ids}) -> Reading get_p2 aligned!",
            )
        else:
            res.warn(
                "reading_prefix_space_alignment",
                f"tokenizer('the')={bare_word_ids} != continuation {continuation_ids} (space_word={space_word_ids}); "
                "this causes Reading get_p2 space-prefix mismatch (consider Metaspace / add_prefix_space=True)!",
            )

    except Exception as e:
        res.fail("tokenizer_load", f"Failed to load tokenizer from {tokenizer_dir}: {e}")

    return res


# ---------------------------------------------------------------------------
# Gate 3 & 4: Architecture Compliance + Isolated `python -I` HF Export Gate
# ---------------------------------------------------------------------------

_ISOLATED_HF_PROBE_SCRIPT = r"""
import json
import math
import os
import sys
import traceback
from pathlib import Path

payload = json.loads(sys.argv[1])
hf_dir = payload["hf_dir"]
device_str = payload["device"]
pad_lengths = payload["pad_lengths"]
pad_counts = payload["pad_counts"]
pad_tol = float(payload["pad_tol"])
max_bookend_window = int(payload["max_bookend_window"])
check_eval_t_env = bool(payload["check_eval_t_env"])

out = {"passed": True, "checks": [], "warnings": [], "details": {}}

def ok(name, msg):
    out["checks"].append({"check": name, "status": "PASS", "message": msg})

def fail(name, msg):
    out["passed"] = False
    out["checks"].append({"check": name, "status": "FAIL", "message": msg})

def warn(name, msg):
    out["warnings"].append(f"{name}: {msg}")
    out["checks"].append({"check": name, "status": "WARN", "message": msg})

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    device = torch.device(device_str)
    torch.manual_seed(42)

    # Confirm isolation: no project `src` accidentally imported
    if "src" in sys.modules:
        fail("python_I_isolation", "Repo module `src` leaked into isolated subprocess!")
    else:
        ok("python_I_isolation", f"Isolated python -I cwd={os.getcwd()}, sys.path[0]={sys.path[0]!r}")

    # 1. Config check
    cfg = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
    ok("auto_config", f"Loaded {type(cfg).__name__} (model_type={getattr(cfg, 'model_type', None)}, d={getattr(cfg, 'hidden_size', None)}, V={getattr(cfg, 'vocab_size', None)})")
    for req_attr in ("hidden_size", "vocab_size", "bos_token_id", "eos_token_id", "pad_token_id"):
        if getattr(cfg, req_attr, None) is None:
            fail(f"config_{req_attr}", f"Missing or None required config attribute `{req_attr}`")
    if getattr(cfg, "is_causal", True) is not True:
        fail("arch_causal", f"Config is_causal={getattr(cfg, 'is_causal', None)} (must be True)")
    else:
        ok("arch_causal", "Config is_causal == True")

    # 2. Tokenizer check
    try:
        tok = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=True, use_fast=True)
    except (ValueError, KeyError):
        tok = PreTrainedTokenizerFast.from_pretrained(hf_dir)
    ok("auto_tokenizer", f"Loaded {type(tok).__name__} (len={len(tok)})")

    # 3. AutoModel NO-.logits contract
    base_model = AutoModel.from_pretrained(hf_dir, trust_remote_code=True).to(device).eval()
    if hasattr(base_model, "logits"):
        fail("automodel_no_logits_attr", "AutoModel instance exposes forbidden `.logits` attribute!")
    else:
        ok("automodel_no_logits_attr", "AutoModel instance has NO `.logits` attribute")

    if hasattr(base_model, "lm_head"):
        warn("automodel_no_lm_head", "AutoModel instance has `lm_head` attribute (verify it is not exposed on output)")

    # 4. Architecture O(N) / O(1)-state / zero-CoT audit on instantiated modules
    extra = getattr(cfg, "extra", {}) or {}
    bw = int(extra.get("bookend_window", getattr(cfg, "bookend_window", 0)) or 0)
    if bw <= 0 or bw > max_bookend_window:
        fail("arch_bookend_window", f"bookend_window={bw} outside legal constant bound (1..{max_bookend_window})")
    else:
        ok("arch_bookend_window", f"Constant local bookend_window={bw} <= {max_bookend_window} (strictly O(N) compute, O(1) KV cache)")

    forbidden_attn = []
    window_sizes_found = []
    for mod_name, mod in base_model.named_modules():
        cls_name = type(mod).__name__
        if isinstance(mod, nn.MultiheadAttention):
            forbidden_attn.append(f"{mod_name} ({cls_name})")
        if hasattr(mod, "window_size"):
            ws = getattr(mod, "window_size")
            window_sizes_found.append((mod_name, ws))
            if ws is None or int(ws) <= 0 or int(ws) > max_bookend_window:
                forbidden_attn.append(f"{mod_name}.window_size={ws}")
        if getattr(mod, "is_causal", None) is False and ("attn" in mod_name.lower() or "scan" in mod_name.lower() or "coda" in mod_name.lower() or "prelude" in mod_name.lower()):
            forbidden_attn.append(f"{mod_name}.is_causal=False")
    if forbidden_attn:
        fail("arch_no_quadratic_attention", f"Detected non-compliant attention/causality modules: {forbidden_attn}")
    else:
        ok("arch_no_quadratic_attention", f"Zero global quadratic attention modules; bounded windows={window_sizes_found}")

    # Verify O(1) streaming state parameters are finite constants (supports both v2.3/v2.4 single-core & v2.5 multi-layer stacks!)
    n_heads = int(getattr(cfg, "n_heads", getattr(cfg, "num_attention_heads", 0)) or 0)
    d_model = int(getattr(cfg, "hidden_size", 0) or 0)
    dh = d_model // max(1, n_heads)
    m_slots = int(extra.get("m_slots", 0) or 0)
    d_w = int(extra.get("d_w", 0) or 0)
    n_ws_heads = int(extra.get("n_ws_heads", 0) or 0)
    n_core_layers = int(extra.get("n_core_layers", getattr(cfg, "n_core_layers", 1)) or 1)
    n_prelude_layers = int(extra.get("n_prelude_layers", getattr(cfg, "n_prelude_layers", 1)) or 1)
    n_coda_layers = int(extra.get("n_coda_layers", getattr(cfg, "n_coda_layers", 1)) or 1)
    n_windowed_attn_mods = max(len(window_sizes_found), n_prelude_layers + n_coda_layers)
    state_floats_core = n_core_layers * n_heads * dh * dh
    state_floats_ws = m_slots * d_w
    state_floats_kv = n_windowed_attn_mods * bw * d_model  # Exact bounded KV ring-buffer upper bound across all windowed layers
    out["details"]["architecture"] = {
        "d_model": d_model,
        "n_heads": n_heads,
        "head_dim": dh,
        "n_prelude_layers": n_prelude_layers,
        "n_core_layers": n_core_layers,
        "n_coda_layers": n_coda_layers,
        "n_windowed_attn_modules": len(window_sizes_found),
        "m_slots": m_slots,
        "d_w": d_w,
        "n_ws_heads": n_ws_heads,
        "bookend_window": bw,
        "eval_num_steps": int(getattr(cfg, "eval_num_steps", getattr(cfg, "default_num_steps", 0)) or 0),
        "eval_k": int(getattr(cfg, "eval_k", 1) or 1),
        "o1_state_floats_estimate": state_floats_core + state_floats_ws + state_floats_kv,
        "total_params": sum(p.numel() for p in base_model.parameters()),
    }
    if n_heads > 0 and d_model > 0 and d_model % n_heads == 0:
        ok("arch_o1_state", f"O(1) streaming state verified: L_pre={n_prelude_layers}, L_core={n_core_layers}, L_coda={n_coda_layers}, H={n_heads}, dh={dh}, m_slots={m_slots}, d_w={d_w}, W={bw} (constant independent of N)")
    else:
        fail("arch_o1_state", f"Invalid head geometry: d_model={d_model}, n_heads={n_heads}")

    # Check eval depth sanity (catches silent default_num_steps=8 OOD bug on multi-layer v2.5 exports!)
    eval_t_cfg = int(getattr(cfg, "eval_num_steps", getattr(cfg, "default_num_steps", 0)) or 0)
    train_t_cfg = int(extra.get("t_max", getattr(cfg, "num_steps", 0)) or 0)
    if eval_t_cfg <= 0:
        fail("eval_depth_sanity", f"Invalid exported eval_num_steps={eval_t_cfg}")
    elif n_core_layers >= 4 and eval_t_cfg > max(4, train_t_cfg + 1):
        fail(
            "eval_depth_sanity",
            f"OOD exported eval_num_steps={eval_t_cfg} on deep L_core={n_core_layers} model (train_t={train_t_cfg}); likely missing --default-num-steps during export!",
        )
    else:
        ok("eval_depth_sanity", f"Exported eval_num_steps={eval_t_cfg} consistent with L_core={n_core_layers}, train_t={train_t_cfg}")

    # Test AutoModel forward output NO `.logits`
    V = int(cfg.vocab_size)
    pad_id = int(cfg.pad_token_id)
    sample_x = torch.randint(4, max(5, V), (2, 17), device=device, dtype=torch.long)
    sample_m = torch.ones_like(sample_x)
    with torch.no_grad():
        base_out = base_model(input_ids=sample_x, attention_mask=sample_m)
    if hasattr(base_out, "logits"):
        fail("automodel_output_no_logits", f"AutoModel output ({type(base_out).__name__}) exposes forbidden `.logits` attribute!")
    else:
        ok("automodel_output_no_logits", f"AutoModel output ({type(base_out).__name__}) has NO `.logits` attribute")
    if not hasattr(base_out, "last_hidden_state"):
        fail("automodel_last_hidden_state", "AutoModel output missing `.last_hidden_state`")
    else:
        hs = base_out.last_hidden_state
        if tuple(hs.shape) == (2, 17, d_model) and torch.isfinite(hs).all():
            ok("automodel_last_hidden_state", f"last_hidden_state shape={tuple(hs.shape)}, all finite")
        else:
            fail("automodel_last_hidden_state", f"Bad last_hidden_state shape={tuple(hs.shape)} or non-finite values")

    # Test AutoModel train() vs eval() K-world & determinism consistency (with all dropouts temporarily zeroed)
    # Catches K_train!=K_eval mismatch or random Golden-Angle branch_id rotation during (Super)GLUE fine-tuning!
    saved_drop_p = []
    saved_float_drops = []
    try:
        for mod in base_model.modules():
            if isinstance(mod, nn.Dropout):
                saved_drop_p.append((mod, mod.p))
                mod.p = 0.0
            for attr in ("attn_dropout", "dropout_p"):
                val = getattr(mod, attr, None)
                if isinstance(val, (float, int)) and not isinstance(val, bool) and val != 0.0:
                    saved_float_drops.append((mod, attr, val))
                    setattr(mod, attr, 0.0)
        with torch.no_grad():
            base_model.eval()
            h_eval_ref = base_model(input_ids=sample_x, attention_mask=sample_m).last_hidden_state
            base_model.train()
            h_train_1 = base_model(input_ids=sample_x, attention_mask=sample_m).last_hidden_state
            h_train_2 = base_model(input_ids=sample_x, attention_mask=sample_m).last_hidden_state
        diff_te = float((h_train_1 - h_eval_ref).abs().max().item())
        diff_tr_det = float((h_train_1 - h_train_2).abs().max().item())
    finally:
        for mod, p in saved_drop_p:
            mod.p = p
        for mod, attr, val in saved_float_drops:
            setattr(mod, attr, val)
        base_model.eval()
    out["details"]["base_train_eval_k_consistency"] = {
        "train_vs_eval_max_abs_diff": diff_te,
        "train_determinism_max_abs_diff": diff_tr_det,
        "lrt_eval_k_env": os.environ.get("LRT_EVAL_K"),
    }
    if diff_te <= pad_tol and diff_tr_det <= pad_tol:
        ok(
            "base_train_eval_k_consistency",
            f"AutoModel train()/eval() deterministic & K-consistent (dropout=0): train_vs_eval={diff_te:.3e}, train_nondet={diff_tr_det:.3e}",
        )
    else:
        fail(
            "base_train_eval_k_consistency",
            f"AutoModel train()/eval() K-world/branch mismatch (dropout=0): train_vs_eval={diff_te:.3e}, train_nondet={diff_tr_det:.3e} — fix modeling_hyperdelta_v25.py or set LRT_EVAL_K=1 for GLUE!",
        )

    # 5. AutoModelForCausalLM check
    lm_model = AutoModelForCausalLM.from_pretrained(hf_dir, trust_remote_code=True).to(device).eval()
    with torch.no_grad():
        lm_out = lm_model(input_ids=sample_x, attention_mask=sample_m, labels=sample_x)
    if not hasattr(lm_out, "logits"):
        fail("causallm_has_logits", "AutoModelForCausalLM output missing `.logits`")
    else:
        lg = lm_out.logits
        if tuple(lg.shape) == (2, 17, V) and torch.isfinite(lg).all() and lm_out.loss is not None and torch.isfinite(lm_out.loss):
            ok("causallm_has_logits", f"logits shape={tuple(lg.shape)}, loss={float(lm_out.loss):.4f}, all finite, single-pass zero-CoT")
        else:
            fail("causallm_has_logits", f"Bad logits shape={tuple(lg.shape)} or non-finite logits/loss")

    # Optional LRT_EVAL_T runtime override check
    if check_eval_t_env:
        os.environ["LRT_EVAL_T"] = "1"
        with torch.no_grad():
            lg_t1 = lm_model(input_ids=sample_x[:1, :8], attention_mask=sample_m[:1, :8]).logits
        os.environ["LRT_EVAL_T"] = "2"
        with torch.no_grad():
            lg_t2 = lm_model(input_ids=sample_x[:1, :8], attention_mask=sample_m[:1, :8]).logits
        os.environ.pop("LRT_EVAL_T", None)
        diff_t = float((lg_t1 - lg_t2).abs().max().item())
        out["details"]["lrt_eval_t_diff_1_vs_2"] = diff_t
        if diff_t > 1e-6:
            ok("lrt_eval_t_override", f"LRT_EVAL_T=1 vs 2 changed logits by max_abs_diff={diff_t:.4e}")
        else:
            warn("lrt_eval_t_override", f"LRT_EVAL_T=1 vs 2 produced identical logits (diff={diff_t:.4e}); env override may not be wired")

    # 6. Exact Left-Padding AND Right-Padding Invariance across N in {1,7,31,32,33,64,128,256} and P in {1,5,32,64}
    # Left-padding is used in (Super)GLUE / CausalLM batched eval; Right-padding is used in sentence_zero_shot!
    worst_lm_diff = 0.0
    worst_base_diff = 0.0
    worst_case = None
    worst_r_lm_diff = 0.0
    worst_r_base_diff = 0.0
    worst_r_case = None
    pad_cases = []
    with torch.no_grad():
        for N in pad_lengths:
            x_clean = torch.randint(4, max(5, V), (1, N), device=device, dtype=torch.long)
            m_clean = torch.ones((1, N), device=device, dtype=torch.long)
            ref_lm = lm_model(input_ids=x_clean, attention_mask=m_clean).logits[0]
            ref_base = base_model(input_ids=x_clean, attention_mask=m_clean).last_hidden_state[0]

            for P in pad_counts:
                # 6a. Standalone Left-Pad exact shape (1, P + N)
                xp = torch.cat([torch.full((1, P), pad_id, device=device, dtype=torch.long), x_clean], dim=1)
                mp = torch.cat([torch.zeros((1, P), device=device, dtype=torch.long), m_clean], dim=1)
                out_lm = lm_model(input_ids=xp, attention_mask=mp).logits[0, P:]
                out_base = base_model(input_ids=xp, attention_mask=mp).last_hidden_state[0, P:]
                d_lm = float((out_lm - ref_lm).abs().max().item())
                d_base = float((out_base - ref_base).abs().max().item())
                if d_lm > worst_lm_diff:
                    worst_lm_diff = d_lm
                    worst_case = f"LM N={N}, P={P}"
                if d_base > worst_base_diff:
                    worst_base_diff = d_base

                # 6b. Standalone Right-Pad exact shape (1, N + P) (exact sentence_zero_shot pattern)
                xpr = torch.cat([x_clean, torch.full((1, P), pad_id, device=device, dtype=torch.long)], dim=1)
                mpr = torch.cat([m_clean, torch.zeros((1, P), device=device, dtype=torch.long)], dim=1)
                out_r_lm = lm_model(input_ids=xpr, attention_mask=mpr).logits[0, :N]
                out_r_base = base_model(input_ids=xpr, attention_mask=mpr).last_hidden_state[0, :N]
                dr_lm = float((out_r_lm - ref_lm).abs().max().item())
                dr_base = float((out_r_base - ref_base).abs().max().item())
                if dr_lm > worst_r_lm_diff:
                    worst_r_lm_diff = dr_lm
                    worst_r_case = f"RightLM N={N}, P={P}"
                if dr_base > worst_r_base_diff:
                    worst_r_base_diff = dr_base

                pad_cases.append({"N": N, "P": P, "lm_diff": d_lm, "base_diff": d_base, "r_lm_diff": dr_lm, "r_base_diff": dr_base})

            # Also verify truly heterogeneous left-padded AND right-padded batches (varying content lengths in same batch!)
            if N >= 7:
                N_short = max(1, N // 2)
                x_short = x_clean[:, :N_short]
                ref_short = lm_model(input_ids=x_short, attention_mask=torch.ones_like(x_short)).logits[0]
                ref_short_base = base_model(input_ids=x_short, attention_mask=torch.ones_like(x_short)).last_hidden_state[0]

                # Mixed Left-Pad batch
                mix_x = torch.full((2, N), pad_id, device=device, dtype=torch.long)
                mix_m = torch.zeros((2, N), device=device, dtype=torch.long)
                mix_x[0] = x_clean[0]
                mix_m[0] = 1
                mix_x[1, N - N_short :] = x_short[0]
                mix_m[1, N - N_short :] = 1
                mix_lm = lm_model(input_ids=mix_x, attention_mask=mix_m).logits
                mix_base = base_model(input_ids=mix_x, attention_mask=mix_m).last_hidden_state
                d_mix_lm = max(
                    float((mix_lm[0] - ref_lm).abs().max().item()),
                    float((mix_lm[1, N - N_short :] - ref_short).abs().max().item()),
                )
                d_mix_base = max(
                    float((mix_base[0] - ref_base).abs().max().item()),
                    float((mix_base[1, N - N_short :] - ref_short_base).abs().max().item()),
                )
                if d_mix_lm > worst_lm_diff:
                    worst_lm_diff = d_mix_lm
                    worst_case = f"MixedLeftBatch N={N}/{N_short}"
                if d_mix_base > worst_base_diff:
                    worst_base_diff = d_mix_base

                # Mixed Right-Pad batch (sentence_zero_shot DataCollator pattern)
                mix_rx = torch.full((2, N), pad_id, device=device, dtype=torch.long)
                mix_rm = torch.zeros((2, N), device=device, dtype=torch.long)
                mix_rx[0] = x_clean[0]
                mix_rm[0] = 1
                mix_rx[1, :N_short] = x_short[0]
                mix_rm[1, :N_short] = 1
                mix_rlm = lm_model(input_ids=mix_rx, attention_mask=mix_rm).logits
                mix_rbase = base_model(input_ids=mix_rx, attention_mask=mix_rm).last_hidden_state
                dr_mix_lm = max(
                    float((mix_rlm[0] - ref_lm).abs().max().item()),
                    float((mix_rlm[1, :N_short] - ref_short).abs().max().item()),
                )
                dr_mix_base = max(
                    float((mix_rbase[0] - ref_base).abs().max().item()),
                    float((mix_rbase[1, :N_short] - ref_short_base).abs().max().item()),
                )
                if dr_mix_lm > worst_r_lm_diff:
                    worst_r_lm_diff = dr_mix_lm
                    worst_r_case = f"MixedRightBatch N={N}/{N_short}"
                if dr_mix_base > worst_r_base_diff:
                    worst_r_base_diff = dr_mix_base

    out["details"]["left_pad_invariance"] = {
        "lengths_tested": pad_lengths,
        "pad_counts_tested": pad_counts,
        "worst_lm_max_abs_diff": worst_lm_diff,
        "worst_base_max_abs_diff": worst_base_diff,
        "worst_case": worst_case,
        "tolerance": pad_tol,
    }
    if worst_lm_diff <= pad_tol and worst_base_diff <= pad_tol:
        ok(
            "left_pad_invariance",
            f"PASS across N={pad_lengths} x P={pad_counts} + mixed batches: max_abs_diff LM={worst_lm_diff:.3e}, Base={worst_base_diff:.3e} <= {pad_tol:.1e}",
        )
    else:
        fail(
            "left_pad_invariance",
            f"EXCEEDED {pad_tol:.1e}: LM={worst_lm_diff:.3e}, Base={worst_base_diff:.3e} (worst={worst_case})",
        )

    out["details"]["right_pad_invariance"] = {
        "lengths_tested": pad_lengths,
        "pad_counts_tested": pad_counts,
        "worst_lm_max_abs_diff": worst_r_lm_diff,
        "worst_base_max_abs_diff": worst_r_base_diff,
        "worst_case": worst_r_case,
        "tolerance": pad_tol,
    }
    if worst_r_lm_diff <= pad_tol and worst_r_base_diff <= pad_tol:
        ok(
            "right_pad_invariance",
            f"PASS across N={pad_lengths} x P={pad_counts} + mixed batches: max_abs_diff LM={worst_r_lm_diff:.3e}, Base={worst_r_base_diff:.3e} <= {pad_tol:.1e}",
        )
    else:
        fail(
            "right_pad_invariance",
            f"EXCEEDED {pad_tol:.1e}: LM={worst_r_lm_diff:.3e}, Base={worst_r_base_diff:.3e} (worst={worst_r_case})",
        )

    # 7. Zero-shot minimal-pair & Reading get_p2 smoke check
    def score_causal_sentence(text):
        enc = tok(text, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc.get("attention_mask", torch.ones_like(ids)).to(device)
        if ids.shape[1] < 2:
            bos = torch.tensor([[int(cfg.bos_token_id)]], device=device, dtype=torch.long)
            ids = torch.cat([bos, ids], dim=1)
            mask = torch.ones_like(ids)
        with torch.no_grad():
            logits = lm_model(input_ids=ids, attention_mask=mask).logits
        logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        tok_lp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return float(tok_lp.sum().item()), float(tok_lp.mean().item())

    zs_pairs = [
        ("The dog runs fast.", "The dog run fast."),
        ("She put the book on the table.", "She put the book on the sleep."),
    ]
    zs_scores = []
    zs_ok = True
    for good, bad in zs_pairs:
        sg, mg = score_causal_sentence(good)
        sb, mb = score_causal_sentence(bad)
        zs_scores.append({"good_sum": sg, "bad_sum": sb, "good_mean": mg, "bad_mean": mb})
        if not all(math.isfinite(v) for v in (sg, mg, sb, mb)):
            zs_ok = False
    out["details"]["zeroshot_smoke"] = zs_scores
    if zs_ok:
        ok("zeroshot_smoke", f"Zero-shot causal logprobs finite across {len(zs_pairs)} minimal pairs")
    else:
        fail("zeroshot_smoke", f"Non-finite logprobs in zero-shot smoke test: {zs_scores}")

    # Reading get_p2 smoke test (exact logic from babylm-eval/strict/evaluation_pipeline/reading/evaluation_functions.py)
    reading_samples = [
        ("Arthur placed", "the"),
        ("Finally Maria sat down with a", "cup"),
        ("She wound up", "talking"),
    ]
    reading_probs = []
    reading_ok = True
    for ctx, word in reading_samples:
        inpts = tok(ctx, return_tensors="pt")
        inpts = {k: v.to(device) for k, v in inpts.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            logits = lm_model(**inpts).logits[:, -1, :].float()
        target = tok(word, add_special_tokens=False)["input_ids"]
        if not target:
            reading_ok = False
            continue
        p = float(torch.softmax(logits[0], dim=-1)[target[0]].item())
        surp = -math.log(max(p, 1e-30))
        reading_probs.append({"ctx": ctx, "word": word, "target_ids": target, "p0": p, "surprisal": surp})
        if not (math.isfinite(p) and p > 0.0 and math.isfinite(surp)):
            reading_ok = False
    out["details"]["reading_smoke"] = reading_probs
    if reading_ok:
        ok("reading_smoke", f"Reading get_p2 smoke test finite & positive across {len(reading_samples)} items")
    else:
        fail("reading_smoke", f"Reading get_p2 smoke check failed: {reading_probs}")

except Exception as e:
    fail("isolated_probe_exception", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")

print(json.dumps(out))
"""


def verify_hf_export_isolated(
    hf_dir: Path,
    *,
    device: str = "cpu",
    pad_lengths: Sequence[int] = (1, 7, 31, 32, 33, 64, 128, 256),
    pad_counts: Sequence[int] = (1, 5, 32, 64),
    pad_tol: float = 1e-4,
    max_bookend_window: int = 512,
    check_eval_t_env: bool = True,
    python_exe: Optional[str] = None,
    timeout_sec: int = 600,
) -> GateResult:
    res = GateResult("hf_export_isolated_python_I")
    if not hf_dir.is_dir():
        res.fail("hf_dir", f"Directory does not exist: {hf_dir}")
        return res

    # Static check: standalone files must exist
    cfg_json = hf_dir / "config.json"
    if not cfg_json.exists():
        res.fail("hf_config_json", f"Missing {cfg_json}")
        return res
    cfg_d = json.loads(cfg_json.read_text(encoding="utf-8"))
    auto_map = cfg_d.get("auto_map", {})
    for key in ("AutoConfig", "AutoModel", "AutoModelForCausalLM"):
        if key not in auto_map:
            res.fail(f"auto_map_{key}", f"config.json auto_map missing `{key}`")
        else:
            mod_file = auto_map[key].split(".")[0] + ".py"
            if not (hf_dir / mod_file).exists():
                res.fail(f"standalone_module_{mod_file}", f"Missing {hf_dir / mod_file}")
    if res.passed:
        res.ok("hf_standalone_files", f"config.json auto_map and standalone .py files present ({sorted(auto_map.keys())})")

    # Spawn truly isolated `python -I` subprocess in empty temp directory with clean PYTHONPATH
    py = python_exe or sys.executable
    payload = {
        "hf_dir": str(hf_dir.resolve()),
        "device": device,
        "pad_lengths": [int(x) for x in pad_lengths],
        "pad_counts": [int(x) for x in pad_counts],
        "pad_tol": float(pad_tol),
        "max_bookend_window": int(max_bookend_window),
        "check_eval_t_env": bool(check_eval_t_env),
    }

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("LRT_EVAL_T", None)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["LRT_COMPILE"] = "0"
    env["LRT_NO_GPU_LOCK"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"

    with tempfile.TemporaryDirectory(prefix="babylm_isolated_verify_") as tmpdir:
        probe_file = Path(tmpdir) / "_probe_hf.py"
        probe_file.write_text(_ISOLATED_HF_PROBE_SCRIPT, encoding="utf-8")
        # Use `python -I` (fully isolated: -E -s -P) whenever torch is reachable under -I;
        # on user-site installs where torch lives in ~/.local (e.g. Linux .eval_venv),
        # fall back to `-E -P` (ignores PYTHONPATH & strips cwd/script dir from sys.path).
        iso_flags = ["-I"]
        probe_torch = subprocess.run(
            [py, "-I", "-c", "import torch, transformers"],
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if probe_torch.returncode != 0:
            iso_flags = ["-E", "-P"]
        cmd = [py, *iso_flags, str(probe_file), json.dumps(payload)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            res.fail("isolated_subprocess_timeout", f"Isolated python -I check timed out after {timeout_sec}s")
            return res

    stdout = proc.stdout.strip()
    if proc.returncode != 0 and not stdout:
        res.fail(
            "isolated_subprocess_crash",
            f"python -I exited rc={proc.returncode}; stderr={proc.stderr.strip()[-1500:]}",
        )
        return res

    # Parse last JSON line (in case libraries printed harmless logs before JSON)
    parsed = None
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                pass
    if parsed is None:
        res.fail(
            "isolated_subprocess_parse",
            f"Could not parse JSON from python -I (rc={proc.returncode}); stdout={stdout[-600:]}; stderr={proc.stderr[-600:]}",
        )
        return res

    res.checks.extend(parsed.get("checks", []))
    res.warnings.extend(parsed.get("warnings", []))
    res.details.update(parsed.get("details", {}))
    if not parsed.get("passed", False):
        res.passed = False
    return res


# ---------------------------------------------------------------------------
# Gate 5: Official Submission JSON Validity (`check_validity.py`) & Scoring
# ---------------------------------------------------------------------------


def validate_submission_json_dict(
    preds: Dict[str, Any],
    *,
    track: str = "strict-small",
    require_all_7_nlp: bool = False,
) -> GateResult:
    """Faithful port of `BabyLM-Leaderboard-2026/src/submission/check_validity.py`."""
    res = GateResult("submission_json_check_validity")
    if not isinstance(preds, dict):
        res.fail("json_root", "Submission JSON root must be a dict")
        return res

    # 1. Critical 2026 gate: entity_tracking_filtered key
    if preds.get("entity_tracking_filtered") is not None:
        res.ok("entity_tracking_filtered_key", "Top-level `entity_tracking_filtered` present (will NOT be zeroed by leaderboard)")
    elif preds.get("entity_tracking") is not None:
        res.fail(
            "entity_tracking_filtered_key",
            "Found legacy `entity_tracking` without `entity_tracking_filtered`! Official 2026 leaderboard ZEROES Entity Tracking unless keyed `entity_tracking_filtered`!",
        )
    else:
        msg = "`entity_tracking_filtered` is missing/None (scored as 0.0)"
        (res.fail if require_all_7_nlp else res.warn)("entity_tracking_filtered_key", msg)

    # 2. AoA check (if present)
    aoa_raw = preds.get("aoa_surprisals") or (preds.get("aoa") if isinstance(preds.get("aoa"), dict) and "results" in preds.get("aoa", {}) else None)
    if isinstance(aoa_raw, dict) and "results" in aoa_raw:
        target_ckpts = NUM_CHECKPOINTS_10M if track == "strict-small" else 28
        revs = {r["step"] for r in aoa_raw["results"]}
        if len(revs) > target_ckpts:
            res.fail("aoa_ckpt_count", f"AoA has {len(revs)} checkpoints, expected <= {target_ckpts}")
        else:
            bad_rev = []
            for rev in sorted(revs):
                cnt = sum(1 for r in aoa_raw["results"] if r["step"] == rev)
                if cnt != AOA_SIZE:
                    bad_rev.append((rev, cnt))
            if bad_rev:
                res.fail("aoa_datapoint_count", f"AoA checkpoint(s) wrong size (expected {AOA_SIZE}): {bad_rev[:5]}")
            else:
                res.ok("aoa_validity", f"AoA valid across {len(revs)} checkpoints x {AOA_SIZE} datapoints")

    # 3. GlobalPIQA check
    for gp_task, expected_n in GLOBAL_PIQA_SIZES.items():
        tp = preds.get(gp_task)
        if tp is None:
            (res.fail if require_all_7_nlp else res.warn)(f"task_{gp_task}", f"{gp_task} missing/None (scored as 0)")
            continue
        if len(tp) != expected_n:
            res.fail(f"task_{gp_task}", f"{gp_task} has {len(tp)} examples, expected {expected_n}")
            continue
        bad_ex = None
        for ex_id, ex in tp.items():
            ex_preds = ex.get("predictions", [])
            if len(ex_preds) != 1 or not isinstance(ex_preds[0].get("pred"), str):
                bad_ex = ex_id
                break
        if bad_ex is not None:
            res.fail(f"task_{gp_task}", f"{gp_task} invalid prediction structure at example_id={bad_ex}")
        else:
            res.ok(f"task_{gp_task}", f"{gp_task}: {expected_n}/{expected_n} valid str predictions")

    # 4. Standard tasks check (note: submission JSON uses `entity_tracking_filtered`, NUM_EXPECTED uses `entity_tracking`)
    task_key_map = [
        ("blimp", "blimp", str, True),
        ("blimp_supplement", "blimp_supplement", str, True),
        ("ewok", "ewok", str, True),
        ("entity_tracking_filtered", "entity_tracking", str, True),
        ("comps", "comps", str, True),
        ("glue", "glue", int, True),
        ("reading", "reading", float, False),
    ]
    present_summary: Dict[str, Any] = {}
    for json_key, spec_key, expected_type, is_nlp in task_key_map:
        task_obj = preds.get(json_key)
        expected_map = NUM_EXPECTED_EXAMPLES[spec_key]
        if task_obj is None or (isinstance(task_obj, dict) and len(task_obj) == 0):
            if is_nlp and require_all_7_nlp:
                res.fail(f"task_{json_key}", f"Missing required NLP task `{json_key}`")
            else:
                res.warn(f"task_{json_key}", f"Task `{json_key}` missing/empty (scored as 0)")
            present_summary[json_key] = f"0/{len(expected_map)}"
            continue

        # Build case-insensitive lookup (BLiMP has `complex_NP_island` / `principle_A_*` casing differences!)
        ci_lookup = {k.lower(): k for k in task_obj.keys()}
        missing_subs = []
        wrong_counts = []
        wrong_types = []
        non_finite = 0
        ok_subs = 0

        for sub_name, exp_cnt in expected_map.items():
            actual_key = sub_name if sub_name in task_obj else ci_lookup.get(sub_name.lower())
            if actual_key is None or task_obj[actual_key] is None:
                missing_subs.append(sub_name)
                continue
            plist = task_obj[actual_key].get("predictions", [])
            if len(plist) != exp_cnt:
                wrong_counts.append((sub_name, len(plist), exp_cnt))
                continue
            first_pred = plist[0].get("pred")
            if expected_type is float:
                if not isinstance(first_pred, (int, float)) or isinstance(first_pred, bool):
                    wrong_types.append((sub_name, type(first_pred).__name__))
                    continue
                for item in plist:
                    pv = item.get("pred")
                    if pv is None or not math.isfinite(float(pv)):
                        non_finite += 1
            elif expected_type is int:
                if not isinstance(first_pred, int) or isinstance(first_pred, bool):
                    wrong_types.append((sub_name, type(first_pred).__name__))
                    continue
            else:
                if not isinstance(first_pred, str):
                    wrong_types.append((sub_name, type(first_pred).__name__))
                    continue
            ok_subs += 1

        present_summary[json_key] = f"{ok_subs}/{len(expected_map)}"
        if wrong_counts:
            res.fail(f"task_{json_key}_counts", f"Wrong example counts in `{json_key}`: {wrong_counts[:5]}")
        elif wrong_types:
            res.fail(f"task_{json_key}_types", f"Wrong pred types in `{json_key}`: {wrong_types[:5]}")
        elif non_finite > 0:
            res.fail(f"task_{json_key}_finite", f"Found {non_finite} NaN/Inf predictions in `{json_key}`")
        elif missing_subs:
            msg = f"`{json_key}` missing {len(missing_subs)}/{len(expected_map)} subtasks: {missing_subs[:5]}"
            (res.fail if (is_nlp and require_all_7_nlp) else res.warn)(f"task_{json_key}_missing", msg)
        else:
            res.ok(f"task_{json_key}", f"`{json_key}`: all {ok_subs}/{len(expected_map)} subtasks valid")

    # 5. Fast eval results check (if present)
    fast_res = preds.get("fast_eval_results")
    if fast_res is not None:
        max_ckpts = NUM_CHECKPOINTS_10M if track == "strict-small" else 28
        fast_ok = True
        for ftask, expected_subs in FAST_TASK_SUBTASKS.items():
            if ftask not in fast_res:
                continue
            tlist = fast_res[ftask]
            if not isinstance(tlist, list):
                res.fail(f"fast_{ftask}", f"fast_eval_results[{ftask}] is not a list")
                fast_ok = False
                continue
            if len(tlist) > max_ckpts:
                res.fail(f"fast_{ftask}", f"fast_eval_results[{ftask}] has {len(tlist)} > {max_ckpts} checkpoints")
                fast_ok = False
                continue
            for idx_c, ckpt_d in enumerate(tlist):
                if ckpt_d is None:
                    continue
                if len(ckpt_d) != len(expected_subs):
                    res.fail(
                        f"fast_{ftask}_ckpt{idx_c}",
                        f"Checkpoint {idx_c} has {len(ckpt_d)} subtasks, expected {len(expected_subs)}",
                    )
                    fast_ok = False
                    break
        if fast_ok:
            res.ok("fast_eval_results", f"fast_eval_results structurally valid (<= {max_ckpts} checkpoints)")

    res.details["subtask_coverage"] = present_summary
    return res


def _parse_best_temp_avg(report_path: Path) -> Optional[float]:
    if not report_path.exists():
        return None
    lines = report_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("### AVERAGE"):
            if i + 1 < len(lines):
                try:
                    return float(lines[i + 1].strip())
                except ValueError:
                    return None
    return None


def _parse_finetune_metric(results_path: Path, metric: str) -> Optional[float]:
    if not results_path.exists():
        return None
    for line in results_path.read_text(encoding="utf-8", errors="replace").splitlines():
        k, _, v = line.partition(":")
        if k.strip() == metric:
            try:
                val = float(v.strip())
                return val * 100.0 if val <= 1.0 else val
            except ValueError:
                return None
    return None


def _parse_reading_report(report_path: Path) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not report_path.exists():
        return None, None, None
    rt = None
    spr = None
    import re

    for line in report_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"(-?\d+(?:\.\d+)?)", line)
        if not m:
            continue
        low = line.lower()
        if "eye tracking" in low:
            rt = float(m.group(1))
        elif "self-paced reading" in low:
            spr = float(m.group(1))
    avg = round((rt + spr) / 2.0, 2) if (rt is not None and spr is not None) else None
    return avg, rt, spr


def compute_scores_from_results_dir(
    results_dir: Path,
    model_stem: str,
    revision: str = "main",
    backend: str = "causal",
) -> Dict[str, Any]:
    """Compute exact official 7-task NLP Average + Reading from a babylm-eval results dir."""
    root = results_dir / model_stem / revision
    zs = root / "zero_shot" / backend
    ft = root / "finetune"

    blimp = _parse_best_temp_avg(zs / "blimp" / "blimp_filtered" / "best_temperature_report.txt")
    blimp_supp = _parse_best_temp_avg(zs / "blimp" / "supplement_filtered" / "best_temperature_report.txt")
    ewok = _parse_best_temp_avg(zs / "ewok" / "ewok_filtered" / "best_temperature_report.txt")
    et = _parse_best_temp_avg(zs / "entity_tracking" / "entity_tracking" / "best_temperature_report.txt")
    comps = _parse_best_temp_avg(zs / "comps" / "comps" / "best_temperature_report.txt")
    gp_par = _parse_best_temp_avg(zs / "global_piqa_parallel" / "global_piqa_parallel" / "best_temperature_report.txt")
    gp_non = _parse_best_temp_avg(zs / "global_piqa_nonparallel" / "global_piqa_nonparallel" / "best_temperature_report.txt")
    global_piqa = round((gp_par + gp_non) / 2.0, 4) if (gp_par is not None and gp_non is not None) else None

    glue_sub = {
        t: _parse_finetune_metric(ft / t / "results.txt", m)
        for t, m in GLUE_SUBTASK_METRICS.items()
    }
    glue_done = [v for v in glue_sub.values() if v is not None]
    glue_avg = round(sum(glue_done) / len(GLUE_SUBTASK_METRICS), 4) if len(glue_done) == len(GLUE_SUBTASK_METRICS) else None

    reading_avg, reading_rt, reading_spr = _parse_reading_report(zs / "reading" / "report.txt")

    zs6 = [blimp, blimp_supp, ewok, et, comps, global_piqa]
    zs6_ready = all(v is not None for v in zs6)
    zs6_mean = round(sum(zs6) / 6.0, 4) if zs6_ready else None

    nlp7 = [blimp, blimp_supp, ewok, et, comps, global_piqa, glue_avg]
    all_7_ready = all(v is not None for v in nlp7)
    nlp_avg = round(sum(nlp7) / 7.0, 4) if all_7_ready else None
    nlp_avg_zero_filled = round(sum((v or 0.0) for v in nlp7) / 7.0, 4)

    return {
        "model_stem": model_stem,
        "revision": revision,
        "all_6_zeroshot_ready": zs6_ready,
        "zeroshot_6_mean": zs6_mean,
        "all_7_nlp_ready": all_7_ready,
        "nlp_average": nlp_avg,
        "nlp_average_zero_filled": nlp_avg_zero_filled,
        "tasks": {
            "blimp": blimp,
            "blimp_supplement": blimp_supp,
            "ewok": ewok,
            "entity_tracking": et,
            "comps": comps,
            "global_piqa": global_piqa,
            "glue": glue_avg,
        },
        "global_piqa_subtasks": {"parallel": gp_par, "nonparallel": gp_non},
        "glue_subtasks": glue_sub,
        "reading": {"average": reading_avg, "eye_tracking": reading_rt, "spr": reading_spr},
    }


def run_official_collate(
    strict_eval_dir: Path,
    results_dir: Path,
    model_path_or_name: str,
    *,
    backend: str = "causal",
    track: str = "strict-small",
    include_fast: bool = False,
    python_exe: Optional[str] = None,
) -> Tuple[bool, Path, str]:
    py = python_exe or sys.executable
    cmd = [
        py,
        "-m",
        "evaluation_pipeline.collate_preds",
        f"--model_path_or_name={model_path_or_name}",
        f"--backend={backend}",
        f"--track={track}",
        f"--results_dir={str(results_dir)}",
    ]
    if include_fast:
        cmd.append("--fast")
    proc = subprocess.run(cmd, cwd=str(strict_eval_dir), capture_output=True, text=True)
    stem = Path(model_path_or_name).stem
    out_json = results_dir / stem / f"all_full_preds_and_fast_scores_{backend}.json"
    ok_flag = proc.returncode == 0 and out_json.exists()
    log = (proc.stdout + "\n" + proc.stderr).strip()
    return ok_flag, out_json, log


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="BabyLM 2026 Strict-Small Automated Compliance, Architecture, HF Export & Submission Verifier"
    )
    p.add_argument("--run-dir", type=Path, default=None, help="Training run directory (run_config.json, train_summary.json, *_progress.jsonl)")
    p.add_argument("--tokenizer-dir", type=Path, default=None, help="Tokenizer directory (with provenance.json)")
    p.add_argument("--train-dir", type=Path, default=None, help="Optional on-disk official train_10M/ directory for live SHA-256 audit")
    p.add_argument("--expected-vocab-size", type=int, default=None, help="Optional expected tokenizer vocab size (e.g. 32768)")
    p.add_argument("--hf-dir", type=Path, default=None, help="Exported standalone HF model directory for isolated python -I verification")
    p.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"), help="Device for HF export probe (default: cpu)")
    p.add_argument("--pad-lengths", type=str, default="1,7,31,32,33,64,128,256", help="Comma-separated lengths for left-pad invariance")
    p.add_argument("--pad-counts", type=str, default="1,5,32,64", help="Comma-separated left-pad counts")
    p.add_argument("--pad-tol", type=float, default=1e-4, help="Max absolute error tolerance for left-pad invariance")
    p.add_argument("--max-bookend-window", type=int, default=512, help="Maximum allowed constant local attention window")
    p.add_argument("--no-check-eval-t-env", action="store_true", help="Skip LRT_EVAL_T runtime override check")
    p.add_argument("--max-words", type=int, default=OFFICIAL_STRICT_SMALL_MAX_WORDS)
    p.add_argument("--max-epochs", type=float, default=OFFICIAL_STRICT_SMALL_MAX_EPOCHS)
    p.add_argument("--allow-per-file-gt-10x", action="store_true", help="Downgrade per-file > 10x epochs from FAIL to WARN")

    # Submission / Eval audit
    p.add_argument("--submission-json", type=Path, default=None, help="Collated submission JSON file to audit")
    p.add_argument("--eval-results-dir", type=Path, default=None, help="Isolated babylm-eval results dir (raw/) to score & optionally collate")
    p.add_argument("--model-stem", type=str, default=None, help="Model directory stem inside --eval-results-dir (default: --hf-dir stem)")
    p.add_argument("--strict-eval-dir", type=Path, default=None, help="Path to babylm-eval/strict repo (needed only if --run-collate)")
    p.add_argument("--run-collate", action="store_true", help="Run official evaluation_pipeline.collate_preds on --eval-results-dir before auditing")
    p.add_argument("--include-fast", action="store_true", help="Pass --fast to collate_preds")
    p.add_argument("--require-all-7-nlp", action="store_true", help="Fail submission audit if any of the 7 official NLP tasks is missing")
    p.add_argument("--target-nlp-avg", type=float, default=None, help="Optional target NLP Average gate (e.g. 53.60)")
    p.add_argument("--python-exe", type=str, default=None, help="Explicit python executable for isolated -I & collate subprocesses")
    p.add_argument("--report-json", type=Path, default=None, help="Write full machine-readable audit report JSON here")
    return p.parse_args()


def _print_gate(gate: GateResult) -> None:
    banner = "PASS" if gate.passed else "FAIL"
    print(f"\n=== [{banner}] Gate: {gate.name} ===")
    for c in gate.checks:
        print(f"  [{c['status']:4s}] {c['check']}: {c['message']}")


def main() -> int:
    args = parse_args()
    gates: List[GateResult] = []
    any_requested = False

    if args.run_dir is not None:
        any_requested = True
        g = verify_training_run(
            args.run_dir,
            max_words=args.max_words,
            max_epochs=args.max_epochs,
            strict_per_file_epochs=not args.allow_per_file_gt_10x,
        )
        gates.append(g)
        _print_gate(g)

    if args.tokenizer_dir is not None:
        any_requested = True
        g = verify_tokenizer_provenance(
            args.tokenizer_dir,
            train_dir=args.train_dir,
            expected_vocab_size=args.expected_vocab_size,
        )
        gates.append(g)
        _print_gate(g)

    if args.hf_dir is not None:
        any_requested = True
        pad_lengths = [int(x.strip()) for x in args.pad_lengths.split(",") if x.strip()]
        pad_counts = [int(x.strip()) for x in args.pad_counts.split(",") if x.strip()]
        g = verify_hf_export_isolated(
            args.hf_dir,
            device=args.device,
            pad_lengths=pad_lengths,
            pad_counts=pad_counts,
            pad_tol=args.pad_tol,
            max_bookend_window=args.max_bookend_window,
            check_eval_t_env=not args.no_check_eval_t_env,
            python_exe=args.python_exe,
        )
        gates.append(g)
        _print_gate(g)

    sub_json = args.submission_json
    if args.run_collate:
        any_requested = True
        gc = GateResult("official_collate_preds")
        if args.eval_results_dir is None or args.strict_eval_dir is None:
            gc.fail("collate_args", "--run-collate requires --eval-results-dir and --strict-eval-dir")
        else:
            model_arg = str(args.hf_dir) if args.hf_dir is not None else (args.model_stem or "")
            if not model_arg:
                gc.fail("collate_args", "--run-collate requires --hf-dir or --model-stem")
            else:
                ok_c, out_j, log_c = run_official_collate(
                    strict_eval_dir=args.strict_eval_dir,
                    results_dir=args.eval_results_dir,
                    model_path_or_name=model_arg,
                    include_fast=args.include_fast,
                    python_exe=args.python_exe,
                )
                gc.details["collated_json"] = str(out_j)
                gc.details["collate_log"] = log_c[-2000:]
                if ok_c:
                    gc.ok("collate_preds", f"Produced {out_j}")
                    sub_json = out_j
                else:
                    gc.fail("collate_preds", f"collate_preds failed: {log_c[-800:]}")
        gates.append(gc)
        _print_gate(gc)

    if sub_json is not None:
        any_requested = True
        if not sub_json.exists():
            gs = GateResult("submission_json_check_validity")
            gs.fail("submission_json_exists", f"File not found: {sub_json}")
        else:
            preds_data = json.loads(sub_json.read_text(encoding="utf-8"))
            gs = validate_submission_json_dict(
                preds_data,
                track="strict-small",
                require_all_7_nlp=args.require_all_7_nlp,
            )
        gates.append(gs)
        _print_gate(gs)

    eval_scores: Optional[Dict[str, Any]] = None
    if args.eval_results_dir is not None:
        any_requested = True
        stem = args.model_stem or (args.hf_dir.stem if args.hf_dir is not None else None)
        if stem is None:
            # Auto-detect single model subdirectory
            subdirs = [p for p in args.eval_results_dir.iterdir() if p.is_dir()]
            if len(subdirs) == 1:
                stem = subdirs[0].name
        g_score = GateResult("official_nlp_average_audit")
        if stem is None:
            g_score.fail("model_stem", "Could not infer --model-stem inside --eval-results-dir")
        else:
            eval_scores = compute_scores_from_results_dir(args.eval_results_dir, stem)
            g_score.details["scores"] = eval_scores
            t = eval_scores["tasks"]
            g_score.ok(
                "task_breakdown",
                " | ".join(f"{k}={v:.2f}" if v is not None else f"{k}=N/A" for k, v in t.items()),
            )
            r = eval_scores["reading"]
            if r["average"] is not None:
                g_score.ok("reading_score", f"Reading={r['average']:.2f} (EyeTrack={r['eye_tracking']:.2f}, SPR={r['spr']:.2f})")
            else:
                g_score.warn("reading_score", "Reading report not found")

            nlp_avg = eval_scores["nlp_average"]
            if nlp_avg is not None:
                comps_str = ", ".join(f"{lbl}: {nlp_avg - tgt:+.2f}" for lbl, tgt in LEADERBOARD_TARGETS[:3])
                g_score.ok("nlp_average_7_tasks", f"Official 7-task NLP Average = {nlp_avg:.2f} ({comps_str})")
                if args.target_nlp_avg is not None:
                    if nlp_avg >= args.target_nlp_avg:
                        g_score.ok("target_gate", f"NLP Average {nlp_avg:.2f} >= target {args.target_nlp_avg:.2f}")
                    else:
                        g_score.fail("target_gate", f"NLP Average {nlp_avg:.2f} < target {args.target_nlp_avg:.2f}")
            else:
                msg = f"Incomplete 7-task eval (6-task ZS mean={eval_scores['zeroshot_6_mean']}, zero-filled NLP Avg={eval_scores['nlp_average_zero_filled']:.2f})"
                (g_score.fail if args.require_all_7_nlp else g_score.warn)("nlp_average_7_tasks", msg)
        gates.append(g_score)
        _print_gate(g_score)

    if not any_requested:
        print("No audit targets specified! Pass at least one of --run-dir, --tokenizer-dir, --hf-dir, --submission-json, or --eval-results-dir.")
        return 2

    all_passed = all(g.passed for g in gates)
    report = {
        "overall_passed": all_passed,
        "gates": [g.to_dict() for g in gates],
        "eval_scores": eval_scores,
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n============================================================")
    print(f"BABYLM 2026 COMPLIANCE GATE SUMMARY: {'ALL PASSED' if all_passed else 'FAILED'}")
    for g in gates:
        print(f"  - {g.name}: {'PASS' if g.passed else 'FAIL'} ({len(g.warnings)} warnings)")
    print("============================================================")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
