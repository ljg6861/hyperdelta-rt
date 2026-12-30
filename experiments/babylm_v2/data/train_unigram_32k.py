#!/usr/bin/env python3
"""Train a strictly BabyLM 2026 Strict-Small compliant 32,768 Unigram tokenizer (CPU-only).

Compliance guarantees:
- Trains EXCLUSIVELY on the 6 official files inside `--train-dir` (`train_10M/`).
- ZERO external corpora, ZERO pretrained vocabularies, ZERO dev/test leakage.
- Saves a cryptographic `provenance.json` with SHA-256 hashes of every input file,
  this script, and every output artifact, asserting exact train word count == 10,000,000
  (unless `--allow-non-10m` is explicitly passed for tiny CPU unit tests).

Architecture:
- SentencePiece Unigram EM (`vocab_size=32768`, `byte_fallback=True`, `split_digits=False`,
  `split_by_whitespace=True`, `split_by_unicode_script=True`, `split_by_number=False`,
  `allow_whitespace_only_pieces=False`, `normalization_rule_name="identity"`,
  `remove_extra_whitespaces=False`, `character_coverage=0.9999`).
  Note: `split_digits=False` allows clean single tokens `▁0`..`▁9` (cutting Entity Tracking
  `Box 0`..`Box 6` overhead by 33% and improving `train_10M` & `dev` compression vs 16K BPE)
  while `split_by_unicode_script=True` guarantees 0 punctuation-glued word tokens.
- Losslessly wrapped into a fast Rust HuggingFace `tokenizers.Tokenizer` (`models.Unigram` with
  native `byte_fallback=True`) for full speed, exact `offset_mapping`, and 0.000% UNK rate on
  arbitrary UTF-8.
- Exact bijective whitespace prefixing (`Prepend("▁") + Replace(" ", "▁")`, `Split("▁", merged_with_next)`,
  decoder `Replace("▁", " ") + ByteFallback() + Fuse() + Strip(left=1)`) so:
  * Standalone words in `reading/evaluation_functions.py` (`tokenizer("the", add_special_tokens=False)`)
    resolve to `["▁the"]` matching post-context next-token predictions.
  * Round-trip `decode(encode(text, add_special_tokens=False)) == text` holds bit-for-bit on
    spaces, leading/double spaces, tabs, newlines, punctuation, contractions, capitalization, and Unicode.
- `TemplateProcessing(single="<|bos|>:0 $A:0", pair="<|bos|>:0 $A:0 <|eos|>:0 $B:0")` so:
  * First-word logprobs are scored in BLiMP (12.25% word-0 diffs) & BLiMP-Supplement (58.30% word-0 diffs).
  * `(Super)GLUE` sentence pairs receive a clean `<|eos|>` separator while left-padding keeps the
    final real token of `$B` at the last position (`--take_final`).
  * `AoA_word` (`use_bos_only=True` and `False`) works without doubled BOS.
- Writes `"tokenizer_class": "PreTrainedTokenizerFast"` for cross-version transformers 4.x / 5.x safety.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import sentencepiece as spm  # type: ignore[import-not-found]
except ImportError:
    spm = None  # type: ignore[assignment]
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
import tokenizers
import transformers
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerFast

OFFICIAL_TRAIN_FILES: Tuple[str, ...] = (
    "bnc_spoken.train.txt",
    "childes.train.txt",
    "gutenberg.train.txt",
    "open_subtitles.train.txt",
    "simple_wiki.train.txt",
    "switchboard.train.txt",
)

SPECIAL_TOKENS: Dict[str, Tuple[int, str]] = {
    "bos_token": (0, "<|bos|>"),
    "eos_token": (1, "<|eos|>"),
    "pad_token": (2, "<|pad|>"),
    "unk_token": (3, "<|unk|>"),
}

SAMPLE_DIAGNOSTIC_SENTENCES: Dict[str, str] = {
    "blimp_anaphor": "Katherine can't help herself.",
    "blimp_supp_inversion": "Is every woman still fantasizing about the goal she has been dreaming of since childhood?",
    "entity_tracking": (
        "Box 0 contains the blue card and the small tissue and the red rose, "
        "Box 1 contains nothing. Box 0 contains the blue card and the small tissue and the red rose."
    ),
    "reading_context": "Finally Maria sat down with a",
    "reading_word_single": "photograph",
    "reading_word_punct": "watching,",
    "gutenberg_dialogue": "\"Well, I’ll just get things straightened up,\" said ’Possum—don’t!",
    "childes_turn": "*CHI:\tmore tapioca.",
    "unicode_edge": "Two  spaces   and\ta tab + café ♪ 🐉 2026!",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_corpus_files(directory: Path) -> List[Path]:
    """Collect corpus text files strictly inside `directory` (excluding README/hidden/cache)."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {directory}")
    allowed_exts = {".txt", ".train", ".dev", ".test"}
    ignored_names = {"readme.md", "license", ".gitattributes", ".ds_store"}
    files: List[Path] = []
    for p in sorted(directory.iterdir()):
        if not p.is_file():
            continue
        if p.name.startswith(".") or p.name.lower() in ignored_names:
            continue
        if p.suffix.lower() in allowed_exts or ".train" in p.name or ".dev" in p.name:
            files.append(p)
    if not files:
        raise FileNotFoundError(f"No corpus files found in {directory}")
    return files


def audit_raw_files(files: Sequence[Path], base_dir: Path) -> Tuple[List[Dict[str, Any]], int, int, int]:
    """Compute exact SHA-256, bytes, lines, and whitespace-separated word count per file."""
    stats: List[Dict[str, Any]] = []
    total_words = 0
    total_lines = 0
    total_bytes = 0
    for fp in files:
        raw_bytes = fp.stat().st_size
        sha = sha256_file(fp)
        words = 0
        lines = 0
        nonempty_lines = 0
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                lines += 1
                s = line.strip()
                if s:
                    nonempty_lines += 1
                    words += len(s.split())
        total_words += words
        total_lines += lines
        total_bytes += raw_bytes
        stats.append(
            {
                "file": str(fp.relative_to(base_dir)).replace("\\", "/"),
                "words": int(words),
                "lines": int(lines),
                "nonempty_lines": int(nonempty_lines),
                "bytes": int(raw_bytes),
                "sha256": sha,
            }
        )
    return stats, total_words, total_lines, total_bytes


def build_hf_unigram_from_spm(
    sp_model_path: Path,
    *,
    model_max_length: int = 2048,
    add_bos_token: bool = True,
) -> Tuple[Tokenizer, PreTrainedTokenizerFast]:
    """Convert a trained SentencePiece Unigram `.model` losslessly into a fast HF Rust tokenizer."""
    if spm is None:
        raise ImportError("sentencepiece is required to load spm.model; install sentencepiece in your environment.")
    sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
    vocab: List[Tuple[str, float]] = [
        (sp.id_to_piece(i), float(sp.get_score(i))) for i in range(sp.get_piece_size())
    ]

    bos_id, bos_tok = SPECIAL_TOKENS["bos_token"]
    eos_id, eos_tok = SPECIAL_TOKENS["eos_token"]
    pad_id, pad_tok = SPECIAL_TOKENS["pad_token"]
    unk_id, unk_tok = SPECIAL_TOKENS["unk_token"]

    assert vocab[bos_id][0] == bos_tok, f"Expected bos at {bos_id}, got {vocab[bos_id]}"
    assert vocab[eos_id][0] == eos_tok, f"Expected eos at {eos_id}, got {vocab[eos_id]}"
    assert vocab[pad_id][0] == pad_tok, f"Expected pad at {pad_id}, got {vocab[pad_id]}"
    assert vocab[unk_id][0] == unk_tok, f"Expected unk at {unk_id}, got {vocab[unk_id]}"

    tok = Tokenizer(models.Unigram(vocab, unk_id=unk_id, byte_fallback=True))
    tok.normalizer = normalizers.Sequence(
        [
            normalizers.Prepend("▁"),
            normalizers.Replace(" ", "▁"),
        ]
    )
    tok.pre_tokenizer = pre_tokenizers.Split(pattern="▁", behavior="merged_with_next")
    tok.decoder = decoders.Sequence(
        [
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(content=" ", left=1, right=0),
        ]
    )
    if add_bos_token:
        tok.post_processor = processors.TemplateProcessing(
            single=f"{bos_tok}:0 $A:0",
            pair=f"{bos_tok}:0 $A:0 {eos_tok}:0 $B:0",
            special_tokens=[(bos_tok, bos_id), (eos_tok, eos_id)],
        )
    else:
        tok.post_processor = processors.TemplateProcessing(
            single="$A:0",
            pair=f"$A:0 {eos_tok}:0 $B:0",
            special_tokens=[(eos_tok, eos_id)],
        )

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=bos_tok,
        eos_token=eos_tok,
        pad_token=pad_tok,
        unk_token=unk_tok,
        padding_side="left",
        model_max_length=int(model_max_length),
    )
    return tok, hf_tok


def train_unigram_tokenizer(
    train_files: Sequence[Path],
    out_dir: Path,
    *,
    vocab_size: int = 32768,
    character_coverage: float = 0.9999,
    num_threads: int = 4,
    model_max_length: int = 2048,
    add_bos_token: bool = True,
    seed_sentencepiece_size: int = 1_000_000,
    max_sentence_length: int = 16384,
    max_sentencepiece_length: int = 16,
    shrinking_factor: float = 0.75,
    num_sub_iterations: int = 2,
    hard_vocab_limit: bool = True,
) -> Dict[str, Any]:
    """Train SentencePiece Unigram strictly on `train_files` and save HF Fast + SP artifacts."""
    if spm is None:
        raise ImportError("sentencepiece is required for training; install sentencepiece in your environment.")
    out_dir.mkdir(parents=True, exist_ok=True)
    sp_prefix = out_dir / "spm"
    t0 = time.perf_counter()

    bos_id, bos_tok = SPECIAL_TOKENS["bos_token"]
    eos_id, eos_tok = SPECIAL_TOKENS["eos_token"]
    pad_id, pad_tok = SPECIAL_TOKENS["pad_token"]
    unk_id, unk_tok = SPECIAL_TOKENS["unk_token"]

    spm.SentencePieceTrainer.train(
        input=",".join(str(p.resolve()) for p in train_files),
        model_prefix=str(sp_prefix),
        model_type="unigram",
        vocab_size=int(vocab_size),
        character_coverage=float(character_coverage),
        byte_fallback=True,
        split_digits=False,
        split_by_whitespace=True,
        split_by_unicode_script=True,
        split_by_number=False,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        allow_whitespace_only_pieces=False,
        add_dummy_prefix=True,
        shuffle_input_sentence=False,
        input_sentence_size=0,
        max_sentence_length=int(max_sentence_length),
        max_sentencepiece_length=int(max_sentencepiece_length),
        seed_sentencepiece_size=int(seed_sentencepiece_size),
        shrinking_factor=float(shrinking_factor),
        num_sub_iterations=int(num_sub_iterations),
        num_threads=int(num_threads),
        hard_vocab_limit=bool(hard_vocab_limit),
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        unk_id=unk_id,
        bos_piece=bos_tok,
        eos_piece=eos_tok,
        pad_piece=pad_tok,
        unk_piece=unk_tok,
        minloglevel=2,
    )
    train_sec = time.perf_counter() - t0

    sp_model_path = out_dir / "spm.model"
    tok, hf_tok = build_hf_unigram_from_spm(
        sp_model_path,
        model_max_length=model_max_length,
        add_bos_token=add_bos_token,
    )
    if hard_vocab_limit:
        assert len(hf_tok) == int(vocab_size), f"Expected vocab_size={vocab_size}, got {len(hf_tok)}"

    hf_tok.save_pretrained(str(out_dir))

    # Ensure cross-version transformers 4.x / 5.x compatibility in tokenizer_config.json
    cfg_path = out_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    cfg["add_bos_token"] = bool(add_bos_token)
    cfg["add_eos_token"] = False
    cfg["padding_side"] = "left"
    cfg["model_max_length"] = int(model_max_length)
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "train_sec": round(train_sec, 2),
        "actual_vocab_size": int(len(hf_tok)),
        "sp_model_path": str(sp_model_path),
        "tokenizer_json_path": str(out_dir / "tokenizer.json"),
        "tokenizer_config_path": str(cfg_path),
    }


def evaluate_tokenizer_on_files(
    hf_tok: Any,
    files: Sequence[Path],
    raw_stats: Sequence[Dict[str, Any]],
    *,
    batch_lines: int = 4096,
) -> Dict[str, Any]:
    """Compute exact content tokens/word, words/token, bytes/token, and UNK rate on corpus files."""
    unk_id = hf_tok.unk_token_id
    per_file: List[Dict[str, Any]] = []
    tot_words = 0
    tot_tokens = 0
    tot_bytes = 0
    tot_unks = 0
    tot_lines = 0

    for fp, st in zip(files, raw_stats):
        f_toks = 0
        f_unks = 0
        buf: List[str] = []

        def _flush(lines_batch: List[str]) -> None:
            nonlocal f_toks, f_unks
            enc = hf_tok(
                lines_batch,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            for ids in enc["input_ids"]:
                f_toks += len(ids)
                if unk_id is not None:
                    f_unks += ids.count(unk_id)

        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                s = raw_line.strip()
                if not s:
                    continue
                buf.append(s)
                if len(buf) >= batch_lines:
                    _flush(buf)
                    buf.clear()
        if buf:
            _flush(buf)
            buf.clear()

        fw = int(st["words"])
        fb = int(st["bytes"])
        fl = int(st["nonempty_lines"])
        tot_words += fw
        tot_tokens += f_toks
        tot_bytes += fb
        tot_unks += f_unks
        tot_lines += fl
        per_file.append(
            {
                "file": st["file"],
                "words": fw,
                "nonempty_lines": fl,
                "bytes": fb,
                "sha256": st["sha256"],
                "tokens": int(f_toks),
                "unk_count": int(f_unks),
                "unk_rate": round(f_unks / max(1, f_toks), 8),
                "tokens_per_word": round(f_toks / max(1, fw), 5),
                "words_per_token": round(fw / max(1, f_toks), 5),
                "bytes_per_token": round(fb / max(1, f_toks), 4),
            }
        )

    return {
        "total_words": int(tot_words),
        "total_nonempty_lines": int(tot_lines),
        "total_bytes": int(tot_bytes),
        "total_tokens": int(tot_tokens),
        "unk_count": int(tot_unks),
        "unk_rate": round(tot_unks / max(1, tot_tokens), 8),
        "tokens_per_word": round(tot_tokens / max(1, tot_words), 5),
        "words_per_token": round(tot_words / max(1, tot_tokens), 5),
        "bytes_per_token": round(tot_bytes / max(1, tot_tokens), 4),
        "files": per_file,
    }


def verify_tokenizer_invariants(out_dir: Path, *, expect_bos: bool = True) -> Dict[str, Any]:
    """Run thorough reload, round-trip, left-padding, offset_mapping, AoA, and Reading checks."""
    tok_auto = AutoTokenizer.from_pretrained(str(out_dir))
    tok_proc = AutoProcessor.from_pretrained(str(out_dir))
    tok_fast = PreTrainedTokenizerFast.from_pretrained(str(out_dir))

    assert len(tok_auto) == len(tok_fast), "AutoTokenizer vs PreTrainedTokenizerFast vocab mismatch"
    assert tok_auto.bos_token_id == 0
    assert tok_auto.eos_token_id == 1
    assert tok_auto.pad_token_id == 2
    assert tok_auto.unk_token_id == 3
    assert tok_auto.padding_side == "left"

    # 1. Exact round-trip + zero UNK on edge cases
    roundtrip_cases = [
        "The cat sat on the mat, and then jumped over the moon!",
        "Arthur placed",
        "the",
        "watching,",
        "photograph",
        "Katherine can't help herself.",
        "\"Well, I’ll just get things straightened up,\" said ’Possum—don’t!",
        "  two  spaces  ",
        " leading and trailing ",
        "*CHI:\tmore tapioca.",
        "Line 1\nLine 2\nLine 3",
        "café ♪ 🐉 unseen_word_xyz_2026",
        "",
    ]
    for s in roundtrip_cases:
        ids = tok_auto.encode(s, add_special_tokens=False)
        assert tok_auto.unk_token_id not in ids, f"UNK found in {s!r}"
        dec = tok_auto.decode(ids, skip_special_tokens=False)
        assert dec == s, f"Roundtrip mismatch: {dec!r} != {s!r}"
        ids_sp = tok_auto.encode(s, add_special_tokens=True)
        if expect_bos:
            assert ids_sp[0] == tok_auto.bos_token_id, f"Missing auto-BOS for {s!r}"
            assert ids_sp[1:] == ids, f"Unexpected extra specials for {s!r}"
        dec_sp = tok_auto.decode(ids_sp, skip_special_tokens=True)
        assert dec_sp == s, f"Special-skipped roundtrip mismatch: {dec_sp!r} != {s!r}"

    # 2. Left-padding & sentence-pair separation ((Super)GLUE)
    batch = tok_auto(
        [("Premise sentence.", "Hypothesis sentence."), ("Short.", "OK.")],
        padding=True,
        return_tensors="pt",
    )
    assert int(batch["input_ids"][1, 0].item()) == tok_auto.pad_token_id, "Left padding failed!"
    row0 = batch["input_ids"][0].tolist()
    assert tok_auto.eos_token_id in row0, "Pair separator <|eos|> missing!"
    if expect_bos:
        assert row0[0] == tok_auto.bos_token_id, "Pair BOS missing!"
    assert row0[-1] != tok_auto.eos_token_id, "Trailing EOS would interfere with --take_final!"
    eos_pos = row0.index(tok_auto.eos_token_id)
    next_after_eos = tok_auto.convert_ids_to_tokens([row0[eos_pos + 1]])[0]
    assert next_after_eos.startswith("▁"), (
        f"Second sentence in pair must start with ▁ (never glued to <|eos|>), got {next_after_eos!r}"
    )

    # 2b. Live newline (`\n` -> `<0x0A>` or `\n`) check for BLiMP-Supplement `qa_congruence_*` & `turn_taking`
    nl_ids = tok_auto.encode("\n", add_special_tokens=False)
    nl_toks = tok_auto.convert_ids_to_tokens(nl_ids)
    assert any(t in ("<0x0A>", "\n") for t in nl_toks), f"Expected live newline token (<0x0A> or \\n), got {nl_toks}"
    qa_sent = "What did you get?\nI got a chair."
    qa_ids = tok_auto.encode(qa_sent, add_special_tokens=False)
    qa_toks = tok_auto.convert_ids_to_tokens(qa_ids)
    assert any(t in ("<0x0A>", "\n") for t in qa_toks), f"Newline dropped in Q&A sentence: {qa_toks}"
    assert tok_auto.decode(qa_ids, skip_special_tokens=False) == qa_sent, "Q&A newline roundtrip failed!"

    # 3. Zero-shot phrase_mask offset_mapping alignment (BLiMP, Entity Tracking, COMPS, EWoK, GlobalPIQA)
    zs_cases = [
        ("blimp", "Is every woman still fantasizing?", "Is every woman still fantasizing?"),
        ("entity_tracking", "Box 0 contains the blue card.", "the blue card."),
        ("comps", "A robin is a bird.", "is a bird."),
        ("ewok", "Context one. Target sentence.", " Target sentence."),
        ("global_piqa", "How do you boil water? Put it on the stove.", " Put it on the stove."),
    ]
    zs_summary: Dict[str, Any] = {}
    for task_name, sent, comp in zs_cases:
        out = tok_auto(text=sent, return_offsets_mapping=True)
        tokens = out["input_ids"]
        offs = out["offset_mapping"]
        start_char = len(sent) - len(comp) + offs[0][0]
        p_idx = [i for i, (_, end) in enumerate(offs) if end > start_char]
        # Causal eval shifts targets by 1 (`phrase_mask[:, 1:]`)
        scored_idx = [i for i in p_idx if i >= 1]
        scored_ids = [tokens[i] for i in scored_idx]
        scored_toks = [tok_auto.convert_ids_to_tokens([tid])[0] for tid in scored_ids]
        decoded_scored = tok_auto.decode(scored_ids, skip_special_tokens=True).strip()
        if task_name == "blimp" and expect_bos:
            assert len(scored_toks) == len(tokens) - 1, "BLiMP first word was not scored!"
        assert decoded_scored == comp.strip(), (
            f"{task_name} completion misaligned: decoded={decoded_scored!r} != {comp.strip()!r} (toks={scored_toks})"
        )
        zs_summary[task_name] = {
            "all_tokens": tok_auto.convert_ids_to_tokens(tokens),
            "scored_tokens": scored_toks,
        }

    # 4. AoA_word bos_only & context checks
    aoa_inp = tok_auto.bos_token + "dog"
    aoa_out = tok_auto(text=aoa_inp, return_offsets_mapping=True, add_special_tokens=False)
    aoa_toks = tok_auto.convert_ids_to_tokens(aoa_out["input_ids"])
    assert aoa_toks[0] == tok_auto.bos_token and aoa_toks[1].startswith("▁"), f"AoA bos_only unexpected: {aoa_toks}"

    # 5. Reading single-word space-prefix check
    word_the = tok_auto.convert_ids_to_tokens(tok_auto("the", add_special_tokens=False)["input_ids"])
    assert word_the == ["▁the"], f"Reading space-prefix check failed: {word_the}"

    # Sample segmentations
    sample_segs = {
        k: tok_auto.convert_ids_to_tokens(tok_auto(v, add_special_tokens=False)["input_ids"])
        for k, v in SAMPLE_DIAGNOSTIC_SENTENCES.items()
    }

    return {
        "auto_tokenizer_class": type(tok_auto).__name__,
        "auto_processor_class": type(tok_proc).__name__,
        "fast_tokenizer_class": type(tok_fast).__name__,
        "roundtrip_passed": True,
        "left_padding_passed": True,
        "pair_separator_passed": True,
        "pair_b_metaspace_prefix_passed": True,
        "newline_live_token_passed": True,
        "zero_shot_offsets_passed": True,
        "aoa_bos_only_passed": True,
        "reading_space_prefix_passed": True,
        "zero_shot_examples": zs_summary,
        "sample_segmentations": sample_segs,
    }


def audit_reading_dataset(hf_tok: Any, reading_csv: Path) -> Optional[Dict[str, Any]]:
    """Read-only diagnostic of 1-token coverage on official BabyLM reading_data.csv (if present)."""
    if not reading_csv.is_file():
        return None
    import csv

    words: List[str] = []
    prev_words: List[str] = []
    with reading_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            w = row.get("word")
            if w:
                words.append(w)
            pw = row.get("prev_word")
            if pw:
                prev_words.append(pw)

    def _stats(wlist: List[str]) -> Dict[str, Any]:
        lens = [len(hf_tok(w, add_special_tokens=False)["input_ids"]) for w in wlist]
        tok0 = [hf_tok.convert_ids_to_tokens(hf_tok(w, add_special_tokens=False)["input_ids"][:1])[0] for w in wlist]
        spaced = sum(1 for t in tok0 if t.startswith("▁") or t.startswith("Ġ"))
        return {
            "count": len(wlist),
            "single_token_frac": round(sum(1 for l in lens if l == 1) / max(1, len(lens)), 4),
            "mean_tokens": round(sum(lens) / max(1, len(lens)), 4),
            "leading_space_token_frac": round(spaced / max(1, len(tok0)), 4),
        }

    return {
        "reading_csv": str(reading_csv),
        "word": _stats(words),
        "prev_word": _stats(prev_words),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train strictly compliant 32,768 Unigram tokenizer on BabyLM train_10M.")
    p.add_argument("--train-dir", type=Path, required=True, help="Official train_10M directory (ONLY source for training)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for unigram_32k tokenizer & provenance.json")
    p.add_argument("--dev-dir", type=Path, default=None, help="Optional BabyLM-dev directory (READ-ONLY post-hoc audit ONLY)")
    p.add_argument("--compare-tokenizer-dir", type=Path, default=None, help="Optional baseline tokenizer dir (e.g. tokenizer_16k) for comparison")
    p.add_argument("--reading-csv", type=Path, default=None, help="Optional reading_data.csv for read-only coverage diagnostic")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--character-coverage", type=float, default=0.9999)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--model-max-length", type=int, default=2048)
    p.add_argument("--no-auto-bos", action="store_true", help="Disable TemplateProcessing auto-BOS (not recommended)")
    p.add_argument("--allow-non-10m", action="store_true", help="Allow non-10M corpus (strictly for CPU unit tests)")
    p.add_argument("--hard-vocab-limit", action="store_true", default=True)
    p.add_argument("--no-hard-vocab-limit", dest="hard_vocab_limit", action="store_false")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.train_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    train_files = collect_corpus_files(train_dir)
    if not args.allow_non_10m:
        found_names = tuple(p.name for p in train_files)
        assert found_names == OFFICIAL_TRAIN_FILES, (
            f"Strict-Small train_10M mismatch!\n  Found:    {found_names}\n  Expected: {OFFICIAL_TRAIN_FILES}"
        )

    print(f"[1/4] Auditing train corpus ({len(train_files)} files) in {train_dir} ...", flush=True)
    train_raw_stats, train_total_words, train_total_lines, train_total_bytes = audit_raw_files(train_files, train_dir)
    if not args.allow_non_10m:
        assert train_total_words == 10_000_000, (
            f"Expected exact BabyLM Strict-Small word count 10,000,000, got {train_total_words:,}"
        )
    print(
        f"  Verified {len(train_files)} files | words={train_total_words:,} | "
        f"lines={train_total_lines:,} | bytes={train_total_bytes:,}",
        flush=True,
    )

    print(f"[2/4] Training SentencePiece Unigram (V={args.vocab_size}, threads={args.num_threads}, CPU-only) ...", flush=True)
    add_bos = not bool(args.no_auto_bos)
    train_info = train_unigram_tokenizer(
        train_files,
        out_dir,
        vocab_size=args.vocab_size,
        character_coverage=args.character_coverage,
        num_threads=args.num_threads,
        model_max_length=args.model_max_length,
        add_bos_token=add_bos,
        hard_vocab_limit=args.hard_vocab_limit,
    )
    print(
        f"  Trained in {train_info['train_sec']}s | vocab_size={train_info['actual_vocab_size']} -> {out_dir}",
        flush=True,
    )

    print("[3/4] Verifying reload, round-trip, left-padding, offsets, AoA, Reading invariants ...", flush=True)
    verif = verify_tokenizer_invariants(out_dir, expect_bos=add_bos)
    hf_tok = AutoTokenizer.from_pretrained(str(out_dir))
    train_eval = evaluate_tokenizer_on_files(hf_tok, train_files, train_raw_stats)
    assert train_eval["unk_count"] == 0, f"Unexpected UNKs on train: {train_eval['unk_count']}"

    dev_eval: Optional[Dict[str, Any]] = None
    dev_files: List[Path] = []
    dev_raw_stats: List[Dict[str, Any]] = []
    if args.dev_dir is not None:
        dev_dir = args.dev_dir.expanduser().resolve()
        dev_files = collect_corpus_files(dev_dir)
        dev_raw_stats, _, _, _ = audit_raw_files(dev_files, dev_dir)
        dev_eval = evaluate_tokenizer_on_files(hf_tok, dev_files, dev_raw_stats)
        assert dev_eval["unk_count"] == 0, f"Unexpected UNKs on dev: {dev_eval['unk_count']}"

    reading_audit = audit_reading_dataset(hf_tok, args.reading_csv.expanduser().resolve()) if args.reading_csv else None

    comparison: Optional[Dict[str, Any]] = None
    if args.compare_tokenizer_dir is not None:
        print("[4/4] Comparing against baseline tokenizer (read-only) ...", flush=True)
        base_dir = args.compare_tokenizer_dir.expanduser().resolve()
        base_tok = AutoTokenizer.from_pretrained(str(base_dir))
        base_train_eval = evaluate_tokenizer_on_files(base_tok, train_files, train_raw_stats)
        base_dev_eval = evaluate_tokenizer_on_files(base_tok, dev_files, dev_raw_stats) if dev_files else None
        base_reading = audit_reading_dataset(base_tok, args.reading_csv.expanduser().resolve()) if args.reading_csv else None
        base_segs = {
            k: base_tok.convert_ids_to_tokens(base_tok(v, add_special_tokens=False)["input_ids"])
            for k, v in SAMPLE_DIAGNOSTIC_SENTENCES.items()
        }
        comparison = {
            "baseline_tokenizer_dir": str(base_dir),
            "baseline_vocab_size": int(len(base_tok)),
            "unigram_vocab_size": int(len(hf_tok)),
            "train_10M": {
                "baseline_tokens": base_train_eval["total_tokens"],
                "unigram_tokens": train_eval["total_tokens"],
                "token_reduction_pct": round(
                    100.0 * (base_train_eval["total_tokens"] - train_eval["total_tokens"]) / max(1, base_train_eval["total_tokens"]),
                    3,
                ),
                "baseline_tokens_per_word": base_train_eval["tokens_per_word"],
                "unigram_tokens_per_word": train_eval["tokens_per_word"],
                "baseline_words_per_token": base_train_eval["words_per_token"],
                "unigram_words_per_token": train_eval["words_per_token"],
                "baseline_bytes_per_token": base_train_eval["bytes_per_token"],
                "unigram_bytes_per_token": train_eval["bytes_per_token"],
                "baseline_unk_count": base_train_eval["unk_count"],
                "unigram_unk_count": train_eval["unk_count"],
            },
            "dev": (
                {
                    "baseline_tokens": base_dev_eval["total_tokens"],
                    "unigram_tokens": dev_eval["total_tokens"],
                    "token_reduction_pct": round(
                        100.0 * (base_dev_eval["total_tokens"] - dev_eval["total_tokens"]) / max(1, base_dev_eval["total_tokens"]),
                        3,
                    ),
                    "baseline_tokens_per_word": base_dev_eval["tokens_per_word"],
                    "unigram_tokens_per_word": dev_eval["tokens_per_word"],
                    "baseline_words_per_token": base_dev_eval["words_per_token"],
                    "unigram_words_per_token": dev_eval["words_per_token"],
                    "baseline_bytes_per_token": base_dev_eval["bytes_per_token"],
                    "unigram_bytes_per_token": dev_eval["bytes_per_token"],
                    "baseline_unk_count": base_dev_eval["unk_count"],
                    "unigram_unk_count": dev_eval["unk_count"],
                }
                if (base_dev_eval is not None and dev_eval is not None)
                else None
            ),
            "reading_diagnostic": (
                {"baseline": base_reading, "unigram": reading_audit} if reading_audit is not None else None
            ),
            "sample_segmentations": {
                k: {"baseline": base_segs[k], "unigram": verif["sample_segmentations"][k]}
                for k in SAMPLE_DIAGNOSTIC_SENTENCES
            },
        }
        (out_dir / "comparison_report.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    script_path = Path(__file__).resolve()
    provenance = {
        "schema_version": "babylm_v2_tokenizer_provenance_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": platform.node(),
        "compliance": {
            "track": "BabyLM-2026-Strict-Small",
            "dataset_train": "BabyLM-community/BabyLM-2026-Strict-Small",
            "external_data_used": False,
            "dev_data_used_for_training": False,
            "train_total_words": int(train_total_words),
            "exact_10m_words": bool(train_total_words == 10_000_000),
            "num_train_files": len(train_files),
            "train_dir": str(train_dir),
        },
        "script": {
            "path": str(script_path),
            "sha256": sha256_file(script_path),
        },
        "environment": {
            "python": sys.version.split()[0],
            "sentencepiece": getattr(spm, "__version__", "unknown"),
            "tokenizers": getattr(tokenizers, "__version__", "unknown"),
            "transformers": getattr(transformers, "__version__", "unknown"),
        },
        "tokenizer_spec": {
            "algorithm": "sentencepiece_unigram_em",
            "vocab_size": int(train_info["actual_vocab_size"]),
            "byte_fallback": True,
            "split_digits": False,
            "split_by_whitespace": True,
            "split_by_unicode_script": True,
            "split_by_number": False,
            "allow_whitespace_only_pieces": False,
            "normalization_rule": "identity",
            "remove_extra_whitespaces": False,
            "character_coverage": float(args.character_coverage),
            "whitespace_prefix": "Prepend(▁) + Replace(' ', '▁') + Split(▁, merged_with_next)",
            "decoder": "Replace(▁, ' ') + ByteFallback + Fuse + Strip(left=1)",
            "add_bos_token": bool(add_bos),
            "add_eos_token": False,
            "pair_separator": "<|eos|>",
            "padding_side": "left",
            "model_max_length": int(args.model_max_length),
            "special_tokens": {
                "bos_token": "<|bos|>",
                "bos_token_id": 0,
                "eos_token": "<|eos|>",
                "eos_token_id": 1,
                "pad_token": "<|pad|>",
                "pad_token_id": 2,
                "unk_token": "<|unk|>",
                "unk_token_id": 3,
            },
            "train_sec": train_info["train_sec"],
        },
        "input_files": train_raw_stats,
        "train_files": train_raw_stats,
        "output_artifacts": {
            "tokenizer.json": {"sha256": sha256_file(out_dir / "tokenizer.json"), "bytes": (out_dir / "tokenizer.json").stat().st_size},
            "tokenizer_config.json": {"sha256": sha256_file(out_dir / "tokenizer_config.json"), "bytes": (out_dir / "tokenizer_config.json").stat().st_size},
            "spm.model": {"sha256": sha256_file(out_dir / "spm.model"), "bytes": (out_dir / "spm.model").stat().st_size},
            "spm.vocab": {"sha256": sha256_file(out_dir / "spm.vocab"), "bytes": (out_dir / "spm.vocab").stat().st_size},
        },
        "train_10M_metrics": train_eval,
        "dev_audit_metrics": dev_eval,
        "reading_audit": reading_audit,
        "verification": verif,
    }
    prov_path = out_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print("\n=== UNIGRAM 32K SUMMARY ===", flush=True)
    print(f"  Output dir:    {out_dir}", flush=True)
    print(f"  Vocab size:    {train_info['actual_vocab_size']} (bos=0, eos=1, pad=2, unk=3, auto_bos={add_bos})", flush=True)
    print(
        f"  train_10M:     {train_eval['total_tokens']:,} tok | {train_eval['tokens_per_word']:.5f} tok/w | "
        f"{train_eval['words_per_token']:.5f} w/tok | {train_eval['bytes_per_token']:.4f} B/tok | unk={train_eval['unk_count']}",
        flush=True,
    )
    if dev_eval is not None:
        print(
            f"  dev (audit):   {dev_eval['total_tokens']:,} tok | {dev_eval['tokens_per_word']:.5f} tok/w | "
            f"{dev_eval['words_per_token']:.5f} w/tok | {dev_eval['bytes_per_token']:.4f} B/tok | unk={dev_eval['unk_count']}",
            flush=True,
        )
    if reading_audit is not None:
        print(
            f"  reading audit: word 1-tok={reading_audit['word']['single_token_frac']:.4f} "
            f"(space-prefixed={reading_audit['word']['leading_space_token_frac']:.4f}) | "
            f"prev_word 1-tok={reading_audit['prev_word']['single_token_frac']:.4f}",
            flush=True,
        )
    if comparison is not None:
        tr_c = comparison["train_10M"]
        print(
            f"  vs 16K BPE:    train_10M {tr_c['baseline_tokens_per_word']:.4f} -> {tr_c['unigram_tokens_per_word']:.4f} tok/w "
            f"({tr_c['token_reduction_pct']:+.2f}% tokens)",
            flush=True,
        )
        if comparison["dev"] is not None:
            dv_c = comparison["dev"]
            print(
                f"  vs 16K BPE:    dev       {dv_c['baseline_tokens_per_word']:.4f} -> {dv_c['unigram_tokens_per_word']:.4f} tok/w "
                f"({dv_c['token_reduction_pct']:+.2f}% tokens)",
                flush=True,
            )
    print(f"  Provenance ->  {prov_path}", flush=True)


if __name__ == "__main__":
    main()
