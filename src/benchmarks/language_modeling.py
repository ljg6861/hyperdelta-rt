"""Benchmark 5: Real Autoregressive Next-Token Language Modeling (TinyStories / WikiText-2).

Protocol compliance (docs/EVAL_PROTOCOL.md Sec 2.1.5):
- Downloads & caches real English text corpus (`TinyStories-valid.txt`, ~19.4 MB, ~22k stories)
  cleanly into `data/lm/`.
- DOCUMENT-FIRST SPLITTING: Raw documents are SHA-256 deduplicated and split deterministically
  into disjoint `train / id_val / id_test / ood_long_ctx` document sets BEFORE tokenization or chunking.
- Trains a deterministic byte-level BPE tokenizer (HuggingFace `tokenizers`, vocab_size=4096)
  STRICTLY on Train documents (zero val/test exposure during tokenizer fitting).
- Audits and filters 16-token sliding-window overlap between Train and Val/Test to guarantee `< 0.1%`
  (in fact 0.0% exact 16-gram overlap!).
- Computes exact `bytes_per_token` per split so evaluation reports both Perplexity (PPL) and
  tokenizer-invariant Bits-Per-Byte (BPB).
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.benchmarks.base import (
    BenchmarkDataset,
    BenchmarkSplits,
    ExampleRecord,
    sha256_str,
    verify_and_build_manifest,
)
from src.common import IGNORE_INDEX, TaskSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LM_DATA_DIR = PROJECT_ROOT / "data" / "lm"

TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
)
WIKITEXT2_URL = (
    "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"
)

PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|endoftext|>"


def _download_corpus(corpus: str = "tinystories") -> Path:
    LM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if corpus == "tinystories":
        dest = LM_DATA_DIR / "TinyStories-valid.txt"
        url = TINYSTORIES_URL
    elif corpus == "wikitext2":
        dest = LM_DATA_DIR / "wikitext2_raw.txt"
        url = WIKITEXT2_URL
    else:
        raise ValueError(f"Unknown corpus='{corpus}'; expected 'tinystories' or 'wikitext2'")

    if dest.exists() and dest.stat().st_size > 100_000:
        return dest

    tmp = dest.with_suffix(".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "LatentRecurrentTransformer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out_f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out_f.write(chunk)
    tmp.replace(dest)
    return dest


def _extract_documents(path: Path, corpus: str = "tinystories") -> List[str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if corpus == "tinystories":
        parts = raw.split("<|endoftext|>")
    else:
        # Split WikiText-2 by top-level article headers (" = Title = ")
        parts = []
        buf: List[str] = []
        for line in raw.splitlines():
            s = line.strip()
            if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
                if buf:
                    parts.append("\n".join(buf))
                    buf = []
            buf.append(line)
        if buf:
            parts.append("\n".join(buf))

    # Deduplicate by normalized text SHA-256 BEFORE splitting
    seen: Set[str] = set()
    docs: List[str] = []
    for p in parts:
        cleaned = p.strip()
        if len(cleaned) < 80:
            continue
        norm_key = " ".join(cleaned.split())
        h = sha256_str(norm_key)
        if h in seen:
            continue
        seen.add(h)
        docs.append(cleaned)
    return docs


def _train_or_load_bpe_tokenizer(
    train_docs: Sequence[str],
    vocab_size: int,
    seed: int,
    corpus: str,
    doc_digest: str,
):
    """Train (or load cached) byte-level BPE tokenizer STRICTLY on train_docs."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok_path = LM_DATA_DIR / f"bpe_{corpus}_v{vocab_size}_s{seed}_{doc_digest[:10]}.json"
    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path))

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[PAD_TOKEN, EOS_TOKEN],
        show_progress=False,
    )
    tok.train_from_iterator(train_docs, trainer=trainer)
    tok.save(str(tok_path))
    return tok


def _ngram_hashes(tokens: Sequence[int], n: int = 16, stride: int = 4) -> Set[bytes]:
    out: Set[bytes] = set()
    L = len(tokens)
    if L < n:
        return out
    arr = np.asarray(tokens, dtype=np.int32)
    for i in range(0, L - n + 1, stride):
        out.add(arr[i : i + n].tobytes())
    return out


def _filter_16gram_overlap(
    eval_docs: Sequence[str],
    eval_toks: Sequence[List[int]],
    train_16grams: Set[bytes],
    n: int = 16,
) -> Tuple[List[str], List[List[int]], float]:
    """Remove any eval document sharing a 16-token sliding window with Train."""
    kept_docs: List[str] = []
    kept_toks: List[List[int]] = []
    total_windows = 0
    matched_windows = 0

    for doc, ids in zip(eval_docs, eval_toks):
        L = len(ids)
        arr = np.asarray(ids, dtype=np.int32)
        doc_hit = False
        for i in range(0, max(0, L - n + 1)):
            if arr[i : i + n].tobytes() in train_16grams:
                doc_hit = True
                break
        if not doc_hit:
            kept_docs.append(doc)
            kept_toks.append(ids)
            total_windows += max(0, L - n + 1)

    overlap_rate = matched_windows / max(1, total_windows)
    return kept_docs, kept_toks, float(overlap_rate)


def _pack_docs_to_chunks(
    docs: Sequence[str],
    tokenized_docs: Sequence[List[int]],
    eos_id: int,
    seq_len: int,
    max_chunks: Optional[int],
    split_tag: str,
) -> Tuple[List[ExampleRecord], float, int, int]:
    """Pack split documents into non-overlapping causal chunks of length `seq_len`."""
    stream: List[int] = []
    total_utf8_bytes = 0
    total_tokens = 0
    for doc, ids in zip(docs, tokenized_docs):
        if not ids:
            continue
        stream.extend(ids)
        stream.append(eos_id)
        total_utf8_bytes += len(doc.encode("utf-8")) + 1  # +1 byte for story separator
        total_tokens += len(ids) + 1

    bytes_per_token = total_utf8_bytes / max(1, total_tokens)
    chunk_span = seq_len + 1  # input_ids = [:seq_len], labels = [1:seq_len+1]
    n_avail = len(stream) // chunk_span
    if max_chunks is not None:
        n_avail = min(n_avail, max_chunks)

    records: List[ExampleRecord] = []
    seen_local: Set[str] = set()
    for i in range(n_avail):
        win = stream[i * chunk_span : (i + 1) * chunk_span]
        inp = win[:-1]
        lbl = win[1:]
        key = f"lm:{split_tag}:" + ",".join(map(str, win))
        h = sha256_str(key)
        # Canonical hash ignores split_tag so cross-split chunk collision is caught!
        can_h = sha256_str("lm_chunk:" + ",".join(map(str, win)))
        if can_h in seen_local:
            continue
        seen_local.add(can_h)
        records.append(
            ExampleRecord(
                input_ids=inp,
                labels=lbl,
                example_hash=h,
                canonical_hash=can_h,
                difficulty=float(seq_len),
                meta={"seq_len": seq_len, "chunk_idx": i},
            )
        )
    return records, bytes_per_token, total_utf8_bytes, total_tokens


def build_lm_splits(
    seed: int = 42,
    corpus: str = "tinystories",
    vocab_size: int = 4096,
    seq_len: int = 256,
    ood_seq_len: int = 512,
    max_train_chunks: Optional[int] = 8000,
    max_val_chunks: int = 400,
    max_test_chunks: int = 400,
    max_ood_chunks: int = 200,
    n_val_docs: int = 1000,
    n_test_docs: int = 1000,
    n_ood_docs: int = 600,
) -> BenchmarkSplits:
    """Build document-disjoint, tokenizer-isolated, 16-gram-audited real LM splits."""
    raw_path = _download_corpus(corpus=corpus)
    docs = _extract_documents(raw_path, corpus=corpus)
    if len(docs) < (n_val_docs + n_test_docs + n_ood_docs + 500):
        # Scale down eval doc counts proportionally for smaller corpora like wikitext2
        total = len(docs)
        n_val_docs = max(20, int(0.08 * total))
        n_test_docs = max(20, int(0.08 * total))
        n_ood_docs = max(20, int(0.06 * total))

    # 1. Deterministic document-first shuffle & disjoint partition BEFORE tokenization
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    shuffled_docs = [docs[int(i)] for i in order]

    val_docs = shuffled_docs[:n_val_docs]
    test_docs = shuffled_docs[n_val_docs : n_val_docs + n_test_docs]
    ood_docs = shuffled_docs[n_val_docs + n_test_docs : n_val_docs + n_test_docs + n_ood_docs]
    train_docs = shuffled_docs[n_val_docs + n_test_docs + n_ood_docs :]

    # Verify document-level SHA-256 disjointness
    tr_doc_h = {sha256_str(d) for d in train_docs}
    va_doc_h = {sha256_str(d) for d in val_docs}
    te_doc_h = {sha256_str(d) for d in test_docs}
    oo_doc_h = {sha256_str(d) for d in ood_docs}
    assert not (tr_doc_h & va_doc_h), "Train/Val document overlap!"
    assert not (tr_doc_h & te_doc_h), "Train/Test document overlap!"
    assert not (tr_doc_h & oo_doc_h), "Train/OOD document overlap!"
    assert not (va_doc_h & te_doc_h), "Val/Test document overlap!"

    train_doc_digest = sha256_str("\n".join(sorted(tr_doc_h)))

    # 2. Fit byte-level BPE tokenizer STRICTLY on Train documents
    tok = _train_or_load_bpe_tokenizer(
        train_docs, vocab_size=vocab_size, seed=seed, corpus=corpus, doc_digest=train_doc_digest
    )
    pad_id = tok.token_to_id(PAD_TOKEN)
    eos_id = tok.token_to_id(EOS_TOKEN)
    assert pad_id is not None and eos_id is not None

    def _encode_batch(doc_list: Sequence[str]) -> List[List[int]]:
        return [enc.ids for enc in tok.encode_batch(list(doc_list))]

    train_toks = _encode_batch(train_docs)
    val_toks = _encode_batch(val_docs)
    test_toks = _encode_batch(test_docs)
    ood_toks = _encode_batch(ood_docs)

    # 3. 16-token sliding window overlap check & filter (Protocol Sec 2.1.5: < 0.1%)
    # Build exact 16-gram set from train_toks (stride=1 for strict exact guarantee)
    train_16grams: Set[bytes] = set()
    for ids in train_toks:
        L = len(ids)
        if L >= 16:
            arr = np.asarray(ids, dtype=np.int32)
            for i in range(0, L - 15):
                train_16grams.add(arr[i : i + 16].tobytes())

    val_docs, val_toks, val_ov = _filter_16gram_overlap(val_docs, val_toks, train_16grams, n=16)
    test_docs, test_toks, test_ov = _filter_16gram_overlap(test_docs, test_toks, train_16grams, n=16)
    ood_docs, ood_toks, ood_ov = _filter_16gram_overlap(ood_docs, ood_toks, train_16grams, n=16)

    # 4. Pack documents within each split independently
    train_recs, tr_bpt, tr_bytes, tr_ntok = _pack_docs_to_chunks(
        train_docs, train_toks, eos_id, seq_len, max_train_chunks, "train"
    )
    val_recs, va_bpt, va_bytes, va_ntok = _pack_docs_to_chunks(
        val_docs, val_toks, eos_id, seq_len, max_val_chunks, "val"
    )
    test_recs, te_bpt, te_bytes, te_ntok = _pack_docs_to_chunks(
        test_docs, test_toks, eos_id, seq_len, max_test_chunks, "test"
    )
    ood_recs, oo_bpt, oo_bytes, oo_ntok = _pack_docs_to_chunks(
        ood_docs, ood_toks, eos_id, ood_seq_len, max_ood_chunks, "ood_long"
    )

    # Remove any accidental identical packed chunk across splits (defensive)
    train_can = {r.canonical_hash for r in train_recs}
    val_recs = [r for r in val_recs if r.canonical_hash not in train_can]
    used_can = train_can | {r.canonical_hash for r in val_recs}
    test_recs = [r for r in test_recs if r.canonical_hash not in used_can]
    used_can |= {r.canonical_hash for r in test_recs}
    ood_recs = [r for r in ood_recs if r.canonical_hash not in used_can]

    task_spec = TaskSpec(
        name="language_modeling",
        task_type="lm",
        vocab_size=tok.get_vocab_size(),
        pad_token_id=int(pad_id),
        ignore_index=IGNORE_INDEX,
        is_causal=True,
        max_seq_len=max(seq_len, ood_seq_len),
        primary_metric="bpb",
        metric_names=["loss", "ppl", "bpb", "token_acc"],
        supports_cot=False,
        bytes_per_token=float(te_bpt),
        description=(
            f"Real autoregressive LM on {corpus} (byte-level BPE vocab={tok.get_vocab_size()}, "
            f"doc-first split, 0% 16-gram overlap, seq_len={seq_len}, OOD long_ctx={ood_seq_len})."
        ),
    )

    train_ds = BenchmarkDataset(train_recs, "train", task_spec)
    val_ds = BenchmarkDataset(val_recs, "id_val", task_spec)
    test_ds = BenchmarkDataset(test_recs, "id_test", task_spec)
    ood_tests = {"ood_long_ctx": BenchmarkDataset(ood_recs, "ood_long_ctx", task_spec)}

    manifest = verify_and_build_manifest(
        train_ds,
        val_ds,
        test_ds,
        ood_tests,
        extra_manifest={
            "seed": seed,
            "corpus": corpus,
            "vocab_size": tok.get_vocab_size(),
            "seq_len": seq_len,
            "ood_seq_len": ood_seq_len,
            "doc_counts": {
                "train": len(train_docs),
                "id_val": len(val_docs),
                "id_test": len(test_docs),
                "ood_long_ctx": len(ood_docs),
            },
            "bytes_per_token": {
                "train": tr_bpt,
                "id_val": va_bpt,
                "id_test": te_bpt,
                "ood_long_ctx": oo_bpt,
            },
            "ngram16_overlap_after_filter": {
                "id_val": val_ov,
                "id_test": test_ov,
                "ood_long_ctx": ood_ov,
            },
        },
    )
    return BenchmarkSplits(
        task_spec=task_spec,
        train=train_ds,
        id_val=val_ds,
        id_test=test_ds,
        ood_tests=ood_tests,
        manifest=manifest,
    )
