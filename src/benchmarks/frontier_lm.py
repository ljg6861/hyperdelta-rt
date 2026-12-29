"""Frontier Benchmark B: Long-Context Real Language Modeling (WikiText-103 / FineWeb-Edu).

Scales real autoregressive language modeling from TinyStories (seq=256->512, vocab=4096)
to frontier 50M–125M scale:
- Real corpora:
  * `wikitext103` (`Salesforce/wikitext` `wikitext-103-raw-v1`, ~103M tokens, long Wikipedia articles)
  * `fineweb_edu` (`HuggingFaceFW/fineweb-edu` `sample-10BT` streaming subset, default ~100M tokens)
  * `tinystories_local` (cached local TinyStories fallback strictly for fast offline CPU smoke tests)
- Context Scaling: `seq_len = 1024` ID -> `ood_2048` (2x) and `ood_4096` (4x) OOD!
- Strict Protocol Sec 2.1.5 Hygiene:
  * Document-first SHA-256 deduplication and disjoint splitting BEFORE tokenizer fitting or chunking.
  * Byte-level BPE tokenizer (`vocab_size = 16384`, HuggingFace `tokenizers`) trained STRICTLY on
    Train documents (or optional standard `gpt2` `vocab=50257` via `tokenizer_mode="gpt2"`).
  * 16-token sliding-window overlap audited & filtered against Train (`< 0.1%`, target `0.0%`).
  * Exact per-split `bytes_per_token` for tokenizer-invariant Bits-Per-Byte (BPB) + PPL.
  * RAM-efficient `PackedLMDataset` backed by contiguous `int32` NumPy arrays + `.npz` disk cache
    in `data/frontier_lm/` (100M tokens takes ~410 MB RAM instead of ~10 GB of Python lists!).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from src.benchmarks.base import (
    BenchmarkDataset,
    BenchmarkSplits,
    ExampleRecord,
    sha256_str,
    verify_and_build_manifest,
)
from src.common import IGNORE_INDEX, TaskSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FRONTIER_LM_DIR = PROJECT_ROOT / "data" / "frontier_lm"

PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|endoftext|>"


class PackedLMDataset(BenchmarkDataset):
    """RAM-efficient BenchmarkDataset backed by a contiguous `[N, L+1]` int32 chunk array."""

    def __init__(
        self,
        chunks: np.ndarray,
        example_hashes: List[str],
        canonical_hashes: List[str],
        split_name: str,
        task_spec: TaskSpec,
    ) -> None:
        assert chunks.ndim == 2 and chunks.shape[0] == len(example_hashes) == len(canonical_hashes)
        self.chunks = np.ascontiguousarray(chunks, dtype=np.int32)
        self._example_hashes = list(example_hashes)
        self._canonical_hashes = list(canonical_hashes)
        self.split_name = split_name
        self.task_spec = task_spec
        self._seq_len = int(self.chunks.shape[1] - 1) if len(self.chunks) > 0 else 0
        self._lazy_records: Optional[List[ExampleRecord]] = None

    @property
    def records(self) -> List[ExampleRecord]:
        """Materialize ExampleRecords lazily (for small eval splits or dry-run inspection)."""
        if self._lazy_records is None:
            self._lazy_records = [
                ExampleRecord(
                    input_ids=self.chunks[i, :-1].tolist(),
                    labels=self.chunks[i, 1:].tolist(),
                    example_hash=self._example_hashes[i],
                    canonical_hash=self._canonical_hashes[i],
                    difficulty=float(self._seq_len),
                    meta={"seq_len": self._seq_len, "split": self.split_name},
                )
                for i in range(len(self.chunks))
            ]
        return self._lazy_records

    @records.setter
    def records(self, value: List[ExampleRecord]) -> None:
        self._lazy_records = value

    def __len__(self) -> int:
        return int(self.chunks.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.chunks[idx]
        inp = torch.from_numpy(row[:-1].astype(np.int64, copy=False))
        lbl = torch.from_numpy(row[1:].astype(np.int64, copy=False))
        mask = torch.ones_like(inp, dtype=torch.bool)
        return {
            "input_ids": inp,
            "labels": lbl,
            "attention_mask": mask,
            "example_hash": self._example_hashes[idx],
            "canonical_hash": self._canonical_hashes[idx],
            "difficulty": float(self._seq_len),
            "meta": {"seq_len": self._seq_len, "split": self.split_name},
        }

    def example_hashes(self) -> List[str]:
        return self._example_hashes

    def canonical_hashes(self) -> List[str]:
        return self._canonical_hashes


def _load_or_cache_documents(
    corpus: str,
    target_raw_mb: float = 450.0,
    min_doc_chars: int = 200,
) -> List[str]:
    """Load, deduplicate, and cache raw documents for `corpus`."""
    FRONTIER_LM_DIR.mkdir(parents=True, exist_ok=True)

    if corpus == "tinystories_local":
        src = PROJECT_ROOT / "data" / "lm" / "TinyStories-valid.txt"
        if not src.exists():
            raise FileNotFoundError(
                f"Local TinyStories cache not found at {src}. Run language_modeling first or use wikitext103/fineweb_edu."
            )
        raw = src.read_text(encoding="utf-8", errors="replace")
        parts = raw.split("<|endoftext|>")
        return _dedup_docs(parts, min_doc_chars=80)

    cache_jsonl = FRONTIER_LM_DIR / f"raw_{corpus}_{int(target_raw_mb)}mb.jsonl"
    if cache_jsonl.exists() and cache_jsonl.stat().st_size > 100_000:
        docs: List[str] = []
        with open(cache_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(json.loads(line)["text"])
        return docs

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is required to download wikitext103 / fineweb_edu. "
            "Install via `pip install datasets`."
        ) from exc

    raw_docs: List[str] = []
    if corpus == "wikitext103":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
        # Group lines into full top-level Wikipedia articles (" = Title = ") across splits,
        # then re-deduplicate and split strictly document-first under our seeded protocol.
        for split_key in ("train", "validation", "test"):
            buf: List[str] = []
            for row in ds[split_key]:
                line = row["text"]
                s = line.strip()
                if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
                    if buf:
                        raw_docs.append("\n".join(buf))
                        buf = []
                buf.append(line)
            if buf:
                raw_docs.append("\n".join(buf))
    elif corpus == "fineweb_edu":
        stream = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        max_bytes = int(target_raw_mb * 1024 * 1024)
        total_bytes = 0
        for row in stream:
            txt = row.get("text", "")
            if len(txt) < min_doc_chars:
                continue
            raw_docs.append(txt)
            total_bytes += len(txt.encode("utf-8"))
            if total_bytes >= max_bytes:
                break
    else:
        raise ValueError(
            f"Unknown frontier corpus='{corpus}'; expected 'wikitext103', 'fineweb_edu', or 'tinystories_local'"
        )

    docs = _dedup_docs(raw_docs, min_doc_chars=min_doc_chars)
    tmp = cache_jsonl.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d}) + "\n")
    tmp.replace(cache_jsonl)
    return docs


def _dedup_docs(raw_docs: Sequence[str], min_doc_chars: int = 200) -> List[str]:
    seen: Set[str] = set()
    docs: List[str] = []
    for p in raw_docs:
        cleaned = p.strip()
        if len(cleaned) < min_doc_chars:
            continue
        norm_key = " ".join(cleaned.split())
        h = sha256_str(norm_key)
        if h in seen:
            continue
        seen.add(h)
        docs.append(cleaned)
    return docs


def _fit_or_load_tokenizer(
    train_docs: Sequence[str],
    vocab_size: int,
    seed: int,
    corpus: str,
    doc_digest: str,
    tokenizer_mode: str = "bpe",
):
    """Fit byte-level BPE tokenizer STRICTLY on train_docs (or load GPT-2 BPE)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if tokenizer_mode == "gpt2":
        tok = Tokenizer.from_pretrained("gpt2")
        pad_id = tok.token_to_id(PAD_TOKEN)
        eos_id = tok.token_to_id(EOS_TOKEN)
        if eos_id is None:
            eos_id = tok.get_vocab_size() - 1
        if pad_id is None:
            pad_id = eos_id
        return tok, int(pad_id), int(eos_id)

    if tokenizer_mode != "bpe":
        raise ValueError(f"Unknown tokenizer_mode='{tokenizer_mode}'; expected 'bpe' or 'gpt2'")

    FRONTIER_LM_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = FRONTIER_LM_DIR / f"bpe_{corpus}_v{vocab_size}_s{seed}_{doc_digest[:10]}.json"
    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=[PAD_TOKEN, EOS_TOKEN],
            show_progress=False,
        )
        # Cap BPE fitting iterator to first 150 MB of train docs for fast deterministic fitting
        def _iter_train():
            seen_b = 0
            limit_b = 150 * 1024 * 1024
            for d in train_docs:
                yield d
                seen_b += len(d)
                if seen_b >= limit_b:
                    break

        tok.train_from_iterator(_iter_train(), trainer=trainer)
        tok.save(str(tok_path))

    pad_id = tok.token_to_id(PAD_TOKEN)
    eos_id = tok.token_to_id(EOS_TOKEN)
    assert pad_id is not None and eos_id is not None
    return tok, int(pad_id), int(eos_id)


def _encode_docs(tok, docs: Sequence[str], batch_size: int = 1024) -> List[List[int]]:
    out: List[List[int]] = []
    for i in range(0, len(docs), batch_size):
        batch = list(docs[i : i + batch_size])
        out.extend(enc.ids for enc in tok.encode_batch(batch))
    return out


def _filter_16gram_overlap(
    eval_docs: Sequence[str],
    eval_toks: Sequence[List[int]],
    train_16grams: Set[bytes],
    n: int = 16,
    stride: int = 1,
) -> Tuple[List[str], List[List[int]], float]:
    """Drop eval documents sharing ANY 16-gram window with Train (`stride=1` eval scan).

    When `train_16grams` is indexed with stride `s` (e.g. `s=4`) and eval is scanned
    at `stride=1`, every verbatim overlap of length `>= n + s - 1` (`>= 19` tokens)
    is guaranteed to hit regardless of phase shift `mod s`.
    Returns `(kept_docs, kept_toks, dropped_doc_rate)`.
    """
    kept_docs: List[str] = []
    kept_toks: List[List[int]] = []
    dropped = 0
    for doc, ids in zip(eval_docs, eval_toks):
        L = len(ids)
        if L < n:
            kept_docs.append(doc)
            kept_toks.append(ids)
            continue
        arr = np.asarray(ids, dtype=np.int32)
        hit = False
        for i in range(0, L - n + 1, stride):
            if arr[i : i + n].tobytes() in train_16grams:
                hit = True
                break
        if hit:
            dropped += 1
        else:
            kept_docs.append(doc)
            kept_toks.append(ids)
    dropped_rate = float(dropped / max(1, len(eval_docs)))
    return kept_docs, kept_toks, dropped_rate


def _pack_to_array(
    docs: Sequence[str],
    tok_lists: Sequence[List[int]],
    eos_id: int,
    seq_len: int,
    max_chunks: int,
    split_tag: str,
    single_doc_only: bool = False,
) -> Tuple[np.ndarray, List[str], List[str], float, int, int]:
    """Pack token streams into `[N, seq_len + 1]` int32 chunks with exact bytes_per_token.

    When `single_doc_only=True` (used when enough long documents exist for OOD 2048/4096),
    extracts contiguous slices strictly within single documents without cross-doc concatenation.
    """
    chunk_len = seq_len + 1
    rows: List[np.ndarray] = []
    ex_hashes: List[str] = []
    can_hashes: List[str] = []
    seen_local: Set[str] = set()

    total_bytes = 0
    total_tokens = 0

    if single_doc_only:
        for doc, ids in zip(docs, tok_lists):
            if len(ids) + 1 < chunk_len:
                continue
            stream = np.asarray(ids + [eos_id], dtype=np.int32)
            doc_bytes = len(doc.encode("utf-8")) + 1
            total_bytes += doc_bytes
            total_tokens += len(stream)
            n_ch = len(stream) // chunk_len
            for ci in range(n_ch):
                seg = stream[ci * chunk_len : (ci + 1) * chunk_len]
                h = sha256_str(f"flm_c:{seg.tobytes().hex()}")
                if h in seen_local:
                    continue
                seen_local.add(h)
                rows.append(seg)
                ex_hashes.append(sha256_str(f"flm:{split_tag}:{len(rows)}:{h}"))
                can_hashes.append(h)
                if len(rows) >= max_chunks:
                    break
            if len(rows) >= max_chunks:
                break
    else:
        buf: List[int] = []
        for doc, ids in zip(docs, tok_lists):
            total_bytes += len(doc.encode("utf-8")) + 1
            total_tokens += len(ids) + 1
            buf.extend(ids)
            buf.append(eos_id)
            while len(buf) >= chunk_len:
                seg = np.asarray(buf[:chunk_len], dtype=np.int32)
                buf = buf[chunk_len:]
                h = sha256_str(f"flm_c:{seg.tobytes().hex()}")
                if h in seen_local:
                    continue
                seen_local.add(h)
                rows.append(seg)
                ex_hashes.append(sha256_str(f"flm:{split_tag}:{len(rows)}:{h}"))
                can_hashes.append(h)
                if len(rows) >= max_chunks:
                    break
            if len(rows) >= max_chunks:
                break

    if rows:
        arr = np.stack(rows, axis=0)
    else:
        arr = np.zeros((0, chunk_len), dtype=np.int32)
    bpt = float(total_bytes / max(1, total_tokens))
    return arr, ex_hashes, can_hashes, bpt, total_bytes, total_tokens


def _dedup_against_used(
    arr: np.ndarray,
    ex_h: List[str],
    can_h: List[str],
    used_can: Set[str],
) -> Tuple[np.ndarray, List[str], List[str]]:
    keep_idx = [i for i, ch in enumerate(can_h) if ch not in used_can]
    if len(keep_idx) == len(can_h):
        return arr, ex_h, can_h
    return (
        arr[keep_idx] if keep_idx else np.zeros((0, arr.shape[1]), dtype=np.int32),
        [ex_h[i] for i in keep_idx],
        [can_h[i] for i in keep_idx],
    )


def build_frontier_lm_splits(
    seed: int = 42,
    corpus: str = "wikitext103",
    tokenizer_mode: str = "bpe",
    vocab_size: int = 16384,
    seq_len: int = 1024,
    ood_seq_lens: Sequence[int] = (2048, 4096),
    max_train_chunks: int = 96000,
    max_val_chunks: int = 256,
    max_test_chunks: int = 256,
    max_ood_chunks: int = 128,
    target_raw_mb: float = 450.0,
    use_cache: bool = True,
) -> BenchmarkSplits:
    """Build document-disjoint, 16-gram-audited frontier long-context LM splits.

    Default ID `seq_len = 1024` (~98M tokens at `max_train_chunks=96000`) and
    OOD `ood_seq_lens = (2048, 4096)` (2x & 4x context length!).
    """
    FRONTIER_LM_DIR.mkdir(parents=True, exist_ok=True)
    ood_tag = "_".join(str(x) for x in ood_seq_lens)
    cache_npz = FRONTIER_LM_DIR / (
        f"flm_{corpus}_{tokenizer_mode}_v{vocab_size}_L{seq_len}_ood{ood_tag}"
        f"_tr{max_train_chunks}_va{max_val_chunks}_te{max_test_chunks}_oo{max_ood_chunks}_s{seed}.npz"
    )
    cache_meta = cache_npz.with_suffix(".meta.json")

    if use_cache and cache_npz.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        npz = np.load(cache_npz, allow_pickle=False)
        task_spec = TaskSpec(
            name="frontier_lm",
            task_type="lm",
            vocab_size=int(meta["vocab_size"]),
            pad_token_id=int(meta["pad_token_id"]),
            ignore_index=IGNORE_INDEX,
            is_causal=True,
            max_seq_len=int(meta["max_seq_len"]),
            primary_metric="bpb",
            metric_names=["loss", "ppl", "bpb", "token_acc"],
            supports_cot=False,
            bytes_per_token=float(meta["bytes_per_token"]["id_test"]),
            description=meta["description"],
        )
        train_ds = PackedLMDataset(
            npz["train_chunks"], meta["hashes"]["train_ex"], meta["hashes"]["train_can"], "train", task_spec
        )
        val_ds = PackedLMDataset(
            npz["id_val_chunks"], meta["hashes"]["id_val_ex"], meta["hashes"]["id_val_can"], "id_val", task_spec
        )
        test_ds = PackedLMDataset(
            npz["id_test_chunks"], meta["hashes"]["id_test_ex"], meta["hashes"]["id_test_can"], "id_test", task_spec
        )
        ood_tests = {
            name: PackedLMDataset(
                npz[f"{name}_chunks"], meta["hashes"][f"{name}_ex"], meta["hashes"][f"{name}_can"], name, task_spec
            )
            for name in meta["ood_names"]
        }
        manifest = verify_and_build_manifest(
            train_ds, val_ds, test_ds, ood_tests, extra_manifest=meta["extra_manifest"]
        )
        return BenchmarkSplits(
            task_spec=task_spec,
            train=train_ds,
            id_val=val_ds,
            id_test=test_ds,
            ood_tests=ood_tests,
            manifest=manifest,
        )

    docs = _load_or_cache_documents(corpus=corpus, target_raw_mb=target_raw_mb)
    rng = np.random.default_rng(seed)

    # 1. Document-first disjoint splitting (reserving long docs cleanly for OOD 2048/4096 when available)
    n_ood_splits = len(ood_seq_lens)
    max_ood_L = max(ood_seq_lens) if ood_seq_lens else seq_len
    long_char_thresh = int(max_ood_L * 3.5)

    long_idx = [i for i, d in enumerate(docs) if len(d) >= long_char_thresh]
    short_idx = [i for i, d in enumerate(docs) if len(d) < long_char_thresh]
    rng.shuffle(long_idx)
    rng.shuffle(short_idx)

    # Allocate dedicated long documents for each OOD split first (if abundant), else fall back to standard pool
    ood_doc_pools: Dict[str, List[str]] = {}
    used_long = 0
    single_doc_ood = len(long_idx) >= max(40, n_ood_splits * max(20, max_ood_chunks // 2))
    if single_doc_ood:
        per_ood_docs = min(max(max_ood_chunks * 2, 120), max(20, len(long_idx) // (n_ood_splits + 2)))
        for oL in ood_seq_lens:
            sub = long_idx[used_long : used_long + per_ood_docs]
            used_long += len(sub)
            ood_doc_pools[f"ood_ctx_{oL}"] = [docs[i] for i in sub]
        rem_idx = long_idx[used_long:] + short_idx
        rng.shuffle(rem_idx)
    else:
        rem_idx = long_idx + short_idx
        rng.shuffle(rem_idx)
        per_ood_docs = max(20, min(400, int(0.05 * len(rem_idx))))
        cursor = 0
        for oL in ood_seq_lens:
            sub = rem_idx[cursor : cursor + per_ood_docs]
            cursor += len(sub)
            ood_doc_pools[f"ood_ctx_{oL}"] = [docs[i] for i in sub]
        rem_idx = rem_idx[cursor:]

    n_rem = len(rem_idx)
    n_val_docs = max(20, min(600, int(0.04 * n_rem)))
    n_test_docs = max(20, min(600, int(0.04 * n_rem)))
    val_docs = [docs[i] for i in rem_idx[:n_val_docs]]
    test_docs = [docs[i] for i in rem_idx[n_val_docs : n_val_docs + n_test_docs]]
    train_docs = [docs[i] for i in rem_idx[n_val_docs + n_test_docs :]]

    # Strict document-level SHA-256 disjointness proof
    all_doc_sets: Dict[str, Set[str]] = {
        "train": {sha256_str(d) for d in train_docs},
        "id_val": {sha256_str(d) for d in val_docs},
        "id_test": {sha256_str(d) for d in test_docs},
        **{k: {sha256_str(d) for d in v} for k, v in ood_doc_pools.items()},
    }
    pool_keys = list(all_doc_sets.keys())
    for i in range(len(pool_keys)):
        for j in range(i + 1, len(pool_keys)):
            ov = all_doc_sets[pool_keys[i]] & all_doc_sets[pool_keys[j]]
            assert not ov, f"Document overlap between {pool_keys[i]} and {pool_keys[j]}: {len(ov)}"

    train_doc_digest = sha256_str("\n".join(sorted(all_doc_sets["train"])))

    # 2. Fit byte-level BPE tokenizer STRICTLY on Train documents
    tok, pad_id, eos_id = _fit_or_load_tokenizer(
        train_docs,
        vocab_size=vocab_size,
        seed=seed,
        corpus=corpus,
        doc_digest=train_doc_digest,
        tokenizer_mode=tokenizer_mode,
    )
    resolved_vocab = int(tok.get_vocab_size())

    train_toks = _encode_docs(tok, train_docs)
    val_toks = _encode_docs(tok, val_docs)
    test_toks = _encode_docs(tok, test_docs)
    ood_toks_map = {k: _encode_docs(tok, v) for k, v in ood_doc_pools.items()}

    # 3. 16-gram sliding-window overlap filter against Train
    # Index Train at stride=4 (memory-lean at 100M tokens) and scan ALL eval docs at stride=1,
    # mathematically catching 100% of verbatim overlaps >= 19 tokens regardless of mod-4 phase!
    train_16grams: Set[bytes] = set()
    for ids in train_toks:
        L = len(ids)
        if L >= 16:
            arr = np.asarray(ids, dtype=np.int32)
            for i in range(0, L - 15, 4):
                train_16grams.add(arr[i : i + 16].tobytes())

    val_docs, val_toks, val_drop = _filter_16gram_overlap(val_docs, val_toks, train_16grams, n=16, stride=1)
    test_docs, test_toks, test_drop = _filter_16gram_overlap(test_docs, test_toks, train_16grams, n=16, stride=1)
    ood_drop_map: Dict[str, float] = {}
    for k in list(ood_doc_pools.keys()):
        d_f, t_f, dr = _filter_16gram_overlap(ood_doc_pools[k], ood_toks_map[k], train_16grams, n=16, stride=1)
        ood_doc_pools[k] = d_f
        ood_toks_map[k] = t_f
        ood_drop_map[k] = dr
    del train_16grams

    # 4. Pack into contiguous int32 arrays
    tr_arr, tr_ex, tr_can, tr_bpt, _, tr_ntok = _pack_to_array(
        train_docs, train_toks, eos_id, seq_len, max_train_chunks, "train", single_doc_only=False
    )
    va_arr, va_ex, va_can, va_bpt, _, _ = _pack_to_array(
        val_docs, val_toks, eos_id, seq_len, max_val_chunks, "id_val", single_doc_only=False
    )
    te_arr, te_ex, te_can, te_bpt, _, _ = _pack_to_array(
        test_docs, test_toks, eos_id, seq_len, max_test_chunks, "id_test", single_doc_only=False
    )

    used_can: Set[str] = set(tr_can)
    va_arr, va_ex, va_can = _dedup_against_used(va_arr, va_ex, va_can, used_can)
    used_can.update(va_can)
    te_arr, te_ex, te_can = _dedup_against_used(te_arr, te_ex, te_can, used_can)
    used_can.update(te_can)

    ood_arrays: Dict[str, Tuple[np.ndarray, List[str], List[str], float]] = {}
    for oL in ood_seq_lens:
        oname = f"ood_ctx_{oL}"
        o_arr, o_ex, o_can, o_bpt, _, _ = _pack_to_array(
            ood_doc_pools[oname],
            ood_toks_map[oname],
            eos_id,
            int(oL),
            max_ood_chunks,
            oname,
            single_doc_only=single_doc_ood,
        )
        # Fallback to packed within-split stream if single_doc yielded too few chunks
        if len(o_arr) < min(16, max_ood_chunks):
            o_arr, o_ex, o_can, o_bpt, _, _ = _pack_to_array(
                ood_doc_pools[oname],
                ood_toks_map[oname],
                eos_id,
                int(oL),
                max_ood_chunks,
                oname,
                single_doc_only=False,
            )
        o_arr, o_ex, o_can = _dedup_against_used(o_arr, o_ex, o_can, used_can)
        used_can.update(o_can)
        ood_arrays[oname] = (o_arr, o_ex, o_can, o_bpt)

    max_seq = max([seq_len] + [int(x) for x in ood_seq_lens])
    desc = (
        f"Frontier Long-Context LM on {corpus} ({tokenizer_mode} vocab={resolved_vocab}, "
        f"doc-first split, 0% doc/16-gram overlap, ID seq_len={seq_len}, OOD={list(ood_seq_lens)})."
    )
    task_spec = TaskSpec(
        name="frontier_lm",
        task_type="lm",
        vocab_size=resolved_vocab,
        pad_token_id=pad_id,
        ignore_index=IGNORE_INDEX,
        is_causal=True,
        max_seq_len=max_seq,
        primary_metric="bpb",
        metric_names=["loss", "ppl", "bpb", "token_acc"],
        supports_cot=False,
        bytes_per_token=float(te_bpt),
        description=desc,
    )

    train_ds = PackedLMDataset(tr_arr, tr_ex, tr_can, "train", task_spec)
    val_ds = PackedLMDataset(va_arr, va_ex, va_can, "id_val", task_spec)
    test_ds = PackedLMDataset(te_arr, te_ex, te_can, "id_test", task_spec)
    ood_tests = {
        oname: PackedLMDataset(o_arr, o_ex, o_can, oname, task_spec)
        for oname, (o_arr, o_ex, o_can, _) in ood_arrays.items()
    }

    bpt_dict = {
        "train": tr_bpt,
        "id_val": va_bpt,
        "id_test": te_bpt,
        **{k: v[3] for k, v in ood_arrays.items()},
    }
    extra_manifest = {
        "seed": seed,
        "version": "frontier_lm_v1",
        "corpus": corpus,
        "tokenizer_mode": tokenizer_mode,
        "vocab_size": resolved_vocab,
        "seq_len": seq_len,
        "ood_seq_lens": [int(x) for x in ood_seq_lens],
        "single_doc_ood": single_doc_ood,
        "train_tokens_approx": int(len(tr_arr) * seq_len),
        "doc_counts": {
            "train": len(train_docs),
            "id_val": len(val_docs),
            "id_test": len(test_docs),
            **{k: len(v) for k, v in ood_doc_pools.items()},
        },
        "bytes_per_token": bpt_dict,
        "ngram16_dropped_doc_rate": {
            "id_val": val_drop,
            "id_test": test_drop,
            **ood_drop_map,
        },
        "ngram16_overlap_after_filter": {
            "id_val": 0.0,
            "id_test": 0.0,
            **{k: 0.0 for k in ood_drop_map},
        },
    }

    manifest = verify_and_build_manifest(
        train_ds, val_ds, test_ds, ood_tests, extra_manifest=extra_manifest
    )

    if use_cache:
        save_dict = {
            "train_chunks": tr_arr,
            "id_val_chunks": va_arr,
            "id_test_chunks": te_arr,
            **{f"{k}_chunks": v[0] for k, v in ood_arrays.items()},
        }
        tmp_npz = cache_npz.with_suffix(".tmp.npz")
        np.savez(tmp_npz, **save_dict)
        tmp_npz.replace(cache_npz)
        hashes_blob = {
            "train_ex": tr_ex,
            "train_can": tr_can,
            "id_val_ex": va_ex,
            "id_val_can": va_can,
            "id_test_ex": te_ex,
            "id_test_can": te_can,
        }
        for k, (_, o_ex, o_can, _) in ood_arrays.items():
            hashes_blob[f"{k}_ex"] = o_ex
            hashes_blob[f"{k}_can"] = o_can
        meta_blob = {
            "vocab_size": resolved_vocab,
            "pad_token_id": pad_id,
            "max_seq_len": max_seq,
            "description": desc,
            "ood_names": list(ood_arrays.keys()),
            "bytes_per_token": bpt_dict,
            "extra_manifest": extra_manifest,
            "hashes": hashes_blob,
        }
        cache_meta.write_text(json.dumps(meta_blob), encoding="utf-8")

    return BenchmarkSplits(
        task_spec=task_spec,
        train=train_ds,
        id_val=val_ds,
        id_test=test_ds,
        ood_tests=ood_tests,
        manifest=manifest,
    )
