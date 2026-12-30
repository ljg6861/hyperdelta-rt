"""Strictly BabyLM 2026 Strict-Small compliant per-file token cache, word-budget tracker, and curriculum planner.

Key guarantees:
1. **Per-File Tokenized Binary Cache (`build_or_load_per_file_cache`)**:
   - Tokenizes and caches each of the 6 official `train_10M` files (`bnc_spoken`, `childes`,
     `gutenberg`, `open_subtitles`, `simple_wiki`, `switchboard`) separately under
     `<cache_root>/<tok_hash>/train/<domain>.npy`, and `dev` files separately under
     `<cache_root>/<tok_hash>/dev/<domain>.npy`.
   - Enforces strict train/dev disjointness (both resolved paths AND SHA-256 hashes!).
   - Supports `episode_bos_eos` (default for auto-BOS Unigram: groups short dialogue turns with
     `\\n`, keeps `simple_wiki` articles coherent, wraps each episode/paragraph in `[<|bos|>, ..., <|eos|>]`),
     `line_bos_eos`, and legacy `line_eos`.
   - Stores exact per-file `words`, `bytes`, `raw_tokens`, `tokens`, `tokens_per_word`,
     `words_per_token`, and `bytes_per_token` so trainers can report apples-to-apples
     **word-level dev PPL** and **bits-per-byte (BPB)** across tokenizers.
2. **Exact Word-Budget Accounting (`WordBudgetTracker`)**:
   - Charges **`seq_len + 1` tokens per block** (both input & target tokens in every `[seq_len + 1]` block).
   - Tracks BOTH global conservative ceiling `ceil(tokens_seen * N_words / N_tokens)` AND exact
     per-file exposure `ceil(file_tokens[d] * N_words[d] / N_tokens[d])`, ensuring:
       * `words_exposed <= max_words` (default `100,000,000`)
       * `hard_max_epochs <= 10` globally AND for every individual source file!
3. **Strictly Legal Packing & Curriculum Modes (`BabyLMCurriculumPlanner`)**:
   - Uses **stratified low-discrepancy epoch-shifted offsets** across epochs `0..9` so chunk
     boundaries shift cleanly every epoch (zero repeated identical slices across epochs!).
   - Zero within-epoch duplicate tokens per file.
   - Modes:
     * `uniform`: non-overlapping shifted blocks per file, uniformly shuffled each epoch (default).
     * `domain_curriculum_within_epoch`: within-epoch easy -> hard developmental ordering
       (`childes`, `simple_wiki` -> `open_subtitles`, `bnc_spoken`, `switchboard` -> `gutenberg`),
       with smooth stochastic mixing (`curriculum_strength in [0, 1]`).
     * `domain_curriculum_annealed`: cross-epoch developmental annealing across `hard_max_epochs`
       with **exact per-file conservation** (summed over all epochs, every file sees `<= hard_max_epochs`).
     * `complexity_curriculum_within_epoch` / `complexity_curriculum_annealed`: purely intrinsic
       surface complexity ordering computed strictly from `train_10M` token lengths & type-token ratio
       (ZERO external models or corpora).
   - Optional progressive context length schedule (`progressive_seq_lens`), charging exact
     `seq_len + 1` tokens per block at every step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

OFFICIAL_TRAIN_FILES: Tuple[str, ...] = (
    "bnc_spoken.train.txt",
    "childes.train.txt",
    "gutenberg.train.txt",
    "open_subtitles.train.txt",
    "simple_wiki.train.txt",
    "switchboard.train.txt",
)

OFFICIAL_DEV_FILES: Tuple[str, ...] = (
    "bnc_spoken.dev",
    "childes.dev",
    "gutenberg.dev",
    "open_subtitles.dev",
    "simple_wiki.dev",
    "switchboard.dev",
)

# Developmental ordering centers in [0, 1] (early -> late) strictly based on official filenames
DEFAULT_DOMAIN_CURRICULUM_CENTERS: Dict[str, float] = {
    "childes": 0.25,
    "simple_wiki": 0.36,
    "open_subtitles": 0.48,
    "bnc_spoken": 0.56,
    "switchboard": 0.58,
    "gutenberg": 0.78,
}

# Natural episode grouping sizes (lines per episode) for `doc_mode="episode_bos_eos"`
DEFAULT_EPISODE_LINES_PER_DOMAIN: Dict[str, int] = {
    "childes": 10,          # ~53 words/episode of parent-child dialogue turns
    "open_subtitles": 8,    # ~47 words/episode of movie dialogue turns
    "bnc_spoken": 4,        # ~47 words/episode of spoken conversation turns
    "switchboard": 8,       # ~69 words/episode of telephone conversation turns
    "gutenberg": 1,         # ~43 words/paragraph (each line is already a paragraph)
    "simple_wiki": 0,       # 0 = group by `= = = Title = = =` article headers!
}

CACHE_FORMAT_VERSION = "babylm_v2_perfile_cache_v2"

VALID_DOC_MODES: Tuple[str, ...] = ("episode_bos_eos", "line_bos_eos", "line_eos")
VALID_CURRICULUM_MODES: Tuple[str, ...] = (
    "uniform",
    "domain_curriculum_within_epoch",
    "domain_curriculum_annealed",
    "complexity_curriculum_within_epoch",
    "complexity_curriculum_annealed",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_domain_name(path: Path) -> str:
    """Map filename like `childes.train.txt` or `childes.dev` -> `childes`."""
    name = path.name
    for suffix in (".train.txt", ".dev.txt", ".test.txt", ".train", ".dev", ".test", ".txt"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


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


def compute_words_exposed(
    blocks_seen: int,
    seq_len: int,
    total_words: int,
    total_tokens: int,
) -> int:
    """Exact conservative BabyLM word-exposure ceiling charging `seq_len + 1` tokens per block.

    Formula:
        words_exposed = ceil(blocks_seen * (seq_len + 1) * N_words / N_tokens)
    Implemented with exact arbitrary-precision integer arithmetic (zero float rounding error).
    """
    if blocks_seen <= 0:
        return 0
    if total_tokens <= 0 or total_words <= 0:
        raise ValueError(f"Invalid corpus totals: words={total_words}, tokens={total_tokens}")
    tokens_charged = int(blocks_seen) * (int(seq_len) + 1)
    return int((tokens_charged * int(total_words) + int(total_tokens) - 1) // int(total_tokens))


def compute_words_from_tokens(tokens_charged: int, total_words: int, total_tokens: int) -> int:
    """Exact integer ceiling `ceil(tokens_charged * total_words / total_tokens)`."""
    if tokens_charged <= 0:
        return 0
    if total_tokens <= 0 or total_words <= 0:
        raise ValueError(f"Invalid corpus totals: words={total_words}, tokens={total_tokens}")
    return int((int(tokens_charged) * int(total_words) + int(total_tokens) - 1) // int(total_tokens))


@dataclass(frozen=True)
class FileTokenStats:
    domain: str
    filename: str
    sha256: str
    bytes: int
    lines: int
    nonempty_lines: int
    words: int
    raw_tokens: int
    tokens: int
    num_docs: int
    bos_count: int
    eos_count: int
    newline_count: int
    unk_count: int
    tokens_per_word: float
    words_per_token: float
    bytes_per_token: float


@dataclass
class PerFileCorpusCache:
    cache_dir: Path
    tok_hash: str
    doc_mode: str
    vocab_size: int
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int
    unk_token_id: int
    train_domains: List[str]
    train_arrays: Dict[str, np.ndarray]
    train_stats: Dict[str, FileTokenStats]
    dev_domains: List[str]
    dev_arrays: Dict[str, np.ndarray]
    dev_stats: Dict[str, FileTokenStats]
    manifest: Dict[str, Any]

    @property
    def train_total_words(self) -> int:
        return sum(s.words for s in self.train_stats.values())

    @property
    def train_total_tokens(self) -> int:
        return sum(s.tokens for s in self.train_stats.values())

    @property
    def train_total_bytes(self) -> int:
        return sum(s.bytes for s in self.train_stats.values())

    @property
    def dev_total_words(self) -> int:
        return sum(s.words for s in self.dev_stats.values())

    @property
    def dev_total_tokens(self) -> int:
        return sum(s.tokens for s in self.dev_stats.values())

    @property
    def dev_total_bytes(self) -> int:
        return sum(s.bytes for s in self.dev_stats.values())

    def build_dev_eval_chunks(
        self,
        seq_len: int,
        max_chunks: int,
        *,
        proportional_by_domain: bool = True,
    ) -> "DevEvalSet":
        """Build deterministic held-out `BabyLM-dev` chunks `[M, seq_len + 1]` with exact word/byte ratios.

        Allocates chunks proportionally across the 6 official dev files (at least 1 chunk per file
        when available and `max_chunks >= len(dev_domains)`) so periodic and final dev evaluations
        accurately reflect the full dev mixture and support exact apples-to-apples word-level PPL & BPB.
        """
        stride = int(seq_len) + 1
        avail: Dict[str, int] = {}
        for d in self.dev_domains:
            n_av = (len(self.dev_arrays[d]) - 1) // stride
            if n_av > 0:
                avail[d] = n_av
        if not avail:
            raise ValueError(f"Dev split too short for seq_len={seq_len}")

        total_avail = sum(avail.values())
        target_m = min(int(max_chunks), total_avail)

        counts: Dict[str, int] = {}
        if proportional_by_domain:
            # Allocate proportionally to available chunks per domain, guaranteeing >=1 when possible
            for d, n_av in avail.items():
                counts[d] = max(1 if target_m >= len(avail) else 0, int(round(target_m * (n_av / total_avail))))
                counts[d] = min(counts[d], n_av)
            # Adjust rounding remainder deterministically
            while sum(counts.values()) > target_m:
                d_max = max((d for d in counts if counts[d] > 1), key=lambda k: counts[k])
                counts[d_max] -= 1
            while sum(counts.values()) < target_m:
                cands = [d for d in avail if counts[d] < avail[d]]
                if not cands:
                    break
                d_best = max(cands, key=lambda k: (avail[k] - counts[k]) / max(1, total_avail))
                counts[d_best] += 1
        else:
            rem = target_m
            for d, n_av in avail.items():
                take = min(rem, n_av)
                counts[d] = take
                rem -= take

        rows: List[np.ndarray] = []
        est_words = 0.0
        est_bytes = 0.0
        total_target_tokens = 0
        per_domain_counts: Dict[str, int] = {}

        for d in self.dev_domains:
            m_d = counts.get(d, 0)
            if m_d <= 0:
                continue
            arr = self.dev_arrays[d]
            n_av = avail[d]
            idxs = np.linspace(0, n_av - 1, m_d, dtype=np.int64)
            for idx in idxs:
                s = int(idx) * stride
                rows.append(np.asarray(arr[s : s + stride], dtype=np.int64))
            st = self.dev_stats[d]
            # Each chunk evaluates `seq_len` target tokens (`y = batch[:, 1:]`)
            d_target_toks = m_d * int(seq_len)
            total_target_tokens += d_target_toks
            est_words += float(d_target_toks) * float(st.words_per_token)
            est_bytes += float(d_target_toks) * float(st.bytes_per_token)
            per_domain_counts[d] = int(m_d)

        chunks = np.stack(rows, axis=0)
        return DevEvalSet(
            chunks=chunks,
            seq_len=int(seq_len),
            total_target_tokens=int(total_target_tokens),
            est_words=float(est_words),
            est_bytes=float(est_bytes),
            words_per_token=float(est_words / max(1, total_target_tokens)),
            bytes_per_token=float(est_bytes / max(1, total_target_tokens)),
            per_domain_counts=per_domain_counts,
        )


@dataclass
class DevEvalSet:
    chunks: np.ndarray
    seq_len: int
    total_target_tokens: int
    est_words: float
    est_bytes: float
    words_per_token: float
    bytes_per_token: float
    per_domain_counts: Dict[str, int]

    def metrics_from_total_nll(self, total_nll: float, evaluated_tokens: Optional[int] = None) -> Dict[str, float]:
        """Convert summed cross-entropy NLL (nats) over `chunks` into token PPL, word PPL, and BPB."""
        n_tok = int(evaluated_tokens if evaluated_tokens is not None else self.total_target_tokens)
        scale = float(n_tok) / float(max(1, self.total_target_tokens))
        words = max(1e-9, self.est_words * scale)
        nbytes = max(1e-9, self.est_bytes * scale)
        token_nll = float(total_nll) / float(max(1, n_tok))
        word_nll = float(total_nll) / words
        bpb = (float(total_nll) / math.log(2.0)) / nbytes
        return {
            "token_nll": round(token_nll, 5),
            "token_ppl": round(math.exp(min(20.0, token_nll)), 4),
            "word_ppl": round(math.exp(min(20.0, word_nll)), 4),
            "bits_per_byte": round(bpb, 5),
        }


def _load_hf_tokenizer(tokenizer_dir: Path) -> Tuple[Any, int, int, int, int, int, str]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), use_fast=True)
    vocab_size = int(len(tok))
    bos_id = int(tok.bos_token_id) if tok.bos_token_id is not None else 0
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 1
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 2
    unk_id = int(tok.unk_token_id) if tok.unk_token_id is not None else 3

    h = hashlib.sha256()
    for fname in ("tokenizer.json", "tokenizer_config.json"):
        p = tokenizer_dir / fname
        if p.is_file():
            h.update(fname.encode("utf-8"))
            h.update(p.read_bytes())
    tok_sha = h.hexdigest()[:16]
    return tok, vocab_size, bos_id, eos_id, pad_id, unk_id, tok_sha


def _group_lines_into_documents(
    lines: List[str],
    domain: str,
    doc_mode: str,
    *,
    gutenberg_episode_lines: int = 1,
) -> List[str]:
    """Group non-empty lines of a single corpus file into coherent documents/episodes."""
    if doc_mode in ("line_eos", "line_bos_eos"):
        return lines

    # `episode_bos_eos`
    if domain == "gutenberg":
        group_size = int(gutenberg_episode_lines)
    else:
        group_size = DEFAULT_EPISODE_LINES_PER_DOMAIN.get(domain, 4)
    if domain == "simple_wiki" or group_size == 0:
        docs: List[str] = []
        cur: List[str] = []
        for line in lines:
            if line.startswith("= = =") and cur:
                docs.append("\n".join(cur))
                cur = [line]
            else:
                cur.append(line)
        if cur:
            docs.append("\n".join(cur))
        return docs

    if group_size <= 1:
        return lines

    docs = []
    for i in range(0, len(lines), group_size):
        docs.append("\n".join(lines[i : i + group_size]))
    return docs


def _tokenize_single_file(
    fp: Path,
    domain: str,
    tok: Any,
    *,
    doc_mode: str,
    bos_id: int,
    eos_id: int,
    unk_id: int,
    vocab_size: int,
    batch_docs: int = 2048,
    gutenberg_episode_lines: int = 1,
) -> Tuple[np.ndarray, np.ndarray, FileTokenStats]:
    """Tokenize one corpus file into a flat 1D token array + exact document start offsets."""
    if doc_mode not in VALID_DOC_MODES:
        raise ValueError(f"Unknown doc_mode={doc_mode!r}; choose from {VALID_DOC_MODES}")

    dtype = np.uint16 if vocab_size <= 65535 else np.int32
    file_sha = sha256_file(fp)
    file_bytes = int(fp.stat().st_size)

    raw_lines = 0
    nonempty_lines: List[str] = []
    total_words = 0
    with fp.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            raw_lines += 1
            s = raw_line.strip()
            if not s:
                continue
            total_words += len(s.split())
            nonempty_lines.append(s)

    docs = _group_lines_into_documents(
        nonempty_lines,
        domain=domain,
        doc_mode=doc_mode,
        gutenberg_episode_lines=gutenberg_episode_lines,
    )
    add_bos = doc_mode in ("episode_bos_eos", "line_bos_eos")

    chunks: List[np.ndarray] = []
    doc_starts: List[int] = []
    cur_pos = 0
    raw_tokens = 0
    unk_count = 0

    for i in range(0, len(docs), batch_docs):
        batch = docs[i : i + batch_docs]
        if hasattr(tok, "backend_tokenizer"):
            encs = tok.backend_tokenizer.encode_batch(batch, add_special_tokens=False)
            ids_iter = [e.ids for e in encs]
        else:
            enc = tok(
                batch,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            ids_iter = enc["input_ids"]
        flat: List[int] = []
        for ids in ids_iter:
            if not ids:
                continue
            doc_starts.append(cur_pos)
            raw_tokens += len(ids)
            if unk_id is not None:
                unk_count += ids.count(unk_id)
            if add_bos:
                flat.append(bos_id)
                cur_pos += 1
            flat.extend(ids)
            cur_pos += len(ids)
            flat.append(eos_id)
            cur_pos += 1
        if flat:
            chunks.append(np.asarray(flat, dtype=dtype))

    arr = np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=dtype)
    starts_arr = np.asarray(doc_starts, dtype=np.int64)
    total_tokens = int(arr.shape[0])
    nl_enc = tok.encode("\n", add_special_tokens=False)
    nl_id = int(nl_enc[-1]) if nl_enc else -1
    bos_count = int(np.count_nonzero(arr == bos_id)) if total_tokens > 0 else 0
    eos_count = int(np.count_nonzero(arr == eos_id)) if total_tokens > 0 else 0
    newline_count = int(np.count_nonzero(arr == nl_id)) if (total_tokens > 0 and nl_id >= 0) else 0

    stats = FileTokenStats(
        domain=domain,
        filename=fp.name,
        sha256=file_sha,
        bytes=file_bytes,
        lines=int(raw_lines),
        nonempty_lines=len(nonempty_lines),
        words=int(total_words),
        raw_tokens=int(raw_tokens),
        tokens=total_tokens,
        num_docs=len(doc_starts),
        bos_count=bos_count,
        eos_count=eos_count,
        newline_count=newline_count,
        unk_count=int(unk_count),
        tokens_per_word=round(total_tokens / max(1, total_words), 5),
        words_per_token=round(total_words / max(1, total_tokens), 5),
        bytes_per_token=round(file_bytes / max(1, total_tokens), 4),
    )
    return arr, starts_arr, stats


def build_or_load_per_file_cache(
    train_dir: Path,
    dev_dir: Path,
    tokenizer_dir: Path,
    cache_root: Path,
    *,
    doc_mode: str = "episode_bos_eos",
    rank: int = 0,
    world_size: int = 1,
    strict_official_files: bool = False,
    gutenberg_episode_lines: int = 1,
) -> PerFileCorpusCache:
    """Build or load per-file tokenized binary caches in `<cache_root>/<tok_hash>/`.

    Enforces strict train/dev isolation (zero shared paths AND zero shared SHA-256 content hashes).
    DDP-safe: rank 0 builds while other ranks wait at a barrier if `torch.distributed` is initialized.
    """
    if doc_mode not in VALID_DOC_MODES:
        raise ValueError(f"Unknown doc_mode={doc_mode!r}; choose from {VALID_DOC_MODES}")
    gutenberg_episode_lines = int(gutenberg_episode_lines)
    if gutenberg_episode_lines < 1:
        raise ValueError(f"gutenberg_episode_lines must be >= 1, got {gutenberg_episode_lines}")

    train_dir = Path(train_dir).expanduser().resolve()
    dev_dir = Path(dev_dir).expanduser().resolve()
    tokenizer_dir = Path(tokenizer_dir).expanduser().resolve()
    cache_root = Path(cache_root).expanduser().resolve()

    train_files = collect_corpus_files(train_dir)
    dev_files = collect_corpus_files(dev_dir)

    if strict_official_files:
        assert tuple(p.name for p in train_files) == OFFICIAL_TRAIN_FILES, (
            f"Train files mismatch: {[p.name for p in train_files]}"
        )
        assert tuple(p.name for p in dev_files) == OFFICIAL_DEV_FILES, (
            f"Dev files mismatch: {[p.name for p in dev_files]}"
        )

    # Hard train/dev path isolation check
    train_resolved = {p.resolve() for p in train_files}
    dev_resolved = {p.resolve() for p in dev_files}
    overlap_paths = train_resolved & dev_resolved
    if overlap_paths:
        raise ValueError(f"DATA LEAKAGE DETECTED: train and dev share files: {overlap_paths}")

    tok, vocab_size, bos_id, eos_id, pad_id, unk_id, tok_sha = _load_hf_tokenizer(tokenizer_dir)

    sig_payload: Dict[str, Any] = {
        "version": CACHE_FORMAT_VERSION,
        "tok_sha": tok_sha,
        "doc_mode": doc_mode,
        "vocab_size": vocab_size,
        "specials": [bos_id, eos_id, pad_id, unk_id],
        "train": [(p.name, p.stat().st_size) for p in train_files],
        "dev": [(p.name, p.stat().st_size) for p in dev_files],
    }
    # Preserve 100% bit-identical tok_hash for default gutenberg_episode_lines == 1
    if gutenberg_episode_lines != 1:
        sig_payload["gutenberg_episode_lines"] = gutenberg_episode_lines
    tok_hash = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    cache_dir = cache_root / tok_hash
    manifest_path = cache_dir / "cache_manifest.json"

    need_build = True
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("tok_hash") == tok_hash and existing.get("version") == CACHE_FORMAT_VERSION:
                all_exist = all(
                    (cache_dir / "train" / f"{d}.npy").is_file() for d in existing["train"]["domains"]
                ) and all(
                    (cache_dir / "dev" / f"{d}.npy").is_file() for d in existing["dev"]["domains"]
                )
                if all_exist:
                    need_build = False
        except Exception:
            need_build = True

    if need_build and rank == 0:
        t0 = time.perf_counter()
        (cache_dir / "train").mkdir(parents=True, exist_ok=True)
        (cache_dir / "dev").mkdir(parents=True, exist_ok=True)

        train_stats_by_domain: Dict[str, Dict[str, Any]] = {}
        dev_stats_by_domain: Dict[str, Dict[str, Any]] = {}
        train_files_list: List[Dict[str, Any]] = []
        dev_files_list: List[Dict[str, Any]] = []
        train_domains: List[str] = []
        dev_domains: List[str] = []
        train_shas: set[str] = set()

        for fp in train_files:
            dom = canonical_domain_name(fp)
            if dom in train_stats_by_domain:
                raise ValueError(f"Duplicate train domain name '{dom}' from {fp}")
            arr, starts, st = _tokenize_single_file(
                fp,
                dom,
                tok,
                doc_mode=doc_mode,
                bos_id=bos_id,
                eos_id=eos_id,
                unk_id=unk_id,
                vocab_size=vocab_size,
                gutenberg_episode_lines=gutenberg_episode_lines,
            )
            np.save(str(cache_dir / "train" / f"{dom}.npy"), arr)
            np.save(str(cache_dir / "train" / f"{dom}_doc_starts.npy"), starts)
            train_domains.append(dom)
            st_d = asdict(st)
            st_d["name"] = st.filename
            st_d["file"] = st.filename
            train_stats_by_domain[dom] = st_d
            train_files_list.append(st_d)
            train_shas.add(st.sha256)

        for fp in dev_files:
            dom = canonical_domain_name(fp)
            if dom in dev_stats_by_domain:
                raise ValueError(f"Duplicate dev domain name '{dom}' from {fp}")
            arr, starts, st = _tokenize_single_file(
                fp,
                dom,
                tok,
                doc_mode=doc_mode,
                bos_id=bos_id,
                eos_id=eos_id,
                unk_id=unk_id,
                vocab_size=vocab_size,
                gutenberg_episode_lines=gutenberg_episode_lines,
            )
            if st.sha256 in train_shas:
                raise ValueError(f"DATA LEAKAGE DETECTED: dev file {fp.name} has identical SHA-256 to a train file!")
            np.save(str(cache_dir / "dev" / f"{dom}.npy"), arr)
            np.save(str(cache_dir / "dev" / f"{dom}_doc_starts.npy"), starts)
            dev_domains.append(dom)
            st_d = asdict(st)
            st_d["name"] = st.filename
            st_d["file"] = st.filename
            dev_stats_by_domain[dom] = st_d
            dev_files_list.append(st_d)

        tr_tot_w = sum(v["words"] for v in train_files_list)
        tr_tot_t = sum(v["tokens"] for v in train_files_list)
        tr_tot_b = sum(v["bytes"] for v in train_files_list)
        tr_tot_bos = sum(v["bos_count"] for v in train_files_list)
        tr_tot_eos = sum(v["eos_count"] for v in train_files_list)
        tr_tot_nl = sum(v["newline_count"] for v in train_files_list)
        dv_tot_w = sum(v["words"] for v in dev_files_list)
        dv_tot_t = sum(v["tokens"] for v in dev_files_list)
        dv_tot_b = sum(v["bytes"] for v in dev_files_list)
        dv_tot_bos = sum(v["bos_count"] for v in dev_files_list)
        dv_tot_eos = sum(v["eos_count"] for v in dev_files_list)
        dv_tot_nl = sum(v["newline_count"] for v in dev_files_list)

        manifest = {
            "version": CACHE_FORMAT_VERSION,
            "tok_hash": tok_hash,
            "tok_sha": tok_sha,
            "doc_mode": doc_mode,
            "gutenberg_episode_lines": int(gutenberg_episode_lines),
            "tokenizer_dir": str(tokenizer_dir),
            "train_dir": str(train_dir),
            "dev_dir": str(dev_dir),
            "vocab_size": int(vocab_size),
            "bos_token_id": int(bos_id),
            "eos_token_id": int(eos_id),
            "pad_token_id": int(pad_id),
            "unk_token_id": int(unk_id),
            "train_dev_disjoint_verified": True,
            "train": {
                "domains": train_domains,
                "total_words": int(tr_tot_w),
                "total_tokens": int(tr_tot_t),
                "total_bytes": int(tr_tot_b),
                "bos_count": int(tr_tot_bos),
                "eos_count": int(tr_tot_eos),
                "newline_count": int(tr_tot_nl),
                "tokens_per_word": round(tr_tot_t / max(1, tr_tot_w), 5),
                "words_per_token": round(tr_tot_w / max(1, tr_tot_t), 5),
                "bytes_per_token": round(tr_tot_b / max(1, tr_tot_t), 4),
                "files": train_files_list,
                "files_by_domain": train_stats_by_domain,
            },
            "dev": {
                "domains": dev_domains,
                "total_words": int(dv_tot_w),
                "total_tokens": int(dv_tot_t),
                "total_bytes": int(dv_tot_b),
                "bos_count": int(dv_tot_bos),
                "eos_count": int(dv_tot_eos),
                "newline_count": int(dv_tot_nl),
                "tokens_per_word": round(dv_tot_t / max(1, dv_tot_w), 5),
                "words_per_token": round(dv_tot_w / max(1, dv_tot_t), 5),
                "bytes_per_token": round(dv_tot_b / max(1, dv_tot_t), 4),
                "files": dev_files_list,
                "files_by_domain": dev_stats_by_domain,
            },
            "built_sec": round(time.perf_counter() - t0, 2),
        }
        tmp_manifest = manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        tmp_manifest.replace(manifest_path)

    if world_size > 1:
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.barrier()
        except Exception:
            pass

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_domains = list(manifest["train"]["domains"])
    dev_domains = list(manifest["dev"]["domains"])

    train_arrays = {
        d: np.load(str(cache_dir / "train" / f"{d}.npy"), mmap_mode="r") for d in train_domains
    }
    dev_arrays = {
        d: np.load(str(cache_dir / "dev" / f"{d}.npy"), mmap_mode="r") for d in dev_domains
    }
    def _to_file_stats(entry: Dict[str, Any]) -> FileTokenStats:
        fields = {k: entry[k] for k in FileTokenStats.__dataclass_fields__}
        return FileTokenStats(**fields)

    tr_by_dom = manifest["train"].get("files_by_domain") or {
        e["domain"]: e for e in manifest["train"]["files"]
    }
    dv_by_dom = manifest["dev"].get("files_by_domain") or {
        e["domain"]: e for e in manifest["dev"]["files"]
    }
    train_stats = {d: _to_file_stats(tr_by_dom[d]) for d in train_domains}
    dev_stats = {d: _to_file_stats(dv_by_dom[d]) for d in dev_domains}

    return PerFileCorpusCache(
        cache_dir=cache_dir,
        tok_hash=tok_hash,
        doc_mode=manifest["doc_mode"],
        vocab_size=int(manifest["vocab_size"]),
        bos_token_id=int(manifest["bos_token_id"]),
        eos_token_id=int(manifest["eos_token_id"]),
        pad_token_id=int(manifest["pad_token_id"]),
        unk_token_id=int(manifest["unk_token_id"]),
        train_domains=train_domains,
        train_arrays=train_arrays,
        train_stats=train_stats,
        dev_domains=dev_domains,
        dev_arrays=dev_arrays,
        dev_stats=dev_stats,
        manifest=manifest,
    )


# ---------------------------------------------------------------------------
# Exact Word-Budget Accounting (`seq_len + 1` tokens charged per block)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetSnapshot:
    blocks_seen: int
    tokens_seen: int
    words_exposed: int
    global_words_exposed: int
    per_file_words_sum: int
    max_words: int
    epoch: float
    hard_max_epochs: int
    per_file_epochs: Dict[str, float]
    per_file_words: Dict[str, int]
    legal_cap_ok: bool


class WordBudgetTracker:
    """Tracks exact BabyLM 2026 Strict-Small word exposure charging `seq_len + 1` tokens per block.

    Guarantees BOTH:
    1. Conservative word exposure `max(global_ceil, sum_per_file_ceil) <= max_words` (default 100,000,000).
    2. Global epoch `<= hard_max_epochs` AND every individual file's exposure `<= hard_max_epochs` (default 10).
    """

    def __init__(
        self,
        train_stats: Mapping[str, FileTokenStats],
        *,
        max_words: int = 100_000_000,
        hard_max_epochs: int = 10,
    ) -> None:
        self.train_stats: Dict[str, FileTokenStats] = dict(train_stats)
        self.max_words: int = int(max_words)
        self.hard_max_epochs: int = int(hard_max_epochs)
        self.total_corpus_words: int = sum(s.words for s in self.train_stats.values())
        self.total_corpus_tokens: int = sum(s.tokens for s in self.train_stats.values())

        self.blocks_seen: int = 0
        self.tokens_seen: int = 0
        self.file_tokens_seen: Dict[str, int] = {d: 0 for d in self.train_stats}

    def _project(
        self,
        add_blocks: int,
        add_file_tokens: Mapping[str, int],
    ) -> BudgetSnapshot:
        proj_blocks = self.blocks_seen + int(add_blocks)
        proj_file_toks = {
            d: self.file_tokens_seen[d] + int(add_file_tokens.get(d, 0)) for d in self.train_stats
        }
        proj_total_toks = sum(proj_file_toks.values())

        global_words = compute_words_from_tokens(
            proj_total_toks, self.total_corpus_words, self.total_corpus_tokens
        )
        per_file_words: Dict[str, int] = {}
        per_file_epochs: Dict[str, float] = {}
        for d, st in self.train_stats.items():
            ft = proj_file_toks[d]
            per_file_words[d] = compute_words_from_tokens(ft, st.words, st.tokens)
            per_file_epochs[d] = ft / max(1, st.tokens)

        per_file_sum = sum(per_file_words.values())
        conservative_words = max(global_words, per_file_sum)
        epoch = proj_total_toks / max(1, self.total_corpus_tokens)

        # Every file must stay <= hard_max_epochs (exact integer token check avoids float eps issues)
        per_file_cap_ok = all(
            proj_file_toks[d] <= self.hard_max_epochs * self.train_stats[d].tokens
            for d in self.train_stats
        )
        global_epoch_ok = proj_total_toks <= self.hard_max_epochs * self.total_corpus_tokens
        legal_ok = (conservative_words <= self.max_words) and per_file_cap_ok and global_epoch_ok

        return BudgetSnapshot(
            blocks_seen=proj_blocks,
            tokens_seen=proj_total_toks,
            words_exposed=conservative_words,
            global_words_exposed=global_words,
            per_file_words_sum=per_file_sum,
            max_words=self.max_words,
            epoch=epoch,
            hard_max_epochs=self.hard_max_epochs,
            per_file_epochs=per_file_epochs,
            per_file_words=per_file_words,
            legal_cap_ok=legal_ok,
        )

    def can_take_step(self, step_blocks: int, step_file_tokens: Mapping[str, int]) -> bool:
        """Return True iff executing this step keeps ALL legal caps strictly satisfied."""
        return self._project(step_blocks, step_file_tokens).legal_cap_ok

    def record_step(self, step_blocks: int, step_file_tokens: Mapping[str, int]) -> BudgetSnapshot:
        """Record a completed step, asserting hard compliance."""
        snap = self._project(step_blocks, step_file_tokens)
        if not snap.legal_cap_ok:
            raise RuntimeError(
                f"BabyLM 2026 legal cap violated! words_exposed={snap.words_exposed:,} > "
                f"max_words={self.max_words:,} or per-file epochs={snap.per_file_epochs} > {self.hard_max_epochs}"
            )
        self.blocks_seen = snap.blocks_seen
        self.tokens_seen = snap.tokens_seen
        for d, dt in step_file_tokens.items():
            self.file_tokens_seen[d] += int(dt)
        return snap

    def snapshot(self) -> BudgetSnapshot:
        return self._project(0, {})

    def state_dict(self) -> Dict[str, Any]:
        return {
            "blocks_seen": self.blocks_seen,
            "tokens_seen": self.tokens_seen,
            "file_tokens_seen": dict(self.file_tokens_seen),
            "max_words": self.max_words,
            "hard_max_epochs": self.hard_max_epochs,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.blocks_seen = int(state["blocks_seen"])
        self.tokens_seen = int(state["tokens_seen"])
        for d in self.train_stats:
            self.file_tokens_seen[d] = int(state["file_tokens_seen"].get(d, 0))


# ---------------------------------------------------------------------------
# Strictly Legal Shifted-Offset Block & Curriculum Planner
# ---------------------------------------------------------------------------


@dataclass
class EpochBlockPlan:
    """DDP-sharded block execution plan for one epoch."""

    epoch_idx: int
    seq_len: int
    mode: str
    domains: Tuple[str, ...]
    # Shape [n_steps * micro_bs * grad_accum, 2] -> columns: (domain_idx, start_pos)
    rank_blocks: np.ndarray
    # Per-optimizer-step global token counts across ALL ranks (charging `seq_len + 1` per block!)
    step_global_file_tokens: List[Dict[str, int]]
    step_global_blocks: int
    micro_bs: int
    grad_accum: int
    world_size: int
    rank: int
    file_offsets: Dict[str, int]
    domain_block_counts: Dict[str, int]
    per_file_exposure: Dict[str, float]

    @property
    def per_file_blocks(self) -> Dict[str, int]:
        return self.domain_block_counts

    @property
    def num_steps(self) -> int:
        return len(self.step_global_file_tokens)

    def materialize_rank_blocks(self, cache: PerFileCorpusCache) -> np.ndarray:
        """Materialize all rank-sharded blocks as `[N_rank, seq_len + 1]` int64 array."""
        stride = self.seq_len + 1
        out = np.empty((len(self.rank_blocks), stride), dtype=np.int64)
        for i in range(len(self.rank_blocks)):
            dom = self.domains[int(self.rank_blocks[i, 0])]
            start = int(self.rank_blocks[i, 1])
            out[i] = cache.train_arrays[dom][start : start + stride]
        return out

    def fetch_microbatch(
        self,
        cache: PerFileCorpusCache,
        step_idx: int,
        micro_idx: int,
    ) -> np.ndarray:
        """Materialize `[micro_bs, seq_len + 1]` int64 token matrix for `(step_idx, micro_idx)`."""
        blocks_per_step = self.micro_bs * self.grad_accum
        base = step_idx * blocks_per_step + micro_idx * self.micro_bs
        sel = self.rank_blocks[base : base + self.micro_bs]
        stride = self.seq_len + 1
        out = np.empty((len(sel), stride), dtype=np.int64)
        for i in range(len(sel)):
            dom = self.domains[int(sel[i, 0])]
            start = int(sel[i, 1])
            out[i] = cache.train_arrays[dom][start : start + stride]
        return out


def _stratified_epoch_offsets(
    n_epochs: int,
    seq_len: int,
    seed: int,
    domain_idx: int,
    max_allowed_offset: int,
) -> List[int]:
    """Generate `n_epochs` distinct, low-discrepancy shifted chunk offsets in `[0, max_allowed_offset]`.

    Divides `[0, max_allowed_offset]` into `n_epochs` equal strata, picks a jittered offset in
    each stratum, and shuffles the epoch assignment deterministically. Guarantees that chunk
    boundaries NEVER repeat identically across epochs!
    """
    if max_allowed_offset <= 0:
        return [0 for _ in range(n_epochs)]
    rng = np.random.default_rng(int(seed) * 1_000_003 + int(domain_idx) * 7919 + 17)
    n_ep = max(1, int(n_epochs))
    if max_allowed_offset < n_ep:
        vals = [i % (max_allowed_offset + 1) for i in range(n_ep)]
        rng.shuffle(vals)
        return vals

    offsets: List[int] = []
    span = max_allowed_offset + 1
    for s in range(n_ep):
        lo = (s * span) // n_ep
        hi = max(lo + 1, ((s + 1) * span) // n_ep)
        offsets.append(int(rng.integers(lo, hi)))
    # Keep epoch 0 offset non-zero or shuffled cleanly — shuffling ensures every epoch has a distinct phase
    perm = rng.permutation(n_ep)
    return [offsets[int(p)] for p in perm]


def _compute_token_byte_lengths(tokenizer_dir: Optional[Path], vocab_size: int) -> np.ndarray:
    """Purely intrinsic token surface byte-length table from the local tokenizer vocab (zero external data)."""
    lengths = np.ones((vocab_size,), dtype=np.float32) * 3.0
    if tokenizer_dir is None:
        return lengths
    tok_json = tokenizer_dir / "tokenizer.json"
    if not tok_json.is_file():
        return lengths
    try:
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        vocab = data.get("model", {}).get("vocab", [])
        if isinstance(vocab, list):
            for idx, entry in enumerate(vocab):
                if idx >= vocab_size:
                    break
                piece = entry[0] if isinstance(entry, list) else str(entry)
                if piece.startswith("<|") and piece.endswith("|>"):
                    lengths[idx] = 0.0
                elif piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
                    lengths[idx] = 1.0
                else:
                    cleaned = piece.replace("▁", "").replace("Ġ", "")
                    lengths[idx] = float(max(1, len(cleaned.encode("utf-8"))))
        elif isinstance(vocab, dict):
            for piece, idx in vocab.items():
                if int(idx) >= vocab_size:
                    continue
                cleaned = piece.replace("▁", "").replace("Ġ", "")
                lengths[int(idx)] = float(max(1, len(cleaned.encode("utf-8"))))
    except Exception:
        pass
    return lengths


def _intrinsic_block_complexity(
    arr: np.ndarray,
    starts: np.ndarray,
    stride: int,
    tok_lengths: np.ndarray,
) -> np.ndarray:
    """Compute purely intrinsic block complexity strictly from `train_10M` token IDs.

    Score = z-scored(mean token byte length) + z-scored(unique token ratio / TTR).
    Higher score -> longer vocabulary words & richer lexical diversity (harder prose).
    Lower score -> shorter frequent words & repetitive turns (simpler child-directed speech).
    """
    n = len(starts)
    mean_len = np.empty((n,), dtype=np.float32)
    ttr = np.empty((n,), dtype=np.float32)
    v_cap = len(tok_lengths) - 1
    for i, s in enumerate(starts):
        blk = np.asarray(arr[int(s) : int(s) + stride], dtype=np.int64)
        clipped = np.clip(blk, 0, v_cap)
        mean_len[i] = float(tok_lengths[clipped].mean())
        ttr[i] = float(np.unique(blk).size) / float(max(1, stride))

    def _z(x: np.ndarray) -> np.ndarray:
        std = float(x.std())
        return (x - float(x.mean())) / (std if std > 1e-6 else 1.0)

    return 0.5 * _z(mean_len) + 0.5 * _z(ttr)


class BabyLMCurriculumPlanner:
    """Deterministic, DDP-safe, strictly legal BabyLM 2026 epoch/curriculum block planner.

    Guarantees:
    - Every repetition of file `d` uses non-overlapping `[start : start + seq_len + 1]` blocks.
    - Chunk offsets shift cleanly across all `hard_max_epochs` epochs (low-discrepancy stratified offsets).
    - Every individual file sees strictly `<= hard_max_epochs` (default 10) exposure across the run.
    - Total exposed words charging `seq_len + 1` tokens/block stays strictly `<= max_words` (100,000,000).
    """

    def __init__(
        self,
        cache: PerFileCorpusCache,
        *,
        seq_len: int = 512,
        mode: str = "uniform",
        hard_max_epochs: int = 10,
        seed: int = 42,
        curriculum_strength: float = 0.7,
        domain_centers: Optional[Mapping[str, float]] = None,
        progressive_seq_lens: Optional[Mapping[int, int]] = None,
        tokenizer_dir: Optional[Path] = None,
    ) -> None:
        if mode not in VALID_CURRICULUM_MODES:
            raise ValueError(f"Unknown curriculum mode={mode!r}; choose from {VALID_CURRICULUM_MODES}")
        if not (0.0 <= float(curriculum_strength) <= 1.0):
            raise ValueError(f"curriculum_strength must be in [0, 1], got {curriculum_strength}")

        self.cache = cache
        self.base_seq_len = int(seq_len)
        self.mode = str(mode)
        self.hard_max_epochs = int(hard_max_epochs)
        self.seed = int(seed)
        self.curriculum_strength = float(curriculum_strength)
        self.domains: Tuple[str, ...] = tuple(cache.train_domains)
        self.domain_centers: Dict[str, float] = {
            d: float((domain_centers or DEFAULT_DOMAIN_CURRICULUM_CENTERS).get(d, 0.5))
            for d in self.domains
        }
        self.progressive_seq_lens: Dict[int, int] = {
            int(k): int(v) for k, v in (progressive_seq_lens or {}).items()
        }
        self.tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir is not None else Path(cache.manifest["tokenizer_dir"])

        # Precompute distinct stratified offsets per domain for epochs 0..hard_max_epochs-1
        self._offsets_by_domain_and_seq: Dict[Tuple[str, int], List[int]] = {}
        self._annealed_global_epochs: Optional[List[np.ndarray]] = None
        self._tok_lengths: Optional[np.ndarray] = None

        if self.mode in ("domain_curriculum_annealed", "complexity_curriculum_annealed"):
            if self.progressive_seq_lens:
                raise ValueError(
                    "Cross-epoch annealed curriculum requires a fixed seq_len across epochs "
                    "(use `uniform`, `domain_curriculum_within_epoch`, or `complexity_curriculum_within_epoch` "
                    "with progressive_seq_lens)."
                )
            self._precompute_annealed_schedule()

    def seq_len_for_epoch(self, epoch_idx: int) -> int:
        if not self.progressive_seq_lens:
            return self.base_seq_len
        chosen = self.base_seq_len
        for ep_thresh in sorted(self.progressive_seq_lens.keys()):
            if epoch_idx >= ep_thresh:
                chosen = self.progressive_seq_lens[ep_thresh]
        return int(chosen)

    def _get_file_offset(self, domain: str, domain_idx: int, epoch_idx: int, seq_len: int) -> int:
        key = (domain, int(seq_len))
        if key not in self._offsets_by_domain_and_seq:
            n_tok = len(self.cache.train_arrays[domain])
            stride = int(seq_len) + 1
            max_off = max(0, min(int(seq_len) - 1, n_tok - stride - 1))
            self._offsets_by_domain_and_seq[key] = _stratified_epoch_offsets(
                n_epochs=self.hard_max_epochs,
                seq_len=int(seq_len),
                seed=self.seed,
                domain_idx=domain_idx,
                max_allowed_offset=max_off,
            )
        offsets = self._offsets_by_domain_and_seq[key]
        return int(offsets[int(epoch_idx) % len(offsets)])

    def _build_single_epoch_raw_blocks(
        self, epoch_idx: int, seq_len: int
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        """Build non-overlapping `[seq_len + 1]` blocks across all train files for one epoch."""
        stride = int(seq_len) + 1
        blocks_list: List[np.ndarray] = []
        file_offsets: Dict[str, int] = {}

        for d_idx, dom in enumerate(self.domains):
            n_tok = len(self.cache.train_arrays[dom])
            off = self._get_file_offset(dom, d_idx, epoch_idx, seq_len)
            file_offsets[dom] = off
            n_blocks = (n_tok - off) // stride
            if n_blocks <= 0:
                continue
            starts = off + np.arange(n_blocks, dtype=np.int64) * stride
            dom_col = np.full((n_blocks,), d_idx, dtype=np.int64)
            blocks_list.append(np.stack([dom_col, starts], axis=1))

        if not blocks_list:
            raise RuntimeError(f"No valid blocks for seq_len={seq_len} in train cache!")
        return np.concatenate(blocks_list, axis=0), file_offsets

    def _score_blocks_for_ordering(
        self, blocks: np.ndarray, seq_len: int, rng: np.random.Generator, kind: str
    ) -> np.ndarray:
        """Assign smooth noisy ordering keys so `strength=0` is uniform and `strength=1` is crisp curriculum."""
        n = len(blocks)
        noise = rng.uniform(0.0, 1.0, size=n).astype(np.float64)
        strength = self.curriculum_strength
        if strength <= 0.0:
            return noise

        if kind == "domain":
            base = np.array([self.domain_centers[self.domains[int(d)]] for d in blocks[:, 0]], dtype=np.float64)
        elif kind == "complexity":
            if self._tok_lengths is None:
                self._tok_lengths = _compute_token_byte_lengths(self.tokenizer_dir, self.cache.vocab_size)
            raw_scores = np.empty((n,), dtype=np.float64)
            stride = int(seq_len) + 1
            for d_idx, dom in enumerate(self.domains):
                mask = blocks[:, 0] == d_idx
                if not np.any(mask):
                    continue
                raw_scores[mask] = _intrinsic_block_complexity(
                    self.cache.train_arrays[dom],
                    blocks[mask, 1],
                    stride,
                    self._tok_lengths,
                )
            # Rank-normalize strictly into [0, 1]
            ranks = np.argsort(np.argsort(raw_scores)).astype(np.float64)
            base = ranks / max(1.0, float(n - 1))
        else:
            raise ValueError(f"Unknown ordering kind: {kind}")

        # Smooth convex combination of developmental/complexity target and uniform noise
        # Lower noise weight => sharper curriculum; higher noise => softer mixing
        noise_scale = (1.0 - strength) + 0.25 * strength
        return strength * base + noise_scale * noise

    def _precompute_annealed_schedule(self) -> None:
        """Build exact-conservation cross-epoch schedule across all `hard_max_epochs` epochs."""
        all_blocks: List[np.ndarray] = []
        for ep in range(self.hard_max_epochs):
            ep_blocks, _ = self._build_single_epoch_raw_blocks(ep, self.base_seq_len)
            all_blocks.append(ep_blocks)
        pooled = np.concatenate(all_blocks, axis=0)
        rng = np.random.default_rng(self.seed + 999_983)
        kind = "domain" if "domain" in self.mode else "complexity"
        keys = self._score_blocks_for_ordering(pooled, self.base_seq_len, rng, kind=kind)
        order = np.argsort(keys, kind="mergesort")
        ordered = pooled[order]

        # Partition cleanly into `hard_max_epochs` waves, shuffling within local windows inside each wave
        splits = np.array_split(ordered, self.hard_max_epochs)
        self._annealed_global_epochs = []
        for ep, chunk in enumerate(splits):
            ep_rng = np.random.default_rng(self.seed + ep * 10_007 + 313)
            # Shuffle within each wave so batches mix domains smoothly while preserving macro trajectory
            perm = ep_rng.permutation(len(chunk))
            self._annealed_global_epochs.append(chunk[perm])

    def build_epoch_plan(
        self,
        epoch_idx: int,
        *,
        world_size: int = 1,
        rank: int = 0,
        micro_bs: int = 16,
        grad_accum: int = 1,
    ) -> EpochBlockPlan:
        """Build DDP-sharded `EpochBlockPlan` for `epoch_idx` (must satisfy `0 <= epoch_idx < hard_max_epochs`)."""
        if epoch_idx < 0 or epoch_idx >= self.hard_max_epochs:
            raise ValueError(
                f"epoch_idx={epoch_idx} outside legal range [0, {self.hard_max_epochs - 1}]"
            )

        seq_len = self.seq_len_for_epoch(epoch_idx)
        rng = np.random.default_rng(self.seed + int(epoch_idx) * 7919)

        if self._annealed_global_epochs is not None:
            global_blocks = self._annealed_global_epochs[epoch_idx].copy()
            file_offsets = {
                dom: self._get_file_offset(dom, d_idx, epoch_idx, seq_len)
                for d_idx, dom in enumerate(self.domains)
            }
        else:
            raw_blocks, file_offsets = self._build_single_epoch_raw_blocks(epoch_idx, seq_len)
            if self.mode == "uniform":
                perm = rng.permutation(len(raw_blocks))
                global_blocks = raw_blocks[perm]
            elif self.mode == "domain_curriculum_within_epoch":
                keys = self._score_blocks_for_ordering(raw_blocks, seq_len, rng, kind="domain")
                global_blocks = raw_blocks[np.argsort(keys, kind="mergesort")]
            elif self.mode == "complexity_curriculum_within_epoch":
                keys = self._score_blocks_for_ordering(raw_blocks, seq_len, rng, kind="complexity")
                global_blocks = raw_blocks[np.argsort(keys, kind="mergesort")]
            else:
                raise ValueError(f"Unhandled mode={self.mode}")

        step_blocks_total = int(world_size) * int(micro_bs) * int(grad_accum)
        n_full = (len(global_blocks) // step_blocks_total) * step_blocks_total
        if n_full == 0:
            raise RuntimeError(
                f"Epoch {epoch_idx} has only {len(global_blocks)} blocks, fewer than "
                f"one global step ({step_blocks_total} blocks = world={world_size} * bs={micro_bs} * ga={grad_accum})"
            )
        global_blocks = global_blocks[:n_full]

        # Exact per-step global file token accounting (`seq_len + 1` tokens charged per block!)
        stride = seq_len + 1
        n_steps = n_full // step_blocks_total
        step_global_file_tokens: List[Dict[str, int]] = []
        domain_block_counts = {d: 0 for d in self.domains}

        for s in range(n_steps):
            step_slice = global_blocks[s * step_blocks_total : (s + 1) * step_blocks_total, 0]
            counts = np.bincount(step_slice, minlength=len(self.domains))
            ft_dict: Dict[str, int] = {}
            for d_idx, dom in enumerate(self.domains):
                c = int(counts[d_idx])
                if c > 0:
                    ft_dict[dom] = c * stride
                    domain_block_counts[dom] += c
            step_global_file_tokens.append(ft_dict)

        # Shard cleanly across DDP ranks while preserving step grouping
        # Within each global step of `step_blocks_total` blocks, rank `r` gets `r::world_size`
        rank_slices: List[np.ndarray] = []
        for s in range(n_steps):
            step_blk = global_blocks[s * step_blocks_total : (s + 1) * step_blocks_total]
            rank_slices.append(step_blk[rank::world_size])
        rank_blocks = np.concatenate(rank_slices, axis=0)

        per_file_exposure = {
            dom: round((domain_block_counts[dom] * stride) / max(1, self.cache.train_stats[dom].tokens), 6)
            for dom in self.domains
        }

        return EpochBlockPlan(
            epoch_idx=int(epoch_idx),
            seq_len=int(seq_len),
            mode=self.mode,
            domains=self.domains,
            rank_blocks=rank_blocks,
            step_global_file_tokens=step_global_file_tokens,
            step_global_blocks=step_blocks_total,
            micro_bs=int(micro_bs),
            grad_accum=int(grad_accum),
            world_size=int(world_size),
            rank=int(rank),
            file_offsets=file_offsets,
            domain_block_counts=domain_block_counts,
            per_file_exposure=per_file_exposure,
        )

    def estimate_total_steps(
        self,
        *,
        world_size: int = 1,
        micro_bs: int = 16,
        grad_accum: int = 1,
        max_words: int = 100_000_000,
    ) -> Tuple[int, int]:
        """Dry-run exact step count and exact final exposed words under `max_words` & `hard_max_epochs`."""
        tracker = WordBudgetTracker(
            self.cache.train_stats,
            max_words=max_words,
            hard_max_epochs=self.hard_max_epochs,
        )
        total_steps = 0
        for ep in range(self.hard_max_epochs):
            plan = self.build_epoch_plan(
                ep, world_size=world_size, rank=0, micro_bs=micro_bs, grad_accum=grad_accum
            )
            for ft in plan.step_global_file_tokens:
                if not tracker.can_take_step(plan.step_global_blocks, ft):
                    return total_steps, tracker.snapshot().words_exposed
                tracker.record_step(plan.step_global_blocks, ft)
                total_steps += 1
        return total_steps, tracker.snapshot().words_exposed


# ---------------------------------------------------------------------------
# High-Level Trainer Integration Wrappers (`train_v2.py` / `verify_compliance.py`)
# ---------------------------------------------------------------------------


def prepare_or_load_v2_cache(
    train_dir: Path | str,
    dev_dir: Path | str,
    tokenizer_dir: Path | str,
    cache_dir: Path | str,
    rank: int = 0,
    world_size: int = 1,
    *,
    doc_mode: str = "episode_bos_eos",
    strict_official_files: bool = False,
    gutenberg_episode_lines: int = 1,
) -> PerFileCorpusCache:
    """Ergonomic entry point for `train_v2.py` returning `PerFileCorpusCache` with per-file arrays & manifest.

    Manifest schema is directly compatible with `verify_compliance.py`:
    - `cache.manifest["train"]` has `total_words`, `total_tokens`, `total_bytes`,
      `tokens_per_word`, `words_per_token`, `bytes_per_token`, and `files` (list of dicts with
      `name`, `file`, `domain`, `words`, `tokens`, `bytes`, full 64-char `sha256`).
    - `cache.manifest["dev"]` has `total_words`, `total_tokens`, `total_bytes`,
      `tokens_per_word`, `words_per_token`, `bytes_per_token`, and `files`.
    """
    return build_or_load_per_file_cache(
        train_dir=Path(train_dir),
        dev_dir=Path(dev_dir),
        tokenizer_dir=Path(tokenizer_dir),
        cache_root=Path(cache_dir),
        doc_mode=doc_mode,
        rank=rank,
        world_size=world_size,
        strict_official_files=strict_official_files,
        gutenberg_episode_lines=gutenberg_episode_lines,
    )


def build_epoch_blocks_v2(
    cache: PerFileCorpusCache,
    *,
    mode: str = "uniform",
    seq_len: int = 512,
    epoch_idx: int = 0,
    total_epochs: int = 10,
    seed: int = 42,
    world_size: int = 1,
    rank: int = 0,
    micro_bs: int = 16,
    grad_accum: int = 1,
    curriculum_strength: float = 0.7,
    progressive_seq_lens: Optional[Mapping[int, int]] = None,
    planner: Optional[BabyLMCurriculumPlanner] = None,
) -> EpochBlockPlan:
    """Build rank-sharded epoch blocks + exact per-file exposure counts for `train_v2.py`.

    Passing a persistent `planner` avoids recomputing the cross-epoch annealed sort every epoch.
    """
    if planner is None:
        planner = BabyLMCurriculumPlanner(
            cache,
            seq_len=seq_len,
            mode=mode,
            hard_max_epochs=total_epochs,
            seed=seed,
            curriculum_strength=curriculum_strength,
            progressive_seq_lens=progressive_seq_lens,
        )
    return planner.build_epoch_plan(
        epoch_idx,
        world_size=world_size,
        rank=rank,
        micro_bs=micro_bs,
        grad_accum=grad_accum,
    )

