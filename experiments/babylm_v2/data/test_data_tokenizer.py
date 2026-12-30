"""Comprehensive CPU unit tests for BabyLM 2026 v2 Unigram tokenizer & curriculum data pipeline.

Run locally (strictly CPU-only):
    CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest experiments/babylm_v2/data/test_data_tokenizer.py -v
Or on a Linux eval host inside `.eval_venv`:
    CUDA_VISIBLE_DEVICES=-1 ~/lrt/babylm/.eval_venv/bin/python -m pytest test_data_tokenizer.py -v
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest

# Force strictly CPU-only execution in tests
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from curriculum_dataset import (  # noqa: E402
    DEFAULT_DOMAIN_CURRICULUM_CENTERS,
    BabyLMCurriculumPlanner,
    FileTokenStats,
    WordBudgetTracker,
    build_epoch_blocks_v2,
    build_or_load_per_file_cache,
    compute_words_exposed,
    prepare_or_load_v2_cache,
)
from train_unigram_32k import (  # noqa: E402
    SPECIAL_TOKENS,
    audit_raw_files,
    collect_corpus_files,
    spm,
    train_unigram_tokenizer,
    verify_tokenizer_invariants,
)


def _train_synthetic_unigram_pure_hf(train_files: list[Path], out_dir: Path, vocab_size: int = 640) -> None:
    """Pure-`tokenizers` Unigram+ByteFallback fallback when `sentencepiece` is not installed (Windows CPU)."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    base = Tokenizer(models.Unigram())
    base.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    base.pre_tokenizer = pre_tokenizers.Split(pattern="▁", behavior="merged_with_next")
    tr = trainers.UnigramTrainer(
        vocab_size=max(320, vocab_size - 256),
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        unk_token="<|unk|>",
    )
    base.train(files=[str(p) for p in train_files], trainer=tr)
    raw_model = json.loads(base.to_str())["model"]["vocab"]

    # Assemble exact same vocab layout as SentencePiece: 4 specials + 256 <0xXX> bytes + unigram pieces
    vocab: list[tuple[str, float]] = [
        ("<|bos|>", 0.0),
        ("<|eos|>", 0.0),
        ("<|pad|>", 0.0),
        ("<|unk|>", 0.0),
    ] + [(f"<0x{b:02X}>", 0.0) for b in range(256)]
    seen = {p for p, _ in vocab}
    for piece, score in raw_model:
        if piece not in seen:
            seen.add(piece)
            vocab.append((piece, float(score)))
    # Ensure common English words used in invariant smoke checks exist
    for w in ("▁the", "▁is", "▁Target", "▁dog", "▁Arthur", "▁placed"):
        if w not in seen:
            seen.add(w)
            vocab.append((w, -3.0))

    tok = Tokenizer(models.Unigram(vocab, unk_id=3, byte_fallback=True))
    tok.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    tok.pre_tokenizer = pre_tokenizers.Split(pattern="▁", behavior="merged_with_next")
    tok.decoder = decoders.Sequence(
        [
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(content=" ", left=1, right=0),
        ]
    )
    tok.post_processor = processors.TemplateProcessing(
        single="<|bos|>:0 $A:0",
        pair="<|bos|>:0 $A:0 <|eos|>:0 $B:0",
        special_tokens=[("<|bos|>", 0), ("<|eos|>", 1)],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
        padding_side="left",
        model_max_length=2048,
    )
    hf.save_pretrained(str(out_dir))
    cfg_path = out_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    cfg["add_bos_token"] = True
    cfg["add_eos_token"] = False
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _make_synthetic_corpus(root: Path) -> tuple[Path, Path]:
    """Create a 6-domain synthetic train + disjoint dev corpus for fast CPU testing."""
    train_dir = root / "train_10M"
    dev_dir = root / "dev"
    train_dir.mkdir(parents=True, exist_ok=True)
    dev_dir.mkdir(parents=True, exist_ok=True)

    train_templates = {
        "childes.train.txt": [
            "*MOT:\tmore what?",
            "*CHI:\tmore tapioca please.",
            "*MOT:\tI'll give you more tapioca right now.",
            "*CHI:\tdoggy ran outside in the sun.",
        ] * 90,
        "simple_wiki.train.txt": [
            "= = = Solar System = = =",
            "The Solar System consists of the Sun and eight planets orbiting around it.",
            "Earth is the third planet from the Sun and supports abundant life.",
            "= = = Pacific Ocean = = =",
            "The Pacific Ocean is the largest and deepest ocean on Earth.",
        ] * 70,
        "open_subtitles.train.txt": [
            "Wait a second, did you hear that sound?",
            "Yeah, it came from downstairs!",
            "Let's check the door before anyone leaves.",
            "Don't worry, everything is going to be fine.",
        ] * 80,
        "bnc_spoken.train.txt": [
            "Well it's just that, you know, a hundred pounds today is different.",
            "Right, so that would be opportunity cost in economics.",
            "Exactly, yes, that's the main argument we discussed yesterday.",
        ] * 80,
        "switchboard.train.txt": [
            "A:\tYeah, I'm calling from New York today.",
            "B:\tOh nice, how is the weather up there?",
            "A:\tPretty cool and breezy all morning.",
        ] * 50,
        "gutenberg.train.txt": [
            "\"Well, I’ll just get things straightened up,\" said ’Possum, receiving his report with quiet dignity.",
            "She walked through the autumn garden where golden leaves drifted slowly beside the ancient stone wall.",
            "Arthur placed the bars of chocolate on the counter and opened his letter to find a photograph inside.",
            "Katherine can't help herself when watching the river bend gracefully around the distant mountain valley.",
        ] * 90,
    }
    dev_templates = {
        "childes.dev": [
            "*FAT:\twhere did the little red ball go?",
            "*CHI:\tit rolled under the green chair!",
        ] * 50,
        "simple_wiki.dev": [
            "= = = Mount Everest = = =",
            "Mount Everest is the highest mountain above sea level in the Himalayas.",
        ] * 50,
        "open_subtitles.dev": [
            "Hold on, we need to catch the midnight train.",
            "Grab your coat and run to platform nine!",
        ] * 50,
        "bnc_spoken.dev": [
            "So essentially we compared two distinct hypotheses during the seminar.",
            "That makes total sense given the experimental evidence.",
        ] * 50,
        "switchboard.dev": [
            "A:\tDid you watch the championship game last night?",
            "B:\tYes, the final quarter was completely unbelievable.",
        ] * 40,
        "gutenberg.dev": [
            "Finally Maria sat down with a cup of tea and a sandwich while twilight settled over the harbor.",
            "Is every woman still fantasizing about the extraordinary voyage across the northern sea?",
        ] * 50,
    }

    for fname, lines in train_templates.items():
        (train_dir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    for fname, lines in dev_templates.items():
        (dev_dir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return train_dir, dev_dir


@pytest.fixture(scope="module")
def synthetic_env(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("babylm_v2_data_test")
    train_dir, dev_dir = _make_synthetic_corpus(root)
    tok_dir = root / "unigram_tiny"
    cache_root = root / "data_cache"

    train_files = collect_corpus_files(train_dir)
    if spm is not None:
        train_unigram_tokenizer(
            train_files,
            tok_dir,
            vocab_size=640,
            num_threads=2,
            hard_vocab_limit=False,
            seed_sentencepiece_size=50000,
        )
    else:
        _train_synthetic_unigram_pure_hf(train_files, tok_dir, vocab_size=640)
    return {
        "root": root,
        "train_dir": train_dir,
        "dev_dir": dev_dir,
        "tok_dir": tok_dir,
        "cache_root": cache_root,
    }


def test_tokenizer_invariants_roundtrip_and_zero_unk(synthetic_env):
    """Verify AutoTokenizer/AutoProcessor reload, round-trip, left-pad, offsets, AoA, Reading, 0% UNK."""
    tok_dir = synthetic_env["tok_dir"]
    verif = verify_tokenizer_invariants(tok_dir, expect_bos=True)
    assert verif["roundtrip_passed"] is True
    assert verif["left_padding_passed"] is True
    assert verif["pair_separator_passed"] is True
    assert verif["pair_b_metaspace_prefix_passed"] is True
    assert verif["newline_live_token_passed"] is True
    assert verif["zero_shot_offsets_passed"] is True
    assert verif["aoa_bos_only_passed"] is True
    assert verif["reading_space_prefix_passed"] is True

    cfg = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert cfg["add_bos_token"] is True
    assert cfg["add_eos_token"] is False
    assert cfg["padding_side"] == "left"


def test_zero_dev_leakage_guards(synthetic_env, tmp_path: Path):
    """Verify cache builder rejects shared paths AND identical SHA-256 content between train & dev."""
    tok_dir = synthetic_env["tok_dir"]
    train_dir = synthetic_env["train_dir"]

    # Case 1: passing train_dir as dev_dir must fail immediately
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        build_or_load_per_file_cache(train_dir, train_dir, tok_dir, tmp_path / "c1")

    # Case 2: copying a train file into a separate dev folder (same SHA-256!) must fail immediately
    leaky_dev = tmp_path / "leaky_dev"
    leaky_dev.mkdir()
    src = train_dir / "childes.train.txt"
    (leaky_dev / "childes.dev").write_bytes(src.read_bytes())
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        build_or_load_per_file_cache(train_dir, leaky_dev, tok_dir, tmp_path / "c2")


def test_per_file_cache_and_dev_eval_metrics(synthetic_env):
    """Verify per-file caching, exact word counts, zero UNKs, and apples-to-apples word PPL / BPB."""
    cache = build_or_load_per_file_cache(
        synthetic_env["train_dir"],
        synthetic_env["dev_dir"],
        synthetic_env["tok_dir"],
        synthetic_env["cache_root"],
        doc_mode="episode_bos_eos",
    )
    assert len(cache.train_domains) == 6
    assert len(cache.dev_domains) == 6
    assert cache.bos_token_id == 0
    assert cache.eos_token_id == 1
    assert cache.pad_token_id == 2
    assert cache.unk_token_id == 3

    for dom in cache.train_domains:
        st = cache.train_stats[dom]
        assert st.unk_count == 0
        assert st.tokens == len(cache.train_arrays[dom])
        assert st.words > 0 and st.bytes > 0
        assert (cache.cache_dir / "train" / f"{dom}.npy").is_file()
        assert int(cache.train_arrays[dom][0]) == cache.bos_token_id
        assert int(cache.train_arrays[dom][-1]) == cache.eos_token_id

    # Verify manifest["train"]["files"] is a verify_compliance-compatible list of dicts with 64-char SHA-256
    assert isinstance(cache.manifest["train"]["files"], list)
    assert len(cache.manifest["train"]["files"]) == 6
    for entry in cache.manifest["train"]["files"]:
        assert len(entry["sha256"]) == 64
        assert "name" in entry and "file" in entry and "words" in entry and "tokens" in entry
    assert cache.manifest["dev"]["total_words"] > 0
    assert cache.manifest["dev"]["total_tokens"] > 0
    assert cache.manifest["dev"]["total_bytes"] > 0

    # Verify live newline token (`<0x0A>` or `\n`) is actively trained inside episode_bos_eos dialogue caches!
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(synthetic_env["tok_dir"]))
    nl_ids = tok.encode("\n", add_special_tokens=False)
    nl_id = nl_ids[-1]
    nl_count = sum(int(np.count_nonzero(cache.train_arrays[d] == nl_id)) for d in cache.train_domains)
    bos_count = sum(int(np.count_nonzero(cache.train_arrays[d] == cache.bos_token_id)) for d in cache.train_domains)
    assert cache.manifest["train"]["bos_count"] == bos_count and bos_count > 50
    assert cache.manifest["train"]["newline_count"] == nl_count and nl_count > 100
    assert cache.manifest["train"]["eos_count"] >= bos_count

    # Verify high-level trainer wrappers (`prepare_or_load_v2_cache` & `build_epoch_blocks_v2`)
    cache_wrap = prepare_or_load_v2_cache(
        synthetic_env["train_dir"],
        synthetic_env["dev_dir"],
        synthetic_env["tok_dir"],
        synthetic_env["cache_root"],
        rank=0,
        world_size=1,
    )
    assert cache_wrap.tok_hash == cache.tok_hash
    plan_wrap = build_epoch_blocks_v2(
        cache_wrap,
        mode="uniform",
        seq_len=32,
        epoch_idx=0,
        total_epochs=10,
        seed=42,
        world_size=1,
        rank=0,
        micro_bs=2,
        grad_accum=2,
    )
    mat = plan_wrap.materialize_rank_blocks(cache_wrap)
    assert mat.shape == (len(plan_wrap.rank_blocks), 33)
    assert set(plan_wrap.per_file_exposure.keys()) == set(cache_wrap.train_domains)
    assert all(0.0 < v <= 1.0 + 1e-6 for v in plan_wrap.per_file_exposure.values())

    # Verify cache reloads cleanly from disk on second call with same tok_hash
    cache2 = build_or_load_per_file_cache(
        synthetic_env["train_dir"],
        synthetic_env["dev_dir"],
        synthetic_env["tok_dir"],
        synthetic_env["cache_root"],
        doc_mode="episode_bos_eos",
    )
    assert cache2.tok_hash == cache.tok_hash
    assert cache2.train_total_words == cache.train_total_words

    # Verify dev eval set & apples-to-apples word PPL / BPB formulas
    dev_eval = cache.build_dev_eval_chunks(seq_len=32, max_chunks=24)
    assert dev_eval.chunks.shape[1] == 33
    assert dev_eval.chunks.shape[0] <= 24
    assert dev_eval.total_target_tokens == dev_eval.chunks.shape[0] * 32
    dummy_nll = 2.5 * dev_eval.total_target_tokens
    m = dev_eval.metrics_from_total_nll(dummy_nll)
    expected_tok_ppl = math.exp(2.5)
    expected_word_ppl = math.exp(dummy_nll / dev_eval.est_words)
    expected_bpb = (dummy_nll / math.log(2.0)) / dev_eval.est_bytes
    assert abs(m["token_ppl"] - expected_tok_ppl) < 1e-3
    assert abs(m["word_ppl"] - expected_word_ppl) < 1e-3
    assert abs(m["bits_per_byte"] - expected_bpb) < 1e-4


def test_exact_seq_len_plus_1_word_budget_math():
    """Verify exact integer ceiling formula `ceil(blocks * (seq_len + 1) * N_words / N_tokens)`."""
    # Exact 10M words, 15,230,000 tokens, seq_len=512 -> 513 tokens/block
    n_words = 10_000_000
    n_tokens = 15_230_000
    seq_len = 512
    blocks = 6400  # 100 steps * 64 blocks/step
    w = compute_words_exposed(blocks, seq_len, n_words, n_tokens)
    exact_float = (blocks * (seq_len + 1) * n_words) / n_tokens
    assert w == math.ceil(exact_float)
    assert w > compute_words_exposed(blocks, seq_len - 1, n_words, n_tokens)  # strictly charges +1!

    # Verify WordBudgetTracker blocks any step crossing max_words or hard_max_epochs
    stats = {
        "a": FileTokenStats("a", "a.txt", "0" * 64, 1000, 10, 10, 600, 900, 1000, 5, 5, 5, 5, 0, 1.6667, 0.6, 1.0),
        "b": FileTokenStats("b", "b.txt", "1" * 64, 1000, 10, 10, 400, 900, 1000, 5, 5, 5, 5, 0, 2.5, 0.4, 1.0),
    }
    tracker = WordBudgetTracker(stats, max_words=10_000, hard_max_epochs=10)
    # 10 exact epochs of each file -> 10,000 tokens each -> 6,000 + 4,000 = 10,000 words EXACTLY legal!
    assert tracker.can_take_step(10, {"a": 10_000, "b": 10_000}) is True
    snap = tracker.record_step(10, {"a": 10_000, "b": 10_000})
    assert snap.words_exposed == 10_000
    assert snap.legal_cap_ok is True
    assert snap.per_file_epochs["a"] == 10.0
    assert snap.per_file_epochs["b"] == 10.0

    # Even 1 extra token must be rejected!
    assert tracker.can_take_step(1, {"a": 1}) is False
    with pytest.raises(RuntimeError, match="legal cap violated"):
        tracker.record_step(1, {"a": 1})

    # Per-file cap check: 11x of file "a" and 0x of file "b" (6600 words <= 10000) STILL rejected by <=10x/file!
    tracker2 = WordBudgetTracker(stats, max_words=10_000, hard_max_epochs=10)
    assert tracker2.can_take_step(11, {"a": 10_001, "b": 0}) is False


@pytest.mark.parametrize(
    "mode",
    [
        "uniform",
        "domain_curriculum_within_epoch",
        "domain_curriculum_annealed",
        "complexity_curriculum_within_epoch",
        "complexity_curriculum_annealed",
    ],
)
def test_curriculum_modes_offsets_ddp_and_strict_10x_conservation(synthetic_env, mode: str):
    """Verify every curriculum mode shifts offsets across epochs, shards DDP disjointly, and obeys <=10x/file."""
    cache = build_or_load_per_file_cache(
        synthetic_env["train_dir"],
        synthetic_env["dev_dir"],
        synthetic_env["tok_dir"],
        synthetic_env["cache_root"],
        doc_mode="episode_bos_eos",
    )
    seq_len = 32
    hard_max_epochs = 10
    max_words = hard_max_epochs * cache.train_total_words
    planner = BabyLMCurriculumPlanner(
        cache,
        seq_len=seq_len,
        mode=mode,
        hard_max_epochs=hard_max_epochs,
        seed=42,
        curriculum_strength=0.75,
        tokenizer_dir=synthetic_env["tok_dir"],
    )
    tracker = WordBudgetTracker(cache.train_stats, max_words=max_words, hard_max_epochs=hard_max_epochs)

    offsets_seen_by_domain: dict[str, set[int]] = {d: set() for d in cache.train_domains}
    epoch_childes_fracs: list[float] = []
    epoch_gutenberg_fracs: list[float] = []

    for ep in range(hard_max_epochs):
        plan_r0 = planner.build_epoch_plan(ep, world_size=2, rank=0, micro_bs=2, grad_accum=2)
        plan_r1 = planner.build_epoch_plan(ep, world_size=2, rank=1, micro_bs=2, grad_accum=2)
        assert plan_r0.num_steps == plan_r1.num_steps > 0
        assert plan_r0.step_global_file_tokens == plan_r1.step_global_file_tokens

        # Verify DDP ranks have ZERO overlapping (domain, start) blocks within an epoch
        set_r0 = {(int(a), int(b)) for a, b in plan_r0.rank_blocks}
        set_r1 = {(int(a), int(b)) for a, b in plan_r1.rank_blocks}
        if "annealed" not in mode:
            assert len(set_r0) == len(plan_r0.rank_blocks), "Duplicate block inside rank 0!"
            assert len(set_r1) == len(plan_r1.rank_blocks), "Duplicate block inside rank 1!"
            assert len(set_r0 & set_r1) == 0, "DDP rank overlap detected!"

        for dom, off in plan_r0.file_offsets.items():
            offsets_seen_by_domain[dom].add(off)

        # Fetch actual microbatch and verify exact shape & token bounds
        mb = plan_r0.fetch_microbatch(cache, 0, 0)
        assert mb.shape == (2, seq_len + 1)
        assert int(mb.min()) >= 0 and int(mb.max()) < cache.vocab_size

        tot_ep_blocks = sum(plan_r0.domain_block_counts.values())
        epoch_childes_fracs.append(plan_r0.domain_block_counts["childes"] / max(1, tot_ep_blocks))
        epoch_gutenberg_fracs.append(plan_r0.domain_block_counts["gutenberg"] / max(1, tot_ep_blocks))

        for ft in plan_r0.step_global_file_tokens:
            assert tracker.can_take_step(plan_r0.step_global_blocks, ft) is True
            tracker.record_step(plan_r0.step_global_blocks, ft)

    snap = tracker.snapshot()
    assert snap.legal_cap_ok is True
    assert snap.words_exposed <= max_words
    assert snap.epoch <= hard_max_epochs + 1e-9
    for dom, ep_val in snap.per_file_epochs.items():
        assert ep_val <= hard_max_epochs + 1e-9, f"File {dom} exceeded 10x: {ep_val}"

    # Verify chunk boundaries genuinely shifted across the 10 epochs!
    for dom, offs in offsets_seen_by_domain.items():
        assert len(offs) >= 8, f"Expected distinct shifted offsets for {dom}, got {offs}"

    # Verify domain_curriculum_annealed actually front-loads childes and back-loads gutenberg!
    if mode == "domain_curriculum_annealed":
        assert np.mean(epoch_childes_fracs[:3]) > np.mean(epoch_childes_fracs[-3:])
        assert np.mean(epoch_gutenberg_fracs[-3:]) > np.mean(epoch_gutenberg_fracs[:3])


def test_progressive_context_length_budget(synthetic_env):
    """Verify progressive seq_len (e.g. 32 -> 64) charges exact `seq_len + 1` per epoch."""
    cache = build_or_load_per_file_cache(
        synthetic_env["train_dir"],
        synthetic_env["dev_dir"],
        synthetic_env["tok_dir"],
        synthetic_env["cache_root"],
        doc_mode="episode_bos_eos",
    )
    planner = BabyLMCurriculumPlanner(
        cache,
        seq_len=32,
        mode="uniform",
        hard_max_epochs=4,
        seed=123,
        progressive_seq_lens={0: 32, 2: 64},
    )
    steps, final_words = planner.estimate_total_steps(
        world_size=1, micro_bs=2, grad_accum=1, max_words=4 * cache.train_total_words
    )
    assert steps > 0
    assert final_words <= 4 * cache.train_total_words
    p0 = planner.build_epoch_plan(0, world_size=1, rank=0, micro_bs=2, grad_accum=1)
    p2 = planner.build_epoch_plan(2, world_size=1, rank=0, micro_bs=2, grad_accum=1)
    assert p0.seq_len == 32 and sum(p0.step_global_file_tokens[0].values()) == 2 * 33
    assert p2.seq_len == 64 and sum(p2.step_global_file_tokens[0].values()) == 2 * 65


def test_gutenberg_episode_lines_grouping_and_budget(synthetic_env, tmp_path: Path):
    """Verify gutenberg_episode_lines=1 preserves exact legacy tok_hash while =6 groups 6 narrative lines safely."""
    c_default = prepare_or_load_v2_cache(
        synthetic_env["train_dir"],
        synthetic_env["dev_dir"],
        synthetic_env["tok_dir"],
        synthetic_env["cache_root"],
    )
    c_g1 = prepare_or_load_v2_cache(
        synthetic_env["train_dir"],
        synthetic_env["dev_dir"],
        synthetic_env["tok_dir"],
        synthetic_env["cache_root"],
        gutenberg_episode_lines=1,
    )
    assert c_g1.tok_hash == c_default.tok_hash

    c_g6 = prepare_or_load_v2_cache(
        synthetic_env["train_dir"],
        synthetic_env["dev_dir"],
        synthetic_env["tok_dir"],
        tmp_path / "cache_g6",
        gutenberg_episode_lines=6,
    )
    assert c_g6.tok_hash != c_g1.tok_hash
    assert c_g6.manifest["gutenberg_episode_lines"] == 6
    assert c_g6.train_total_words == c_g1.train_total_words

    st1 = c_g1.train_stats["gutenberg"]
    st6 = c_g6.train_stats["gutenberg"]
    assert st6.words == st1.words
    assert st6.num_docs == math.ceil(st1.nonempty_lines / 6)
    assert st6.bos_count == st6.num_docs and st6.eos_count == st6.num_docs
    assert st6.newline_count == st1.nonempty_lines - st6.num_docs > 0
    assert st6.unk_count == 0
    assert int(np.count_nonzero(c_g6.train_arrays["gutenberg"] == c_g6.pad_token_id)) == 0
    # Other 5 domains must remain 100% identical
    for dom in c_g1.train_domains:
        if dom != "gutenberg":
            assert np.array_equal(c_g6.train_arrays[dom], c_g1.train_arrays[dom])

    # Full 10-epoch exact word budget check (`<= 10.0x` per file, `<= max_words`, `legal_cap_ok=True`)
    max_words = 10 * c_g6.train_total_words
    planner = BabyLMCurriculumPlanner(c_g6, seq_len=32, mode="uniform", hard_max_epochs=10, seed=42)
    tracker = WordBudgetTracker(c_g6.train_stats, max_words=max_words, hard_max_epochs=10)
    for ep in range(10):
        plan = planner.build_epoch_plan(ep, world_size=2, rank=0, micro_bs=2, grad_accum=2)
        for ft in plan.step_global_file_tokens:
            assert tracker.can_take_step(plan.step_global_blocks, ft) is True
            tracker.record_step(plan.step_global_blocks, ft)
    snap = tracker.snapshot()
    assert snap.legal_cap_ok is True
    assert snap.words_exposed <= max_words
    assert all(v <= 10.0 + 1e-9 for v in snap.per_file_epochs.values())

    with pytest.raises(ValueError, match="gutenberg_episode_lines"):
        prepare_or_load_v2_cache(
            synthetic_env["train_dir"],
            synthetic_env["dev_dir"],
            synthetic_env["tok_dir"],
            tmp_path / "cache_bad",
            gutenberg_episode_lines=0,
        )


def test_official_local_unigram_32k_if_present():
    """When run on a host where ~/lrt/babylm_v2/tokenizers/unigram_32k exists, audit live artifact & provenance."""
    tok_dir = Path.home() / "lrt" / "babylm_v2" / "tokenizers" / "unigram_32k"
    if not tok_dir.is_dir():
        pytest.skip("Official local unigram_32k directory not present on this machine")

    prov = json.loads((tok_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["compliance"]["external_data_used"] is False
    assert prov["compliance"]["dev_data_used_for_training"] is False
    assert prov["compliance"]["train_total_words"] == 10_000_000
    assert prov["tokenizer_spec"]["vocab_size"] == 32768
    assert prov["train_10M_metrics"]["unk_count"] == 0
    if prov.get("dev_audit_metrics"):
        assert prov["dev_audit_metrics"]["unk_count"] == 0

    verif = verify_tokenizer_invariants(tok_dir, expect_bos=True)
    assert verif["roundtrip_passed"] is True
    assert verif["reading_space_prefix_passed"] is True
    assert verif["zero_shot_offsets_passed"] is True
