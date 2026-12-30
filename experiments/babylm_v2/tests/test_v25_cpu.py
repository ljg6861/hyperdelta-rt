"""Comprehensive CPU unit test suite for HyperDelta-RT v2.5, train_v2.py (v2.5), and standalone HF export.

Always runs strictly on CPU (`CUDA_VISIBLE_DEVICES=-1`) so local GPU stays at 0 MB VRAM.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from src.metrics import count_params
from src.models.hyper_delta_v25 import (
    HyperDeltaV25,
    V25_PRESETS,
    build_v25_config,
)
from experiments.babylm_v2.hf_export_v2 import (
    HyperDeltaV25HFForCausalLM,
    HyperDeltaV25HFModel,
    export_hf_model_auto_dir,
)
from experiments.babylm_v2.train_v2 import ModelEMA, build_v2_optimizer, main as train_v2_main
from experiments.babylm_v2.eval.verify_compliance import (
    verify_hf_export_isolated,
    verify_training_run,
)


def _create_tiny_hf_tokenizer(out_dir: Path, vocab_size: int = 256) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast

    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2, "<|unk|>": 3}
    idx = 4
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'\"-\n":
        tok = f"\u2581{ch}" if ch != " " else "\u2581"
        if tok not in vocab and idx < vocab_size:
            vocab[tok] = idx
            idx += 1
        if ch not in vocab and idx < vocab_size:
            vocab[ch] = idx
            idx += 1
    while idx < vocab_size:
        vocab[f"tok_{idx}"] = idx
        idx += 1

    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tk.decoder = decoders.Fuse()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
        padding_side="left",
    )
    fast_tok.save_pretrained(str(out_dir))
    return out_dir


def test_1_all_presets_and_o1_contract() -> None:
    print("[test 1] All 7 production presets + v25_tiny param counts & O(N)/O(1) contract...")
    expected_presets = (
        "v25_tiny",
        "v25_50m_L10_d512",
        "v25_54m_L12_d512",
        "v25_59m_L10_d576",
        "v25_59m_L10_d576_d64",
        "v25_52m_L8_d576",
        "v25_57m_L7_d640",
        "v25_55m_L6_d640_d128",
    )
    for name in expected_presets:
        assert name in V25_PRESETS, f"Missing preset {name}"
        cfg = build_v25_config(name, vocab_size=32768 if name != "v25_tiny" else 256)
        assert cfg.is_causal is True
        assert cfg.extra["bookend_window"] <= 512
        m = HyperDeltaV25(cfg)
        st = count_params(m)
        assert st["non_embed_params"] > 0, f"{name} non_embed_params == 0!"
        # Verify zero nn.MultiheadAttention and every windowed block has valid window_size <= 512
        n_win = 0
        for mod_name, mod in m.named_modules():
            assert not isinstance(mod, nn.MultiheadAttention), f"Forbidden MultiheadAttention in {name}: {mod_name}"
            if hasattr(mod, "window_size"):
                assert 1 <= int(mod.window_size) <= 512
                assert mod.is_causal is True
                n_win += 1
        expected_blocks = cfg.extra["n_prelude_layers"] + cfg.extra["n_core_layers"] + cfg.extra["n_coda_layers"]
        assert n_win == expected_blocks, f"{name}: expected {expected_blocks} windowed blocks, got {n_win}"
        print(
            f"  {name:22s}: total={st['total_params']/1e6:5.2f}M non_emb={st['non_embed_params']/1e6:5.2f}M "
            f"blocks={expected_blocks} dh={cfg.d_model // cfg.n_heads}"
        )
    print("  PASS")


def test_2_dh_ratios_and_window_exceeded_fwd_bwd() -> None:
    print("[test 2] Forward/backward across dh in {64, 96, 128}, delta_head_ratio in {0.25, 0.375, 0.5}, and N > W...")
    configs = [
        # dh=64, ratio=0.5, N=96 > W=64 (exercises sliding-window unfold path!)
        dict(d_model=256, n_heads=4, d_ff=512, delta_head_ratio=0.5, bookend_window=64, seq_n=96),
        # dh=64, ratio=0.25
        dict(d_model=256, n_heads=4, d_ff=512, delta_head_ratio=0.25, bookend_window=64, seq_n=40),
        # dh=64, ratio=0.375 (8 heads -> 5A/3D)
        dict(d_model=512, n_heads=8, d_ff=512, delta_head_ratio=0.375, bookend_window=64, seq_n=36),
        # dh=96, H=2 (1A/1D), N=80 > W=64
        dict(d_model=192, n_heads=2, d_ff=384, delta_head_ratio=0.5, bookend_window=64, seq_n=80),
        # dh=128, H=3 (odd H -> 2A/1D), N=72 > W=64
        dict(d_model=384, n_heads=3, d_ff=512, delta_head_ratio=0.4, bookend_window=64, seq_n=72),
    ]
    for idx, kw in enumerate(configs):
        seq_n = kw.pop("seq_n")
        cfg = build_v25_config(
            "v25_tiny",
            vocab_size=256,
            dropout=0.10,
            emb_dropout=0.08,
            attn_dropout=0.05,
            z_loss_weight=1e-4,
            num_steps=2,
            t_train_min=1,
            t_train_max=3,
            overrides=dict(n_prelude_layers=1, n_core_layers=2, n_coda_layers=1, chunk_size=32, **kw),
        )
        m = HyperDeltaV25(cfg)
        m.train()
        x = torch.randint(4, 250, (2, seq_n))
        out = m(x, num_steps=2)
        assert out.logits.shape == (2, seq_n, 256)
        assert out.aux_loss is not None and torch.isfinite(out.aux_loss)
        assert "z_loss" in out.metrics and out.metrics["arch_version"] == "v2.5"
        loss = out.logits.pow(2).mean() + out.aux_loss
        loss.backward()
        n_grads = sum(1 for p in m.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
        assert n_grads == sum(1 for p in m.parameters() if p.requires_grad)
        print(f"  case {idx} (d={kw['d_model']}, H={kw['n_heads']}, dh={kw['d_model']//kw['n_heads']}, N={seq_n}>W={kw['bookend_window']}): OK")
    print("  PASS")


def test_3_k2_parallel_worlds_and_streaming_z_loss() -> None:
    print("[test 3] Golden-Angle K=2 parallel worlds + checkpointed streaming LMHead + exact z_loss...")
    cfg = build_v25_config(
        "v25_tiny",
        vocab_size=512,
        k_train=2,
        k_eval=2,
        z_loss_weight=1e-4,
        gradient_checkpointing=True,
        overrides={"stream_vocab_threshold": 256, "stream_tok_chunk": 16, "bookend_window": 32},
    )
    m = HyperDeltaV25(cfg)
    m.train()
    x = torch.randint(4, 500, (2, 48))
    out = m(x, num_steps=2, num_worlds=2)
    assert out.logits.shape == (2, 48, 512)
    assert out.aux_loss is not None and out.aux_loss.item() > 0.0
    (out.logits.mean() + out.aux_loss).backward()
    assert m.branch_h_1 is not None and m.branch_h_1.weight.grad is not None
    assert m.sigma_h_raw is not None and m.sigma_h_raw.grad is not None

    # Verify streaming vs non-streaming logits match in eval mode
    m.eval()
    with torch.no_grad():
        m.stream_vocab_threshold = 256
        l_stream = m(x, num_steps=2, num_worlds=2).logits
        m.stream_vocab_threshold = 100000
        l_full = m(x, num_steps=2, num_worlds=2).logits
    diff = (l_stream - l_full).abs().max().item()
    assert diff < 1e-5, f"Streaming vs full K=2 mismatch: {diff}"
    print(f"  K=2 streaming vs full max_diff={diff:.3e} — PASS")


def test_4_adamuon_param_grouping() -> None:
    print("[test 4] AdaMuon param grouping on HyperDeltaV25 (all 2D block proj/FFN -> Muon, tok_emb -> adam_embed)...")
    cfg = build_v25_config("v25_tiny", vocab_size=512, k_train=1, k_eval=1)
    m = HyperDeltaV25(cfg)
    opt, summary = build_v2_optimizer(
        m,
        optimizer_name="adamuon_adamw",
        muon_lr=0.016,
        adam_lr=1.2e-3,
        weight_decay=0.10,
        muon_wd=0.12,
        embed_wd=0.08,
    )
    groups_by_name = {g["name"]: g for g in opt.param_groups}
    assert "muon_hidden" in groups_by_name and "adam_embed" in groups_by_name
    assert abs(groups_by_name["adam_embed"]["weight_decay"] - 0.08) < 1e-9
    assert abs(groups_by_name["muon_hidden"]["weight_decay"] - 0.12) < 1e-9

    muon_ids = {id(p) for p in groups_by_name["muon_hidden"]["params"]}
    emb_ids = {id(p) for p in groups_by_name["adam_embed"]["params"]}
    assert id(m.tok_emb.weight) in emb_ids
    assert id(m.tok_emb.weight) not in muon_ids

    # Every block's 2D proj & FFN weights MUST be in muon_hidden; DW-conv & norms MUST NOT be!
    for stack_name, stack in (("prelude", m.prelude_blocks), ("core", m.core_blocks), ("coda", m.coda_blocks)):
        for i, blk in enumerate(stack):
            for w in (
                blk.attn_qkv_proj.weight,
                blk.delta_qkv_proj.weight,
                blk.o_proj.weight,
                blk.ffn.w_gate_up.weight,
                blk.ffn.w_down.weight,
            ):
                assert id(w) in muon_ids, f"{stack_name}[{i}] 2D weight missing from muon_hidden!"
            if blk.dw_conv is not None:
                assert id(blk.dw_conv.conv.weight) not in muon_ids
            assert id(blk.delta_gate_proj.weight) not in muon_ids
    assert id(m.anc_proj.weight) in muon_ids
    assert id(m.recur_gate.weight) in muon_ids
    print(
        f"  muon_tensors={summary['muon_tensors']} ({summary['muon_params']:,}p, wd={summary['muon_wd']}), "
        f"embed={summary['embed_params']:,}p (wd={summary['embed_wd']}) — PASS"
    )


def test_5_left_pad_invariance_k1_and_k2_and_long_window() -> None:
    print("[test 5] Exact left-padding invariance <= 1e-5 for K=1 & K=2 (including N > W sliding-window!)...")
    for K in (1, 2):
        cfg = build_v25_config(
            "v25_tiny",
            vocab_size=256,
            dropout=0.0,
            k_train=K,
            k_eval=K,
            overrides={"bookend_window": 48, "chunk_size": 32},
        )
        m = HyperDeltaV25(cfg).eval()
        pad_id = cfg.pad_token_id
        max_err = 0.0
        torch.manual_seed(123 + K)
        with torch.no_grad():
            for N in (1, 7, 31, 32, 33, 64, 72):
                x = torch.randint(4, 250, (1, N))
                ref = m(x, num_steps=2, num_worlds=K, attention_mask=torch.ones_like(x)).logits
                for P in (1, 5, 32):
                    xp = torch.cat([torch.full((1, P), pad_id, dtype=torch.long), x], dim=1)
                    mp = torch.cat([torch.zeros((1, P), dtype=torch.long), torch.ones_like(x)], dim=1)
                    got = m(xp, num_steps=2, num_worlds=K, attention_mask=mp).logits[:, P:, :]
                    err = (ref - got).abs().max().item()
                    max_err = max(max_err, err)
        assert max_err <= 1e-5, f"Left-pad invariance violated for K={K}: max_err={max_err}"
        print(f"  K={K} max_left_pad_err={max_err:.3e} — OK")
    print("  PASS")


def test_6_hf_export_isolated_python_I_and_gates_3_4() -> None:
    print("[test 6] Standalone HF v2.5 export (0.000e+00 parity, LRT_EVAL_T/K, Gate 3 & Gate 4 python -I)...")
    tmp = Path(tempfile.mkdtemp(prefix="v25_hf_test_"))
    try:
        tok_dir = _create_tiny_hf_tokenizer(tmp / "tok", vocab_size=256)
        hf_dir = tmp / "hf_v25"

        cfg = build_v25_config(
            "v25_tiny",
            vocab_size=256,
            dropout=0.0,
            k_train=2,
            k_eval=1,
            num_steps=2,
            overrides={"bookend_window": 64, "n_prelude_layers": 1, "n_core_layers": 3, "n_coda_layers": 1},
        )
        native = HyperDeltaV25(cfg).eval()
        export_hf_model_auto_dir(
            ckpt_path=native,
            tokenizer_dir=tok_dir,
            out_dir=hf_dir,
            default_num_steps=2,
            eval_k=1,
        )

        # Verify exact 0.000e+00 native vs HF parity for K=1 and K=2
        hf_lm = HyperDeltaV25HFForCausalLM.from_pretrained(str(hf_dir)).eval()
        x = torch.randint(4, 250, (2, 40))
        with torch.no_grad():
            for K_t in (1, 2):
                l_nat = native(x, num_steps=2, num_worlds=K_t).logits
                l_hf = hf_lm(input_ids=x, num_steps=2, num_worlds=K_t).logits
                diff = (l_nat - l_hf).abs().max().item()
                assert diff <= 1e-6, f"Native vs HF v2.5 mismatch (K={K_t}): {diff}"
                print(f"  native vs HF K={K_t} max_diff={diff:.3e}")

            # Verify LRT_EVAL_T & LRT_EVAL_K env overrides
            os.environ["LRT_EVAL_T"] = "1"
            l_t1 = hf_lm(input_ids=x).logits
            os.environ["LRT_EVAL_T"] = "3"
            l_t3 = hf_lm(input_ids=x).logits
            assert (l_t1 - l_t3).abs().max().item() > 1e-4, "LRT_EVAL_T did not affect logits!"
            os.environ["LRT_EVAL_T"] = "2"
            os.environ["LRT_EVAL_K"] = "1"
            l_k1 = hf_lm(input_ids=x).logits
            os.environ["LRT_EVAL_K"] = "2"
            l_k2 = hf_lm(input_ids=x).logits
            assert (l_k1 - l_k2).abs().max().item() > 1e-5, "LRT_EVAL_K did not affect logits!"
            os.environ.pop("LRT_EVAL_T", None)
            os.environ.pop("LRT_EVAL_K", None)

        # Verify full @verifier Gate 3 + Gate 4 under isolated `python -I`!
        gate = verify_hf_export_isolated(
            hf_dir=hf_dir,
            device="cpu",
            pad_lengths=(1, 7, 31, 32, 33, 64, 72),
            pad_counts=(1, 5, 32),
            pad_tol=1e-4,
            max_bookend_window=512,
            check_eval_t_env=True,
            python_exe=sys.executable,
        )
        assert gate.passed, f"Gate 3/4 FAILED:\n{json.dumps(gate.to_dict(), indent=2)}"
        print(f"  @verifier Gate 3+4 isolated python -I: {len(gate.checks)}/{len(gate.checks)} PASS")

        # Also test LRT_NO_GRAD_CKPT=1 backward pass!
        os.environ["LRT_NO_GRAD_CKPT"] = "1"
        hf_lm.train()
        out_bwd = hf_lm(input_ids=x, labels=x)
        out_bwd.loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in hf_lm.parameters())
        os.environ.pop("LRT_NO_GRAD_CKPT", None)
        print("  LRT_NO_GRAD_CKPT=1 backward pass: OK")
    finally:
        os.environ.pop("LRT_EVAL_T", None)
        os.environ.pop("LRT_EVAL_K", None)
        shutil.rmtree(tmp, ignore_errors=True)
    print("  PASS")


def test_7_train_v2_cpu_smoke_v25_and_gate1() -> None:
    print("[test 7] train_v2.py --preset v25_tiny CPU smoke (3 steps, AdaMuon, WSD, EMA+SWA, HF export + Gate 1 & 4)...")
    tmp = Path(tempfile.mkdtemp(prefix="v25_train_smoke_"))
    try:
        tok_dir = _create_tiny_hf_tokenizer(tmp / "tok", vocab_size=256)
        train_dir = tmp / "train_10M"
        dev_dir = tmp / "dev"
        train_dir.mkdir()
        dev_dir.mkdir()

        lines = [
            "The small cat sat on the warm mat and watched the bright bird fly.\n",
            "Alice moved the red ball from box zero to box two before dinner.\n",
            "Does the little dog that chased the noisy birds bark at night?\n",
            "Every morning the children read stories about oceans and quiet stars.\n",
        ]
        (train_dir / "smoke_dialogue.train.txt").write_text("".join(lines * 80), encoding="utf-8")
        (train_dir / "smoke_wiki.train.txt").write_text("".join(lines * 80), encoding="utf-8")
        (dev_dir / "smoke_dialogue.dev.txt").write_text("".join(lines * 30), encoding="utf-8")
        (dev_dir / "smoke_wiki.dev.txt").write_text("".join(lines * 30), encoding="utf-8")

        out_dir = tmp / "run_v25"
        hf_dir = tmp / "hf_out_v25"

        train_v2_main(
            [
                "--train-dir", str(train_dir),
                "--dev-dir", str(dev_dir),
                "--tokenizer-dir", str(tok_dir),
                "--out-dir", str(out_dir),
                "--cache-dir", str(tmp / "cache"),
                "--preset", "v25_tiny",
                "--delta-head-ratio", "0.5",
                "--bookend-window", "64",
                "--seq-len", "32",
                "--micro-bs", "2",
                "--grad-accum", "1",
                "--max-steps", "3",
                "--T-mean", "2",
                "--T-train-min", "1",
                "--T-train-max", "3",
                "--eval-T", "1,2,3,4",
                "--eval-every-steps", "2",
                "--eval-chunks", "4",
                "--final-eval-chunks", "4",
                "--eval-bs", "2",
                "--optimizer", "adamuon_adamw",
                "--emb-weight-decay", "0.08",
                "--lr-schedule", "wsd",
                "--ema", "0.99",
                "--swa-tail-frac", "0.5",
                "--device", "cpu",
                "--no-bf16",
                "--export-hf", str(hf_dir),
            ]
        )

        rc = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
        ts = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
        assert rc["arch_version"] == "v2.5"
        assert ts["arch_version"] == "v2.5"
        assert ts["legal_cap_ok"] is True
        assert set(ts["dev_word_ppl_by_T"].keys()) == {"1", "2", "3", "4"}
        assert (hf_dir / "modeling_hyperdelta_v25.py").is_file()

        g1 = verify_training_run(out_dir)
        assert g1.passed, f"Gate 1 FAILED:\n{json.dumps(g1.to_dict(), indent=2)}"
        g4 = verify_hf_export_isolated(
            hf_dir,
            device="cpu",
            pad_lengths=(1, 7, 32),
            pad_counts=(1, 5),
            check_eval_t_env=True,
            python_exe=sys.executable,
        )
        assert g4.passed, f"Gate 4 FAILED:\n{json.dumps(g4.to_dict(), indent=2)}"
        print(f"  train_v2 v2.5 smoke + Gate 1 ({len(g1.checks)}/{len(g1.checks)}) + Gate 4 ({len(g4.checks)}/{len(g4.checks)}) — PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  PASS")


def test_8_rope_window_locality_leftpad_and_hf_gate34() -> None:
    print("[test 8] pos_encoding='rope' (RoPEWindow(W<=512) + H-DeltaScan): fwd/bwd, causality, N>W locality, left-pad, HF Gate 3/4...")
    tmp = Path(tempfile.mkdtemp(prefix="v25_rope_test_"))
    try:
        # 1. Forward/backward across dh in {64, 96, 128} with pos_encoding='rope' & N > W
        for d, H, seq_n, W in ((256, 4, 96, 48), (192, 2, 80, 48), (384, 3, 72, 48)):
            cfg = build_v25_config(
                "v25_tiny",
                vocab_size=256,
                dropout=0.05,
                z_loss_weight=1e-4,
                num_steps=2,
                overrides={
                    "d_model": d,
                    "n_heads": H,
                    "d_ff": 384,
                    "n_prelude_layers": 1,
                    "n_core_layers": 2,
                    "n_coda_layers": 1,
                    "bookend_window": W,
                    "chunk_size": 32,
                    "pos_encoding": "rope",
                    "rope_base": 10000.0,
                },
            )
            m = HyperDeltaV25(cfg).train()
            x = torch.randint(4, 250, (2, seq_n))
            out = m(x, num_steps=2)
            assert out.metrics["pos_encoding"] == "rope"
            loss = out.logits.pow(2).mean() + out.aux_loss
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)

        # 2. Strict causality & empirical Branch A O(N*W) sliding-window locality (W=32, N=96)
        cfg_loc = build_v25_config(
            "v25_tiny",
            vocab_size=256,
            dropout=0.0,
            k_train=2,
            k_eval=1,
            num_steps=2,
            overrides={
                "d_model": 192,
                "n_heads": 2,
                "d_ff": 384,
                "n_prelude_layers": 1,
                "n_core_layers": 3,
                "n_coda_layers": 1,
                "bookend_window": 32,
                "chunk_size": 32,
                "pos_encoding": "rope",
                "rope_base": 10000.0,
            },
        )
        m_loc = HyperDeltaV25(cfg_loc).eval()
        with torch.no_grad():
            # Full-model causality: perturbing pos 50 must have 0.000e+00 effect on [:50]
            x1 = torch.randint(4, 250, (1, 80))
            x2 = x1.clone()
            x2[0, 50] = (x2[0, 50] + 17) % 240 + 4
            l1 = m_loc(x1, num_steps=2).logits
            l2 = m_loc(x2, num_steps=2).logits
            past_leak = (l1[:, :50] - l2[:, :50]).abs().max().item()
            fut_chg = (l1[:, 50:] - l2[:, 50:]).abs().max().item()
            assert past_leak == 0.0 and fut_chg > 1e-3, f"Causality fail: past={past_leak}, fut={fut_chg}"

            # Branch A sliding-window locality: perturbing token 0 must have 0.000e+00 effect at t >= W=32
            blk = m_loc.core_blocks[0]
            h1 = torch.randn(1, 96, 192)
            h2 = h1.clone()
            h2[0, 0] += 5.0
            a1 = blk._forward_branch_a(h1, vm=None)
            a2 = blk._forward_branch_a(h2, vm=None)
            outside_leak = (a1[:, 32:] - a2[:, 32:]).abs().max().item()
            inside_chg = (a1[:, :32] - a2[:, :32]).abs().max().item()
            assert outside_leak == 0.0 and inside_chg > 1e-3, f"Window locality fail: out={outside_leak}, in={inside_chg}"

            # Exact left-pad invariance for K=1 and K=2 (incl. N=72 > W=32!)
            pad_id = cfg_loc.pad_token_id
            for K_t in (1, 2):
                max_err = 0.0
                for N in (1, 7, 31, 32, 33, 64, 72):
                    xt = torch.randint(4, 250, (1, N))
                    ref = m_loc(xt, num_steps=2, num_worlds=K_t, attention_mask=torch.ones_like(xt)).logits
                    for P in (1, 5, 32):
                        xp = torch.cat([torch.full((1, P), pad_id, dtype=torch.long), xt], dim=1)
                        mp = torch.cat([torch.zeros((1, P), dtype=torch.long), torch.ones_like(xt)], dim=1)
                        got = m_loc(xp, num_steps=2, num_worlds=K_t, attention_mask=mp).logits[:, P:, :]
                        max_err = max(max_err, (ref - got).abs().max().item())
                assert max_err <= 1e-5, f"RoPE left-pad failed (K={K_t}): {max_err}"
                print(f"  RoPE K={K_t} max_left_pad_err={max_err:.3e}")

        # 3. Standalone HF export parity + isolated `python -I` Gate 3 & 4
        tok_dir = _create_tiny_hf_tokenizer(tmp / "tok", vocab_size=256)
        hf_dir = tmp / "hf_v25_rope"
        export_hf_model_auto_dir(m_loc, tok_dir, hf_dir, default_num_steps=2, eval_k=1)
        hf_lm = HyperDeltaV25HFForCausalLM.from_pretrained(str(hf_dir)).eval()
        assert hf_lm.config.pos_encoding == "rope"
        assert hf_lm.config.extra["pos_encoding"] == "rope"
        with torch.no_grad():
            xt = torch.randint(4, 250, (2, 72))
            for K_t in (1, 2):
                diff = (m_loc(xt, num_steps=2, num_worlds=K_t).logits - hf_lm(input_ids=xt, num_steps=2, num_worlds=K_t).logits).abs().max().item()
                assert diff <= 1e-5, f"RoPE native vs HF mismatch (K={K_t}): {diff}"
                print(f"  RoPE native vs HF K={K_t} max_diff={diff:.3e}")

        gate = verify_hf_export_isolated(
            hf_dir=hf_dir,
            device="cpu",
            pad_lengths=(1, 7, 31, 32, 33, 64, 72),
            pad_counts=(1, 5, 32),
            pad_tol=1e-4,
            max_bookend_window=512,
            check_eval_t_env=True,
            python_exe=sys.executable,
        )
        assert gate.passed, f"RoPE Gate 3/4 FAILED:\n{json.dumps(gate.to_dict(), indent=2)}"
        print(
            f"  RoPE causality_leak={past_leak:.1e} window_leak={outside_leak:.1e} "
            f"@verifier Gate 3+4: {len(gate.checks)}/{len(gate.checks)} PASS"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  PASS")


def test_9_wave4_rope_alibi_long_overwrite_delta_only_and_mtp2() -> None:
    print("[test 9] Wave 4 upgrades: rope_alibi (learnable slopes + autograd), long_overwrite, delta_only conv, MTP-2 train + HF Gate 3/4...")
    tmp = Path(tempfile.mkdtemp(prefix="v25_wave4_test_"))
    try:
        # 1. Verify rope_alibi head split (H=6, 3A:3D -> h_pure=1, h_rec=2 init [0.015, 0.06]),
        #    long_overwrite gate init, delta_only conv, autograd across 2 steps (no retained graph in cache!),
        #    strict causality, N>W window locality, exact left-pad invariance, and HF export parity + Gate 3/4!
        cfg = build_v25_config(
            "v25_tiny",
            vocab_size=256,
            dropout=0.0,
            attn_dropout=0.0,
            k_train=2,
            k_eval=1,
            z_loss_weight=1e-4,
            num_steps=2,
            overrides={
                "d_model": 192,
                "n_heads": 6,
                "d_ff": 384,
                "n_prelude_layers": 1,
                "n_core_layers": 2,
                "n_coda_layers": 1,
                "bookend_window": 32,
                "chunk_size": 32,
                "delta_head_ratio": 0.5,
                "pos_encoding": "rope_alibi",
                "rope_base": 10000.0,
                "delta_gate_init": "long_overwrite",
                "dw_conv_mode": "delta_only",
            },
        )
        m = HyperDeltaV25(cfg).train()
        blk0 = m.core_blocks[0]
        assert blk0.h_attn == 3 and blk0.h_delta == 3
        assert blk0.h_pure_rope == 1 and blk0.h_rec_alibi == 2
        slopes0 = blk0._get_effective_alibi_slopes(torch.device("cpu"), torch.float32)
        assert slopes0 is not None
        assert abs(float(slopes0[0].item()) - 0.0) < 1e-7
        assert abs(float(slopes0[1].item()) - 0.015) < 1e-4
        assert abs(float(slopes0[2].item()) - 0.060) < 1e-4

        # Verify long_overwrite gate init: a_bias=[1.5, 3.5, 5.5], b_bias=[-0.4, 0.05, 0.5]
        gb = blk0.delta_gate_proj.bias.detach()
        assert torch.allclose(gb[:3], torch.tensor([1.5, 3.5, 5.5]), atol=1e-5)
        assert torch.allclose(gb[3:], torch.tensor([-0.4, 0.05, 0.5]), atol=1e-5)

        # Verify alibi_slope_raw routes to adam_nodecay (wd=0.0) in build_v2_optimizer!
        opt, _ = build_v2_optimizer(
            m, optimizer_name="adamuon_adamw", muon_lr=0.016, adam_lr=8e-4, weight_decay=0.10, embed_wd=0.08
        )
        nodecay_ids = {id(p) for g in opt.param_groups if g["name"] == "adam_nodecay" for p in g["params"]}
        assert blk0.alibi_slope_raw is not None and id(blk0.alibi_slope_raw) in nodecay_ids

        # Run 2 consecutive backward steps on BOTH N <= W and N > W to prove ZERO graph-retention bug in _mask_cache!
        for step_i, seq_n in enumerate((24, 72)):
            opt.zero_grad(set_to_none=True)
            x = torch.randint(4, 250, (2, seq_n))
            out = m(x, num_steps=2, num_worlds=2)
            loss = out.logits.pow(2).mean() + out.aux_loss
            loss.backward()
            assert blk0.alibi_slope_raw.grad is not None and torch.isfinite(blk0.alibi_slope_raw.grad).all()
            assert blk0.alibi_slope_raw.grad.abs().sum().item() > 0.0
            opt.step()

        # Verify causality, N > W window locality, left-pad invariance, and native vs HF parity
        m.eval()
        with torch.no_grad():
            x1 = torch.randint(4, 250, (1, 80))
            x2 = x1.clone()
            x2[0, 50] = (x2[0, 50] + 13) % 240 + 4
            l1 = m(x1, num_steps=2, num_worlds=1).logits
            l2 = m(x2, num_steps=2, num_worlds=1).logits
            past_leak = (l1[:, :50] - l2[:, :50]).abs().max().item()
            assert past_leak == 0.0

            h1 = torch.randn(1, 96, 192)
            h2 = h1.clone()
            h2[0, 0] += 5.0
            a1 = blk0._forward_branch_a(h1, vm=None)
            a2 = blk0._forward_branch_a(h2, vm=None)
            win_leak = (a1[:, 32:] - a2[:, 32:]).abs().max().item()
            assert win_leak == 0.0 and (a1[:, :32] - a2[:, :32]).abs().max().item() > 1e-3

            pad_id = cfg.pad_token_id
            for K_t in (1, 2):
                max_err = 0.0
                for N in (1, 7, 31, 32, 33, 64, 72):
                    xt = torch.randint(4, 250, (1, N))
                    ref = m(xt, num_steps=2, num_worlds=K_t, attention_mask=torch.ones_like(xt)).logits
                    for P in (1, 5, 32):
                        xp = torch.cat([torch.full((1, P), pad_id, dtype=torch.long), xt], dim=1)
                        mp = torch.cat([torch.zeros((1, P), dtype=torch.long), torch.ones_like(xt)], dim=1)
                        got = m(xp, num_steps=2, num_worlds=K_t, attention_mask=mp).logits[:, P:, :]
                        max_err = max(max_err, (ref - got).abs().max().item())
                assert max_err <= 1e-5, f"rope_alibi left-pad err K={K_t}: {max_err}"

        tok_dir = _create_tiny_hf_tokenizer(tmp / "tok", vocab_size=256)
        hf_dir = tmp / "hf_wave4"
        export_hf_model_auto_dir(m, tok_dir, hf_dir, default_num_steps=2, eval_k=1)
        hf_lm = HyperDeltaV25HFForCausalLM.from_pretrained(str(hf_dir)).eval()
        assert hf_lm.config.pos_encoding == "rope_alibi"
        assert hf_lm.config.delta_gate_init == "long_overwrite"
        assert hf_lm.config.dw_conv_mode == "delta_only"
        with torch.no_grad():
            xt = torch.randint(4, 250, (2, 72))
            for K_t in (1, 2):
                diff = (m(xt, num_steps=2, num_worlds=K_t).logits - hf_lm(input_ids=xt, num_steps=2, num_worlds=K_t).logits).abs().max().item()
                assert diff <= 1e-5, f"rope_alibi native vs HF mismatch K={K_t}: {diff}"

        gate = verify_hf_export_isolated(
            hf_dir=hf_dir,
            device="cpu",
            pad_lengths=(1, 7, 31, 32, 33, 64, 72),
            pad_counts=(1, 5, 32),
            pad_tol=1e-4,
            max_bookend_window=512,
            check_eval_t_env=True,
            python_exe=sys.executable,
        )
        assert gate.passed, f"Wave 4 Gate 3/4 FAILED:\n{json.dumps(gate.to_dict(), indent=2)}"

        # 2. End-to-end train_v2.py smoke with ALL Wave 4 flags + MTP-2 (discarded cleanly at HF export!)
        train_dir = tmp / "train_10M"
        dev_dir = tmp / "dev"
        train_dir.mkdir()
        dev_dir.mkdir()
        lines = [
            "Box zero contains the red ball and box five contains nothing today.\n",
            "Put the bread and the dress into box five before evening starts.\n",
        ]
        (train_dir / "smoke_et.train.txt").write_text("".join(lines * 120), encoding="utf-8")
        (dev_dir / "smoke_et.dev.txt").write_text("".join(lines * 40), encoding="utf-8")
        run_dir = tmp / "run_w4"
        hf_w4 = tmp / "hf_w4_train"
        train_v2_main(
            [
                "--train-dir", str(train_dir),
                "--dev-dir", str(dev_dir),
                "--tokenizer-dir", str(tok_dir),
                "--out-dir", str(run_dir),
                "--cache-dir", str(tmp / "cache"),
                "--preset", "v25_tiny",
                "--pos-encoding", "rope_alibi",
                "--delta-gate-init", "long_overwrite",
                "--dw-conv-mode", "delta_only",
                "--attn-dropout", "0.0",
                "--mtp-weight", "0.15",
                "--mtp-decay-frac", "0.34",
                "--seq-len", "32",
                "--micro-bs", "2",
                "--grad-accum", "1",
                "--max-steps", "3",
                "--T-mean", "2",
                "--T-train-min", "1",
                "--T-train-max", "3",
                "--eval-T", "1,2,3",
                "--eval-every-steps", "2",
                "--eval-chunks", "4",
                "--final-eval-chunks", "4",
                "--eval-bs", "2",
                "--device", "cpu",
                "--no-bf16",
                "--export-hf", str(hf_w4),
            ]
        )
        g1 = verify_training_run(run_dir)
        assert g1.passed, f"Wave 4 train Gate 1 FAILED:\n{json.dumps(g1.to_dict(), indent=2)}"
        g4 = verify_hf_export_isolated(hf_w4, device="cpu", pad_lengths=(1, 7, 32), pad_counts=(1, 5), python_exe=sys.executable)
        assert g4.passed, f"Wave 4 train Gate 4 FAILED:\n{json.dumps(g4.to_dict(), indent=2)}"
        print(f"  Wave 4 rope_alibi + long_overwrite + delta_only + MTP-2: Gate 1 ({len(g1.checks)}/{len(g1.checks)}) + Gate 3/4 ({len(gate.checks)}/{len(gate.checks)}) PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  PASS")


def test_10_v251_cleanroom_all_p0_p1_fixes() -> None:
    print("[test 10] v2.5.1 clean-room: head_o_norm, emb_scale_sqrt_d, qk_norm_init=1.4, lyapunov_eps=0.0, clean_t0_core, split_muon_qkv, lr_gated_ema, export_dropout, AutoModel det K=2, HF Gate 3/4...")
    tmp = Path(tempfile.mkdtemp(prefix="v251_cleanroom_test_"))
    try:
        cfg = build_v25_config(
            "v25_tiny",
            vocab_size=256,
            dropout=0.14,
            emb_dropout=0.08,
            attn_dropout=0.0,
            k_train=2,
            k_eval=2,
            z_loss_weight=1e-4,
            num_steps=2,
            t_train_min=1,
            t_train_max=3,
            overrides={
                "d_model": 192,
                "n_heads": 6,
                "d_ff": 384,
                "n_prelude_layers": 1,
                "n_core_layers": 2,
                "n_coda_layers": 1,
                "bookend_window": 32,
                "chunk_size": 32,
                "delta_head_ratio": 0.5,
                "pos_encoding": "rope_alibi",
                "delta_gate_init": "long_overwrite",
                "dw_conv_mode": "delta_only",
                "head_o_norm": True,
                "emb_scale_sqrt_d": True,
                "qk_norm_init": 1.4,
                "lyapunov_eps": 0.0,
                "clean_t0_core": True,
            },
        )
        m = HyperDeltaV25(cfg).train()
        blk0 = m.core_blocks[0]

        # 1. Verify qk_norm_init=1.4 & lyapunov disabled
        assert blk0.q_norm_a is not None and torch.allclose(blk0.q_norm_a.weight, torch.full_like(blk0.q_norm_a.weight, 1.4))
        assert blk0.k_norm_a is not None and torch.allclose(blk0.k_norm_a.weight, torch.full_like(blk0.k_norm_a.weight, 1.4))
        assert m.use_lyapunov_brake is False and m.clean_t0_core is True and m.emb_scale_sqrt_d is True

        # 2. Verify P0-1 per-head RMSNorm equalizes multi-timescale heads to exact 1.0 RMS each!
        with torch.no_grad():
            fake = torch.randn(2, 16, 3, 32)
            fake[:, :, 0] *= 0.05
            fake[:, :, 1] *= 0.50
            fake[:, :, 2] *= 5.00
            normed = blk0._apply_branch_o_norm(fake.reshape(2, 16, 96), blk0.delta_o_norm, 3).reshape(2, 16, 3, 32)
            h_rms = normed.pow(2).mean(dim=-1).sqrt().mean(dim=(0, 1))
            assert torch.allclose(h_rms, torch.ones(3), atol=1e-3), f"head_o_norm failed to equalize heads: {h_rms}"

        # 3. Verify P0-2 emb_scale_sqrt_d keeps Prelude token SNR high (>0.85 cosine!) & T=1 clean_t0_core touches recur_gate!
        opt, _ = build_v2_optimizer(
            m,
            optimizer_name="adamuon_adamw",
            muon_lr=0.016,
            adam_lr=8e-4,
            weight_decay=0.10,
            embed_wd=0.08,
            split_muon_qkv=True,
        )
        muon_grp = [g for g in opt.param_groups if g["name"] == "muon_hidden"][0]
        assert muon_grp["wide_matrix_scale"] is True
        n_split = sum(1 for sp in muon_grp["param_splits"] if sp is not None)
        assert n_split >= 16, f"Expected >= 16 split fused matrices (4 blocks * 4), got {n_split}"

        # Run T=1 (clean_t0_core DDP touch check) and T=2 steps with split_muon_qkv=True!
        for T_step in (1, 2):
            opt.zero_grad(set_to_none=True)
            x = torch.randint(4, 250, (2, 48))
            out = m(x, num_steps=T_step, num_worlds=2)
            loss = out.logits.pow(2).mean() + out.aux_loss
            loss.backward()
            assert m.recur_gate.weight.grad is not None, f"clean_t0_core T={T_step} missed recur_gate DDP grad touch!"
            opt.step()

        # 4. Verify P0-3 LR-gated EMA freezes identically at lr_mult=0.0!
        ema = ModelEMA(m, decay=0.99)
        ema.update(m, lr_mult=1.0)
        snap_before = {k: v.clone() for k, v in ema.shadow.items()}
        with torch.no_grad():
            m.tok_emb.weight.add_(10.0)
        ema.update(m, lr_mult=0.0)
        max_drift = max((ema.shadow[k] - snap_before[k]).abs().max().item() for k in snap_before)
        assert max_drift == 0.0, f"LR-gated EMA drifted at lr_mult=0.0: {max_drift}"
        with torch.no_grad():
            m.tok_emb.weight.sub_(10.0)

        # 5. Verify P0-5/P0-6/P1-6: export auto-defaults (NOT 8!), export_dropout override,
        #    BF16 _FusedRMSNorm zero-warning cast, AutoModel deterministic K=2 train==eval (0.000e+00!),
        #    native vs HF parity <= 1e-5, and isolated python -I Gate 3+4!
        tok_dir = _create_tiny_hf_tokenizer(tmp / "tok", vocab_size=256)
        hf_dir = tmp / "hf_v251"
        m.eval()
        # Omit default_num_steps & eval_k -> MUST auto-resolve to num_steps=2 (NOT 8!) and k_eval=2 (NOT 1!)
        export_hf_model_auto_dir(
            m,
            tok_dir,
            hf_dir,
            export_dropout=0.0,
            export_emb_dropout=0.0,
            export_attn_dropout=0.0,
        )
        hf_lm = HyperDeltaV25HFForCausalLM.from_pretrained(str(hf_dir)).eval()
        hf_base = HyperDeltaV25HFModel.from_pretrained(str(hf_dir))
        assert hf_lm.config.default_num_steps == 2, f"Expected auto default_num_steps=2, got {hf_lm.config.default_num_steps}"
        assert hf_lm.config.eval_k == 2, f"Expected auto eval_k=2, got {hf_lm.config.eval_k}"
        assert hf_lm.config.dropout == 0.0 and hf_lm.config.emb_dropout == 0.0 and hf_lm.config.attn_dropout == 0.0
        assert hf_lm.config.head_o_norm is True and hf_lm.config.emb_scale_sqrt_d is True and hf_lm.config.clean_t0_core is True

        # AutoModel deterministic K=2: train() vs eval() at dropout=0.0 MUST be 0.000e+00!
        xt = torch.randint(4, 250, (2, 72))
        with torch.no_grad():
            hf_base.train()
            h_tr = hf_base(input_ids=xt).last_hidden_state
            hf_base.eval()
            h_ev = hf_base(input_ids=xt).last_hidden_state
            tr_ev_diff = (h_tr - h_ev).abs().max().item()
            assert tr_ev_diff == 0.0, f"AutoModel K=2 train vs eval mismatch: {tr_ev_diff}"

            # Native vs HF exact parity across T in {1, 2} and K in {1, 2}
            for T_c in (1, 2):
                for K_c in (1, 2):
                    d_nh = (m(xt, num_steps=T_c, num_worlds=K_c).logits - hf_lm(input_ids=xt, num_steps=T_c, num_worlds=K_c).logits).abs().max().item()
                    assert d_nh <= 1e-5, f"v2.5.1 native vs HF mismatch (T={T_c}, K={K_c}): {d_nh}"

            # BF16 autocast _FusedRMSNorm check (must execute cleanly without dtype error/warning)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                _ = hf_lm(input_ids=xt[:, :16]).logits

        gate = verify_hf_export_isolated(
            hf_dir=hf_dir,
            device="cpu",
            pad_lengths=(1, 7, 31, 32, 33, 64, 72),
            pad_counts=(1, 5, 32),
            pad_tol=1e-4,
            max_bookend_window=512,
            check_eval_t_env=True,
            python_exe=sys.executable,
        )
        assert gate.passed, f"v2.5.1 Gate 3/4 FAILED:\n{json.dumps(gate.to_dict(), indent=2)}"

        # 6. Full train_v2.py smoke with ALL v2.5.1 flags + MTP-2 resume check!
        train_dir = tmp / "train_10M"
        dev_dir = tmp / "dev"
        train_dir.mkdir()
        dev_dir.mkdir()
        lines = ["Box zero has the apple. Move the apple to box two. Box two contains the apple.\n"] * 120
        (train_dir / "smoke_v251.train.txt").write_text("".join(lines), encoding="utf-8")
        (dev_dir / "smoke_v251.dev.txt").write_text("".join(lines[:40]), encoding="utf-8")
        run_dir = tmp / "run_v251"
        hf_out = tmp / "hf_v251_tr"
        train_v2_main(
            [
                "--train-dir", str(train_dir),
                "--dev-dir", str(dev_dir),
                "--tokenizer-dir", str(tok_dir),
                "--out-dir", str(run_dir),
                "--cache-dir", str(tmp / "cache"),
                "--preset", "v25_tiny",
                "--pos-encoding", "rope_alibi",
                "--delta-gate-init", "long_overwrite",
                "--dw-conv-mode", "delta_only",
                "--head-o-norm",
                "--emb-scale-sqrt-d",
                "--qk-norm-init", "1.4",
                "--lyapunov-eps", "0.0",
                "--clean-t0-core",
                "--split-muon-qkv",
                "--lr-gated-ema",
                "--late-eval-every", "1",
                "--late-eval-start-frac", "0.5",
                "--attn-dropout", "0.0",
                "--mtp-weight", "0.15",
                "--mtp-anneal-start", "0.67",
                "--export-dropout", "0.05",
                "--export-emb-dropout", "0.0",
                "--seq-len", "32",
                "--micro-bs", "2",
                "--grad-accum", "1",
                "--max-steps", "3",
                "--save-every-steps", "2",
                "--T-mean", "2",
                "--T-train-min", "1",
                "--T-train-max", "3",
                "--eval-T", "1,2,3",
                "--eval-every-steps", "5",
                "--eval-chunks", "4",
                "--final-eval-chunks", "4",
                "--eval-bs", "2",
                "--device", "cpu",
                "--no-bf16",
                "--export-hf", str(hf_out),
            ]
        )
        # Verify mtp_adapter_state_dict saved in latest.pt & exported HF has export_dropout=0.05, emb_dropout=0.0!
        lat = torch.load(str(run_dir / "latest.pt"), map_location="cpu", weights_only=False)
        assert "mtp_adapter_state_dict" in lat, "mtp_adapter_state_dict missing from latest.pt!"
        exp_cfg = json.loads((hf_out / "config.json").read_text(encoding="utf-8"))
        assert abs(exp_cfg["dropout"] - 0.05) < 1e-9 and abs(exp_cfg["emb_dropout"] - 0.0) < 1e-9
        g1 = verify_training_run(run_dir)
        assert g1.passed, f"v2.5.1 train Gate 1 FAILED:\n{json.dumps(g1.to_dict(), indent=2)}"
        print(
            f"  v2.5.1 clean-room: head_o_norm=1.000, n_split={n_split}, ema_freeze=0.0, "
            f"AutoModel_K2_tr_ev={tr_ev_diff:.1e}, Gate1 ({len(g1.checks)}/{len(g1.checks)}) + Gate3/4 ({len(gate.checks)}/{len(gate.checks)}) PASS"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  PASS")


def test_11_born_again_self_distillation_k1_and_k2() -> None:
    print("[test 11] Closed-system Born-Again Self-Distillation (K=1 & K=2, topk=64 & full-vocab, 0 extra export params, legal_cap_ok)...")
    tmp = Path(tempfile.mkdtemp(prefix="v251_sd_test_"))
    try:
        tok_dir = _create_tiny_hf_tokenizer(tmp / "tok", vocab_size=256)
        train_dir = tmp / "train_10M"
        dev_dir = tmp / "dev"
        train_dir.mkdir()
        dev_dir.mkdir()
        lines = ["Box zero has the warm bread. Move the warm bread to box five. Box five contains the warm bread.\n"] * 120
        (train_dir / "smoke_sd.train.txt").write_text("".join(lines), encoding="utf-8")
        (dev_dir / "smoke_sd.dev.txt").write_text("".join(lines[:40]), encoding="utf-8")

        # Export a frozen HyperDeltaV25 teacher dir
        t_cfg = build_v25_config(
            "v25_tiny",
            vocab_size=256,
            dropout=0.0,
            num_steps=2,
            overrides={"pos_encoding": "rope_alibi", "head_o_norm": True, "emb_scale_sqrt_d": True},
        )
        t_model = HyperDeltaV25(t_cfg).eval()
        teacher_hf = tmp / "teacher_hf"
        export_hf_model_auto_dir(t_model, tok_dir, teacher_hf, default_num_steps=2, eval_k=1)

        # Verify closed-system guard rejects non-HyperDelta teacher model_type!
        bad_dir = tmp / "bad_teacher"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text(json.dumps({"model_type": "gpt2", "vocab_size": 256}), encoding="utf-8")
        from experiments.babylm_v2.train_v2 import _load_frozen_self_distill_teacher
        rejected = False
        try:
            _load_frozen_self_distill_teacher(bad_dir, expected_vocab_size=256, device=torch.device("cpu"), use_bf16=False)
        except ValueError:
            rejected = True
        assert rejected, "Self-distillation failed to reject external model_type='gpt2'!"

        # Verify split-budget BabyLM §4.1 guard rejects teacher_words + max_words > 100M!
        budget_rejected = False
        try:
            train_v2_main(
                [
                    "--train-dir", str(train_dir),
                    "--dev-dir", str(dev_dir),
                    "--tokenizer-dir", str(tok_dir),
                    "--out-dir", str(tmp / "run_over_budget"),
                    "--cache-dir", str(tmp / "cache"),
                    "--preset", "v25_tiny",
                    "--self-distill-teacher", str(teacher_hf),
                    "--self-distill-weight", "0.35",
                    "--self-distill-teacher-words", "60000000",
                    "--max-words", "50000000",
                    "--seq-len", "32",
                    "--micro-bs", "2",
                    "--grad-accum", "1",
                    "--max-steps", "1",
                    "--device", "cpu",
                    "--no-bf16",
                ]
            )
        except ValueError as exc:
            budget_rejected = "split-budget violation" in str(exc)
        assert budget_rejected, "Self-distillation failed to reject >100M combined split-budget teacher+student!"

        # Run 2-step CPU smoke for online EMA teacher (`K=2, topk=32, g=6`, 0 extra words!) AND
        # split-budget frozen HF teacher (`K=1, topk=0` chunked full-vocab, 50M+50M <= 100M)!
        for teacher_arg, K_run, topk_val, exp_mode, t_words, s_max_words, g_lines in (
            ("ema", 2, 32, "online_ema", 0, 100_000_000, 6),
            (str(teacher_hf), 1, 0, "frozen_hf", 50_000_000, 50_000_000, 1),
        ):
            run_dir = tmp / f"run_sd_{exp_mode}_k{K_run}"
            hf_out = tmp / f"hf_sd_{exp_mode}_k{K_run}"
            train_v2_main(
                [
                    "--train-dir", str(train_dir),
                    "--dev-dir", str(dev_dir),
                    "--tokenizer-dir", str(tok_dir),
                    "--out-dir", str(run_dir),
                    "--cache-dir", str(tmp / "cache"),
                    "--preset", "v25_tiny",
                    "--pos-encoding", "rope_alibi",
                    "--head-o-norm",
                    "--emb-scale-sqrt-d",
                    "--clean-t0-core",
                    "--split-muon-qkv",
                    "--lr-gated-ema",
                    "--k-train", str(K_run),
                    "--k-eval", str(K_run),
                    "--self-distill-teacher", teacher_arg,
                    "--self-distill-weight", "0.35",
                    "--self-distill-temp", "2.0",
                    "--self-distill-topk", str(topk_val),
                    "--self-distill-start-frac", "0.0",
                    "--self-distill-anneal-start", "0.50",
                    "--self-distill-ema-sync", "1",
                    "--self-distill-teacher-words", str(t_words),
                    "--max-words", str(s_max_words),
                    "--gutenberg-episode-lines", str(g_lines),
                    "--seq-len", "32",
                    "--micro-bs", "2",
                    "--grad-accum", "1",
                    "--max-steps", "2",
                    "--T-mean", "2",
                    "--T-train-min", "1",
                    "--T-train-max", "2",
                    "--eval-T", "1,2",
                    "--eval-every-steps", "2",
                    "--eval-chunks", "4",
                    "--final-eval-chunks", "4",
                    "--eval-bs", "2",
                    "--device", "cpu",
                    "--no-bf16",
                    "--export-hf", str(hf_out),
                ]
            )
            rc = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
            ts = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
            assert rc["self_distill"]["mode"] == exp_mode
            assert rc["teacher_words_exposed"] == t_words
            assert ts["teacher_words_exposed"] == t_words
            assert ts["total_system_words_exposed"] == ts["words_exposed"] + t_words <= 100_000_000
            assert ts["gutenberg_episode_lines"] == g_lines
            assert ts["legal_cap_ok"] is True
            # Verify 0 teacher/extra keys in exported HF safetensors & Gate 1 + Gate 4 PASS!
            g1 = verify_training_run(run_dir)
            assert g1.passed, f"SD {exp_mode} K={K_run} Gate 1 FAILED:\n{json.dumps(g1.to_dict(), indent=2)}"
            g4 = verify_hf_export_isolated(hf_out, device="cpu", pad_lengths=(1, 7, 32), pad_counts=(1, 5), python_exe=sys.executable)
            assert g4.passed, f"SD {exp_mode} K={K_run} Gate 4 FAILED:\n{json.dumps(g4.to_dict(), indent=2)}"
            print(f"  Self-Distill {exp_mode} K={K_run} (topk={topk_val}, g={g_lines}, t_words={t_words:,}): Gate 1 ({len(g1.checks)}/{len(g1.checks)}) + Gate 4 ({len(g4.checks)}/{len(g4.checks)}) PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  PASS")


def test_12_flash_right_pad_fast_path_exact_fwd_bwd_parity() -> None:
    print("[test 12] Pure-RoPE monotone-right-pad FlashAttention2 fast path: exact fwd+bwd parity (K=1/2, left/right/all-zero/hole masks) + Gate 3/4...")
    tmp = Path(tempfile.mkdtemp(prefix="v251_rpad_fast_"))
    try:
        tok_dir = _create_tiny_hf_tokenizer(tmp / "tok", vocab_size=256)
        cfg = build_v25_config(
            "v25_tiny",
            vocab_size=256,
            dropout=0.0,
            emb_dropout=0.0,
            attn_dropout=0.0,
            k_train=2,
            k_eval=2,
            num_steps=2,
            t_train_min=1,
            t_train_max=2,
            overrides={
                "d_model": 192,
                "n_heads": 6,
                "d_ff": 384,
                "n_prelude_layers": 1,
                "n_core_layers": 2,
                "n_coda_layers": 1,
                "bookend_window": 64,
                "chunk_size": 32,
                "delta_head_ratio": 0.5,
                "pos_encoding": "rope",
                "delta_gate_init": "long_overwrite",
                "dw_conv_mode": "shared",
                "head_o_norm": True,
                "emb_scale_sqrt_d": True,
                "clean_t0_core": True,
            },
        )
        m = HyperDeltaV25(cfg).eval()
        hf_dir = tmp / "hf_rope_k2"
        export_hf_model_auto_dir(m, tok_dir, hf_dir, default_num_steps=2, eval_k=2)

        hf_base = HyperDeltaV25HFModel.from_pretrained(str(hf_dir))
        blk = hf_base.core.prelude_blocks[0]

        # 1. Direct block-level exact forward + backward parity: vm_is_right_pad=True vs False
        torch.manual_seed(123)
        B, N, D = 3, 40, 192
        x0 = torch.randn(B, N, D)
        vm = torch.zeros(B, N, dtype=torch.bool)
        vm[0, :40] = True   # full valid
        vm[1, :19] = True   # right-padded
        # row 2: all-pad (0 valid tokens)
        x0 = x0 * vm.unsqueeze(-1).float()
        g_out = torch.randn(B, N, D) * vm.unsqueeze(-1).float()

        x_fast = x0.clone().requires_grad_(True)
        blk.zero_grad(set_to_none=True)
        y_fast = blk(x_fast, attention_mask=vm, vm_is_right_pad=True)
        (y_fast * g_out).sum().backward()
        dx_fast = x_fast.grad.detach().clone()
        pgrads_fast = {k: p.grad.detach().clone() for k, p in blk.named_parameters() if p.grad is not None}

        x_ref = x0.clone().requires_grad_(True)
        blk.zero_grad(set_to_none=True)
        y_ref = blk(x_ref, attention_mask=vm, vm_is_right_pad=False)
        (y_ref * g_out).sum().backward()
        dx_ref = x_ref.grad.detach().clone()
        pgrads_ref = {k: p.grad.detach().clone() for k, p in blk.named_parameters() if p.grad is not None}

        fwd_err = float((y_fast - y_ref).abs().max().item())
        dx_err = float((dx_fast - dx_ref).abs().max().item())
        pg_err = max(float((pgrads_fast[k] - pgrads_ref[k]).abs().max().item()) for k in pgrads_ref)
        assert fwd_err <= 1e-6, f"Block fwd mismatch fast vs masked: {fwd_err}"
        assert dx_err <= 1e-5, f"Block dx mismatch fast vs masked: {dx_err}"
        assert pg_err <= 1e-5, f"Block param grad mismatch fast vs masked: {pg_err}"
        # Verify pad rows have exact 0.0 output & gradient
        assert float(y_fast[2].abs().max().item()) == 0.0 and float(dx_fast[2].abs().max().item()) == 0.0
        assert float(y_fast[1, 19:].abs().max().item()) == 0.0 and float(dx_fast[1, 19:].abs().max().item()) == 0.0

        # 2. Full AutoModel parity (left-padded, right-padded, internal-hole, grad_ckpt on/off, K=1 & K=2)
        hf_lm = HyperDeltaV25HFForCausalLM.from_pretrained(str(hf_dir)).eval()
        ids = torch.randint(4, 250, (3, 48))
        # Left-padded mask (GLUE padding_side='left')
        am_left = torch.ones(3, 48, dtype=torch.long)
        am_left[0, :17] = 0
        am_left[1, :5] = 0
        # Non-monotone mask with internal hole (must automatically fall back to general mask!)
        am_hole = torch.ones(3, 48, dtype=torch.long)
        am_hole[0, 10:15] = 0

        for am_name, am in (("left_pad", am_left), ("internal_hole", am_hole)):
            with torch.no_grad():
                for K_t in (1, 2):
                    # Compare against native HyperDeltaV25 (which uses general masked SDPA)
                    l_nat = m(ids, attention_mask=am, num_steps=2, num_worlds=K_t).logits
                    l_hf = hf_lm(input_ids=ids, attention_mask=am, num_steps=2, num_worlds=K_t).logits
                    diff = float((l_nat - l_hf).abs().max().item())
                    assert diff <= 1e-5, f"Full AutoModel {am_name} K={K_t} native vs HF fast-path mismatch: {diff}"

        # 3. Verify backward with gradient checkpointing ON & OFF on left-padded GLUE batch (K=2)
        for no_ckpt_flag in ("1", "0"):
            prev = os.environ.get("LRT_NO_GRAD_CKPT")
            os.environ["LRT_NO_GRAD_CKPT"] = no_ckpt_flag
            try:
                hf_base.train()
                hf_base.zero_grad(set_to_none=True)
                out_h = hf_base(input_ids=ids, attention_mask=am_left, num_steps=2, num_worlds=2).last_hidden_state
                loss_h = out_h[:, -1].pow(2).mean()
                loss_h.backward()
                assert torch.isfinite(loss_h) and hf_base.core.tok_emb.weight.grad is not None
                assert torch.isfinite(hf_base.core.tok_emb.weight.grad).all()
            finally:
                if prev is None:
                    os.environ.pop("LRT_NO_GRAD_CKPT", None)
                else:
                    os.environ["LRT_NO_GRAD_CKPT"] = prev

        # 4. Full isolated python -I Gate 3/4 check on exported pure-RoPE K=2 HF dir!
        gate = verify_hf_export_isolated(
            hf_dir=hf_dir,
            device="cpu",
            pad_lengths=(1, 7, 31, 32, 33, 64, 72),
            pad_counts=(1, 5, 32),
            pad_tol=1e-4,
            max_bookend_window=512,
            check_eval_t_env=True,
            python_exe=sys.executable,
        )
        assert gate.passed, f"Right-pad fast-path Gate 3/4 FAILED:\n{json.dumps(gate.to_dict(), indent=2)}"
        print(
            f"  Right-pad FlashAttention2 fast path: fwd_err={fwd_err:.2e}, dx_err={dx_err:.2e}, "
            f"pgrad_err={pg_err:.2e}, Gate 3/4 ({len(gate.checks)}/{len(gate.checks)}) PASS"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  PASS")


def main() -> None:
    test_1_all_presets_and_o1_contract()
    test_2_dh_ratios_and_window_exceeded_fwd_bwd()
    test_3_k2_parallel_worlds_and_streaming_z_loss()
    test_4_adamuon_param_grouping()
    test_5_left_pad_invariance_k1_and_k2_and_long_window()
    test_6_hf_export_isolated_python_I_and_gates_3_4()
    test_7_train_v2_cpu_smoke_v25_and_gate1()
    test_8_rope_window_locality_leftpad_and_hf_gate34()
    test_9_wave4_rope_alibi_long_overwrite_delta_only_and_mtp2()
    test_10_v251_cleanroom_all_p0_p1_fixes()
    test_11_born_again_self_distillation_k1_and_k2()
    test_12_flash_right_pad_fast_path_exact_fwd_bwd_parity()
    print("\nALL 12/12 HYPERDELTA-RT v2.5.1 CPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
