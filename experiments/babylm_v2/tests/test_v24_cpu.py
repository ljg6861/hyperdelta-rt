"""Comprehensive CPU-only (`CUDA_VISIBLE_DEVICES=-1`) unit tests for HyperDelta-RT v2.4.

Covers:
1. Forward + backward for `dh in {64, 96, 128}` (including odd causal `H=3, dh=128`).
2. `triton_h_deltascan_v24` exact analytical Chunk-WY vs token-by-token recurrence parity (`dh=64, 96, 128`).
3. Parallel worlds `K in {1, 2}` + checkpointed streaming LMHead + PaLM/Gemma logit `z_loss`.
4. `bookend_window` sliding window (`N > W`) + independent `emb_dropout` / `attn_dropout`.
5. Exact left-padding invariance `<= 1e-5` across `N in {1, 7, 31, 32, 33, 64}` for `K=1` & `K=2`.
6. 1:1 `state_dict` compatibility between `HyperDeltaV23` and `HyperDeltaV24`.
7. Isolated `python -I` standalone HF export round-trip (`AutoModel` no-`.logits`, `LRT_EVAL_T`,
   `LRT_NO_GRAD_CKPT=1`, exact native-to-HF logit parity, and `@verifier` `verify_hf_export_isolated`).
8. End-to-end `train_v2.py --device cpu --max-steps 3` smoke test (AdaMuon + WSD->0 + EMA + SWA +
   `curriculum_dataset.py` + word-level dev PPL/BPB + HF export + `@verifier` Gate 1 & Gate 4!).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Enforce strict CPU-only execution (0 MB local GPU VRAM!)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from src.common import ModelConfig, seed_everything
from src.metrics import count_params
from src.models.hyper_delta_v23 import HyperDeltaV23
from src.models.hyper_delta_v24 import HyperDeltaV24, V24_PRESETS, build_v24_config
from experiments.babylm_v2.hf_export_v2 import (
    HyperDeltaV24HFForCausalLM,
    export_hf_model_v24_dir,
)
from experiments.babylm_v2.models.triton_h_deltascan_v24 import verify_triton_v24_parity
from experiments.babylm_v2.eval.verify_compliance import (
    verify_hf_export_isolated,
    verify_training_run,
)


def _make_tiny_unigram_tokenizer(tok_dir: Path, corpus_lines: list[str], vocab_size: int = 160) -> Path:
    """Create a real HF PreTrainedTokenizerFast Unigram tokenizer with auto-BOS & Metaspace."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    tok_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.Unigram())
    tok.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    tok.pre_tokenizer = pre_tokenizers.Split("▁", behavior="merged_with_next")
    tok.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(content=" ", left=1)]
    )
    trainer = trainers.UnigramTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        unk_token="<|unk|>",
    )
    tok.train_from_iterator(corpus_lines, trainer=trainer)
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")
    tok.post_processor = processors.TemplateProcessing(
        single="<|bos|>:0 $A:0",
        pair="<|bos|>:0 $A:0 <|eos|>:0 $B:0",
        special_tokens=[("<|bos|>", bos_id), ("<|eos|>", eos_id)],
    )

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
    )
    hf_tok.save_pretrained(str(tok_dir))
    return tok_dir


def test_v24_head_dims_and_odd_heads() -> None:
    seed_everything(101)
    cases = [
        ("dh64_even", 128, 2, 64, 64, 2),
        ("dh96_even", 192, 2, 96, 96, 2),
        ("dh128_even", 256, 2, 128, 128, 2),
        ("dh128_odd_H3", 384, 3, 128, 128, 2),
    ]
    for label, d, H, dh, d_w, n_ws in cases:
        cfg = ModelConfig(
            vocab_size=128,
            d_model=d,
            n_heads=H,
            d_ff=256,
            max_seq_len=256,
            dropout=0.10,
            is_causal=True,
            pad_token_id=2,
            num_steps=2,
            extra={
                "k_train": 1,
                "k_eval": 1,
                "d_w": d_w,
                "n_ws_heads": n_ws,
                "m_slots": 4,
                "bookend_window": 32,
                "ws_block_size": 16,
                "chunk_size": 32,
                "fixed_ws_block_size": True,
                "coda_mode": "hybrid_alibi_delta",
                "randomize_depth": False,
                "gradient_checkpointing": False,
                "emb_dropout": 0.15,
                "attn_dropout": 0.05,
                "z_loss_weight": 1e-4,
            },
        )
        m = HyperDeltaV24(cfg).train()
        x = torch.randint(4, 128, (2, 40), dtype=torch.long)
        y = torch.randint(4, 128, (2, 40), dtype=torch.long)
        out = m(x, num_steps=2)
        assert out.logits.shape == (2, 40, 128), f"{label}: bad logits shape"
        assert torch.isfinite(out.logits).all(), f"{label}: non-finite logits"
        assert out.aux_loss is not None and float(out.aux_loss.item()) > 0.0, f"{label}: missing z_loss"
        assert out.metrics["head_dim"] == dh, f"{label}: head_dim mismatch"
        assert out.metrics["end_to_end_linear_n"] is True
        loss = F.cross_entropy(out.logits.reshape(-1, 128), y.reshape(-1)) + out.aux_loss
        loss.backward()
        for name, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"{label}: None grad on {name}"
                assert torch.isfinite(p.grad).all(), f"{label}: non-finite grad on {name}"
    print("[PASS] test_v24_head_dims_and_odd_heads (dh=64, 96, 128 + odd H=3)")


def test_v24_triton_ref_parity_dh64_96_128() -> None:
    res = verify_triton_v24_parity(dh_list=(64, 96, 128), seq_len=137, chunk_size=64, device=torch.device("cpu"))
    for dh, stats in res.items():
        for k, v in stats.items():
            if k == "used_triton":
                continue
            assert v < 1e-4, f"dh={dh} parity failure on {k}: {v:.3e}"
    print(
        "[PASS] test_v24_triton_ref_parity_dh64_96_128 "
        + ", ".join(f"dh={d}: max_o={s['max_err_o']:.2e}, max_dq={s['max_err_dq']:.2e}" for d, s in res.items())
    )


def test_v24_parallel_worlds_and_checkpointed_streaming_z_loss() -> None:
    seed_everything(202)
    for K in (1, 2):
        cfg = build_v24_config(
            "tiny",
            vocab_size=128,
            dropout=0.10,
            emb_dropout=0.12,
            attn_dropout=0.08,
            z_loss_weight=1e-4,
            k_train=K,
            k_eval=K,
            num_steps=2,
            gradient_checkpointing=True,
            overrides={
                "bookend_window": 32,
                "stream_vocab_threshold": 64,  # force checkpointed streaming chunk loop on CPU!
                "stream_tok_chunk": 16,
            },
        )
        m = HyperDeltaV24(cfg).train()
        assert abs(m.emb_drop.p - 0.12) < 1e-9  # type: ignore[union-attr]
        assert abs(m.prelude.attn.dropout_p - 0.08) < 1e-9
        assert abs(m.workspace.dropout_p - 0.08) < 1e-9  # type: ignore[union-attr]
        assert abs(m.coda.dropout_p - 0.08) < 1e-9  # type: ignore[union-attr]

        x = torch.randint(4, 128, (2, 40), dtype=torch.long)
        y = torch.randint(4, 128, (2, 40), dtype=torch.long)
        out = m(x, num_steps=2, num_worlds=K)
        assert out.logits.shape == (2, 40, 128)
        assert out.aux_loss is not None and float(out.aux_loss.item()) > 0.0
        assert out.metrics["z_loss"] > 0.0
        loss = F.cross_entropy(out.logits.reshape(-1, 128), y.reshape(-1)) + out.aux_loss
        loss.backward()
        assert m.tok_emb.weight.grad is not None and torch.isfinite(m.tok_emb.weight.grad).all()
        if K == 2:
            assert m.branch_h_1 is not None and m.branch_h_1.weight.grad is not None
            assert m.branch_w_1 is not None and m.branch_w_1.weight.grad is not None

        # Eval mode must return aux_loss=None
        m.eval()
        with torch.no_grad():
            out_ev = m(x, num_steps=2, num_worlds=K)
        assert out_ev.aux_loss is None
        assert torch.isfinite(out_ev.logits).all()
    print("[PASS] test_v24_parallel_worlds_and_checkpointed_streaming_z_loss (K=1 & K=2)")


def test_v24_v23_state_dict_parity() -> None:
    seed_everything(303)
    cfg = build_v24_config("tiny", vocab_size=128, dropout=0.0, z_loss_weight=0.0, k_train=1, k_eval=1, num_steps=2)
    m23 = HyperDeltaV23(cfg).eval()
    m24 = HyperDeltaV24(cfg).eval()
    assert set(m23.state_dict().keys()) == set(m24.state_dict().keys()), "state_dict keys diverged from v2.3!"
    m24.load_state_dict(m23.state_dict(), strict=True)
    x = torch.randint(4, 128, (2, 37), dtype=torch.long)
    with torch.no_grad():
        l23 = m23(x, num_steps=3).logits
        l24 = m24(x, num_steps=3).logits
    diff = float((l23 - l24).abs().max().item())
    assert diff <= 1e-5, f"v2.3 vs v2.4 parity diff={diff:.3e}"
    print(f"[PASS] test_v24_v23_state_dict_parity (max_abs_diff={diff:.3e})")


def test_v24_left_pad_invariance_k1_and_k2() -> None:
    seed_everything(404)
    for label, K, d, H in (("K1_dh32", 1, 128, 4), ("K2_dh32", 2, 128, 4), ("K1_odd_dh128", 1, 384, 3)):
        cfg = build_v24_config(
            "tiny",
            vocab_size=128,
            dropout=0.0,
            z_loss_weight=0.0,
            k_train=K,
            k_eval=K,
            num_steps=2,
            overrides={"d_model": d, "n_heads": H, "bookend_window": 32, "ws_block_size": 16, "chunk_size": 32},
        )
        m = HyperDeltaV24(cfg).eval()
        worst = 0.0
        with torch.no_grad():
            for N in (1, 7, 31, 32, 33, 64):
                x = torch.randint(4, 128, (1, N), dtype=torch.long)
                ref = m(x, num_steps=2, attention_mask=torch.ones_like(x)).logits[0]
                for P in (1, 5, 32):
                    xp = torch.cat([torch.full((1, P), 2, dtype=torch.long), x], dim=1)
                    mp = torch.cat([torch.zeros((1, P), dtype=torch.long), torch.ones((1, N), dtype=torch.long)], dim=1)
                    got = m(xp, num_steps=2, attention_mask=mp).logits[0, P:]
                    worst = max(worst, float((got - ref).abs().max().item()))
        assert worst <= 1e-5, f"{label} left-pad invariance exceeded 1e-5: {worst:.3e}"
    print("[PASS] test_v24_left_pad_invariance_k1_and_k2 (all <= 1e-5)")


def test_hf_export_isolated_python_I_and_env_overrides() -> None:
    seed_everything(505)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        sample_lines = [
            "Arthur placed the bars of chocolate on the counter.",
            "The dog runs fast in the bright sunny park.",
            "She put the shiny red book on the wooden table.",
            "Is the cat sleeping or is the cat playing today?",
            "Finally Maria sat down with a warm cup of tea.",
            "She wound up talking about the old mystery story.",
        ] * 25
        tok_dir = _make_tiny_unigram_tokenizer(tmp_p / "tok", sample_lines, vocab_size=160)
        from transformers import PreTrainedTokenizerFast

        tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
        V = len(tok)

        cfg = build_v24_config(
            "tiny",
            vocab_size=V,
            pad_token_id=int(tok.pad_token_id),
            dropout=0.0,
            z_loss_weight=0.0,
            k_train=1,
            k_eval=1,
            num_steps=2,
            overrides={"d_model": 192, "n_heads": 2, "bookend_window": 64, "ws_block_size": 16, "chunk_size": 32},
        )
        native = HyperDeltaV24(cfg).eval()
        hf_dir = export_hf_model_v24_dir(
            ckpt_path=native,
            tokenizer_dir=tok_dir,
            out_dir=tmp_p / "hf_v24",
            default_num_steps=3,
            eval_k=1,
        )

        # Native vs HF exact numeric parity
        hf_lm = HyperDeltaV24HFForCausalLM.from_pretrained(str(hf_dir)).eval()
        x = torch.randint(4, V, (2, 29), dtype=torch.long)
        with torch.no_grad():
            l_nat = native(x, num_steps=3).logits
            l_hf = hf_lm(input_ids=x, attention_mask=torch.ones_like(x)).logits
        diff = float((l_nat - l_hf).abs().max().item())
        assert diff <= 1e-5, f"Native vs HF export parity diff={diff:.3e}"

        # Run @verifier's official isolated `python -I` HF export gate!
        gate = verify_hf_export_isolated(
            hf_dir,
            device="cpu",
            pad_lengths=(1, 7, 31, 32, 33, 64),
            pad_counts=(1, 5, 32),
            pad_tol=1e-4,
            max_bookend_window=512,
            check_eval_t_env=True,
            python_exe=sys.executable,
        )
        assert gate.passed, f"verify_hf_export_isolated FAILED:\n{json.dumps(gate.to_dict(), indent=2)}"

        # Also test LRT_NO_GRAD_CKPT=1 in isolated `python -I` during training forward+backward!
        probe = (
            "import os, sys, torch; "
            "os.environ['LRT_NO_GRAD_CKPT'] = '1'; "
            "from transformers import AutoModel, AutoModelForCausalLM; "
            "d = sys.argv[1]; "
            "m = AutoModel.from_pretrained(d, trust_remote_code=True).train(); "
            "assert not hasattr(m, 'logits'); "
            "x = torch.randint(4, m.config.vocab_size, (2, 12)); "
            "out = m(input_ids=x, attention_mask=torch.ones_like(x)); "
            "assert not hasattr(out, 'logits'); "
            "out.last_hidden_state.pow(2).mean().backward(); "
            "assert m.core.tok_emb.weight.grad is not None; "
            "print('OK_NO_GRAD_CKPT')"
        )
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [sys.executable, "-I", "-c", probe, str(hf_dir.resolve())],
            cwd=str(tmp_p),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0 and "OK_NO_GRAD_CKPT" in proc.stdout, (
            f"Isolated LRT_NO_GRAD_CKPT probe failed:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}"
        )
    print(f"[PASS] test_hf_export_isolated_python_I_and_env_overrides (native/HF diff={diff:.3e}, @verifier Gate 3+4 PASS!)")


def test_train_v2_cpu_smoke_and_compliance_gate() -> None:
    seed_everything(606)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        train_dir = tmp_p / "train_smoke"
        dev_dir = tmp_p / "dev_smoke"
        train_dir.mkdir()
        dev_dir.mkdir()

        base_tr = [
            "Arthur placed the bars of chocolate on the wooden counter.",
            "The small dog runs fast through the sunny green garden.",
            "She asked whether the red apple was inside box one or box two.",
            "Finally Maria sat down with a warm cup of tea and a book.",
            "Child said hello and parent replied with a cheerful smile.",
            "The old train moved quietly across the long river bridge.",
        ]
        base_dv = [
            "A curious cat watched the birds sitting near the bright window.",
            "Tom carried the heavy box upstairs before dinner started.",
            "Can the children find the missing blue ball behind the chair?",
            "They opened the envelope and read the short friendly letter.",
        ]
        # Distinct synthetic train vs dev text files (non-official names so SHA-256 check doesn't compare against real train_10M)
        (train_dir / "smoke_dialogue.train.txt").write_text("\n".join(base_tr * 60) + "\n", encoding="utf-8")
        (train_dir / "smoke_wiki.train.txt").write_text(
            "\n".join(["= = = Topic = = ="] + [s + " Today." for s in base_tr] * 50) + "\n", encoding="utf-8"
        )
        (dev_dir / "smoke_dialogue.dev").write_text("\n".join(base_dv * 40) + "\n", encoding="utf-8")
        (dev_dir / "smoke_wiki.dev").write_text("\n".join([s + " Indeed." for s in base_dv] * 40) + "\n", encoding="utf-8")

        tok_dir = _make_tiny_unigram_tokenizer(tmp_p / "tok_smoke", base_tr * 20, vocab_size=160)
        run_dir = tmp_p / "run_smoke"
        hf_out = tmp_p / "hf_smoke"

        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "babylm_v2" / "train_v2.py"),
            "--train-dir",
            str(train_dir),
            "--dev-dir",
            str(dev_dir),
            "--tokenizer-dir",
            str(tok_dir),
            "--out-dir",
            str(run_dir),
            "--preset",
            "tiny",
            "--optimizer",
            "adamuon_adamw",
            "--lr-schedule",
            "wsd",
            "--wsd-decay-frac",
            "0.4",
            "--min-lr-ratio",
            "0.0",
            "--ema",
            "0.95",
            "--swa-tail-frac",
            "0.5",
            "--swa-every-steps",
            "1",
            "--dropout",
            "0.10",
            "--emb-dropout",
            "0.10",
            "--attn-dropout",
            "0.10",
            "--z-loss-weight",
            "1e-4",
            "--emb-weight-decay",
            "0.0",
            "--seq-len",
            "32",
            "--micro-bs",
            "2",
            "--grad-accum",
            "1",
            "--max-steps",
            "3",
            "--T-mean",
            "2",
            "--T-train-min",
            "1",
            "--T-train-max",
            "2",
            "--eval-T",
            "1,2",
            "--eval-every-steps",
            "2",
            "--eval-chunks",
            "4",
            "--final-eval-chunks",
            "4",
            "--eval-bs",
            "2",
            "--log-every",
            "1",
            "--save-every-steps",
            "2",
            "--curriculum-mode",
            "domain_curriculum_within_epoch",
            "--device",
            "cpu",
            "--export-hf",
            str(hf_out),
        ]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"train_v2.py smoke test failed!\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

        for req in ("best.pt", "best_ema.pt", "final.pt", "final_ema.pt", "final_swa.pt", "run_config.json", "train_summary.json"):
            assert (run_dir / req).exists(), f"Missing expected artifact: {req}"

        summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
        assert summary["legal_cap_ok"] is True
        assert summary["step"] == 3
        assert "dev_ppl_by_T" in summary and "dev_word_ppl_by_T" in summary and "dev_bpb_by_T" in summary
        assert set(summary["candidates_eval"].keys()) >= {"final_raw", "final_ema", "final_swa", "best_raw", "best_ema"}

        # Run @verifier's Gate 1 (training manifest & progress) + Gate 3/4 (isolated HF export)!
        g1 = verify_training_run(run_dir)
        assert g1.passed, f"verify_training_run FAILED:\n{json.dumps(g1.to_dict(), indent=2)}"
        g4 = verify_hf_export_isolated(
            hf_out,
            device="cpu",
            pad_lengths=(1, 7, 31, 32, 33),
            pad_counts=(1, 5, 32),
            pad_tol=1e-4,
            max_bookend_window=512,
            check_eval_t_env=True,
            python_exe=sys.executable,
        )
        assert g4.passed, f"verify_hf_export_isolated on train_v2 export FAILED:\n{json.dumps(g4.to_dict(), indent=2)}"
    print("[PASS] test_train_v2_cpu_smoke_and_compliance_gate (3 steps + EMA + SWA + HF export + @verifier Gate 1 & 4 PASS!)")


def main() -> None:
    test_v24_head_dims_and_odd_heads()
    test_v24_triton_ref_parity_dh64_96_128()
    test_v24_parallel_worlds_and_checkpointed_streaming_z_loss()
    test_v24_v23_state_dict_parity()
    test_v24_left_pad_invariance_k1_and_k2()
    test_hf_export_isolated_python_I_and_env_overrides()
    test_train_v2_cpu_smoke_and_compliance_gate()
    print("\nALL 7 HyperDelta-RT v2.4 CPU UNIT TESTS + COMPLIANCE GATES PASSED 100%!")


if __name__ == "__main__":
    main()
