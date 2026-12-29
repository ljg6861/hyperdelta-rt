"""15-second CPU check:
1. LM `s42` `delta_t` & autonomous Lyapunov `delta_sq(0.15)` zero-retraining check (completing 5/5 domains!).
2. Exact Step-0 Coda Branch A vs Branch B activation & gradient imbalance BEFORE vs AFTER `attn_o_norm`,
   AND exact Step-0 H-DeltaScan retention/eigenvalue spectrum BEFORE vs AFTER Multi-Timescale Spectral Init.
"""
from __future__ import annotations

import functools
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

print = functools.partial(print, flush=True)
torch.set_num_threads(8)

from scripts.benchmark_protocol import load_protocol_splits
from scripts.run_hyper_delta_v22 import build_hyper_delta_v22_model
from src.common import IGNORE_INDEX, ModelConfig, seed_everything
from src.models.delta_workspace_rt import _FusedRMSNorm, _unit_sphere_rms
from src.models.hyper_delta_v22 import HyperDeltaV22

CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"


@torch.no_grad()
def check_lm_lyapunov():
    print("=" * 100)
    print("  [1] LM s42 (ID-256 & OOD-512) AUTONOMOUS LYAPUNOV GATE ZERO-RETRAINING CHECK (5/5 DOMAINS)")
    print("=" * 100)
    lm = load_protocol_splits("language_modeling", seed=42, dataset_overrides={"max_train_chunks": 16, "max_val_chunks": 8, "max_test_chunks": 8, "max_ood_chunks": 8})
    blob = torch.load(CKPT_DIR / "gen4_hdv22_language_modeling_hyper_delta_v22_lr3e-03_s42.pt", map_location="cpu", weights_only=False)
    model = HyperDeltaV22(ModelConfig(**blob["model_config"]))
    model.load_state_dict(blob["state_dict"], strict=True)
    model.eval()

    for sp_name, ds in [("ID-256", lm.id_test), ("OOD-512", next(iter(lm.ood_tests.values())))]:
        recs = ds.records[:4]
        inp = torch.tensor([r.input_ids for r in recs], dtype=torch.long)
        lbl = torch.tensor([r.labels for r in recs], dtype=torch.long)
        msk = torch.ones_like(inp, dtype=torch.bool)
        B, N = inp.shape
        D = model.config.d_model
        inv_sqrt_d = 1.0 / math.sqrt(D)
        emb = model.tok_emb(inp)
        x, _ = model.prelude(emb, is_causal=True, attention_mask=msk)
        x = model.prelude_norm(x)
        x_anc = model.h_delta_scan.compute_anchor(x)
        cc = model.workspace.precompute_causal_constants(N, x.device, x.dtype)

        def eval_mode(eps: float, power: int):
            h, W_state, W0_step = model._init_parallel_worlds(x, None, K=1)
            ppls = {}
            deltas = {}
            for step in range(1, 17):
                u_mem, s, _ = model.h_delta_scan(h, x_anc, attention_mask=msk, precomputed_anc=x_anc)
                h_mid = h + u_mem
                u_ws, W_next, _ = model.workspace(h_mid, W_state, W0_step, surprise=s, attention_mask=msk, causal_consts=cc, step_idx=step - 1)
                fi = h_mid + u_ws
                u_prop = _unit_sphere_rms(fi + model.token_ffn(model.fusion_norm(fi)), eps=model.norm_eps)
                g = torch.sigmoid(model.surprise_gate(torch.cat([model.gate_norm(h), s.unsqueeze(-1)], dim=-1)))
                delta_t = (u_prop.float() - h.float()).norm(dim=-1, keepdim=True) * inv_sqrt_d
                if eps > 0.0:
                    dp = delta_t.pow(power)
                    g = g * (dp / (dp + eps ** power)).to(g.dtype)
                h = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=model.norm_eps)
                W_state = W_next
                if step in (1, 4, 8, 16):
                    deltas[step] = float(delta_t.mean().item())
                if step in (8, 16):
                    ch, _ = model._run_coda_normed(h, attention_mask=msk)
                    L = model._apply_softcap(model.lm_head(ch))
                    loss = float(F.cross_entropy(L.reshape(-1, L.size(-1)), lbl.reshape(-1), ignore_index=IGNORE_INDEX).item())
                    ppls[step] = math.exp(loss)
            return ppls, deltas

        p0, d0 = eval_mode(0.0, 2)
        p10, _ = eval_mode(0.10, 2)
        p15, _ = eval_mode(0.15, 2)
        print(f"  {sp_name:8s} (K=1, 4 seqs): delta_t=" + " ".join(f"T{t}:{d0[t]:.3f}" for t in (1, 4, 8, 16)))
        print(f"    Base        : T8={p0[8]:.3f}  T16={p0[16]:.3f}")
        print(f"    delta_sq.10 : T8={p10[8]:.3f}  T16={p10[16]:.3f}")
        print(f"    delta_sq.15 : T8={p15[8]:.3f}  T16={p15[16]:.3f}")


def check_step0_imbalances():
    print("\n" + "=" * 100)
    print("  [2] STEP-0 CODA BRANCH A/B IMBALANCE & H-DELTASCAN SPECTRAL RETENTION VERIFICATION")
    print("=" * 100)
    s5 = load_protocol_splits("s5_group", seed=42, dataset_overrides={"n_train": 64, "n_val": 16, "n_test": 16, "n_ood": 16})
    recs = s5.train.records[:16]
    Lmax = max(len(r.input_ids) for r in recs)
    inp = torch.full((16, Lmax), 0, dtype=torch.long)
    lbl = torch.full((16, Lmax), IGNORE_INDEX, dtype=torch.long)
    msk = torch.zeros((16, Lmax), dtype=torch.bool)
    for i, r in enumerate(recs):
        L = len(r.input_ids)
        inp[i, :L] = torch.tensor(r.input_ids)
        lbl[i, :L] = torch.tensor(r.labels)
        msk[i, :L] = True

    for name, add_norm_a, spectral in [
        ("v2.2 Current Init (homogeneous a=2,b=0; no norm_a)", False, False),
        ("v2.2 + Branch-A RMSNorm + Spectral (a,b) Init     ", True, True),
    ]:
        seed_everything(42)
        model, _ = build_hyper_delta_v22_model("s5_group", s5.task_spec, tier="3m", T_train=8, randomize_depth=False)
        if spectral:
            with torch.no_grad():
                H = model.h_delta_scan.n_heads
                model.h_delta_scan.gate_proj.bias[:H].copy_(torch.linspace(1.0, 4.5, H))
                model.h_delta_scan.gate_proj.bias[H:].copy_(torch.linspace(-0.8, 1.6, H))
        if add_norm_a:
            orig_fwd_a = model.coda._forward_branch_a
            norm_a = _FusedRMSNorm(model.coda.d_attn, eps=model.norm_eps)
            def wrapped_a(x_in, causal, vm):
                out_a, fl = orig_fwd_a(x_in, causal, vm)
                return norm_a(out_a), fl
            model.coda._forward_branch_a = wrapped_a

        # Measure actual forward Branch A vs Branch B RMS
        captured = {}
        def hook_o(mod, args):
            m = args[0]
            captured["rms_a"] = float(m[..., : model.coda.d_attn].pow(2).mean().sqrt().item())
            captured["rms_b"] = float(m[..., model.coda.d_attn :].pow(2).mean().sqrt().item())
        hd = model.coda.o_proj.register_forward_pre_hook(hook_o)

        model.train()
        out = model(inp, num_steps=8, attention_mask=msk)
        L = out.logits.float()
        loss = F.cross_entropy(L.reshape(-1, L.size(-1)), lbl.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        hd.remove()

        # Check effective retention over L=12 & eigenvalue spectrum at step 0
        with torch.no_grad():
            a0 = torch.sigmoid(model.h_delta_scan.gate_proj.bias[:4])
            b0 = 2.0 * torch.sigmoid(model.h_delta_scan.gate_proj.bias[4:])
            a12 = [round(x ** 12, 3) for x in a0.tolist()]
            lam = [round(1.0 - x, 3) for x in b0.tolist()]
        ga_v = float(model.coda.v_a.weight.grad.norm().item())
        gb_qkv = float(model.coda.delta_qkv_proj.weight.grad.norm().item())
        ga_o = float(model.coda.o_proj.weight.grad[:, : model.coda.d_attn].norm().item())
        gb_o = float(model.coda.o_proj.weight.grad[:, model.coda.d_attn :].norm().item())
        print(f"\n  >> {name}")
        print(f"     Coda RMS(out_a)={captured['rms_a']:.4f} vs RMS(out_b)={captured['rms_b']:.4f} (ratio B/A = {captured['rms_b']/max(1e-9,captured['rms_a']):.1f}x)")
        print(f"     Coda grad ||dWo_A||={ga_o:.4f} vs ||dWo_B||={gb_o:.4f} (ratio B/A = {gb_o/max(1e-9,ga_o):.1f}x) | ||dv_a||={ga_v:.4f} vs ||dqkv_b||={gb_qkv:.4f}")
        print(f"     Core HDS alpha^12={a12} | Householder eig (1-beta)={lam}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    check_lm_lyapunov()
    check_step0_imbalances()
    print(f"\nDone in {time.perf_counter() - t0:.1f}s")
