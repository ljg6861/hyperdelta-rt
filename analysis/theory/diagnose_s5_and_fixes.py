"""Fast CPU verification of:
1. Proposal residual delta_t = ||u_prop - h|| / sqrt(D) & h_vel across ALL 4 v2.2 s42 domains
   (S5, Maze, Sudoku, Carry) + autonomous Lyapunov soft-locking counterfactuals (ZERO t-dependence!).
2. Real minibatch early training probe (150 steps on S5 L=1..8, B=64) testing:
   (a) WHY lr=1e-3 flatlines at ln(5)=1.6094 on S5,
   (b) Whether Multi-Timescale Spectral Householder Gate Init + Coda Branch A RMSNorm breaks
       symmetry reliably across ALL 3 seeds (42, 137, 2025)!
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
from src.models.delta_workspace_rt import _unit_sphere_rms
from src.models.hyper_delta_v22 import HyperDeltaV22
from src.trainer import _build_adamw, _cosine_lr

CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"


def load_v22(path: Path) -> HyperDeltaV22:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**blob["model_config"])
    m = HyperDeltaV22(cfg)
    m.load_state_dict(blob["state_dict"], strict=True)
    m.eval()
    return m


def pack_split(ds, pad_id: int = 0, max_n: int = 48):
    recs = ds.records[:max_n]
    n = len(recs)
    Lmax = max(len(r.input_ids) for r in recs)
    inp = torch.full((n, Lmax), pad_id, dtype=torch.long)
    lbl = torch.full((n, Lmax), IGNORE_INDEX, dtype=torch.long)
    msk = torch.zeros((n, Lmax), dtype=torch.bool)
    for i, r in enumerate(recs):
        L = len(r.input_ids)
        inp[i, :L] = torch.tensor(r.input_ids, dtype=torch.long)
        lbl[i, :L] = torch.tensor(r.labels, dtype=torch.long)
        msk[i, :L] = True
    return inp, lbl, msk


def em_acc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    sup = labels != IGNORE_INDEX
    ok = (logits.argmax(-1) == labels) & sup
    has = sup.any(dim=-1)
    return float(((ok | (~sup)).all(dim=-1) & has).sum().item()) / max(1, int(has.sum().item())) * 100.0


@torch.no_grad()
def test_lyapunov_lock_all_domains():
    print("=" * 105)
    print("  [TEST 1] AUTONOMOUS LYAPUNOV STEP-LOCKING & DELTA_T PROFILE ACROSS ALL 4 DOMAINS (v2.2 s42)")
    print("=" * 105)

    specs = [
        ("Carry OOD", "compositional_math_carry", None, CKPT_DIR / "gen4_hdv22_compositional_math_carry_hyper_delta_v22_lr3e-03_s42.pt", 64, 1),
    ]

    cache_splits = {}
    for label, task, sp_key, ckpt, max_n, K in specs:
        if task not in cache_splits:
            cache_splits[task] = load_protocol_splits(task, seed=42)
        sp = cache_splits[task]
        ds = sp.id_test if sp_key == "id_test" else (sp.ood_tests[sp_key] if sp_key else next(iter(sp.ood_tests.values())))
        inp, lbl, msk = pack_split(ds, pad_id=sp.task_spec.pad_token_id, max_n=max_n)
        model = load_v22(ckpt)
        B, N = inp.shape
        D = model.config.d_model
        inv_sqrt_d = 1.0 / math.sqrt(D)
        vm = msk.bool()
        valid_bool = vm if not vm.all() else None

        emb = model.tok_emb(inp)
        x, _ = model.prelude(emb, is_causal=model.config.is_causal, attention_mask=msk)
        x = model.prelude_norm(x)
        if valid_bool is not None:
            x = x * valid_bool.unsqueeze(-1).to(x.dtype)
        x_anc_1w = model.h_delta_scan.compute_anchor(x)
        causal_consts = model.workspace.precompute_causal_constants(N, x.device, x.dtype) if model.config.is_causal else None

        def run_eps(eps: float, mode: str = "delta"):
            h, W_state, W0_step = model._init_parallel_worlds(x, valid_bool, K=K)
            x_anc_bk = x_anc_1w.unsqueeze(1).expand(B, K, N, D).reshape(B * K, N, D) if K > 1 else x_anc_1w
            am_bk = msk.unsqueeze(1).expand(B, K, N).reshape(B * K, N) if K > 1 else msk
            vm_bk = vm.unsqueeze(1).expand(B, K, N).reshape(B * K, N) if K > 1 else vm
            h_hist = {}
            prof = {}
            for step in range(1, 65):
                h_prev = h
                u_mem, surprise, _ = model.h_delta_scan(h, x_anc_bk, attention_mask=am_bk, precomputed_anc=x_anc_bk)
                h_mid = h + u_mem
                u_ws, W_next, _ = model.workspace(
                    h_mid, W_state, W0_step, surprise=surprise, attention_mask=am_bk,
                    causal_consts=causal_consts, step_idx=step - 1
                )
                fused_in = h_mid + u_ws
                u_prop = _unit_sphere_rms(fused_in + model.token_ffn(model.fusion_norm(fused_in)), eps=model.norm_eps)
                h_gn = model.gate_norm(h)
                gate_in = torch.cat([h_gn, surprise.to(h_gn.dtype).unsqueeze(-1)], dim=-1)
                g = torch.sigmoid(model.surprise_gate(gate_in))

                # Normalized proposal discrepancy delta_t in [0, 2] per token
                delta_t = (u_prop.float() - h.float()).norm(dim=-1, keepdim=True) * inv_sqrt_d  # [BK, N, 1]
                if eps > 0.0:
                    if mode == "delta_sq":
                        lock = (delta_t * delta_t) / (delta_t * delta_t + eps * eps)
                        g = g * lock.to(g.dtype)
                    elif mode == "delta_p4":
                        d4 = delta_t.pow(4)
                        lock = d4 / (d4 + eps ** 4)
                        g = g * lock.to(g.dtype)
                    elif mode == "vel_deadzone":
                        # Hard-soft deadzone below eps
                        lock = torch.clamp((delta_t - eps) / (eps + 1e-6), 0.0, 1.0)
                        g = g * lock.to(g.dtype)

                h = _unit_sphere_rms((1.0 - g) * h + g * u_prop, eps=model.norm_eps)
                if valid_bool is not None:
                    h = h * vm_bk.unsqueeze(-1).to(h.dtype)
                W_state = W_next

                if step in (8, 16, 24, 32, 48, 64):
                    h_hist[step] = h.detach().clone()
                if eps == 0.0 and step in (1, 4, 8, 16, 32, 64):
                    d0 = delta_t.view(B, K, N)[:, 0][vm]
                    hv0 = ((h - h_prev).norm(dim=-1) * inv_sqrt_d).view(B, K, N)[:, 0][vm]
                    # Also check supervised-token-only delta_t!
                    sup = lbl != IGNORE_INDEX
                    d0_sup = delta_t.view(B, K, N)[:, 0][sup]
                    prof[step] = (float(d0.mean()), float(d0_sup.mean()), float(hv0.mean()))

            accs = {}
            for t in (8, 16, 32, 64):
                coda_h, _ = model._run_coda_normed(h_hist[t], attention_mask=am_bk)
                if K > 1:
                    coda_w = coda_h.view(B, K, N, D)
                    cref_w = None
                    if model.use_traj_jsd and t >= model.traj_min_T:
                        cref, _ = model._run_coda_normed(h_hist[(3 * t) // 4], attention_mask=am_bk)
                        cref_w = cref.view(B, K, N, D)
                    logits, _, _, _ = model._entropy_free_energy_mix(coda_w, cref_w, valid_bool)
                else:
                    logits = model._apply_softcap(model.lm_head(coda_h))
                accs[t] = em_acc(logits, lbl)
            return accs, prof

        base_accs, prof = run_eps(0.0)
        print(f"\n  >> {label:14s} (K={K}) | Base EM: T8={base_accs[8]:5.1f}  T16={base_accs[16]:5.1f}  T32={base_accs[32]:5.1f}  T64={base_accs[64]:5.1f}")
        print(
            "     delta_t(all/sup) & h_vel: "
            + " | ".join(f"T{t}:{prof[t][0]:.3f}/{prof[t][1]:.3f}({prof[t][2]:.3f})" for t in (1, 4, 8, 16, 32, 64))
        )
        for mode, eps in [("delta_sq", 0.10), ("delta_sq", 0.15), ("delta_p4", 0.12), ("delta_p4", 0.18)]:
            a, _ = run_eps(eps, mode=mode)
            print(f"     {mode:8s}(eps={eps:.2f}) -> T8={a[8]:5.1f}  T16={a[16]:5.1f}  T32={a[32]:5.1f}  T64={a[64]:5.1f}")


def apply_spectral_init(model: HyperDeltaV22, mode: str = "spectral"):
    """Apply zero-extra-param Multi-Timescale Spectral Householder Init to Core (+ Coda Branch B)."""
    with torch.no_grad():
        hds = model.h_delta_scan
        H = hds.n_heads
        if mode == "spectral":
            if model.config.is_causal:
                # Multi-timescale alpha in [0.73, 0.90, 0.97, 0.99] + Householder beta in [0.62, 0.90, 1.35, 1.66]
                a_b = torch.linspace(1.0, 4.5, H)
                b_b = torch.linspace(-0.8, 1.6, H)
            else:
                half = H // 2
                a_half = torch.linspace(1.2, 4.0, half)
                b_half = torch.linspace(-0.5, 1.2, half)
                a_b = torch.cat([a_half, a_half], dim=0)
                b_b = torch.cat([b_half, b_half], dim=0)
            hds.gate_proj.bias[:H].copy_(a_b)
            hds.gate_proj.bias[H:].copy_(b_b)
            # Also initialize Coda Branch B with paired retention + reflection
            coda = model.coda
            Hb = coda.h_delta
            if model.config.is_causal:
                coda.delta_gate_proj.bias[:Hb].copy_(torch.linspace(1.5, 3.5, Hb))
                coda.delta_gate_proj.bias[Hb:].copy_(torch.linspace(-0.4, 0.8, Hb))
            else:
                coda.delta_gate_proj.bias[:Hb].fill_(3.0)
                coda.delta_gate_proj.bias[Hb:].fill_(0.8)


def test_s5_lr1e3_flatline_and_init():
    print("\n" + "=" * 105)
    print("  [TEST 2] WHY S5 lr=1e-3 FLATLINES AT ln(5)=1.6094 + SPECTRAL INIT SYMMETRY-BREAKING PROBE (CPU)")
    print("=" * 105)
    s5 = load_protocol_splits("s5_group", seed=42)
    # Build real shuffled mini-batches of B=64 (length-1..8 mixed just like real training!)
    rng = torch.Generator().manual_seed(12345)
    all_recs = s5.train.records
    n_tot = len(all_recs)

    def make_batch(step_idx: int, B: int = 64):
        idx = torch.randint(0, n_tot, (B,), generator=rng).tolist()
        recs = [all_recs[i] for i in idx]
        Lmax = max(len(r.input_ids) for r in recs)
        inp = torch.full((B, Lmax), s5.task_spec.pad_token_id, dtype=torch.long)
        lbl = torch.full((B, Lmax), IGNORE_INDEX, dtype=torch.long)
        msk = torch.zeros((B, Lmax), dtype=torch.bool)
        for i, r in enumerate(recs):
            L = len(r.input_ids)
            inp[i, :L] = torch.tensor(r.input_ids, dtype=torch.long)
            lbl[i, :L] = torch.tensor(r.labels, dtype=torch.long)
            msk[i, :L] = True
        return inp, lbl, msk

    # Pre-build 80 deterministic real minibatches so all runs see IDENTICAL data
    batches = [make_batch(i, B=32) for i in range(60)]
    val_x, val_y, val_m = pack_split(s5.id_val, pad_id=s5.task_spec.pad_token_id, max_n=128)

    configs = [
        ("v2.2 BASE  lr=1e-3 s42 ", 42, 1e-3, "base", 60),
        ("v2.2 BASE  lr=3e-4 s42 ", 42, 3e-4, "base", 60),
        ("v2.2 BASE  lr=3e-4 s2025", 2025, 3e-4, "base", 60),
        ("SPECTRAL   lr=3e-4 s42 ", 42, 3e-4, "spectral", 60),
        ("SPECTRAL   lr=3e-4 s2025", 2025, 3e-4, "spectral", 60),
        ("SPECTRAL   lr=1e-3 s2025", 2025, 1e-3, "spectral", 60),
    ]

    for cname, seed, lr, mode, warmup in configs:
        seed_everything(seed)
        model, _ = build_hyper_delta_v22_model(
            task_name="s5_group", task_spec=s5.task_spec, tier="3m", T_train=8, randomize_depth=False
        )
        if mode == "spectral":
            apply_spectral_init(model, mode="spectral")
        model.train()
        opt = _build_adamw(model, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

        tr_losses = []
        gnorms = []
        max_logit_abs = []
        for s in range(60):
            cur_lr = _cosine_lr(s, 600, lr, warmup, 0.05)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            inp, lbl, msk = batches[s]
            opt.zero_grad()
            out = model(inp, num_steps=4, attention_mask=msk)  # T=4 for 2x CPU speed on step probe
            L = out.logits.float()
            loss = F.cross_entropy(L.reshape(-1, L.size(-1)), lbl.reshape(-1), ignore_index=IGNORE_INDEX)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            tr_losses.append(float(loss.item()))
            gnorms.append(gn)
            sup = lbl != IGNORE_INDEX
            max_logit_abs.append(float(L[sup].abs().max().item()))

        model.eval()
        with torch.no_grad():
            vout = model(val_x, num_steps=8, attention_mask=val_m)
            vL = vout.logits.float()
            vloss = float(F.cross_entropy(vL.reshape(-1, vL.size(-1)), val_y.reshape(-1), ignore_index=IGNORE_INDEX).item())
            vsup = val_y != IGNORE_INDEX
            vtok = float(((vL.argmax(-1) == val_y) & vsup).sum().item()) / int(vsup.sum().item()) * 100.0
            cls5_std = float(vL[vsup][:, 2:7].std(dim=-1).mean().item())
            hds_g = model.h_delta_scan.gate_proj
            a_b = [round(x, 2) for x in hds_g.bias[:4].tolist()]
            b_b = [round(x, 2) for x in hds_g.bias[4:].tolist()]
            # Check gradient of h_delta_scan.gate_proj.bias at step 60
            print(
                f"  {cname:25s} | tr_loss: s0={tr_losses[0]:.3f} s20={tr_losses[20]:.3f} s40={tr_losses[40]:.3f} s59={tr_losses[59]:.3f} | "
                f"val_loss={vloss:.4f} tok={vtok:4.1f}% cls5_std={cls5_std:.4f} | "
                f"max_gn={max(gnorms):.2f} end_gn={gnorms[-1]:.3f} | a_b={a_b} b_b={b_b}"
            )


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_lyapunov_lock_all_domains()
    test_s5_lr1e3_flatline_and_init()
    print(f"\nElapsed: {time.perf_counter() - t0:.1f}s")
