"""Fast CPU Mechanistic Autopsy of HyperDelta-RT v2.1 Anomalies (#257):
1. Carry Math T=32 -> T=64 drop (99.95% -> 92.90%) on `gen4_hdv21_compositional_math_carry_hyper_delta_v21_lr1e-03_s42.pt`
2. 11x11 Maze v2 (58.7% Med, 0.42pp T64 drop) vs v2.1 (35.2% Med, 2.84pp T64 drop)
"""

from __future__ import annotations

import math
from pathlib import Path
import torch
import torch.nn.functional as F

from src.common import ModelConfig, IGNORE_INDEX
from src.benchmarks import build_benchmark
from src.models.hyper_delta_v2 import HyperDeltaV2
from src.models.hyper_delta_v21 import HyperDeltaV21

ROOT = Path(__file__).resolve().parent.parent.parent
CKPT = ROOT / "results" / "checkpoints"


def load_ckpt(name: str, cls):
    d = torch.load(CKPT / name, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**d["model_config"])
    m = cls(cfg)
    m.load_state_dict(d["state_dict"], strict=True)
    m.eval()
    return m, d


def exact_match(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    preds = logits.argmax(dim=-1)
    mask = labels != IGNORE_INDEX
    ok = ((preds == labels) | (~mask)).all(dim=-1)
    return ok


def autopsy_carry_t64() -> None:
    print("=" * 82)
    print("AUTOPSY 1: HyperDelta-RT v2.1 CARRY MATH T=8..64 DROP (100% -> 92.9%)")
    print("=" * 82)
    m, ck = load_ckpt("gen4_hdv21_compositional_math_carry_hyper_delta_v21_lr1e-03_s42.pt", HyperDeltaV21)
    m_v2, _ = load_ckpt("gen4_hyper_delta_v2_compositional_math_carry_hyper_delta_v2_lr3e-03_s42.pt", HyperDeltaV2)
    bm = build_benchmark("compositional_math", subtask="carry_add")

    for split_name in ["ood_6digit", "ood_8digit"]:
        ds = bm.ood_tests[split_name]
        N_ex = 64
        x = torch.stack([ds[i]["input_ids"] for i in range(N_ex)])
        y = torch.stack([ds[i]["labels"] for i in range(N_ex)])
        am = torch.stack([ds[i]["attention_mask"] for i in range(N_ex)]) if "attention_mask" in ds[0] else None
        print(f"\n--- {split_name} (n={N_ex}, L={x.shape[1]}) ---", flush=True)
        with torch.no_grad():
            for T in [8, 16, 32, 48, 64]:
                o_k1 = m(x, num_steps=T, num_worlds=1, attention_mask=am)
                o_k2 = m(x, num_steps=T, num_worlds=2, attention_mask=am, return_world_logits=True, return_latents=True)
                em_k1 = exact_match(o_k1.logits, y).float().mean().item() * 100
                em_k2 = exact_match(o_k2.logits, y).float().mean().item() * 100
                wl = o_k2.metrics["world_logits"]  # [B, K, N, V]
                em_w0 = exact_match(wl[:, 0], y).float().mean().item() * 100
                em_w1 = exact_match(wl[:, 1], y).float().mean().item() * 100
                ora = (exact_match(wl[:, 0], y) | exact_match(wl[:, 1], y)).float().mean().item() * 100
                # Check latent velocity at step T vs T-1 & logit-lens at T=32 vs T=64
                lats = o_k2.latents  # list of T+1 [B, N, D]
                vel_last = (lats[-1] - lats[-2]).norm(dim=-1).mean().item() / math.sqrt(lats[-1].shape[-1])
                drift_from_16 = (lats[-1] - lats[min(16, T)]).norm(dim=-1).mean().item() / math.sqrt(lats[-1].shape[-1])
                # Per-position acc at T=64
                preds = o_k2.logits.argmax(dim=-1)
                pos_acc = [round((preds[:, j] == y[:, j]).float().mean().item() * 100, 1) for j in range(x.shape[1])]
                # Check world weights
                wsel = o_k2.metrics["world_weights"]  # [B, K, 1]
                w0_frac = (wsel[:, 0, 0] > 0.5).float().mean().item() * 100
                print(
                    f"  T={T:2d}: K1={em_k1:5.1f}% | K2={em_k2:5.1f}% (W0={em_w0:5.1f}%, W1={em_w1:5.1f}%, Ora={ora:5.1f}%, selW0={w0_frac:4.1f}%) | "
                    f"vel_T={vel_last:.4f}, drift16={drift_from_16:.4f} | pos={pos_acc}"
                )

            # Check v2 drift_from_16 at T=64 for comparison!
            o2_64 = m_v2(x, num_steps=64, num_worlds=2, attention_mask=am, return_latents=True)
            em2 = exact_match(o2_64.logits, y).float().mean().item() * 100
            l2 = o2_64.latents
            v2_vel = (l2[-1] - l2[-2]).norm(dim=-1).mean().item() / math.sqrt(l2[-1].shape[-1])
            v2_drift16 = (l2[-1] - l2[16]).norm(dim=-1).mean().item() / math.sqrt(l2[-1].shape[-1])
            print(f"  [COMPARE v2 T=64]: K2={em2:5.1f}%, vel_64={v2_vel:.4f}, drift16={v2_drift16:.4f}")

            # Check what happens to v2.1 at T=64 if we inspect gate_g and surprise!
            o64_k1 = m(x, num_steps=64, num_worlds=1, attention_mask=am, return_latents=True)
            h16, h64 = o64_k1.latents[16], o64_k1.latents[64]
            cos_16_64 = F.cosine_similarity(h16, h64, dim=-1).mean(dim=0)
            print(f"  v2.1 K1 cos(h16, h64) per pos: {[round(c, 3) for c in cos_16_64.tolist()]}")


def autopsy_maze_v2_vs_v21() -> None:
    print("\n" + "=" * 82)
    print("AUTOPSY 2: 11x11 MAZE v2 (58.7% Med) vs v2.1 (35.2% Med, -5.7pp T64 drop)")
    print("=" * 82)
    m_v2, _ = load_ckpt("gen4_hyper_delta_v2_graph_reasoning_hyper_delta_v2_lr1e-03_s42.pt", HyperDeltaV2)
    m_v21, _ = load_ckpt("gen4_hdv21_graph_reasoning_hyper_delta_v21_lr1e-03_s42.pt", HyperDeltaV21)
    bm = build_benchmark("graph_reasoning")
    ds = bm.ood_tests["ood_med"]
    N_ex = 24
    x = torch.stack([ds[i]["input_ids"] for i in range(N_ex)])
    y = torch.stack([ds[i]["labels"] for i in range(N_ex)])

    # 2a. Inspect Prelude & Coda learned ALiBi slopes and attention mass on 2D neighbors (+-1, +-11)!
    print("  v2  Prelude decay slopes (with RoPE):   ", [round(v, 4) for v in F.softplus(m_v2.prelude.attn.decay_raw).tolist()])
    print("  v2  WS local decay slopes (with RoPE):  ", [round(v, 4) for v in F.softplus(m_v2.workspace.local_decay_raw).tolist()])
    print("  v21 Prelude L / R slopes (NO RoPE):     ",
          [round(v, 4) for v in F.softplus(m_v21.prelude.attn.slopes_left_raw).tolist()],
          "/", [round(v, 4) for v in F.softplus(m_v21.prelude.attn.slopes_right_raw).tolist()])
    print("  v21 Coda    L / R slopes (NO RoPE):     ",
          [round(v, 4) for v in F.softplus(m_v21.coda.attn.slopes_left_raw).tolist()],
          "/", [round(v, 4) for v in F.softplus(m_v21.coda.attn.slopes_right_raw).tolist()])
    print("  v21 WS local decay slopes (with RoPE):  ", [round(v, 4) for v in F.softplus(m_v21.workspace.local_decay_raw).tolist()])

    # Compute exact Prelude attention weight mass placed on 2D grid neighbors (delta in {-11, -1, +1, +11})!
    with torch.no_grad():
        def prelude_neighbor_mass(model, is_v21: bool) -> dict[str, list[float]]:
            emb = model.tok_emb(x[:16])
            h_in = model.prelude.norm1(emb)
            attn = model.prelude.attn
            B, N, D = h_in.shape
            H, dh = attn.n_heads, attn.head_dim
            q = attn.q_proj(h_in).view(B, N, H, dh).transpose(1, 2)
            k = attn.k_proj(h_in).view(B, N, H, dh).transpose(1, 2)
            if attn.q_norm is not None:
                q, k = attn.q_norm(q), attn.k_norm(k)
            idx = torch.arange(N)
            rel = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
            if not is_v21:
                cos, sin = attn.rope(N, device=q.device, dtype=q.dtype)
                from src.common import apply_rotary_pos_emb
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                sl = F.softplus(attn.decay_raw).view(1, H, 1, 1)
                bias = -sl * rel.abs().float().view(1, 1, N, N)
            else:
                ml = F.softplus(attn.slopes_left_raw).view(1, H, 1, 1)
                mr = F.softplus(attn.slopes_right_raw).view(1, H, 1, 1)
                bias = -ml * rel.clamp_min(0).float().view(1, 1, N, N) - mr * (-rel).clamp_min(0).float().view(1, 1, N, N)
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh) + bias
            probs = F.softmax(scores, dim=-1)  # [B, H, N, N]
            res = {}
            for d_off, name in [(-11, "down(+11)"), (-1, "right(+1)"), (1, "left(-1)"), (11, "up(-11)"), (0, "self(0)")]:
                # rel = i - j == d_off => j = i - d_off
                mask = (rel == d_off)
                mass = (probs * mask.view(1, 1, N, N)).sum(dim=-1).mean(dim=(0, 2))  # [H]
                res[name] = [round(v, 3) for v in mass.tolist()]
            return res

        nm_v2 = prelude_neighbor_mass(m_v2, False)
        nm_v21 = prelude_neighbor_mass(m_v21, True)
        print("\n  PRELUDE ATTENTION MASS ON 2D GRID NEIGHBORS (per head h=0..3):")
        for k in ["up(-11)", "down(+11)", "left(-1)", "right(+1)", "self(0)"]:
            print(f"    {k:10s}: v2 (Decay-RoPE)={nm_v2[k]} (sum={sum(nm_v2[k]):.3f}) | v2.1 (Dir-ALiBi)={nm_v21[k]} (sum={sum(nm_v21[k]):.3f})")

    # 2b. Trajectory T=8, 16, 32, 64 comparison on Maze ood_med (n=64)
    print("\n  MAZE OOD-MED TRAJECTORY COMPARISON (n=24):", flush=True)
    with torch.no_grad():
        for tag, mod in [("v2  ", m_v2), ("v2.1", m_v21)]:
            for T in [8, 16, 32, 64]:
                o = mod(x, num_steps=T, num_worlds=2, return_world_logits=True, return_latents=True)
                em = exact_match(o.logits, y).float().mean().item() * 100
                wl = o.metrics["world_logits"]
                em0 = exact_match(wl[:, 0], y).float().mean().item() * 100
                em1 = exact_match(wl[:, 1], y).float().mean().item() * 100
                ora = (exact_match(wl[:, 0], y) | exact_match(wl[:, 1], y)).float().mean().item() * 100
                lats = o.latents
                vel = (lats[-1] - lats[-2]).norm(dim=-1).mean().item() / math.sqrt(lats[-1].shape[-1])
                drift32 = (lats[-1] - lats[min(32, T)]).norm(dim=-1).mean().item() / math.sqrt(lats[-1].shape[-1])
                # Also check how much of v2's accuracy comes from LinearDeltaCoda vs Core (check readout_from_latent vs core h!)
                # And check tok_acc on path vs wall/empty tokens!
                preds = o.logits.argmax(dim=-1)
                tok_acc = (preds == y).float().mean().item() * 100
                # Path tokens are y == 2 (or non-wall) -> check recall on y==2
                path_mask = (y == 2)
                path_rec = (preds[path_mask] == 2).float().mean().item() * 100 if path_mask.any() else 0.0
                print(
                    f"    {tag} T={T:2d}: EM={em:5.1f}% (W0={em0:5.1f}%, W1={em1:5.1f}%, Ora={ora:5.1f}%) | "
                    f"tok={tok_acc:5.2f}%, path_rec={path_rec:5.1f}% | vel_T={vel:.4f}, drift32={drift32:.4f}"
                )

        # 2c. Test Coda-only role on v2 vs v2.1: how much does LinearDeltaCoda's H-DeltaScan change predictions vs Coda FFN?
        o_v2_32 = m_v2(x, num_steps=32, num_worlds=1, return_latents=True)
        h_final_v2 = o_v2_32.latents[-1]
        # Pass h_final_v2 through v2 coda with vs without H-DeltaScan (only DWConv + FFN!)
        coda_v2 = m_v2.coda
        h1 = h_final_v2 + coda_v2.dw_conv(coda_v2.conv_norm(h_final_v2))
        h_nodelta = h1 + coda_v2.ffn(coda_v2.ffn_norm(h1))
        em_full_coda = exact_match(o_v2_32.logits, y).float().mean().item() * 100
        em_nodelta_coda = exact_match(m_v2.lm_head(m_v2.final_norm(h_nodelta)), y).float().mean().item() * 100
        print(f"\n  v2 Maze K=1 T=32 Coda ablation (zero-shot): full LinearDeltaCoda={em_full_coda:.1f}% vs skip-Coda-DeltaScan={em_nodelta_coda:.1f}%")

        # Also check v2.1 Maze K=1 T=32 vs T=64: compare snapshot H vs H_traj at T=64!
        o_v21_64_trj = m_v21(x, num_steps=64, num_worlds=2)
        m_v21.use_traj_jsd = False
        o_v21_64_snp = m_v21(x, num_steps=64, num_worlds=2)
        m_v21.use_traj_jsd = True
        print(
            f"  v2.1 Maze K=2 T=64: H_traj={exact_match(o_v21_64_trj.logits, y).float().mean()*100:.1f}% "
            f"vs H_snap={exact_match(o_v21_64_snp.logits, y).float().mean()*100:.1f}%"
        )


if __name__ == "__main__":
    autopsy_carry_t64()
    autopsy_maze_v2_vs_v21()
