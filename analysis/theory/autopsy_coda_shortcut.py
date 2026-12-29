"""Fast CPU Autopsy (#269): Static Coda Shortcut (Law 4b) vs LinearDeltaCoda Cleanup
on saved HyperDelta-RT v2 vs v2.1 Maze & Carry Math checkpoints.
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


def load_m(fn: str, cls):
    d = torch.load(CKPT / fn, map_location="cpu", weights_only=False)
    m = cls(ModelConfig(**d["model_config"]))
    m.load_state_dict(d["state_dict"], strict=True)
    m.eval()
    return m


def em_acc(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    p = logits.argmax(-1)
    mask = y != IGNORE_INDEX
    em = ((p == y) | (~mask)).all(-1).float().mean().item() * 100.0
    tok = (p[mask] == y[mask]).float().mean().item() * 100.0
    return em, tok


def inspect_maze() -> None:
    print("=" * 84, flush=True)
    print("1. 11x11 MAZE: LAW 4b STATIC CODA SHORTCUT & CORE-VS-CODA WORK SPLIT (v2 vs v2.1)", flush=True)
    print("=" * 84, flush=True)
    m2 = load_m("gen4_hyper_delta_v2_graph_reasoning_hyper_delta_v2_lr1e-03_s42.pt", HyperDeltaV2)
    m21 = load_m("gen4_hdv21_graph_reasoning_hyper_delta_v21_lr1e-03_s42.pt", HyperDeltaV21)
    bm = build_benchmark("graph_reasoning")

    N_ex = 32
    x_id = torch.stack([bm.id_test[i]["input_ids"] for i in range(N_ex)])
    y_id = torch.stack([bm.id_test[i]["labels"] for i in range(N_ex)])
    x_od = torch.stack([bm.ood_tests["ood_med"][i]["input_ids"] for i in range(N_ex)])
    y_od = torch.stack([bm.ood_tests["ood_med"][i]["labels"] for i in range(N_ex)])

    with torch.no_grad():
        for tag, m in [("v2   (LinearDeltaCoda)", m2), ("v2.1 (ALiBiWindowCoda)", m21)]:
            print(f"\n--- {tag} (K=1, n={N_ex}) ---", flush=True)
            # 1a. ID-Test vs OOD-Med accuracy across T = 0 (skip core!), 1, 2, 4, 8, 16, 32
            for split_lbl, x, y in [("ID-Test (d=4..10)", x_id, y_id), ("OOD-Med (d=12..16)", x_od, y_od)]:
                # T=0 (Prelude -> Coda directly, ZERO recurrent core steps!)
                emb = m.tok_emb(x)
                xp, _ = m.prelude(emb, is_causal=False)
                xp = m.prelude_norm(xp)
                h0 = F.rms_norm(xp, (xp.shape[-1],), None, m.norm_eps)
                L0 = m.readout_from_latent(h0)
                em0, tok0 = em_acc(L0, y)

                row = [f"T0(no-core)={em0:4.1f}%({tok0:4.1f}t)"]
                # Run once to T=32 with return_latents=True so we probe T=1,2,4,8,16,32 in ONE pass!
                out = m(x, num_steps=32, num_worlds=1, return_latents=True)
                for T in [1, 2, 4, 8, 16, 32]:
                    LT = m.readout_from_latent(out.latents[T])
                    emT, tokT = em_acc(LT, y)
                    row.append(f"T{T}={emT:4.1f}%({tokT:4.1f}t)")
                print(f"  {split_lbl:18s}: " + " | ".join(row), flush=True)

            # 1b. Measure Coda work magnitude: ||coda(h) - h|| / ||h|| AND sub-module breakdown!
            out_id = m(x_id, num_steps=8, num_worlds=1, return_latents=True)
            out_od = m(x_od, num_steps=32, num_worlds=1, return_latents=True)
            for s_lbl, h in [("ID @T=8 ", out_id.latents[-1]), ("OOD@T=32", out_od.latents[-1])]:
                h_norm = h.norm(dim=-1).mean().item()
                if isinstance(m, HyperDeltaV2):
                    c = m.coda
                    d_conv = c.dw_conv(c.conv_norm(h))
                    h1 = h + d_conv
                    # DeltaScan output = full_before_ffn - h1
                    # Call full coda and extract ffn separately:
                    h_full = c(h, is_causal=False)
                    # Measure delta = (h_full - h)
                    tot_delta = (h_full - h).norm(dim=-1).mean().item()
                    conv_delta = d_conv.norm(dim=-1).mean().item()
                    # Direct skip-coda logit acc (h directly to final_norm -> lm_head)
                    em_pre, tok_pre = em_acc(m.lm_head(m.final_norm(h)), y_id if "ID" in s_lbl else y_od)
                    print(
                        f"  {s_lbl} Coda norms: ||h||={h_norm:.2f}, ||dw_conv||={conv_delta:.2f}, ||coda(h)-h||={tot_delta:.2f} "
                        f"(ratio={tot_delta/h_norm:.2f}x) | direct lm_head(h)={em_pre:.1f}%({tok_pre:.1f}t)",
                        flush=True,
                    )
                else:
                    c = m.coda
                    d_conv = c.dw_conv(c.conv_norm(h))
                    h1 = h + d_conv
                    d_attn, _ = c.attn(c.norm1(h1), is_causal=False)
                    h2 = h1 + d_attn
                    d_ffn = c.ffn(c.norm2(h2))
                    h_full = h2 + d_ffn
                    tot_delta = (h_full - h).norm(dim=-1).mean().item()
                    em_pre, tok_pre = em_acc(m.lm_head(m.final_norm(h)), y_id if "ID" in s_lbl else y_od)
                    em_noattn, tok_noattn = em_acc(m.lm_head(m.final_norm(h1 + c.ffn(c.norm2(h1)))), y_id if "ID" in s_lbl else y_od)
                    print(
                        f"  {s_lbl} Coda norms: ||h||={h_norm:.2f}, ||dw_conv||={d_conv.norm(dim=-1).mean():.2f}, "
                        f"||alibi_attn||={d_attn.norm(dim=-1).mean():.2f}, ||ffn||={d_ffn.norm(dim=-1).mean():.2f}, "
                        f"||coda(h)-h||={tot_delta:.2f} (ratio={tot_delta/h_norm:.2f}x) | direct h={em_pre:.1f}%({tok_pre:.1f}t) | skip_coda_attn={em_noattn:.1f}%",
                        flush=True,
                    )

            # 1c. Step-by-step core velocity profile t=1..32 on OOD-Med!
            vels = []
            for t in [1, 2, 4, 8, 16, 24, 32]:
                v = (out_od.latents[t] - out_od.latents[t - 1]).norm(dim=-1).mean().item() / math.sqrt(out_od.latents[t].shape[-1])
                vels.append(f"t{t}:{v:.3f}")
            print(f"  OOD-Med core h_vel: {' | '.join(vels)}", flush=True)


def inspect_carry() -> None:
    print("\n" + "=" * 84, flush=True)
    print("2. CARRY MATH: T=0/1/2/4/8 SHORTCUT & CODA SENSITIVITY TO h^(64) DRIFT (v2 vs v2.1)", flush=True)
    print("=" * 84, flush=True)
    m2 = load_m("gen4_hyper_delta_v2_compositional_math_carry_hyper_delta_v2_lr3e-03_s42.pt", HyperDeltaV2)
    m21 = load_m("gen4_hdv21_compositional_math_carry_hyper_delta_v21_lr1e-03_s42.pt", HyperDeltaV21)
    bm = build_benchmark("compositional_math", subtask="carry_add")

    N_ex = 64
    x4 = torch.stack([bm.id_test[i]["input_ids"] for i in range(N_ex)])
    y4 = torch.stack([bm.id_test[i]["labels"] for i in range(N_ex)])
    x8 = torch.stack([bm.ood_tests["ood_8digit"][i]["input_ids"] for i in range(N_ex)])
    y8 = torch.stack([bm.ood_tests["ood_8digit"][i]["labels"] for i in range(N_ex)])

    with torch.no_grad():
        for tag, m in [("v2   (LinearDeltaCoda)", m2), ("v2.1 (ALiBiWindowCoda)", m21)]:
            print(f"\n--- {tag} (K=1, n={N_ex}) ---", flush=True)
            for s_lbl, x, y in [("ID-4d ", x4, y4), ("OOD-8d", x8, y8)]:
                out = m(x, num_steps=64, num_worlds=1, return_latents=True)
                row = []
                for T in [0, 1, 2, 4, 8, 16, 32, 64]:
                    em, _ = em_acc(m.readout_from_latent(out.latents[T]), y)
                    row.append(f"T{T}={em:5.1f}%")
                # Measure Coda Lipschitz sensitivity: ||coda(h64) - coda(h16)|| / ||h64 - h16||
                h16, h64 = out.latents[16], out.latents[64]
                dh = (h64 - h16).norm(dim=-1).mean().item()
                c64 = m.coda(h64, is_causal=False)
                c16 = m.coda(h16, is_causal=False)
                if isinstance(c64, tuple):
                    c64, c16 = c64[0], c16[0]
                dc = (c64 - c16).norm(dim=-1).mean().item()
                lip = dc / max(dh, 1e-8)
                print(f"  {s_lbl}: {' | '.join(row)} | Coda_Lip(16->64)={lip:.2f}x (dh={dh:.2f}, dc={dc:.2f})", flush=True)


if __name__ == "__main__":
    inspect_maze()
    inspect_carry()
