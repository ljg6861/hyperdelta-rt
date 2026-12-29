"""High-EV Surgical A/B Test (#259): Hybrid Symmetric + Directional ALiBi on graph_reasoning v2 (11x11 Braided Maze).

Strictly read-only on `src/models/hyper_delta_v21.py`:
- Instantiates exact `HyperDeltaV21` (`3m`, `seed=42`, `lr=1e-3`, `2000 steps`).
- Re-initializes ONLY bidirectional Prelude & Coda `slopes_left_raw` / `slopes_right_raw` to:
    * h=0: symmetric m_L = m_R = 0.0625
    * h=1: symmetric m_L = m_R = 0.0078125
    * h=2: left-focused  m_L = 0.25, m_R = 1.0
    * h=3: right-focused m_L = 1.0,  m_R = 0.25
  (0 extra params, 100% bit-for-bit identical on causal LM!).
- Writes standardized JSONL to `results/ab_hybrid_alibi_graph_reasoning_v21.jsonl` (does NOT overwrite `gen4_hdv21_*`).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from scripts.benchmark_protocol import DEFAULT_T_EVAL, DEFAULT_T_TRAIN, load_protocol_splits
from scripts.run_hyper_delta_v21 import build_hyper_delta_v21_model, make_hyper_delta_v21_train_config
from src.common import seed_everything
from src.models.hyper_delta_v2 import _inv_softplus_tensor
from src.trainer import train_and_evaluate


def apply_hybrid_bidir_alibi_init(model: torch.nn.Module) -> None:
    """Apply Section 8.9 Hybrid Symmetric + Directional ALiBi init (H=4, is_causal=False)."""
    m_left = torch.tensor([0.0625, 0.0078125, 0.25, 1.0], dtype=torch.float32)
    m_right = torch.tensor([0.0625, 0.0078125, 1.0, 0.25], dtype=torch.float32)
    raw_l = _inv_softplus_tensor(m_left)
    raw_r = _inv_softplus_tensor(m_right)

    with torch.no_grad():
        for name, block in [("prelude", model.prelude), ("coda", model.coda)]:
            attn = block.attn
            assert attn.slopes_left_raw is not None and attn.slopes_right_raw is not None
            assert attn.slopes_left_raw.shape == raw_l.shape
            attn.slopes_left_raw.copy_(raw_l.to(device=attn.slopes_left_raw.device, dtype=attn.slopes_left_raw.dtype))
            attn.slopes_right_raw.copy_(raw_r.to(device=attn.slopes_right_raw.device, dtype=attn.slopes_right_raw.dtype))
            chk_l = F.softplus(attn.slopes_left_raw).cpu()
            chk_r = F.softplus(attn.slopes_right_raw).cpu()
            assert float((chk_l - m_left).abs().max()) < 1e-5, f"{name} m_left mismatch"
            assert float((chk_r - m_right).abs().max()) < 1e-5, f"{name} m_right mismatch"
            print(f"  [Hybrid ALiBi Init] {name:7s}: m_L={[round(v, 5) for v in chk_l.tolist()]} | m_R={[round(v, 5) for v in chk_r.tolist()]}")


def main() -> None:
    seed = 42
    lr = 1e-3
    splits = load_protocol_splits("graph_reasoning", seed=seed)
    seed_everything(seed)
    model, meta = build_hyper_delta_v21_model(
        task_name="graph_reasoning",
        task_spec=splits.task_spec,
        tier="3m",
        T_train=DEFAULT_T_TRAIN,
        variant="hyper_delta_v21",
        randomize_depth=True,
    )
    apply_hybrid_bidir_alibi_init(model)

    tcfg = make_hyper_delta_v21_train_config(
        task_name="graph_reasoning",
        variant="hyper_delta_v21_hybrid_alibi",
        seed=seed,
        lr=lr,
        steps_override=None,
        eval_depths=DEFAULT_T_EVAL,
        T_train=DEFAULT_T_TRAIN,
        randomize_depth=True,
        tag="ab_hybrid_alibi",
        results_dir="results",
        lock_owner="architect-c-ab-hybrid-alibi",
        verbose=True,
    )
    tcfg.jsonl_name = "ab_hybrid_alibi_graph_reasoning_v21.jsonl"
    rec = train_and_evaluate(model, splits, tcfg)

    # Save checkpoint cleanly for any follow-up inspection
    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "ab_hybrid_alibi_graph_reasoning_v21_lr1e-03_s42.pt"
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_config": rec["model"]["config"],
            "meta": meta,
            "chosen_lr": lr,
            "seed": seed,
            "task": "graph_reasoning",
        },
        ckpt_path,
    )

    sh, sw = model.current_sigmas()
    pl = F.softplus(model.prelude.attn.slopes_left_raw).detach().cpu().tolist()
    pr = F.softplus(model.prelude.attn.slopes_right_raw).detach().cpu().tolist()
    cl = F.softplus(model.coda.attn.slopes_left_raw).detach().cpu().tolist()
    cr = F.softplus(model.coda.attn.slopes_right_raw).detach().cpu().tolist()
    print(f"\n  Learned sigmas: sigma_h={sh:.4f}, sigma_W={sw:.4f}")
    print(f"  Learned Prelude ALiBi L={[round(v, 4) for v in pl]} R={[round(v, 4) for v in pr]}")
    print(f"  Learned Coda    ALiBi L={[round(v, 4) for v in cl]} R={[round(v, 4) for v in cr]}")

    id_t = rec["eval"]["id_test"]
    ood = rec["eval"]["ood_by_T"]
    dsum = rec["eval"]["depth_scaling_summary"]
    print(
        f"\n[AB RESULT] ID-Test={id_t['acc']*100:.2f}% (val={rec['eval']['id_val']['acc']*100:.2f}%) | "
        f"rho={dsum['spearman_rho']:+.4f} | best={dsum['best_score']*100:.2f}%@T{int(dsum['best_depth'])} | "
        f"T64={ood['64']['acc']*100:.2f}% (collapse={(dsum['best_score']-ood['64']['acc'])*100:.2f}pp) | "
        f"VRAM={rec['training']['peak_vram_mb']:.1f}MB"
    )
    for t in (1, 2, 4, 8, 16, 32, 64):
        ot = ood[str(t)]
        ps = ot["per_split"]
        print(
            f"  T={t:2d}: Macro={ot['acc']*100:5.2f}% | "
            f"OOD-Med={ps['ood_med']['acc']*100:5.2f}% (tok={ps['ood_med']['token_acc']*100:5.2f}%) | "
            f"OOD-Hard={ps['ood_hard']['acc']*100:5.2f}% (tok={ps['ood_hard']['token_acc']*100:5.2f}%) | "
            f"{ot['flops_per_ex']/1e9:5.2f}GF | {ot['ms_per_ex']:5.2f}ms/ex"
        )


if __name__ == "__main__":
    main()
