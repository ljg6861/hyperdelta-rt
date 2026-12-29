"""High-EV Surgical A/B Test (#263): Decay-RoPE Sliding-Window Prelude (W=256) + RoPE-Free Dir-ALiBi Coda (W=256)
+ max_train_steps=24 (same mean T_train=8) on graph_reasoning v2 (11x11 Maze) and compositional_math_carry!

Strictly read-only on `src/models/hyper_delta_v21.py`:
- Instantiates exact `HyperDeltaV21` (`3m`, `seed=42`, `lr=1e-3`, `max_train_steps=24`).
- Swaps ONLY `model.prelude` to `LocalWindowDecayPrelude(w_pre=256)` (imported read-only from `src/models/hyper_delta_v2.py`),
  keeping `model.core` + `v2.1`'s RoPE-free `Dir-ALiBi W=256` `model.coda` 100% intact!
- Logs JSONLs to `results/ab_decay_rope_pre_{graph_reasoning,compositional_math_carry}_v21.jsonl`
  (never touches `gen4_hdv21_*`).
- Runs extreme Carry Math length extrapolation (`12d, 16d, 24d, 32d, 48d, 64d`) on the saved Carry ckpt!
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from scripts.benchmark_protocol import DEFAULT_T_EVAL, DEFAULT_T_TRAIN, assert_iso_param, load_protocol_splits
from scripts.run_hyper_delta_v21 import build_hyper_delta_v21_model, make_hyper_delta_v21_train_config
from src.common import init_transformer_weights, seed_everything
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.models.hyper_delta_v2 import LocalWindowDecayPrelude
from src.trainer import train_and_evaluate


def swap_to_decay_rope_prelude(model: torch.nn.Module, w_pre: int = 256) -> None:
    """Replace ONLY `model.prelude` with `LocalWindowDecayPrelude(w_pre=256)` (0 RoPE in Coda preserved!)."""
    cfg = model.config
    new_pre = LocalWindowDecayPrelude(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        w_pre=int(w_pre),
        use_decay=True,
        max_seq_len=max(2048, cfg.max_seq_len),
        rope_base=cfg.rope_base,
        qk_norm=model.qk_norm_prelude_coda,
        dropout=cfg.dropout,
        norm_eps=cfg.norm_eps,
    )
    new_pre.apply(init_transformer_weights)
    model.prelude = new_pre
    slopes = F.softplus(model.prelude.attn.decay_raw).detach().cpu().tolist()
    pinfo = assert_iso_param(model, tier="3m", tol=0.03)
    print(
        f"  [Decay-RoPE Prelude W={w_pre}] non_embed={pinfo['non_embed_params']:,} ({pinfo['rel_diff_vs_ref']:+.2%}) | "
        f"init_slopes={[round(v, 4) for v in slopes]} | max_train_steps={model.max_train_steps}"
    )


def eval_extreme_carry(model: torch.nn.Module, device: torch.device, seed: int = 9999) -> None:
    """Evaluate exact 12d/16d/24d/32d/48d/64d zero-CoT carry addition (matches compositional_math.py encoding)."""
    rng = random.Random(seed)
    print("\n  === EXTREME ZERO-CoT CARRY EXTRAPOLATION (n=200/len, K=2, T=8) ===")
    for n_dig in (12, 16, 24, 32, 48, 64):
        xs, ys = [], []
        lo = 10 ** (n_dig - 1)
        hi = 10 ** n_dig - 1
        for _ in range(200):
            a = rng.randint(lo, hi)
            b = rng.randint(lo, hi)
            s = a + b
            ad = [int(c) for c in f"{a:0{n_dig}d}"]
            bd = [int(c) for c in f"{b:0{n_dig}d}"]
            sd = [int(c) for c in f"{s:0{n_dig + 1}d}"]
            xs.append([20] + [20 + 10 * ad[i] + bd[i] for i in range(n_dig)])
            ys.append([10 + d for d in sd])
        x = torch.tensor(xs, dtype=torch.long, device=device)
        y = torch.tensor(ys, dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, num_steps=8, num_worlds=2)
        p = out.logits.float().argmax(-1)
        em = float((p == y).all(-1).float().mean().item() * 100.0)
        tok = float((p == y).float().mean().item() * 100.0)
        lsb = float((p[:, -1] == y[:, -1]).float().mean().item() * 100.0)
        msb = float((p[:, 0] == y[:, 0]).float().mean().item() * 100.0)
        print(f"    {n_dig:2d}-digit ({n_dig/4.0:4.1f}x): EM={em:6.2f}% | tok={tok:6.2f}% | MSB={msb:5.1f}% | LSB={lsb:5.1f}%")


def run_one(task: str, lr: float = 1e-3, seed: int = 42) -> torch.nn.Module:
    print(f"\n{'='*100}\n  A/B TEST (#263): Decay-RoPE Prelude (W=256) + max_train_steps=24 on {task}\n{'='*100}")
    splits = load_protocol_splits(task, seed=seed)
    seed_everything(seed)
    model, meta = build_hyper_delta_v21_model(
        task_name=task,
        task_spec=splits.task_spec,
        tier="3m",
        T_train=DEFAULT_T_TRAIN,
        variant="hyper_delta_v21",
        randomize_depth=True,
        extra_overrides={"max_train_steps": 24},
    )
    swap_to_decay_rope_prelude(model, w_pre=256)

    tcfg = make_hyper_delta_v21_train_config(
        task_name=task,
        variant="hyper_delta_v21_decay_rope_pre",
        seed=seed,
        lr=lr,
        steps_override=None,
        eval_depths=DEFAULT_T_EVAL,
        T_train=DEFAULT_T_TRAIN,
        randomize_depth=True,
        tag="ab_decay_rope_pre",
        results_dir="results",
        lock_owner="architect-c-ab-decay-rope-pre",
        verbose=True,
    )
    tcfg.jsonl_name = f"ab_decay_rope_pre_{task}_v21.jsonl"
    rec = train_and_evaluate(model, splits, tcfg)

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"ab_decay_rope_pre_{task}_v21_lr{lr:.0e}_s{seed}.pt"
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_config": rec["model"]["config"],
            "meta": meta,
            "chosen_lr": lr,
            "seed": seed,
            "task": task,
        },
        ckpt_path,
    )

    sh, sw = model.current_sigmas()
    pre_slopes = F.softplus(model.prelude.attn.decay_raw).detach().cpu().tolist()
    cl = F.softplus(model.coda.attn.slopes_left_raw).detach().cpu().tolist()
    cr = F.softplus(model.coda.attn.slopes_right_raw).detach().cpu().tolist()
    print(f"  Learned sigmas: sigma_h={sh:.4f}, sigma_W={sw:.4f}")
    print(f"  Learned Prelude Decay: {[round(v, 4) for v in pre_slopes]}")
    print(f"  Learned Coda ALiBi L={[round(v, 4) for v in cl]} R={[round(v, 4) for v in cr]}")

    id_t = rec["eval"]["id_test"]
    ood = rec["eval"]["ood_by_T"]
    dsum = rec["eval"]["depth_scaling_summary"]
    collapse_pp = (dsum["best_score"] - ood["64"]["acc"]) * 100.0
    print(
        f"\n[AB RESULT {task}] ID={id_t['acc']*100:.2f}% (val={rec['eval']['id_val']['acc']*100:.2f}%) | "
        f"rho={dsum['spearman_rho']:+.4f} | best={dsum['best_score']*100:.2f}%@T{int(dsum['best_depth'])} | "
        f"T64={ood['64']['acc']*100:.2f}% (collapse={collapse_pp:.2f}pp) | VRAM={rec['training']['peak_vram_mb']:.1f}MB"
    )
    for t in (1, 2, 4, 8, 16, 32, 64):
        ot = ood[str(t)]
        ps = ot["per_split"]
        sp_str = " | ".join(f"{k}={v['acc']*100:5.2f}% (tok={v['token_acc']*100:5.2f}%)" for k, v in ps.items())
        print(f"  T={t:2d}: Macro={ot['acc']*100:6.2f}% | {sp_str} | {ot['flops_per_ex']/1e9:5.2f}GF | {ot['ms_per_ex']:5.2f}ms/ex")

    if task == "compositional_math_carry":
        device = torch.device("cuda:0")
        with gpu_lock(owner="architect-c-ab-carry-ext", timeout_s=600.0, max_vram_gb=4.5):
            model.to(device).eval()
            eval_extreme_carry(model, device)
            clear_cuda_cache()

    return model


def main() -> None:
    run_one("graph_reasoning", lr=1e-3, seed=42)
    run_one("compositional_math_carry", lr=1e-3, seed=42)


if __name__ == "__main__":
    main()
