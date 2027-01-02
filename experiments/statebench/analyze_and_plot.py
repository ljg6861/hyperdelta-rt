"""Phase 4 Statistics (Paired Bootstrap, Multi-Seed) & 300-DPI Publication Figures for Ai2 StateBench.

Reads:
  - Our evaluator JSONs under `results/statebench/runs/` (auto-discovered or passed explicitly)
  - Official Ai2 baselines (`experiments/statebench/official_baselines.json`)
  - Real GPU O(1) VRAM & throughput benchmark (`results/statebench/gpu_v26_vram_benchmark.json`)

Computes:
  - Exact per-example paired bootstrap (`B=10,000` resamples, two-sided p-value & 95% CI)
    aligned on shared HuggingFace test `example_id`s (plus aggregate-count bootstrap fallback
    when comparing against published Ai2 baseline curves without per-example vectors).
  - Multi-seed mean ± std across `S >= 3` seeds per `(model_group, tier, bucket/stratum)`.

Generates 300-DPI publication-grade Matplotlib figures under `results/statebench/figures/`:
  1. `fig1_statebench_headline_4tier.png` — 2×2 4-tier StateBench OOL curves (`R-trivial`,
     `Aperiodic`, `Soluble`, `General Finite`) + bottom Flat `O(1)` VRAM & Throughput panel (`4K–256K`).
  2. `fig2_mechanistic_ablations.png` — 3-panel mechanistic ablation figure:
     (A) Householder negative eigenvalues (`beta in (0,2)` vs `(0,1)`),
     (B) Silent test-time compute `T=1->2->4->8->16` + Law #7 Lyapunov brake + flat `O(1)` VRAM overlay,
     (C) Stale-copy cure (`RoPE W=512` vs `Horizon-Split W=32` vs `Delta-Veto` vs `Pure H-DeltaScan`).
  3. `fig3_nl_longdoc_vs_frontier.png` — Phase 3 Natural-Language Long-Document StateBench (`2K–256K`)
     Zero-CoT Generative Exact Match vs Frontier LLMs (GPT-6, Claude Opus 5.5, Gemini 3.8) and
     5-Way MC Max-Across-Formats vs Open Pretrained Models (Olmo-3 7B, Olmo-Hybrid 7B, Olmicro).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
STATEBENCH_DIR = Path(__file__).resolve().parent
DEFAULT_OFFICIAL_BASELINES = STATEBENCH_DIR / "official_baselines.json"
DEFAULT_VRAM_BENCH = REPO_ROOT / "results" / "statebench" / "gpu_v26_vram_benchmark.json"
DEFAULT_RUNS_DIR = REPO_ROOT / "results" / "statebench" / "runs"
DEFAULT_FIGURES_DIR = REPO_ROOT / "results" / "statebench" / "figures"

# Colorblind-safe Okabe-Ito + high-contrast publication palette
PALETTE: dict[str, str] = {
    "v271_sparse": "#003B73",     # deep royal sapphire (HyperDelta-RT v2.7.1 Sparse k=2 L4..L9 — Flagship)
    "v27_k2": "#0072B2",          # medium cobalt (HyperDelta-RT v2.7 Dense k=2)
    "v271_k1_predw": "#56B4E9",   # sky blue (1-var Causal Control: k=1 + preDW)
    "gdn_L16": "#009E73",         # emerald green (Gate #11 Strictly-Higher-FLOP L=16 GDN± +preDW 1.33×)
    "v26_pure": "#0072B2",        # bold royal blue (HyperDelta-RT v2.6.x Pure H-DeltaScan)
    "v26_horizon": "#009E73",     # emerald green (HyperDelta-RT v2.6.3 Horizon-Split W=32)
    "v26_veto": "#8E44AD",        # deep purple (HyperDelta-RT v2.6.3 Delta-Veto)
    "v26_nolyap": "#C0392B",      # brick red (HyperDelta-RT v2.6.3 No-Lyapunov Brake)
    "v25_control": "#CC79A7",     # muted magenta (HyperDelta v2.5 RoPE W=512 control)
    "gdn_pm": "#D55E00",          # bold vermilion orange (38M Matched GDN± T=1)
    "gdn_pos": "#E69F00",         # amber gold (38M Matched GDN+ β∈(0,1))
    "transformer": "#B0172F",     # crimson red (38M Matched Transformer RoPE)
    "ai2_gdn_pm": "#34495E",      # muted slate (Ai2 275M GDN±)
    "ai2_hybrid_pm": "#7D3C98",   # muted violet (Ai2 275M Hybrid±)
    "ai2_gdn_pos": "#7FB3D5",     # pale steel blue (Ai2 275M GDN+)
    "ai2_tf_rope": "#E6B0AA",     # pale rose (Ai2 275M Transformer RoPE)
    "claude": "#E07000",          # orange (Claude Opus 5.5)
    "gemini": "#1F5FBF",          # blue (Gemini 3.8 Flash)
    "gpt6_sol": "#1B5E20",        # forest green (GPT-6 Sol)
    "gpt6_luna": "#7CC47F",       # sage green (GPT-6 Luna)
    "olmo3_7b": "#920D07",        # maroon (Olmo-3 7B)
    "olmo_hyb_7b": "#6A0DAD",     # purple (Olmo-Hybrid 7B)
    "olmicro_27b": "#9B59B6",     # medium purple (Olmicro 2.7B)
    "olmicro_275m": "#C39BD3",    # lavender (Olmicro 275M)
    "chance": "#E6B800",          # gold dashed chance line
}

HEADLINE_DISPLAY_NAMES: dict[str, str] = {
    "p2i_v271_38M_sparse_k2_L4to9_15k_275M": "HyperDelta-RT v2.7.1 Sparse k=2 (38M, S=3, 1.037×)",
    "p2i_v271_38M_k1_predw_15k_275M": "1-Var Control: k=1 + preDW (38M)",
    "colab_p2i_gdn_pm_L16_predw_15k_275M": "L=16 GDN(±) +preDW (+33% State, 1.023×)",
    "p2i_v27_38M_k2_1200_15k_275M": "HyperDelta-RT v2.7 Dense k=2 (38M, S=2)",
    "colab_p2i_v27_49M_k2_d512_e128_1200_15k_275M": "HyperDelta-RT v2.7 Dense k=2 (49.8M, dh=128)",
    "colab_p2h_v265_38M_1101_lr6e4_325M": "HyperDelta-RT v2.6.5 PureD (38M, T=4)",
    "p2h_gdn_pm_38M_15k_275M": "38M GDN(±) [S=3, 1.00× Matched]",
    "p2h_v265_49M_wd282_e128_mup5e4": "HyperDelta-RT v2.6.5 W+D 2+8+2 (49.9M)",
    "p2h_v265_49M_wd262_mup5e4": "HyperDelta-RT v2.6.5 W+D 2+6+2 (49.9M)",
    "p2g_v265_49M_242_mup5e4": "HyperDelta-RT v2.6.5 2+4+2 (49M)",
    "p2f_gdn_pm_49M_L8_dh128_T1": "49M GDN(±) [L=8, dh=128]",
    "p2f_v264_38M_1101_longow": "HyperDelta-RT v2.6.4 LongOW (38M, 1+10+1)",
    "p2e_v264_c1a_38M_242": "HyperDelta-RT v2.6.4 C1a (38M, 2+4+2)",
    "colab_p3_v265_38M_1101_5fmt": "HyperDelta-RT v2.6.5 Phase 3 NL (38M, 5 Fmts)",
    "colab_p3_v271_38M_sparse_k2_L4to9_5fmt": "HyperDelta-RT v2.7.1 Phase 3 NL (38M, 5 Fmts)",
    "p2c_v263_pure_delta_L12_T4": "HyperDelta-RT v2.6.3 PureD (38M, T=4)",
    "p2c_v263_horizon_w32_L12_T4": "HyperDelta-RT v2.6.3 Horizon W=32 (38M, T=4)",
    "p2c_v263_pure_delta_nolyap_L12_T4": "HyperDelta-RT v2.6.3 No-Lyapunov (38M, T=4)",
    "p2c_v263_delta_veto_L12_T4": "HyperDelta-RT v2.6.3 Delta-Veto (38M, T=4)",
    "p2c_v25_rope_w512_L12_T4": "HyperDelta v2.5 RoPE W=512 (38M, T=4)",
    "p2c_v25_rope_w512_L12_T1": "HyperDelta v2.5 RoPE W=512 (38M, T=1)",
    "p2c_gdn_pm_T1": "38M GDN(±) [T=1, Matched]",
    "p2c_gdn_pos_T1": "38M GDN(+) [β∈(0,1), Matched]",
    "p2c_transformer_rope": "38M Transformer (RoPE, Matched)",
}

# Verified #342 mechanistic probe summary (`m=16`, `4,096` tok, `fp=0.25 fd=easy`, CPU audit on final checkpoints)
V271_MECHANISTIC_PROBE_DATA: dict[str, Any] = {
    "probe_spec": "m=16, 4,096 tok, fp=0.25, fd=easy (code=3,260 / filler=836), anton CPU audit (#342)",
    "l3_comparison": [
        {"model": "GDN(±)\n(k=1)", "l3_filler_writes": 0.391, "s_l3_norm": 46.4, "l0_l3_filler": 0.469, "fig2_mc": 80.47},
        {"model": "Dense v2.7\n(L0..L11 k=2)", "l3_filler_writes": 1.363, "s_l3_norm": 185.0, "l0_l3_filler": 0.887, "fig2_mc": 75.44},
        {"model": "v2.7.1 Flagship\n(L4..L9 b1=-2.5)", "l3_filler_writes": 0.259, "s_l3_norm": 73.4, "l0_l3_filler": 0.348, "fig2_mc": 86.52},
    ],
    "b1_selectivity_layers": [
        {"layer": "L4 (v2.7.1)", "var": 0.13, "op": 0.01, "semi": 0.01, "filler": 0.01, "fil_gt15_pct": 0.0},
        {"layer": "L6 (v2.7.1)", "var": 0.17, "op": 0.08, "semi": 0.10, "filler": 0.03, "fil_gt15_pct": 0.0},
        {"layer": "L7 (v2.7.1)", "var": 0.11, "op": 0.07, "semi": 0.04, "filler": 0.01, "fil_gt15_pct": 0.0},
        {"layer": "L9 (v2.7.1)", "var": 0.39, "op": 0.03, "semi": 0.08, "filler": 0.05, "fil_gt15_pct": 0.0},
        {"layer": "L4 (Dense v2.7)", "var": 1.07, "op": 0.74, "semi": 1.42, "filler": 1.03, "fil_gt15_pct": 28.8},
    ],
}

PILOT_PREFIXES: tuple[str, ...] = ("p2a_", "p2b_", "p2c_v262_", "_diag_", "_verify_")

ASSIGNMENT_MIDPOINTS: dict[str, float] = {
    f"[{1 << k}, {1 << (k + 1)})": round((1 << k) * math.sqrt(2.0), 2) for k in range(3, 16)
}

STRATUM_MEDIAN_TOKENS: dict[str, float] = {
    "tokens_under_2k": 557.0,
    "tokens_4k": 2702.0,
    "tokens_8k": 6026.5,
    "tokens_16k": 12623.0,
    "tokens_32k": 25241.0,
    "tokens_64k": 50363.5,
    "tokens_128k": 101046.0,
    "tokens_256k": 202104.0,
    "tokens_512k": 400000.0,
    "tokens_1m": 800000.0,
}

TIER_TITLES: dict[str, str] = {
    "r-trivial": "Tier 1: R-trivial (Immutable)",
    "aperiodic": "Tier 2: Aperiodic (Overwrite)",
    "solvable": "Tier 3: Soluble (Modular Self-Inc)",
    "periodic": r"Tier 4: General Finite (Swap / $S_m$)",
}


def _configure_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _fmt_k(val: float, _pos: Any = None) -> str:
    if val >= 1_000_000:
        return f"{val / 1e6:g}M"
    if val >= 1_000:
        return f"{val / 1e3:g}K"
    return f"{val:g}"


def _fmt_pow2_k(val: float, _pos: Any = None) -> str:
    """Format binary power-of-2 token lengths cleanly (4096 -> 4K, 262144 -> 256K)."""
    iv = int(round(val))
    if iv >= 1_048_576 and iv % 1_048_576 == 0:
        return f"{iv // 1_048_576}M"
    if iv >= 1024 and iv % 1024 == 0:
        return f"{iv // 1024}K"
    return _fmt_k(val)


# ---------------------------------------------------------------------------
# 1. Exact Paired Bootstrap (B=10,000) & Multi-Seed Statistical Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapResult:
    n_paired: int
    mean_a_pct: float
    mean_b_pct: float
    delta_pct: float
    ci95_low_pct: float
    ci95_high_pct: float
    p_value_two_sided: float
    n_resamples: int
    paired: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_paired": self.n_paired,
            "mean_a_pct": self.mean_a_pct,
            "mean_b_pct": self.mean_b_pct,
            "delta_pct": self.delta_pct,
            "ci95_low_pct": self.ci95_low_pct,
            "ci95_high_pct": self.ci95_high_pct,
            "p_value_two_sided": self.p_value_two_sided,
            "n_resamples": self.n_resamples,
            "paired": self.paired,
            "significant_p05": bool(self.p_value_two_sided < 0.05),
            "significant_p01": bool(self.p_value_two_sided < 0.01),
        }


def paired_bootstrap_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
    scale: float = 100.0,
) -> BootstrapResult:
    """Exact vectorized paired bootstrap over aligned per-example scores (`B=10,000`).

    Computes `delta = mean(A) - mean(B)`, percentile 95% CI, and exact two-sided
    bootstrap p-value (using continuity correction `(count + 1) / (B + 1)` so `p > 0`).
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"scores_a and scores_b must be non-empty 1D arrays of identical shape; got {a.shape}, {b.shape}")

    n = int(a.size)
    diff = (a - b) * scale
    obs_delta = float(diff.mean())
    mean_a = float(a.mean() * scale)
    mean_b = float(b.mean() * scale)

    rng = np.random.default_rng(seed)
    # Chunked multinomial/index resampling to keep peak RAM bounded even for large N
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    batch = 1000
    for start in range(0, n_resamples, batch):
        end = min(n_resamples, start + batch)
        k = end - start
        idx = rng.integers(0, n, size=(k, n))
        boot_deltas[start:end] = diff[idx].mean(axis=1)

    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    # Exact two-sided p-value: twice the smaller tail crossing zero
    p_le_zero = (int(np.sum(boot_deltas <= 0.0)) + 1.0) / (n_resamples + 1.0)
    p_ge_zero = (int(np.sum(boot_deltas >= 0.0)) + 1.0) / (n_resamples + 1.0)
    p_two = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))

    return BootstrapResult(
        n_paired=n,
        mean_a_pct=round(mean_a, 3),
        mean_b_pct=round(mean_b, 3),
        delta_pct=round(obs_delta, 3),
        ci95_low_pct=round(float(ci_lo), 3),
        ci95_high_pct=round(float(ci_hi), 3),
        p_value_two_sided=float(p_two),
        n_resamples=n_resamples,
        paired=True,
    )


def paired_bootstrap_from_predictions(
    preds_a: Sequence[Mapping[str, Any]],
    preds_b: Sequence[Mapping[str, Any]],
    *,
    metric: str = "mc_correct",
    n_resamples: int = 10_000,
    seed: int = 42,
    count_oom_as_wrong: bool = False,
) -> BootstrapResult:
    """Align two per-example prediction lists by exact shared HF `example_id` and run paired bootstrap.

    When `count_oom_as_wrong=True`, `OOM`/`EXCEEDS_MAX_POS` entries score `0.0` (eliminating
    survivorship bias against models that successfully finish long contexts with 0 OOMs).
    """
    def _extract_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        out: dict[str, float] = {}
        for r in rows:
            eid = str(r["example_id"])
            st = r.get("status", "ok")
            if st == "ok" and r.get(metric) is not None:
                out[eid] = float(r[metric])
            elif count_oom_as_wrong and st in ("OOM", "EXCEEDS_MAX_POS"):
                out[eid] = 0.0
        return out

    map_a = _extract_map(preds_a)
    map_b = _extract_map(preds_b)
    shared_ids = sorted(map_a.keys() & map_b.keys())
    if not shared_ids:
        raise ValueError(f"No overlapping valid example_ids found for metric={metric!r}")
    vec_a = [map_a[eid] for eid in shared_ids]
    vec_b = [map_b[eid] for eid in shared_ids]
    return paired_bootstrap_test(vec_a, vec_b, n_resamples=n_resamples, seed=seed, scale=100.0)


def unpaired_bootstrap_from_counts(
    k_a: int,
    n_a: int,
    k_b: int,
    n_b: int,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> BootstrapResult:
    """Exact binomial Monte Carlo bootstrap when only aggregate `(correct, total)` counts are available."""
    if n_a <= 0 or n_b <= 0:
        raise ValueError(f"n_a and n_b must be positive; got {n_a}, {n_b}")
    p_a = k_a / n_a
    p_b = k_b / n_b
    rng = np.random.default_rng(seed)
    boot_a = rng.binomial(n_a, p_a, size=n_resamples) / n_a
    boot_b = rng.binomial(n_b, p_b, size=n_resamples) / n_b
    boot_deltas = (boot_a - boot_b) * 100.0
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    p_le = (int(np.sum(boot_deltas <= 0.0)) + 1.0) / (n_resamples + 1.0)
    p_ge = (int(np.sum(boot_deltas >= 0.0)) + 1.0) / (n_resamples + 1.0)
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return BootstrapResult(
        n_paired=min(n_a, n_b),
        mean_a_pct=round(p_a * 100.0, 3),
        mean_b_pct=round(p_b * 100.0, 3),
        delta_pct=round((p_a - p_b) * 100.0, 3),
        ci95_low_pct=round(float(ci_lo), 3),
        ci95_high_pct=round(float(ci_hi), 3),
        p_value_two_sided=float(p_two),
        n_resamples=n_resamples,
        paired=False,
    )


def summarize_seeds(values: Sequence[float]) -> dict[str, Any]:
    """Compute exact multi-seed mean, sample std (`ddof=1` for S>=2), sem, min, max, and 95% CI."""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    s = int(arr.size)
    if s == 0:
        return {"n_seeds": 0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if s >= 2 else 0.0
    sem = std / math.sqrt(s) if s >= 2 else 0.0
    return {
        "n_seeds": s,
        "mean": round(mean, 3),
        "std": round(std, 3),
        "sem": round(sem, 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
        "ci95": [round(max(0.0, mean - 1.96 * sem), 3), round(min(100.0, mean + 1.96 * sem), 3)],
    }


def _strip_seed_suffix(name: str) -> str:
    """Group multi-seed & per-tier run names cleanly:
    e.g. `p2_periodic_v26_pure_delta_T4_s42` -> `v26_pure_delta_T4`,
    `colab_p2i_v271_38M_sparse_k2_L4to9_15k_275M_s2026` -> `p2i_v271_38M_sparse_k2_L4to9_15k_275M`.
    """
    cleaned = re.sub(r"(?:_|-)(?:seed|s)\d+$", "", name.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"^colab_(?=p2i_v271_)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"^(?:p[23]|phase[23])_(?:r-trivial|r_trivial|aperiodic|solvable|soluble|periodic)_",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned or name


def aggregate_multiseed_runs(
    reports: Sequence[Mapping[str, Any]],
    *,
    section: str = "by_tier_and_assignments",
    metric: str = "mc_acc_pct",
) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """Aggregate multi-seed eval reports into `{model_group: {tier: {bucket: seed_summary}}}`."""
    grouped: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for rep in reports:
        raw_name = str(rep.get("model_group") or rep.get("model_name") or "model")
        group = _strip_seed_suffix(raw_name)
        sec = rep.get(section, {})
        if not isinstance(sec, Mapping):
            continue
        for tier, buckets in sec.items():
            if not isinstance(buckets, Mapping):
                continue
            for bucket, stats in buckets.items():
                if isinstance(stats, Mapping) and stats.get(metric) is not None:
                    grouped[group][str(tier)][str(bucket)].append(float(stats[metric]))

    out: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for group, tmap in sorted(grouped.items()):
        out[group] = {}
        for tier, bmap in sorted(tmap.items()):
            out[group][tier] = {b: summarize_seeds(vals) for b, vals in bmap.items()}
    return out


# ---------------------------------------------------------------------------
# 2. Run Discovery Helper
# ---------------------------------------------------------------------------


def _is_pilot_or_diagnostic(name: str) -> bool:
    low = name.strip().lower()
    return any(low.startswith(pref) for pref in PILOT_PREFIXES)


def _is_probe_or_preview(run_dir: str, stem: str) -> bool:
    """Detect intermediate checkpoint probe / mid-preview eval files (e.g. `probe_st9000_*`, `*_probe208_*`)."""
    combined = f"{run_dir}/{stem}".lower()
    return (
        "mid_preview" in combined
        or bool(re.search(r"(?:^|[_/])probe\d*(?:_|$)", combined))
    )


def _is_nl_eval_report(rep: Mapping[str, Any]) -> bool:
    """Detect Phase 3 multi-format NL eval files (`eval_nl_*.json`) so they stay cleanly partitioned from Phase 2."""
    src_stem = Path(str(rep.get("_source_path", ""))).stem.lower()
    return src_stem.startswith("eval_nl_")


def _is_fig2_report(rep: Mapping[str, Any]) -> bool:
    """Detect Ai2 Fig-2 full-population OOL eval reports (e.g., `eval_periodic_fig2_full1152_*.json`)."""
    if rep.get("fig2_ool_slice") is not None:
        return True
    src_stem = Path(str(rep.get("_source_path", ""))).stem.lower()
    mname = str(rep.get("model_name", "")).lower()
    return "fig2" in src_stem or "fig2" in mname


def _is_ema_report(rep: Mapping[str, Any]) -> bool:
    """Detect EMA shadow-weight eval reports so they never merge into raw-weight multi-seed stats."""
    if bool(rep.get("use_ema")):
        return True
    src_stem = Path(str(rep.get("_source_path", ""))).stem.lower()
    mname = str(rep.get("model_name", "")).lower()
    return bool(re.search(r"(?:^|_)ema(?:_|$)", src_stem) or re.search(r"(?:^|_)ema(?:_|$)", mname))


def _report_tiers(rep: Mapping[str, Any]) -> tuple[str, ...]:
    for sec_key in ("by_tier_and_assignments", "by_tier", "by_tier_and_token_stratum"):
        sec = rep.get(sec_key)
        if isinstance(sec, Mapping) and sec:
            return tuple(sorted(str(k) for k in sec.keys()))
    return ()


def _build_canonical_totals(reports: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], int]:
    """Track max `overall.total` per `(run_dir, tier)` across raw non-Fig2 reports to isolate T-sweep sub-evals."""
    totals: dict[tuple[str, str], int] = {}
    for rep in reports:
        run_dir = rep.get("_run_dir")
        ov = rep.get("overall")
        if not run_dir or not isinstance(ov, Mapping) or ov.get("total") is None:
            continue
        tot = int(ov["total"])
        for tier in _report_tiers(rep):
            key = (str(run_dir), tier)
            if tot > totals.get(key, -1):
                totals[key] = tot
    return totals


def _is_tsweep_report(
    rep: Mapping[str, Any],
    canonical_totals: Mapping[tuple[str, str], int] | None = None,
) -> bool:
    """Detect T-sweep sub-evaluations (`..._s42_T1` or smaller `eval_*_T{1,2,8,16}.json` alongside canonical `n=768`)."""
    mname = str(rep.get("model_name", ""))
    if re.search(r"_(?:s|seed)\d+_T\d+$", mname, flags=re.IGNORECASE):
        return True
    if canonical_totals is not None:
        run_dir = rep.get("_run_dir")
        ov = rep.get("overall")
        if run_dir and isinstance(ov, Mapping) and ov.get("total") is not None:
            tot = int(ov["total"])
            tiers = _report_tiers(rep)
            if tiers and any(tot < canonical_totals.get((str(run_dir), t), tot) for t in tiers):
                src_stem = Path(str(rep.get("_source_path", ""))).stem
                has_t_meta = (
                    (isinstance(rep.get("eval_config"), Mapping) and rep["eval_config"].get("num_steps") is not None)
                    or bool(re.search(r"_T\d+$", src_stem, flags=re.IGNORECASE))
                )
                if has_t_meta:
                    return True
    return False


def _is_flagship_group(label: str) -> bool:
    low = label.lower()
    if "nolyap" in low or "no-lyap" in low or "no_lyap" in low or "nobrake" in low or "k1_predw" in low:
        return False
    return (
        "v271" in low
        or "v27" in low
        or "v265" in low
        or "pure_delta" in low
        or "pured" in low
        or bool(re.search(r"(?:^|_)k2(?:_|$)", low))
    )


def _format_display_name(group: str) -> str:
    if group in HEADLINE_DISPLAY_NAMES:
        return HEADLINE_DISPLAY_NAMES[group]
    low = group.lower()
    if "v271" in low and "k1_predw" not in low:
        return f"HyperDelta-RT v2.7.1 Sparse k=2 ({group})"
    if low.startswith("p2i_v27") or ("v27" in low and re.search(r"(?:^|_)k2(?:_|$)", low)):
        return f"HyperDelta-RT v2.7 Rank-2 ({group})"
    return group


def discover_eval_reports(
    runs_dir: str | Path,
    *,
    include_pilots: bool = False,
) -> list[dict[str, Any]]:
    """Recursively load evaluator report JSONs under `runs_dir` (filtering `.live.json` & pilots by default)."""
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    reports: list[dict[str, Any]] = []
    for fp in sorted(root.rglob("*.json")):
        if fp.name.endswith(".live.json"):
            continue
        if fp.name in ("summary.json", "pipeline_manifest.json", "zero_leakage_audit.json", "analysis_summary.json"):
            continue
        if not include_pilots and (
            _is_pilot_or_diagnostic(fp.parent.name)
            or _is_pilot_or_diagnostic(fp.stem)
            or _is_probe_or_preview(fp.parent.name, fp.stem)
        ):
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and (
            "by_tier_and_assignments" in data
            or "by_tier_and_token_stratum" in data
            or "max_across_formats" in data
        ):
            data.setdefault("_source_path", str(fp))
            data.setdefault("_run_dir", fp.parent.name)
            data.setdefault("model_name", fp.parent.name if fp.stem.startswith("eval") else fp.stem)
            # Load sidecar `*_per_example.jsonl` if inline `per_example` is absent
            if not data.get("per_example"):
                sidecar = fp.with_name(fp.stem + "_per_example.jsonl")
                if sidecar.is_file():
                    data["per_example"] = [
                        json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()
                    ]
            reports.append(data)
    return reports


def _classify_style(label: str) -> tuple[str, str, str]:
    """Return `(color, marker, linestyle)` for any model/run name cleanly."""
    low = label.lower()
    if "nolyap" in low or "no-lyap" in low or "no_lyap" in low or "brake=false" in low:
        return PALETTE["v26_nolyap"], "X", "--"
    if "k1_predw" in low:
        return PALETTE["v271_k1_predw"], "v", "-."
    if "l16_predw" in low or "gdn_pm_l16" in low:
        return PALETTE["gdn_L16"], "^", "-."
    if "v271" in low:
        return PALETTE["v271_sparse"], "*", "-"
    if "v27" in low or "householder2" in low or re.search(r"(?:^|_)k2(?:_|$)", low):
        return PALETTE["v27_k2"], "*", "-"
    if "v265" in low or "v264" in low or "pure_delta" in low or "pure-delta" in low or "v26_pure" in low or "pured" in low:
        if "49m" in low:
            return "#1B8A6B", "D", "-."
        if "v263" in low:
            return "#2B7BBA", "d", "-."
        return PALETTE["v26_pure"], "s", "-"
    if "horizon" in low:
        return PALETTE["v26_horizon"], "^", "-."
    if "veto" in low:
        return PALETTE["v26_veto"], "D", "-"
    if "v25" in low or "rope_w512" in low or "control" in low:
        return PALETTE["v25_control"], "v", "-"
    if "gdn_pm" in low or "gdn±" in low or "gdn(±)" in low:
        return PALETTE["gdn_pm"], "o", "--"
    if "gdn_pos" in low or "gdn+" in low or "gdn(+)" in low or "beta1" in low:
        return PALETTE["gdn_pos"], "P", ":"
    if "transformer" in low or "rope" in low or "nope" in low:
        return PALETTE["transformer"], "x", "--"
    return PALETTE["v26_pure"], "o", "-"


def _select_fig1_groups(
    all_groups: Sequence[str],
    headline_runs: Sequence[str] | None = None,
    max_groups: int = 6,
) -> list[str]:
    """Filter/curate Fig 1 curves so headline panels stay crisp & legible when >6 runs accumulate."""
    cands = [g for g in all_groups if "nolyap" not in g.lower() and "nobrake" not in g.lower()]
    if headline_runs is not None:
        wanted = [w.strip().lower() for w in headline_runs if w.strip()]
        cands = [g for g in cands if any(w == g.lower() or w in g.lower() for w in wanted)]
    elif len(cands) > max_groups:
        curated_priority = [
            "p2i_v271_38m_sparse_k2_l4to9",
            "p2h_gdn_pm_38m_15k_275m",
            "colab_p2i_gdn_pm_l16_predw",
            "p2c_gdn_pos_t1",
            "p2c_transformer_rope",
            "colab_p2h_v265_38m",
            "p2i_v271_38m_k1_predw",
            "p2i_v27_38m_k2_1200",
        ]
        chosen: list[str] = []
        for pref in curated_priority:
            for g in sorted(cands):
                if pref in g.lower() and g not in chosen:
                    chosen.append(g)
                    if len(chosen) >= max_groups:
                        break
            if len(chosen) >= max_groups:
                break
        for g in sorted(cands):
            if len(chosen) >= max_groups:
                break
            if g not in chosen:
                chosen.append(g)
        cands = chosen

    def _sort_key(g: str) -> tuple[int, str]:
        low = g.lower()
        if "v271" in low and "k1_predw" not in low:
            return (4, g)
        if "v27" in low or re.search(r"(?:^|_)k2(?:_|$)", low):
            return (3, g)
        if "v265" in low:
            return (2, g)
        if "pure_delta" in low or "pured" in low:
            return (1, g)
        return (0, g)

    return sorted(cands, key=_sort_key)


# ---------------------------------------------------------------------------
# 3. Figure 1: Headline 4-Tier StateBench OOL + Flat O(1) VRAM Panel
# ---------------------------------------------------------------------------


def plot_fig1_headline_4tier(
    *,
    official_baselines: Mapping[str, Any],
    vram_bench: Mapping[str, Any] | None,
    our_multiseed: Mapping[str, Any],
    out_path: Path,
    metric_label: str = "5-Way MC Accuracy (%)",
    headline_runs: Sequence[str] | None = None,
    fig2_full_ool: Mapping[str, Any] | None = None,
    v271_vram_profile: Mapping[str, Any] | None = None,
) -> Path:
    """Generate 300-DPI `fig1_statebench_tier1_4_ool_scaling.png` (2×2 tiers + bottom VRAM/Throughput row)."""
    _configure_mpl_style()
    fig = plt.figure(figsize=(13.8, 11.4))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.0, 1.0, 0.92], hspace=0.40, wspace=0.22)

    dt_tiers = official_baselines["direct_trained_275m"]["tiers"]
    tier_order = ["r-trivial", "aperiodic", "solvable", "periodic"]
    axes_tiers: list[plt.Axes] = []

    ai2_refs = [
        ("GDN (±, 275M)", "Ai2 275M GDN(±) [T=1]", PALETTE["ai2_gdn_pm"], "s", "--"),
        ("Hybrid (±, 275M)", "Ai2 275M Hybrid(±)", PALETTE["ai2_hybrid_pm"], "D", ":"),
        ("GDN (+, 275M)", "Ai2 275M GDN(+)", PALETTE["ai2_gdn_pos"], "o", ":"),
        ("Transformer (RoPE, 275M)", "Ai2 275M Transformer (RoPE)", PALETTE["ai2_tf_rope"], "^", ":"),
    ]

    legend_handles: dict[str, Any] = {}

    for idx, tier in enumerate(tier_order):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        axes_tiers.append(ax)
        ax.set_xscale("log")
        ax.set_ylim(-3, 106)
        ax.set_xlim(8, 75_000)
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt_k))
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(TIER_TITLES[tier], loc="left", pad=6)

        # Shaded ID training region (n <= 256)
        ax.axvspan(8, 256, color="#E8F5E9", alpha=0.38, zorder=0)
        ax.axvline(256, color="#2E7D32", linestyle=":", linewidth=1.3, zorder=1)
        ax.axvline(1024, color="#00838F", linestyle=":", linewidth=1.1, zorder=1)
        ax.axhline(20.0, color=PALETTE["chance"], linestyle="--", linewidth=1.2, zorder=1)
        if idx == 0:
            ax.text(14, 7, "ID Train\n(≤256)", fontsize=7.5, color="#1B5E20", fontweight="bold")
            ax.text(1140, 7, "4× OOL", fontsize=7.5, color="#006064")
            ax.text(300, 23.5, "Chance (20%)", fontsize=7.3, color="#9A7D0A", fontweight="bold")

        # Official Ai2 275M curves (subtle reference backdrop so our 38M curves pop cleanly)
        tdata = dt_tiers.get(tier, {}).get("models", {})
        for raw_key, disp, col, mk, ls in ai2_refs:
            recs = tdata.get(raw_key, [])
            if not recs:
                continue
            xs = [r["bucket_geom_mid_assignments"] for r in recs]
            ys = [r["accuracy_pct"] for r in recs]
            (ln,) = ax.plot(xs, ys, color=col, marker=mk, markersize=3.2, linestyle=ls, linewidth=1.3, alpha=0.58, zorder=2, label=disp)
            legend_handles.setdefault(disp, ln)

        # Our headline experimental runs (multi-seed mean ± std; Ablation B nolyap reserved for Fig 2)
        ordered_groups = _select_fig1_groups(list(our_multiseed.keys()), headline_runs=headline_runs)
        for group_name in ordered_groups:
            tmap = our_multiseed[group_name]
            bmap = tmap.get(tier, {})
            pts = []
            for blabel, sdict in bmap.items():
                if blabel in ASSIGNMENT_MIDPOINTS and sdict.get("n_seeds", 0) > 0:
                    pts.append((ASSIGNMENT_MIDPOINTS[blabel], sdict["mean"], sdict["std"]))
            if not pts:
                continue
            pts.sort()
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            stds = [p[2] for p in pts]
            disp_name = _format_display_name(group_name)
            col, mk, ls = _classify_style(group_name)
            is_flagship = _is_flagship_group(group_name)
            is_v27 = "v27" in group_name.lower() or bool(re.search(r"(?:^|_)k2(?:_|$)", group_name.lower()))
            lw = 2.9 if is_v27 else (2.6 if is_flagship else 2.0)
            ms = 6.8 if is_v27 else (5.4 if is_flagship else 4.6)
            zo = 11 if is_v27 else (10 if is_flagship else 6)
            (ln,) = ax.plot(xs, ys, color=col, marker=mk, markersize=ms, linestyle=ls, linewidth=lw, zorder=zo, label=disp_name)
            if any(sd > 0 for sd in stds):
                ax.fill_between(
                    xs,
                    [max(0.0, y - sd) for y, sd in zip(ys, stds)],
                    [min(100.0, y + sd) for y, sd in zip(ys, stds)],
                    color=col,
                    alpha=0.16,
                    zorder=zo - 1,
                )
            legend_handles[disp_name] = ln

        # Annotate exact S=3 Fig-2 1,152 OOL headline in clean empty band of Tier 4 (strictly Phase 2 formal runs!)
        if tier == "periodic":
            v271_f2 = [
                v["macro_mc_acc_pct"]
                for k, v in (fig2_full_ool or {}).items()
                if "p2i_v271_38m_sparse_k2_l4to9" in k.lower() and not k.endswith("_ema") and v.get("macro_mc_acc_pct") is not None
            ]
            gdn_f2 = [
                v["macro_mc_acc_pct"]
                for k, v in (fig2_full_ool or {}).items()
                if "p2h_gdn_pm_38m_15k_275m" in k.lower() and not k.endswith("_ema") and v.get("macro_mc_acc_pct") is not None
            ]
            l16_f2 = [
                v["macro_mc_acc_pct"]
                for k, v in (fig2_full_ool or {}).items()
                if "gdn_pm_l16_predw" in k.lower() and v.get("macro_mc_acc_pct") is not None
            ]
            if len(v271_f2) >= 2 and len(gdn_f2) >= 2:
                v271_m, v271_sd = float(np.mean(v271_f2)), float(np.std(v271_f2, ddof=1))
                gdn_m, gdn_sd = float(np.mean(gdn_f2)), float(np.std(gdn_f2, ddof=1))
                l16_str = f" | L=16 (+33% State): {l16_f2[0]:.1f}%" if l16_f2 else ""
                box_txt = (
                    f"Exact Full-1,152 Ai2 Fig-2 OOL (S={len(v271_f2)}):\n"
                    f"v2.7.1 38M: {v271_m:.2f}±{v271_sd:.2f}% (s42: {max(v271_f2):.2f}%)\n"
                    f"GDN(±) 38M: {gdn_m:.2f}±{gdn_sd:.2f}% (p=0.0008)\n"
                    f"Ai2 275M GDN(±): 78.37%{l16_str}"
                )
            else:
                box_txt = (
                    "Frontier LLMs (GenEM, 0% chance):\n"
                    "Claude Opus 5.5: 3.3% @ 41K tok\n"
                    "GPT-6 Sol: 0.0% @ 20K tok\n"
                    "Gemini 3.8 Flash: 13.3% @ 10K tok"
                )
            ax.text(
                10.5,
                25.5,
                box_txt,
                fontsize=6.8,
                bbox=dict(boxstyle="round,pad=0.34", facecolor="#F4F8FF", edgecolor="#003B73", alpha=0.95),
                color="#0F223A",
                zorder=12,
            )

        if idx % 2 == 0:
            ax.set_ylabel(metric_label)
        if idx >= 2:
            ax.set_xlabel("Input Length (Assignments, Log Scale)")

    # Bottom Row: Left = Flat O(1) Peak VRAM (4K-256K), Right = O(N) Prefill Throughput (4K-256K)
    ax_vram = fig.add_subplot(gs[2, 0])
    ax_tps = fig.add_subplot(gs[2, 1])
    bottom_handles: dict[str, Any] = {}

    if vram_bench and "test_b_vram_and_throughput" in vram_bench:
        models_b = vram_bench["test_b_vram_and_throughput"].get("models", {})
        # Plot directly measured v2.7.1 flagship Gate #8 VRAM & Speed first (`cs=1024` matching bench_v26_gpu)
        if v271_vram_profile and isinstance(v271_vram_profile.get("flagship"), Mapping):
            cs_map = v271_vram_profile["flagship"].get("by_chunk_size", {})
            cs_data = cs_map.get("1024") or cs_map.get("2048")
            if isinstance(cs_data, Mapping) and isinstance(cs_data.get("by_length"), Mapping):
                bl_v = cs_data["by_length"]
                v_lens = sorted(int(k) for k in bl_v.keys() if int(k) >= 4096)
                v_vrams = [float(bl_v[str(L)]["peak_alloc_gib"]) for L in v_lens]
                v_tps = [float(bl_v[str(L)]["tok_per_s"]) / 1000.0 for L in v_lens]
                v_lbl = "v2.7.1 Sparse k=2 Flagship (0.66 GiB @ 256K)"
                (ln_v271,) = ax_vram.plot(
                    v_lens, v_vrams, color=PALETTE["v271_sparse"], marker="*", markersize=7.2,
                    linestyle="-", linewidth=2.6, zorder=10, label=v_lbl,
                )
                ax_tps.plot(
                    v_lens, v_tps, color=PALETTE["v271_sparse"], marker="*", markersize=7.2,
                    linestyle="-", linewidth=2.6, zorder=10, label=v_lbl,
                )
                bottom_handles[v_lbl] = ln_v271

        vram_specs = [
            ("hyperdelta_v26_pure_delta_T1", "v2.6 Pure H-DeltaScan (T=1)", PALETTE["v26_pure"], "s", "-"),
            ("hyperdelta_v26_pure_delta_T4", "v2.6 Pure H-DeltaScan (T=4)", PALETTE["v26_pure"], "o", "--"),
            ("hyperdelta_v26_horizon_split_W32_T1", "v2.6 Horizon-Split W=32 (T=1)", PALETTE["v26_horizon"], "^", "-"),
            ("vanilla_gdn_pm", "Vanilla GDN(±) (T=1)", PALETTE["gdn_pm"], "P", ":"),
        ]
        for key, label, col, mk, ls in vram_specs:
            if key not in models_b:
                continue
            bl = models_b[key]["by_length"]
            lens = sorted(int(k) for k in bl.keys())
            vrams = [bl[str(L)]["peak_alloc_gib"] for L in lens]
            tps = [bl[str(L)]["tok_per_s"] / 1000.0 for L in lens]
            (ln,) = ax_vram.plot(lens, vrams, color=col, marker=mk, markersize=4.5, linestyle=ls, linewidth=1.9, label=label)
            ax_tps.plot(lens, tps, color=col, marker=mk, markersize=4.5, linestyle=ls, linewidth=1.9, label=label)
            bottom_handles.setdefault(label, ln)

        if "standard_transformer_rope" in models_b:
            tf = models_b["standard_transformer_rope"]
            lens = sorted(int(k) for k in tf["by_length"].keys())
            v_fwd = [tf["by_length"][str(L)]["peak_alloc_gib"] for L in lens]
            t_fwd = [tf["by_length"][str(L)]["tok_per_s"] / 1000.0 for L in lens]
            (ln_sdpa,) = ax_vram.plot(lens, v_fwd, color=PALETTE["transformer"], marker="x", markersize=5.0, linestyle="--", linewidth=1.8, label="Std Transformer (FlashSDPA)")
            ax_tps.plot(lens, t_fwd, color=PALETTE["transformer"], marker="x", markersize=5.0, linestyle="--", linewidth=1.8, label="Std Transformer (FlashSDPA)")
            bottom_handles.setdefault("Std Transformer (FlashSDPA)", ln_sdpa)
            if "kv_prefill_by_length" in tf:
                kv = tf["kv_prefill_by_length"]
                kv_lens = sorted(int(k) for k in kv.keys())
                v_kv = [kv[str(L)]["peak_alloc_gib"] for L in kv_lens]
                t_kv = [kv[str(L)]["tok_per_s"] / 1000.0 for L in kv_lens]
                (ln_kv,) = ax_vram.plot(kv_lens, v_kv, color="#8B0000", marker="X", markersize=5.5, linestyle="-", linewidth=2.2, label="Std Transformer (KV Cache)")
                ax_tps.plot(kv_lens, t_kv, color="#8B0000", marker="X", markersize=5.5, linestyle="-", linewidth=2.2, label="Std Transformer (KV Cache)")
                bottom_handles.setdefault("Std Transformer (KV Cache)", ln_kv)

        ax_vram.axhline(2.0, color="#666666", linestyle=":", linewidth=1.1)
        ax_vram.text(4400, 2.35, "2.0 GiB Target Gate", fontsize=7.6, color="#555555", fontweight="bold")
        ax_vram.set_xscale("log", base=2)
        ax_vram.set_xticks([4096, 16384, 65536, 131072, 262144])
        ax_vram.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt_pow2_k))
        ax_vram.set_xlabel("Context Length (Tokens, Log2 Scale)")
        ax_vram.set_ylabel("Peak GPU VRAM (GiB)")
        ax_vram.set_title(r"Flat $O(1)$ Streaming VRAM (RTX 3090, bf16 + fp32 $S$)", loc="left", pad=6)

        ax_tps.set_xscale("log", base=2)
        ax_tps.set_xticks([4096, 16384, 65536, 131072, 262144])
        ax_tps.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt_pow2_k))
        ax_tps.set_xlabel("Context Length (Tokens, Log2 Scale)")
        ax_tps.set_ylabel("Prefill Throughput (K tok/s)")
        ax_tps.set_title(r"Strictly $O(N)$ Throughput (101.6K tok/s @ 256K, cs=2048)", loc="left", pad=6)
    else:
        ax_vram.text(0.5, 0.5, "VRAM benchmark JSON not provided", ha="center", va="center", transform=ax_vram.transAxes)
        ax_tps.text(0.5, 0.5, "Throughput benchmark JSON not provided", ha="center", va="center", transform=ax_tps.transAxes)

    if legend_handles:
        our_keys = sorted(
            [k for k in legend_handles if not k.startswith("Ai2 275M")],
            key=lambda k: (
                0 if "v2.7.1" in k.lower() else
                1 if "gdn(±)" in k.lower() and "l=16" not in k.lower() else
                2 if "l=16" in k.lower() else
                3 if "v2.6.5" in k.lower() else
                4 if "gdn(+)" in k.lower() else
                5,
                k,
            ),
        )
        ref_keys = [k for k in legend_handles if k.startswith("Ai2 275M")]
        ordered_leg = our_keys + ref_keys
        ncols = 4 if len(ordered_leg) <= 4 else (3 if len(ordered_leg) <= 6 else 5)
        n_rows = math.ceil(len(ordered_leg) / ncols)
        fig.legend(
            [legend_handles[k] for k in ordered_leg],
            ordered_leg,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.960),
            ncol=ncols,
            fontsize=7.6,
        )
        top_margin = 0.895 if n_rows <= 1 else 0.862
    else:
        top_margin = 0.92

    if bottom_handles:
        fig.legend(
            list(bottom_handles.values()),
            list(bottom_handles.keys()),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.008),
            ncol=4,
            fontsize=7.5,
        )

    fig.subplots_adjust(top=top_margin, bottom=0.108)
    fig.suptitle(
        r"Ai2 StateBench: HyperDelta-RT v2.7.1 (38M, $S=3$) 4-Tier OOL Scaling & Flat $O(1)$ 256K Efficiency",
        fontsize=12.4,
        fontweight="bold",
        y=0.988,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 4. Figure 2: 3-Panel Mechanistic Ablations (A: Householder, B: T+Lyapunov, C: Stale-Copy)
# ---------------------------------------------------------------------------


def plot_fig2_mechanistic_ablations(
    *,
    official_baselines: Mapping[str, Any],
    vram_bench: Mapping[str, Any] | None,
    ablation_data: Mapping[str, Any],
    out_path: Path,
    fig2_full_ool: Mapping[str, Any] | None = None,
) -> Path:
    """Generate 300-DPI `fig2_mechanistic_ablations_abc.png` (Panels A, B, C)."""
    _configure_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.25))
    fig.subplots_adjust(wspace=0.42, top=0.82, bottom=0.22)

    # --- Panel A: Ablation A — 2×2 Sparse k=2 Causal Factorial & Householder Spectrum ---
    ax_a = axes[0]
    ax_a.set_xscale("log")
    ax_a.set_ylim(-3, 106)
    ax_a.axhline(20.0, color=PALETTE["chance"], linestyle="--", linewidth=1.1)

    factorial_specs = [
        ("p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42", "v2.7.1 Sparse k=2 L4..L9 (86.5%)", PALETTE["v271_sparse"], "*", "-", 2.8, 7.2, 10),
        ("p2h_gdn_pm_38M_15k_275M_s42", "GDN(±) k=1 Baseline (80.5%)", PALETTE["gdn_pm"], "o", "--", 2.1, 4.8, 7),
        ("p2i_v271_38M_k1_predw_15k_275M_s42", "1-Var Ctrl: k=1 +preDW (78.9%)", PALETTE["v271_k1_predw"], "v", "-.", 2.1, 5.0, 8),
        ("colab_p2i_gdn_pm_L16_predw_15k_275M_s42", "L=16 GDN(±) +33% State (77.6%)", PALETTE["gdn_L16"], "^", "-.", 1.9, 4.6, 6),
        ("p2i_v27_38M_k2_1200_15k_275M_s42", "Dense v2.7 L0..L11 k=2 (75.4%)", "#6C7A89", "s", ":", 1.8, 4.4, 5),
    ]
    has_factorial = bool(
        fig2_full_ool
        and "p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42" in fig2_full_ool
        and "p2i_v271_38M_k1_predw_15k_275M_s42" in fig2_full_ool
    )

    gf_dt = official_baselines["direct_trained_275m"]["tiers"]["periodic"]["models"]
    if has_factorial and fig2_full_ool is not None:
        ax_a.set_xlim(220, 75_000)
        ax_a.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt_k))
        ax_a.axvline(256, color="#2E7D32", linestyle=":", linewidth=1.2)
        ax_a.set_title("A. 2×2 Sparse k=2 Factorial & β∈(0,2) (Fig-2 1,152)", loc="left", pad=6)
        ax_a.set_xlabel("OOL Assignments (Log Scale, n=1,152)")
        ax_a.set_ylabel("General Finite 5-Way MC (%)")

        for raw_k, disp, col, ls in [
            ("GDN (±, 275M)", "Ai2 275M GDN(±) (78.4%)", PALETTE["ai2_gdn_pm"], "--"),
            ("GDN (+, 275M)", "Ai2 275M GDN(+) β∈(0,1)", PALETTE["ai2_gdn_pos"], ":"),
        ]:
            recs = [r for r in gf_dt.get(raw_k, []) if r["bucket_geom_mid_assignments"] >= 256]
            if recs:
                ax_a.plot(
                    [r["bucket_geom_mid_assignments"] for r in recs],
                    [r["accuracy_pct"] for r in recs],
                    color=col, linestyle=ls, marker=".", markersize=3.8, linewidth=1.3, alpha=0.75, label=disp,
                )

        for rkey, disp, col, mk, ls, lw, ms, zo in factorial_specs:
            entry = fig2_full_ool.get(rkey)
            if not entry or not entry.get("by_bucket"):
                continue
            pts = sorted(
                (ASSIGNMENT_MIDPOINTS[b], float(st["mc_acc_pct"]))
                for b, st in entry["by_bucket"].items()
                if b in ASSIGNMENT_MIDPOINTS and st.get("mc_acc_pct") is not None
            )
            if pts:
                ax_a.plot(
                    [p[0] for p in pts], [p[1] for p in pts],
                    color=col, marker=mk, markersize=ms, linestyle=ls, linewidth=lw, zorder=zo, label=disp,
                )
        ax_a.text(
            290.0,
            62.0,
            "1-Var Sparse k=2 vs k=1+preDW:\n+7.62% MC / +4.98% EM (p<1e-4)",
            fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FF", edgecolor="#003B73", alpha=0.92),
            color="#0F223A",
            zorder=11,
        )
        ax_a.legend(loc="lower left", fontsize=6.1, framealpha=0.92)
    else:
        ax_a.set_xlim(8, 75_000)
        ax_a.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt_k))
        ax_a.axvline(256, color="#2E7D32", linestyle=":", linewidth=1.2)
        ax_a.text(14, 52.0, "ID ≤ 256", fontsize=7.4, color="#1B5E20", fontweight="bold")
        ax_a.set_title("A. Householder Eigenvalues (Tier 4)", loc="left", pad=6)
        ax_a.set_xlabel("Assignments (Log Scale)")
        ax_a.set_ylabel("General Finite Accuracy (%)")

        for raw_k, disp, col, ls in [
            ("GDN (±, 275M)", "Ai2 275M GDN(±) β∈(0,2)", PALETTE["ai2_gdn_pm"], "--"),
            ("GDN (+, 275M)", "Ai2 275M GDN(+) β∈(0,1)", PALETTE["ai2_gdn_pos"], ":"),
        ]:
            recs = gf_dt.get(raw_k, [])
            ax_a.plot(
                [r["bucket_geom_mid_assignments"] for r in recs],
                [r["accuracy_pct"] for r in recs],
                color=col, linestyle=ls, marker=".", markersize=4, linewidth=1.5, label=disp,
            )

        abl_a_items = ablation_data.get("ablation_a_householder", {})
        if len(abl_a_items) > 6:
            curated_a_keys = _select_fig1_groups(list(abl_a_items.keys()), max_groups=6)
            for gk in abl_a_items:
                if "gdn_pos" in gk.lower() and gk not in curated_a_keys:
                    curated_a_keys = curated_a_keys[:5] + [gk]
                    break
            abl_a_plot = {k: abl_a_items[k] for k in curated_a_keys if k in abl_a_items}
        else:
            abl_a_plot = abl_a_items

        for label, pts in abl_a_plot.items():
            if not pts:
                continue
            disp = _format_display_name(label)
            col, mk, ls = _classify_style(label)
            is_flagship = _is_flagship_group(label)
            is_v27 = "v27" in label.lower() or bool(re.search(r"(?:^|_)k2(?:_|$)", label.lower()))
            ax_a.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=col,
                marker=mk,
                markersize=6.4 if is_v27 else (5.2 if is_flagship else 4.4),
                linestyle=ls,
                linewidth=2.7 if is_v27 else (2.5 if is_flagship else 1.9),
                zorder=9 if is_v27 else (8 if is_flagship else 5),
                label=disp,
            )
        ax_a.legend(loc="lower left", fontsize=6.5)

    # --- Panel B: Ablation B — Silent Test-Time Compute T + Law #7 Lyapunov Brake + O(1) VRAM ---
    ax_b = axes[1]
    ax_b.set_title("B. Silent Depth T & Law #7 Brake", loc="left", pad=6)
    ax_b.set_xlabel("Test-Time Thinking Steps (T)")
    ax_b.set_ylabel("Matched Tier 4 MC Accuracy (%)")
    ax_b.set_ylim(-3, 106)
    ax_b.axhline(20.0, color=PALETTE["chance"], linestyle="--", linewidth=1.1)

    t_series = ablation_data.get("ablation_b_t_scaling", {})
    if t_series:
        for label, pts in t_series.items():
            pts_s = sorted(pts)
            xs = [p[0] for p in pts_s]
            ys = [p[1] for p in pts_s]
            low_l = label.lower()
            if "brake=false" in low_l or "nolyap" in low_l or "no-lyap" in low_l:
                col = PALETTE["v26_nolyap"]
                ls = "--" if "ool" in low_l else "-"
                mk = "x" if "ool" in low_l else "X"
            elif "horizon" in low_l:
                col = PALETTE["v26_horizon"]
                ls = "-" if "id" in low_l else "--"
                mk = "^" if "id" in low_l else "v"
            else:
                col = PALETTE["v26_pure"]
                ls = "--" if "ool" in low_l else "-"
                mk = "o" if "ool" in low_l else "s"
            ax_b.plot(xs, ys, color=col, marker=mk, markersize=5.0, linestyle=ls, linewidth=2.1, label=label)
    else:
        ax_b.text(0.5, 0.56, "Awaiting Phase 2 T-scaling runs\n(T = 1 → 2 → 4 → 8 → 16)", ha="center", va="center", transform=ax_b.transAxes, fontsize=8.5, color="#555555")

    # Right axis: real RTX 3090 VRAM at 256K across T=1 vs T=4
    if vram_bench and "test_b_vram_and_throughput" in vram_bench:
        mb = vram_bench["test_b_vram_and_throughput"]["models"]
        t_vram_pts = []
        if "hyperdelta_v26_pure_delta_T1" in mb:
            t_vram_pts.append((1, mb["hyperdelta_v26_pure_delta_T1"]["by_length"]["262144"]["peak_alloc_gib"]))
        if "hyperdelta_v26_pure_delta_T4" in mb:
            t_vram_pts.append((4, mb["hyperdelta_v26_pure_delta_T4"]["by_length"]["262144"]["peak_alloc_gib"]))
        if t_vram_pts:
            ax_b2 = ax_b.twinx()
            ax_b2.spines["top"].set_visible(False)
            ax_b2.plot(
                [p[0] for p in t_vram_pts],
                [p[1] for p in t_vram_pts],
                color="#444444", marker="d", linestyle="-.", linewidth=1.6, markersize=4.8,
                label="256K VRAM (GiB)",
            )
            ax_b2.set_ylabel("256K Peak VRAM (GiB)", color="#444444", labelpad=8)
            ax_b2.set_ylim(0.0, 2.5)
            ax_b2.tick_params(axis="y", colors="#444444")
            ax_b2.legend(loc="center right", bbox_to_anchor=(1.0, 0.36), fontsize=6.8)

    ax_b.set_xscale("log", base=2)
    ax_b.set_xlim(0.85, 19.0)
    ax_b.set_xticks([1, 2, 4, 8, 16])
    ax_b.get_xaxis().set_major_formatter(mtick.ScalarFormatter())
    if t_series:
        ax_b.legend(loc="lower right", fontsize=6.8)

    # --- Panel C: Ablation C — Architecture & Stale-Copy Cure (Tier 4 OOL MC vs Hard-Filler EM) ---
    ax_c = axes[2]
    ax_c.set_title("C. Stale-Copy & OOL Ablation (Tier 4)", loc="left", pad=6)
    ax_c.set_ylabel("Accuracy (%)")
    ax_c.set_ylim(0, 108)
    ax_c.axhline(20.0, color=PALETTE["chance"], linestyle="--", linewidth=1.1)

    c_bars = ablation_data.get("ablation_c_stale_copy", {})
    if c_bars:
        short_labels = {
            "p2i_v271_38M_sparse_k2_L4to9_15k_275M": "v2.7.1 k=2\n(38M, S=3)",
            "p2i_v271_38M_k1_predw_15k_275M": "k=1+preDW\n(1-var ctrl)",
            "colab_p2i_gdn_pm_L16_predw_15k_275M": "L=16 GDN±\n(+33% State)",
            "p2i_v27_38M_k2_1200_15k_275M": "Dense v2.7\n(38M, S=2)",
            "colab_p2h_v265_38M_1101_lr6e4_325M": "v2.6.5\n(38M, T=4)",
            "p2h_gdn_pm_38M_15k_275M": "GDN(±)\n(38M, S=3)",
            "p2h_v265_49M_wd282_e128_mup5e4": "v2.6.5 49M\nW+D 2+8+2",
            "p2h_v265_49M_wd262_mup5e4": "v2.6.5 49M\nW+D 2+6+2",
            "p2g_v265_49M_242_mup5e4": "v2.6.5 49M\n2+4+2",
            "p2f_gdn_pm_49M_L8_dh128_T1": "GDN(±) 49M\nL=8 dh=128",
            "p2f_v264_38M_1101_longow": "v2.6.4\nLongOW",
            "p2e_v264_c1a_38M_242": "v2.6.4 C1a\n2+4+2",
            "p2c_v263_pure_delta_L12_T4": "v2.6.3\nPureD (T=4)",
            "p2c_gdn_pm_T1": "GDN(±)\n(T=1)",
            "p2c_gdn_pos_T1": "GDN(+)\nβ∈(0,1)",
            "p2c_v263_horizon_w32_L12_T4": "v2.6.3\nHoriz W=32",
            "p2c_transformer_rope": "Transformer\n(RoPE)",
            "p2c_v263_pure_delta_nolyap_L12_T4": "v2.6.3\nNo-Lyap",
            "p2c_v263_delta_veto_L12_T4": "v2.6.3\nDelta-Veto",
            "p2c_v25_rope_w512_L12_T4": "v2.5\nRoPE W=512",
            "p2c_v25_rope_w512_L12_T1": "v2.5\nRoPE W=512",
        }
        names = sorted(c_bars.keys(), key=lambda k: -float(c_bars[k]["mean"]))
        if len(names) > 7:
            c_priority = [
                "p2i_v271_38m_sparse_k2_l4to9",
                "p2h_gdn_pm_38m_15k_275m",
                "colab_p2i_gdn_pm_l16_predw",
                "p2c_v263_pure_delta_l12_t4",
                "p2c_v25_rope_w512",
                "p2c_v263_delta_veto",
                "p2c_v263_horizon_w32",
                "p2c_transformer_rope",
            ]
            picked: list[str] = []
            for pref in c_priority:
                for k in names:
                    if pref in k.lower() and k not in picked:
                        picked.append(k)
                        break
                if len(picked) >= 7:
                    break
            for k in names:
                if len(picked) >= 7:
                    break
                if k not in picked:
                    picked.append(k)
            names = sorted(picked, key=lambda k: -float(c_bars[k]["mean"]))
        vals = [float(c_bars[k]["mean"]) for k in names]
        errs = [float(c_bars[k].get("std", 0.0)) for k in names]
        hf_vals = [c_bars[k].get("hard_filler_gen_em") for k in names]
        has_hf = any(v is not None for v in hf_vals)
        x_pos = np.arange(len(names))
        if has_hf:
            w = 0.38
            b1 = ax_c.bar(
                x_pos - w / 2,
                vals,
                width=w,
                yerr=errs if any(e > 0 for e in errs) else None,
                capsize=3,
                color=[_classify_style(k)[0] for k in names],
                alpha=0.90,
                edgecolor="#222222",
                linewidth=0.7,
                label="Tier 4 OOL MC (≥256)",
            )
            hf_clean = [float(v) if v is not None else 0.0 for v in hf_vals]
            b2 = ax_c.bar(
                x_pos + w / 2,
                hf_clean,
                width=w,
                color=[_classify_style(k)[0] for k in names],
                alpha=0.42,
                hatch="///",
                edgecolor="#222222",
                linewidth=0.7,
                label="[32,64) Hard-Filler GenEM",
            )
            for rect, v in zip(b1, vals):
                ax_c.text(rect.get_x() + rect.get_width() / 2.0, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
            for rect, v in zip(b2, hf_clean):
                ax_c.text(rect.get_x() + rect.get_width() / 2.0, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, color="#333333")
            ax_c.legend(loc="upper right", fontsize=6.8)
        else:
            cols = [_classify_style(k)[0] for k in names]
            bars = ax_c.bar(x_pos, vals, yerr=errs, capsize=4, color=cols, alpha=0.88, edgecolor="#222222", linewidth=0.7)
            for rect, v in zip(bars, vals):
                ax_c.text(rect.get_x() + rect.get_width() / 2.0, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax_c.set_xticks(x_pos)
        ax_c.set_xticklabels(
            [short_labels.get(k, k) for k in names],
            fontsize=6.5,
            rotation=26 if len(names) > 5 else 0,
            ha="right" if len(names) > 5 else "center",
        )
    else:
        modes = ["RoPE W=512\n(v2.5 ctrl)", "Horizon-Split\nW=32", "Delta-Veto\nW=512", "Pure\nH-DeltaScan"]
        ax_c.set_xticks(np.arange(len(modes)))
        ax_c.set_xticklabels(modes, fontsize=7.8)
        ax_c.text(0.5, 0.55, "Awaiting Phase 2 Stale-Copy Ablation\n(Hard Stale Filler + 64K OOL)", ha="center", va="center", transform=ax_c.transAxes, fontsize=8.5, color="#555555")

    fig.suptitle(
        "Mechanistic Ablations: Householder Spectrum, Silent Latent Depth T, and Stale-Copy Elimination",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 5. Figure 3: Phase 3 Natural-Language Long-Document StateBench vs Frontier & Open LLMs
# ---------------------------------------------------------------------------


def plot_fig3_nl_longdoc_vs_frontier(
    *,
    official_baselines: Mapping[str, Any],
    our_gen_multiseed: Mapping[str, Any],
    our_mc_max_multiseed: Mapping[str, Any],
    out_path: Path,
    nl_5format_summary: Mapping[str, Any] | None = None,
    fig2_full_ool: Mapping[str, Any] | None = None,
) -> Path:
    """Generate 300-DPI `fig3_v271_mechanistic_and_nl_5format.png`.

    Left (Panel A, 2 stacked subpanels):
      - A1: Emergent sparse `b_1` selectivity (`5.7×–13.0×` on variable tokens vs `<-`/`;`/filler, `0.0%` `b_1>1.5` filler writes vs Dense `v2.7` `28.8%`).
      - A2: Primary memory-bank `L3` filler write load (`-5.26×`) & state norm `||S_L3||_F` (`-2.52×`) cure.
    Right (Panel B):
      - Phase 3 Natural-Language 5-Format Zero-CoT GenEM (`v2.6.5` & `v2.7.1`) + Flagship `v2.7.1` ICM (`96.1 / 33.6 / 13.3%`) vs Official Ai2 Fig-5 Zero-Shot Frontier LLMs (`Claude Opus 5.5`, `Gemini 3.8 Flash`, `GPT-6 Sol/Luna`), with explicit zero-spin regime callout.
    """
    _configure_mpl_style()
    fig = plt.figure(figsize=(15.4, 6.2))
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.18], wspace=0.26)
    gs_left = gs_outer[0].subgridspec(2, 1, height_ratios=[1.08, 0.95], hspace=0.52)

    # --- Panel A1: Emergent b_1 Token-Type Selectivity (L4, L6, L7, L9 vs Dense v2.7 L4) ---
    ax_a1 = fig.add_subplot(gs_left[0, 0])
    b1_rows = V271_MECHANISTIC_PROBE_DATA["b1_selectivity_layers"]
    x_l = np.arange(len(b1_rows))
    bw = 0.20
    var_v = [r["var"] for r in b1_rows]
    op_v = [r["op"] for r in b1_rows]
    semi_v = [r["semi"] for r in b1_rows]
    fil_v = [r["filler"] for r in b1_rows]

    ax_a1.bar(x_l - 1.5 * bw, var_v, width=bw, color=PALETTE["v271_sparse"], edgecolor="#222222", linewidth=0.6, label="Variable (a..p, TMP)")
    ax_a1.bar(x_l - 0.5 * bw, op_v, width=bw, color="#56B4E9", edgecolor="#222222", linewidth=0.6, label="Operator (<-)")
    ax_a1.bar(x_l + 0.5 * bw, semi_v, width=bw, color="#E69F00", edgecolor="#222222", linewidth=0.6, label="Delimiter (;)")
    ax_a1.bar(x_l + 1.5 * bw, fil_v, width=bw, color="#C0392B", edgecolor="#222222", linewidth=0.6, label="Filler Tokens")
    ax_a1.axvline(3.5, color="#666666", linestyle=":", linewidth=1.1)
    for idx_r, r in enumerate(b1_rows[:4]):
        ratio = r["var"] / max(0.01, r["filler"])
        ax_a1.text(idx_r - 1.5 * bw, r["var"] + 0.04, f"{ratio:.1f}×", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PALETTE["v271_sparse"])
    ax_a1.text(4.0, 1.48, "Dense v2.7:\n28.8% fil >1.5", ha="center", va="bottom", fontsize=6.4, color="#900C3F", fontweight="bold")
    ax_a1.set_xticks(x_l)
    ax_a1.set_xticklabels([r["layer"] for r in b1_rows], fontsize=7.6)
    ax_a1.set_ylim(0, 1.82)
    ax_a1.set_ylabel("Mean Sub-Step $b_1$")
    ax_a1.set_title("A1. Emergent Sparse $b_1$ Selectivity (5.7×–13.0× on Vars, 0.0% Fil >1.5)", loc="left", pad=5, fontsize=9.5)
    ax_a1.legend(loc="upper left", ncol=2, fontsize=6.7, framealpha=0.92)

    # --- Panel A2: Primary Memory Layer L3 Filler Write Reduction (-5.26×) & ||S_L3||_F Cure (-2.52×) ---
    ax_a2 = fig.add_subplot(gs_left[1, 0])
    l3_rows = V271_MECHANISTIC_PROBE_DATA["l3_comparison"]
    x_m = np.arange(len(l3_rows))
    w_m = 0.34
    cols_m = [PALETTE["gdn_pm"], "#7F8C8D", PALETTE["v271_sparse"]]
    fil_l3 = [r["l3_filler_writes"] for r in l3_rows]
    snorm_l3 = [r["s_l3_norm"] for r in l3_rows]

    b_fil = ax_a2.bar(x_m - w_m / 2, fil_l3, width=w_m, color=cols_m, alpha=0.92, edgecolor="#222222", linewidth=0.7, label="L3 Filler Write Load (mean b)")
    ax_a2.set_ylabel("L3 Filler Write Load", color="#1A1A1A")
    ax_a2.set_ylim(0, 1.98)
    for rect, v in zip(b_fil, fil_l3):
        ax_a2.text(rect.get_x() + rect.get_width() / 2, v + 0.04, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax_a2r = ax_a2.twinx()
    ax_a2r.spines["top"].set_visible(False)
    b_sn = ax_a2r.bar(x_m + w_m / 2, snorm_l3, width=w_m, color=cols_m, alpha=0.38, hatch="///", edgecolor="#222222", linewidth=0.7, label=r"$\|S_{L3}\|_F$ (4K tok, m=16)")
    ax_a2r.set_ylabel(r"Primary Memory Norm $\|S_{L3}\|_F$", color="#333333")
    ax_a2r.set_ylim(0, 265)
    for rect, v in zip(b_sn, snorm_l3):
        ax_a2r.text(rect.get_x() + rect.get_width() / 2, v + 5.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#333333")

    ax_a2.annotate(
        "-5.26× L3 writes\n-2.52× ||S_L3||_F",
        xy=(2 - w_m / 2, 0.32),
        xytext=(1.55, 1.50),
        arrowprops=dict(arrowstyle="->", color=PALETTE["v271_sparse"], lw=1.3),
        fontsize=6.8,
        fontweight="bold",
        color=PALETTE["v271_sparse"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F8FF", edgecolor=PALETTE["v271_sparse"], alpha=0.92),
    )
    ax_a2.set_xticks(x_m)
    ax_a2.set_xticklabels([r["model"] for r in l3_rows], fontsize=7.6)
    ax_a2.set_title(r"A2. Memory-Bank $L_3$ De-Crowding ($m=16$, 4K tok)", loc="left", pad=5, fontsize=9.5)
    h1, l1 = ax_a2.get_legend_handles_labels()
    h2, l2 = ax_a2r.get_legend_handles_labels()
    ax_a2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.4, framealpha=0.94)

    # --- Panel B: Phase 3 NL 5-Format Zero-CoT GenEM + v2.7.1 ICM vs Frontier LLMs (Periodic, 2K-64K) ---
    ax_b = fig.add_subplot(gs_outer[0, 1])
    ax_b.set_xscale("log")
    ax_b.set_xlim(350, 90_000)
    ax_b.set_ylim(-4, 111)
    ax_b.xaxis.set_major_formatter(mtick.FuncFormatter(_fmt_k))
    ax_b.set_xlabel("Prompt Length (OLMo-3 Tokens, Log Scale)")
    ax_b.set_ylabel("Generative Exact Match (%, Chance = 0%)")
    ax_b.set_title(r"B. Zero-CoT GenEM (Phase 3 NL 5-Fmt & v2.7.1 ICM) vs Zero-Shot Frontier LLMs ($S_m$)", loc="left", pad=6, fontsize=9.8)

    # Official Ai2 Fig 5 Frontier Proprietary LLMs (N=30/bucket, zero-shot reasoning)
    fr_per = official_baselines["frontier_proprietary_llms"]["tiers"]["periodic"]["models"]
    fr_models = [
        ("claude-opus-5-5", "Claude Opus 5.5 (Zero-Shot, Fig 5)", PALETTE["claude"], "s"),
        ("gemini-3.8-flash", "Gemini 3.8 Flash (Zero-Shot, Fig 5)", PALETTE["gemini"], "D"),
        ("gpt-6-sol", "GPT-6 Sol (Zero-Shot, Fig 5)", PALETTE["gpt6_sol"], "^"),
        ("gpt-6-luna", "GPT-6 Luna (Zero-Shot, Fig 5)", PALETTE["gpt6_luna"], "v"),
    ]
    for mkey, disp, col, mk in fr_models:
        recs = fr_per.get(mkey, [])
        if recs:
            ax_b.plot(
                [r["median_tokens"] for r in recs],
                [r["accuracy_pct"] for r in recs],
                color=col, marker=mk, markersize=4.8, linestyle="--", linewidth=1.7, zorder=4, label=disp,
            )

    # Plot Phase 3 NL 5-Format curves when discovered
    stratum_x = {
        "tokens_under_2k": 447.0,
        "tokens_4k": 2484.0,
        "tokens_8k": 5147.0,
        "tokens_16k": 10305.5,
        "tokens_32k": 20537.0,
        "tokens_64k": 41017.0,
    }
    plotted_any_ours = False

    # Flagship v2.7.1 38M ICM Fig-2 GenEM (`s42`: 96.1 / 33.6 / 13.3% at [2K,4K)/[4K,8K)/[8K,16K) -> 16K/32K/64K tok)
    if fig2_full_ool and "p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42" in fig2_full_ool:
        v_b = fig2_full_ool["p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42"].get("by_bucket", {})
        b_to_x = [
            ("[256, 512)", 1500.0),
            ("[512, 1024)", 3000.0),
            ("[1024, 2048)", 5800.0),
            ("[2048, 4096)", 10305.5),
            ("[4096, 8192)", 20537.0),
            ("[8192, 16384)", 41017.0),
        ]
        v_pts = [(xv, float(v_b[bk]["gen_em_pct"])) for bk, xv in b_to_x if bk in v_b and v_b[bk].get("gen_em_pct") is not None]
        if v_pts:
            ax_b.plot(
                [p[0] for p in v_pts], [p[1] for p in v_pts],
                color=PALETTE["v271_sparse"], marker="*", markersize=7.8, linestyle="-", linewidth=2.8, zorder=10,
                label="v2.7.1 38M ICM (s42, Zero-CoT: 96.1/33.6/13.3%)",
            )
            plotted_any_ours = True

    if nl_5format_summary:
        p3_v265 = nl_5format_summary.get("colab_p3_v265_38M_1101_5fmt_s42", {})
        mean5_265 = p3_v265.get("mean_5fmt_gen_em_raw", {})
        if mean5_265:
            pts_m5 = [(stratum_x[s], float(mean5_265[s])) for s in stratum_x if s in mean5_265]
            if pts_m5:
                ax_b.plot(
                    [p[0] for p in pts_m5], [p[1] for p in pts_m5],
                    color=PALETTE["v26_pure"], marker="o", markersize=5.6, linestyle="-", linewidth=2.4, zorder=9,
                    label="v2.6.5 38M Phase 3 5-Fmt Mean (70.8/32.3/11.9%)",
                )
                plotted_any_ours = True
        per_fmt_265 = p3_v265.get("per_format_raw", {})
        if "spreadsheet-cells-modular" in per_fmt_265:
            sf = per_fmt_265["spreadsheet-cells-modular"]
            pts_sf = [(stratum_x[s], float(sf[s]["gen_em_pct"])) for s in stratum_x if s in sf and sf[s].get("gen_em_pct") is not None]
            if pts_sf:
                ax_b.plot(
                    [p[0] for p in pts_sf], [p[1] for p in pts_sf],
                    color="#009E73", marker="P", markersize=5.2, linestyle="-.", linewidth=1.9, zorder=8,
                    label="v2.6.5 38M Spreadsheet NL (100.0/62.5/25.0%)",
                )
                plotted_any_ours = True
        if "people-in-rooms" in per_fmt_265:
            pf = per_fmt_265["people-in-rooms"]
            pts_pf = [(stratum_x[s], float(pf[s]["gen_em_pct"])) for s in stratum_x if s in pf and pf[s].get("gen_em_pct") is not None]
            if pts_pf:
                ax_b.plot(
                    [p[0] for p in pts_pf], [p[1] for p in pts_pf],
                    color="#8E44AD", marker="^", markersize=4.8, linestyle=":", linewidth=1.8, zorder=7,
                    label="v2.6.5 38M People-in-Rooms n=754 (79.7/14.5/0%)",
                )
                plotted_any_ours = True

        p3_v271 = nl_5format_summary.get("colab_p3_v271_38M_sparse_k2_L4to9_5fmt_s42", {})
        mean5_271 = p3_v271.get("mean_5fmt_gen_em_ema", {})
        if mean5_271:
            pts_271 = [(stratum_x[s], float(mean5_271[s])) for s in stratum_x if s in mean5_271]
            if pts_271:
                ax_b.plot(
                    [p[0] for p in pts_271], [p[1] for p in pts_271],
                    color="#56B4E9", marker="d", markersize=4.8, linestyle="-.", linewidth=1.8, zorder=7,
                    label="v2.7.1 38M Phase 3 5-Fmt EMA (55.5/16.0/3.1%)",
                )
                plotted_any_ours = True

    # Fallback for synthetic unit tests that pass `our_gen_multiseed` without Phase 3 NL files
    if not plotted_any_ours:
        for gname, tmap in sorted(our_gen_multiseed.items()):
            smap = tmap.get("periodic", {})
            pts = sorted(
                (STRATUM_MEDIAN_TOKENS[s], sd["mean"])
                for s, sd in smap.items()
                if s in STRATUM_MEDIAN_TOKENS and sd.get("n_seeds", 0) > 0
            )
            if pts:
                col, mk, ls = _classify_style(gname)
                ax_b.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, linestyle=ls, linewidth=2.2, label=_format_display_name(gname))

    ax_b.axvline(6144, color="#2E7D32", linestyle=":", linewidth=1.2)
    ax_b.text(6500, 107.8, "Phase 3 Train ≤ 6.1K tok", fontsize=6.7, color="#1B5E20", fontweight="bold", va="top")
    ax_b.text(
        400.0,
        4.5,
        "Zero-Spin Regime Note:\n"
        "• Ours (38M): direct-trained ≤256 asg / ≤6.1K tok,\n"
        "  strictly ZERO-CoT, flat O(1) VRAM (0 OOM to 1M tok).\n"
        "• Frontier (Ai2 Fig 5, N=30): zero-shot proprietary\n"
        "  reasoning LLMs (no StateBench training).",
        fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFDF5", edgecolor="#999999", alpha=0.95),
        color="#222222",
        zorder=11,
    )
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 0.25), fontsize=6.4, framealpha=0.93)

    fig.subplots_adjust(top=0.87, bottom=0.11, left=0.055, right=0.98)
    fig.suptitle(
        "HyperDelta-RT v2.7.1 Mechanistic Proof & Phase 3 Natural-Language 5-Format Zero-CoT GenEM (2K–64K)",
        fontsize=12.0,
        fontweight="bold",
        y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 6. End-to-End Analysis Pipeline
# ---------------------------------------------------------------------------


def _to_portable_path(path: Path, *, fallback_root: Path | None = None) -> str:
    """Return a strictly portable repo-relative POSIX path (zero `C:\\Users\\...` or `/home/...` leaks)."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        if fallback_root is not None:
            try:
                return resolved.relative_to(fallback_root.resolve()).as_posix()
            except ValueError:
                pass
        return resolved.name


def _canonical_fig2_run_name(rep: Mapping[str, Any]) -> str:
    run_dir = str(rep.get("_run_dir") or "").strip()
    base = run_dir if run_dir else re.sub(r"_fig2.*$", "", str(rep.get("model_name") or "model"), flags=re.IGNORECASE)
    if _is_ema_report(rep) and not base.lower().endswith("_ema"):
        return f"{base}_ema"
    return base


def _summarize_nl_5format_reports(nl_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize Phase 3 5-format NL eval reports cleanly (deduplicating `_n208` when full `n>=700` exists)."""
    # Group by (run_dir, is_ema, formatter) keeping the report with max overall.total
    best_by_key: dict[tuple[str, bool, str], Mapping[str, Any]] = {}
    for rep in nl_reports:
        run_dir = str(rep.get("_run_dir") or rep.get("model_name") or "nl_run")
        is_ema = _is_ema_report(rep)
        src_stem = Path(str(rep.get("_source_path", ""))).stem
        m_fmt = re.match(r"eval_nl_([a-z0-9-]+)--", src_stem, flags=re.IGNORECASE)
        if m_fmt:
            fmt = m_fmt.group(1)
        else:
            pfmt = rep.get("per_format_by_tier_and_token_stratum", {})
            fmt = next(iter(pfmt.keys()), "unknown") if isinstance(pfmt, Mapping) else "unknown"
        tot = int((rep.get("overall") or {}).get("total", 0) or 0)
        key = (run_dir, is_ema, fmt)
        prev = best_by_key.get(key)
        prev_tot = int((prev.get("overall") or {}).get("total", 0) or 0) if prev is not None else -1
        if tot >= prev_tot:
            best_by_key[key] = rep

    out: dict[str, Any] = {}
    runs_seen = sorted({k[0] for k in best_by_key.keys()})
    strata_keys = (
        "tokens_under_2k", "tokens_4k", "tokens_8k", "tokens_16k",
        "tokens_32k", "tokens_64k", "tokens_128k", "tokens_256k",
    )
    for run_dir in runs_seen:
        entry: dict[str, Any] = {
            "per_format_raw": {},
            "per_format_ema": {},
            "mean_5fmt_gen_em_raw": {},
            "mean_5fmt_gen_em_ema": {},
            "max_across_formats_mc_raw": {},
        }
        for is_ema in (False, True):
            bucket_key = "per_format_ema" if is_ema else "per_format_raw"
            mean_key = "mean_5fmt_gen_em_ema" if is_ema else "mean_5fmt_gen_em_raw"
            fmt_reps = {fmt: r for (rd, ema_f, fmt), r in best_by_key.items() if rd == run_dir and ema_f == is_ema}
            for fmt, r in sorted(fmt_reps.items()):
                ov = r.get("overall", {}) if isinstance(r.get("overall"), Mapping) else {}
                st_map = r.get("by_tier_and_token_stratum", {}).get("periodic", {})
                f_info: dict[str, Any] = {
                    "total": int(ov.get("total", 0) or 0),
                    "mc_acc_pct": float(ov["mc_acc_pct"]) if ov.get("mc_acc_pct") is not None else None,
                    "gen_em_pct": float(ov["gen_em_pct"]) if ov.get("gen_em_pct") is not None else None,
                }
                if isinstance(st_map, Mapping):
                    for sk in strata_keys:
                        if sk in st_map and isinstance(st_map[sk], Mapping):
                            f_info[sk] = {
                                "n": int(st_map[sk].get("mc_n") or st_map[sk].get("total") or 0),
                                "mc_acc_pct": float(st_map[sk]["mc_acc_pct"]) if st_map[sk].get("mc_acc_pct") is not None else None,
                                "gen_em_pct": float(st_map[sk]["gen_em_pct"]) if st_map[sk].get("gen_em_pct") is not None else None,
                            }
                entry[bucket_key][fmt] = f_info
            # Compute unweighted 5-format mean ONLY when all 5 official formats are present (zero partial-format bias!)
            if len(fmt_reps) >= 5:
                for sk in strata_keys:
                    em_vals = [
                        entry[bucket_key][fmt][sk]["gen_em_pct"]
                        for fmt in entry[bucket_key]
                        if sk in entry[bucket_key][fmt] and entry[bucket_key][fmt][sk].get("gen_em_pct") is not None
                    ]
                    if len(em_vals) >= 5:
                        entry[mean_key][sk] = round(float(np.mean(em_vals)), 2)
            if fmt_reps and not is_ema:
                for sk in strata_keys:
                    mc_vals = [
                        entry[bucket_key][fmt][sk]["mc_acc_pct"]
                        for fmt in entry[bucket_key]
                        if sk in entry[bucket_key][fmt] and entry[bucket_key][fmt][sk].get("mc_acc_pct") is not None
                    ]
                    if mc_vals:
                        entry["max_across_formats_mc_raw"][sk] = round(float(max(mc_vals)), 2)
        out[run_dir] = entry
    return out


def _sanitize_vram_profile(raw_profile: Mapping[str, Any]) -> dict[str, Any]:
    """Extract portable Gate #8 VRAM/speed numbers with ZERO host/path strings."""
    out: dict[str, Any] = {
        "gpu_name": raw_profile.get("gpu_name"),
        "dtype": raw_profile.get("dtype"),
        "state_dtype_enforced": raw_profile.get("state_dtype_enforced"),
    }
    for key in ("flagship", "baseline_gdn_pm"):
        sec = raw_profile.get(key)
        if not isinstance(sec, Mapping):
            continue
        clean_sec: dict[str, Any] = {
            "label": sec.get("label"),
            "params": sec.get("params"),
            "by_chunk_size": {},
        }
        for cs, cs_data in (sec.get("by_chunk_size") or {}).items():
            if isinstance(cs_data, Mapping):
                clean_sec["by_chunk_size"][str(cs)] = {
                    "summary": cs_data.get("summary"),
                    "by_length": {
                        str(L): {
                            "peak_alloc_gib": v.get("peak_alloc_gib"),
                            "tok_per_s": v.get("tok_per_s"),
                            "delta_state_mib": v.get("delta_state_mib"),
                            "state_total_mib": v.get("state_total_mib"),
                            "all_delta_states_fp32": v.get("all_delta_states_fp32"),
                            "oom": v.get("oom"),
                        }
                        for L, v in (cs_data.get("by_length") or {}).items()
                        if isinstance(v, Mapping)
                    },
                }
        out[key] = clean_sec
    return out


def _summarize_fig2_multiseed_groups(fig2_full_ool: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate multi-seed Fig-2 `1,152`-row macro MC/EM across seeds (e.g., `S=3` v2.7.1 vs GDN±)."""
    by_grp_mc: dict[str, list[float]] = defaultdict(list)
    by_grp_em: dict[str, list[float]] = defaultdict(list)
    by_grp_seeds: dict[str, list[str]] = defaultdict(list)
    for run_name, info in sorted(fig2_full_ool.items()):
        if run_name.endswith("_ema"):
            continue
        grp = str(info.get("group") or _strip_seed_suffix(run_name))
        if info.get("macro_mc_acc_pct") is not None:
            by_grp_mc[grp].append(float(info["macro_mc_acc_pct"]))
            by_grp_seeds[grp].append(run_name)
        if info.get("macro_gen_em_pct") is not None:
            by_grp_em[grp].append(float(info["macro_gen_em_pct"]))
    out: dict[str, Any] = {}
    for grp in sorted(by_grp_mc.keys()):
        out[grp] = {
            "display_name": _format_display_name(grp),
            "runs": by_grp_seeds[grp],
            "macro_mc": summarize_seeds(by_grp_mc[grp]),
            "macro_gen_em": summarize_seeds(by_grp_em[grp]) if by_grp_em.get(grp) else None,
        }
    return out


def _assignment_bucket_label(num_assignments: int) -> str | None:
    if num_assignments < 8:
        return None
    k = int(math.floor(math.log2(max(8, num_assignments))))
    lo = 1 << k
    hi = 1 << (k + 1)
    lbl = f"[{lo}, {hi})"
    return lbl if lbl in ASSIGNMENT_MIDPOINTS else None


def _summarize_fig2_ool_reports(
    fig2_reports: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Summarize isolated full-population Ai2 Fig-2 OOL reports and run paired bootstrap across shared example_ids."""
    fig2_summary: dict[str, Any] = {}
    ordered_reps: list[tuple[str, Mapping[str, Any]]] = []

    for rep in fig2_reports:
        run_name = _canonical_fig2_run_name(rep)
        group = _strip_seed_suffix(run_name)
        ov = rep.get("overall", {}) if isinstance(rep.get("overall"), Mapping) else {}
        f2_meta = rep.get("fig2_ool_slice") if isinstance(rep.get("fig2_ool_slice"), Mapping) else None

        by_bucket: dict[str, dict[str, Any]] = {}
        if f2_meta and isinstance(f2_meta.get("by_bucket"), Mapping):
            for b, st in f2_meta["by_bucket"].items():
                if isinstance(st, Mapping):
                    by_bucket[str(b)] = {
                        "n": int(st.get("n", 0)),
                        "mc_acc_pct": float(st["mc_acc_pct"]) if st.get("mc_acc_pct") is not None else None,
                        "gen_em_pct": float(st["gen_em_pct"]) if st.get("gen_em_pct") is not None else None,
                        "gen_var_acc_pct": float(st["gen_var_acc_pct"]) if st.get("gen_var_acc_pct") is not None else None,
                    }
        else:
            per = rep.get("by_tier_and_assignments", {}).get("periodic", {})
            if isinstance(per, Mapping):
                for b, st in per.items():
                    if b in ASSIGNMENT_MIDPOINTS and ASSIGNMENT_MIDPOINTS[b] >= 256.0 and isinstance(st, Mapping):
                        by_bucket[str(b)] = {
                            "n": int(st.get("mc_n") or st.get("total") or 0),
                            "mc_acc_pct": float(st["mc_acc_pct"]) if st.get("mc_acc_pct") is not None else None,
                            "gen_em_pct": float(st["gen_em_pct"]) if st.get("gen_em_pct") is not None else None,
                            "gen_var_acc_pct": float(st["gen_var_acc_pct"]) if st.get("gen_var_acc_pct") is not None else None,
                        }

        mc_vals = [v["mc_acc_pct"] for v in by_bucket.values() if v.get("mc_acc_pct") is not None]
        em_vals = [v["gen_em_pct"] for v in by_bucket.values() if v.get("gen_em_pct") is not None]
        macro_mc = (
            float(f2_meta["macro_mc_acc_pct"])
            if (f2_meta and f2_meta.get("macro_mc_acc_pct") is not None)
            else (round(float(np.mean(mc_vals)), 2) if mc_vals else None)
        )
        macro_em = (
            float(f2_meta["macro_gen_em_pct"])
            if (f2_meta and f2_meta.get("macro_gen_em_pct") is not None)
            else (round(float(np.mean(em_vals)), 2) if em_vals else None)
        )

        fig2_summary[run_name] = {
            "group": group,
            "display_name": _format_display_name(group),
            "total": int(ov.get("total", 0) or 0),
            "evaluated": int(ov.get("evaluated", 0) or 0),
            "weighted_mc_acc_pct": float(ov["mc_acc_pct"]) if ov.get("mc_acc_pct") is not None else None,
            "weighted_gen_em_pct": float(ov["gen_em_pct"]) if ov.get("gen_em_pct") is not None else None,
            "n_buckets": len(by_bucket),
            "macro_mc_acc_pct": macro_mc,
            "macro_gen_em_pct": macro_em,
            "by_bucket": by_bucket,
        }
        ordered_reps.append((run_name, rep))

    fig2_bootstrap: list[dict[str, Any]] = []
    reps_with_pe = [
        (name, r) for name, r in ordered_reps if isinstance(r.get("per_example"), list) and r["per_example"]
    ]
    for i in range(len(reps_with_pe)):
        for j in range(i + 1, len(reps_with_pe)):
            name_a, ra = reps_with_pe[i]
            name_b, rb = reps_with_pe[j]
            if name_a == name_b:
                continue
            pe_a = ra["per_example"]
            pe_b = rb["per_example"]
            buckets_a: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
            buckets_b: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
            for x in pe_a:
                bl = _assignment_bucket_label(int(x.get("num_assignments", 0) or 0))
                if bl is not None:
                    buckets_a[bl].append(x)
            for x in pe_b:
                bl = _assignment_bucket_label(int(x.get("num_assignments", 0) or 0))
                if bl is not None:
                    buckets_b[bl].append(x)

            f2_slices: list[tuple[str, list[Mapping[str, Any]], list[Mapping[str, Any]]]] = [
                ("overall_fig2", pe_a, pe_b),
            ]
            shared_buckets = sorted(
                set(buckets_a.keys()) & set(buckets_b.keys()),
                key=lambda b: ASSIGNMENT_MIDPOINTS.get(b, 0.0),
            )
            for bl in shared_buckets:
                f2_slices.append((f"bucket:{bl}", buckets_a[bl], buckets_b[bl]))

            for slice_name, sa, sb in f2_slices:
                for metric in ("mc_correct", "gen_em"):
                    try:
                        bres = paired_bootstrap_from_predictions(
                            sa, sb, metric=metric, n_resamples=n_bootstrap, seed=seed
                        )
                        fig2_bootstrap.append(
                            {
                                "model_a": name_a,
                                "model_b": name_b,
                                "slice": slice_name,
                                "metric": metric,
                                **bres.to_dict(),
                            }
                        )
                    except ValueError:
                        continue

    return fig2_summary, fig2_bootstrap


def run_analysis_and_plots(
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    official_baselines_path: Path = DEFAULT_OFFICIAL_BASELINES,
    vram_bench_path: Path | None = DEFAULT_VRAM_BENCH,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    summary_out_path: Path | None = None,
    ablation_json_path: Path | None = None,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    include_pilots: bool = False,
    headline_runs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run multi-seed aggregation, paired bootstrap tests, and render all 3 publication figures."""
    official = json.loads(official_baselines_path.read_text(encoding="utf-8"))
    vram_bench = (
        json.loads(vram_bench_path.read_text(encoding="utf-8"))
        if (vram_bench_path is not None and vram_bench_path.is_file())
        else None
    )
    # Auto-discover directly measured flagship v2.7.1 256K memory profile when present
    v271_mem_fp = runs_dir / "p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42" / "memory_profile_256k.json"
    v271_vram_profile = (
        _sanitize_vram_profile(json.loads(v271_mem_fp.read_text(encoding="utf-8")))
        if v271_mem_fp.is_file()
        else None
    )

    all_reports = discover_eval_reports(runs_dir, include_pilots=include_pilots)

    # Strictly partition Fig-2 full-population OOL, Phase 3 NL 5-format, EMA shadow, and T-sweep sub-evals!
    fig2_reports = [r for r in all_reports if _is_fig2_report(r)]
    nl_reports = [r for r in all_reports if not _is_fig2_report(r) and _is_nl_eval_report(r)]
    ema_reports = [
        r for r in all_reports if not _is_fig2_report(r) and not _is_nl_eval_report(r) and _is_ema_report(r)
    ]
    raw_non_fig2 = [
        r for r in all_reports if not _is_fig2_report(r) and not _is_nl_eval_report(r) and not _is_ema_report(r)
    ]
    canonical_totals = _build_canonical_totals(raw_non_fig2)
    headline_reports = [r for r in raw_non_fig2 if not _is_tsweep_report(r, canonical_totals=canonical_totals)]

    mc_by_assign = aggregate_multiseed_runs(headline_reports, section="by_tier_and_assignments", metric="mc_acc_pct")
    gen_by_stratum = aggregate_multiseed_runs(headline_reports, section="by_tier_and_token_stratum", metric="gen_em_pct")
    mc_max_by_stratum = aggregate_multiseed_runs(headline_reports, section="max_across_formats", metric="mc_acc_pct")

    # Isolated Ai2 Fig-2 full-population OOL summary, multi-seed group means & paired bootstrap
    fig2_full_ool, fig2_paired_bootstrap = _summarize_fig2_ool_reports(
        fig2_reports, n_bootstrap=n_bootstrap, seed=seed
    )
    fig2_multiseed_groups = _summarize_fig2_multiseed_groups(fig2_full_ool)

    # Isolated Phase 3 5-format Natural-Language summary
    nl_5format_summary = _summarize_nl_5format_reports(nl_reports)

    # Include pre-computed paired S=3 stratified bootstrap summary if present next to runs_dir
    s3_paired_fp = runs_dir.parent / "paired_s3_v271_vs_gdn_pm.json"
    paired_s3_summary = (
        json.loads(s3_paired_fp.read_text(encoding="utf-8"))
        if s3_paired_fp.is_file()
        else None
    )

    # Build ablation payload from explicit JSON or auto-extract from raw non-Fig2 runs (headline + T-sweeps)
    if ablation_json_path is not None and ablation_json_path.is_file():
        ablation_data = json.loads(ablation_json_path.read_text(encoding="utf-8"))
    else:
        ablation_data = _extract_ablations_from_multiseed(
            mc_by_assign, raw_non_fig2, canonical_totals=canonical_totals
        )

    # Compute pairwise paired bootstrap between headline runs carrying `per_example` on shared tiers
    # (when >16 reports exist, anchor comparisons around our flagship s42/s137/s2026 & primary baselines so B=10K finishes in ~30s)
    bootstrap_pairs: list[dict[str, Any]] = []
    reps_with_pe = [r for r in headline_reports if isinstance(r.get("per_example"), list) and r["per_example"]]
    primary_flagship = (
        "v271_38m_sparse_k2_l4to9",
        "p2c_v263_pure_delta_l12_t4_s42",
    )
    anchor_keys = (
        "v271_38m_sparse_k2_l4to9",
        "v271_38m_k1_predw",
        "gdn_pm_l16_predw",
        "p2h_gdn_pm_38m",
        "p2i_v27_38m_k2_1200_15k_275m_s42",
        "colab_p2h_v265_38m",
        "p2c_v263_pure_delta_l12_t4_s42",
        "p2c_gdn_pm_t1_s42",
        "p2c_gdn_pos_t1_s42",
        "p2c_transformer_rope_s42",
    )
    use_anchor_filter = len(reps_with_pe) > 16
    for i in range(len(reps_with_pe)):
        for j in range(i + 1, len(reps_with_pe)):
            ra, rb = reps_with_pe[i], reps_with_pe[j]
            ma = str(ra.get("model_name", ""))
            mb = str(rb.get("model_name", ""))
            if ma == mb:
                continue
            if use_anchor_filter:
                ma_l, mb_l = ma.lower(), mb.lower()
                if not (any(k in ma_l for k in anchor_keys) and any(k in mb_l for k in anchor_keys)):
                    continue
                if not (any(k in ma_l for k in primary_flagship) or any(k in mb_l for k in primary_flagship)):
                    continue
                # Skip cross-seed comparisons (e.g. s42 vs s137) — paired seeds compare same seed!
                sm_a = re.search(r"_(?:s|seed)(\d+)$", ma_l)
                sm_b = re.search(r"_(?:s|seed)(\d+)$", mb_l)
                if sm_a and sm_b and sm_a.group(1) != sm_b.group(1):
                    continue
            pe_a = ra["per_example"]
            pe_b = rb["per_example"]
            tiers_a = {str(x.get("complexity")) for x in pe_a if x.get("complexity")}
            tiers_b = {str(x.get("complexity")) for x in pe_b if x.get("complexity")}
            shared_tiers = sorted(tiers_a & tiers_b)
            if not shared_tiers:
                continue
            slices: list[tuple[str, list[Mapping[str, Any]], list[Mapping[str, Any]]]] = [
                ("overall", pe_a, pe_b),
                (
                    "id_lt_256",
                    [x for x in pe_a if int(x.get("num_assignments", 0) or 0) < 256],
                    [x for x in pe_b if int(x.get("num_assignments", 0) or 0) < 256],
                ),
                (
                    "ool_ge_256",
                    [x for x in pe_a if int(x.get("num_assignments", 0) or 0) >= 256],
                    [x for x in pe_b if int(x.get("num_assignments", 0) or 0) >= 256],
                ),
                (
                    "ool_gt_256",
                    [x for x in pe_a if int(x.get("num_extra_assignments", x.get("num_assignments", 0)) or 0) > 256],
                    [x for x in pe_b if int(x.get("num_extra_assignments", x.get("num_assignments", 0)) or 0) > 256],
                ),
                (
                    "fig2_ool_slice",
                    [
                        x
                        for x in pe_a
                        if int(x.get("num_assignments", 0) or 0) >= 256
                        and float(x.get("filler_proportion", 0.0) or 0.0) in (0.0, 0.25)
                        and x.get("filler_distraction") in (None, "easy")
                    ],
                    [
                        x
                        for x in pe_b
                        if int(x.get("num_assignments", 0) or 0) >= 256
                        and float(x.get("filler_proportion", 0.0) or 0.0) in (0.0, 0.25)
                        and x.get("filler_distraction") in (None, "easy")
                    ],
                ),
                (
                    "hard_filler_32_64",
                    [x for x in pe_a if 32 <= int(x.get("num_assignments", 0) or 0) < 64],
                    [x for x in pe_b if 32 <= int(x.get("num_assignments", 0) or 0) < 64],
                ),
            ]
            for tname in shared_tiers:
                slices.append(
                    (
                        f"tier:{tname}",
                        [x for x in pe_a if x.get("complexity") == tname],
                        [x for x in pe_b if x.get("complexity") == tname],
                    )
                )
            for slice_name, sa, sb in slices:
                if not sa or not sb:
                    continue
                for metric in ("mc_correct", "gen_em"):
                    try:
                        bres = paired_bootstrap_from_predictions(
                            sa, sb, metric=metric, n_resamples=n_bootstrap, seed=seed
                        )
                        bootstrap_pairs.append(
                            {
                                "model_a": ma,
                                "model_b": mb,
                                "tiers": shared_tiers,
                                "slice": slice_name,
                                "metric": metric,
                                **bres.to_dict(),
                            }
                        )
                    except ValueError:
                        continue

    figures_dir.mkdir(parents=True, exist_ok=True)
    f1 = plot_fig1_headline_4tier(
        official_baselines=official,
        vram_bench=vram_bench,
        our_multiseed=mc_by_assign,
        out_path=figures_dir / "fig1_statebench_tier1_4_ool_scaling.png",
        headline_runs=headline_runs,
        fig2_full_ool=fig2_full_ool,
        v271_vram_profile=v271_vram_profile,
    )
    f2 = plot_fig2_mechanistic_ablations(
        official_baselines=official,
        vram_bench=vram_bench,
        ablation_data=ablation_data,
        out_path=figures_dir / "fig2_mechanistic_ablations_abc.png",
        fig2_full_ool=fig2_full_ool,
    )
    f3 = plot_fig3_nl_longdoc_vs_frontier(
        official_baselines=official,
        our_gen_multiseed=gen_by_stratum,
        our_mc_max_multiseed=mc_max_by_stratum,
        out_path=figures_dir / "fig3_v271_mechanistic_and_nl_5format.png",
        nl_5format_summary=nl_5format_summary,
        fig2_full_ool=fig2_full_ool,
    )

    summary: dict[str, Any] = {
        "runs_discovered": len(headline_reports),
        "total_reports_including_tsweep": len(raw_non_fig2),
        "fig2_reports_discovered": len(fig2_reports),
        "nl_reports_discovered": len(nl_reports),
        "ema_reports_isolated": len(ema_reports),
        "multiseed_mc_by_assignments": mc_by_assign,
        "multiseed_gen_em_by_stratum": gen_by_stratum,
        "multiseed_mc_max_across_formats": mc_max_by_stratum,
        "fig2_full_ool": fig2_full_ool,
        "fig2_multiseed_groups": fig2_multiseed_groups,
        "fig2_paired_bootstrap": fig2_paired_bootstrap,
        "nl_5format_summary": nl_5format_summary,
        "v271_vram_profile_256k": v271_vram_profile,
        "paired_s3_v271_vs_gdn_pm": paired_s3_summary,
        "paired_bootstrap_comparisons": bootstrap_pairs,
        "figures": {
            "fig1": _to_portable_path(f1, fallback_root=figures_dir),
            "fig2": _to_portable_path(f2, fallback_root=figures_dir),
            "fig3": _to_portable_path(f3, fallback_root=figures_dir),
        },
    }
    serialized = json.dumps(summary, indent=2) + "\n"
    (figures_dir / "analysis_summary.json").write_text(serialized, encoding="utf-8")
    if summary_out_path is not None:
        summary_out_path.parent.mkdir(parents=True, exist_ok=True)
        summary_out_path.write_text(serialized, encoding="utf-8")
    elif figures_dir.resolve() == DEFAULT_FIGURES_DIR.resolve():
        (DEFAULT_FIGURES_DIR.parent / "analysis_summary.json").write_text(serialized, encoding="utf-8")
    return summary


def _extract_ablations_from_multiseed(
    mc_by_assign: Mapping[str, Any],
    reports: Sequence[Mapping[str, Any]],
    *,
    canonical_totals: Mapping[tuple[str, str], int] | None = None,
) -> dict[str, Any]:
    """Auto-populate Panel A/B/C ablation structures with genuine cross-seed means & stds."""
    abl_a: dict[str, list[tuple[float, float]]] = {}
    abl_b_raw: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    abl_c_raw: dict[str, list[float]] = defaultdict(list)
    abl_c_hf_raw: dict[str, list[float]] = defaultdict(list)

    for gname, tmap in mc_by_assign.items():
        per = tmap.get("periodic", {})
        pts = sorted(
            (ASSIGNMENT_MIDPOINTS[b], sd["mean"])
            for b, sd in per.items()
            if b in ASSIGNMENT_MIDPOINTS and sd.get("n_seeds", 0) > 0
        )
        low = gname.lower()
        if (
            pts
            and (
                any(k in low for k in ("beta", "gdn", "pure_delta", "householder", "v27", "v265", "v264"))
                or bool(re.search(r"(?:^|_)k2(?:_|$)", low))
            )
            and "nolyap" not in low
        ):
            abl_a[gname] = pts

    # Group raw non-Fig2 periodic reports by parent run dir to extract matched-subset T-sweeps (Panel B)
    # and per-seed OOL/hard-filler stats (Panel C)
    headline_periodic_by_run: dict[str, Mapping[str, Any]] = {}
    tsweep_periodic_by_run: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    eff_totals = canonical_totals if canonical_totals is not None else _build_canonical_totals(reports)

    for rep in reports:
        if _is_fig2_report(rep) or _is_ema_report(rep):
            continue
        per = rep.get("by_tier_and_assignments", {}).get("periodic", {})
        if not per:
            continue
        run_key = str(rep.get("_run_dir") or re.sub(r"_T\d+$", "", str(rep.get("model_name", "model"))))
        if _is_tsweep_report(rep, canonical_totals=eff_totals):
            tsweep_periodic_by_run[run_key].append(rep)
            continue

        headline_periodic_by_run[run_key] = rep
        pe = rep.get("per_example")
        if isinstance(pe, list) and pe:
            ool_rows = [r for r in pe if r.get("status") == "ok" and int(r.get("num_assignments", 0)) >= 256 and r.get("mc_correct") is not None]
            run_ool_mean = (sum(float(r["mc_correct"]) for r in ool_rows) / len(ool_rows) * 100.0) if ool_rows else None
            hf_rows = [r for r in pe if r.get("status") == "ok" and 32 <= int(r.get("num_assignments", 0)) < 64 and r.get("gen_em") is not None]
            run_hf_em = (sum(float(r["gen_em"]) for r in hf_rows) / len(hf_rows) * 100.0) if hf_rows else None
        else:
            ool = [
                float(v["mc_acc_pct"])
                for b, v in per.items()
                if b in ASSIGNMENT_MIDPOINTS and ASSIGNMENT_MIDPOINTS[b] > 256 and v.get("mc_acc_pct") is not None
            ]
            run_ool_mean = float(np.mean(ool)) if ool else None
            hf_b = per.get("[32, 64)", {})
            run_hf_em = float(hf_b["gen_em_pct"]) if hf_b.get("gen_em_pct") is not None else None

        raw_name = str(rep.get("model_group") or rep.get("model_name") or "model")
        gname = _strip_seed_suffix(raw_name)
        low = gname.lower()
        if run_ool_mean is not None and (
            any(k in low for k in ("rope", "v25", "horizon", "veto", "pure_delta", "gdn", "transformer", "v27", "v265", "v264"))
            or bool(re.search(r"(?:^|_)k2(?:_|$)", low))
        ):
            abl_c_raw[gname].append(run_ool_mean)
            if run_hf_em is not None:
                abl_c_hf_raw[gname].append(run_hf_em)

        # Fallback for single-report T-sweep metadata (e.g., synthetic unit tests without _T1/_T2 files)
        ec = rep.get("eval_config", {})
        t_val = ec.get("num_steps") if isinstance(ec, Mapping) else None
        is_fixed_t1_arch = ("v27" in low) or "gdn" in low or "transformer" in low
        if run_ool_mean is not None and t_val is not None and not is_fixed_t1_arch and run_key not in tsweep_periodic_by_run:
            label = "Lyapunov Brake=False" if "nobrake" in raw_name.lower() or "nolyap" in raw_name.lower() else "v2.6 (Lyapunov Brake=True)"
            abl_b_raw[label][int(t_val)].append(run_ool_mean)

    # Exact matched-subset T-sweep extraction when T1/T2/T8/T16 files exist for a run
    if tsweep_periodic_by_run:
        abl_b_raw.clear()
        has_pure_delta_sweep = any(
            ("pure_delta" in rk.lower() or "v265" in rk.lower()) for rk in tsweep_periodic_by_run
        )
        # Keep Panel B readable when >3 runs have T-sweeps: prioritize flagship 38M v2.6.5 + Lyap vs No-Lyap pair
        sweep_keys = sorted(tsweep_periodic_by_run.keys())
        if len(sweep_keys) > 3:
            b_priority = ("colab_p2h_v265", "p2c_v263_pure_delta_l12_t4", "p2c_v263_pure_delta_nolyap")
            selected_b: list[str] = []
            for pref in b_priority:
                for rk in sweep_keys:
                    if pref in rk.lower() and rk not in selected_b:
                        selected_b.append(rk)
                        break
            for rk in sweep_keys:
                if len(selected_b) >= 3:
                    break
                if rk not in selected_b:
                    selected_b.append(rk)
            sweep_keys = selected_b

        for run_key in sweep_keys:
            sw_reps = tsweep_periodic_by_run[run_key]
            # Once flagship PureD / v2.6.5 T-sweeps exist, focus Panel B cleanly on them
            if has_pure_delta_sweep and "horizon" in run_key.lower():
                continue
            # Find shared example_id set across sweep files
            id_sets = [
                {str(r["example_id"]) for r in sr.get("per_example", []) if r.get("status") == "ok"}
                for sr in sw_reps
                if sr.get("per_example")
            ]
            if not id_sets:
                continue
            shared_ids = set.intersection(*id_sets)
            cand_reps = list(sw_reps)
            if run_key in headline_periodic_by_run:
                cand_reps.append(headline_periodic_by_run[run_key])

            low_rk = run_key.lower()
            if "nolyap" in low_rk or "nobrake" in low_rk:
                prefix = "PureD (No-Lyap)"
            elif "horizon" in low_rk:
                prefix = "Horizon W=32"
            elif "colab_p2h" in low_rk or ("v265" in low_rk and "38m" in low_rk):
                prefix = "v2.6.5 38M"
            elif "v265" in low_rk:
                prefix = f"v2.6.5 ({run_key})"
            else:
                prefix = "PureD (Lyap=True)"

            for sr in cand_reps:
                t_val = sr.get("eval_config", {}).get("num_steps")
                pe = sr.get("per_example", [])
                if t_val is None or not pe:
                    continue
                sub = [r for r in pe if str(r["example_id"]) in shared_ids and r.get("mc_correct") is not None]
                if not sub:
                    continue
                id_sub = [r for r in sub if int(r.get("num_assignments", 0)) < 256]
                ool_sub = [r for r in sub if int(r.get("num_assignments", 0)) >= 256]
                all_mc = sum(float(r["mc_correct"]) for r in sub) / len(sub) * 100.0
                if "horizon" in low_rk:
                    if id_sub:
                        id_mc = sum(float(r["mc_correct"]) for r in id_sub) / len(id_sub) * 100.0
                        abl_b_raw[f"{prefix} ID (<256)"][int(t_val)].append(id_mc)
                    abl_b_raw[f"{prefix} All (n={len(sub)})"][int(t_val)].append(all_mc)
                else:
                    abl_b_raw[f"{prefix} All (n={len(sub)})"][int(t_val)].append(all_mc)
                    if ool_sub:
                        ool_mc = sum(float(r["mc_correct"]) for r in ool_sub) / len(ool_sub) * 100.0
                        abl_b_raw[f"{prefix} OOL (≥256)"][int(t_val)].append(ool_mc)

    abl_b: dict[str, list[tuple[int, float]]] = {
        label: sorted((t, round(float(np.mean(vals)), 2)) for t, vals in tmap.items())
        for label, tmap in abl_b_raw.items()
    }
    abl_c: dict[str, dict[str, Any]] = {}
    for gname, vals in abl_c_raw.items():
        s = summarize_seeds(vals)
        entry: dict[str, Any] = {"mean": float(s["mean"]), "std": float(s["std"])}
        if abl_c_hf_raw.get(gname):
            entry["hard_filler_gen_em"] = float(summarize_seeds(abl_c_hf_raw[gname])["mean"])
        abl_c[gname] = entry

    return {
        "ablation_a_householder": abl_a,
        "ablation_b_t_scaling": abl_b,
        "ablation_c_stale_copy": abl_c,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ai2 StateBench statistics & 300-DPI figure generator.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--official-baselines", type=Path, default=DEFAULT_OFFICIAL_BASELINES)
    parser.add_argument("--vram-bench", type=Path, default=DEFAULT_VRAM_BENCH)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--ablation-json", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headline-runs", type=str, nargs="*", default=None, help="Optional subset of model group names/substrings to plot on Fig 1.")
    args = parser.parse_args(argv)

    summary = run_analysis_and_plots(
        runs_dir=args.runs_dir,
        official_baselines_path=args.official_baselines,
        vram_bench_path=args.vram_bench,
        figures_dir=args.figures_dir,
        ablation_json_path=args.ablation_json,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        headline_runs=args.headline_runs,
    )
    print(
        json.dumps(
            {
                "runs_discovered": summary["runs_discovered"],
                "fig2_reports_discovered": summary["fig2_reports_discovered"],
                "ema_reports_isolated": summary["ema_reports_isolated"],
                "figures": summary["figures"],
            },
            indent=2,
        )
    )
    return 0


__all__ = [
    "BootstrapResult",
    "aggregate_multiseed_runs",
    "discover_eval_reports",
    "paired_bootstrap_from_predictions",
    "paired_bootstrap_test",
    "plot_fig1_headline_4tier",
    "plot_fig2_mechanistic_ablations",
    "plot_fig3_nl_longdoc_vs_frontier",
    "run_analysis_and_plots",
    "summarize_seeds",
    "unpaired_bootstrap_from_counts",
]


if __name__ == "__main__":
    raise SystemExit(main())
