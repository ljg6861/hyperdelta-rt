# `AGENTS.md` — Repository Onboarding & Engineering Contract

Read this file first before modifying code, launching experiments, or cleaning up modules in `hyperdelta-rt`. For the complete file-by-file directory and CLI reference, see [`docs/CODEBASE_GUIDE.md`](docs/CODEBASE_GUIDE.md).

---

## 1. What This Repository Is

`hyperdelta-rt` implements the **HyperDelta-RT** family of strictly **$O(N)$-time, $O(1)$-state-in-length, zero-Chain-of-Thought (Zero-CoT) Recurrent Transformers** powered by our custom fused Block-Schur WY Triton **`H-DeltaScan`** kernel ($\beta \in (0, 2)$ Householder negative eigenvalues + autonomous Law #7 Lyapunov contraction brake + Golden-Angle parallel latent worlds $K$).

### Published / Verified Milestones
1. **BabyLM Challenge 2026 Strict-Small (`HyperDelta-RT v2.5`, `59.4M`):** Live **`#4 Overall` (`53.23` NLP Avg, `41.89` Overall Avg), `#1 Pure Left-to-Right Causal`, `#1 Recurrent / O(N) / O(1)-State`, `#1 BLiMP (`75.83`), `#1 BLiMP-Supp (`65.65`), `(Super)GLUE` `68.90`** on `100%` pure official `10M`-word data (`<= 100M` words exposed). Report: [`results/babylm_2026_v2/BABYLM_2026_V2_FINAL_REPORT.md`](results/babylm_2026_v2/BABYLM_2026_V2_FINAL_REPORT.md).
2. **`HyperDelta-125M` (`1.0B` FineWeb-Edu, `HyperDelta-RT v2.3`) + Fused Triton `H-DeltaScan` (`1K→64K`):** Custom Triton kernel runs **`3.25×` fwd / `3.30×` fwd+bwd faster than FlashAttention-2 at `64K`**, with flat `O(1)` decode VRAM (`456–463 MiB`), `3.91×` lower `8K` PPL vs `GPT-2-125M`, and monotone zero-CoT `lm-eval` thinking crossover (`T = 1 → 16`).
3. **`7.20M` `Sudoku-Extreme` (`HyperDelta-RT v2.3` 2D Alternating Scan):** **`74.98%`** strict `1k`-labeled (`+19.98 pp` vs `HRM 27M`) → **`91.50%`** (`9,150/10,000`, `100%` 27-unit valid) via Latent AlphaZero Bounded RSI (`0` extra human labels, `0` test rules).
4. **Canonical `3M` (`S = 3` Seeds `[42, 137, 2025]`):** Unanimous `6/6` paired bootstrap dominance (`p <= 0.0004`) over all 4 baseline families (`Std-4L`, `8.03M Std-10L`, `Huginn`, `DualStream`). Full scientific synthesis: [`docs/BREAKTHROUGH_REPORT.md`](docs/BREAKTHROUGH_REPORT.md).

---

## 2. Architecture Lineage & CRITICAL Inheritance Warning

**DO NOT delete older files in `src/models/` without checking imports first!** Later versions subclass and import core primitives directly from earlier files:

```text
src/models/delta_workspace_rt.py   (HouseholderDeltaScan, GlobalLatentWorkspace, _FusedRMSNorm, _unit_sphere_rms)
  └── src/models/hyper_delta_rt.py (MultiWorldGlobalWorkspace)
        └── src/models/hyper_delta_v2.py   (LocalWindowDecayAttention, CausalSafeDepthwiseConv1d, ShiftedMultiWorldGlobalWorkspace)
              └── src/models/hyper_delta_v21.py  (RoPEFreeALiBiWindowAttention, RoPEFreeALiBiBookend, press_alibi_slopes)
                    └── src/models/hyper_delta_v22.py  (HybridALiBiDeltaCoda, HyperDeltaV22)
                          └── src/models/hyper_delta_v23.py  ★ FLAGSHIP v2.3 (3M/7.2M/125M, Sudoku 91.50%, spectral_householder_gate_biases)
                                ├── src/models/hyper_delta_v24.py  (BabyLM Wave 1 wider dh=96/128 ablation)
                                └── src/models/hyper_delta_v25.py  ★ FLAGSHIP v2.5 / v2.5.1 (BabyLM 2026 #4 Overall, 10L multi-stage hybrid O(N))
```

### Status Classification of `src/models/`

| File(s) | Status | Role / When to Use |
|---|---|---|
| `src/models/hyper_delta_v23.py` | **Flagship Production** | Shared-core `HyperDeltaV23` (`3M`, `7.2M` 2D Sudoku, `13M`, `50M`, `125M`, Chomsky/MQAR). **Never break checkpoint compatibility** (`strict=True` for published HF checkpoints). |
| `src/models/hyper_delta_v25.py` | **Flagship Production** | Multi-stage hybrid `O(N)` recurrent stack (`L_pre + L_core*T + L_coda`, `v2.5` & `v2.5.1` clean-room upgrades: `head_o_norm`, `emb_scale_sqrt_d`, `split_muon_qkv`, `lr_gated_ema`). Used for BabyLM 2026 `#4 Overall`. |
| `src/models/delta_workspace_rt.py`, `hyper_delta_rt.py`, `hyper_delta_v2.py`, `hyper_delta_v21.py`, `hyper_delta_v22.py` | **Live Shared Base Libraries** | Imported directly by `v2.3`, `v2.4`, `v2.5`, tests, and theory proofs. **Do not delete or break signatures.** |
| `src/models/hyper_delta_v24.py` | **Wave-1 Ablation** | Subclasses `v2.3` with `dh in {96, 128}` and `v2.4` Triton kernel; kept for BabyLM Wave 1 (`w1_C/D`) reproduction and `experiments/babylm_v2/tests/test_v24_cpu.py`. |
| `src/models/rev_ortho_rt.py`, `pde_et.py`, `hyper_dual_rt.py` | **Archived Gen 1–3 Tracks** | Early exploration architectures (Tracks A, B, D in `docs/THEORY_AND_DESIGN.md`). Kept because `tests/test_models_audit.py`, `tests/test_final_eureka_audit.py`, and `scripts/eval_pillar5_mechanistic.py` audit/compare against them. Do **not** build new experiments on these. |

---

## 3. Triton Kernel Lineage (2 Distinct Kernels — Know Which One Applies!)

| Kernel File | Head Dims (`dh`) | Key Capability | Used By |
|---|---|---|---|
| [`src/kernels/triton_h_deltascan.py`](src/kernels/triton_h_deltascan.py) | `64` (`LRT_TRITON_SCAN=1`) | Canonical fused Block-Schur WY forward + exact analytical backward + `triton_h_deltascan_step` (`O(1)` decode). `3.30×` faster than FlashAttention-2 at `64K`. | `HyperDeltaV23`, `scripts/bench_triton_vs_flashattn.py`, `scripts/train_hyperdelta_125m_chinchilla.py`, `README.md` quickstart |
| [`experiments/babylm_v2/models/triton_h_deltascan_v24.py`](experiments/babylm_v2/models/triton_h_deltascan_v24.py) | `64, 96, 128` | Extended `dh` support (including `dh=96` used by `w3_A`), SM_86 & SM_120 tuned, standalone-copyable for HF `trust_remote_code=True`. | `HyperDeltaV24`, `HyperDeltaV25`, `experiments/babylm_v2/hf_export_v2.py` |

All kernels auto-fallback cleanly to exact pure-PyTorch `chunkwise_wy_h_deltascan_ref` on CPU (`CUDA_VISIBLE_DEVICES=-1`).

---

## 4. Hard-Won Empirical Rules & Pitfalls (Do Not Repeat These!)

1. **Seven Universal Laws (`docs/THEORY_AND_DESIGN.md` §9):**
   - **Law 1 (Spherical Lock):** Lock recurrent states to unit RMS (`_unit_sphere_rms`) to prevent radial inflation freezing angular updates.
   - **Law 2 (Golden-Angle Worlds):** Use Golden-Angle orthogonal parallel worlds $K > 1$ + exact trajectory free-energy mixing to escape CSP barycenter collapse.
   - **Law 3 (`aux_loss = None`):** Never attach non-detached smoothness/velocity penalties to the recurrent backbone (causes `erank -> 1` collapse on plateaus).
   - **Law 4 (`1P` Prelude):** Keep Prelude to 1 layer on reasoning tasks so static depth-1 shortcuts don't starve the recurrent core.
   - **Law 5 (RoPE Aliasing & Shifted Windows):** High-frequency RoPE ($\theta_0 = 1$) aliases $\delta = -5$ onto $+1$ on length extrapolation; use RoPE-free ALiBi + shifted bidirectional windows for length-extrapolating algorithmic tasks.
   - **Law 6 (Spectral Householder Init):** Spread $(\alpha_0, \beta_0)$ across heads from Step 0 with $\beta \in (0, 2)$ so negative eigenvalues ($\lambda = \alpha(1-\beta) < 0$) exist immediately without seed-stochastic symmetry breaking.
   - **Law 7 (Autonomous Lyapunov Brake):** Gate recurrent updates by $\delta_t^2 / (\delta_t^2 + \varepsilon^2)$ ($\varepsilon = 0.15$) so deep unrolling ($T = 64+$) locks superlinearly instead of drifting harmonically.
2. **BabyLM 2026 Empirical Lessons (`results/babylm_2026_v2/BABYLM_2026_V2_FINAL_REPORT.md`):**
   - **Tokenizer Alignment Matters Massively:** Always configure `<|bos|>` single-sequence prepend, `<|bos|> $A <|eos|> $B` pair separator (worth `+7..+10` pts on `(Super)GLUE` pair tasks), live `\n`, and `Prepend("▁")` prefix alignment (`16.9×` on `Reading`).
   - **Perplexity vs. Entity-Tracking Inversion:** Long-window `RoPE (W=512)` reduces dev PPL (`145 → 135`) via long-range verbatim copying, which systematically causes stale-box copying on `Entity Tracking` (`-3.5 to -4.8` pts vs directional `ALiBi`).
   - **`v2.5.1` Clean-Room Upgrades:** `--head-o-norm`, `--emb-scale-sqrt-d`, `--split-muon-qkv`, and `--lr-gated-ema` eliminate terminal EMA drift and speed early convergence.
3. **Recurrent State Precision & Padding Invariance:**
   - Keep recurrent fast-weight state $S$ accumulation in **`fp32`** (never `bf16` recurrent state accumulation — causes precision decay on long traces).
   - Causal models exported for HuggingFace MUST preserve left-pad and right-pad invariance (`<= 1e-4` across arbitrary lengths/pad counts) and `AutoModel` MUST NOT expose a `.logits` attribute (`experiments/babylm_v2/eval/verify_compliance.py`).

---

## 5. Standard Verification & Hygiene Commands (CPU-Safe)

Always run local CPU verification with `CUDA_VISIBLE_DEVICES=-1` so local GPUs remain untouched (`0 MB` VRAM):

```bash
# 1. Open-source release hygiene, secret/path scan, HF cards, README links & verbatim CPU quickstarts:
CUDA_VISIBLE_DEVICES=-1 python scripts/verify_release_package.py

# 2. BabyLM v2.5 + v2.4 + tokenizer + compliance CPU unit tests:
CUDA_VISIBLE_DEVICES=-1 python experiments/babylm_v2/tests/test_v25_cpu.py
CUDA_VISIBLE_DEVICES=-1 python experiments/babylm_v2/tests/test_v24_cpu.py
CUDA_VISIBLE_DEVICES=-1 python experiments/babylm_v2/data/test_data_tokenizer.py
CUDA_VISIBLE_DEVICES=-1 python experiments/babylm_v2/eval/test_verify_compliance_cpu.py

# 3. Core scientific protocol & paper checks:
CUDA_VISIBLE_DEVICES=-1 python tests/test_final_eureka_audit.py --candidate hyper_delta_v23 --dry-run
CUDA_VISIBLE_DEVICES=-1 python analysis/theory/verify_wy_bwd_math.py
CUDA_VISIBLE_DEVICES=-1 python paper/lint_latex.py
```

---

## 6. Non-Negotiable Safety & Hygiene Rules

1. **Zero Secret / Privacy Leaks:** Never commit API keys, OAuth tokens, personal home-directory paths, local file URIs, private LAN IPs, or private SSH hostnames into any tracked file. `scripts/verify_release_package.py` enforces this automatically.
2. **Never Commit Large Binaries or Raw Data:** Keep `*.pt`, `*.safetensors`, `*.npz`, `*.tar.gz`, `data/`, and raw `runs/` gitignored. Upload weights to HuggingFace and commit only lightweight audited summaries/cards.
3. **Preserve Published Reproducibility:** Never break `strict=True` checkpoint loading for `HyperDeltaV23` or `HyperDeltaV25`, never modify `paper/` figures/tables without re-running `paper/lint_latex.py`, and never move goalposts in `docs/EVAL_PROTOCOL.md`.
4. **Local GPU Etiquette:** Always use `CUDA_VISIBLE_DEVICES=-1` for CPU tests/audits, and acquire `src/gpu_lock.py` when running local GPU benchmarks.
5. **Isolate New Research Tracks:** Place new multi-wave campaigns in their own isolated directory under `experiments/<campaign>/` and `results/<campaign>/`, subclassing or creating a new `src/models/hyper_delta_v2X.py` rather than mutating shipped `v2.3` or `v2.5`.
