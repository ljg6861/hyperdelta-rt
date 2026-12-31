# Codebase Guide & Complete Directory Map (`docs/CODEBASE_GUIDE.md`)

A complete, exact reference to every active directory, module, CLI script, test suite, and artifact in `hyperdelta-rt`. For the high-level engineering contract and architectural rules, read [`AGENTS.md`](../AGENTS.md) first.

---

## 1. Documentation Index

| Document | Scope |
|---|---|
| [`AGENTS.md`](../AGENTS.md) | **Start here.** Architecture lineage, critical inheritance dependencies, kernel map, empirical laws, and verification commands. |
| [`README.md`](../README.md) | Public release overview, headline results (BabyLM 2026 `#4`, `125M` Path A, `91.50%` Sudoku-Extreme, `3M` `S=3`), quickstarts, and 1-command reproduction table. |
| [`docs/BREAKTHROUGH_REPORT.md`](BREAKTHROUGH_REPORT.md) | Comprehensive audited scientific report across `3M` (`S=3`), `13M`, `50M`, `125M` (`1.0B` FineWeb-Edu), `7.2M` Sudoku-Extreme RSI, Chomsky/MQAR, and BabyLM 2026 `#4`. |
| [`docs/THEORY_AND_DESIGN.md`](THEORY_AND_DESIGN.md) | First-principles mathematical derivations, Tracks A–C foundations, and formal statements of the **Seven Universal Laws** (§9) up through `HyperDelta-RT v2.3`. |
| [`docs/EVAL_PROTOCOL.md`](EVAL_PROTOCOL.md) | Non-negotiable 5-pillar falsification protocol, anti-leakage hashing rules, FLOP/param parity tolerances, and multi-seed statistical standards. |
| [`results/babylm_2026_v2/BABYLM_2026_V2_FINAL_REPORT.md`](../results/babylm_2026_v2/BABYLM_2026_V2_FINAL_REPORT.md) | Complete BabyLM Challenge 2026 Strict-Small Wave 1–6 ablation ledger, `#4 Overall` leaderboard breakdown, and scientific findings. |
| [`paper/README_BUILD.md`](../paper/README_BUILD.md) | Build, Overleaf/arXiv packaging, and static linting instructions for `paper/hyperdelta_rt.tex`. |

---

## 2. Core Library (`src/`)

### Core Infrastructure
| File | Purpose |
|---|---|
| `src/common.py` | Shared `ModelConfig`, `ModelOutput`, `BaseModel`, `RMSNorm`, `SwiGLU`, `RotaryEmbedding`, `MultiHeadAttention`, SDPA masks, and `seed_everything`. |
| `src/trainer.py` | Standardized training & evaluation loop (`TrainConfig`, `train_and_evaluate`) enforcing Protocol §5 JSONL logging. |
| `src/metrics.py` | Exact parameter accounting (`count_params`), analytical + `FlopCounterMode` FLOPs (`estimate_flops`, `measure_flops_pytorch`), latency/VRAM profiling, and latent diagnostics (`erank`, norms). |
| `src/gpu_lock.py` | Cross-process GPU mutual exclusion (`GPULock`, `gpu_lock`) and VRAM budget assertions. |

### Kernels (`src/kernels/`)
| File | Purpose |
|---|---|
| `src/kernels/triton_h_deltascan.py` | Canonical fused Block-Schur WY Triton `H-DeltaScan` forward + exact analytical backward + `O(1)` streaming step (`triton_h_deltascan`, `triton_h_deltascan_step`), with exact CPU fallback (`chunkwise_wy_h_deltascan_ref`). |

### Models (`src/models/`)
| File | Status | Key Exports |
|---|---|---|
| `src/models/hyper_delta_v23.py` | **Flagship (`v2.3`)** | `HyperDeltaV23`, `HybridALiBiDeltaCodaV23`, `spectral_householder_gate_biases`. Powers `3M`, `7.2M` 2D Sudoku (`91.50%`), `13M`, `50M`, and `125M` (`1.0B` FineWeb-Edu). |
| `src/models/hyper_delta_v25.py` | **Flagship (`v2.5`/`v2.5.1`)** | `HyperDeltaV25`, `HybridALiBiDeltaBlockV25`, `V25_PRESETS`, `build_v25_config`. Multi-stage hybrid `O(N)` recurrent stack powering BabyLM 2026 `#4 Overall`. |
| `src/models/hyper_delta_v24.py` | **BabyLM Wave 1** | `HyperDeltaV24` (`dh=96/128` shared-core ablation subclassing `HyperDeltaV23`). |
| `src/models/delta_workspace_rt.py` | **Live Base Lib** | `HouseholderDeltaScan`, `GlobalLatentWorkspace`, `_FusedRMSNorm`, `_unit_sphere_rms`, `_chunkwise_wy_core_from_chunks`. Imported by all HyperDelta versions. |
| `src/models/hyper_delta_rt.py` | **Live Base Lib** | `MultiWorldGlobalWorkspace`, `HyperDeltaRT` (Gen-4 v1). Imported by `v2` and `v21`. |
| `src/models/hyper_delta_v2.py` | **Live Base Lib** | `LocalWindowDecayAttention`, `CausalSafeDepthwiseConv1d`, `LinearDeltaCoda`, `ShiftedMultiWorldGlobalWorkspace`, `_inv_softplus_tensor`. Imported by `v21`–`v25`. |
| `src/models/hyper_delta_v21.py` | **Live Base Lib** | `RoPEFreeALiBiWindowAttention`, `RoPEFreeALiBiBookend`, `press_alibi_slopes`, `HyperDeltaV21`. Imported by `v22`, `v24`, `v25`. |
| `src/models/hyper_delta_v22.py` | **Live Base Lib** | `HybridALiBiDeltaCoda`, `HyperDeltaV22`. Direct superclass of `HyperDeltaV23`. |
| `src/models/rev_ortho_rt.py` | **Archived Track A** | `RevOrthoRT` (Gen-1/2 reversible orthogonal prototype; tested in `tests/test_models_audit.py`). |
| `src/models/pde_et.py` | **Archived Track B** | `PDEET` (Gen-1/2 primal-dual energy equilibrium prototype; tested in `tests/test_models_audit.py`). |
| `src/models/hyper_dual_rt.py` | **Archived Track D** | `HyperOrthoRT` (Gen-3 symplectic parallel-worlds prototype; compared in `scripts/eval_pillar5_mechanistic.py` & `tests/test_models_audit.py`). |

### Baselines (`src/baselines/`)
| File | Baseline Family |
|---|---|
| `src/baselines/standard_transformer.py` | Modern Llama/GPT-style Transformer (RoPE, SwiGLU, RMSNorm, SDPA/FlashAttention; iso-param, iso-FLOP, & Explicit CoT). |
| `src/baselines/looped_transformer.py` | Weight-tied Universal / Looped Transformer with step conditioning. |
| `src/baselines/huginn_recurrent.py` | Huginn-style Prelude–Core–Coda recurrent depth with input-injection adapter & truncated BPTT. |
| `src/baselines/dual_stream_recursive.py` | HRM/TRM-style nested dual-timescale ($z_L, z_H$) recursive transformer. |

### Leak-Free Benchmarks (`src/benchmarks/`)
| File | Benchmark Suite |
|---|---|
| `src/benchmarks/base.py` | `BenchmarkDataset`, `BenchmarkSplits`, SHA-256 split hashing, zero-overlap assertions. |
| `src/benchmarks/s5_group.py` | $\mathsf{NC}^1$-complete non-solvable $S_5$ group composition (v3.1). |
| `src/benchmarks/graph_reasoning.py` | `11×11` Braided Cyclic Maze shortest-path planning (v2). |
| `src/benchmarks/csp_sudoku.py` | `6×6` Hard Backtracking Sudoku (`>= 2` MRV backtracks, digit-symmetry deduplicated). |
| `src/benchmarks/compositional_math.py` | Multi-digit carry-chain addition (`2–4d → 6d/8d/64d`) & nested modular arithmetic. |
| `src/benchmarks/language_modeling.py` | Document-disjoint TinyStories causal LM (`ID-256 → OOD-512`). |
| `src/benchmarks/sudoku9x9.py` | `9×9` Sudoku generator, canonical digit-relabeling & exact MRV solver utilities. |
| `src/benchmarks/reasoning_grids.py` | External HRM/TRM grids (`sapientinc/sudoku-extreme` & `sapientinc/maze-30x30-hard-1k`, $D_4$+digit leak-checked). |
| `src/benchmarks/frontier_lm.py` | `FineWeb-Edu` streaming LM splits (`1024 → 2048/4096/8192`) with stride-1 16-gram overlap filter. |
| `src/benchmarks/public_sota_suite.py` | DeepMind Chomsky Hierarchy (`Delétang et al.`) & Stanford Zoology `MQAR` (`Arora et al.`). |

---

## 3. Canonical CLI Scripts (`scripts/`)

| Script | Domain / Purpose |
|---|---|
| **Shared Protocol & Core `3M`–`13M`** | |
| `scripts/benchmark_protocol.py` | Canonical split loaders, hyperparameter grids, and baseline builders shared across runners & audits. |
| `scripts/run_baselines.py` | Run all 4 baseline families across the 5 canonical `3M` domains. |
| `scripts/run_multiseed_baselines.py` | Run `S = 3` multi-seed baseline paired checkpoints (`[42, 137, 2025]`) at locked `id_val` LRs. |
| `scripts/run_hyper_delta_v23.py` | Canonical `3M` (`S = 3`) runner for flagship `HyperDelta-RT v2.3`. |
| `scripts/run_hyper_delta_v22.py` | `HyperDelta-RT v2.2` comparison runner (also imported by `run_scale13m.py` & theory autopsies). |
| `scripts/run_scale13m.py` | `4×` scale-up (`13M` TinyStories LM) runner comparing `v2.3`, `v2.2`, `Huginn`, and `Std-13M`. |
| `scripts/eval_pillar5_mechanistic.py` | Native Pillar 5 causal interventions, Law #7 Lyapunov brake proofs, symmetry invariance & adaptive halting. |
| `scripts/test_hyper_delta_v23.py` | Standalone CPU/GPU self-audit script for flagship `HyperDeltaV23`. |
| **Path A: Triton `1K→64K` & `1.0B` `HyperDelta-125M`** | |
| `scripts/bench_triton_vs_flashattn.py` | Stage-0 numerical parity (`5/5`) + `1K→64K` operator & end-to-end `125M` benchmark vs FlashAttention-2. |
| `scripts/run_frontier_scale.py` | `50M` & `125M` `FineWeb-Edu` (`V=16,384`) frontier scaling runner. |
| `scripts/train_hyperdelta_125m_chinchilla.py` | `1.0B` iso-token `FineWeb-Edu` (`GPT-2 BPE 50,257`, `L=2048`) pretraining harness (`HyperDelta-125M` vs `GPT-2-125M`). |
| `scripts/eval_hyperdelta_125m_suite.py` | Official EleutherAI `lm-eval` (`T = 1..16`), `WT-2/103`, and `64K` NIAH suite. |
| `scripts/sample_125m_evolution.py` | Zero-VRAM CPU qualitative sampler comparing `T = 1` vs `T = 8` completions across `125M` checkpoints. |
| **External Reasoning & Public SOTA** | |
| `scripts/reproduce_sudoku_sota.py` | **1-Command turnkey reproduction** of `89–91.5%` `7.20M` Sudoku-Extreme (`--smoke-test`, `--preset fast/full`). |
| `scripts/run_reasoning_benchmarks.py` | Base training & evaluation for `sapientinc/sudoku-extreme` (`74.98%` strict `1k`) and `maze-30x30`. |
| `scripts/run_latent_alphazero_rsi.py` | Zero-label multi-round self-play distillation (`Round 1–5`, `23,948` verified self-solved puzzles). |
| `scripts/run_rsi_consolidation.py` | Final Round 6 smooth `id_val_loss` consolidation (`89.05% → 91.50%`). |
| `scripts/run_public_sota_suite.py` | DeepMind Chomsky Hierarchy & Stanford Zoology `MQAR` benchmark runner. |
| **Release Audit & Dashboard** | |
| `scripts/verify_release_package.py` | Automated CPU release hygiene audit (HF cards, `.gitignore`, README/doc links, secret/path scan, verbatim CPU quickstarts). |
| `scripts/live_dashboard.py` | Optional local LAN live training/eval dashboard (`0 MB` GPU VRAM). |

---

## 4. Isolated Experiment Campaigns (`experiments/`)

### BabyLM Challenge 2026 Strict-Small (`experiments/babylm_v2/`)
Self-contained codebase for our live `#4 Overall` / `#1 Pure Causal` / `#1 Recurrent` BabyLM 2026 submission (`HyperDelta-RT v2.5` & `v2.5.1`):
- `train_v2.py` — Multi-GPU DDP training harness (`v2.4` / `v2.5` / `v2.5.1`, AdaMuon + AdamW, `split_muon_qkv`, `lr_gated_ema`, legal online EMA self-distillation, strict `<= 100M`-word exposure cap).
- `hf_export_v2.py` — Exports standalone `trust_remote_code=True` HuggingFace directories (`v2.4` & `v2.5`).
- `models/{configuration,modeling}_hyperdelta_{v24,v25}.py` + `models/triton_h_deltascan_v24.py` — Standalone HF model definitions and `dh in {64, 96, 128}` Triton WY kernels.
- `data/{train_unigram_32k,curriculum_dataset,test_data_tokenizer}.py` — Exclusive `32,768`-vocab Unigram tokenizer builder (`BOS` + `<|eos|>` pair template + `Prepend("▁")`), curriculum data loader, and CPU tests.
- `eval/{verify_compliance,test_verify_compliance_cpu,summarize_eval_v2}.py` + `eval/run_{fast_zeroshot,full_eval}_v2.sh` + `eval/babylm_2026_rules_and_targets.md` — Independent 19-point compliance verifier (including isolated `python -I` left/right-pad invariance & `AutoModel` `.logits`-absence checks) and official eval orchestration.
- `tests/{test_v24_cpu,test_v25_cpu,bench_triton_v24_gpu,bench_v25_gpu}.py` — CPU unit tests & GPU microbenchmarks.
- `diagnostics/` — Root-cause postmortems (`run1_root_cause_report.md`, `wave1_t_sweep_and_blimp_supp_report.md`).

---

## 5. Tests, Analysis, Paper & Artifacts

- **`tests/` (Independent Verification Suites):**
  - `tests/test_harness_audit.py` — Automated Protocol §6 gates (split anti-leakage, causal perturbation, `FlopCounterMode` parity, baseline fairness).
  - `tests/test_models_audit.py` — Adversarial architectural audit suite across novel architectures (`RevOrtho`, `PDE-ET`, `DeltaWorkspace`, `HyperOrtho`, `HyperDelta v1–v2.3`).
  - `tests/test_final_eureka_audit.py` — Full 5-pillar statistical proof & paired bootstrap verdict auditor (`--dry-run` works on CPU).
  - `tests/audit_results.py` — Read-only JSONL compliance & schema auditor across `results/*.jsonl`.
- **`analysis/` (Figures & Theory Proofs):**
  - `analysis/generate_figures.py` — CPU-only 300-DPI publication figure pipeline generating `analysis/figures/fig1..fig8.png`.
  - `analysis/theory/verify_wy_bwd_math.py` — Exact `fp64 <= 5.1e-15` analytical proof of Block-Schur WY forward + backward.
  - `analysis/theory/verify_frontier_50m_125m.py` — CPU parameter & KV-cache sizing audit for `50M` and `125M` tiers.
  - `analysis/theory/verify_*.py`, `autopsy_*.py`, `diagnose_s5_and_fixes.py` — Historical mathematical & mechanistic verification scripts directly cited by `docs/THEORY_AND_DESIGN.md`.
- **`paper/`:** arXiv LaTeX preprint (`hyperdelta_rt.tex`, `references.bib`, `lint_latex.py`, `README_BUILD.md`).
- **`huggingface/`:** Live HuggingFace Model Cards (`HyperDelta-59M-BabyLM-v25-w3A`, `HyperDelta-125M`, `HyperDelta-7.2M-Sudoku`).
- **`results/`:** Audited JSONL/JSON result ledgers organized by campaign (`results/babylm_2026_v2/`, `results/hyperdelta_125m/`, `results/reasoning_benchmarks/`, `results/public_sota/`, `results/frontier/`, `results/scale13m/`, and canonical `3M` ledgers at `results/*.jsonl`). Binary checkpoints and huge dumps are gitignored.
