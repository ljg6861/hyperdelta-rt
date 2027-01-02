# Adversarial Audit Report: Phase 1 Protocol, v2.6 Architecture, Baselines, Data Pipeline, Evaluator & Trainer

**Auditor:** `@verifier` (independent read-only adversarial audit)  
**Date:** 2026-12-30  
**Compute Used:** Strictly CPU (`CUDA_VISIBLE_DEVICES=-1`, **0 MB** local Windows GPU VRAM)  
**Initial Audit Verdict:** FAIL (2 Critical, 4 High, 2 Medium defects filed in #19)  
**Final Post-Fix Verdict:** **PASS** — **ALL 8 defects (D1–D8) + `PROTOCOL_LOCK.md` erratum independently re-verified CLOSED & PASS** (`67/67` CPU pytest passing, real cl100k-style BPE verified across all 5 v2 formatters, real 2-rank CPU DDP verified, zero protected-path modifications).

---

## Executive Summary (Post-Fix Sign-Off)

| Audit Domain | Initial | Post-Fix | Verification Evidence |
|---|---|---|---|
| **1. Protocol & Official Baselines (`PROTOCOL_LOCK.md`, `official_baselines.json`)** | WARN | **PASS** | Exact fidelity to `vendor/state-bench`, `arXiv:2611.03094`, `olmo-eval`, and `olmicro`. Minor erratum (`PROTOCOL_LOCK.md:182`) corrected to accurately state `O(1)` in `N` and `O(T)` in `T` (~16 MB at `T=16`). |
| **2. `triton_h_deltascan_v26.py` + `hyper_delta_v26.py` (Causality, O(1), fp32 `S`)** | FAIL (D1) | **PASS** | **D1 CLOSED:** Stage 2 fwd (`P_c @ S`, `K_tilde^T @ W_c`), Stage 3 readout (`Q_c @ S_v`), and Stage 2 bwd (`K_tilde @ dS`, `P_c^T @ dW_c`) unconditionally use IEEE fp32 `tl.dot(..., input_precision="ieee")`; `U, P` strictly fp32; `use_bf16_dot=False` in `no_grad` streaming; fp32 unit-L2 Q/K norm in `no_grad` bf16 chunks (`||k||_2 == 1.0000000`). Causality (0.0 bwd leak, `<=1e-5` fwd across 17 configs), NaN stress, `beta_max=2.0` vs `1.0`, `delta_veto`, `horizon_split`, Law #7 Lyapunov brake all **PASS**. GPU 0 RTX 3090 benchmark (#22) confirmed `0.666–0.716 GiB` flat `O(1)` VRAM at `256K` (`47×` faster than KV Transformer). |
| **3. `baselines.py` (Fairness & Iso-Parameter Matching)** | FAIL (D3) | **PASS** | **D3 CLOSED:** `VanillaGDN` (`GDN+`/`GDN±`) non-residual `qkv_conv` switched to Kaiming Uniform (`conv.reset_parameters()`, zero bias) matching `fla`/`olmicro`; bf16 `o_b` median variance lifted `210×` (`4.60e-6` → `9.68e-4 >> norm_eps=1e-6`). Iso-param parity (`<=0.6%` spread), `split_muon_qkv`, and causality all **PASS**. |
| **4. `data_pipeline.py` (Zero Leakage & Tokenization)** | PASS | **PASS** | Local regeneration reproduces HF `allenai/state-bench` `canonical/test` IDs 100%; `verify_zero_leakage` catches all 4 injected collision/OOL modes (`instance_id`, `source_instance_id`, train/val dup, `n=512 > 256`). |
| **5. `evaluator.py` (MC Parity, Zero-CoT Gen EM, fp32 Guard, Loaders)** | FAIL (D2,D4–D6) | **PASS** | **D2 CLOSED:** `_prepare_prefill_and_continuations` prefills `encode(prefix+joiner)` for `\n` / backward-merging joiners and bare `encode(prefix)` for `" "` (`olmo-eval` parity), with `joiner_ids=()` on greedy decode; verified **0 fallbacks & 100% train==eval token parity** on real `cl100k`-style BPE across all 5 v2 formatters. **D4 CLOSED:** `_iter_block_states` recursively flattens nested `core_states[t][l]` (negative test catches `bf16` core state). **D5 CLOSED:** Non-streaming `stop_on_newline` unified to `.lstrip()`. **D6 CLOSED:** `load_statebench_checkpoint` accepts all `VALID_ARCHS` (`vanilla_gdn_pm`, `standard_transformer_nope`) and filters extraneous keys. |
| **6. `train_statebench.py` (DDP, Loss Modes, ID-Val Guard)** | WARN (D7–D8) | **PASS** | **D7 CLOSED:** `evaluate_id_validation` preserves `_entropy_free_energy_mix` when `k_eval > 1`. **D8 CLOSED:** `_DDPTrainLossWrapper` (plain Tensor outputs — catching PyTorch DDP `@dataclass` skipping!) + in-forward `chunked_loss_targets`/`deep_sup_step_idx` + `static_graph=True` verified on real 2-rank CPU `gloo` DDP (`T=2` + `deep_supervision` + `gradient_checkpointing` + `d_emb=32`, exact rank sync `<= 1e-6`). |
| **7. Isolation & Protected Paths (`git status`)** | PASS | **PASS** | Zero modifications to any protected path during this campaign (verified via `git status` + file mtimes). |

---

## Defect Resolution Ledger (D1–D8 + Doc Erratum)

| ID | Severity | Owner | Exact Root Cause (Initial Audit) | Fix & Independent Re-Verification | Status |
|---|---|---|---|---|---|
| **D1** | **CRITICAL** | `@architect` | `triton_h_deltascan_v26.py:520,998,1016,1125,2451` + `hyper_delta_v26.py:1204` + `baselines.py:923`: `USE_BF16_DOT=True` downcast fp32 `S` to 7-bit `bf16` inside Stage 2 (`17.38%` state corruption at 64K / 1,000 chunks). | Stage 2 fwd/bwd & Stage 3 readout forced to `tl.dot(..., input_precision="ieee")`; `U, P` strictly fp32; `use_bf16_dot=False` in `no_grad` streaming; fp32 unit-L2 Q/K norm in `no_grad` bf16 chunks. Verified via code inspection + `test_d1_d3_audit_regressions_fp32_stage2_and_gdn_conv_init` (256-chunk Householder carry `rel_err < 1e-4`). *(Note: `@infra` should sync patched kernel to `anton` & run quick `<30s` GPU 0 warm-cache parity check before Phase 2 launch.)* | **CLOSED / PASS** |
| **D2** | **CRITICAL** | `@researcher` | `evaluator.py:339-351,741,823`: Encoding bare `prefix` with `joiner="\n"` caused 100% BPE `;\n` / `:\n` merge mismatch across all 5 v2 formatters (OOD `[";", "\n"]` vs training `";\n"`), plus standalone `" "` injection in `greedy_generate_from_state`. | `_prepare_prefill_and_continuations` prefills `prefix + "\n"` (or any backward-merging joiner) and bare `prefix` for `" "` (`olmo-eval` parity), passing `joiner_ids=()` in greedy decode. Independently verified on real `cl100k`-style BPE across **5/5 v2 formatters**: `0` fallbacks, exact `prefill_ids + cont[0] == tokenize_example(...).input_ids`. | **CLOSED / PASS** |
| **D3** | **HIGH** | `@architect` | `baselines.py:1096-1099`: `std=0.02` on non-residual `VanillaGDN.qkv_conv` crushed `v_rms` 28× and `o_b` var 360× (`med=4.6e-6`, `min=2.3e-9 < norm_eps=1e-6`), silently handicapping `GDN+`/`GDN±`. | Switched to standard Kaiming Uniform (`blk.qkv_conv.conv.reset_parameters()`, zero bias) matching `fla`/`olmicro`. Independently verified bf16 `v_rms = 0.0911`, `o_b_var med = 9.68e-4` (`210×` SNR restoration). | **CLOSED / PASS** |
| **D4** | **HIGH** | `@researcher` | `evaluator.py:282-302`: `_assert_fp32_stream_state` iterated flat over nested `core_states[T][L]`, silently skipping all core layers. | Added recursive `_iter_block_states`. Independently verified injecting `bfloat16` into `st.core_states[1][1].delta_state` raises `RuntimeError`. | **CLOSED / PASS** |
| **D5** | **HIGH** | `@researcher` | `evaluator.py:587` vs `563`: Non-streaming `greedy_generate_from_state` broke early on `"\na"`, handicapping non-streaming models (`HyperDelta-125M`/HF) on leading `\n`. | Unified non-streaming stop condition to `if "\n" in decoded_so_far.lstrip(): break`. Independently verified `"\na ?= 10;\n"` decodes completely (`a ?= 10;`). | **CLOSED / PASS** |
| **D6** | **HIGH** | `@researcher` | `evaluator.py:1225-1228`: `load_statebench_checkpoint` rejected canonical `VALID_ARCHS` strings `"vanilla_gdn_pm"` and `"standard_transformer_nope"`. | Added both names with default `beta_max=2.0`/`use_rope=False` and dataclass field filtering. Independently verified with extraneous metadata keys. | **CLOSED / PASS** |
| **D7** | **MEDIUM** | `@architect` | `train_statebench.py:646`: `evaluate_id_validation` hardcoded `skip_lm_head=True` even when `k_eval > 1`, bypassing `_entropy_free_energy_mix`. | Guarded `use_skip_head = not (isinstance(raw_model, HyperDeltaRTv26) and raw_model.k_eval > 1)`. Verified by `test_d7_d8_k2_val_and_grad_ckpt_deep_supervision`. | **CLOSED / PASS** |
| **D8** | **MEDIUM** | `@architect` | `train_statebench.py:579,1038`: Multi-GPU DDP hazard calling `raw_model.coda_blocks` twice outside `DDP.forward` (+ hidden PyTorch DDP `@dataclass ModelOutput` tensor-traversal hazard discovered during fix!). | Folded `chunked_loss_targets` & `deep_sup_step_idx` inside `forward(...)` + `_DDPTrainLossWrapper` (plain Tensors) + `static_graph=True` for static topologies. Verified by real 2-rank CPU `gloo` DDP test (`<= 1e-6` rank sync). | **CLOSED / PASS** |
| **Doc** | **MINOR** | `@researcher` | `PROTOCOL_LOCK.md:182`: Overstated streaming state as `O(1)` in depth `T`. | Corrected to strictly `O(1)` in sequence length `N` and `O(T)` across latent passes `t ∈ {0..T-1}` (~0.13 MB/layer, ~16 MB at `T=16`, flat in `N`, matching #22 GPU measurements). | **CLOSED / PASS** |

---

## Final Verification Suite Log (CPU-Only, 0 MB Local GPU VRAM)

- **Full Combined Pytest Run (`$env:CUDA_VISIBLE_DEVICES="-1"`):**
  - `experiments/statebench/tests/test_v26_and_baselines.py` + `test_data_and_eval.py` + `test_trainer_smoke.py`: **`67 passed in 87.86s`** (`0 failed`, `0 skipped`).
- **Independent Adversarial Verification Scripts (CPU-only):**
  - Future-token causal leakage test across kernel (fwd/streamed/ckpt/`delta_norm`/bwd: `0.00e+00` bwd leak) and all 17 model configurations (`<= 1e-5` fp32 diff): **PASS**.
  - Real `cl100k`-style BPE (`tokenizer.json`) across all 5 v2 formatters (`integer-code-modular`, `spreadsheet-cells-modular`, `people-in-rooms`, `cube-painting`, `status-lights`): **PASS** (`0` fallbacks, exact train==eval token parity for `joiner="\n"`, exact `olmo-eval` parity for `joiner=" "`).
  - Nested `core_states[1][1]` bf16 negative check, non-streaming leading-`\n` check, canonical `VALID_ARCHS` checkpoint load + extra-key filtering, `VanillaGDN` post-D3 bf16 variance restoration (`9.68e-4` med): **PASS**.
  - Protected-paths isolation check (`src/models/hyper_delta_v23.py` [untouched since `2026-12-29 18:33:35`], `src/models/hyper_delta_v25.py`, `results/babylm_2026/`, `results/babylm_2026_v2/`, `results/reasoning_benchmarks/`, `results/hyperdelta_125m/`, `paper/`): **PASS (0 files modified after campaign start)**.

**Gate Decision:** **CLEARED FOR PHASE 2 / PHASE 3 EXECUTION** (pending `@infra` syncing patched D1/D3/D7/D8 files to `anton` and confirming `<30s` GPU 0 post-D1 parity check).

---

## Addendum: `HyperDelta-RT v2.6.1` Upgrade Audit (#40) — **PASS**

Independently re-verified on CPU (`CUDA_VISIBLE_DEVICES=-1`, 0 MB GPU) after `#40`:
- **Causality & Streaming Parity (`delta_qkv_conv_kernel=4`, `use_delta_out_gate=True`)**: **PASS** across all 4 `attn_mode`s (`pure_delta`, `horizon_split`, `delta_veto`, `rope_w512`) — zero future-token leakage in parallel & streaming modes (`<= 1e-5` across `tc in {1, 4, 16, 17, 33}`), exact parallel-vs-streaming parity (`<= 1e-4`), Kaiming Uniform init on `delta_qkv_conv` (`std ~ 0.29`, bias `0.0`), and flat `O(1)` streaming state memory across `N` (`delta_conv_state` shape `[..., 3]` properly cloned and accounted in `memory_bytes()`).
- **Exact `d_emb=None, V=100,352` Iso-Parameter Parity (`baselines.py`)**: **PASS** across all 6 `VALID_ARCHS` + all v2.6 modes (`@38M`: `0.15%` total / `0.48%` non-embed spread; `@48M`: `0.05%` total / `0.26%` non-embed spread; identical `embed_params`).
- **Legacy v2.6 Checkpoint Compatibility**: **PASS** (`HyperDeltaV26Config.from_dict` cleanly defaults legacy dicts missing new keys to `delta_qkv_conv_kernel=0, use_delta_out_gate=False`).
- **Fair ID-Only `--length-curriculum` (`train_statebench.py`)**: **PASS** — strictly filters train sampler only (`val_sampler` unfiltered on full ID-val `n <= 256`), DDP-synchronized stage transitions across ranks, zero overlap between rank shards.
- **Protected Paths Isolation**: **PASS** (0 protected files modified).
- **Proactive Guardrail for Phase 3**: `spreadsheet-cells-modular` has `max_doc_len = 5,151` (#33); pass `--max-seq-len 6144` (not default `4096`) in Phase 3 training so zero completions are right-truncated!

---

## Addendum 2: `HyperDelta-RT v2.6.2` Upgrade Audit (#52) — **PASS**

Independently re-verified on CPU (`CUDA_VISIBLE_DEVICES=-1`, 0 MB local GPU VRAM) across `src/models/hyper_delta_v26.py`, `experiments/statebench/train_statebench.py`, `experiments/statebench/baselines.py`, and `experiments/statebench/evaluator.py`:
- **Unbroken Residual Core & Zero DDP Unused Params (`residual_core_mode=True`)**: **PASS** — `prelude_norm = core_out_norm = None`; `t_idx == 0` is a pure unbroken Pre-RMSNorm residual pass with dummy `0.0 * (recur_gate + gate_norm)` gradient touch at `T == 1`; verified **0 unused/missing/non-finite gradients** across `T ∈ {1, 2} × K ∈ {1, 2}` and under `deep_supervision + gradient_checkpointing + chunked_loss` (safe for `DDP(find_unused_parameters=False)`). `anc_scale` (1D, init `0.1`) is cleanly routed to `adam_nodecay_params` (`weight_decay=0.0`).
- **Scale-Invariant Law #7 Lyapunov Contraction (`_outer_residual_lyapunov_update`)**: **PASS** — `du_rms` & `h_rms` reduce strictly over `dim=-1` (zero sequence-axis leakage), computed in `float32` with `add(1e-12).sqrt()` (zero NaN grads on zero/masked tokens and `bf16` extreme-step stress). Verified: (a) tiny step `r ~ 0.01 << r_max=0.5` preserves gradient flow (`min brake ratio = 0.9996 > 0.99`, zero small-grad killing); (b) huge `100×` step strictly bounded (`max ||h_next - h||_rms / ||h||_rms = 0.2564 <= r_max=0.5`); (c) `use_lyapunov_brake=False` toggle is strictly non-noop at `T=4` (`max diff = 3.86e-2`).
- **Causality & Streaming Parity**: **PASS** across all 4 `attn_mode`s (`pure_delta`, `horizon_split`, `delta_veto`, `rope_w512`), `T ∈ {1, 2, 4}`, `K ∈ {1, 2}`, and `use_lyapunov_brake ∈ {True, False}` — zero future-token leakage in parallel & streaming modes (`<= 1e-5` across `tc ∈ {1, 4, 16, 17, 33}`) and exact parallel-vs-streaming parity (`<= 1e-4`).
- **Legacy v2.6.0 & v2.6.1 Checkpoint Compatibility**: **PASS** (`HyperDeltaV26Config.from_dict`, called by `evaluator.py:load_statebench_checkpoint`, cleanly reloads both v2.6.0 and v2.6.1 `state_dict`s with `strict=True`).
- **Exact `d_emb=None, V=100,352` Iso-Parameter Parity**: **PASS** (`38M` `v2.6.2 L=6` `38,010,672` vs `GDN± L=12` `38,033,760`: `0.06%` total, `0.19%` non-embed, identical `embed_params`; `hyperdelta_v25_control` receives the identical `residual_core_mode=True` backbone so `attn_mode` is the sole isolated variable).
- **Combined CPU Pytest (`test_v26_and_baselines.py` + `test_trainer_smoke.py`)**: **`49 passed in 319.93s`** (`0 failed`, `0 skipped`).
- **Protected Paths Isolation**: **PASS** (0 protected files modified).

---

## Addendum 3: `HyperDelta-RT v2.6.3` Upgrade Audit (#64) — **PASS**

Independently re-verified on CPU (`CUDA_VISIBLE_DEVICES=-1`, 0 MB local GPU VRAM) across `src/models/hyper_delta_v26.py`, `experiments/statebench/train_statebench.py`, `experiments/statebench/baselines.py`, and `experiments/statebench/evaluator.py`:
- **Input-Injected Latent Recurrence (`input_inject_mode=True`) & DDP Safety**: **PASS** — `prelude_norm = core_out_norm = anc_norm = anc_proj = anc_scale = None`; `inject_proj` (`std=0.02`) + `inject_norm` active at `t >= 1` with DDP-safe `0.0 * (...)` touch at `T == 1`. Verified **0 unused/missing/non-finite gradients** across `T ∈ {1, 2, 4} × K ∈ {1, 2}` (`pure_delta` and `horizon_split` with `delta_head_ratio=0.75` -> `h_delta=3, h_attn=1`), genuine `K=2` Golden-Angle world divergence, and **REAL 2-rank CPU `gloo` DDP `weighted_sample` (`drawn_T=[3,3,1,3,1,4,2,2]`) with BOTH `gradient_checkpointing=False` AND `gradient_checkpointing=True` (`rank_diff = 0.00e+00`)**.
- **Scale-Invariant Law #7 Lyapunov Brake (`_outer_input_inject_lyapunov_update`)**: **PASS** — strictly `dim=-1` causal fp32 RMS (`r = ||delta_z||_rms / (||z||_rms + ||x_pre||_rms + 1e-6)`), zero small-grad killing (`min brake = 0.9999 > 0.99`), exact contraction bound (`100×` step -> `max ratio = 0.2536 <= r_max=0.5`), finite grads at zero/masked tokens + `bf16` extreme-step stress, non-noop toggle at `T=4` (`diff = 1.23e-2`).
- **Causality, Streaming Parity, Left-Pad Parity & O(1) State**: **PASS** across all 4 `attn_mode`s (including `horizon_split W=16/32, delta_head_ratio=0.75`), `T ∈ {1, 2, 4}`, `K ∈ {1, 2}`, `brake ∈ {True, False}` (`<= 1e-5` future-token leak; `<= 1e-4` par-vs-stream parity; left-pad diff `3.58e-7`; flat `O(1)` streaming state `57,856 B` identical across `N=40` vs `N=120`).
- **Legacy 3-Generation Checkpoint Compat (`v2.6.0` / `v2.6.1` / `v2.6.2`)**: **PASS** — `strict=True` reload verified via `evaluator.py:load_statebench_checkpoint` (`from_dict` cleanly defaults missing keys).
- **Exact `38M` (`d=256, H=4, d_emb=None, V=100,352`) Iso-Param Parity**: **PASS** across `L ∈ {8, 10, 12}` × `{pure_delta, horizon_split W=32 r=0.75}` (`<= 1%` total & non-embed spread vs `GDN± L=12`, identical `embed_params`).
- **Combined CPU Pytest (`test_v26_and_baselines.py` + `test_trainer_smoke.py`)**: **`51 passed in 181.12s`** (`0 failed`, `0 skipped`).
- **Protected Paths Isolation**: **PASS** (0 protected files modified).
