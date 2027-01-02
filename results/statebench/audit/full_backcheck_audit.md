# Full Adversarial Back-Check Audit Report (#136)

**Auditor:** `@verifier` (independent read-only adversarial audit)  
**Date:** 2026-12-31  
**Compute Used:** Strictly CPU (`CUDA_VISIBLE_DEVICES=-1`, **0 MB** local Windows GPU VRAM; read-only CPU checks on `anton`)  
**Scope:**
1. `experiments/statebench/train_statebench.py` (existing trainer + `@architect`'s `#144` `online_ema` self-distillation & `lr_gated_ema` port)
2. `experiments/statebench/evaluator.py` (all 5 Phase 3 v2 formats) + `anton:~/lrt/statebench/eval_statebench_run.py` + live RunPod telemetry
3. `experiments/statebench/data_pipeline.py` & Phase 2 / Phase 3 memmap dataset integrity
4. `experiments/statebench/statebench_dashboard.py` (all 12 Breakthrough Gates, Simple View, Technical View, `live_evals`, raw JSON parity)

---

## Executive Verdict

- **`@architect`'s `online_ema` Self-Distillation + `lr_gated_ema` Port (`#144`):** **PASS — CLEARED FOR LAUNCH** *(with mandatory P0-1 CLI guardrail: use `--max-seq-len 4096` on `phase2_formal`, NEVER `2048`!)*
- **`evaluator.py` Across All 5 Phase 3 v2 Formats (`integer-code-modular`, `spreadsheet-cells-modular`, `people-in-rooms`, `cube-painting`, `status-lights`):** **PASS** (`136/136` real rendered instances × real cl100k-style BPE: `0` parse failures, `0` distractor false positives, `0` internal newlines, `0` BPE fallbacks on both `"\n"` and `" "`, `100%` train==eval token parity).
- **Phase 3 `multiformat` Dataset & Running RunPod Checkpoint (`p3_v263_multiformat_dh128_L12_T4_s42`):** **PASS** (`max_seq_len=6144 > max_doc_len=5151`, **0.00% truncation**, `boundary_merges=0`, `overlaps={train_test: 0, val_test: 0, train_val: 0}`).
- **Launch Config & Dashboard Defects Found:** **3 P0**, **3 P1**, **3 P2** (all concrete `file:line` verified below; zero false positives).

---

## Severity-Ranked Defect Ledger

### P0 — Critical (Launch Guard & False-Breakthrough Prevention)

1. **[P0-1] `320M` Phase 2 Launch Draft (`#131`) `--max-seq-len 2048` Silently Drops 100% of Completions on 16.67% of `solvable` Docs (`data_pipeline.py:1244-1246`, `train_statebench.py:1370-1375`)**
   - **Evidence (audited directly on `anton` memmaps):**
     - `phase2_formal/memmap/train_all_4_tiers`: `max_doc_len = 3,629`; **`42,664` docs (`4.17%` overall, `16.67%` of `train_solvable`) exceed `2048` tokens**, and **100.0% of those lose ALL completion tokens** (`comp_mask.sum() == 0`) when truncated to `2048`!
     - Because `LengthBucketBatchSampler` groups the longest docs into the same batch, `completion_only` silently produces `ce_loss = 0.0, kd_loss = 0.0` (**zero-gradient steps**) and NEVER trains on long `n=256` `solvable` traces.
     - With `--max-seq-len 4096`: **`0` docs truncated (`0.00%`)** on `phase2_formal`.
     - *(Phase 3 verified clean: RunPod `p3_v263_multiformat_dh128` `last.pt` confirmed `--max-seq-len 6144` > `max_doc_len=5151` -> `0` truncations!)*
   - **Required Fix:**
     - **Immediate (`@infra`):** Launch `p2d_v263_pure_delta_320M_s42` with **`--max-seq-len 4096`** (NOT `2048`!).
     - **Code Guard (`@architect`):** In `train_statebench.py`, raise (or hard-warn) if `args.loss_mode == "completion_only"` and `args.max_seq_len < max(train_lengths)` so silent completion truncation is impossible.

2. **[P0-2] Dashboard Dynamic `flagship` Selection Falsely Passes Iso-FLOP Gate #11 & Invalidates Gates #1/#2/#4/#6b/#7a/#12 Once `320M` (or `dh=128`) Lands (`statebench_dashboard.py:898-913, 1002, 1327-1365, 2368, 2594`)**
   - **Evidence:** Lines `898-913` set `flagship = max(pure_delta_cands, key=ool_mc)` across ALL `v263_pure_delta` runs. Injecting a synthetic `p2d_v263_pure_delta_320M_s42` (`80%` OOL MC) caused:
     - **Gate 11 (Iso-FLOP Control)** to compare `320M T=4` (~6× more FLOPs!) against `120M T=1` `p2c_gdn_pm_isoflop_11k_s42` -> **falsely flipping Sub-check 11a to `PASS (+13.0 pts)`**!
     - **Gates 1, 2, 4, 6b, 7a, 12** to compare `320M` (or `dh=128`) against `54M dh=64` baselines (`p2c_gdn_pm_T1_s42`, `p2c_v263_pure_delta_nolyap_L12_T4_s42`, `p2c_transformer_rope_s42`).
     - Hardcoded `"1.3% of Ai2's 4.23B tokens"` strings (`lines 1002, 2368, 2594`) become factually false once `320M` (`7.6%`) is selected.
   - **Required Fix (`@infra` / dashboard owner):** Pin Gates `1, 2, 4, 6b, 7a, 11, 12` to matched `54M dh=64` `p2c_v263_pure_delta_L12_T4_s42` (or exact token-budget/FLOP twin!), use `best_overall` ONLY for external-baseline Gates `3` & `9`, and compute `% of 4.23B` dynamically from `flagship["tokens_seen"]`.

3. **[P0-3] Dashboard Gate #9 Compares Phase 3 Tier 1 (`r-trivial`) Against Claude Opus 5.5 Tier 4 (`periodic`) — Guaranteed False PASS (`statebench_dashboard.py:1215-1236`)**
   - **Evidence:** Line `1223`: `if not is_p3 and tier_name != "periodic": continue`. When `is_p3=True`, it iterates over `r-trivial` & `aperiodic` and compares them against `cl_16/cl_32/cl_64` loaded strictly from `frontier_proprietary_llms["periodic"]` (line `1207`). Injecting a synthetic Phase 3 `r-trivial` eval (`85%/82%/78%`) **immediately flipped Gate #9 to `PASS (mean 81.7% vs Claude 37.8%)`**!
   - **Required Fix:** Change line `1223` to `if tier_name != "periodic": continue` unconditionally.

---

### P1 — High (Correctness & Telemetry Integrity)

4. **[P1-1] Dashboard `primary_by_tier` Cherry-Picks Highest Test `mc_acc_pct` & Collapses Phase 3's 5 Formats Into 1 (`statebench_dashboard.py:798-816`)**
   - **Evidence:** Tie-breaker `(total, "best_val" in file, float(mc_acc_pct))` allows a `T=8`/`T=16` or `ema` eval at `n=768` to overwrite canonical `T=4` via test-score maximization, AND collapses all 5 Phase 3 formatters sharing `tier="periodic"` into whichever single formatter scored highest on test.
   - **Required Fix:** Key Phase 3 evals by `(formatter, tier)` (and report official `max_across_formats` explicitly), and select canonical `primary_by_tier` deterministically by checkpoint/training `T` without test-score peeking.

5. **[P1-2] Dashboard `_parse_log_tail` Regex Has 0% Match Rate on `anton` `eval_statebench_run.py` Logs (`statebench_dashboard.py:1403` vs `eval_statebench_run.py:337`)**
   - **Evidence:** `eval_statebench_run.py:337` outputs `[300/768] ok=300 oom=0 pos=0 elapsed=412.3s ...`, while `statebench_dashboard.py:1403` requires `\]\s+elapsed=` directly (`match=False` verified). *(Note: `.live.json` 16-row streaming IS now working cleanly on `anton` — verified on `eval_aperiodic_last_T4.json.live.json` and `eval_solvable_last_T4.json.live.json` — so this only breaks the log-tail fallback.)*
   - **Required Fix:** Insert `(?:\s+ok=\d+\s+oom=\d+\s+pos=\d+)?` into the regex at line `1403`.

6. **[P1-3] Dashboard Gate #6b Unmatched-`n`, Gate #10 Unmatched-Config Seeds, & Minor Simple View Label Inaccuracies (`statebench_dashboard.py:1075-1085, 1297-1318, 2274, 2363, 2425`)**
   - Gate #6b (`lines 1075-1085`) compares `flagship` vs `nolyap` at `T=8,16` without verifying matching `evaluated` row counts (unlike Gate #6a).
   - Gate #10 (`lines 1297-1318`) pairs any `v263_pure_delta` seed (`dh128`/`320M`) with any `gdn_pm` seed (`54M dh64`) without enforcing matched `p2c_` budget/geometry.
   - Simple View Card A (`line 2363`) labels Transformer `"31 crashes"` inside the Tier 4 card (actual `periodic` OOMs = `1`; `31` is the 4-tier total: `1 periodic + 25 solvable + 4 aperiodic + 1 r-trivial`). Card C (`line 2425`) should guard `gen_em_pct != null` before averaging. Live Eval row (`line 2274`) should label `(OOL)` next to `58.3%` / `78.4%` targets so users don't confuse running overall ID+OOL `mc_acc_pct` with OOL targets.

---

### P2 — Medium (Robustness & Hygiene)

7. **[P2-1] `--resume-from` Wipes Out 81.8% of Resumed EMA Shadow on Step 1 (`train_statebench.py:1138, 1185-1192`)**
   - **Evidence:** `ModelEMA.num_updates` is not saved in `save_checkpoint` or restored in `load_resume_checkpoint`. Verified in CPU test: resuming at `step=500` resets `num_updates=0` -> first post-resume step applies `d = 2/11 = 0.1818`, jumping `ema.shadow` by `4.0909` (81.8% wipeout!).
   - **Fix:** Save `"ema_num_updates": ema.num_updates` and restore `ema.num_updates = int(ckpt.get("ema_num_updates", ckpt.get("step", 0)))`.

8. **[P2-2] Unchunked Completion-Token Logits in Self-Distillation (`train_statebench.py:730, 816`)**
   - Safe on 80–96 GiB H100 (`~1.3–3.6 GiB` for `M = 3K–9K` completion tokens at `V = 100,352`), but tight on 24 GiB RTX 3090 for `m=16` Phase 3 batches. Chunking `s_h_valid` / `t_h_valid` by `ce_chunk_tokens` keeps KD peak VRAM `< 100 MB`.

9. **[P2-3] `eval_statebench_run.py:106` `strict=False` EMA Load & `statebench_dashboard.py:18` Windows CUDA Env**
   - `anton:~/lrt/statebench/eval_statebench_run.py:106` (and mirror to RunPod `rp_eval_run.py`): use `strict=True` when loading `ema_state_dict` so key mismatches cannot fail silently.
   - `statebench_dashboard.py:18`: `os.environ["CUDA_VISIBLE_DEVICES"] = ""` leaves `torch.cuda.is_available() == True` on Windows PyTorch (harmless because dashboard is pure stdlib, but `setdefault("CUDA_VISIBLE_DEVICES", "-1")` avoids clobbering `"-1"` when imported by test harnesses).

---

## Verified PASS Matrix (`audit_full_backcheck.py` + `pytest`, 0 MB Local GPU VRAM)

- **Area 1 (`train_statebench.py` + `#144` `online_ema` / `lr_gated_ema`)**:
  - Prefix label perturbation invariance (`completion_only` CE + KD): **PASS** (`0.0` loss & grad diff; `kd_loss = 0.01370 > 0`).
  - Pre-gathered top-k KD vs brute-force full-logits fp32 KL parity: **PASS** (`diff = 0.00e+00`).
  - Optimizer WD parameter routing across `HyperDeltaRTv26`, `VanillaGDN`, `StateBenchTransformer`: **PASS** (`0` norm/bias/`dt_bias` decay leaks; 3D conv weights decayed symmetrically across `HyperDelta` and `GDN`).
  - REAL 2-rank CPU `gloo` DDP `online_ema + lr_gated_ema + weighted_sample` across the `start_frac` (`KD off -> KD on`) graph transition: **PASS** for BOTH `gradient_checkpointing=False` AND `gradient_checkpointing=True` (`rank_diff = 0.00e+00`, `0` teacher grads).
  - `pytest experiments/statebench/tests/test_trainer_smoke.py -q`: **11/11 passed**.
- **Area 2 (`evaluator.py` + `anton:~/lrt/statebench/eval_statebench_run.py`)**:
  - `136/136` real rendered instances across ALL 5 Phase 3 v2 formatters × all valid families × `m ∈ {2,4,8,16}` × real BPE: **PASS** (`0` gold/distractor/pad parse failures, `0` internal newlines, `0` BPE fallbacks on both `joiner="\n"` & `joiner=" "`, `100%` train==eval token parity).
  - `eval_statebench_run.py` fp32 state carry (`enforce_fp32_state=True`), `OOM`/`EXCEEDS_MAX_POS` honesty, and live 16-row `.live.json` emission verified active on `anton`. *(Note: RunPod `/workspace/scripts/rp_eval_run.py` is not directly reachable over SSH from Windows; verified its live telemetry output in `anton:~/lrt/statebench/runpod_live.json` — `@infra` should mirror the `strict=True` EMA load check there.)*
- **Area 3 (`data_pipeline.py` & Phase 2 / Phase 3 Datasets on `anton`)**:
  - Both `phase2_formal` (`1,024,000` train / `4,096` val) and `phase3_multiformat` (`1,088,000` train / `8,704` val) confirmed `passed=True`, `overlaps={train_test: 0, val_test: 0, train_val: 0}`, `max_extra_assignments=256`, `boundary_merges=0`.
  - Phase 3 live RunPod run confirmed `--max-seq-len 6144` > `max_doc_len=5151` (`0.00%` truncation).
- **Area 4 (`statebench_dashboard.py`)**:
  - Raw `eval_*.json` numeric parity across all 16 local runs: **PASS** (`0` mismatches).
  - 3 P0/P1 gate & parser bugs caught and documented above before `320M` / Phase 3 evals land.
- **Protected Paths Isolation**: **PASS** (`0` protected files modified).

---

## Closure Addendum 1: Dashboard & Eval Fixes (`#153` / `#156`) — **`0 P0 / 0 P1` PASS**

Independently re-verified on CPU (`CUDA_VISIBLE_DEVICES=-1`, 0 MB local GPU VRAM) + read-only `anton` check:
- **P0-2 CLOSED**: Matched-control gates (#1, #2, #4, #6, #7a, #11, #12) strictly pinned to `p2c_v263_pure_delta_L12_T4_s42` (verified synthetic `320M` `80%` run keeps Gate #1 at `67.9% vs 58.3%` and Gate #11 at `FAIL +0.9 pts`, while updating Gate #3 to `80.0% PASS` with dynamic `7.6% of Ai2's 4.23B tokens`).
- **P0-3 CLOSED**: Gate #9, Hero Card 3, and Simple View Card C unconditionally enforce `tier == "periodic"` (verified synthetic Phase 3 `r-trivial` `85%/82%/78%` is blocked cleanly).
- **P1-1 CLOSED**: `_canonical_eval_rank` removes `mc_acc_pct` test-peeking and deterministically prefers trained `T`; all 5 Phase 3 formatters preserved separately in `evals_by_config`.
- **P1-2 CLOSED**: After catching an initial field-order bug in `#153`, verified `#156` fix end-to-end via `DashboardStateCache._collect_live_evals` (`log_tail: 300/768, 98.33% MC, 72.0% EM` on exact `anton` `eval_statebench_run.py` stdout format).
- **P1-3 CLOSED**: Gate #6b enforces matched `evaluated` count, Gate #10 enforces exact `^p2c_v263_pure_delta_l12_t4_s\d+$` vs `^p2c_gdn_pm_t1_s\d+$`, Simple View OOMs computed dynamically, Card C null-guards `gen_em_pct`, Live Eval targets labeled `(OOL)`.
- **P2-3 CLOSED**: `os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")` verified (`torch.cuda.is_available() == False` after import); `anton:~/lrt/statebench/eval_statebench_run.py:119` confirmed `model.load_state_dict(ema_sd, strict=True)`; live `anton:8766/health` confirmed `{"status":"ok"}`.

---

## Closure Addendum 2: `HyperDelta-RT v2.6.4` + Trainer/Kernel Fixes (`#158`) — **`0 P0 / 0 P1` PASS**

Independently back-checked on CPU (`CUDA_VISIBLE_DEVICES=-1`, strictly 0 MB local GPU VRAM) across `src/models/hyper_delta_v26.py`, `experiments/statebench/kernels/triton_h_deltascan_v26.py`, `experiments/statebench/baselines.py`, `experiments/statebench/train_statebench.py`, and `experiments/statebench/evaluator.py`:

- **Fix #1 (Convex Banach Contraction Law #7 — `hyper_delta_v26.py`) — PASS**:
  - Verified exact fixed-point zero-drift (`e = delta_z - z = 0` -> `z_next == z`), Lyapunov brake (`brake = 0.9999`), contraction ratio (`0.2553 <= 0.5`), bounded latent norm across depth (`||h_16|| / ||h_1|| = 0.999`, eliminating `O(T)` growth), `T=1..16` parallel==streaming parity, strict causality (future-token perturbation diff `0.00e+00`), and exact legacy `v2.6.0–v2.6.3` compatibility (`0.00e+00` diff; `banach_contraction=False` default in `from_dict`).
- **Fix #2 (Compact `<= 50M` `v2.6.4`: `use_dw_conv=False`, single-pass `res_std`, `spectral` init, `2+4+2` `C1a`/`C2b` parity) — PASS**:
  - Verified iso-parameter parity: `C1a` (`37,983,296`) vs `GDN± 38M` (`38,033,760`, spread `0.13%`), `C2b` (`48,965,696`) vs `GDN± 49M` (`49,029,696`, spread `0.13%`).
  - Verified `dw_conv=None`, single-pass `res_std` empirical std `0.00501` (exact match to `0.02 / sqrt(2 * 8) = 0.00500`), `spectral` Householder gate bias init, and clean checkpoint config save/reload via `HyperDeltaV26Config.from_dict` / `VanillaGDNConfig` in `evaluator.py:1265-1280` and `train_statebench.py:700-715`.
- **Fix #3 (Trainer Closures `P0-1`, `P2-1`, `P2-2`) — ALL CLOSED**:
  - **P0-1 CLOSED**: `check_completion_truncation_guard` tracks `raw_lengths` / `raw_max_doc_len` on both `JsonlDocumentDataset` and `MemmapDocumentDataset`; raises `ValueError` under `completion_only` when `max_seq_len < raw_max_doc_len` unless `--allow-completion-truncation` is explicitly set.
  - **P2-1 CLOSED**: `ema_num_updates` persisted and restored on `--resume-from` (`diff = 0.00e+00`, eliminating post-resume EMA warmup reset).
  - **P2-2 CLOSED**: Chunked KD in `_extract_teacher_topk_targets` and `_DDPTrainLossWrapper.forward` (with `checkpoint(..., use_reentrant=False)`) matches brute-force unchunked fp32 KL (`kd_diff = 7.45e-09`, `max_grad_diff = 5.96e-08`), AND **REAL 2-rank CPU `gloo` DDP** `v2.6.4 + chunked KD + Banach + weighted_sample` across `start_frac` (`KD off -> on`) **PASSED** for BOTH `gradient_checkpointing=False` and `gradient_checkpointing=True` (`rank_diff = 0.00e+00`, zero DDP ready-twice/unused-param errors).
- **Fix #4 (Unconditional `fp32` QK-norm + `triton_save_fp32` + Triton Kernel Dtype Audit) — PASS**:
  - Line-audited all 6 Triton kernels + `_run_single_macro_block` (`triton_h_deltascan_v26.py:2357-2361, 2405-2406, 2551`): ZERO CUDA Triton `tl.dot` dtype mismatch hazard (`_run_single_macro_block` promotes `q_w, k_w, v_w` uniformly to `io_dtype = torch.float32`, casts `out_blk` back to `v.dtype`, and disables bf16 inter-saves when `triton_save_fp32=True`).
  - Verified `bf16` train + backward + streaming eval finite on both `HyperDeltaRTv26` and `VanillaGDN`. *(Corroborated non-blocking P2 nit from `#162`: `triton_h_deltascan_v26.py:439` CPU ref fallback checks `qc.dtype == bfloat16`, keeping `fp32` on CPU fallback.)*
- **Regression Suite & Protected Paths**:
  - `pytest experiments/statebench/tests/test_v26_and_baselines.py experiments/statebench/tests/test_trainer_smoke.py -q`: **`57/57 passed`** (`192.32s`, CPU-only).
  - **Protected Paths Isolation**: **PASS** (`0` protected files modified; `git diff --stat -- paper` empty, only pre-existing `M src/models/hyper_delta_v23.py` from `12/29` and untracked `paper/__pycache__/lint_latex.cpython-312.pyc`).
- **Overall Campaign Defect Tally**: **ALL 9 defects from `#146` (`P0-1..P0-3`, `P1-1..P1-3`, `P2-1..P2-3`) CLOSED — `0 P0 / 0 P1` PASS. Cleared for `anton` sync & `v2.6.4` launch.**

---

## Closure Addendum 3: `K > 1` Pre-Gather World CE+KD VRAM Fix & P2 Kernel Nit (`#183`) — **`0 P0 / 0 P1` PASS**

Independently back-checked on CPU (`CUDA_VISIBLE_DEVICES=-1`, strictly 0 MB local GPU VRAM) across `src/models/hyper_delta_v26.py`, `experiments/statebench/train_statebench.py`, and `experiments/statebench/kernels/triton_h_deltascan_v26.py`:
- **Pre-Gather World CE & Chunked KD Parity**: Verified `compute_chunked_world_loss` / `_mix_worlds_flat` / `_extract_teacher_topk_targets` / `_DDPTrainLossWrapper` across `K=2` & `K=4`, factorized `d_emb=32`, `logit_softcap=15.0`, `z_loss_weight=1e-3`, left-padding, `mean_logits` & `entropy_free_energy`, and `deep_supervision` (`CE diff <= 1e-6`, `grad diff <= 1e-5`, zero prefix leakage).
- **REAL 2-Rank CPU `gloo` DDP (`K=2`, `d_emb=32`, `banach_contraction=True`, `online_ema` `teacher_K=2`, `weighted_sample`, `ce_chunk_tokens=4`)**: **PASS** across `KD off -> on` transition for `grad_ckpt=False`, `grad_ckpt=True`, AND asymmetric empty completion mask + left-padding on Rank 1 (`rank_diff = 0.00e+00`, zero unused-param or ready-twice errors).
- **P2 Kernel Nit (`triton_h_deltascan_v26.py:439`) CLOSED**: Verified CPU fallback `save_bf16=True` (with `bf16` `v`, `fp32` `q/k`) matches `fp32` (`max_gdiff = 4.84e-04`, finite) while pure `fp32` training (`v.dtype == float32`) preserves `eff_save_bf16 = False` (`0.00e+00` diff).
- **Pytest & Protected Paths**: `15/15` `test_trainer_smoke.py` passed (`28.46s`); `0` protected files modified.

---

## Closure Addendum 4: Google Colab `v1beta` LRO Launcher (`#192` / `#195`) — **`0 P0 / 0 P1` PASS**

Independently back-checked on CPU (`CUDA_VISIBLE_DEVICES=-1`, strictly 0 MB local GPU VRAM, `0` `POST /v1beta/runtimes` calls made) across `experiments/statebench/colab_h100_launcher.py`, `experiments/statebench/tests/test_colab_launcher.py`, and installed `colab-cli v0.8.1`:
- **Secrets & Quota Hygiene**: Verified `0` hardcoded GCP project IDs, project numbers, tokens, or emails (reads quota project strictly via `--quota-project` / `COLAB_QUOTA_PROJECT` / `GOOGLE_CLOUD_QUOTA_PROJECT`).
- **GPU Policy & Rate-Limit Safety**: Strictly rejects `L4`/`T4` up front before any HTTP call; single-shape `H100`/`G4` omit `SHAPE_HIGHMEM`; `<= 1 POST /v1beta/runtimes?requestId=<uuid4>` per tier with zero blind retry loops and clean `:wait` + bounded `GET` LRO fallback.
- **P1 Multi-Hour Proxy Token Refresh CLOSED (`#194` -> `#195`)**: Caught that `colab_cli/common.py:116-127` triggers legacy/unheaded `list_assignments()` once a runtime's ~1 hr proxy token nears expiry (`<= 5 min`), which would prune the session & lose results after a 1.5–3 hr `train_cmd`. Verified `@infra`'s fix: `ColabV1BetaClient.get_runtime()` (with `list_runtimes()` fallback & `X-Goog-User-Project`) + `_refresh_v1beta_session()` re-registering fresh `connectionInfo` in `StateStore` before every `ssh` stage and before `download`.
- **P2 `--t-sample-probs` Guard CLOSED (`#194` -> `#195`)**: Emitted only when `thinking_steps == 4` (`:372`).
- **Teardown & Tests**: Verified `SessionState`/`StateStore` schema match, `AuthorizedSession` OAuth2 auto-refresh on `finally: DELETE /v1beta/{runtime.name}` + orphan runtime sweep (protecting `pre_existing_runtimes`) + `colab usage == 0.00/hr` verification; `8/8` `test_colab_launcher.py` passed (`4.61s`); `0` protected paths modified.

---

## Closure Addendum 5: `HyperDelta-RT v2.6.5` (`--prelude-dw-conv`, `#228`) — **`0 P0 / 0 P1` PASS**

Independently back-checked on CPU (`CUDA_VISIBLE_DEVICES=-1`, strictly 0 MB local GPU VRAM) across `src/models/hyper_delta_v26.py`, `experiments/statebench/baselines.py`, `experiments/statebench/train_statebench.py`, `experiments/statebench/evaluator.py`, and `experiments/statebench/colab_h100_launcher.py`:
- **`#226` Context Fix & Strict Causality Proof**: Verified `pre0.delta_gate_proj` input sensitivity to `t-1` flips from `0.0e+00` (`v2.6.4`) to `1.276e-01` (`v2.6.5`), with `0.0e+00` future-token leakage in both `pre0` gate input and final logits.
- **Exact Topology, `res_std` Init & Iso-Param Parity**: Verified ONLY `prelude_blocks[0]` allocates `dw_conv`/`conv_norm` (zero bias, weight std `0.00492` vs `res_std = 0.00500`), while `pre1`/`core`/`coda` remain `None`, legacy `use_dw_conv=True` preserves `0.01974` (`~0.02`), `n_prelude_layers=0` runs cleanly, and `49M = 48,968,256` (`0.06%`) / `38M = 38,019,424` (`0.05%`).
- **Streaming Prefill, State Fork & Evaluator Round-Trip**: Verified heterogeneous `conv_state` (`pre0 != None`, `pre1/core == None`, `delta_state` strictly `float32`), true deep-copy isolation on `state.clone()`, 1-token autoregressive decode parity (`max_diff = 3.58e-07`), and `evaluator.load_statebench_checkpoint` exact `0.00e+00` reload.
- **REAL 2-Rank CPU `gloo` DDP**: Verified `v2.6.5 + Banach + online_ema KD + weighted_sample + grad_ckpt=True` (`rank_diff = 0.00e+00`, finite non-zero grad on `pre0.dw_conv.conv.weight`).
- **Tests, Secrets & Isolation**: `24/24` (`test_colab_launcher.py` + `test_trainer_smoke.py`) + `3/3` `v264/v265` core tests passed; `colab_h100_launcher.py` secret scan PASS; `0` protected files modified.
- **`#245` / `#246` `inject_proj` `res_std` Safeguard PASS (`hyper_delta_v26.py:1778-1782`)**: Verified wide+deep `d=512, 2+8+2` hits `s_1(0) = 0.1825 < 0.25`, `std = 0.00408` (exact match to `res_std = 0.00408`), live step-0 CE grad `g_inj = 1.6021 > 0.1`, legacy `v2.6.4` (`prelude_dw_conv=False`) unchanged (`std = 0.02001`), `3/3` `v264/v265` pytest passed (`19.36s`), `0` protected paths touched.

---

## Closure Addendum 6: `HyperDelta-RT v2.7` Rank-`k` Multi-Householder (`--n-householder 2`, `#288` / `#289`) — **`0 P0 / 0 P1` PASS**

Independently back-checked on CPU (`CUDA_VISIBLE_DEVICES=-1`, strictly 0 MB local GPU VRAM) across `src/models/hyper_delta_v26.py`, `experiments/statebench/baselines.py`, `experiments/statebench/train_statebench.py`, `experiments/statebench/evaluator.py`, `experiments/statebench/colab_h100_launcher.py`, and `anton:~/lrt/statebench/eval_statebench_run.py`:
- **Exact Cartan–Dieudonné Algebra (`k=2` & `k=3`, left+right padding)**: Verified `HyperDeltaBlockV26._forward_branch_b` interleaving matches the explicit sequential Rank-`k` matrix recurrence on both `S_final` and `o_b` (`<= 1e-5`), with `0` extra Triton kernel code and `0.00e+00` future-token leakage.
- **Shape, Conv-State, Streaming & `n_core_layers=0` Parity**: Verified `N in {1, 3, 17, 63, 65}` × `k in {2, 3}` × `chunk_size=64` × `delta_qkv_conv_kernel=4` (`delta_conv_state.shape == (B, (1+2*k)*d, 3)`), `parallel == chunked streaming == 1-token step` (`4.77e-07`, including left+right padding and `valid_t=False`), `state.clone()` isolation, `n_core_layers=0` (`0` unused recurrence params, `supports_variable_steps=False`, `num_steps=4` bit-identical `0.00e+00` across `forward()` and `StateBenchModelAdapter` / `_assert_fp32_stream_state`), and `evaluator.load_statebench_checkpoint` exact `0.00e+00` reload.
- **O(1) State Memory Accounting (`38M L=12`)**: Verified `delta_state = 768 KB` (**`0` extra recurrent state bytes** vs `k=1`!), total streaming state `950.0 KB` vs `k=1` `878.0 KB` (`+72 KB` strictly from the `(1+2*k)*d × 3` short-conv ring buffer).
- **Hybrid, Macro-Ckpt, `bf16`, Muon & REAL 2-Rank DDP**: Verified `delta_veto` (`d_delta=48 != d_model=64`) + `checkpoint_macro_tokens=16` + `bf16` train/bwd/streaming + `muon_adamw` `split_map = (0, (48,)*5)`; REAL 2-rank CPU `gloo` DDP (`k=2`, left-pad, `grad_ckpt=True`, `online_ema` KD) **PASS** on both `n_core=0` (`4+0+0`) and `n_core=2` (`2+2+0, T=2, weighted_sample`) (`rank_diff = 0.00e+00`, finite non-zero grads on `log_a, b_0, b_1`).
- **Legacy Compat, Pytest & Isolation**: Legacy `v2.6.5` `from_dict` (without `n_householder`) defaults cleanly to `1` (`0.00e+00` diff); **`70/70` full pytest suite passed (`236.94s`)**; `colab_h100_launcher.py` secret scan PASS; `0` protected files touched. *(Corroborates `#294` non-blocking P3 note that `stream_chunk_tokens` is unscaled by `k_hh`, exact mathematically, just half the token stride per macro-block during eval.)* **Cleared for `anton` sync, CUDA Triton sanity check & GPU 1 `v2.7` launch.**

---

## Closure Addendum 7: `analyze_and_plot.py` & `reproduce_statebench_sota.py` (`#303`) — **`0 P0 / 0 P1` PASS**

Independently back-checked on CPU (`CUDA_VISIBLE_DEVICES=-1`, strictly 0 MB local GPU VRAM) across `experiments/statebench/analyze_and_plot.py`, `scripts/reproduce_statebench_sota.py`, and `experiments/statebench/tests/test_analysis_and_repro.py`:
- **Report Partitioning & Exact Real-Runs Numeric Parity**: Ran `run_analysis_and_plots()` against `results/statebench/runs/` into scratch dir (`results/statebench/figures/` untouched): verified `fig2_reports_discovered = 2`, `ema_reports_isolated = 9`, `fig2_paired_bootstrap = 18` (`overall_fig2` + 8 OOL buckets × 2 metrics), zero `n_seeds` inflation across canonical single-seed groups, exact `fig2_full_ool` parity (`colab_p2h`: `75.93 / 44.53` macro, `72.05 / 40.19` wtd; `p2h_gdn_pm`: `80.47 / 45.46` macro, `77.26 / 40.71` wtd), all 3 figures rendered cleanly, and `0` local path or secret leaks in `analysis_summary.json`.
- **Tests, CPU-Smoke & Isolation**: `7/7` `test_analysis_and_repro.py` passed (`12.43s`); `scripts/reproduce_statebench_sota.py --mode cpu-smoke` passed **ALL 6/6 gates** (`25.86s`, incl. `v2.7 k=2` iso-param `0.013%`, Rank-2 `SO(d)` rotation, `0` extra `delta_state` bytes, and 2-step train+reload+eval); `0` protected files touched.


## Closure Addendum 8 — `HyperDelta-RT v2.7.1` Sparse Residual `b_1` & Selective `householder_layers` (`#327` / `#328`)
- **Verdict**: **PASS (`0 P0 / 0 P1`, 1 P2 non-blocking nit)** — verified locally under `CUDA_VISIBLE_DEVICES="-1"` (`0 MB` local Python GPU VRAM).
- **Exact `38.03M` `p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42` Build**: `total = 38,031,992` (`0.0842%` vs `38.0M`, `0.0052%` vs `38.03M`), `embed = 25,690,112`, `non_embed = 12,341,880`, `d_ff = 816` (`+88` FFN width reclaimed vs dense `k=2`'s `728`), `k_per_layer = [1,1,1,1,2,2,2,2,2,2,1,1]`, `pre0.dw_conv` ONLY on `L0` at `res_std` (`L1..L11 = None`), `0` recurrence params (`n_core_layers=0`, `supports_variable_steps=False`).
- **Exact Gate Biases & Step-0 Liveness**: `L0..L3, L10..L11` `delta_gate_proj.bias` shape `(8,)` (`a_bias`, `b_0 = long_overwrite`); `L4..L9` shape `(12,)` (`b_1 = -2.5` -> `beta_1(0) = 0.151716` vs `beta_0_mean = 1.0273`, ratio `0.150x`). Step-0 grads finite & strictly non-zero on EVERY parameter in both `fp32` (`loss=4.88137`) and `bf16` (`loss=4.88133`), incl. `|g_b1|=2.61e-5`, `|g_k1|=2.13e-3`, `|g_v1|=1.68e-3`. `N=256` `||S||_F` flat across `L0..L11` (`1.026..1.318`). `O(1)` `delta_state = 786,432 B` (`768.0 KiB` == exact `k=1`).
- **Parity, Causality, Optimizer, Reload & Real 2-Rank DDP**:
  - `parallel == chunked_stream(chunk=7) == 1-tok` (`<= 1e-4` fp32 across `N in {1,3,17,33}`) & `causal_leak = 0.00e+00` verified across `12+0+0 L4..9`, `1+2+1 core-only`, `1+2+1 pre+coda`, and `4+0+0 k=3 L1` (both `j=1,2` get `-2.5`).
  - `muon_adamw` `split_map` verified exact per-layer (`(0,(d_delta,)*3)` on `k=1` vs `(0,(d_delta,)*(1+2k))` on `k=2,3`) + live step on `pure_delta` (`k=2,3`) and `delta_veto` (`d_delta=32`).
  - JSON `to_dict() -> from_dict()` round-trip (`list -> tuple`), legacy `v2.6.5` dict defaults `(1, None, None)`, legacy `v2.7` `0.00e+00` exact parity, out-of-range `ValueError` validation, negative float `--b1-bias-init -2.5` CLI & Colab parsing, `evaluator.load_statebench_checkpoint(strict=True)` + `StateBenchModelAdapter` (`0.00e+00` + fp32 state invariant), and real 2-rank CPU `gloo` DDP (`n_core=0` and `n_core=2`, `find_unused_parameters=False`, `rank_diff = 0.00e+00`).
- **Pytest & Isolation**: **`72/72` passed (`260.25s`)** across `test_v26_and_baselines.py`, `test_trainer_smoke.py`, and `test_colab_launcher.py`; `0` protected paths modified (`hyper_delta_v23.py` unchanged since `12/29 18:33`, `git diff --stat` empty on all protected paths).
- **Non-blocking P2 nit**: `experiments/statebench/colab_h100_launcher.py:389-393,421-425` interpolates `{str(householder_layers).strip()}` unquoted in `train_cmd`; no-space `"4,5,6,7,8,9"` works cleanly, whereas whitespace inside `"4, 5, 6"` would split in bash (easy future cleanup: strip inner spaces or quote).
