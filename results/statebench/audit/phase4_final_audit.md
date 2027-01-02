# Phase 4 Final Independent Adversarial Audit — `HyperDelta-RT` Ai2 StateBench SOTA Campaign

**Auditor:** `@verifier` (independent read-only adversarial audit)  
**Date:** `2027-01-02`  
**Audit Execution Mode:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"`, `0 MB` local RTX 4080 ML VRAM)  
**Final Verdict:** **`0 HARD VIOLATIONS — APPROVED FOR USER HANDOFF` (`0 P0 / 0 P1` remaining after `#365 -> #366–#368` closure)**

---

## 1. Executive Audit Summary

Every Phase 4 deliverable across code, tests, reproducibility CLI, 300-DPI figures, live dashboard, HuggingFace staging bundle, technical report, and author outreach draft was independently audited from primary raw `*_per_example.jsonl` files, raw checkpoints/configs, git state, and live billing/hardware queries.

During the first Phase 4 pass (`#365`), `@verifier` caught and blocked **`1 P0 + 5 P1` documentation/dashboard defects** (an erroneous `solvable 64K` EM entry in `HF_MODEL_CARD_STAGED.md`, invalid `--steps`/`--curriculum` CLI flags, stale `1.331x`/`1.035x` FLOPs strings vs exact `1.023x`/`1.037x`, `n=2,706` `fp > 0` All-Filler vs `n=1,812` strict `med/hard` OOD-Filler labeling, a non-monotonic `T=1->16` phrasing + 5-format regime conflation, and a single-best-format Gate 9 dashboard headline). All `6/6` defects were patched by `@architect` (`#366`), `@diagnostician` (`#367`), and `@infra` (`#368`), and **independently re-verified byte-for-byte closed (`0 P0 / 0 P1`)**.

---

## 2. Independent Raw-JSONL Ground-Truth Recomputation (`0.00` Discrepancy)

All numbers below were recomputed directly from raw `results/statebench/runs/*/*_per_example.jsonl` files without trusting any intermediate summary JSON:

### 2.1 Full-Population `1,152`-Row Ai2 Figure-2 OOL (`15` Runs = `17,280` Rows, `0` OOM, `100%` ID Parity, `100%` Constant `O(1)` `state_bytes`)

Every single run passed `len == 1,152`, `status == "ok"`, `filler_proportion in {0.0, 0.25}`, `filler_distraction in {None, "easy"}`, exact bucket counts `[128, 128, 128, 128, 128, 128, 128, 256]`, identical `example_id` set across all 15 runs, and invariant `state_bytes` across `1K` to `512K` token contexts:

| Run (Raw `per_example.jsonl`) | Macro MC | Macro EM | Macro VA | Wtd MC | Wtd EM | Wtd VA |
|---|---:|---:|---:|---:|---:|---:|
| `p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42` | `86.52%` | `56.64%` | `69.00%` | `82.38%` | `50.87%` | `62.88%` |
| `p2i_v271_38M_sparse_k2_L4to9_15k_275M_s137` | `82.57%` | `50.49%` | `63.47%` | `78.30%` | `45.05%` | `57.80%` |
| `colab_p2i_v271_38M_sparse_k2_L4to9_15k_275M_s2026` | `80.08%` | `46.97%` | `55.72%` | `75.95%` | `41.75%` | `49.94%` |
| `p2h_gdn_pm_38M_15k_275M_s42` | `80.47%` | `45.46%` | `59.06%` | `77.26%` | `40.71%` | `53.93%` |
| `p2h_gdn_pm_38M_15k_275M_s137` | `79.83%` | `46.68%` | `60.74%` | `76.04%` | `41.84%` | `55.40%` |
| `p2h_gdn_pm_38M_15k_275M_s2026` | `83.06%` | `53.42%` | `64.44%` | `78.82%` | `47.57%` | `57.98%` |
| `p2i_v271_38M_k1_predw_15k_275M_s42` (1-var ctrl) | `78.91%` | `51.66%` | `61.07%` | `72.92%` | `45.92%` | `54.31%` |
| `colab_p2i_gdn_pm_L16_predw_15k_275M_s42` (Gate #11) | `77.59%` | `44.09%` | `56.79%` | `74.39%` | `39.50%` | `51.81%` |
| `p2i_v27_38M_k2_1200_15k_275M_s42` (dense `k=2`) | `75.44%` | `39.75%` | `51.22%` | `72.57%` | `35.42%` | `46.21%` |
| `p2i_v27_38M_k2_1200_15k_275M_s137` (dense `k=2`) | `68.46%` | `26.32%` | `37.59%` | `66.15%` | `23.61%` | `34.04%` |
| `colab_p2i_v27_49M_k2_d512_e128_1200_15k_275M_s42` | `69.82%` | `38.18%` | `49.72%` | `66.23%` | `34.03%` | `44.58%` |
| `colab_p2h_v265_38M_1101_lr6e4_325M_s42` (`T=4`) | `75.93%` | `44.53%` | `55.89%` | `72.05%` | `40.19%` | `51.04%` |
| `colab_p3_v265_38M_1101_5fmt_s42` (`EMA`, `T=4`) | `80.86%` | `47.46%` | `60.46%` | `77.34%` | `42.45%` | `54.79%` |
| `colab_p3_v271_38M_sparse_k2_L4to9_5fmt_s42` (`EMA`) | `71.29%` | `41.89%` | `52.33%` | `67.62%` | `37.24%` | `46.74%` |
| `colab_p3_v271_38M_sparse_k2_L4to9_5fmt_s42` (`RAW`) | `69.58%` | `38.18%` | `49.35%` | `65.71%` | `33.94%` | `44.08%` |

### 2.2 Independent `B = 10,000` Paired Stratified Bootstrap & 4-Tier Krohn–Rhodes (`9,216` Paired Rows)

- **`S = 3` Fig-2 (`n = 3,456` paired rows):**
  - Macro MC: **`83.06 ± 3.25%`** vs **`81.12 ± 1.71%`** (`Δ = +1.94% [+0.81, +3.03]`, `p = 0.0014` under independent RNG seed vs `0.0008` in saved JSON; strictly `< 0.002`).
  - Macro EM: **`51.37 ± 4.89%`** vs **`48.52 ± 4.29%`** (`Δ = +2.85% [+1.87, +3.84]`, `p < 1e-4`, `0/10,000` flips).
  - Macro VA: **`62.73 ± 6.67%`** vs **`61.41 ± 2.75%`** (`Δ = +1.32% [+0.59, +2.07]`, `p = 0.0006`).
- **Causal & Gate #11 Controls (`s42`, `n = 1,152` paired rows):**
  - `1-Var v2.7.1 vs k=1+preDW`: **`+7.62% [+5.81, +9.42]` MC / `+4.98% [+3.52, +6.49]` EM (`p < 1e-4`, `0/10,000` flips)**.
  - `Gate #11 v2.7.1 vs L=16 GDN(±)+preDW`: **`+8.94% [+6.93, +10.94]` MC / `+12.55% [+10.69, +14.40]` EM (`p < 1e-4`, `0/10,000` flips)**.
- **4-Tier Grand Mean (`n = 9,216` paired rows, `100%` ID parity, `0` OOM):**
  - All (`9,216`): **`92.02 vs 90.38%` (`+1.65%`, `p < 1e-4`)** MC | **`66.87 vs 65.57%` (`+1.30%`, `p < 1e-4`)** EM.
  - OOL (`5,376`): **`89.68 vs 87.50%` (`+2.18%`, `p < 1e-4`)** MC | **`61.59 vs 58.09%` (`+3.50%`, `p < 1e-4`)** EM.
  - `>=1K` (`3,840`): **`87.73 vs 85.10%` (`+2.63%`, `p < 1e-4`)** MC | **`56.33 vs 51.30%` (`+5.03%`, `p < 1e-4`)** EM.
  - All-Filler OOL (`fp > 0`, `2,706`): **`83.92 vs 80.56%` (`+3.36%`, `p < 1e-4`)** MC | **`43.87 vs 41.69%` (`+2.18%`, `p < 1e-4`)** EM.
  - Strict OOD-Filler (`med/hard`, `1,812`): **`78.64 vs 73.95%` (`+4.69% [+2.87, +6.46]`, `p < 1e-4`)** MC | `26.55 vs 25.61%` (`+0.94%`, `p = 0.254` ns) EM (`solvable (480): 69.58/12.29 vs 59.38/5.62`; `periodic (447): 50.78/5.15 vs 44.30/2.24`).
- **Phase 3 5-Format NL (`0` OOM across all `RAW`/`EMA` files up to `1M` tok):**
  - `colab_p3_v265_38M_1101_5fmt_s42` 5-format unweighted mean GenEM (`RAW_full`): `16K = 70.79%`, `32K = 32.31%`, `64K = 11.87%`, `128K = 2.17%`, `256K = 1.40%`; `max_across_formats` MC: `100.0 / 100.0 / 87.5 / 57.14 / 42.86%` (`51.7%` EMA).
  - `colab_p3_v271_38M_sparse_k2_L4to9_5fmt_s42` 5-format unweighted mean GenEM (`EMA`): `16K = 55.53%`, `32K = 16.02%`, `64K = 3.12%`, `128K = 0.57%`, `256K = 0.00%`.
- **Cross-File Consistency:** `0.00` discrepancy verified across `STATEBENCH_FINAL_REPORT.md`, `AI2_AUTHOR_OUTREACH_DRAFT.md`, `HF_MODEL_CARD_STAGED.md`, `analysis_summary.json` (byte-identical to `figures/analysis_summary.json`), and live `anton:8766` `statebench_dashboard.py`.

---

## 3. Defects Caught (`#365`) & Independently Verified Closed (`#366–#368`)

| ID | Severity | Location | Defect Found | Re-Verification Status |
|---|---|---|---|---|
| `P4-1` | **P0** | `results/statebench/HF_MODEL_CARD_STAGED.md:77` & `anton` staged `README.md` | Listed `solvable 64K (96)` EM as `31.25 / 25.00 (+6.25)` instead of raw ground truth `0.00 / 1.04 (-1.04, p=0.7146)` | **CLOSED & VERIFIED** (`SHA256` matched byte-for-byte `4209e740b117...`, `8/8 OK`) |
| `P4-2` | **P1** | `results/statebench/HF_MODEL_CARD_STAGED.md:198-206` & staged `README.md` | Nonexistent `--steps 15000 --curriculum 4stage` crashed `train_statebench.py` (`exit=2`) | **CLOSED & VERIFIED** (passed `train_statebench.build_arg_parser()` directly) |
| `P4-3` | **P1** | `HF_MODEL_CARD_STAGED.md` & `statebench_dashboard.py` Gate 11 | Stale `L=16 1.331x/1.33x FLOPs` & `v2.7.1 1.035x` contradicted §2.2 exact `1.023x`/`1.037x` | **CLOSED & VERIFIED** (`0` stale strings across docs & live `/api/state`, `+8.94` synced) |
| `P4-4` | **P1** | `HF_MODEL_CARD_STAGED.md:71` & `STATEBENCH_FINAL_REPORT.md` Table 4.1B | `fp > 0` (`n=2,706`, incl. `easy` ID filler) labeled as `OOD-Filler OOL` | **CLOSED & VERIFIED** (relabeled `All-Filler OOL (fp > 0)` + exact `Strict OOD-Filler (med/hard, 1,812)` added) |
| `P4-5` | **P1** | `STATEBENCH_FINAL_REPORT.md:231` & `AI2_AUTHOR_OUTREACH_DRAFT.md:18` | Called `57.81 -> 59.38 -> 58.59 -> 60.16 -> 60.94%` "monotonic" (`T=4 < T=2`) & conflated 5-format NL with single-format `T=1->16` | **CLOSED & VERIFIED** (exact "net-positive `T=1->16`" + regimes cleanly separated) |
| `P4-6` | **P1** | `experiments/statebench/statebench_dashboard.py` Gate 9 | `xy_badge` headlined single-best format `spreadsheet` (`62.5%`) vs Claude `37.8%` | **CLOSED & VERIFIED** (live `/api/state` Gate 9 now headlines zero-spin `47.7% ICM / 38.3% 5-Fmt vs Claude 37.8%`) |

---

## 4. Automated Test Suites, Reproducibility CLI, Figures & Staging Verification

- **Full StateBench Pytest Suite (`CUDA_VISIBLE_DEVICES="-1"`):** **`103/103 PASSED`** (`259.85s`).
- **`scripts/reproduce_statebench_sota.py --mode cpu-smoke`:** **ALL `6/6` GATES PASSED** (`25.91s`, `v2.7.1` iso-param `0.0046%`, Cartan–Dieudonné `SO(d)` `||R^4-I||=8.9e-16`, `0` extra `delta_state` bytes, `max_diff=0.00e+00`, 2-step train+reload+eval round-trip).
- **`scripts/reproduce_statebench_sota.py --mode eval-saved`:** **PASSED** (`120` canonical runs, `15` Fig-2, `19` NL, `10` EMA, all 3 300-DPI PNGs regenerated cleanly).
- **Documented CLI Validation:** Both `STATEBENCH_FINAL_REPORT.md` §10 and `HF_MODEL_CARD_STAGED.md` training commands parsed cleanly via `experiments.statebench.train_statebench.build_arg_parser()`.
- **High-Resolution Visual Inspection of All 3 Publication Figures (`300 DPI`):**
  - `fig1_statebench_tier1_4_ool_scaling.png`: Clean layout, exact `S=3` callout (`83.06±3.25%` vs `81.12±1.71%` `p=0.0008`), exact `1.037x` / `L=16 (+33% State, 1.023x)` labels, flat `O(1)` VRAM curve (`0.66 GiB`). *(Non-blocking P2 nit: bottom-right title notes `101.6K tok/s @ 256K, cs=2048` while plotting the `cs=1024` `96.6K tok/s` series matching bottom-left `0.66 GiB`.)*
  - `fig2_mechanistic_ablations_abc.png`: Crisp Panels A (`2x2` factorial `+7.62% MC / +4.98% EM p<1e-4`), B (`T=1..16` + Law #7), and C (`7` curated Stale-Copy bars, zero overlap).
  - `fig3_v271_mechanistic_and_nl_5format.png`: Crisp Panels A1/A2 (`5.7x–13.0x` `b_1` selectivity, `-5.26x` `L3` writes, `-2.52x` `||S_L3||_F`) and Panel B (Phase 3 5-Format NL + `v2.7.1` ICM vs Ai2 Fig-5 Frontier LLMs with explicit zero-spin regime disclaimer box).
- **Live Dashboard (`anton:8766`):** `/health` -> `{"status":"ok"}`, `/api/state` -> `HTTP 200`, `11/12` Breakthrough Gates `PASS` (Gate 6 honestly `IN PROGRESS`), all 3 new 300-DPI PNGs live in `figures`, `0` secret/path/IP leaks, `0` stale `1.035x`/`1.331x` strings.
- **HuggingFace Staging Bundle (`anton:~/lrt/statebench/hf_release_staging/`, STAGED ONLY — NOT UPLOADED):** `sha256sum -c SHA256SUMS.txt` **`8/8 OK`**, `README.md` byte-identical to local `results/statebench/HF_MODEL_CARD_STAGED.md` (`SHA256 = 4209e740b11737c4cd2b10cd5850e60a1ddd1112d00049d7760d30449b8ce832`), both `configs/*.json` redacted clean (`0` paths/secrets/IPs).

---

## 5. Security, Isolation & Compute Hygiene Verification

| Guardrail | Verification Method | Result |
|---|---|---|
| **Zero Secret / PII / Path / IP Leaks** | Regex scan across all `44` Python, Markdown, and JSON deliverables (`C:\Users`, `/home/lucas`, `gen-lang-client-*`, personal emails, LAN IPs, `hf_`, `rpa_`, `AIza`, `sk-`) | **PASS** (`0` real leaks; only literal docstring example `` `C:\Users\...` `` in `analyze_and_plot.py:1512`) |
| **Zero Un-Ignored Binary Weights (`.pt`)** | Recursive scan + `git check-ignore -v` | **PASS** (`6` local `.pt` files strictly ignored by `.gitignore:22:results/**/*.pt`; `0` tracked) |
| **Zero Protected Paths Modified** | `git status --short`, `git diff --stat`, mtime check | **PASS** (`0` diffs on `hyper_delta_v25.py`, `results/babylm_2026_v2/`, `results/reasoning_benchmarks/`, `results/hyperdelta_125m/`, `paper/`; pre-existing `hyper_delta_v23.py` untouched since `2026-12-29 18:33:35`) |
| **Zero External Pushes / Uploads** | `git log -n 2`, `git status -sb`, HF bundle strictly local/staged | **PASS** (`HEAD = 85b85a5`, `0` commits pushed to GitHub `main`, `0` uploads to HuggingFace, outreach email strictly local) |
| **Google Colab Billing** | Live `.venv\Scripts\colab.exe usage` | **PASS** (`Usage rate: 0.00/hr`, `Active assignments: 0`, balance `3,474.46 CU`) |
| **RunPod Billing** | Live `runpodctl get pod` | **PASS** (`0` running pods, all `EXITED`, `$0.00/hr`) |
| **`anton` GPU & Service Hygiene** | Live `ssh anton` `nvidia-smi` + `systemctl --user status anton-muse-glimmer.service` | **PASS** (`GPU 0: 0%, 111 MiB`; `GPU 1: 0%, 15 MiB`; `anton-muse-glimmer.service` untouched since `2026-12-29 15:07:36 EST`) |
| **Local Windows RTX 4080 Hygiene** | `CUDA_VISIBLE_DEVICES="-1"` enforced on all audit runs | **PASS** (`0 MB` local repo ML VRAM) |

---

## 6. Final Sign-Off

**VERDICT: `0 HARD VIOLATIONS — APPROVED FOR USER HANDOFF` (`0 P0 / 0 P1`).**
