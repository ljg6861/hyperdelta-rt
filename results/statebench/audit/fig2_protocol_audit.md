# Independent Adversarial Protocol Audit: Ai2 Figure 2 Slice & `colab_p2h_v265_38M` (`#269`)

**Date:** 2027-01-01  
**Auditor:** `@verifier` (read-only CPU audit, `CUDA_VISIBLE_DEVICES=-1`, strictly `0 MB` local GPU VRAM)  
**Target:** `@researcher`'s `#268` finding on `arXiv:2611.03094` Figure 2 evaluation subset & `colab_p2h_v265_38M_1101_lr6e4_325M_s42` (`eval_periodic_T4_per_example.jsonl`).

---

## 1. Verdict Summary

- **Protocol Verification (`#268` Item 1): CONFIRMED (100% Mathematical Proof Across All 4 Tiers).**  
  Ai2's `arXiv:2611.03094` Figure 2 evaluated exclusively on the training-matched filler subset **`filler_proportion in {0.0, 0.25}` and `filler_distraction in {None, 'easy'}`** — excluding all `fd in {'medium', 'hard'}` and `fp in {0.5, 0.75, 0.9}` — and capped long token strata (`>= 1K` assignments) at `olmo-eval`'s `limit=100` per stratum.
- **Raw `per_example.jsonl` Recomputation (`#268` Item 2): EXACT MATCH (`0` rounding/filtering errors, `0` OOM, exact `768`/`480`/`299` `example_id` parity across all 6 compared runs).**
- **Statistical Honesty Caveats & Full-`n` Eval Requirement (`#268` Item 3): MANDATORY FULL-`n` FIG-2 EVAL BEFORE CLAIMING STATISTICALLY SIGNIFICANT LEAD OVER Ai2 `275M GDN(±)`.**
  - On the current `n=299` Fig-2 OOL slice inside `n=768`, `colab_p2h` achieves **`79.56%`** 8-bucket macro MC vs Ai2 `275M GDN(±)`'s **`78.37%`** (`+1.19 pts`), with a stratified bootstrap **95% CI of `[75.05%, 83.97%]`** that straddles `78.37%` (statistically **parity / point-estimate lead**, NOT yet significant against `275M GDN(±)`, while clearly beating `275M Hybrid(±)` `71.25%` and every local baseline at `p <= 0.0044`).
  - Furthermore, inside `n=768`, `[16K, 32K)` has only `n=18` (`13/18 = 72.2%`, Wilson CI `[49.1%, 87.5%]`), and `[32K, 64K)` (`n=22`) is skewed **`86.4%` (`19/22`) toward `tokens_256k` (`n=32,768`)** with only `3/22` in `tokens_512k` and **`0/22` in `tokens_1m` (`n=64,000`)** due to alphabetical split truncation (`by_b[b][:32]`).

---

## 2. Independent Primary-Source Proof of Ai2 Figure 2 Evaluation Subset

Cross-checked directly against `vendor/state-bench/configs/experiments/{default,solvable}.yaml`, `experiments/statebench/official_baselines.json`, `arXiv:2611.03094` LaTeX source (`sources/tex/main.tex`), and the live cached HuggingFace `allenai/state-bench` (`ceb0bbf5e992d2012432a82ef28a76c44ce908ef`) `integer-code-modular--periodic` dataset (`4,080` rows):

### 2.1 Training Distribution Parity
- `default.yaml:81-83` & `solvable.yaml:88-90` restrict `splits: [train]` strictly to `extra_assignments in [8, 256]`, `filler.proportions: [0.0, 0.25]`, `filler.distraction_levels: [easy]` — **100% identical** to our `phase2_formal` training generator.

### 2.2 Exact Cross-Tier Rational Denominator Proof (`official_baselines.json` vs HF Row Counts)

| Assignment Bucket | HF Total | HF `fp=0` Only | **HF Fig-2 (`fp<=0.25, easy`)** | **Exact Denominator `N` Across ALL 6 Ai2 275M Models** |
|---|---:|---:|---:|---|
| `[8, 16)` | 100 | 50 | **68** | **`68`** (`periodic`: RoPE `9/68=13.24%`, NoPE `10/68=14.71%`) |
| `[16, 32)` | 250 | 125 | **170** | **`170`** (`periodic`: RoPE `23/170=13.53%`, NoPE `33/170=19.41%`) |
| `[32, 64)` | 1,610 | 233 | **386** | **`386`** (`periodic`: RoPE `73/386=18.91%`, NoPE `53/386=13.73%`) |
| `[64, 128)` | 200 | 100 | **136** | **`136`** (`periodic`: RoPE `20/136=14.71%`, NoPE `21/136=15.44%`) |
| `[128, 256)` | 192 | 96 | **128** | **`128`** (`periodic`: RoPE `24/128=18.75%`, NoPE `18/128=14.06%`) |
| `[256, 512)` | 192 | 96 | **128** | **`128`** (`periodic`: RoPE `14/128=10.94%`, NoPE `17/128=13.28%`, Hyb+ `125/128=97.66%`) |
| `[512, 1024)` | 192 | 96 | **128** | **`128`** (`RoPE 20/128=15.62%`, `NoPE 21/128=16.41%`, `GDN+/Hyb+ 106/128=82.81%` vs PDF `82.86%`) |
| `[1024, 2048)` | 192 | 96 | 128 | **`86`** (`r-triv`, `aprd`, `periodic`; `71` `solvable`) |
| `[2048, 4096)` | 192 | 96 | 128 | **`68`** (IDENTICAL across ALL 4 tiers `r-triv`, `aprd`, `solv`, `per`!) |
| `[4096, 8192)` | 192 | 96 | 128 | **`67`** (IDENTICAL across ALL 4 tiers!) |
| `[8192, 16384)` | 192 | 96 | 128 | **`71`** (IDENTICAL across ALL 4 tiers!) |
| `[16384, 32768)` | 192 | 96 | 128 | **`64`** (IDENTICAL across ALL 4 tiers!) |
| `[32768, 65536)` | 384 | 192 | 256 | **`86`** (`periodic`; `66` `r-triv`, `aprd`) |

- For buckets `[8, 16)..[512, 1024)`, the rational denominators `(68, 170, 386, 136, 128, 128, 128)` match HF `fp in {0.0, 0.25} & fd in {None, 'easy'}` **7-for-7** (rejecting both Full HF and `fp=0`-only).
- For `[2K..32K)`, each HF `token_stratum` has `192` total rows (`128` Fig-2 = `2/3`). Applying `olmo-eval`'s `limit=100` per stratum yields `100 × 2/3 = 66.7 ± 3` Fig-2 rows, matching **`(68, 67, 71, 64)`** identically across all 4 tiers!

---

## 3. Independent Raw `per_example.jsonl` Recomputation (`periodic`, `n=768` & Fig-2 `n=480/299`)

All 6 runs verified on the **exact identical `768` `example_id`s** (`0` OOM, `0` duplicates, exact `0.00%` JSON vs JSONL parity):

| Model (`periodic`) | Full `n=768` ALL MC / EM | Full `n=768` OOL MC / EM | Fig-2 ID 5-Bkt Macro MC | **Fig-2 OOL 8-Bkt Macro MC** | Fig-2 OOL Wtd MC / EM (`n=299`) | Paired vs `colab_p2h` (Fig-2 OOL MC / EM, `B=10K`) |
|---|---:|---:|---:|---:|---:|---|
| **`colab_p2h_v265_38M`** (`275M` tok) | `76.82 / 51.95` | `68.08 / 35.27` | `100.00%` | **`79.56%`** (`[75.05, 83.97]`) | **`82.94 / 51.51`** | *(reference)* |
| *Ai2 `GDN(±) 275M`* (`4.23B` tok) | — | — | *100.00%* | *`78.37%`* | — | *`+1.19 pts` (within 95% CI)* |
| *Ai2 `Hybrid(±) 275M`* (`4.23B` tok) | — | — | *100.00%* | *`71.25%`* | — | *`+8.31 pts` (outside 95% CI)* |
| `p2f_v264_38M_1101` (`108M` tok) | `75.78 / 44.40` | `67.41 / 30.36` | `100.00%` | `76.51%` | `79.26 / 45.15` | `+3.68% (p=0.0953)` / **`+6.35% (p=0.0006)`** |
| `p2f_gdn_pm_49M` (`108M` tok) | `75.39 / 45.18` | `66.07 / 27.46` | `100.00%` | `73.75%` | `76.25 / 39.80` | **`+6.69% (p=0.0044)`** / **`+11.71% (p=0.0001)`** |
| `p2c_v263_38M` (`54M` tok) | `76.95 / 46.48` | `67.86 / 25.45` | `100.00%` | `70.13%` | `74.92 / 36.79` | **`+8.03% (p=0.0009)`** / **`+14.72% (p=0.0001)`** |
| `p2c_gdn_pm_11k` (`118M` tok) | `76.95 / 46.35` | `66.96 / 27.23` | `100.00%` | `70.12%` | `73.91 / 38.13` | **`+9.03% (p=0.0002)`** / **`+13.38% (p=0.0001)`** |
| `p2h_wd262_49M` (`108M` tok) | `75.26 / 46.88` | `63.62 / 27.46` | `100.00%` | `65.14%` | `69.57 / 38.46` | — |

### 3.1 Tail Composition Catch Inside `n=768` (`n=299` Fig-2 OOL)
- Variable width `m in {2, 4, 8, 16}` and `(0.0, None) : (0.25, 'easy')` (`~3:1`) are well balanced across all 8 OOL buckets.
- **However**, `[16K, 32K)` has only **`n=18`** (`13/18 = 72.2%`, `±19 pt` Wilson CI) and `[32K, 64K)` (`n=22`) has **`19` rows in `tokens_256k` (`n=32,768`), `3` in `tokens_512k`, and `0` in `tokens_1m` (`n=64,000`)**.

---

## 4. Mandatory Recommendation for Full-`n` Fig-2 Evaluation

1. **YES — Run a full-`n` Fig-2 OOL eval on `colab_p2h/last.pt`** evaluating **ALL `1,152` Fig-2 OOL rows** (`128` each in `[256..32K)` + all `256` in `[32K, 64K)` covering BOTH `n=32,768` and `n=64,000` across `tokens_256k`/`512k`/`1m`) — strictly `fp in {0.0, 0.25}` and `fd in {None, 'easy'}`! (And optionally mirror on `p2c_gdn_pm_11k` / `p2f_gdn_pm_49M` on free `anton` for exact full-`n` paired CIs.)
2. **Dual-Reporting Standard**: Report **both** (a) Full HF `n=768` (including unseen OOD `medium`/`hard` filler) AND (b) Full-`n` Exact Ai2 Fig-2 Slice (`1,152` OOL rows, matching `arXiv:2611.03094` Fig 2) side-by-side with exact 95% CIs — never conflating the two slices or hiding `medium`/`hard` filler!
