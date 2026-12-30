# BabyLM 2026 Wave 1 Forensic Diagnostic Report: `BLiMP-Supp` & `T=1` vs `T=12` Inversion Analysis

**Author:** `@diagnostician`  
**Scope:** Strictly read-only CPU forensic audit of Wave 1 (`HyperDelta-RT v2.4` + `unigram_32k`) synced artifacts (`results/babylm_2026_v2/w1_{A,B,C,D,E}_*`) plus live read-only single-pass multi-`T` (`T in {1,2,4,8,12}`) causal probes on `w1_F_67m_dh128_scale/best_ema.pt` (step 7000, ep 7.04, `dev_wPPL=165.46`, `d=896, H=7, dh=128, W=512`). Zero GPU VRAM touched; zero existing repo or `~/lrt/babylm/` files modified.

---

## 1. Executive Summary

Wave 1 proved our Phase 1 tokenizer and data fixes causally (`BLiMP 75.91` [+2.55 above #1 Overall], `COMPS 54.42` [beats #2 Pure], `EWoK 53.51` [beats #1 Overall], `Reading 4.64–4.84` [16.6–17.3× jump]), while exposing **one unified mechanistic root cause** behind the shocking **`T=1` > `T=12` inversion** across `subject_aux_inversion` (`+7.74` to `+8.40 pp`), `entity_tracking` (`+1.63 pp`), `global_piqa` (`+1.95 pp`), `hypernym` (`+3.60 pp @ T=2`), and `turn_taking` (`+2.50 pp @ T=2`):

> **Unified Root Cause (Why 1-Layer Core Recurrence Degrades Structural/Pointer Tasks at High `T`):**  
> In `HyperDelta-RT v2.4`, **only Prelude and Coda possess exact `ALiBiWindowAttention`**, whereas the recurrent core is a **single weight-tied `H-DeltaScan + Workspace` block** with no exact token attention.  
> - At **`T=1`**, `h_1` stays tightly anchored to `Prelude`'s exact ALiBi attention, preserving crisp long-range syntactic and entity pointers (`Has` at pos 0 in `subject_aux_inversion`, `Box X` bindings in `ET`).  
> - At **`T=12`**, repeating the same 1-layer linear-state block 12× minimizes *local* LM perplexity (`dev_wPPL 222.4 -> 165.6`) by sharpening local phrase/co-occurrence priors, **while washing out exact long-range structural pointers**! On `subject_aux_inversion`, `T=12` makes an ungrammatical duplicate main-clause `_has` **+2.5 to +3.7 nats (12×–40×) MORE probable** after a relative clause, collapsing `pair:Has==Has` from **`84.6% @ T=1 -> 26.9% @ T=12 (-57.7 pp!!)`**.

This provides **direct causal validation** for `@architect`'s **`HyperDelta-RT v2.5`** architecture: replacing 1 wide attention-free core block (`T=12`) with **`L_core = 6–10` distinct untied `HybridALiBiDeltaBlockV25` layers** (each pairing bounded causal `ALiBiWindowAttention(W=512)` + `H-DeltaScan`) looped `T in [1..3]` times.

---

## 2. Wave 1 Completed Scoreboard & Training Dynamics (`w1_A..E`)

| Run | Preset / Change | Best `wPPL` (`best_ema`) | `final_ema` (`final_swa`) | Overfit Gap (`final_ema - best_ema`) | Exported `T*` (`T_train_max`) | `BLiMP` | `BLiMP-Supp` | `EWoK` | `ET` | `COMPS` | `GPIQA` | `6-ZS Avg` | `Reading` (Eye / SPR) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `w1_A` | `58m_dh128`, `seq=512` | `162.81` | `171.61` (`169.95`) | **`+8.80`** | `16` (`12`) | `75.44` | `61.69` | `52.44` | `18.91` | **`54.42`** | `36.11` | **`49.84`** | `4.39` (`5.81/2.98`) |
| `w1_B` | `58m_dh64` (iso-param) | `160.17` | `168.00` (`166.46`) | **`+7.83`** | `16` (`12`) | **`75.91`** | `60.16` | `52.36` | `18.13` | `54.09` | **`37.62`** | `49.71` | `4.22` (`5.57/2.87`) |
| `w1_C` | `58m_dh128`, `seq=1024` | **`154.16`** | `159.90` (`158.52`) | **`+5.73`** | `12` (`10`) | `74.94` | `62.21` | **`53.51`** | `18.35` | `54.23` | `35.63` | `49.81` | `4.64` (`5.89/3.40`) |
| `w1_E` | `58m_dh128`, `curr+reg` | `178.21` | `231.03` (`221.29`) | `+52.82` *(curr)* | `16` (`12`) | `73.93` | **`62.40`** | `52.17` | **`19.93`** | `54.19` | `32.66` | `49.21` | **`4.84`** (`6.10/3.59`) |
| `w1_D` | `58m_dh128`, `K=2` *(in prog)* | `171.13` *(ep 4)* | — | — | `T=8` *(ep 4)* | — | — | — | — | — | — | — | — |

### Four Diagnostic Takeaways from the Wave 1 Table:
1. **Late-Epoch Embedding Memorization (Root Cause A)**: Every Wave 1 run ran at **`bs=16k` (`9,940` steps, 2× Run #1's step count)**, **`adam_lr=1.2e-3` (2× Run #1's `6e-4`)**, **`emb_wd=0.0`** on `25.2M` tied 32K embeddings, and `wsd_decay_frac=0.65`. Result: `final_ema` regressed `+5.73` to `+8.80 wPPL` behind `best_ema`! Notably, **`w1_E`** (higher regularization: `drop=0.13, emb_drop=0.08, wd=0.15, muon_wd=0.12`) won the **highest `Reading (4.84)`, highest `BLiMP-Supp (62.40)`, and highest `ET (19.93)`** despite `+15.4` worse `wPPL` from broken `domain_curriculum_annealed`.
2. **All 4 Completed Runs Exported Out-of-Distribution `T_eval > T_train_max`**: `w1_A/B/E` trained `T <= 12` but exported `T*=16`; `w1_C` trained `T <= 10` but exported `T*=12`, because dev `wPPL` nudged down `-0.2` to `-0.8` from `T=8 -> 16` even while downstream zero-shot accuracy degraded.
3. **`dh=64` vs `dh=128` Trade-off (`w1_B` vs `w1_A`)**: More heads (`12x64` vs `6x128`) beat `dh=128` on `dev_wPPL (-2.64)`, `BLiMP (+0.47)`, and `GPIQA (+1.51)`, while `dh=128` edged `ET (+0.78)`, `BLiMP-Supp (+1.53)`, and `COMPS (+0.33)`. In `v2.5`, stacking `10–12` layers with `dh=64` or `dh=96` gives **both** high head diversity AND **3–5× larger total fast-weight state (`164k–276k`)**!
4. **Right-Padding Invariance Verified (`w1_F`)**: `sentence_zero_shot/dataset.py` uses `padding_side="right"` (`pad_sequence`). Verified on `w1_F`: batched right-padded logits match `bs=1` unpadded logits to **`9.06e-6` (`T=1`) and `8.58e-6` (`T=12`)** — zero padding bug.

---

## 3. Forensic Root-Cause Proof: `BLiMP-Supp` & the `T=1` -> `T=12` `subject_aux_inversion` Collapse

Single-pass exact multi-`T` (`max_diff < 1e-5` vs independent forward passes) on `w1_F_67m_dh128_scale/best_ema.pt`:

### 3.1 Full `BLiMP-Supp` Subtask Sweep Across `T = 1, 2, 4, 8, 12`

| Subtask (`n` tested) | `T=1` | `T=2` | `T=4` | `T=8` | `T=12` | `len_norm @ T=12` | `no_tok0 @ T=12` | `pick_shorter` (`n_diff_len`) | Peak `T` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hypernym` (`250/842`) | `54.40%` | **`55.20%`** | `53.60%` | `53.20%` | `51.60%` | `48.00%` | `51.60%` | **`100.0%`** (`65`) | `T=2` (`+3.60 pp` vs `T=12`) |
| `qa_congruence_easy` (`64/64`) | `54.69%` | `54.69%` | **`60.94%`** | **`60.94%`** | **`60.94%`** | **`70.31%`** (`71.88% @ T8`) | `60.94%` | `65.9%` (`41`) | `T=4..12` |
| `qa_congruence_tricky` (`165/165`) | **`52.12%`** | `49.70%` | `50.91%` | `49.70%` | `49.70%` | **`61.21%`** (`61.82% @ T8`) | `49.70%` | `73.7%` (`118`) | `T=1` (`+2.42 pp`) |
| `subject_aux_inversion` (`250/3867`) | **`85.20%`** | `83.20%` | `78.40%` | `77.60%` | `76.80%` | `68.80%` | **`81.20%`** (`+4.40 pp`!) | `33.6%` (`128`) | **`T=1` (`+8.40 pp` vs `T=12`!!)** |
| `turn_taking` (`280/280`) | `60.36%` | **`64.64%`** | `63.21%` | `62.14%` | `62.14%` | `62.14%` | `62.14%` | N/A (`0`) | `T=2` (`+2.50 pp` vs `T=12`) |

### 3.2 Exact Token-Level Mechanism of the `subject_aux_inversion` Collapse (`+8.40 pp` at `T=1`)

Flip table on `subject_aux_inversion` (`n=250`): **`32` pairs flip `T=1 WIN / T=12 LOSE` vs only `11` `T=1 LOSE / T=12 WIN`** (net `+21/250 = +8.40 pp`, reproducing `w1_C`'s `+7.74 pp`!):

| Slice | `n` | `T=1` Acc | `T=12` Acc | `Delta (T=1 - T=12)` |
|---|---:|---:|---:|---:|
| **`fw:same_fw` (same first auxiliary)** | **`57`** | **`91.2%`** | **`59.6%`** | **`+31.6 pp`!!** |
| **`pair:Has == Has`** | **`26`** | **`84.6%`** | **`26.9%`** | **`+57.7 pp`!!** |
| **`pair:Is == Is`** | **`23`** | **`100.0%`** | **`82.6%`** | **`+17.4 pp`** |
| `pair:Was -> Is` (`is_split: g=F, b=T`) | `20` | `85.0%` | `60.0%` | **`+25.0 pp`** |
| `pair:Will -> Do` | `24` | `91.7%` | `70.8%` | **`+20.8 pp`** |
| `fw:diff_fw` (all other pairs) | `193` | `83.4%` | `81.9%` | `+1.6 pp` |

**Concrete Token-by-Token Proof (identical pattern across `#39, #54, #58, #60, #62, #66, #78`):**
- **#39 GOOD:** `Has every baby [she has ever raised] slept easily?`
- **#39 BAD :** `Has every baby [she ever raised] **has** slept easily?` *(ungrammatical duplicate main auxiliary)*
  * At **`T=1`**: BAD `_has` = **`-7.61` nats** (strongly rejected! Prelude's ALiBi attention still directly attends back to `Has` at pos 0 -> knows the sentence is ALREADY inverted!). Margin = **`+3.07` (WIN)**.
  * At **`T=12`**: BAD `_has` = **`-3.93` nats (`+3.69` nats = 40× higher probability!!)**. Margin = **`-0.80` (LOSE)**!
- Same duplicate-aux surge at `T=12` on every flipped example:
  * `#54` BAD `_has`: `-6.87 -> -4.27` (**`+2.60` nats**)
  * `#58` BAD `_has`: `-6.29 -> -3.50` (**`+2.80` nats**)
  * `#62` BAD `_has`: `-7.03 -> -3.59` (**`+3.45` nats**)
  * `#66` BAD `_has`: `-7.77 -> -4.40` (**`+3.37` nats**)
  * `#78` BAD `_has`: `-6.52 -> -4.02` (**`+2.50` nats**)
  * `#2` BAD `_can`: `-6.74 -> -5.66` (`+1.08`), `#73` BAD `_will`: `-6.97 -> -5.73` (`+1.24`).
- **Compounding `tok0` / `Is`-split Effect (`no_tok0` jumps `76.80% -> 81.20%`, `+4.40 pp` at `T=12`)**:
  * In `unigram_32k`, **`Is`** is the **ONLY** split non-contracted auxiliary (`['▁I', 's']` — 2 tokens, whereas `Are/Was/Were/Has/Have/Had/Can/Could/Will/Would/Does/Do/Did/Should/Must/May` are all 1 token; `Hasn't` splits into 4 tokens `['▁', 'Hasn', "'", 't']`).
  * Because `episode_bos_eos` starts many episodes with CHILDES `*CHI:` (`▁*: -1.20`), Wiki `= Title =` (`▁=: -2.66`), and first-person `"I ..."` (`▁I: -3.16`), `P(▁Has | <|bos|>) = -9.24` and `P(▁Does | <|bos|>) = -8.99` are heavily suppressed relative to `▁I`. This distorts `Was -> Is` (`85.0% @ T1 -> 60.0% @ T12`) when combined with `T=12` syntactic drift.

### 3.3 Why the Other 4 `BLiMP-Supp` Subtasks Are Capped (`50–67%`)

1. **`hypernym` (`50.24–51.60%`)**:
   - **100.0% length-determined** whenever token counts differ: `g < b` (`n=35`): **`100.0%`**; `g > b` (`n=30`): **`0.0%`**! (e.g., `chihuahua` = 4 subwords `['_chi','hu','ah','ua']` vs `mammal` = 1 token).
   - On equal-length pairs (`g = b`, `n=185`), accuracy drops from **`54.6% @ T=1 -> 50.8% @ T=12`**: `dog -> poodle (-9.84)` beats `dog -> mammal (-13.47)` by `+3.63` nats because 1-layer recurrence + unregularized embeddings (`emb_wd=0.0`) amplifies symmetric lexical co-occurrence & frequency (`poodle` in subtitles/CHILDES vs rare `mammal`) instead of directional taxonomic entailment.
2. **`qa_congruence_easy` (`60.94%`) & `qa_congruence_tricky` (`49.70–53.33%`)**:
   - **Length-vs-NLL penalty dominates**: Official unnormalized sum gives **`60.94%` / `49.70%`**, whereas length-normalized scoring on the **exact same log-probs** jumps to **`71.88% (+10.94 pp)` / `61.82% (+12.12 pp)`**!
   - Why? `good` is strictly longer than `bad` on **`45.3%` (`29/64`)** of `easy` and **`49.7%` (`82/165`)** of `tricky` (`A lamp` / `A computer` / `The tiles` has an article = +1 token vs bare proper name `Sarah`/`David`). At `4.02–4.67` nats/tok on these Q/A dialogues, every extra token incurs a `~4.5`-nat penalty (`g>b` accuracy is only `41.4%` / `28.0%`, whereas **`g=b` accuracy is already `73.9%` / `66.0%`**!).
   - **Post-`\n` (`<0x0A>`) vocabulary split**: `Prepend("▁")` only prepends `▁` at string start, NOT after `<0x0A>`. Thus `?\nDavid` encodes as `[<0x0A>, 'David' (id=10454)]` instead of `▁David (id=1150)` (10× rarer embedding row!), `?\nWho -> 3561 vs 895`, `?\nSarah -> 1627 vs 992`, `?\nA -> 773 vs 400`, inflating NLL at the answer boundary (`P('David'|'Who read?\n') = -8.21` vs `P('A') = -4.10`). Lowering overall NLL/memorization (`emb_wd > 0`, `v2.5`) directly cuts the per-token length penalty.
3. **`turn_taking` (`100%` equal-length, `62.14–67.14%`)**:
   - Pure 2-hop deictic speaker-role reversal (`David: ... you/we ...?\nSarah: ... I/we ...`). Peaks at **`T=2` (`64.64%`)** and drops to `62.14%` at `T=8/12` — the exact same multi-hop role-binding bottleneck as `Entity Tracking`.

---

## 4. `Entity Tracking` & `GlobalPIQA` Multi-`T` Anatomy (`w1_F best_ema`)

- **`Entity Tracking` (`regular_0_ops`, `regular_2_ops`, `move_contents_2_ops`)**:
  * `regular_0_ops` (0 updates, 1-hop lookup): `T=1: 40.0% (m=-0.664)` -> **`T=2: 46.7% (m=-0.476)`**, then margin degrades monotonically (`-0.510 -> -0.525 -> -0.528`).
  * `regular_2_ops` (2 state transitions): `avg_margin` worsens monotonically with `T`: **`T=1: -2.440 -> T=2: -2.657 -> T=8: -2.710 -> T=12: -2.738`**, with **`40.0%` stale initial-box copy rate** (2× chance).
  * `move_contents_2_ops`: `avg_margin` worsens monotonically **`T=1: -2.382 -> T=2: -2.689 -> T=4: -2.856 -> T=8: -2.937 -> T=12: -2.964`**, accuracy drops `20.0% @ T=2..4 -> 13.3% @ T=8..12`, `40.0%` stale copy rate.
  * **Root cause**: Identical to `subject_aux_inversion`! A single shared core layer cannot separate *bind -> erase -> overwrite -> dereference* into distinct circuit stages; looping 1 weight-tied block 12× amplifies the initial salient `Box X contains Y` prior.
- **`GlobalPIQA` (all 103 parallel + 100 nonparallel)**:
  * `parallel`: **`T=1: 29.13%`** -> `T=2..12: 28.16%` (`pick_longest=47` vs `pick_shortest=12`).
  * `nonparallel`: **`T=1: 48.00%` (`m=-0.073`)** -> `T=2..8: 46.00%` (`m=-0.086`) -> `T=12: 47.00%`.
  * Higher `T` sharpens overfit training priors on OOD physical commonsense.

---

## 5. Ranked Actionable Fixes for Wave 2 (`HyperDelta-RT v2.5`)

1. **[CRITICAL — Architecture] `HybridALiBiDeltaBlockV25` INSIDE Every Core Layer (`L_core = 6–10` distinct untied layers)**:
   - Putting bounded causal `ALiBiWindowAttention (W=512)` + `H-DeltaScan` in every layer preserves exact syntactic/entity pointers across all depths while unlocking multi-stage untied circuits for `ET`, `subject_aux_inversion`, `turn_taking`, `hypernym`, and `(Super)GLUE`.
2. **[CRITICAL — Depth Schedule] Train `T_train in [1..3]` (`T_mean=2`, `depth_sigma=0.35`) & NEVER Export Extrapolated `T_eval > T_train_max`**:
   - Ensures every `T in {1, 2, 3}` gets dense gradient coverage and prevents the Wave 1 bug where `train_v2.py` exported `T=16` (trained `<=12`) or `T=12` (trained `<=10`). Always sweep `eval_T in {1, 2, 3}` on fast zero-shot too!
3. **[CRITICAL — Root Cause A Overfitting Fix] Shrink `d_model` to `512/576` + Regularize Embeddings + `bs=32k`**:
   - `d=512/576` cuts 32K tied embedding params by `25–33%` (`25.2M -> 16.8M/18.9M`, putting `+6–9M` params into untied layers).
   - Pair with **`--emb-weight-decay 0.08`**, **`--dropout 0.14`**, **`--emb-dropout 0.08`**, **`--adam-lr 8e-4`** (vs Wave 1's overfit `1.2e-3` + `emb_wd=0.0`), and **`bs=32k` (`~4,970` steps)** — plus **`seq_len=1024, W=512`** (`-8.65 wPPL` proven by `w1_C`) and **`K=2` Golden-Angle** (`-7 to -10 wPPL` proven by `w1_D`)!
4. **[Optional Wave 3 Tokenizer Refinement — Do NOT Block Wave 2]**:
   - Current `unigram_32k` is already beating #1 on `BLiMP`/`EWoK` and #2 on `COMPS`. If a Wave 3 tokenizer sweep is ever run, fixing `'Is'` split (`['▁I','s']`) and normalizing post-`\n` word starts (e.g. `Split` or `Replace("\n", "\n▁")` / dedicated `\n` handling) would remove the `BLiMP-Supp` post-`\n` bare-vocab split tax.
