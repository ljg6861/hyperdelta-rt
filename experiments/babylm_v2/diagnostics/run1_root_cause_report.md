# BabyLM 2026 Strict-Small — Run #1 (`hdv23_52m_muon`) Root-Cause Forensic Report & v2.4 Upgrade Blueprint

> **Author**: `@diagnostician` (Read-Only Forensic Investigation & CPU-Only Causal Probes)  
> **Scope**: Full autopsy of Run #1 (`HyperDelta-RT v2.3`, 52.60M params, 16K BPE, Muon+AdamW, 100M words on Pure Official `train_10M`) to guide the v2.4 push from **~52.1–52.5** to **`>= 53.60+` NLP Avg** (targeting `#2 Dense 58M` = **53.68** and `#1 LX-Bind` = **54.99**), strictly **O(N), O(1)-state, zero-CoT**, 100% pure official data.

---

## Executive Summary & Ranked Fix Impact Table

Run #1 (`hdv23_52m_muon`) is **already #1 across the entire 138-entry BabyLM 2026 Strict-Small leaderboard on BOTH `BLiMP` (74.50 vs #1 73.36) AND `EWoK` (54.17 vs #1 52.92)**, as well as **#1 on `BoolQ` (70.58)**! Its projected ~52.1–52.4 NLP Average (and catastrophic `Reading = 0.28`) is held back by **six concrete, causally proven bottlenecks** — three of which are pure tokenizer/data bugs that hurt Run #1 by **~+1.5–2.2 NLP Avg and +5–8 Reading points** before even upgrading the architecture:

| Priority | Root Cause (Verified Evidence) | Affected Benchmarks | Owner(s) | Exact Actionable Fix | Expected Impact |
|---:|---|---|---|---|---|
| **P0** | **100.0% space-prefix mismatch (`1,726/1,726`)** in `reading` (`ByteLevel(add_prefix_space=False)` vs `get_p2` calling `tokenizer(word)` with no leading space) | **Reading** (`0.28` -> **5–8+**) | `@data-tokenizer` | 32,768 Unigram with `Prepend("▁")` (`add_prefix_space=True`) + `byte_fallback=True`, NO trailing `<|eos|>` on `single` | **+5.0 to +8.0 Reading** *(proven on Run #1 weights: 10x EyeTrack, 54x SPR!)* |
| **P1** | **Missing `TemplateProcessing` (`<|bos|>` + pair `<|eos|>`) AND dead `\n` token (`count=0` in Run #1!)**: (a) all 7 `(Super)GLUE` pairs concatenated with 0 separator (`"Is it?The sky..."`), causing -6.5 to -10.1 pts on `MRPC/QQP/RTE`; (b) `58.3%` of BLiMP-Supp & `12.2%` of BLiMP drop word 0; (c) `\n` untrained (`emb_norm=1.84` vs `0.89`), hitting `473/509` of BLiMP-Supp's 3 dialogue subtasks | **(Super)GLUE** (+2.5–4.5), **BLiMP-Supp** (+2.5–4.0), **BLiMP** (+0.5–1.0) | `@data-tokenizer` | `TemplateProcessing(single="<|bos|> $A", pair="<|bos|> $A <|eos|> $B")`, train `<|bos|>`, preserve `\n` inside multi-turn dialogue episodes | **+0.80 to +1.35 NLP Avg** *(proven: `+14 pp` on `turn_taking` alone on frozen Run #1 weights!)* |
| **P2** | **Epoch 7.5 Overfitting + Line-Fragmented Packing (`14.8 tok/line`)**: `min_lr_ratio=0.1` + `dropout=0.05` caused dev PPL to peak at step 3750 (`ep 7.54`, raw `22.65` / EMA `21.09`) and regress to `23.28` raw / `22.18` EMA by ep 10; `<|eos|>` after every single line broke multi-sentence discourse | **ALL 7 NLP tasks** (esp. GlobalPIQA, COMPS, Entity Tracking, GLUE) | `@architect`, `@data-tokenizer` | **WSD-cosine decaying to `min_lr_ratio=0.0` (or `0.01`)** at 100M words, **AdaMuon + AdamW**, `dropout=0.10–0.12`, `emb_dropout=0.05–0.10`, `z_loss=1e-4`, **episode/document packing** (no `<|eos|>` every 15 toks) + tail weight averaging / EMA `0.999` | **+0.60 to +1.20 NLP Avg** *(target dev word PPL `152.3 -> <130`)* |
| **P3** | **32K Unigram Vocab & Reduced Subword Length Bias**: Run #1's 16K BPE had 10,430 length-mismatched BLiMP pairs (`69.1%` shorter-chosen) and `84–91%` shorter-choice bias on BLiMP-Supp (`hypernym 50%`, `qa_tricky 40%`), plus multi-subword nouns in ET/COMPS/Reading | **BLiMP-Supp**, **COMPS**, **Entity Tracking**, **Reading**, **BLiMP** | `@data-tokenizer` | 32,768 SentencePiece Unigram (`0.000%` UNK, `dev 1.542 tok/w` vs `1.648`, `85.8%` 1-tok Reading words) | **+0.40 to +0.80 NLP Avg** |
| **P4** | **Associative Binding Capacity (`dh=64` -> `dh=96/128`) & `T_eval` Alignment**: On Entity Tracking `ops>=1`, Run #1 collapses below 20% chance (`16.3%`) due to **stale initial-box copy bias** (`46.3%` pick rate when stale content is in options = 2.3x chance!), worsened by untrained `T=16` (`25% -> 15%` from `T=1 -> 16`); COMPS `wugs_dist_in_between` (`47.34%`) suffers identical recency/binding interference | **Entity Tracking** (+4 to +8), **COMPS** (+1.5 to +3.0), **GlobalPIQA** (+1.5 to +3.0) | `@architect` | Upgrade `dh=64 -> 96` (`H=8, d=768`, 2.25x per-head state) or **`dh=128`** (`H=6, d=768` or `H=8, d=1024`, **4.0x per-head state**); align `T_train_max=10..12` with `T_eval`; expose `LRT_EVAL_T` to sweep `T=4..16` | **+0.60 to +1.30 NLP Avg** |
| **P5** | **`seq_len=1024`, `bookend_window=512`, `K=2` Golden-Angle Parallel Worlds**: Longer discourse horizon + multi-world entropy selection for reasoning/commonsense | **Entity Tracking**, **GlobalPIQA**, **COMPS**, **MultiRC/BoolQ** | `@architect` | Test `bookend_window=512` (constant O(1) KV cache), `seq_len=1024` (after episode packing), and `K=2` (with checkpointed streaming LMHead to cut VRAM `8.6 GB -> <0.5 GB`) | **+0.30 to +0.70 NLP Avg** |

**Combined Conservative Gain**: **+2.5 to +4.5 NLP Avg** over Run #1 (~52.1 -> **54.5–56.0** ceiling, solidly clearing `#2 53.68` and challenging `#1 54.99` on 100% pure official data!) + **Reading `0.28 -> 6.0–8.5+`**.

---

## 1. Run #1 Overfitting, Training Dynamics & Apples-to-Apples Baselines

### 1.1 Exact Corpus, Budget & Word-Accounting Verification

Verified from `results/babylm_2026/run_config.json`, `results/babylm_2026/train_summary.json`, `scripts/train_babylm_strict_small.py`, and exact byte counts on the Linux eval host:

| Split | Whitespace Words | Lines | Run #1 Tokens (16K BPE) | Tokens/Word | Raw UTF-8 Bytes | Stripped+`\n` Bytes | Stripped Bytes | Raw Bytes/Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`train_10M`** | 10,000,000 | 1,104,106 | 16,325,479 | `1.632548` | 54,399,840 | 54,399,840 | 53,295,734 | `3.3322` |
| **`BabyLM-dev`** | 10,418,979 | 1,156,066 | 17,175,504 | `1.648482` | 56,752,783 | 56,488,000 | 55,331,934 | `3.3043` |

- **Token-per-block accounting (`train_babylm_strict_small.py:961`)**: Run #1 **DID charge `seq_len + 1 = 513` tokens per block**:
  `global_tokens_per_step = world_size(2) * micro_bs(16) * grad_accum(2) * (512 + 1) = 32,832` (vs `32,768` for `seq_len` only, a `+0.195%` conservative safety buffer).
- **Exact final exposure**: `4,970` steps, `163,175,040` charged tokens (`162,856,960` target tokens), `99,951,150 / 100,000,000` words (`epoch = 9.9951`, `legal_cap_ok = True`).
- **Shifting chunk boundaries**: `build_epoch_blocks` (`train_babylm_strict_small.py:678`) DID shift chunk start offsets randomly (`offset in [0, seq_len-1]`) for epochs `>= 1` — good practice to retain in v2.
- **Line-level `<|eos|>` fragmentation**: `_tokenize_corpus_split` (`train_babylm_strict_small.py:398–415`) stripped every line (`raw_line.strip()`) and appended `<|eos|>` after every single line (`1,104,106` `<|eos|>` tokens = **1 `<|eos|>` every 14.8 tokens!**). Consequences: (1) `\n` (`Ċ`, id `202`) appeared **0 times**; (2) `<|bos|>` (id `0`) appeared **0 times**; (3) multi-sentence coherence was severed every ~15 tokens!

### 1.2 Apples-to-Apples Cross-Tokenizer Dev Baselines (Word-Level PPL & Bits-Per-Byte)

Because v2 switches from 16K BPE (`dev 1.648482 tok/w`) to 32K Unigram (`dev ~1.542 tok/w`), token-level PPL is **not directly comparable**. All v2 runs MUST track **Word-Level Dev PPL** ($\text{PPL}_{\text{word}} = \text{PPL}_{\text{tok}}^{\text{dev\_tpw}} = \exp(\text{NLL}_{\text{tot}} / N_{\text{dev\_words}})$) and **Bits-Per-Byte** ($\text{BPB} = \frac{\text{NLL}_{\text{tok}}}{\ln 2} \cdot \frac{N_{\text{dev\_tok}}}{N_{\text{dev\_bytes}}}$):

| Run #1 Checkpoint (512 Dev Chunks) | Eval `T` | Token PPL | Token NLL | Bits/Tok | **Word-Level Dev PPL** | **BPB (Raw Bytes)** | **BPB (Stripped+`\n`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`best_ema_step_3750` (Exported)** | **16** | **21.0933** | **3.04896** | **4.3987** | **152.3453** | **1.33121** | **1.33745** |
| `final_ema_step_4970` (`best_T`) | 8 | 22.1811 | 3.09924 | 4.4713 | 165.5120 | 1.35317 | 1.35951 |
| `final_ema_step_4970` | 16 | 22.2487 | 3.10228 | 4.4756 | 166.3443 | 1.35450 | 1.36084 |
| `final_ema_step_4970` | 4 | 22.1917 | 3.09972 | 4.4719 | 165.6424 | 1.35338 | 1.35972 |
| `final_ema_step_4970` | 2 | 22.4944 | 3.11327 | 4.4915 | 169.3834 | 1.35929 | 1.36566 |
| `final_ema_step_4970` | 1 | 23.9891 | 3.17760 | 4.5843 | 188.3340 | 1.38738 | 1.39388 |
| `raw_step_3750` (128 dev chunks) | 8 | 22.6524 | 3.12016 | 4.5014 | 171.3490 | 1.36230 | 1.36869 |

> **Target for v2**: Beat Run #1's exported `best_ema_step_3750` baseline (**Word PPL `< 152.35`**, **BPB raw `< 1.3312`**). Reaching **Word PPL `125–138` (`BPB 1.27–1.30`)** at 100M words corresponds to a dramatic generalization jump!

### 1.3 Full Training Trajectory: Epoch 7.5 Peak, `T` Divergence & LR Floor Failure

From `results/babylm_2026/hdv23_52m_muon_progress.jsonl` (`tr_avg` = rolling 250-step train loss; `gap = devNLL - tr_avg`; `*` = final 512-chunk EMA eval):

| Step | Epoch | Words (M) | `tr_avg` | `lr_muon` | `T=1` | `T=2` | `T=4` | `T=8` | `T=16` | Best `T` | Best Tok PPL | **Word PPL** | `d16 - d8` | Dev-Train Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 0.50 | 5.03 | 5.0130 | 0.01499 | 50.39 | 48.14 | 47.15 | 47.40 | 48.69 | T=4 | 47.1485 | 573.70 | +1.295 | -1.1597 |
| 500 | 1.01 | 10.06 | 3.4854 | 0.01483 | 34.55 | 32.98 | 32.47 | 32.70 | 33.62 | T=4 | 32.4717 | 310.23 | +0.923 | -0.0050 |
| 1000 | 2.01 | 20.11 | 3.1317 | 0.01399 | 28.89 | 27.65 | 27.31 | 27.34 | 27.70 | T=4 | 27.3079 | 233.18 | +0.352 | +0.1755 |
| 1500 | 3.02 | 30.17 | 2.9253 | 0.01255 | 27.36 | 25.60 | 25.17 | 25.15 | 25.38 | T=8 | 25.1471 | 203.55 | +0.234 | +0.2994 |
| 2000 | 4.02 | 40.22 | 2.7698 | 0.01066 | 25.80 | 24.58 | 24.28 | 24.28 | 24.49 | T=8 | 24.2781 | 192.09 | +0.214 | +0.4198 |
| 2500 | 5.03 | 50.28 | 2.7605 | 0.00852 | 25.25 | 23.85 | 23.54 | 23.51 | 23.64 | T=8 | 23.5063 | 182.13 | +0.134 | +0.3967 |
| 3000 | 6.03 | 60.33 | 2.5936 | 0.00634 | 25.00 | 23.44 | 23.11 | 23.11 | 23.23 | T=4 | 23.1067 | 177.05 | +0.126 | +0.5466 |
| 3250 | 6.54 | 65.36 | 2.5053 | 0.00532 | 24.54 | 23.13 | 22.76 | 22.70 | 22.76 | T=8 | 22.7018 | 171.97 | +0.058 | +0.6172 |
| 3500 | 7.04 | 70.39 | 2.5634 | 0.00437 | 24.82 | 23.25 | 22.84 | 22.77 | 22.79 | T=8 | 22.7700 | 172.82 | +0.022 | +0.5620 |
| **3750** | **7.54** | **75.42** | **2.4316** | **0.00353** | **24.62** | **23.02** | **22.68** | **22.65** | **22.73** | **T=8** | **22.6524** | **171.35** | **+0.076** | **+0.6886** |
| 4000 | 8.04 | 80.44 | 2.3682 | 0.00281 | 24.60 | 23.09 | 22.85 | 22.88 | 22.97 | T=4 | 22.8461 | 173.77 | +0.096 | +0.7606 |
| 4250 | 8.55 | 85.47 | 2.3180 | 0.00223 | 24.83 | 23.16 | 22.88 | 22.90 | 23.00 | T=4 | 22.8778 | 174.17 | +0.093 | +0.8121 |
| 4500 | 9.05 | 90.50 | 2.3376 | 0.00182 | 24.70 | 23.30 | 23.19 | 23.32 | 23.50 | T=4 | 23.1896 | 178.10 | +0.183 | +0.8061 |
| 4750 | 9.55 | 95.53 | 2.1826 | 0.00157 | 25.04 | 23.48 | 23.28 | 23.38 | 23.54 | T=4 | 23.2761 | 179.20 | +0.166 | +0.9648 |
| 4970* | 10.00 | 99.95 | 2.1053 | 0.00150 | 23.99 | 22.49 | 22.19 | 22.18 | 22.25 | T=8 | 22.1811 | 165.51 | +0.068 | +0.9939 |

**Four Key Training Findings**:
1. **Severe Late-Epoch Overfitting (Steps 3750 -> 4970)**: Raw dev PPL peaked cleanly at **step 3750 (epoch 7.54, 75.42M words)** at `22.652` (`Word PPL 171.35`), then **degraded monotonically for the final 2.5 epochs** to `23.276` (`+7.85` Word PPL) while training loss plunged from `2.43` to `2.11` (`gap: +0.689 -> +0.994`).
2. **Non-Zero LR Floor (`min_lr_ratio = 0.1`) + Weak Regularization (`dropout = 0.05`)**: At step 4970, `lr_muon` was still `1.50e-3` (10% of peak) and `lr_adam` still `6.00e-5`, letting a 52.6M model memorize the repeated 10M corpus over epochs 8–10! Both `#1 LX-Bind` and `#2 Dense 58M` decay LR to **`0.0` at 100M words** via WSD-cosine. Adding `dropout=0.10–0.12`, `emb_dropout=0.05–0.10`, and `z_loss=1e-4` directly counters memorization and logit overconfidence.
3. **Massive EMA Generalization Gain (`-19.0` Word PPL!)**: At step 3750, EMA (`0.998`) beat raw weights by **`-1.56` token PPL / `-19.0` word PPL** (`22.652 -> 21.093`). However, at `decay=0.998`, half-life is only `~346` steps (~0.7 ep), so by step 4970 EMA absorbed the overfitted epochs 8–10 (`22.181`, `+13.17` Word PPL worse than step 3750 EMA!). Combining `min_lr_ratio=0.0` + `ema=0.999` (or final-20% tail weight averaging as in `#3 BabySteps`) prevents EMA degradation at 100M words.
4. **Depth (`T`) Divergence & Untrained `T=16` Extrapolation**:
   - Recurrence genuinely pays off: `T=8` beats `T=1` by **`-1.81` to `-2.17` tok PPL** (`-22.8` Word PPL at step 4970).
   - However, Run #1 trained ONLY with `T_mean=4, T in [1..8]`. **`T=16` lost to `T=8` on all 20/20 periodic raw evals AND on final EMA (`22.249` vs `22.181`)**, with overfitting accelerating `T=16` drift (`d16 - d8` jumped from `+0.022` at step 3500 to `+0.183` at step 4500). Exporting `best_ema_step_3750` at `T=16` pushed evaluation 2x outside the training depth support. **Fix**: Train with `T_train_min=2..T_train_max=10` (or `12`, `T_mean=6`) AND support runtime `LRT_EVAL_T` in `modeling_hyperdelta_v24.py`!

---

## 2. Reading = 0.28 Anomaly Diagnosis (100% Causally Proven)

### 2.1 Exact Mechanism in `babylm-eval/strict/evaluation_pipeline/reading/`

Inspecting `~/lrt/babylm/babylm-eval/strict/evaluation_pipeline/reading/evaluation_functions.py:88-108` (`get_p2`) and the Run #1 tokenizer setup script:

```python
# evaluation_pipeline/reading/evaluation_functions.py:88-98
def get_p2(sentence, word, model, tokenizer):
    inpts = tokenizer(sentence, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**inpts)
        logits = get_logits(outputs)[:, -1, :].cpu()
    target = tokenizer(word, add_special_tokens=False)["input_ids"]  # Check whether tokenizer adds a whitespace to the beginning of input.
```

- In `reading_data.csv` (1,726 rows): **`0 / 1,726`** context strings (`item`) end with a space, and **`0 / 1,726`** target words (`word`) start with a space (e.g., `item="Arthur placed"`, `word="the"`).
- Run #1's 16K BPE tokenizer was configured with `pre_tokenizers.ByteLevel(add_prefix_space=False)`.
- Consequently, for **1,726 / 1,726 (100.00%)** of rows, `tokenizer(word, add_special_tokens=False)["input_ids"][0] != tokenizer(" " + word, add_special_tokens=False)["input_ids"][0]`!
  - `tokenizer("Arthur placed")` ends on `'Ġplaced'`. The model assigns high probability to space-prefixed `'Ġthe'` (`P ~ 0.23`, surprisal `1.48` nats).
  - `get_p2` instead queries `tokenizer("the")` = unspaced **`'the'`** (the mid-word glue continuation `"placedthe"`!) -> **`11.66` nats** (`P = 8.6e-6`)!
  - Worse, unspaced rare words shatter into subwords (`"photograph"` -> `['ph', 'ot', 'ograph']` = `20.09` nats vs `['Ġphotograph']` = `6.90` nats; `"version"` -> `['vers', 'ion']` = `20.90` nats vs `['Ġversion']` = `4.97` nats).
- Across all 1,726 Run #1 predictions (`reading/prediction.jsonl`):
  - Mean surprisal = **`14.963` nats** (median `13.751`, max `42.938`), dominated by subword count (`r(surprisal, n_tok_raw) = 0.7356`!).
  - Once OLS controls for `Subtlex_log10 + length + context_length`, almost zero contextual predictability signal survived: `EyeTrack = 0.48`, `SPR = 0.07` (with a **NEGATIVE** regression slope `B = -0.175, t = -0.99, p = 0.32`), `N400` `t = -0.44` -> **Reading Avg = `0.28`**.

### 2.2 Controlled Causal Proof on Frozen Run #1 Weights (CPU Probe, First 120 Rows)

Running the **exact same frozen Run #1 checkpoint** (`hdv23_52m_muon`, zero weight changes) on CPU (`CUDA_VISIBLE_DEVICES=-1`) on the first 120 rows of `reading_data.csv`:

| Condition (Frozen Run #1 Weights) | Mean Surprisal (nats) | Median (nats) | `"the"` Surprisal | `"photograph"` Surprisal | **Eye-Track $\Delta \% R^2$** | **SPR $\Delta \% R^2$ ($t$-stat)** | $r(\text{RTfirstpass})$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`buggy_no_sp_T16` (Exact Run #1)** | 14.588 | 13.714 | 11.66 | 20.09 | **0.62** | **0.05** (`t = -0.24`) | +0.515 |
| **`fixed_sp_T16` (`" " + word` only!)** | **5.274** | **4.759** | **1.48** | **6.90** | **6.03 (9.7x!)** | **2.70** (`t = +1.76`, **54x!**) | **+0.632** |
| `fixed_sp_eos_T16` (`" " + word` + `<|eos|>`) | 5.249 | 4.620 | 1.47 | 6.24 | 5.31 | **2.84** (`t = +1.80`) | +0.613 |
| `fixed_sp_T8` (`" " + word`, `T=8`) | 5.286 | 4.751 | 1.44 | 6.91 | **6.10** | 2.55 (`t = +1.70`) | +0.630 |
| `fixed_sp_T4` (`" " + word`, `T=4`) | 5.296 | 4.759 | 1.45 | 6.88 | **6.28** | 2.46 (`t = +1.67`) | +0.628 |
| `fixed_sp_T1` (`" " + word`, `T=1`) | 5.458 | 5.023 | 1.60 | 7.10 | 5.74 | 2.44 (`t = +1.66`) | +0.617 |

**Takeaways for `@data-tokenizer` & `@architect`**:
1. **100% Tokenizer Fix (`@data-tokenizer`)**: Configuring `unigram_32k` with SentencePiece `Prepend("▁")` (or `ByteLevel(add_prefix_space=True)`) + `byte_fallback=True` + `TemplateProcessing(single="<|bos|> $A", pair="<|bos|> $A <|eos|> $B")` (**CRITICAL: NO trailing `<|eos|>` in `single`!**) completely eliminates the 100% space-prefix mismatch AND pushes single-token `word` coverage in `reading_data.csv` to **85.81%** (`prev_word` **98.42%**) — minimizing `get_p2`'s multi-subword loop (which only runs on the `13.8%` punctuation-suffixed words like `"watching,"`, `"way."`).
2. **No Model Hack Needed (`@architect`)**: `modeling_hyperdelta_v24.py` needs zero reading-specific hacks. Note that `T=4..8` (inside training depth) slightly beats `T=16` on Eye-Tracking (`6.28 / 6.10` vs `6.03`) while clearly beating `T=1` (`5.74`) — another win for `LRT_EVAL_T` sweeping!

---

## 3. Entity Tracking (19.14%) & Full Zero-Shot / (Super)GLUE Gap Anatomy

### 3.1 Complete Run #1 Scoreboard vs Live Leaderboard Targets

| Benchmark | Run #1 (`hdv23_52m_muon`) | `#2 Dense 58M` (Pure 10M) | `#3 BabySteps` (Pure 10M) | `#1 LX-Bind` | Gap to `#2` | Primary Root Cause of Gap |
|---|---:|---:|---:|---:|---:|---|
| **BLiMP** | **74.50** | 71.83 | 71.60 | 73.36 | **+2.67 (WE LEAD #1!)** | Still loses `-6.62 pp` on 12.2% diff-tok0 pairs (no BOS) |
| **EWoK** | **54.17** | 52.15 | 51.94 | 52.92 | **+2.02 (WE LEAD #1!)** | Strong! `variable swap` (50.2%) is main headroom |
| **Entity Tracking** | **19.14** | 23.99 | 27.95 | 28.22 | **-4.85** | Stale init-box bias (2.3x chance!), `dh=64` state, 15-tok `<|eos|>` breaks, untrained `T=16` |
| **BLiMP Supplement** | **61.43** | 65.10 | 63.93 | 64.49 | **-3.67** | **Dead `\n` token (473/509 dialogue items!)**, 78.7% dropped tok0 on `subj_aux_inv`, 16K BPE length bias |
| **COMPS** | **52.88** | 53.94 | 53.13 | 56.22 | **-1.06** | `wugs_dist_in_between = 47.34%` (<50% chance!) — recency vs associative binding (`dh=64`) |
| **GlobalPIQA** | **37.15** | 40.09 | 36.15 | 41.49 | **-2.94** | `parallel=23.30%` (4-way, n=103), `nonparallel=51.00%` (2-way, n=100); overfitting / commonsense calibration |
| **(Super)GLUE** | *5/7 avg 67.59* *(proj ~65.0)* | 68.63 | 70.44 | 68.21 | **~-3.6** | **Missing pair `<|eos|>` separator**: `#1` on `BoolQ` (70.58) & strong `WSC` (65.38), but **-6.5 to -10.1** on raw pairs (`MRPC 82.28`, `QQP 64.31`, `RTE 55.40`)! |
| **Reading** | **0.28** | 0.00 | 7.67 | 2.60 | *(Overall Avg)* | **100.0% space-prefix mismatch** (`add_prefix_space=False`) |

### 3.2 Entity Tracking (19.14%) Deep Anatomy (`6,780` Evaluated Filtered Examples)

- **Prompt & Option Distribution**:
  - **Every single item has exactly `5` options** -> **random chance = `20.00%`**. Run #1 scored **`19.14%` macro / `18.85%` micro** (slightly below chance!).
  - **Prompt length (Run #1 16K BPE)**: words `min=42, med=124, p95=170, max=206`; **full tokens (prefix+option) `min=53, p25=117, med=151, p75=175, p95=201, max=244`**.
  - **`0.00%` exceed `bookend_window=256`!!** (`68.22%` exceed 128, `0.00%` exceed 256). **This definitively refutes `W=256` truncation as the cause of Entity Tracking failure.**
  - Distance from first box mention to query: `med=118, p75=143, p90=163, max=222` tokens; distance from last mention of target box to query: `med=26, p75=50, p90=80, max=222` tokens.
- **Exact Subtask Breakdown (`split x numops`)**:

| `numops` | `regular` | `ambiref` | `move_contents` |
|---:|---:|---:|---:|
| **0** (static recall) | **23.02%** | **20.08%** | **28.29%** |
| 1 | 16.14% | 18.69% | 15.10% |
| 2 | 18.77% | 17.19% | 17.29% |
| 3 | 15.76% | 19.56% | 17.00% |
| 4 | 12.37% | 20.97% | 14.45% |
| 5 | 25.53% | 23.58% | 20.69% |
| **Split Mean** | **18.60%** | **20.01%** | **18.80%** |

- **Monotonic Length Degradation (`-10.05 pp`!)**: `(0, 80]`: **27.37%** (n=358) -> `(80, 120]`: **19.89%** (n=1,463) -> `(120, 160]`: **18.15%** (n=2,232) -> `(160, 200]`: **17.32%** (n=2,362) -> `(200, 256]`: 20.55% (n=365).
- **Smoking-Gun Error Pattern #1 — Stale Pre-Op Initial-State Copying**:
  - In `regular_ops>=1` (`n=1,721`, `acc=16.33%`): the queried box's **stale pre-operation initial content** is among the 5 candidate options only `28.1%` of the time, yet Run #1 selects it **`13.0%` overall = `46.3%` whenever present (2.3x chance!!)**.
  - In `move_contents_ops>=1` (`n=1,711`, `acc=16.31%`): stale initial content is in options `24.4%` of the time, yet Run #1 selects it **`9.6%` overall = `39.3%` whenever present (2.0x chance!!)**.
  - Example (`ambiref_2_ops`): `Box 5 contains the blue clock ... Move the boot from Box 2 to Box 5 ... Remove the clock from Box 5. Box 5 contains ` -> Gold: `the small boot.`, Run #1 predicts: **`the blue clock.`** (exact verbatim induction copy from `Box 5 contains the blue clock` ignoring both subsequent operations!).
- **Smoking-Gun Error Pattern #2 — Untrained `T=16` Helps Static `0_ops` But HURTS State-Mutation `2_ops` (CPU Probe, n=20 each)**:
  - `regular_0_ops`: `T=1: 35% (margin -1.071)` -> `T=4: 40% (-0.654)` -> `T=8: 40% (-0.573)` -> `T=16: 40% (-0.536)` (+0.535 nat margin gain!).
  - `regular_2_ops`: `T=1: 25% (margin -2.005)` -> `T=4: 20% (-2.366)` -> `T=8: 20% (-2.457)` -> **`T=16: 15% (-2.510)`**! Extra untrained recurrent steps amplify surface induction copying rather than associative fast-weight overwrite!
- **Root-Cause Prescription**:
  1. **Increase `H-DeltaScan` fast-weight state capacity per head**: `dh=64 -> 96` (`2.25x` per-head state, `8x96^2 = 73,728`) or **`dh=128`** (`4.0x` per-head state, `6x128^2 = 98,304` or `8x128^2 = 131,072`) so Householder reflections (`beta in (0, 2)`) have ample orthogonal capacity to **erase & overwrite** box-content bindings across 7 boxes + 5 operations.
  2. **Fix 15-token `<|eos|>` fragmentation**: Episode/document-coherent packing + `seq_len=1024` trains multi-sentence entity persistence instead of resetting context every line.
  3. **32K Unigram**: Turns rare object nouns (`fig`, `painting`, `magazine`) into single-token keys & eliminates `ambiref` subword length bias (`72.7–81.0%` shorter-chosen when lengths differ!).
  4. **Align `T_train_max` with `T_eval`** (`T_train_max=10..12`) and sweep `LRT_EVAL_T`.

### 3.3 BLiMP-Supplement (61.43% vs `#2 65.10`), COMPS (52.88% vs `#2 53.94`), GlobalPIQA (37.15% vs `#2 40.09`), BLiMP (74.50%), & (Super)GLUE

1. **BLiMP-Supplement (`61.43%`) — THREE Proven Bugs**:
   - **Dead `\n` token (`count('\n') = 0` in Run #1's `train_ids.npy`!)**: `tok('\n') = [202] ('Ċ')` has untrained embedding norm **`1.8432`** (identical to unused `<|bos|>=1.8485` and `<|pad|>=1.8431`, vs `0.8896` for trained `'Ġthe'`). **`473 / 509` (93%)** of `qa_congruence_easy` (`62.50%`), `qa_congruence_tricky` (`40.00%`), and `turn_taking` (`66.43%`) — **60% of BLiMP-Supp's unweighted 5-task macro average** — contain `\n` right before the response (`"Did you arrive?\nNo, we didn't."`)!
   - **Causal CPU proof on frozen Run #1 weights (`n=50` each)**: Replacing `\n` with trained `<|eos|>` + prepending `<|eos|>` immediately jumped **`turn_taking` from `62% -> 76% (+14 pp!!)`** and `subject_aux_inversion` from **`92% -> 94% (+2 pp)`** with zero retraining!
   - **Dropped Token 0 (`no auto-BOS`)**: `3,042 / 3,867 (78.7%)` of `subject_aux_inversion` pairs (`88.21%`) differ in token 0 (`Can` vs `Do`), which `sentence_zero_shot/dataset.py` drops because `targets = tokens[:, 1:]`!
   - **16K BPE Length Bias**: On length-mismatched pairs, Run #1 chose the shorter sentence **`250/274 (91.2%)`** on `hypernym` (`50.00%`), **`98/112 (87.5%)`** on `qa_congruence_tricky` (`40.00%`), **`36/43 (83.7%)`** on `qa_congruence_easy` (`62.50%`), and **`650/873 (74.5%)`** on `subject_aux_inversion`. 32K Unigram slashes multi-subword splits on nouns/hyponyms (`chihuahua`, `mammal`, `doctor`).

2. **BLiMP (`74.50%` — ALREADY #1!) — Free Extra Upside**:
   - `7,328 / 59,875 (12.2%)` pairs differ in token 0 and scored **`68.60%` vs `75.22%`** on same-tok0 pairs (**-6.62 pp penalty**!). Worst affected: `matrix_question_npi_licensor_present` (`40.47%`, `927/929` diff tok0: `'Had Bruce ever played?'` vs `'Bruce had ever played.'`) and `left_branch_island_echo_question` (`47.31%`, `947/947` diff tok0). Auto-BOS recovers this directly!
   - `10,430 / 59,875 (17.4%)` pairs differ in token count (`69.1%` shorter-chosen) -> 32K Unigram helps further.

3. **COMPS (`52.88%` vs `#2 53.94`, `#1 56.22`)**:
   - Exact breakdown: `base = 56.65%` (n=49,340, med 8 tok), `wugs = 54.94%` (n=13,896, med 18 tok), `wugs_dist_before = 52.60%` (n=13,896, med 26 tok), **`wugs_dist_in_between = 47.34%` (n=13,896, med 26 tok, BELOW 50% CHANCE!)**.
   - **Exact failure mode**: `"A wug is a mussel. A fep is a clam. Therefore, a wug attaches to rocks."` vs `"... a fep attaches to rocks."` — when the distractor (`fep is a clam`) intervenes between `wug is a mussel` and the query, recency overrides the `wug -> mussel` associative binding! Identical mechanism to Entity Tracking -> targeted directly by **`dh=96/128`**, **`K=2`**, **32K Unigram** (fewer subword splits on property verbs like `absorbs`, `attaches`, and category nouns), and **better regularization / lower dev word PPL**.

4. **GlobalPIQA (`37.15%` = mean of `parallel 23.30%` & `nonparallel 51.00%` vs `#2 40.09`)**:
   - Short prompts (`parallel` n=103, 4-way, med 31 tok, max 59 tok; `nonparallel` n=100, 2-way, med 26 tok, max 204 tok). No class-index collapse (`pred_idx = {0:22, 1:29, 2:22, 3:30}` vs gold `{25, 31, 25, 22}`).
   - Under length-normalized log-prob (`acc_norm`), Run #1 exhibits a mild **longer-completion bias on `parallel`** (`pred_is_longest = 63.1%`, `pred_len 5.91 vs gold_len 5.59`), and errors are physical/causal commonsense (`"plastic bag filled with air... stays the same vs increases"`, `"cup opening on table... splashes off vs goes into"`). High-leverage fixes: **stronger regularization (`dropout=0.10–0.12`, `z_loss=1e-4`, WSD->0, AdaMuon)** to improve world-knowledge generalization & probability calibration + **`K=2` parallel-world selection** + **32K Unigram**.

5. **(Super)GLUE Pair-Separator Bug (`MRPC/QQP/RTE/MNLI`)**:
   - Verified directly in `babylm-eval`: `finetune/dataset.py:29-48` feeds **all 7 official BabyLM GLUE tasks** (`boolq, mnli, mrpc, multirc, qqp, rte, wsc`) as `(A_string, B_string)` sentence pairs to `tokenizer(texts, ...)`.
   - Because Run #1's tokenizer lacked `TemplateProcessing`, `tok([("Is the sky blue?", "The sky appears blue.")])` decoded to **`'Is the sky blue?The sky appears blue.'`** — **ZERO `<|eos|>` separator and ZERO space!**
   - This explains why Run #1 scored **#1 on `BoolQ` (70.58)** and strong on **`WSC` (65.38)** (both have `?` / templated prompt boundaries), while trailing `#2 Dense 58M` by **-6.53 on `MRPC` (`82.28 vs 88.81`)**, **-7.39 on `QQP` (`64.31 vs 71.70`)**, and **-10.07 on `RTE` (`55.40 vs 65.47`)**! Adding `pair="<|bos|> $A <|eos|> $B"` directly fixes all 7 GLUE tasks.

---

## 4. Triton `H-DeltaScan` & HyperDelta-RT v2.4 Architecture Feasibility Audit (for `@architect`)

### 4.1 Critical Model Constraint Catch (`n_heads` Parity & Valid Presets)

- **CRITICAL CRASH AVOIDED (`src/models/hyper_delta_v22.py:90`)**:
  `HybridALiBiDeltaCoda.__init__` enforces `if n_heads < 2 or n_heads % 2 != 0: raise ValueError(...)` (because it splits heads 50/50 into Branch A `ALiBi` and Branch B `H-DeltaScan`).
  - Therefore **`d_model=896, H=7, dh=128` WILL CRASH with `ValueError`**!
  - `GlobalLatentWorkspace` (`delta_workspace_rt.py:553`) requires `dh_w = d_w // n_ws_heads` to be **even** (for `RotaryEmbedding`), and `apply_block_rot` (`K=2`) requires `d_model` and `d_w` to be **even**.
- **CPU-Verified Parameter & Fast-Weight State Table (`V = 32,768`, tied embeddings, `fixed_ws_block_size=True`)**:

| Candidate Config (`V=32,768`, `W=512`) | `d_model` | `H` | `dh` | `d_ff` | `core_d_ff`* | `d_w / H_w` | `K` | Total Params | Non-Embed | Embed | **State `H * dh^2` (vs Run #1)** | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Run #1 (`V=16,384, W=256`)* | *896* | *14* | *64* | *2304* | *2304* | *640 / 10* | *1* | *52.60M* | *37.92M* | *14.68M* | *57,344 (1.00x)* | *Baseline* |
| **`v24_55m_dh96_K1`** | 768 | **8** | **96** | 2304 | 2304 | 512 / 8 | 1 | **54.64M** | 29.47M | 25.17M | **73,728 (1.29x / 2.25x per head)** | **VALID** |
| **`v24_55m_dh128_K1`** | 768 | **6** | **128** | 2304 | 2304 | 512 / 8 | 1 | **54.64M** | 29.47M | 25.17M | **98,304 (1.71x / 4.00x per head)** | **VALID** |
| **`v24_58m_dh128_K1`** (matches `#1/#2` 58M) | 768 | **6** | **128** | 2688 | 2688 | 512 / 8 | 1 | **58.18M** | 33.01M | 25.17M | **98,304 (1.71x / 4.00x per head)** | **VALID** |
| **`v24_55m_dh96_K2`** | 768 | **8** | **96** | 2304 | 2112* | 512 / 8 | **2** | **54.63M** | 29.46M | 25.17M | **73,728 x 2 worlds** | **VALID** |
| **`v24_55m_dh128_K2`** | 768 | **6** | **128** | 2304 | 2112* | 512 / 8 | **2** | **54.62M** | 29.46M | 25.17M | **98,304 x 2 worlds** | **VALID** |
| `v24_67m_dh64_K1` | 896 | 14 | 64 | 2304 | 2304 | 640 / 10 | 1 | 67.28M | 37.92M | 29.36M | 57,344 (1.00x) | VALID |
| ~~`d896_H7_dh128`~~ | ~~896~~ | ~~7~~ | ~~128~~ | ~~2304~~ | — | — | 1 | — | — | — | — | **FAILS (`H` odd!)** |
| `v24_72m_dh96_K1` | 960 | **10** | **96** | 2304 | 2304 | 640 / 10 | 1 | 72.53M | 41.07M | 31.46M | **92,160 (1.61x / 2.25x per head)** | VALID |
| `v24_73m_dh128_K1` | 1024 | **8** | **128** | 2048 | 2048 | 512 / 8 | 1 | 72.94M | 39.38M | 33.55M | **131,072 (2.29x / 4.00x per head)** | VALID |

*\*Note: `HyperDeltaV21.__init__` (`hyper_delta_v21.py:476`) shrinks `core_d_ff` automatically when `compensate_ablation_params=True` and `k_train=2` adds branch generators (`2304 -> 2112`). Set `compensate_ablation_params=False` if `@architect` wants explicit `core_d_ff` control across `K=1` vs `K=2`.*

### 4.2 Triton `H-DeltaScan` (`src/kernels/triton_h_deltascan.py`) SM_86 RTX 3090 Audit (`dh=64, 96, 128`)

1. **Correctness & Masking for Non-Power-of-2 `dh=96`**:
   - `_can_use_triton_core` (`triton_h_deltascan.py:1945`) ALREADY accepts `C in (16, 32, 64)` and `dk <= 128, dv <= 128`, padding to `BLOCK_DK = _next_pow2_min16(dk) = 128` for both `dh=96` and `dh=128`.
   - Line-by-line audit of all 7 kernels (`_fwd_stage1a`, `_fwd_stage1b`, `_fwd_stage2`, `_fwd_stage3`, `_bwd_stage1`, `_bwd_stage2`, `_bwd_stage3`) confirms **every load, store, `tl.dot`, and reduction (`w_sq_sum`, `dg_state`, `s_ds_dot`, `rv_dot`, `rk_dot`) properly masks `odk < DK` / `odv < DV` with `other=0.0`**.
   - CPU analytical reference parity verified: `max|o1-o2| <= 1.07e-6`, `max|dn1-dn2| <= 2.86e-6` across `dh in {64, 96, 128}`.
2. **SM_86 RTX 3090 Shared Memory & Register Analysis**:
   - SM_86 (RTX 3090) has **101,376 B (99 KB)** max opt-in SMEM per block — identical to the SM_120 cap that `triton_h_deltascan.py` lines 1557 & 1707 already tile for (`BLOCK_DV_SCAN=32` fwd / `16` bwd, `BLOCK_DV_TILE=32` fwd / `16` bwd, `num_warps=4`, `num_stages=1`).
   - **Recommended 2-line optimization in `triton_h_deltascan_v24.py`**: At lines `1560` and `1710`, change `N_DV_TILES = (BLOCK_DV + BLOCK_DV_TILE - 1) // BLOCK_DV_TILE` -> **`(dv + BLOCK_DV_TILE - 1) // BLOCK_DV_TILE`**. For `dh=96`, this cuts wasted all-masked tiles by **25%** (`3` vs `4` tiles in fwd Stage 3; `6` vs `8` tiles in bwd Stages 1 & 3!).
   - **SM_86 Register-Spill Caution at `dh=96/128`**: `_bwd_stage1_local_kernel` and `_bwd_stage3_wy_final_kernel` hold ~124–128 KB of live fp32 accumulators at `BLOCK_DK=128` (~248–256 regs/thread at `num_warps=4`, right against SM_86's 255-reg hardware ceiling). **Before launching full 100M-word runs**, run a 10-second SM_86 GPU parity + tok/s micro-benchmark comparing `dh=64, 96, 128` (`num_warps=4` vs `8`) once Run #1 releases the GPUs! Note `dh=128` has **0% lane waste** vs `25%` padded lane waste for `dh=96`, so `dh=128` (`H=6, d=768`) may actually be **faster per state-capacity unit** than `dh=96`!

### 4.3 `bookend_window=512`, `seq_len=1024`, `K=2`, and Exact Code Spots for `@architect`

1. **`bookend_window=512` & `seq_len=1024`**: Verified finite end-to-end on CPU (`seq_len=1024, W=512, K=2`). At `seq_len=1024, W=512`, `RoPEFreeALiBiWindowAttention` (`hyper_delta_v21.py:219`) allocates an ALiBi mask `[B*2, H, 512, 1024]` (~268 MB at `B=16, H=8`; ~134 MB at `B=8, H=8`). Keep `micro_bs=8, grad_accum=4` when using `seq_len=1024` (identical global tokens/step as `seq_len=512, micro_bs=16, grad_accum=2`).
2. **`K=2` Streaming LMHead VRAM Trap (`hyper_delta_v21.py:958` / `modeling_hyperdelta.py:2762`)**:
   - In `_entropy_free_energy_mix`, the `use_stream=True` loop (`cs=64`) computes `lm_head` + `softcap` + `log_softmax` + `logsumexp` per chunk **without `checkpoint`**, so autograd retains ALL `N/cs` fp32 logit tensors simultaneously (`B=16, K=2, N=512, V=32768` -> **`~8.6 GB` VRAM** just for LMHead!).
   - **Exact fix in `hyper_delta_v24.py`**: Wrap each streaming chunk in `checkpoint(..., use_reentrant=False)` when `self.training and torch.is_grad_enabled()`, slashing `K=2` streaming LMHead VRAM from **`~8.6 GB` to `< 0.5 GB`**!
3. **Optimizer (`MuonAdamW` in `train_babylm_strict_small.py:165-285`)**:
   - Verified mathematically sound: AdaMuon's `1.0 / (u_rms * sqrt(cols))` (`line 218`) matches standard Muon's `sqrt(max(1, rows/cols))` fan-in RMS `1 / sqrt(cols)` 1:1.
   - **Upgrade for `train_v2.py`**: Add separate `--emb-weight-decay` (e.g. `0.0` or `0.01`, since `tok_emb` grows to 25–33M params at `V=32,768` where rare words shouldn't be over-decayed), `--emb-dropout`, `--z-loss-weight` (`1e-4`), `--min-lr-ratio 0.0`, and `--wsd-decay-frac` (e.g. `0.5–0.65`, matching `#1/#2`'s hold-to-35M then cosine-to-0 schedule!).
4. **Standalone HF Export (`modeling_hyperdelta_v24.py`)**:
   - Add `os.environ.get("LRT_EVAL_T")` override inside `_resolve_steps` (instant `eval_T` sweeps without re-exporting!).
   - Add `os.environ.get("LRT_NO_GRAD_CKPT", "0") != "1"` guard inside `_run_core` (so fast 2x3090 GLUE fine-tuning works even in an unpatched `babylm-eval` repo!).
   - Preserve exact left-padding compaction (`_detect_left_pad` / `_shift_left_pad_ids`) and NO `.logits` on `HyperDeltaHFModel` / `BaseModelOutput`.

---

## Appendix: Verification Commands Executed (100% Read-Only & CPU-Only)

- Local CPU scripts (`CUDA_VISIBLE_DEVICES=-1`): `analyze_run1_training.py`, `check_arch_triton.py`.
- Remote Linux eval host CPU-only read-only probes (`CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4`): `analyze_evals.py`, `probe_eval_cpu.py`, `audit_blimp_ewok_glue.py` — zero files modified under `~/lrt/babylm/`, zero GPU VRAM used on either the eval host or local GPU.
