# BabyLM Challenge 2026 (Strict-Small Track) — Official Rules, Scoring Formulas & Live Leaderboard Targets

> **Independent Verification Audit by `@verifier`**  
> **Primary Sources Verified Verbatim:**
> 1. **BabyLM 2026 Call for Papers**: Choshen et al. (2026), *"BabyLM Turns 4: Call for Papers for the 2026 BabyLM Workshop"*, [`arXiv:2602.20092v1`](https://arxiv.org/abs/2602.20092v1) (full LaTeX source inspected).
> 2. **Official BabyLM 2026 Website**: [`https://babylm.github.io/`](https://babylm.github.io/) (`index.html`, `guidelines.html`, `faqs.html`).
> 3. **Official Live Leaderboard Code & Data**: HuggingFace Space [`BabyLM-community/BabyLM-Leaderboard-2026`](https://huggingface.co/spaces/BabyLM-community/BabyLM-Leaderboard-2026) (`src/about.py`, `src/display/utils.py`, `src/leaderboard/read_evals.py`, `src/submission/check_validity.py`, `src/submission/eval_submission.py`, `src/submission/submit.py`, `app.py`, plus live 138-entry Strict-Small standings snapshot).
> 4. **Official Evaluation Pipeline (`babylm-eval/strict`)**: `~/lrt/babylm/babylm-eval/strict/` on the Linux eval host (`scripts/collate_preds.sh`, `evaluation_pipeline/collate_preds.py`, `sentence_zero_shot/{run,read_files,compute_results}.py`, `reading/{run,evaluation_functions}.py`, `finetune/{run,trainer,classifier_model}.py`).

---

## 1. Strict-Small Track Legality & Rule Matrix

| Topic | Official BabyLM 2026 Strict-Small Rule (Verbatim Citation) | Legal? | Verifier Gate / Policy for HyperDelta-RT v2 |
|---|---|---|---|
| **Unique Training Corpus Size** | `<= 10,000,000` whitespace-separated words (`arXiv:2602.20092v1` §4.1: *"trained on a corpus of ... 10M words or less (in Strict-Small)"*). Official detoxified corpus (`BabyLM-community/BabyLM-2026-Strict-Small`) OR custom corpus with a datasheet. | **Required** | **Pure Official Corpus Only**: Train 100% on `~/lrt/babylm/data/train_10M/` (exact 10,000,000 words, SHA-256 verified below). Zero external text, zero teacher rewrites, zero `dev` leakage. |
| **Total Word Exposure / Epoch Cap** | `<= 100,000,000` whitespace-separated words exposed counting repetitions (`arXiv:2602.20092v1` §4.2: *"after at most 100M words for the Strict-Small track ... In most cases, this will mean after 10 epochs on the standard BabyLM corpora. However, because what counts as an epoch may differ across submissions, we instead quantify training by the number of whitespace-separated input words."*). Intro bullet 2 & `babylm.github.io`: *"may not conduct more than 10 epochs over their training data"*. | **Hard Cap** | **Ironclad Accounting**: Charge ALL **`seq_len + 1`** tokens per packed block: `words_exposed = ceil(blocks_seen * (seq_len + 1) * N_words / N_tokens) <= 100,000,000` AND `hard_max_epochs <= 10` AND `legal_cap_ok == True` before every step. |
| **Parameter / Compute / Hyperparameter Limits** | **NO hard limits** (`babylm.github.io/faqs.html`: *"Are there any limits on hyperparameters or model scale? No. We may consider parameter efficiency and training efficiency when awarding outstanding paper awards, but we do not impose any hard limits."* `arXiv:2602.20092v1` §4.2: *"We have not chosen to restrict the amount of compute."*). | **Unrestricted** | Target ~55–68M total params (matching #1/#2 at 58M) while strictly obeying our internal research invariants: **O(N) compute, O(1) streaming state, zero-CoT**. |
| **Custom Tokenizer (32K Unigram / BPE)** | **100% LEGAL** if trained exclusively on the `<= 10M`-word pool (`arXiv:2602.20092v1` §6 FAQ: *"one can train on the same text, both a tokenizer, a parser, an LM, etc. ... the sum of all text seen by all training can not surpass the amount of text allowed."*). Both `#1` and `#2` use 32,768 Unigram trained on the 10M pool. | **LEGAL** | Train 32,768 Unigram strictly on `train_10M/` ONLY (ZERO `dev`, ZERO external corpora). Record SHA-256 of all 6 input files in `provenance.json`. |
| **Curriculum Ordering** | **100% LEGAL** (`arXiv:2602.20092v1` §6 FAQ: *"Any training objective/regime is permitted as long as the data restrictions are followed."* `"Curriculum learning"` is an official submission tag in `app.py`). | **LEGAL** | **100% Legal** for domain ordering (`childes` + `simple_wiki` -> dialogue -> `gutenberg`), shifting chunk offsets per epoch, progressive `seq_len`, or corpus-internal heuristics (length, TTR, `train_10M` word frequency, self-loss). **BANNED**: off-the-shelf external POS taggers / parsers / readability LMs trained outside the 10M budget! |
| **Multi-Epoch File Weighting (`per_file > 10x` vs `<= 10x`)** | **Subtle nuance**: §4.2 defines the formal competition metric as total exposed whitespace words `<= 100M` (and allows custom `<= 10M` datasets, e.g., `#5 Qiushi` used 9 epochs / 86M words; `submit.py` does not enforce a programmatic `epochs <= 10` check). **HOWEVER**, Intro bullet 2 & `index.html` also say *"may not conduct more than 10 epochs over their training data"*, and §4.2 Motivation cautions against heavy repetition. | **Conditional** | **Verifier Gold-Standard Policy (RECOMMENDED DEFAULT)**: Enforce **BOTH** `total_words_exposed <= 100,000,000` **AND** `per_file_exposure <= 10.0x` (every file/document seen at most 10 times; curriculum varies ordering/pacing across epochs 1..10 without exceeding 10x on any file!). Downweighting a file (`< 10x`) while keeping others `<= 10x` is also 100% bulletproof (`100M` is an upper bound). Upweighting a file `> 10x` (while total `<= 100M`) is technically permissible under §4.2's literal word-exposure count if disclosed as a non-uniform mixture, but carries reviewer risk under the Intro's "10 epochs" wording — **avoid `> 10x` per file unless an ablation proves > +0.5 NLP Avg gain**. |
| **EMA / Weight Averaging / Self-Distillation** | **100% LEGAL** (`arXiv:2602.20092v1` §6 FAQ: *"Any training objective/regime is permitted"*). External teacher distillation is **BANNED** (§4.1: *"distillation is not allowed: The external model's tokenizer, weights, hidden states, or output distribution cannot be revealed"*), **but** self-distillation from our own model/EMA trained inside the 10M budget is 100% legal! `#3 BabySteps` used tail weight averaging of the final 20%. | **LEGAL** | EMA (`0.995–0.9995`), tail weight averaging, and closed-system self-distillation are 100% legal. |
| **Multi-Pass / Recurrent Test-Time Compute (`T_eval`, `K_eval`)** | **100% LEGAL** (§4.2 explicitly places no compute cap; `#13 RecGPT-10M` runs 16 recursive iterations; `#1 LX-Bind` runs a second inference pass). | **LEGAL** | 100% legal under BabyLM rules AND compliant with our internal O(N), O(1)-state, zero-CoT constraints (fixed constant `T_eval`, `K_eval`, no token generation/CoT). |
| **Regularization & Optimization (`dropout`, `emb_dropout`, `z-loss`, `AdaMuon`, `WSD`)** | **100% LEGAL** (no hyperparameter restrictions; `#1`, `#2`, `#3` all use AdaMuon + WSD-style warmup-stable-decay schedules). | **LEGAL** | All standard optimization & regularization techniques are 100% legal. |
| **`T_eval` & Hyperparameter Selection** | `babylm.github.io/faqs.html`: *"Are we allowed to evaluate our model on outside benchmarks and use these results to select our model's hyperparameters? Yes."* | **LEGAL** | **Strict Scientific Discipline**: Select `T_eval`, checkpoint (`best_ema` vs `final_ema`), and architecture hyperparameters strictly using held-out **`BabyLM-dev` word-level PPL** (zero peeking at evaluation targets!). |
| **Intermediate Checkpoints (Challenge Eligibility)** | Required for official Challenge track submission & AoA (`arXiv:2602.20092v1` §4.2, `babylm-eval/strict/README.md`): **19 checkpoints** for Strict-Small: `chck_1M..chck_9M` (every 1M words) and `chck_10M..chck_100M` (every 10M words). Note: `check_validity.py` allows omitting `fast_eval_results` / `aoa` for leaderboard display (scored as 0; `#1` and `#2` omitted AoA), but official Challenge entries require all 19 milestones. | **Required for Challenge** | Always save all 19 official milestone checkpoints (`--save-milestones`) on final submission candidate runs! |

### Official `BabyLM-2026-Strict-Small` (`train_10M/`) Canonical SHA-256 Registry

Verified from `~/lrt/babylm/data_manifest.json` on the Linux eval host (exact sum = **10,000,000 whitespace words**):

| File | Whitespace Words | Share (%) | Lines | Bytes | Canonical SHA-256 |
|---|---:|---:|---:|---:|---|
| `childes.train.txt` | 2,841,101 | 28.41% | 531,305 | 15,159,891 | `c898c0a44f4380ce7a66766acd01e70eebbbd9410a1701ddf89452ea6f5aea45` |
| `gutenberg.train.txt` | 2,557,721 | 25.58% | 59,934 | 14,031,163 | `4ddcf5774a7947293ceb56dc76774f553b534231e7ac636c071559229cf2cb9b` |
| `open_subtitles.train.txt` | 2,282,877 | 22.83% | 386,046 | 12,159,704 | `9b21adecf57dd97f611d9442a2f993d2f843278eb24fc98f4165322c1ba5670a` |
| `simple_wiki.train.txt` | 1,531,437 | 15.31% | 58,709 | 8,861,946 | `0ac614aa069ea3908c07c9755bf80bb500d4cee15cd972e9f93cccf89639e9a7` |
| `bnc_spoken.train.txt` | 762,073 | 7.62% | 65,220 | 4,064,608 | `8f3042f4104cf356052fda784682d8e8170fd1fd8c795a1c3e172f9eb2ebfa3c` |
| `switchboard.train.txt` | 24,791 | 0.25% | 2,892 | 122,528 | `89c99649777be2f76f5054e9f1aa364b7e1a62844e219fe810205be6d99399b5` |
| **TOTAL (`train_10M`)** | **10,000,000** | **100.00%** | **1,104,106** | **54,399,840** | All 6 verified |

---

## 2. Official Scoring Formulas & Submission Verification (`babylm-eval/strict` + Leaderboard Server)

### 2.1 Exact Aggregate Formulas (from `src/leaderboard/read_evals.py` lines 318–326)

```text
NLP Average        = (BLiMP + BLiMP_Supplement + EWoK + Entity_Tracking + COMPS + GlobalPIQA + (Super)GLUE) / 7
Human-like Average = (Reading + AoA) / 2
Overall Average    = (BLiMP + BLiMP_Supplement + EWoK + Entity_Tracking + COMPS + GlobalPIQA + (Super)GLUE + Reading + AoA) / 9
```
Missing tasks or subtasks are scored as **`0.0`** (fixed denominators `7`, `2`, `9`). Every task score is expressed in `[0, 100]` (`mean(subtask_scores) * 100`).

### 2.2 Per-Task Exact Sub-Metrics & Example Counts

| # | Benchmark | Submission Key | Subtasks & Weighting | Exact Metric | Total Examples |
|---|---|---|---|---|---:|
| 1 | **BLiMP** | `blimp` | Unweighted mean of **67** linguistic minimal-pair phenomena (`adjunct_island` .. `wh_vs_that_with_gap_long_distance`) | Exact-match accuracy (higher sentence log-prob) | 60,095 (681–986 each) |
| 2 | **BLiMP Supplement** | `blimp_supplement` | Unweighted mean of **5** subtasks: `hypernym` (842), `qa_congruence_easy` (64), `qa_congruence_tricky` (165), `subject_aux_inversion` (3,867), `turn_taking` (280) | Exact-match accuracy | 5,218 |
| 3 | **EWoK** | `ewok` | Unweighted mean of **11** world-knowledge domains (`agent-properties` .. `spatial-relations`) | Exact-match accuracy (conditional completion log-prob) | 7,618 |
| 4 | **Entity Tracking** | **`entity_tracking_filtered`** | Unweighted mean of **18** `(split, num_ops)` subtasks: `{regular, ambiref, move_contents} x {0..5}_ops` | Exact-match accuracy **after filtering out all items where any option contains `"nothing"`** | 6,883 filtered |
| 5 | **COMPS** | `comps` | Unweighted mean of **4** subtasks: `base` (49,340), `wugs` (13,896), `wugs_dist_before` (13,896), `wugs_dist_in_between` (13,896) | Exact-match accuracy | 91,028 |
| 6 | **GlobalPIQA** | `global_piqa_parallel` & `global_piqa_nonparallel` | `0.5 * (parallel_acc + nonparallel_acc)` (keyed by `example_id`; 4 choices for parallel, 2 for nonparallel) | Length-normalized conditional log-prob accuracy (`acc_norm`) | 103 + 100 = 203 |
| 7 | **(Super)GLUE** | `glue` | Unweighted mean of **7** fine-tuned tasks: `boolq` (1,635, **acc**), `mnli` (4,908, **acc**), `mrpc` (204, **F1**), `multirc` (2,424, **acc**), `qqp` (20,215, **F1**), `rte` (139, **acc**), `wsc` (52, **acc**) | **Binary F1** (pos=1) for `mrpc` & `qqp`; **Accuracy** for `boolq`, `mnli`, `multirc`, `rte`, `wsc` | 29,577 val (MNLI/QQP train subsampled to 10k) |
| H1 | **Reading** | `reading` | `0.5 * (rt + spr) * 100` across `1,726` words in `reading_data.csv` | **Delta % unexplained variance (`(R2_model - R2_base) / (1 - R2_base) * 100`)** via OLS | 1,726 |
| H2 | **AoA** | `aoa` + `aoa_surprisals` | Across 19 Strict-Small checkpoints (`chck_1M..100M`), 8,005 datapoints/ckpt | Negated MSE / CDI alignment (zeroed if `aoa_surprisals` absent!) | 19 x 8,005 |

### 2.3 Critical Implementation Details & Traps Verified in Official Code

1. **`entity_tracking_filtered` Gate (CRITICAL!)**:
   - In `evaluation_pipeline/sentence_zero_shot/read_files.py`, `decode_entity_tracking` drops every item where `any("nothing" in opt for opt in options)`.
   - `evaluation_pipeline/collate_preds.py` stores the filtered predictions under top-level key **`"entity_tracking_filtered"`**.
   - On the leaderboard server (`eval_submission.py` & `read_evals.py`), `processed_results_dict['entity_tracking_filtered'] = bool(results_dict.get('entity_tracking_filtered'))`, and if that flag is falsy, **`results["entity_tracking"]` is forcibly zeroed to `0.0`**! Always collate with the updated 2026 `collate_preds.py` and verify `"entity_tracking_filtered"` is non-null.
   - Note also a subtle local vs server weighting check: `sentence_zero_shot/run.py` averages across the 3 splits (`regular`, `ambiref`, `move_contents`) where each split averages its 6 `ops` buckets (which is mathematically identical to the unweighted mean of all 18 subtasks in `eval_submission.py` since every split has exactly 6 `ops` buckets!).
2. **`(Super)GLUE` Fine-Tuning & `AutoModel` No-`.logits` Contract**:
   - Official `scripts/eval_finetuning.sh` runs causal decoders with `--padding_side left --take_final`, `seq_len=512`, `lr=3e-5`, `seed=42`, `bsz=32` (`bsz=16` for `boolq` & `multirc`), `10` epochs (`30` epochs for `wsc`), cosine LR with 6% warmup & `min_factor=0.1`.
   - `evaluation_pipeline/finetune/classifier_model.py` loads `AutoModel.from_pretrained(..., trust_remote_code=True)` and checks **`if hasattr(output_transformer, "logits"): encoding = output_transformer.logits`** BEFORE checking `last_hidden_state`! Therefore, `AutoModel` and its output MUST **NEVER** expose `.logits` (otherwise `[B, N, V]` is passed to `Linear(hidden_size, num_labels)` and crashes!).
   - Because `--padding_side left --take_final` pools `encoding[:, -1]` on left-padded batches, exact **left-padding invariance (`max_abs_diff <= 1e-4`)** across all lengths is mandatory!
   - On the eval host, `trainer.py` has been cleanly instrumented with `LRT_NO_GRAD_CKPT=1` (disables gradient checkpointing during fine-tuning for ~2x speedup, using < 10 GB of 24 GB VRAM) and `LRT_EVAL_DP=1` (enables 2-GPU `nn.DataParallel` when `CUDA_VISIBLE_DEVICES=0,1`!).
3. **`Reading` Scoring (`reading/run.py` & `evaluation_functions.py`)**:
   - Eye-tracking (`rt`): Mean of `(R2_model - R2_base) / (1 - R2_base)` over 4 DVs (`RTfirstfix`, `RTfirstpass`, `RTgopast`, `RTrightbound`), where baseline OLS is `dv ~ Subtlex_log10 + length + context_length + pairwise interactions`, and predictive model adds `+ pred` (`-log P(word | item)`).
   - Self-paced reading (`spr`): `(R2_model - R2_base) / (1 - R2_base)` on `self_paced_reading_time` where baseline OLS ALREADY includes `prev_length`, `prev_pred`, and all pairwise interactions, and predictive model adds `+ pred`.
   - **Important `get_p2` whitespace/tokenization detail**: `reading_data.csv` passes `sentence = "Arthur placed"` (no trailing space) and `word = "the"` (no leading space!) to `get_p2(sentence, word, model, tokenizer)`, which calls `tokenizer(sentence)` and looks up `target = tokenizer(word, add_special_tokens=False)["input_ids"]`. Any tokenizer that expects a leading space token (`Ġthe`) when encoding `"the"` without `add_prefix_space=True` (or appends `<|eos|>` to `tokenizer(sentence)`) will score the wrong token ID and collapse `Reading` to ~0.0–0.3!
4. **`collate_preds.sh` & `check_validity.py` Requirements**:
   - `python -m evaluation_pipeline.collate_preds --model_path_or_name <MODEL> --backend causal --track strict-small --results_dir <ISOLATED_RESULTS_DIR> [--fast]` writes `<results_dir>/<model_stem>/all_full_preds_and_fast_scores_causal.json`.
   - `check_validity.py` validates exact example counts for every present subtask (`BLiMP` 67 subtasks, `BLiMP-Supp` 5, `EWoK` 11, `Entity Tracking` 18 filtered, `COMPS` 4, `GlobalPIQA` 103 + 100 keyed by `example_id`, `GLUE` 7 tasks with `int` preds, `Reading` 1,726 with `float` preds, optional `fast_eval_results` up to 19 checkpoints & `aoa` 8,005/ckpt).
   - Note: `submit.py` does **not** block `trust_remote_code=True` models — it validates predictions via `is_valid_predictions` and scores them server-side via `evaluate_submission`.

---

## 3. Live BabyLM 2026 Strict-Small Leaderboard Targets (138 Entries Snapshot)

### 3.1 Main 7-Task NLP Average & Reading Breakdown

| Rank | Model | Params | Corpus / Data | Tokenizer | Optimizer | **NLP Avg** | BLiMP | BLiMP-Supp | EWoK | Entity Track | COMPS | GlobalPIQA | (Super)GLUE | Reading |
|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **LX-Bind-RGVG-58M** | 58M | Official + 23% Qwen3-8B rewrites | Unigram 32,768 | AdaMuon + AdamW | **54.99** | 73.36 | 64.49 | 52.92 | 28.22 | 56.22 | 41.49 | 68.21 | 2.60 |
| **#2** | **BabyLM Strict-Small Dense 58M** | 58M | **Pure Official 10M** | Unigram 32,768 | AdaMuon + AdamW | **53.68** | 71.83 | 65.10 | 52.15 | 23.99 | 53.94 | 40.09 | 68.63 | 0.00 |
| **#3** | **BabySteps_MurphysLaw-10M-mixed** | ~30M | **Pure Official 10M** | BPE 16,384 | AdaMuon | **53.59** | 71.60 | 63.93 | 51.94 | 27.95 | 53.13 | 36.15 | 70.44 | 7.67 |
| #4 | Qiushi-Engine-Principle-Guided-Frontier | 36M | Custom + Qwen rewrites | BPE 16,384 | AdamW | **53.15** | 68.27 | 63.28 | 49.82 | 29.40 | 52.16 | 40.05 | 69.05 | 8.20 |
| #5 | Qiushi-BabyLM-36M-Strict-Small-v4 | 36M | Custom + Qwen3.5-9B views | BPE 16,384 | AdamW | **52.99** | 68.52 | 63.64 | 50.02 | 28.32 | 52.05 | 38.56 | 69.82 | 8.17 |
| #10 | BabyLM Dense Baseline 47M | 47M | Pure Official 10M (8 ep) | Unigram 32,768 | AdaMuon + AdamW | **52.78** | 71.83 | 62.74 | 52.87 | 19.89 | 53.03 | 44.50 | 64.56 | 0.00 |
| #13 | **RecGPT-10M** (Recursive 16x) | 34M | 33% BabyLM + 67% ClimbMix | BPE 32,768 | Aurora + AdamW | **52.40** | 73.11 | 61.73 | 52.62 | 16.59 | 55.43 | 40.68 | 66.64 | 6.92 |
| #59 | BabyLM-2026-Baseline-Interaction | — | Official 10M + SimPO | BPE 16,384 | AdamW | **49.04** | 63.07 | 58.13 | 51.45 | 19.62 | 51.29 | 36.14 | 63.62 | 5.10 |
| #63 | **BabyLM-2026-Baseline-GPT2-Strict-Small** | 98M | Pure Official 10M | BPE 16,384 | AdamW | **48.99** | 65.23 | 57.25 | 50.63 | 19.10 | 51.81 | 35.09 | 63.80 | 5.63 |
| **Run #1** | **`hdv23_52m_muon` (HyperDelta-RT v2.3, `T=16`)** *(cancelled at 6/7 GLUE)* | **52.6M** | **Pure Official 10M** | BPE 16,384 | Muon + AdamW | **~52.0–52.1*** | **74.50** | 61.43 | **54.17** | 19.14 | 52.88 | 37.15 | *6/7 done* *(6/7 avg: 64.84)* | 0.28 |

*\*Run #1 Note (final before cancellation for Wave 1): Word-Level Dev PPL = **152.35** (raw BPB **1.3312** at `best_ema_step_3750`, `T=16`). All 6 zero-shot tasks complete (6-task zero-shot mean = **49.88**, vs `#13 RecGPT-10M` 50.03, `#3 BabySteps` 50.78, `#2 Dense 58M` 51.18, `#1 LX-Bind` 52.78). On (Super)GLUE, 6/7 finished (`BoolQ=70.58, MNLI=51.06, MRPC=82.28, QQP=64.31, RTE=55.40, WSC=65.38`; MultiRC cancelled at ~13% to free the eval GPUs for v2 Wave 1). With typical MultiRC `~65–67`, Run #1's projected GLUE is `~64.9–65.2` and final 7-task NLP Average is **~52.02–52.06**.*

### 3.2 (Super)GLUE 7-Subtask & Reading Sub-Metric Breakdown

| Model | **(Super)GLUE Avg** | BoolQ (acc) | MNLI (acc) | MRPC (F1) | MultiRC (acc) | QQP (F1) | RTE (acc) | WSC (acc) | **Reading Avg** | SPR | Eye Track |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1 LX-Bind-RGVG-58M** | 68.21 | 68.62 | 58.41 | 88.74 | 67.41 | 71.57 | 61.15 | 61.54 | 2.60 | 1.69 | 3.51 |
| **#2 Dense 58M** | 68.63 | 70.03 | 58.39 | 88.81 | 64.48 | 71.70 | 65.47 | 61.54 | 0.00 | 0.00 | 0.00 |
| **#3 BabySteps** | **70.44** | 70.34 | 60.19 | 90.85 | 66.67 | 72.99 | 64.75 | 67.31 | 7.67 | 4.87 | 10.47 |
| #4 Qiushi-Frontier | 69.05 | 67.95 | 60.59 | 88.28 | 68.15 | 71.59 | 63.31 | 63.46 | **8.20** | 5.71 | 10.69 |
| #13 RecGPT-10M | 66.64 | 67.22 | 58.64 | 84.07 | 63.57 | 69.55 | 61.87 | 61.54 | 6.92 | 4.49 | 9.35 |
| #63 GPT-2 Baseline | 63.80 | 67.71 | 49.84 | 81.37 | 65.76 | 61.67 | 56.83 | 63.46 | 5.63 | 1.64 | 9.63 |
| **Run #1 `hdv23_52m_muon`** | *~65.0** | **70.58** | 51.06 | 82.28 | *cancelled* | 64.31 | 55.40 | 65.38 | 0.28 | 0.07 | 0.48 |

### 3.3 Key Recipe Insights from Live Top-3 Metadata

1. **#1 (`LX-Bind-RGVG-58M`, 54.99) & #2 (`Dense 58M`, 53.68)**:
   - Both use **58M params**, **32,768 Unigram tokenizer**, **AdaMuon** (`peak LR 0.0045` on hidden matrices) + **AdamW** (`peak LR 0.0015` on tied embeddings/norms), **WSD-cosine schedule** (linear warmup 1.6M words -> constant hold to 35M words -> **cosine decay to ZERO at 100M words**!), `batch_size = 16,384` tokens, `seq_len = 512`, 10 epochs.
   - Notably, `#2 Dense 58M` uses **pure official Strict-Small corpus (zero synthetic rewrites!)** and still hits **53.68** — proving **>= 53.60+ is achievable on 100% pure official data**!
2. **#3 (`BabySteps_MurphysLaw-10M-mixed`, 53.59)**:
   - Uses **AdaMuon** + **WSD-style two-phase decay** + **tail weight averaging of final 20% of training** + **pure official Strict-Small corpus**.
3. **HyperDelta-RT Run #1 Strengths vs Exact Gap to Top-3**:
   - **Already #1 in the entire 138-entry leaderboard on BOTH `BLiMP` (74.50 vs #1 73.36) AND `EWoK` (54.17 vs #1 52.92)!**
   - **Exact Gaps Holding Back NLP Average** (total gap from ~52.1 to `>= 53.70` is only **`+1.60` NLP Avg** = **`+11.2` total task points across 7 tasks**!):
     * `Entity Tracking`: **19.14** vs `#2 23.99` / `#3 27.95` / `#1 28.22` -> **`+5 to +9` pts opportunity** (alone worth **+0.7 to +1.3 NLP Avg**!)
     * `BLiMP Supplement`: **61.43** vs `#2 65.10` / `#1 64.49` -> **`+3.0 to +3.7` pts opportunity** (+0.45 NLP Avg)
     * `GlobalPIQA`: **37.15** (parallel=23.30, nonparallel=51.00) vs `#2 40.09` / `#1 41.49` -> **`+2.9 to +4.3` pts opportunity** (+0.45 NLP Avg)
     * `(Super)GLUE`: ~65.0 vs `#2 68.63` / `#3 70.44` -> **`+3.5 to +5.0` pts opportunity** (+0.55 NLP Avg; especially MRPC 82.3->88+, QQP 64.3->71+, RTE 55.4->63+, MNLI!)
     * `COMPS`: **52.88** vs `#2 53.94` / `#1 56.22` -> **`+1.5 to +3.0` pts opportunity** (+0.25 NLP Avg)
     * `Reading`: **0.28** vs `#3 7.67` -> fixing tokenizer whitespace/BOS alignment recovers **+5 to +8 Reading pts** (critical for `Overall Average` and cognitive validity!).

---

## 4. Verification Checklist Before Submitting Any v2 Checkpoint

Every candidate v2 run MUST pass `experiments/babylm_v2/eval/verify_compliance.py` with exit code `0`:
1. **Budget & Manifest Gate**: `words_exposed <= 100,000,000` (verified with `seq_len + 1` tokens/block), `epoch <= 10.0`, `per_file_epochs <= 10.0`, `legal_cap_ok == True`, zero `dev` contamination.
2. **Tokenizer Provenance Gate**: All 6 `train_10M/` SHA-256 hashes match the canonical table above; zero external/dev sources; clean `.eval_venv` `AutoTokenizer` loading & `reading` whitespace check.
3. **Architecture Compliance Gate**: Strictly causal `O(N)` compute, finite constant `bookend_window <= 512`, `O(1)` streaming state, zero-CoT.
4. **Isolated `python -I` HF Export Gate**: Zero repo imports; `AutoModel` & output have NO `.logits`; `AutoModelForCausalLM` returns finite `.logits`; left-pad invariance `max_abs_diff <= 1e-4` across `N in {1, 7, 31, 32, 33, 64, 128, 256}` and pad counts `{1, 5, 32, 64}`; zero-shot & `reading` smoke checks finite.
5. **Submission JSON Audit**: Official `collate_preds.py` + `check_validity.py` rules pass 100% (`entity_tracking_filtered` present, exact counts/types on all subtasks) and official 7-task `NLP Average >= 53.60`.
