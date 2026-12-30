---
license: mit
language:
  - en
library_name: transformers
pipeline_tag: text-generation
datasets:
  - BabyLM-community/babylm-eng-10M-2026
tags:
  - hyperdelta-rt
  - babylm
  - babylm-2026
  - strict-small
  - recurrent-transformer
  - linear-attention
  - deltanet
  - causal-lm
  - zero-cot
  - trust-remote-code
---

# HyperDelta-59M-BabyLM-v25-w3A (`HyperDelta-RT v2.5`, BabyLM Challenge 2026 Strict-Small `#4 Overall · #1 Pure Causal · #1 Recurrent`)

**HyperDelta-59M-BabyLM-v25-w3A** (`HyperDelta-RT v2.5`, run `w3_A_rope_L10_d576`) is a **`59.4M`-parameter** (`40.6M` non-embedding) strictly **$O(N)$-time**, **$O(1)$-state**, **pure left-to-right causal** Recurrent Transformer trained exclusively on the official BabyLM Challenge 2026 Strict-Small `10M`-word English corpus (`99,834,757 <= 100,000,000` words exposed, `9.9835` epochs, zero synthetic data, zero Chain-of-Thought). Full source code, Wave 1–6 ablation suite, compliance verifier, and campaign report live at **[github.com/ljg6861/hyperdelta-rt](https://github.com/ljg6861/hyperdelta-rt)**.

On the live **[BabyLM Challenge 2026 Strict-Small Official Leaderboard](https://huggingface.co/spaces/BabyLM-community/BabyLM-Leaderboard-2026)** (`139` entries as of 2026-12-30):
- **`#4 Overall`** by `NLP Average` (**`53.23`**) and **`41.89` Overall Avg** (ahead of both `#2` `41.75` and `#3` `40.86`)
- **`#1 Pure Left-to-Right Causal`** (`+4.24` above the official `98M GPT-2` baseline `48.99`)
- **`#1 Recurrent / O(N) / O(1)-State`** (`+0.83` above previous `#1` recurrent `#14 RecGPT-10M` `52.40`)
- **`#1 BLiMP` (`75.83`)** and **`#1 BLiMP-Supplement` (`65.65`)** across all 139 entries
- **`(Super)GLUE` `68.90`** — beating both `#1` (`68.21`) and `#2` (`68.63`)
- **`57.59` mean across the 5 non-Entity-Tracking zero-shot tasks** (within `0.11` of `#1` `57.70` and `+0.97` above `#2` `56.62`)

## Model Summary & Architecture

| Field | Value |
|---|---|
| **Architecture** | `HyperDeltaV25` (`src/models/hyper_delta_v25.py`, standalone HF `trust_remote_code=True`) |
| **Total / Non-Embedding Parameters** | `59,437,116` total / `40,562,748` non-embed (`18,874,368` tied `32,768 × 576` embeddings) |
| **Multi-Stage Recurrent Stack** | `10` unique untied layers (`1` Prelude + `8` Core looped `T = 3` → **`26` effective layers** + `1` Coda) |
| **Hybrid `O(N)` Block (`d = 576, H = 6, dh = 96`)** | `3` bounded local `RoPE (W = 512)` attention heads + `3` parallel `H-DeltaScan` fast-weight memory heads, causal depthwise conv (`k = 3`), QK-RMSNorm, SwiGLU (`d_ff = 1536`), Law #7 Lyapunov contraction gate |
| **Streaming Complexity** | Strictly `O(N)` compute, strictly `O(1)` streaming state (`~3.39M` floats independent of `N`), zero global quadratic attention |
| **Tokenizer** | `100%`-exclusive `32,768`-vocab SentencePiece Unigram trained solely on official `train_10M` (auto `<|bos|>`, sentence-pair `<|eos|>` separator, live `\n`, `Prepend("▁")` Reading prefix alignment, `0` UNK) |
| **Training Budget & Compliance** | `99,834,757 <= 100,000,000` words exposed (`9.9835 <= 10.0` epochs, `163,016,000` tokens across `4,970` steps, `seq_len = 1024`, AdaMuon + AdamW WSD cosine schedule, `EMA = 0.997`, `best_ema` selected at dev word-PPL `138.59` / BPB `1.30635` at `T = 3`) |
| **License** | MIT |

## Official BabyLM 2026 Strict-Small Leaderboard Results (`S = 1 [SCREENING]`)

### 1. Live Official Standings (Top 6 + Key Baselines)

| Rank | Model | Paradigm / Data | Overall Avg | NLP Avg | BLiMP | BLiMP Supp | EWoK | Entity Tracking | COMPS | GlobalPIQA | (Super)GLUE | Reading |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `LX-Bind-RGVG-58M` | GPT-BERT (bidirectional) + 23% synthetic | 43.06 | 54.99 | 73.36 | 64.49 | 52.92 | 28.22 | 56.22 | 41.49 | 68.21 | 2.60 |
| 2 | `BabyLM Strict-Small Dense 58M` | GPT-BERT (bidirectional), pure corpus | 41.75 | 53.68 | 71.83 | 65.10 | 52.15 | 23.99 | 53.94 | 40.09 | 68.63 | 0.00 |
| 3 | `BabySteps_MurphysLaw-10M-mixed` | GPT-BERT (bidirectional), pure corpus | 40.86 | 53.59 | 71.60 | 63.93 | 51.94 | 27.95 | 53.13 | 36.15 | 70.44 | 7.67 |
| **4** | **`HyperDelta-RT-v2.5-59M-w3A` (Ours)** | **Pure Causal `O(N)`/`O(1)` Recurrent, pure corpus** | **41.89** | **53.23** | **75.83** | **65.65** | **53.19** | **15.73** | **54.22** | **39.08** | **68.90** | **4.40** |
| 5 | `Qiushi-Engine-Principle-Guided...` | GPT-BERT (bidirectional) | 42.25 | 53.15 | 68.27 | 63.28 | 49.82 | 29.40 | 52.16 | 40.05 | 69.05 | 8.20 |
| 14 | `RecGPT-10M (34M)` | Previous `#1` Recurrent | — | 52.40 | 73.11 | 61.73 | 52.62 | 16.59 | 55.43 | 40.68 | 66.64 | 6.92 |
| 64 | `Official GPT-2 Baseline (98M)` | Pure Causal Transformer | — | 48.99 | 65.23 | 57.25 | 50.63 | 19.10 | 51.81 | 35.09 | 63.80 | 5.63 |

### 2. Full Subtask Breakdown (`full_eval_summary.json`)

- **Zero-Shot 6-Task Mean (`50.62`):** `BLiMP = 75.83` (`67/67`), `BLiMP-Supp = 65.65` (`5/5`), `EWoK = 53.19` (`11/11`), `Entity Tracking = 15.73` (`18/18`), `COMPS = 54.22` (`4/4`), `GlobalPIQA = 39.08` (`parallel = 28.16`, `nonparallel = 50.00`).
- **(Super)GLUE (`68.90`, `7/7`):** `BoolQ = 68.38`, `MNLI = 60.74`, `MRPC = 85.23`, `MultiRC = 65.43`, `QQP = 71.64`, `RTE = 65.47`, `WSC = 65.38`.
- **Reading (`4.40`):** `Eye-Tracking = 5.60`, `Self-Paced Reading (SPR) = 3.20`.

## Quickstart Usage (`transformers`, Standalone `trust_remote_code=True`)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "firstStep-forMan/HyperDelta-59M-BabyLM-v25-w3A"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).eval()
ids = model.generate(tok("The little girl opened the box and", return_tensors="pt").input_ids, max_new_tokens=32)
print(tok.decode(ids[0], skip_special_tokens=True))
```

You can also sweep the silent latent recurrence depth at inference time via `model(input_ids, num_steps=T)` or the `LRT_EVAL_T=1|2|3` environment variable (default `T = 3`).

## Limitations & Scientific Disclosures

- **Single-Seed Screening (`S = 1 [SCREENING]`):** Trained on a single seed (`s = 42`) under the strict BabyLM `10M`-word / `100M`-word-exposure budget; not instruction-tuned or safety-aligned for chat.
- **Pure-Causal vs. Bidirectional `GPT-BERT` Entity Tracking Gap:** All models ranked `#1–#3` and `#5–#8` use bidirectional MLM/MNTP (`GPT-BERT`), providing a `+8 to +13` pt structural advantage on `Entity Tracking` (`24.0–29.4` vs `15.7–20.1` for pure left-to-right causal models).
- **Perplexity-vs-Entity-Tracking Inversion (`RoPE` vs `ALiBi`):** Across 9 controlled Wave 1–6 runs, `RoPE (W = 512)` achieved lower dev word-PPL (`135.6–138.6`) and higher overall `NLP Average` (`53.23`), while directional `ALiBi` runs achieved substantially higher pure-causal `Entity Tracking` (`18.54–20.05`, peaking at `w2_A = 20.05`, `#1` pure causal ET) at higher dev word-PPL (`141–155`). See [`results/babylm_2026_v2/BABYLM_2026_V2_FINAL_REPORT.md`](https://github.com/ljg6861/hyperdelta-rt/blob/main/results/babylm_2026_v2/BABYLM_2026_V2_FINAL_REPORT.md) for the complete Wave 1–6 ablation ledger.
