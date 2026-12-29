---
license: mit
language:
  - en
library_name: pytorch
pipeline_tag: other
datasets:
  - sapientinc/sudoku-extreme
tags:
  - hyperdelta-rt
  - recurrent-transformer
  - latent-reasoning
  - zero-cot
  - sudoku-extreme
  - constraint-satisfaction
  - test-time-compute
  - adaptive-halting
  - self-play
---

# HyperDelta-7.2M-Sudoku (`HyperDelta-RT v2.3`, 2D Alternating Scan + Latent AlphaZero Bounded RSI)

![Figure 8: Latent AlphaZero Bounded RSI on Sudoku-Extreme](fig8_latent_alphazero_rsi.png)

**HyperDelta-7.2M-Sudoku** is a **`7.20M`-parameter** pure-latent Recurrent Transformer (`0` Chain-of-Thought tokens, `0` test-time Sudoku rules) trained on `sapientinc/sudoku-extreme`. Full source code, 1-command reproduction script (`scripts/reproduce_sudoku_sota.py`), and arXiv preprint live at **[github.com/ljg6861/hyperdelta-rt](https://github.com/ljg6861/hyperdelta-rt)**:

- **Strict `1,000`-Labeled Regime (Round 0):** Solves **`74.98%`** (`7,498 / 10,000`, `100%` 27-unit valid, `avg_T = 111.0`, `824.4 GF`) on the official full-CSV `N = 10,000` test slice (`e364f44834c2`) — outperforming **`HRM (27M: 55.0%)` by `+19.98 pp` with `3.75×` fewer parameters**.
- **Latent AlphaZero Bounded RSI (`Round 0 → Round 6`, Zero Extra Human Labels, Zero Test Rules):** Distilling `23,948` self-solved unlabeled puzzles (verified 27-unit valid during training ONLY; `0` exact / `0` $D_4$+digit / `0` solved-grid isomorphism overlap vs all protected splits and all `422,786` rows of `test.csv`) + smooth `id_val_loss` consolidation pushes the exact same `7.20M` model to **`91.50%` (`9,150 / 10,000`, `100%` 27-unit valid, `avg_T = 68.39`, `507.7 GF`)** — **`+16.52 pp` over Round 0 while using `1.62×` FEWER FLOPs (`-38.4%` fewer thinking loops!)**, surpassing **`TRM 7M (87.4%)` at just `K = 4` (`88.58%`)** and breaking `90%` at `K = 8` (`90.12%`).

## Model Summary & Architecture

| Field | Value |
|---|---|
| **Architecture** | `HyperDeltaV23` with 0-Param **2D Dual-Axis Alternating Row/Column Scan** (`grid_2d_hw = (9, 9)`) |
| **Parameters** | `7,199,404` non-embed / `7,203,628` total (`d=384, H=8, d_ff=1024, d_w=288, H_w=6, M=20, W_loc=96`) |
| **Round 0 Base Setup** | `1,000` `train.csv` puzzles (`[AUG]` train-only Sudoku group), `EMA = 0.999`, `N_sup = 8 × T_cyc = 4` carry-forward latent deep supervision (`0` CoT), strict `id_val` (`N=500`) selection |
| **RSI Consolidation Setup** | `1,000` labeled + `23,948` zero-label self-play puzzles (`train.csv` rows `>= 7,001`, `answer_column_read = False`, `0` overlap vs all `422,786` `test.csv` rows), `10k` DDP steps (`lr = 1.5e-4 -> 1.0e-5`, `id_val_loss` selection at `step = 8,000`) |
| **Best Checkpoint Artifact** | `consolidation_best.pt` (`sha256 = 1ee1797aabe3ed56`, `27.52 MiB`, `EMA = 0.999` weights — **`91.50%`** `N=10,000`) |
| **Round 0 Anchor Artifact** | `round0_strict1k_base_best.pt` (`sha256 = 8c2914e20ddbc753`, `137.63 MiB` — **`74.98%`** strict `1k` base) |
| **License** | MIT |

## Audited `sapientinc/sudoku-extreme` Leaderboard (`S = 1 [SCREENING, AUG]`, `0` CoT, `0` Test Rules)

All puzzles verified `0%` exact, canonical digit-relabeling, and `D_4` overlap against `train` and `id_val`; every solved puzzle passes `100%` 27-unit Sudoku validity (`valid_27unit_rate == exact_match`).

### 1. Official Full-CSV `N = 10,000` Evaluation (`split_hash = e364f44834c2`, `44.92%` Hard `r20+`)

100% unsupervised adaptive halting (`dT = 16`, `T_max = 256`, `min_cell_prob >= 0.98`, 2 consecutive unchanged `argmax` boards — **zero Sudoku-rule checking, zero label peeking**):

| Model / Regime & Inference Config | Whole-Grid `81/81` EM | `r0` (0 bt) | `r1–19` (Med) | `r20+` (Extreme) | Avg `T` (`r0 / r1-19 / r20+`) | Avg FLOPs (`GF`) |
|---|---:|---:|---:|---:|---|---:|
| `Claude 3.7 / DeepSeek-R1 / o3-mini` (Published Ref) | `0.0%` | — | — | — | — | — |
| `Std-13M [AUG]` (Controlled, `N=2k`) | `0.00%` | — | — | — | `1` | `2.1 GF` |
| `Huginn-13M [AUG]` (Controlled, `N=2k`, dense `81×81`) | `47.45%` | `98.4%` | `45.1%` | `31.2%` | `64` | `72.7 GF` |
| `HRM (27M, Wang et al. 2025)` (Published Ref, strict `1k`) | `55.0%` | — | — | — | — | — |
| `HyperDelta-7.2M` **Round 0** (Strict `1k`, Adapt `K = 16`) | `74.98%` (`+19.98 pp` vs HRM) | `99.15%` | `73.71%` | `68.54%` | `40.5 / 116.1 / 128.7` (`avg 111.0`) | `824.4 GF` |
| `TRM (7M, Jolicoeur-Martineau 2025)` (Published Ref, strict `1k`, full `422k`) | `87.4%` | — | — | — | — | — |
| `HyperDelta-7.2M` **RSI R6** (`[UNLABELED SELF-PLAY RSI]`, Fast `K=2, T=32`) | `70.02%` (`+15.02 pp` vs HRM) | `99.72%` | `67.00%` | `63.45%` | `32.0` (fixed) | `29.9 GF` |
| `HyperDelta-7.2M` **RSI R6** (`[UNLABELED SELF-PLAY RSI]`, Adapt `K = 2`) | `86.91%` | `99.93%` | `85.50%` | `84.11%` | `33.5 / 82.4 / 87.3` (`avg 77.7`) | `73.5 GF` |
| `HyperDelta-7.2M` **RSI R6** (`[UNLABELED SELF-PLAY RSI]`, Adapt `K = 4`) | `88.58%` | `99.93%` | `87.33%` | `86.15%` | `33.4 / 78.8 / 82.8` (`avg 74.2`) | `138.9 GF` |
| `HyperDelta-7.2M` **RSI R6** (`[UNLABELED SELF-PLAY RSI]`, Adapt `K = 8`) | `90.12%` | `99.93%` | `88.99%` | `88.07%` | `33.5 / 75.1 / 79.0` (`avg 71.0`) | `264.2 GF` |
| **`HyperDelta-7.2M` RSI R6 (`[UNLABELED SELF-PLAY RSI]`, Adapt `K = 16`)** | **`91.50%`** (**`+16.52 pp` vs R0!**) | **`100.0%`** | **`90.58%`** | **`89.67%`** | **`33.4 / 72.4 / 75.8` (`avg 68.4`, `-38.4%`↓)** | **`507.7 GF`** (`1.62×`↓ vs R0!) |

### 2. Round-by-Round Self-Improvement Progression (`N = 2,000`, `split_hash = 1587f058e1df`)

| Round | Verified Pool | `id_val` (`N=500`) | Fast `(K=2, T=32)` | Adapt `K=16` (`N=2k`) | Avg `T` (`N=2k`) | Official `N=10,000` |
|---|---:|---:|---:|---:|---:|---:|
| **R0** (Strict `1k`) | `1,000` | `63.60%` | `43.90%` | `73.70%` | `113.8` | `74.98%` |
| **R1** (`+2,922 / 4k` SP) | `3,922` | `65.00%` | `59.25%` | `81.45%` | `90.4` | — |
| **R2** (`+5,037 / 6k` SP) | `8,959` | `65.60%` | `62.25%` | `84.05%` | `83.2` | — |
| **R3** (`+5,165 / 6k` SP) | `14,124` | `67.20%` | `64.60%` | `87.10%` | `78.7` | `89.05%` |
| **R4–R5** (`+10,824 / 12k` SP) | `24,948` | `67.20%` (held R3) | `64.60%` | `87.10%` | `78.7` | `89.05%` |
| **R6** (`id_val_loss` Consol.) | `24,948` | **`70.60%`** (`loss 0.2215`) | **`67.15%`** (`+23.25 pp`) | **`89.55%`** (`+15.85 pp`) | **`72.2`** (`-36.6%`) | **`91.50%`** (`+16.52 pp`) |

## Quickstart Usage

```python
import torch
from huggingface_hub import hf_hub_download

# Clone https://github.com/ljg6861/hyperdelta-rt and `pip install -e .`
from src.benchmarks.reasoning_grids import build_sudoku_extreme_splits
from src.common import ModelConfig
from src.models.hyper_delta_v23 import HyperDeltaV23

ckpt_path = hf_hub_download(
    repo_id="firstStep-forMan/HyperDelta-7.2M-Sudoku",
    filename="consolidation_best.pt",  # or "round0_strict1k_base_best.pt" for the strict-1k Round 0 anchor
)
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
state = ck.get("model_state_dict") or ck["state_dict"]
model = HyperDeltaV23(ModelConfig(**ck["model_config"])).eval()
model.load_state_dict(state, strict=True)

splits = build_sudoku_extreme_splits(seed=42, n_train=1000, n_val=500, n_test=2000, augment=False)
x = splits.ood_tests["public_test"][0]["input_ids"].unsqueeze(0)  # [1, 81]
with torch.no_grad():
    out = model(x, num_steps=64, num_worlds=2)
pred_digits = (out.logits.argmax(dim=-1)[0] - 1).tolist()  # digits 1..9 (0 CoT tokens!)
print("Solved 9x9 grid:", pred_digits[:9], "...")
```

## Included Repository Files

- `consolidation_best.pt` (`27.52 MiB`, `sha256 = 1ee1797aabe3ed56`) — audited Round 6 Latent AlphaZero RSI checkpoint (`91.50%` on official `N = 10,000`, `avg_T = 68.39`)
- `round0_strict1k_base_best.pt` (`137.63 MiB`, `sha256 = 8c2914e20ddbc753`) — audited Round 0 strict `1,000`-labeled base checkpoint (`74.98%` on official `N = 10,000`)
- `latent_alphazero_rsi_summary.jsonl` — complete Round `0 → 6` audited evaluation metrics (`N = 2,000` & `N = 10,000`)
- `fig8_latent_alphazero_rsi.png` — 300-DPI Latent AlphaZero Bounded RSI figure

## Limitations & Mandatory Honest Disclosures

- **Regime Transparency (`S = 1 [SCREENING, AUG]`):** Distinguish the two regimes cleanly alongside `TRM 7M (87.4%` strict `1,000`-labeled regime evaluated over all `422,786` rows of `test.csv`):
  1. **Strict `1,000`-Labeled Regime (No Self-Play):** `7.20M HyperDelta-RT v2.3` achieves **`74.98%`** on official `N = 10,000` (`e364f44834c2`), beating `HRM 27M (55.0%)` by `+19.98 pp` at `3.75×` fewer parameters.
  2. **Latent AlphaZero Bounded RSI Regime (`[UNLABELED SELF-PLAY RSI]`):** Using `1,000` labeled puzzles plus `23,948` zero-human-label puzzles solved by the model itself and filtered by deterministic 27-unit Sudoku rules during training ONLY (zero extra human labels, zero rules at test time), the exact same `7.20M` architecture climbs to **`91.50%`** on official `N = 10,000` (`+16.52 pp` at `1.62×` fewer FLOPs).
- **Sampled Evaluation Split:** Both `74.98%` and `91.50%` are evaluated on the official disjoint `10,000`-puzzle sample (`e364f44834c2`, `44.92%` extreme `r20+`) from the `422,786`-row `test.csv`.
- **Single-Seed Screening:** Trained on a single seed (`s = 42`); multi-seed replication and full `422,786`-row evaluation are straightforward follow-ups via `python scripts/reproduce_sudoku_sota.py --gpus auto --preset full`.
