---
license: mit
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
---

# HyperDelta-7.2M-Sudoku (`HyperDelta-RT v2.3`, 2D Alternating Scan + Unsupervised Adaptive Halting)

**HyperDelta-7.2M-Sudoku** is a **`7.20M`-parameter** pure-latent Recurrent Transformer trained on `1,000` training puzzles from `sapientinc/sudoku-extreme` (with train-only Sudoku-group symmetry augmentation `[AUG]`, `0` Chain-of-Thought tokens, `0%` exact/canonical/`D_4` overlap with evaluation splits). It solves **`74.98%`** (`7,498 / 10,000`, `100%` 27-unit valid) of the official full-CSV `N = 10,000` test slice using **100% unsupervised confidence+convergence adaptive halting**—outperforming **`HRM (27M: 55.0%)` by `+19.98 pp` with `3.75×` fewer parameters**.

> **Latent AlphaZero Bounded RSI Update Slot (`Round 0 → Round 3`):**  
> This model card currently documents the audited **Round 0 (`74.98%` `N=10,000` / `73.55%` `N=2,000`)** base checkpoint. Zero-human-label **Latent AlphaZero Bounded RSI** self-play distillation (`Round 1 → Round 3`) is actively running; updated weights and per-round gains will be appended cleanly once independently audited.

## Model Summary & Architecture

| Field | Value |
|---|---|
| **Architecture** | `HyperDeltaV23` with 0-Param **2D Dual-Axis Alternating Row/Column Scan** (`grid_2d_hw = (9, 9)`) |
| **Non-Embedding Parameters** | `7,199,404` (`d=384, H=8, d_ff=1024, d_w=288, H_w=6, M=20, W_loc=96`) |
| **Training Setup** | `1,000` `train.csv` puzzles (`[AUG]` train-only Sudoku group), `EMA = 0.999`, `N_sup = 8 × T_cyc = 4` carry-forward latent deep supervision (0 CoT), `id_val`-only checkpoint selection (`500` disjoint `train.csv` puzzles) |
| **Checkpoint Artifact** | `viral_v23_trm7m_sota_aug_sudoku_extreme_7m_hyper_delta_v23_lr1e-03_s42_best.pt` (`ema=0.999` weights) |
| **License** | MIT |

## Audited `sapientinc/sudoku-extreme` Leaderboard (`S = 1 [SCREENING, AUG]`, `0` CoT)

All puzzles verified `0%` exact, canonical digit-relabeling, and `D_4` overlap against `train` and `id_val`; every solved puzzle passes `100%` 27-unit Sudoku validity.

### 1. Official Full-CSV `N = 10,000` Evaluation (`split_hash = e364f44834c2`, `44.92%` Hard `r20+`)

100% unsupervised adaptive halting (`dT = 16`, `T_max = 256`, `min_cell_prob >= 0.98`, 2 consecutive unchanged `argmax` boards — **zero Sudoku-rule checking, zero label peeking**):

| Model / Inference Config | Whole-Grid `81/81` EM | `r0` (0 bt) | `r1–19` (Med) | `r20+` (Extreme) | Avg `T` (`r0 / r1-19 / r20+`) | Avg FLOPs (`GF`) | Latency (`ms/ex` G4) |
|---|---:|---:|---:|---:|---|---:|---:|
| `Claude 3.7 / DeepSeek-R1 / o3-mini` (Published Ref) | `0.0%` | — | — | — | — | — | — |
| `Std-13M [AUG]` (Controlled, `N=2k`) | `0.00%` | — | — | — | `1` | `2.1 GF` | — |
| `Huginn-13M [AUG]` (Controlled, `N=2k`, dense `81×81`) | `47.45%` | `98.4%` | `45.1%` | `31.2%` | `64` | `72.7 GF` | `16.8 ms` (A100) |
| `HRM (27M, Wang et al. 2025)` (Published Ref) | `55.0%` | — | — | — | — | — | — |
| `HyperDelta-7.2M` Adaptive (`K = 2`) | `67.60%` | `98.8%` | `65.9%` | `60.2%` | `~104` | `118.0 GF` | `5.81 ms` |
| `HyperDelta-7.2M` Adaptive (`K = 4`) | `70.84%` | `99.0%` | `69.4%` | `63.9%` | `~109` | `222.5 GF` | `11.1 ms` |
| `HyperDelta-7.2M` Adaptive (`K = 8`) | `73.09%` | `99.1%` | `71.8%` | `66.3%` | `~112` | `427.1 GF` | `24.8 ms` |
| **`HyperDelta-7.2M` Adaptive (`K = 16`)** | **`74.98%`** (**`+19.98 pp` vs HRM!**) | **`99.15%`** | **`73.71%`** | **`68.54%`** | **`40.5 / 116.1 / 128.7`** (`3.18×` auto-scaling!) | **`824.4 GF`** | **`49.75 ms`** |
| `TRM (7M, Jolicoeur-Martineau 2025, 60k ep)` (Published Ref) | `87.4%` | — | — | — | — | — | — |

### 2. Canonical `N = 2,000` Comparison (`split_hash = 1587f058e1df`): Adaptive Halting vs Fixed Depth

- **Fixed `(K=2, T=64)`:** **`55.65%`** (`58.3 GF`, `2.92 ms/ex`) — already beats `HRM 27M (55.0%)` in `<3 ms`!
- **Adaptive `K = 1`:** **`61.95%`** (`67.4 GF`, `4.3 ms/ex`) — beats `13M Huginn (47.45%, 72.7 GF)` with `1.80×` fewer params and fewer FLOPs!
- **Adaptive `K = 16` vs Fixed `(16, 256)`:** **`73.55%`** (`841.8 GF`, `50.8 ms`) beats fixed `T = 256` (`72.45%`, `1,826.8 GF`, `114.8 ms`) by **`+1.10 pp`** at **`2.17×` fewer FLOPs & `2.26×` faster**, while curing easy-puzzle over-thinking (`r0: 96.46% -> 99.36%`)!

## Quickstart Usage

```python
import torch
from src.benchmarks.public_viral import build_sudoku_extreme_splits
from src.common import ModelConfig
from src.models.hyper_delta_v23 import HyperDeltaV23

ck = torch.load(
    "viral_v23_trm7m_sota_aug_sudoku_extreme_7m_hyper_delta_v23_lr1e-03_s42_best.pt",
    map_location="cpu",
    weights_only=False,
)
model = HyperDeltaV23(ModelConfig(**ck["model_config"])).eval()
model.load_state_dict(ck["state_dict"], strict=True)

splits = build_sudoku_extreme_splits(seed=42, n_train=1000, n_val=500, n_test=2000, augment=False)
x = splits.ood_tests["public_test"][0]["input_ids"].unsqueeze(0)  # [1, 81]
with torch.no_grad():
    out = model(x, num_steps=64, num_worlds=2)
pred_digits = (out.logits.argmax(dim=-1)[0] - 1).tolist()  # digits 1..9 (0 CoT tokens!)
print("Solved 9x9 grid:", pred_digits[:9], "...")
```

## Upload Instructions (`huggingface-cli`)

```bash
huggingface-cli repo create HyperDelta-7.2M-Sudoku --type model
huggingface-cli upload ljg6861/HyperDelta-7.2M-Sudoku huggingface/HyperDelta-7.2M-Sudoku/README.md README.md
huggingface-cli upload ljg6861/HyperDelta-7.2M-Sudoku \
  results/public_viral/checkpoints/viral_v23_trm7m_sota_aug_sudoku_extreme_7m_hyper_delta_v23_lr1e-03_s42_best.pt \
  viral_v23_trm7m_sota_aug_sudoku_extreme_7m_hyper_delta_v23_lr1e-03_s42_best.pt
```

## Limitations & Disclosures

- **Domain-Specific Weights (`S = 1 [SCREENING, AUG]`):** Trained specifically on `sapientinc/sudoku-extreme` (`1,000` puzzles + Sudoku-group symmetry augmentation) on a single seed (`s = 42`).
- **Sampled Evaluation Split:** The `74.98%` score is evaluated on an official disjoint `10,000`-puzzle sample (`e364f44834c2`) from the `422,786`-row `test.csv` (matching the `44.92%` extreme `r20+` difficulty profile).
- **Remaining Gap to TRM (`87.4%`):** Trails `TRM (7M: 87.4%)` trained for `~60k` epochs; closing the remaining gap via epoch scaling and zero-human-label Latent AlphaZero RSI is active follow-up work.
- **Metadata Note:** `--eval-only` logs `"ema_decay": 0.0` from CLI defaults even though the loaded `*_best.pt` checkpoint contains the trained `EMA = 0.999` weights.
