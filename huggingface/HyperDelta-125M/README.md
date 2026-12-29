---
license: mit
language:
  - en
library_name: pytorch
pipeline_tag: text-generation
datasets:
  - HuggingFaceFW/fineweb-edu
tags:
  - hyperdelta-rt
  - recurrent-transformer
  - latent-reasoning
  - zero-cot
  - deltanet
  - linear-attention
  - triton
  - test-time-compute
---

# HyperDelta-125M (`HyperDelta-RT v2.3`, `1.0B` FineWeb-Edu Base Model)

![Figure 7: Path A Paradigm Breakthrough](fig7_path_a_paradigm_breakthrough.png)

**HyperDelta-125M** is a `123.5M` non-embedding (`200.7M` total with tied `50,257` GPT-2 BPE embeddings) **Latent Recurrent Transformer** trained on **`1.0B` tokens** of `HuggingFaceFW/fineweb-edu` (`sample-10BT`) at context length `L = 2048`. Code, fused Triton Block-Schur WY `H-DeltaScan` kernel, and full audited reproduction suite live at **[github.com/ljg6861/hyperdelta-rt](https://github.com/ljg6861/hyperdelta-rt)**. It features strictly **$O(N)$ compute**, strictly **$O(1)$-in-$N$ streaming KV-cache**, **zero RoPE**, and a continuous **silent test-time latent depth dial (`T = 1 → 16`, ZERO Chain-of-Thought tokens)**.

## Model Summary & Architecture

| Field | Value |
|---|---|
| **Architecture** | `HyperDeltaV23` (`src/models/hyper_delta_v23.py`) |
| **Non-Embedding Parameters** | `123,476,015` (`-1.45%` vs matched `12L GPT-2-125M` `125,261,696`) |
| **Total Parameters (Tied `50,257` GPT-2 BPE)** | `200,670,767` (`d=1536, H=24 [dh=64], d_ff=4672, d_w=1152, H_w=18 [dh_w=64], M=48`) |
| **Sliding Window / Workspace Block** | `bookend_window = 512`, `ws_block_size = 64`, `chunk_size = 64` |
| **Training Corpus & Budget** | `1,000,341,504` tokens (`969,152` docs) `HuggingFaceFW/fineweb-edu` (`sample-10BT`), `seq_len = 2048`, `T in [1..8]` (`K = 1`), WSD `lr = 4e-4 -> 2e-5` |
| **Checkpoint Artifact** | `chinchilla125m_hyper_delta_v23_L2048_k1_lr4.0e-04_s42_best.pt` (`fp32`, `sha256=fff9de3b492bb4c1`) |
| **License** | MIT |

## Audited Evaluation Results (`S = 1 [SCREENING]`, `0` Hard Violations)

### 1. Head-to-Head vs Matched `12L` FlashAttention-2 `GPT-2-125M` (`1.0B` Iso-Token, Identical Splits)

`HyperDelta-125M` beat matched `12L GPT-2-125M` on **`20/20`** held-out `id_val` checkpoints (`28.18` vs `31.48` PPL).

| Model & Silent Latent Depth `T` (`0` CoT) | `FineWeb` `ID-2K / OOD-4K / OOD-8K` PPL | `WT-2` `word_ppl` | `WT-103` `word / tok` | `LAMBADA` `PPL / Acc` | `HS (norm)` | `PIQA` | `ARC-e` | `WG` | **`5`-Task Std Avg** (`raw / norm`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `GPT-2-125M` (`12L` FA2, `T=1`) | `33.17 / 56.62 / 114.93` | `68.76` | `97.54 / 49.40` | `807.9 / 15.52%` | `27.15%` | `59.90%` | `45.62%` | `52.41%` | `40.12%` (`40.04 / 38.88%`) |
| `HyperDelta-125M` (`T=1`) | `34.73 / 35.77 / 34.16` | `74.10` | `117.23 / 57.77` | `762.3 / 15.18%` | `28.00%` | `59.47%` | `44.40%` | `49.17%` | `39.24%` (`39.14 / 37.95%`) |
| `HyperDelta-125M` (`T=2`) | `30.75 / 31.79 / 30.28` | `64.21` | `95.31 / 48.44` | `425.6 / 18.36%` | `28.46%` | `59.25%` | `44.87%` | `50.43%` | **`40.27%`** (`40.05 / 39.30%`) |
| `HyperDelta-125M` (`T=4`) | `29.68 / 30.69 / 29.33` | `61.52` | `90.57 / 46.38` | `334.6 / 19.81%` | `28.50%` | `59.52%` | **`44.95%`** | `49.88%` | **`40.53%`** (`40.31 / 39.38%`) |
| **`HyperDelta-125M` (`T=8`)** | **`29.61 / 30.63 / 29.36`** (**`3.91×`↓ `8K`**) | **`61.31`** | **`90.45 / 46.33`** | **`320.1 (2.52×↓) / 20.10%`** (`z=6.09`) | **`28.68%`** | `60.07%` | **`44.95%`** | `49.49%` | **`40.66%`** (`40.42 / 39.48%`) |
| **`HyperDelta-125M` (`T=16`)** | `29.74 / 30.77 / 29.54` (flat) | `61.58` | `91.49 / 46.78` | `329.6 / 19.58%` | `28.63%` | **`60.17%`** | `44.65%` | **`51.22%`** | **`40.85%`** (`40.60 / 39.70%`) |

- **100% Monotone Silent Thinking Crossover (`T = 1 → 16`, Zero CoT):** Loses to matched `GPT-2-125M` at `T=1`, overtakes it at `T=2`, and climbs monotonically through `T=16` under all three `5`-task `lm-eval` averaging conventions.

### 2. Fused Triton `H-DeltaScan` vs FlashAttention-2 (`N = 64K`, `B = 1`, `bf16`, Blackwell SM\_120)

| Model (`125M` Class, `N = 64K`) | Prefill (`ms`) | Prefill Peak VRAM | 1-Tok Decode (`ms/tok`) | Flat State / KV (`MiB`) | Decode Peak VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|
| **`HyperDelta-125M` (`T=1`, Triton)** | **`273.6 ms`** (`1.51×`↑) | `20.86 GiB` | **`1.65 ms/tok`** (`2.27×`↑) | **`5.70 MiB`** (`472×`↓) | **`455.7 MiB`** (`7.19×`↓) |
| **`HyperDelta-125M` (`T=4`, Triton)** | `451.5 ms` | `20.87 GiB` | **`3.75 ms/tok`** (iso-lat) | **`8.73 MiB`** (`308×`↓) | **`458.8 MiB`** (`7.14×`↓) |
| **`HyperDelta-125M` (`T=8`, Triton)** | **`691.9 ms`** (`1.94×`↑ Hu) | `20.87 GiB` | **`6.53 ms/tok`** (`1.56×`↑ Hu) | **`12.76 MiB`** (`542×`↓ Hu) | **`462.9 MiB`** (`16.06×`↓ Hu) |
| `GPT-2-125M` (`12L` FlashAttn-2) | `413.2 ms` | `8.44 GiB` | `3.74 ms/tok` | `2,690.95 MiB` (`O(N)`) | `3,278.0 MiB` |
| `Huginn-125M` (`T=8`) | `1,340.1 ms` | `11.22 GiB` | `10.20 ms/tok` | `6,919.59 MiB` (`O(T·N)`) | `7,437.3 MiB` |

- **Operator Microbench (`64K`, `H=24, dh=64, bf16`):** Fused Triton `H-DeltaScan` (`10.95 / 38.39 ms`) is **`3.25×` fwd / `3.30×` fwd+bwd faster than FlashAttention-2** and **`89.9×` faster than PyTorch WY**.

## Quickstart Usage

```python
import os, torch
from huggingface_hub import hf_hub_download

os.environ["LRT_TRITON_SCAN"] = "1"  # Activate fused Triton kernel on Linux CUDA

# Clone https://github.com/ljg6861/hyperdelta-rt and `pip install -e ".[eval]"`
from scripts.eval_hyperdelta_125m_suite import load_model_from_checkpoint
from scripts.train_hyperdelta_125m_chinchilla import GPT2TokenizerAdapter

ckpt_path = hf_hub_download(
    repo_id="firstStep-forMan/HyperDelta-125M",
    filename="chinchilla125m_hyper_delta_v23_L2048_k1_lr4.0e-04_s42_best.pt",
)
tok = GPT2TokenizerAdapter()
model, meta = load_model_from_checkpoint(ckpt_path)
model = model.eval().to("cuda" if torch.cuda.is_available() else "cpu")

prompt = "The capital of France is Paris, and the capital of Japan is"
x = torch.tensor([tok.encode(prompt)], device=next(model.parameters()).device)
with torch.no_grad():
    for T in (1, 2, 4, 8):
        logits = model(x, num_steps=T).logits[0, -1]
        lp = torch.log_softmax(logits.float(), dim=-1)
        tokyo_id = tok.encode(" Tokyo")[0]
        print(f"T={T:2d} | logP(' Tokyo') = {lp[tokyo_id].item():.3f} | top1 = {tok.decode([int(logits.argmax())])!r}")
```

## Included Repository Files

- `chinchilla125m_hyper_delta_v23_L2048_k1_lr4.0e-04_s42_best.pt` (`1,060.00 MiB`, `sha256 = fff9de3b492bb4c1`) — audited `1.0B` FineWeb-Edu `HyperDelta-125M` weights
- `lm_eval_results.json` — official EleutherAI `lm-eval` & WikiText-103 metrics across `T = 1..16`
- `triton_vs_flashattn_bench.json` — live Blackwell SM\_120 `1K→64K` Triton `H-DeltaScan` vs FlashAttention-2 benchmark
- `fig7_path_a_paradigm_breakthrough.png` — 300-DPI Path A benchmark figure

## Limitations & Intended Use

- **Research Base Model (`1.0B` Tokens, `S = 1 [SCREENING]`):** Trained as an unaligned base web-text model on `1.0B` tokens (`~5` tokens/total-param, `~8` tokens/non-embed-param) on a single seed (`s=42`). Not instruction-tuned or safety-aligned for production chat.
- **Training Cost & Parameter Parity Disclosure:** Spent `2.28×` training wall-clock (`6.36h` vs `2.79h` for `GPT-2-125M`, training over `T in [1..8]` mean `4.5`) and carries `+30.38M` more total tied-embedding params (`200.67M` vs `170.29M`) while having `-1.45%` fewer non-embedding params (`123.48M` vs `125.26M`).
- **Prefill vs Decode Memory at `64K`:** Streaming decode peak VRAM is strictly flat `O(1)` (`455.7–462.9 MiB`), whereas single-pass parallel prefill at `64K` peaks at `20.86 GiB` (`O(N)` `fp32` chunk buffers) vs `GPT-2 8.44 GiB`.
- **Zero-Shot `64K` Passkey/NIAH:** Both `HyperDelta-125M` and matched `GPT-2-125M` score **`0.0%`** exact 5-digit passkey retrieval after pure `1.0B` web pretraining (zero retrieval SFT; `GPT-2` leads `1K–2K` token accuracy before RoPE collapses at `4K–64K`, where `HyperDelta` maintains `~2.1` nats lower NLL with `0` OOM across all `28/28` cells).
