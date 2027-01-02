---
language:
  - en
license: apache-2.0
library_name: pytorch
tags:
  - state-tracking
  - statebench
  - linear-attention
  - householder
  - gated-deltanet
  - recurrent-transformer
  - long-context
datasets:
  - allenai/state-bench
metrics:
  - accuracy
  - exact_match
---

# HyperDelta-RT (`v2.7.1` Flagship & `v2.6.5` Phase 3 NL) — Ai2 StateBench `38M` Release Bundle

> **Release Status:** Published on [HuggingFace (`firstStep-forMan/HyperDelta-RT-v2.7.1-StateBench-38M`)](https://huggingface.co/firstStep-forMan/HyperDelta-RT-v2.7.1-StateBench-38M) (`SHA256`-verified). Full reproducible code, 1-command evaluation CLI, audit trail, per-example JSONLs, and 300-DPI figures are hosted on [GitHub (`ljg6861/hyperdelta-rt`)](https://github.com/ljg6861/hyperdelta-rt).

**HyperDelta-RT v2.7.1** is a `38.03M`-parameter (`12.34M` non-embedding) **Layer-Selective Sparse Rank-2 Multi-Householder** recurrent linear-attention model designed for long-horizon finite-state tracking on **Ai2 StateBench** (`arXiv:2611.03094`; `allenai/state-bench`, revision `ceb0bbf5e992d2012432a82ef28a76c44ce908ef`) using the `allenai/Olmo-3-1025-7B` tokenizer (`vocab_size = 100,352`).

By composing two unit-norm Householder reflections per token—$(I - \beta_1 k_1 k_1^\top)(I - \beta_0 k_0 k_0^\top)$—**selectively on middle layers `L4..L9`** with a sparse residual initialization (`b1_bias_init = -2.5`, $\beta_1(0) \approx 0.152$) and a single Layer-0 causal depthwise context conv (`prelude_dw_conv`), `HyperDelta-RT v2.7.1` unlocks planar $SO(d)$ rotations (3-cycles and complex conjugate eigenvalues on the unit disk) **inside the exact same `0.7500 MiB` `fp32` recurrent state matrix as `GDN(±)`** (`0` extra `delta_state` bytes, `1.037x` body FLOPs, `0.6615 GiB` peak VRAM at `262,144` tokens).

---

## Staged Files & Checkpoints

| File | Variant | Total / Non-Emb Params | Architecture | Training Budget (`n <= 256`) | Recommended Weights |
|---|---|---:|---|---|---|
| `checkpoints/hyperdelta_rt_v271_38m_s42.pt` | **Flagship `v2.7.1` (`s42`)** | `38,031,992` / `12,341,880` | `L=12 (12+0+0)`, `k=2` on `L4..L9`, `b1=-2.5`, `d_ff=816`, `+preDW`, `T=1` | `15k` steps, `276.54M` tok (`ICM` 4-tier, `<= 4,096` tok) | `ckpt["state_dict"]` |
| `checkpoints/hyperdelta_rt_v271_38m_s137.pt` | **Flagship `v2.7.1` (`s137`)** | `38,031,992` / `12,341,880` | Same as above | `15k` steps, `275.66M` tok (`ICM` 4-tier, `<= 4,096` tok) | `ckpt["state_dict"]` |
| `checkpoints/hyperdelta_rt_v271_38m_s2026.pt` | **Flagship `v2.7.1` (`s2026`)** | `38,031,992` / `12,341,880` | Same as above | `15k` steps, `275.90M` tok (`ICM` 4-tier, `<= 4,096` tok) | `ckpt["state_dict"]` |
| `checkpoints/hyperdelta_rt_v265_38m_5fmt_nl_s42.pt` | **Phase 3 5-Format NL (`s42`)** | `38,019,424` / `12,329,312` | `1+10+1` Banach-contractive core, `k=1`, `d_ff=888`, `+preDW`, `T=4` | `20k` steps, `409.21M` tok (5 NL/code formats, `<= 6,144` tok) | `ckpt["ema_state_dict"]` |
| `configs/v271_38m_sparse_k2_L4to9.json` | Clean redacted model config | — | Exact `HyperDeltaV26Config` + `matched_spec` for `v2.7.1` | — | — |
| `configs/v265_38m_1101_5fmt.json` | Clean redacted model config | — | Exact `HyperDeltaV26Config` + `matched_spec` for `v2.6.5` | — | — |
| `hyper_delta_v26.py` | Reference model implementation | — | `HyperDeltaV26Config`, `HyperDeltaRTv26`, streaming `O(1)` prefill/decode | — | — |
| `SHA256SUMS.txt` | Integrity manifest | — | `sha256sum` checksums for all staged files | — | Verify with `sha256sum -c SHA256SUMS.txt` |

---

## Verified Benchmark Results

> **Zero-Spin Regime Disclosure:** All `HyperDelta-RT` and iso-parameter `GDN(±)` / `GDN+` / `Transformer` models below are **directly task-trained on Ai2 StateBench (`num_assignments <= 256`)**, matching Ai2's Figure-2 direct-trained protocol (`arXiv:2611.03094` Section 4). External Frontier LLMs (`Claude Opus 5.5`, `Gemini 3.8 Flash`, `GPT-6`) and pretrained open models (`Olmo-3 7B`, `Olmo-Hybrid 7B`, `Olmicro 2.7B`) are **zero-shot general-pretrained / frontier reasoning models** without StateBench training—a separate regime shown strictly for external context.

### 1. Paired `S = 3` Full-Population `1,152`-Row Ai2 Figure-2 OOL (`periodic`, `n = 3,456` Paired Rows, `0` OOM)

Exact official Figure-2 slice (`integer-code-modular--periodic`, `num_assignments >= 256`, `filler_proportion in {0, 0.25}`, `filler_distraction in {None, easy}`, 8 doubling buckets `[256, 512)` through `[32K, 64K)`), evaluated with `B = 10,000` paired stratified bootstrap CIs and two-sided `p`-values:

| Metric (`n = 3,456` paired rows) | **`v2.7.1 38M` (`1.037x` FLOPs)** | **`GDN(±) 38M` (`1.00x` FLOPs)** | **Paired Delta `[95% CI]`** | **Two-Sided `p` (`flips/10K`)** | *Ai2 `275M GDN(±)` (`4.23B` tok)* |
|---|---:|---:|---:|---:|---:|
| **8-Bucket Macro MC** | **`83.06 ± 3.25%`** `[82.03, 84.03]` | `81.12 ± 1.71%` `[80.08, 82.15]` | **`+1.94%`** `[+0.81, +3.04]` | **`0.00080`** (`4`) | *`78.37%`* (`v2.7.1 +4.69`) |
| **8-Bucket Macro GenEM** | **`51.37 ± 4.89%`** `[50.54, 52.20]` | `48.52 ± 4.29%` `[47.66, 49.41]` | **`+2.85%`** `[+1.89, +3.79]` | **`< 0.0001`** (`0`) | — |
| **8-Bucket Macro VA** | **`62.73 ± 6.67%`** `[62.04, 63.44]` | `61.41 ± 2.75%` `[60.71, 62.12]` | **`+1.32%`** `[+0.57, +2.06]` | **`0.00020`** (`1`) | — |
| **Weighted MC (`n = 3,456`)** | **`78.88 ± 3.25%`** `[77.78, 79.98]` | `77.37 ± 1.39%` `[76.19, 78.53]` | **`+1.50%`** `[+0.29, +2.69]` | **`0.0176`** (`88`) | — |
| **Weighted GenEM (`n = 3,456`)** | **`45.89 ± 4.62%`** `[45.14, 46.67]` | `43.37 ± 3.68%` `[42.56, 44.16]` | **`+2.52%`** `[+1.62, +3.41]` | **`< 0.0001`** (`0`) | — |

**Honest Per-Seed Breakdown (`n = 1,152` per seed):**

| Seed | `v2.7.1` Macro MC / **EM** / VA | `GDN(±)` Macro MC / **EM** / VA | Paired Delta MC / **EM** | Two-Sided `p` (MC / EM) |
|---|---:|---:|---:|---:|
| **`s42`** | **`86.52 / 56.64 / 69.00%`** | `80.47 / 45.46 / 59.06%` | **`+6.05 / +11.18%`** | `< 1e-4` / `< 1e-4` |
| **`s137`** | **`82.57 / 50.49 / 63.47%`** | `79.83 / 46.68 / 60.74%` | **`+2.73 / +3.81%`** | `0.0018` / `< 1e-4` |
| **`s2026`** | `80.08 / 46.97 / 55.72%` | **`83.06 / 53.42 / 64.44%`** | `-2.98 / -6.45%` | `0.0034` / `< 1e-4` |

All `3/3` `v2.7.1` seeds exceed `80.0%` Macro MC (`+1.71` to `+8.15` pts above Ai2's `7.2x`-larger, `15.4x`-more-trained `275M GDN(±)` at `78.37%`), with `s42` outperforming Ai2 `275M` across all `8/8` OOL buckets. On paired `S = 3` Fig-2, `v2.7.1` wins `2/3` seeds strongly while `s2026` reverses by `-2.98%` MC / `-6.45%` EM (seed-level paired SD `±4.57%` MC / `±8.85%` EM).

---

### 2. Paired `S = 3` Full 4-Tier Krohn–Rhodes Hierarchy (`n = 9,216` Paired Rows, `0` OOM)

Stratified `n = 768` per tier (`3,072` rows/seed across `r-trivial`, `aperiodic`, `solvable`, `periodic`, including `medium`/`hard` OOD filler):

| Tier / Slice (`n` paired) | **`v2.7.1` `S=3` MC / EM** | **`GDN(±)` `S=3` MC / EM** | **Delta MC `[95% CI]` (`p`, wins)** | **Delta EM `[95% CI]` (`p`, wins)** |
|---|---:|---:|---:|---:|
| **Grand Mean — All (`9,216`)** | **`92.02±1.06 / 66.87±4.67`** | `90.38±0.42 / 65.57±1.23` | **`+1.65`** `[+1.15,+2.16]` (`<1e-4`, `3/3`) | **`+1.30`** `[+0.73,+1.87]` (`<1e-4`, `2/3`) |
| **Grand Mean — OOL (`5,376`)** | **`89.68±1.56 / 61.59±3.22`** | `87.50±0.35 / 58.09±1.94` | **`+2.18`** `[+1.43,+2.92]` (`<1e-4`, `3/3`) | **`+3.50`** `[+2.70,+4.30]` (`<1e-4`, `2/3`) |
| **Grand Mean — `>=1K` (`3,840`)** | **`87.73±1.80 / 56.33±2.61`** | `85.10±0.30 / 51.30±3.13` | **`+2.63`** `[+1.64,+3.62]` (`<1e-4`, `3/3`) | **`+5.03`** `[+4.01,+6.02]` (`<1e-4`, `2/3`) |
| **Grand Mean — All-Filler OOL (`fp > 0`, `2,706`)** | **`83.92±2.41 / 43.87±5.07`** | `80.56±0.94 / 41.69±1.76` | **`+3.36`** `[+2.03,+4.66]` (`<1e-4`, `3/3`) | **`+2.18`** `[+1.03,+3.36]` (`<1e-4`, `2/3`) |
| **Grand Mean — Strict OOD-Filler (`med/hard`, `1,812`)** | **`78.64 / 26.55`** | `73.95 / 25.61` | **`+4.69`** `[+2.87,+6.46]` (`<1e-4`, `3/3`) | `+0.94` (`0.254` ns) |
| `r-trivial` All (`2,304`) | `98.35±0.27 / 80.95±4.64` | `98.26±0.20 /` **`83.33±2.10`** | `+0.09` `[-0.22,+0.39]` (`0.623`, `2/3`) | `-2.39` `[-3.34,-1.43]` (`<1e-4`, `2/3`)* |
| `aperiodic` All (`2,304`) | **`98.44±0.91`** `/ 76.17±6.99` | `97.66±0.98 / 76.52±2.34` | **`+0.78`** `[+0.22,+1.39]` (`0.0088`, `3/3`) | `-0.35` `[-1.69,+0.95]` (`0.626`, `1/3`) |
| `aperiodic` `64K` (`96`) | **`95.83 / 54.17`** | `89.58 / 35.42` | **`+6.25`** `[+1.04,+12.50]` (`0.026`, `3/3`) | **`+18.75`** `[+8.33,+29.17]` (`0.0006`, `2/3`) |
| **`solvable` All (`2,304`)** | **`89.41±2.36 / 57.34±4.55`** | `86.02±1.05 / 52.47±3.08` | **`+3.39`** `[+2.13,+4.69]` (`<1e-4`, `3/3`) | **`+4.86`** `[+3.73,+6.03]` (`<1e-4`, `2/3`) |
| **`solvable` OOL (`1,344`)** | **`85.27±3.65 / 45.54±6.07`** | `80.65±0.85 / 36.09±4.25` | **`+4.61`** `[+2.60,+6.62]` (`<1e-4`, `3/3`) | **`+9.45`** `[+7.81,+11.09]` (`<1e-4`, `3/3`) |
| **`solvable` `64K` (`96`)** | **`71.88`** `/ 0.00` | `60.42 /` **`1.04`** | **`+11.46`** (`p=0.067`, `3/3`) | `-1.04` (`p=0.7146` ns) |
| **`periodic` All (`2,304`)** | **`81.90±0.85 / 53.04±4.89`** | `79.56±0.45 / 49.96±1.06` | **`+2.34`** `[+0.91,+3.78]` (`0.0016`, `3/3`) | **`+3.08`** `[+2.00,+4.21]` (`<1e-4`, `2/3`) |
| **`periodic` OOL (`1,344`)** | **`75.45±1.39 / 41.00±3.50`** | `72.47±0.93 / 37.35±3.03` | **`+2.98`** `[+0.74,+5.21]` (`0.0078`, `3/3`) | **`+3.65`** `[+2.08,+5.21]` (`<1e-4`, `2/3`) |

*\*On `r-trivial` EM, `v2.7.1` won `s42` (`82.29 vs 81.38`) and `s137` (`84.77 vs 83.07`), while `s2026` (`75.78 vs 85.55`) pulled the 3-seed pooled mean down by `-2.39%`.*

---

### 3. `2x2` Causal Factorial & Gate #11 Iso-FLOP / `+33%` State Controls (`seed 42`, `~276M` tok)

| Model Variant (`s42`) | Params (`d_ff`) | Body FLOPs (`vs GDN±`) | `fp32` State | `Fig-2 1,152` Macro MC / **EM** | `Δ(v2.7.1 - Model)` (`p`) | 4-Tier OOL MC / **EM** | `solvable 64K` MC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v2.7.1` (`L4..L9 sparse k=2 +preDW`)** | `38.03M` (`816`) | **`1.037x`** | **`0.75 MiB`** | **`86.52 / 56.64%`** | *ref* | **`91.24 / 63.45%`** | **`78.1%`** |
| `k=1 + preDW` (**exact 1-var ctrl**) | `38.04M` (`904`) | `1.000x` | `0.75 MiB` | `78.91 / 51.66%` | **`+7.62 / +4.98%`** (`<1e-4`) | `84.43 / 60.99%` | `12.5%` |
| `GDN(±)` (`L=12, k=1`, no `preDW`) | `38.03M` (`904`) | `1.000x` | `0.75 MiB` | `80.47 / 45.46%` | **`+6.05 / +11.18%`** (`<1e-4`) | `87.89 / 57.81%` | `62.5%` |
| Dense `v2.7` (`L0..L11 k=2 +preDW`) | `38.03M` (`728`) | `1.073x` | `0.75 MiB` | `75.44 / 39.75%` | **`+11.08 / +16.89%`** (`<1e-4`) | `86.89 / 50.84%` | `75.0%` |
| **`L=16 GDN(±) +preDW` (Gate #11, `1.33x` layers/state)** | `38.02M` (`568`) | **`1.023x`** | **`1.00 MiB`** | `77.59 / 44.09%` | **`+8.94 / +12.55%`** (`<1e-4`) | `87.95 / 54.85%` | `59.4%` |
| `v2.6.5` (`1+10+1, T=4 +preDW`) | `38.02M` (`888`) | `3.500x` | `2.63 MiB` | `75.93 / 44.53%` | `+10.59 / +12.11%` | `83.93 / 58.26%` | `37.5%` |
| Dense `v2.7 49.8M` (`d=512, dh=128`) | `49.84M` (`792`) | `3.248x` | `3.00 MiB` | `69.82 / 38.18%` | `+16.70 / +18.46%` | `82.65 / 58.65%` | `40.6%` |

---

### 4. Gate #8: Strictly `O(1)` Streaming VRAM & `O(N)` Throughput (`1K -> 256K` Tokens)

Measured on a single NVIDIA RTX 3090 (`24 GB`, `bf16` weights/compute, `fp32` state carry, `100%` finite logits, `0` OOM):

| Context `N` | `v2.7.1` `cs=1024` Peak VRAM | `v2.7.1` `cs=1024` Speed | `v2.7.1` `cs=2048` Peak VRAM | `v2.7.1` `cs=2048` Speed | `fp32` `delta_state` |
|---:|---:|---:|---:|---:|---:|
| `4,096` | `0.6586 GiB` | `91.8K tok/s` (`0.045s`) | `1.2337 GiB` | `89.1K tok/s` (`0.046s`) | `0.7500 MiB` |
| `65,536` | `0.6590 GiB` | `96.2K tok/s` (`0.681s`) | `1.2342 GiB` | `100.8K tok/s` (`0.650s`) | `0.7500 MiB` |
| `131,072` | `0.6595 GiB` | `96.5K tok/s` (`1.358s`) | `1.2347 GiB` | `101.5K tok/s` (`1.291s`) | `0.7500 MiB` |
| **`262,144`** | **`0.6615 GiB`** | **`96.6K tok/s` (`2.715s`)** | **`1.2366 GiB`** | **`101.6K tok/s` (`2.580s`)** | **`0.7500 MiB`** |

Activation + recurrent-state memory above base grows by **`+0.00 MiB`** across `4K -> 256K` (`64x` length), and `256K / 64K` throughput ratio is `1.0074x` (`cs=2048`).

---

### 5. Phase 3 Natural-Language 5-Format Champion (`hyperdelta_rt_v265_38m_5fmt_nl_s42.pt`)

Trained strictly on `n <= 256` (`<= 6,144` tokens, `409.2M` tokens pooled across 5 formats, zero-CoT) and evaluated up to `1M` tokens (`0` OOM):

- **Full-`1,152` `ICM` Figure-2 OOL (EMA):** **`80.86% [78.96, 82.67]` Macro MC / `47.46% [45.75, 49.12]` EM** (`77.34 / 42.45%` wtd) — `+4.93 MC / +2.93 EM` cross-format transfer over single-format `v2.6.5`.
- **Per-Format `periodic` Scores (`v2.6.5`):**
  - `people-in-rooms` (`n = 754`): EMA **`85.54% MC / 66.05% EM`** (RAW `84.75 / 66.71%`; `16K/32K/64K` RAW EM `79.7 / 14.5 / 0.0%`).
  - `integer-code-modular` (`n = 768`): EMA **`82.16% MC / 55.34% EM`** (`16K/32K/64K` EMA EM `34.4 / 9.5 / 6.2%`).
  - `spreadsheet-cells-modular` (`n = 208`): RAW **`79.81% MC / 65.38% EM`** (`16K/32K/64K` EM **`100.0 / 62.5 / 25.0%`**).
  - `cube-painting` (`n = 208`): RAW **`79.81% MC / 57.21% EM`** (`16K/32K/64K` EM `81.2 / 37.5 / 12.5%`).
  - `status-lights` (`n = 208`): RAW **`75.96% MC / 56.25% EM`** (`16K/32K/64K` EM `75.0 / 37.5 / 18.8%`).
- **5-Format Unweighted Mean Zero-CoT GenEM (RAW):** **`70.8%` (`16K`) / `32.3%` (`32K`) / `11.9%` (`64K`, `12.5%` with ICM EMA)** — vs zero-shot proprietary `Claude Opus 5.5` (`83.33% / 26.67% / 3.33%` in Ai2 Fig. 5; see Zero-Spin Regime Disclosure above).

---

## Quickstart: Loading & Streaming Inference (PyTorch)

Clone the repository so `src/models/hyper_delta_v26.py` and its Triton/PyTorch scan modules are on `PYTHONPATH` (note: `hyper_delta_v26.py` is also bundled directly in this archive for provenance inspection):

```python
import json
import torch
from src.models.hyper_delta_v26 import HyperDeltaV26Config, HyperDeltaRTv26

# 1. Load flagship v2.7.1 (38.03M, L4..L9 sparse k=2)
cfg_bundle = json.loads(open("configs/v271_38m_sparse_k2_L4to9.json").read())
cfg = HyperDeltaV26Config(**cfg_bundle["config"])
model = HyperDeltaRTv26(cfg).eval()

ckpt = torch.load("checkpoints/hyperdelta_rt_v271_38m_s42.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["state_dict"], strict=True)

# 2. Strictly O(1)-VRAM streaming prefill + 1-token autoregressive decode
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
input_ids = torch.randint(0, cfg.vocab_size, (1, 2048), device=device)

with torch.no_grad():
    last_logits, state = model.prefill_streaming(input_ids, chunk_size=1024, num_steps=cfg.thinking_steps)
    next_tok = last_logits[:, -1:, :].argmax(dim=-1)
    out = model.forward_streaming(next_tok, state=state, num_steps=cfg.thinking_steps, return_state=True)
    step_logits, state = out.logits, out.metrics["stream_state"]
```

For the **Phase 3 5-Format NL model (`v2.6.5`)**, load `configs/v265_38m_1101_5fmt.json` and use `ckpt["ema_state_dict"]` with `num_steps=4`:

```python
cfg_nl = HyperDeltaV26Config(**json.loads(open("configs/v265_38m_1101_5fmt.json").read())["config"])
model_nl = HyperDeltaRTv26(cfg_nl).eval()
ckpt_nl = torch.load("checkpoints/hyperdelta_rt_v265_38m_5fmt_nl_s42.pt", map_location="cpu", weights_only=False)
model_nl.load_state_dict(ckpt_nl["ema_state_dict"], strict=True)
```

---

## Reproducibility & Integrity Verification

```bash
# Verify bundle checksums
sha256sum -c SHA256SUMS.txt

# Run offline CPU verification (iso-param, Cartan-Dieudonne SO(d), streaming parity, 2-step round-trip)
CUDA_VISIBLE_DEVICES=-1 python scripts/reproduce_statebench_sota.py --mode cpu-smoke

# Recompute all S=3 paired bootstraps, summary tables, and 300-DPI figures from saved logs
CUDA_VISIBLE_DEVICES=-1 python scripts/reproduce_statebench_sota.py --mode eval-saved
```

Exact flagship `v2.7.1` training command (`s42 / s137 / s2026`, CLI-parser verified):

```bash
LRT_TRITON_SCAN=1 python experiments/statebench/train_statebench.py \
  --arch hyperdelta_v26 --attn-mode pure_delta --target-params 38000000 \
  --vocab-size 100352 --d-model 256 --d-emb 0 --n-heads 4 --n-layers 12 \
  --n-prelude-layers 12 --n-core-layers 0 --n-coda-layers 0 \
  --n-householder 2 --householder-layers 4,5,6,7,8,9 --b1-bias-init -2.5 \
  --thinking-steps 1 --train-t-mode fixed --no-dw-conv --prelude-dw-conv \
  --delta-gate-init long_overwrite --beta-max 2.0 \
  --train-memmap <DATA_DIR>/train_all4 --val-memmap <DATA_DIR>/val_all4 \
  --val-jsonl <DATA_DIR>/val_icm_periodic.jsonl --tokenizer allenai/Olmo-3-1025-7B \
  --max-seq-len 4096 --max-tokens-per-batch 24576 --max-batch-size 64 --grad-accum 1 \
  --length-curriculum '0.10:220,0.25:450,0.45:900,1.0:999999' \
  --loss-mode completion_only --optimizer adamw --lr 1e-3 --min-lr-ratio 0.1 \
  --weight-decay 0.01 --embed-wd 0.01 --z-loss-weight 0.0 --warmup-steps 300 \
  --grad-clip 1.0 --ema 0.0 --self-distill-weight 0.0 \
  --total-steps 15000 --dtype bfloat16 --seed 42 --output-dir <OUT_DIR>
```

---

## Limitations & Disclosures

1. **Seed Variance (`s2026`):** While `v2.7.1` wins `3/3` seeds on 4-tier Grand Mean MC, `solvable` OOL MC/EM, and `periodic` mixed-filler OOL MC, and beats Ai2 `275M` on all `3/3` seeds (`86.52%`, `82.57%`, `80.08%`), seed `2026` trailed `GDN(±) s2026` on clean Figure-2 (`80.08%` vs `83.06%`) and `r-trivial` EM (`75.78%` vs `85.55%`).
2. **Ultra-Long `[32K, 64K)` `periodic` Plateau:** On `S = 3` Figure-2 `[32K, 64K)` (`128K–512K` tokens), `v2.7.1` (`45.44%`) and `GDN(±)` (`47.40%`) are statistically tied; `v2.7.1`'s primary advantage lies in `[2K, 32K)` (`8K–128K` tokens) and `solvable` (`+11.46%` at `64K`).
3. **Domain Scope:** These `38M` checkpoints are specialized state-tracking models trained directly on Ai2 StateBench (`n <= 256`), not general-purpose pretrained language models.
4. **Tokenizer Dependency:** Tokenization uses `allenai/Olmo-3-1025-7B` (`vocab_size = 100,352`, `pad_token_id = 100277`), which is not redistributed inside this bundle.
