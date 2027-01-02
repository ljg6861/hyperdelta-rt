# HyperDelta-RT on Ai2 StateBench: Layer-Selective Sparse Rank-2 Multi-Householder State Tracking with Strictly O(1) Memory

**Benchmark:** Ai2 StateBench (`arXiv:2611.03094`; `allenai/state-bench`, revision `ceb0bbf5e992d2012432a82ef28a76c44ce908ef`)  
**Code & Reproducibility:** [GitHub (`ljg6861/hyperdelta-rt`)](https://github.com/ljg6861/hyperdelta-rt)  
**Pretrained `38M` Weights (`SHA256`-Verified):** [HuggingFace (`firstStep-forMan/HyperDelta-RT-v2.7.1-StateBench-38M`)](https://huggingface.co/firstStep-forMan/HyperDelta-RT-v2.7.1-StateBench-38M)  
**Tokenizer:** `allenai/Olmo-3-1025-7B` (`vocab_size = 100,352`)  
**Primary Flagship:** `HyperDelta-RT v2.7.1` (`38.03M` total / `12.34M` non-embedding parameters, `L=12`, `d=256`, `H=4`, `d_h=64`, `0.7500 MiB` `fp32` recurrent state, `1.037x` `GDN(±)` body FLOPs)  
**Phase 3 Multi-Format NL Champion:** `HyperDelta-RT v2.6.5` (`38.02M` total / `12.33M` non-embedding parameters, `1+10+1` Banach-contractive latent core, `T=4`)  
**Evaluation Integrity:** `0` OOM across all `12,672` paired `S=3` rows and `5,978+` Phase 3 rows up to `256K–1M` tokens; zero test-set leakage (`n <= 256` training cap); `B = 10,000` paired stratified bootstrap CIs and two-sided `p`-values throughout.

---

## 1. Executive Summary

Direct-trained recurrent linear-attention architectures such as Gated DeltaNet with negative eigenvalues (`GDN(±)`, $\beta \in (0, 2)$) dramatically outperform quadratic-attention Transformers on Ai2 StateBench's Krohn–Rhodes state-tracking hierarchy, yet rank-1 Householder transitions $I - \beta k k^\top$ remain spectrally restricted to real eigenvalues in $[-1, 1]$ per step. By the Cartan–Dieudonné theorem, composing **two** Householder reflections per token—$(I - \beta_1 k_1 k_1^\top)(I - \beta_0 k_0 k_0^\top)$—unlocks arbitrary planar rotations in $SO(d)$ (including 3-cycles and complex conjugate eigenvalues on the unit disk) **inside the exact same $O(1)$ recurrent state matrix $S \in \mathbb{R}^{H \times d_h \times d_h}$** (`0` extra `delta_state` bytes).

Our controlled experimental campaign across `38.03M` iso-parameter models (`~276M` tokens, strict `n <= 256` training) uncovered a sharp mechanistic principle:

1. **Naively applying dense rank-2 reflections (`k=2`, $\beta_1 = \beta_0$) across all 12 layers hurts (`-5.03` MC / `-5.71` EM vs matched `38M GDN(±)` on full-population `1,152`-row Figure-2 OOL)**, because dense double writes in early memory layers (`L0–L3`) multiply filler-token writes by `3.49x` at primary readout layer `L3`, inflate $\|S_{L3}\|_F$ by `4.0x` (`185.0` vs `46.4`), starve FFN width (`d_ff: 904 -> 728`), and trigger a monotonic collapse as active variable crowding increases (`m = 2 -> 4 -> 8 -> 16`, down to `-62.5 pts` at `[4K, 8K)` `m=16`). Scaling width to `49.84M` (`d=512, d_h=128`, `4x` larger state matrices) does **not** rescue dense `k=2` (`69.82%` Fig-2 MC).
2. **Layer-Selective Sparse Rank-2 Multi-Householder (`HyperDelta-RT v2.7.1`: `k=2` strictly on middle layers `L4..L9` with sparse residual init `b1_bias_init = -2.5`, $\beta_1(0) \approx 0.152$, reclaiming `d_ff = 816` at `1.037x` `GDN(±)` body FLOPs) cures all three failure modes simultaneously:**
   - **Paired `S = 3` Multi-Seed Full-Population `1,152`-Row Ai2 Figure-2 OOL (`{42, 137, 2026}`, `n = 3,456` paired rows):** `v2.7.1 38M` achieves **`83.06 ± 3.25%` `[82.03, 84.03]` Macro MC / `51.37 ± 4.89%` `[50.54, 52.20]` Macro GenEM** (seed `42` peak: **`86.52% / 56.64%`**) vs matched `38M GDN(±)` at **`81.12 ± 1.71%` / `48.52 ± 4.29%`** (**`+1.94% [+0.81, +3.04]` MC, `p = 0.00080`; `+2.85% [+1.89, +3.79]` EM, `p < 1e-4`, `0/10,000` flips**), beating Ai2's `7.2x`-larger, `15.4x`-more-trained `275M GDN(±)` reference (`78.37%`) by **`+4.69 pts`** (`+8.15 pts` on `s42`). *(Honest seed disclosure: `v2.7.1` wins `2/3` seeds on Fig-2 [`s42: +6.05/+11.18`, `s137: +2.73/+3.81`], while `s2026` favors `GDN(±)` by `-2.98/-6.45`.)*
   - **Paired `S = 3` Full 4-Tier Krohn–Rhodes Hierarchy (`n = 9,216` paired rows across `r-trivial`, `aperiodic`, `solvable`, `periodic`):** `v2.7.1 38M` wins **`3/3` seeds** on Grand Mean MC across every slice with `0/10,000` bootstrap flips: **All `92.02% vs 90.38%` (`+1.65%`, `p < 1e-4`) / EM `66.87% vs 65.57%` (`+1.30%`, `p < 1e-4`)**; **OOL `89.68% vs 87.50%` (`+2.18%`) / EM `61.59% vs 58.09%` (`+3.50%`)**; **`>=1K` OOL `87.73% vs 85.10%` (`+2.63%`) / EM `56.33% vs 51.30%` (`+5.03%`)**; **All-Filler OOL (`fp > 0`, `easy/med/hard`, `n = 2,706`) `83.92% vs 80.56%` (`+3.36%`) / EM `43.87% vs 41.69%` (`+2.18%`)**; and **Strict OOD-Filler OOL (`med/hard`, `n = 1,812`) `78.64% vs 73.95%` (`+4.69% [+2.87, +6.46]`, `p < 1e-4`) / EM `26.55% vs 25.61%` (`+0.94%`, `p = 0.254` ns)**. Gains peak on group-theoretic tiers: **`solvable` OOL `+4.61% MC / +9.45% EM`, `>=1K` EM `+11.88%` (`1.51x`), `64K` MC `+11.46%` (`3/3` seeds)** and **`periodic` OOL `+2.98% MC / +3.65% EM` (`3/3` seeds MC)**.
   - **Airtight 1-Variable Causal & Deeper Iso-FLOP Controls (`s42`):** Flipping only `k=2 (L4..L9, b1=-2.5)` vs identical `k=1 + preDW` yields **`+7.62% [+5.81, +9.42]` Fig-2 Macro MC / `+4.98% [+3.52, +6.49]` EM (`p < 1e-4`, `0/10,000` flips)** and **`+65.62 pts` on `solvable 64K`** (`12.50% -> 78.12%`). Against an iso-parameter, iso-FLOP (`27.23 MF` = `1.023x` vs `27.59 MF` = `1.037x`, within `1.3%`) `L=16 GDN(±) + preDW` depth control with `+33.3%` more layers (`16` vs `12`) and `+33.3%` larger `fp32` recurrent state (`1.0000 MiB` vs `0.7500 MiB`, `77.59% / 44.09%`), `v2.7.1 s42` wins by **`+8.94% MC / +12.55% EM` (`p < 1e-4`)** (`+5.47% / +7.28%` on `S=3` mean) using `25%` fewer layers and `25%` smaller recurrent state.
   - **Strict `O(1)` VRAM & `O(N)` Speed (Gate #8):** Directly profiled on RTX 3090 (`bf16` weights, `fp32` state carry), `v2.7.1 38M` holds **`0.6615 GiB`** peak allocated VRAM at `N = 262,144` (`chunk_size = 1024`, `+0.00 MiB` activation+state growth from `4K -> 256K`) and **`1.2366 GiB`** at `chunk_size = 2048` (`101.6K tok/s`, `2.580s` for 256K tokens, `delta_state = 0.7500 MiB` exact `fp32`).
   - **Natural-Language 5-Format Generalization (Phase 3):** Trained strictly on `n <= 256` (`<= 6,144` tokens) across 5 surface formats (`409.2M` tokens, zero-CoT), `HyperDelta-RT v2.6.5` (`38.02M`, `T=4`, EMA) reaches **`80.86% MC / 47.46% EM`** on full-`1,152` `ICM` Figure-2 OOL and achieves a **5-format unweighted mean zero-CoT GenEM** of **`70.8%` (`16K`) / `32.3%` (`32K`) / `11.9%` (`64K`, `12.5%` with ICM EMA)** across `people-in-rooms`, `integer-code-modular`, `spreadsheet-cells-modular`, `cube-painting`, and `status-lights` (`0` OOM up to `1M` tokens).

> **Zero-Spin Regime Disclosure:** All `HyperDelta-RT` and matched `GDN(±)`/`GDN+`/`Transformer` models reported here are **directly task-trained on StateBench (`n <= 256`)**, matching Ai2's Figure-2 direct-trained protocol (`arXiv:2611.03094` Section 4). Whenever proprietary Frontier LLMs (`Claude Opus 5.5`, `Gemini 3.8 Flash`, `GPT-6`) or pretrained open 2.7B–7B models (`Olmo-3 7B`, `Olmo-Hybrid 7B`, `Olmicro 2.7B`) are listed alongside our results, they represent **zero-shot general-pretrained / frontier reasoning models** without StateBench training—a fundamentally different regime included strictly for external context.

---

## 2. Architecture, Mathematical Formulation & Kernel Implementation

### 2.1 Layer-Selective Sparse Rank-2 Multi-Householder Recurrence (`HyperDelta-RT v2.7.1`)

In standard `GDN(±)` (`k = 1`, `beta_max = 2.0`), each head $h \in \{1, \dots, H\}$ maintains a strictly `fp32` associative state matrix $S_t \in \mathbb{R}^{d_h \times d_h}$ updated via a single damped Householder reflection:
$$S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top, \qquad \|k_t\|_2 = 1, \quad \alpha_t \in (0, 1), \quad \beta_t \in (0, 2).$$
Because $I - \beta_t k_t k_t^\top$ is a rank-1 symmetric perturbation of the identity, its spectrum is $\{1, \dots, 1, 1 - \beta_t\} \subset (-1, 1]$ with determinant $\det(I - \beta_t k_t k_t^\top) = 1 - \beta_t$. Consequently, a single step cannot realize **any** non-trivial proper rotation ($\det = +1$ holds only at $\beta_t = 0 \Rightarrow I$): while $\beta_t \to 2$ achieves eigenvalue $-1$ (involutive parity flips / $\mathbb{Z}_2$), realizing a planar rotation or 3-cycle ($A_3 / \mathbb{Z}_3 / S_5$ non-abelian generators) requires composing reflections across multiple layers or steps.

In **`HyperDelta-RT v2.7 / v2.7.1`** (`src/models/hyper_delta_v26.py`), layer $l$ with Householder rank $k_l \ge 1$ projects $(q_t, k_{t,0}, \dots, k_{t,k_l-1}, v_{t,0}, \dots, v_{t,k_l-1})$ via `delta_qkv_proj` ($\mathbb{R}^{d} \to \mathbb{R}^{(1 + 2k_l)d}$) followed by a channel-isolated causal depthwise short convolution (`groups = (1 + 2k_l)d`, `kernel = 4`, SiLU), enforces **unconditional `fp32` unit-L2 normalization** $\|k_{t,j}\|_2 = 1$ (preventing `bf16` norm drift from breaking contractivity), and executes a chained rank-$k_l$ Cartan–Dieudonné update inside the **exact same** $S_t \in \mathbb{R}^{d_h \times d_h}$ (`0` extra `delta_state` bytes):
$$S_{t,0} = \alpha_t (I - \beta_{t,0} k_{t,0} k_{t,0}^\top) S_{t-1} + \beta_{t,0} k_{t,0} v_{t,0}^\top,$$
$$S_t = S_{t,1} = (I - \beta_{t,1} k_{t,1} k_{t,1}^\top) S_{t,0} + \beta_{t,1} k_{t,1} v_{t,1}^\top, \qquad o_t = q_t^\top S_t.$$

**Spectral Expressivity & Stability Guarantee:**
- **Strict Contraction:** Because $\|I - \beta_{t,j} k_{t,j} k_{t,j}^\top\|_2 \le 1$ strictly for unit-norm `fp32` keys and $\beta_{t,j} \in (0, 2)$, the composite transition operator $A_t = \alpha_t \prod_{j=k_l-1}^{0} (I - \beta_{t,j} k_{t,j} k_{t,j}^\top)$ satisfies $\|A_t\|_2 \le \alpha_t < 1$ strictly at every token.
- **Exact $SO(d_h)$ Rotations & 3-Cycles in One Step (`k_l = 2`):** At $\beta_{t,0} = \beta_{t,1} = 2$ with $\cos\theta = k_{t,0}^\top k_{t,1}$, $A_t / \alpha_t = (I - 2 k_{t,1} k_{t,1}^\top)(I - 2 k_{t,0} k_{t,0}^\top)$ has $\det = +1$ and acts as an exact $2\theta$ planar rotation in $\mathrm{span}(k_{t,0}, k_{t,1}) \subset SO(d_h)$ with complex conjugate eigenvalues $e^{\pm 2i\theta}$. Choosing $k_{t,0} = (e_0 - e_1)/\sqrt{2}$, $k_{t,1} = (e_1 - e_2)/\sqrt{2}$ realizes an exact order-3 permutation $P$ ($P^3 = I, \det P = +1$) in a single token (verified numerically to $\le 10^{-5}$ in `experiments/statebench/tests/test_v26_and_baselines.py`).

**Three Surgical Design Decisions Defining `v2.7.1`:**
1. **Selective Layer Placement (`--householder-layers 4,5,6,7,8,9`):** Keep `k_l = 1` on early memory-ingestion layers `L0..L3` and readout layers `L10..L11`, applying `k_l = 2` exclusively on the 6 middle group-transition layers `L4..L9`. This protects primary memory-bank layer `L3` from early-layer write crowding, reclaims `+88` SwiGLU FFN width (`d_ff = 816` vs dense `728`), and limits total body FLOPs overhead to **`1.037x` `GDN(±)`**.
2. **Sparse Residual Second-Reflection Init (`--b1-bias-init -2.5`):** While sub-step $j = 0$ retains `long_overwrite` gate biases (`a_bias = [1.50, 2.83, 4.17, 5.50]` $\Rightarrow \alpha_0 \in [0.818, 0.996]$; `b0_bias = [-0.4, -0.1, +0.2, +0.5]` $\Rightarrow \beta_0(0) \in [0.803, 1.245]$), sub-step $j = 1$ initializes quiet at $b_1 = -2.5$ ($\beta_1(0) = 2\sigma(-2.5) = 0.1517$). The model starts on `GDN(±)`'s `1.0x` retention manifold and learns to fire $H_1$ conditionally only on tokens requiring rank-2 rotations.
3. **Prelude-0 Residual Depthwise Context (`--no-dw-conv --prelude-dw-conv`):** Places a single `res_std`-scaled (`0.02 / sqrt(2L) = 0.00408`) causal `k=3` depthwise conv (`1,280` params) strictly on `prelude_blocks[0]` before `delta_gate_proj`, giving Layer-0 forget/write gates `[t-2, t-1, t]` 3-gram context to distinguish OOD filler headers (e.g., `// unrelated note`) from code assignments without wasting FFN parameters across `L1..L11`.

**Unified `HyperDeltaRTv26` Modular Stack:** The same codebase (`src/models/hyper_delta_v26.py`) cleanly supports: (i) all four `attn_mode` stale-copy ablation modes (`pure_delta`, `horizon_split`, `delta_veto`, `rope_w512`), (ii) arbitrary `n_prelude + n_core + n_coda` topologies—allocating **zero** recurrence parameters when `n_core_layers = 0` (`12+0+0` untied flagship `v2.7.1`, 100% DDP `static_graph=True` safe) or enabling a **convex Law #7 Banach-contractive latent core** (`v2.6.5` `1+10+1`, $e_t = \delta z_t - z_t$, scale-invariant Lyapunov brake $b = (1 + (r / r_{\max})^2)^{-1/2}$, plus optional Golden-Angle parallel worlds $K$), and (iii) per-block semantic QKV splitting for `muon_adamw` (`3`-way for $k_l = 1$ blocks, `5`-way for $k_l = 2$ blocks). All `v2.6.0–v2.7.1` checkpoints remain 100% backwards-compatible (`strict=True`, `0.00` reload diff).

### 2.2 Chunk-Streamed O(1)-VRAM Fused WY Triton Kernel & Complexity

Our kernel audit (`V26_MEMORY_AUDIT` in `experiments/statebench/kernels/triton_h_deltascan_v26.py`) identified why naive parallel WY scans OOM at `N = 256K` (`~6.98 GiB`/layer for `B=1, H=8, d_h=64, C=64`): full-sequence `fp32` QKV casts/transposes (`3.22 GiB`) plus simultaneous allocation of all `nc = 4,096` chunks of `L_buf, A, U, P, S_all, W_all, O_all` in `fp32` (`536.9 MiB` each, including `A` even during `no_grad` eval). `triton_h_deltascan_v26` eliminates every `O(N)` `fp32` bottleneck:

1. **Macro-Block Streaming (`no_grad` Eval / Prefill):** Slices `[B, H, N, d_h]` into bounded macro-chunks (`stream_chunk_tokens = 1024` or `2048`), sets `STORE_A = False` and `COMPUTE_DELTA_NORM = False` (when `delta_veto` is off), reads/writes `q, k, v, o` in native `bf16` (upcasting strictly in registers), and carries **only** the `O(1)` `fp32` recurrent state $S \in \mathbb{R}^{B \times H \times d_h \times d_h}$ (`0.7500 MiB` across all 12 layers), reducing per-layer scratch from `~6.98 GiB` to **`~12.6 MiB`** flat from `N = 4K` to `N = 256K+`.
2. **Exact `16 -> 32 -> 64` Block-Schur Triangular Inversion (`A = L^{-1}`):** Standard Neumann power squaring diverges when negative Householder eigenvalues ($\beta \in (1, 2)$) push spectral radius $\ge 1$. Our Triton kernel and CPU reference compute the **exact** unit lower-triangular inverse $A = L^{-1}$ in `fp32` via hierarchical `16 -> 32 -> 64` Block-Schur merging, guaranteeing exact stability across the entire $\beta \in (0, 2)$ range.
3. **Zero-New-Kernel `k_l`-Interleaving & `fp32` State Enforcement:** On layers with $k_l = 2$, `HyperDeltaBlockV26._forward_branch_b` interleaves $(k_{t,0}, k_{t,1})$, $(v_{t,0}, v_{t,1})$, and $(\beta_{t,0}, \beta_{t,1})$ into length-$2N$ sequences ($\log \alpha$ on even slots, `0.0` on odd; $q_t$ on odd slots, `0.0` on even) and dispatches directly into the identical `C = 64` Triton kernel—requiring **zero new CUDA/Triton kernels**. Autoregressive `N = 1` decode loops `triton_h_deltascan_step` $k_l$ times on the identical `fp32` state $S$ (enforced globally by `evaluator.py::_assert_fp32_stream_state`), matching parallel and chunked streaming passes to $\le 2.86 \times 10^{-6}$ (`fp32`, CUDA Triton & CPU) with `0.00` causal leak.

**Exact Iso-Parameter, FLOPs (`linear + chunk-WY C=64`, excl. LM head) & `bf16`-Inference State Budget (`V = 100,352`, `B = 1`):**

| Model (`V = 100,352`, `C = 64`) | Total Params | Non-Emb | `d_model / d_ff / H×d_h` | `L_eff` | Body FLOPs/tok (`vs GDN±`) | `fp32` `delta_state` (`B=1`) | Total State (`bf16` conv + `fp32` `S`) |
|---|---:|---:|---|---:|---:|---:|---:|
| `GDN(±) 38M` (`L=12, k=1`) | `38,033,760` | `12,343,648` | `256 / 904 / 4×64` | `12` | `26.62 MF` (`1.000x`) | `0.7500 MiB` | `0.8027 MiB` |
| `k=1 + preDW 38M` (`L=12, k=1`) | `38,035,040` | `12,344,928` | `256 / 904 / 4×64` | `12` | `26.62 MF` (`1.000x`) | `0.7500 MiB` | `0.8037 MiB` |
| **`v2.7.1 38M` (`L4..L9 sparse k=2`)** | **`38,031,992`** | **`12,341,880`** | **`256 / 816 / 4×64`** | **`12`** | **`27.59 MF` (`1.037x`)** | **`0.7500 MiB`** | **`0.8213 MiB`** |
| Dense `v2.7 38M` (`L0..L11 k=2`) | `38,028,944` | `12,338,832` | `256 / 728 / 4×64` | `12` | `28.56 MF` (`1.073x`) | `0.7500 MiB` | `0.8389 MiB` |
| `L=16 GDN(±) + preDW` (Gate #11) | `38,020,736` | `12,330,624` | `256 / 568 / 4×64` | `16` | `27.23 MF` (`1.023x`) | `1.0000 MiB` (`1.33x`) | `1.0713 MiB` |
| `v2.6.5 38M` (`1+10+1, T=4`) | `38,019,424` | `12,329,312` | `256 / 888 / 4×64` | `42` | `93.17 MF` (`3.501x`) | `2.6250 MiB` (`T=4`) | `2.8105 MiB` |
| Dense `v2.7 49.8M` (`d=512, e=128`) | `49,843,344` | `36,998,288` | `512 / 792 / 4×128` | `12` | `86.48 MF` (`3.249x`) | `3.0000 MiB` | `3.1777 MiB` |

*(Note on Gate #11 `L=16 GDN(±) + preDW`: because `build_matched_model` reduces `d_ff` from `904` to `568` to hold total parameters strictly at `38.02M`, `L=16` is **iso-parameter and iso-FLOP** [`27.23 MF` = `1.023x`, within `1.3%` of `v2.7.1`'s `27.59 MF`], while receiving **`+33.3%` more sequential layers [`16` vs `12`] and `+33.3%` larger `fp32` recurrent state [`1.0000 MiB` vs `0.7500 MiB`]**, directly isolating rank-2 per-layer expressivity against extra `k=1` depth.)*

---

## 3. Experimental Protocol & Fairness Guarantees

- **Strict Zero-Leakage Training (`n <= 256`):** Phase 2 formal models train exclusively on official `allenai/state-bench` training splits (`integer-code-modular` across all 4 Krohn–Rhodes tiers, `num_assignments <= 256`, `max_seq_len = 4096`) with 4-stage length curriculum (`220 -> 450 -> 900 -> 4096`), `completion_only` cross-entropy loss, AdamW (`lr = 1e-3`, cosine decay to `1e-4`, `warmup = 300`, `grad_clip = 1.0`, `ema = 0.0`, `self_distill_weight = 0.0`), `max_tokens_per_batch = 24,576`, `15,000` steps (`275.3M–276.5M` tokens).
- **Exact Iso-Parameter Matching:** All `38M` formal architectures match within `<= 0.04%` (`38.02M–38.04M` total, `12.33M–12.34M` non-embedding) via automated SwiGLU `d_ff` solving (`experiments/statebench/baselines.py`).
- **Official-Parity Evaluation (`experiments/statebench/evaluator.py`):**
  - **Full-Population Ai2 Figure-2 OOL (`n = 1,152` per seed):** Exact official `integer-code-modular--periodic` OOL filter (`num_assignments >= 256`, `filler_proportion in {0, 0.25}`, `filler_distraction in {None, easy}`), spanning 8 doubling buckets `[256, 512)` through `[32K, 64K)` (`128` rows/bucket for the first 7 buckets, `256` rows in `[32K, 64K)` across `256K–512K` token contexts). Primary metric is the exact **8-bucket macro mean** (matching Ai2 Figure 2), alongside weighted `n = 1,152` mean, greedy zero-CoT **GenEM**, and per-variable accuracy (**VA**).
  - **4-Tier Krohn–Rhodes Stratified Suite (`n = 768` per tier = `3,072` rows/seed):** Balanced across all `num_assignments` (`ID < 256`, `OOL >= 256`, `>=1K`, `64K`), all `m in {2, 4, 8, 16}`, and **all 4 filler difficulties (`None`, `easy`, `medium`, `hard`) including OOD filler (`fp > 0.25` or `medium/hard`)**.
  - **Statistical Testing:** Every paired headline delta reports `B = 10,000` paired stratified bootstrap 95% confidence intervals and exact two-sided `p`-values computed directly from aligned `example_id` `per_example.jsonl` files (`results/statebench/paired_s3_v271_vs_gdn_pm.json`).

---

## 4. Primary Results

### 4.1 Paired `S = 3` vs `S = 3` Multi-Seed Evaluation (`{42, 137, 2026}`, `12,672` Zero-OOM Rows)

#### A. Full-Population `1,152`-Row Ai2 Figure-2 OOL (`periodic`, `n = 3,456` Paired Rows)

| Metric (`n = 3,456` paired rows, `B = 10,000`) | **`v2.7.1 38M` (`1.037x` FLOPs)** | **`GDN(±) 38M` (`1.000x` FLOPs)** | **Paired Delta `[95% CI]`** | **Two-Sided `p` (`flips/10K`)** | *Ai2 `275M GDN(±)` (`4.23B`)* |
|---|---:|---:|---:|---:|---:|
| **8-Bucket Macro MC** | **`83.06 ± 3.25%`** `[82.03, 84.03]` | `81.12 ± 1.71%` `[80.08, 82.15]` | **`+1.94%`** `[+0.81, +3.04]` | **`0.00080`** (`4`) | *`78.37%`* (`v2.7.1 +4.69`) |
| **8-Bucket Macro GenEM** | **`51.37 ± 4.89%`** `[50.54, 52.20]` | `48.52 ± 4.29%` `[47.66, 49.41]` | **`+2.85%`** `[+1.89, +3.79]` | **`< 0.0001`** (`0`) | — |
| **8-Bucket Macro VA** | **`62.73 ± 6.67%`** `[62.04, 63.44]` | `61.41 ± 2.75%` `[60.71, 62.12]` | **`+1.32%`** `[+0.57, +2.06]` | **`0.00020`** (`1`) | — |
| **Weighted MC (`n = 3,456`)** | **`78.88 ± 3.25%`** `[77.78, 79.98]` | `77.37 ± 1.39%` `[76.19, 78.53]` | **`+1.50%`** `[+0.29, +2.69]` | **`0.0176`** (`88`) | — |
| **Weighted GenEM (`n = 3,456`)** | **`45.89 ± 4.62%`** `[45.14, 46.67]` | `43.37 ± 3.68%` `[42.56, 44.16]` | **`+2.52%`** `[+1.62, +3.41]` | **`< 0.0001`** (`0`) | — |

**Honest Per-Seed Breakdown (`n = 1,152` per seed):**

| Seed | `v2.7.1` Macro MC / **EM** / VA | `GDN(±)` Macro MC / **EM** / VA | Paired Delta MC / **EM** | `p` (MC / EM) | Hardware Note |
|---|---:|---:|---:|---:|---|
| **`s42`** | **`86.52 / 56.64 / 69.00%`** | `80.47 / 45.46 / 59.06%` | **`+6.05 / +11.18%`** | `< 1e-4` / `< 1e-4` | Both RTX 3090 |
| **`s137`** | **`82.57 / 50.49 / 63.47%`** | `79.83 / 46.68 / 60.74%` | **`+2.73 / +3.81%`** | `0.0018` / `< 1e-4` | Both RTX 3090 |
| **`s2026`** | `80.08 / 46.97 / 55.72%` | **`83.06 / 53.42 / 64.44%`** | `-2.98 / -6.45%` | `0.0034` / `< 1e-4` | `v2.7.1` Blackwell / `GDN(±)` 3090 |

*(Note: All `3/3` `v2.7.1` seeds exceed `80.0%` Macro MC and beat Ai2 `275M GDN(±)` [`78.37%`]. On paired Fig-2, `v2.7.1` wins `2/3` seeds strongly while `s2026` reverses by `-2.98%` MC / `-6.45%` EM—paired seed-level SD is `±4.57%` MC / `±8.85%` EM—underscoring why multi-seed reporting is essential.)*

**Per-Bucket Figure-2 OOL Scaling (`S = 3` Mean ± SD, `n = 384`/bucket, `n = 768` at `[32K, 64K)`):**

| Assignment Bucket (Approx. Tokens) | **`v2.7.1` `S=3` MC / EM** | **`v2.7.1` `s42` MC / EM** | **`GDN(±)` `S=3` MC / EM** | `Δ(S=3)` MC / EM | *Ai2 `275M GDN(±)` MC* |
|---|---:|---:|---:|---:|---:|
| `[256, 512)` (`1K–2K`) | `100.00±0.00 / 100.00±0.00` | `100.00 / 100.00` | `100.00±0.00 / 100.00±0.00` | `+0.00 / +0.00` | *`100.00`* |
| `[512, 1K)` (`2K–4K`) | `100.00±0.00 / 100.00±0.00` | `100.00 / 100.00` | `100.00±0.00 / 100.00±0.00` | `+0.00 / +0.00` | *`100.00`* |
| `[1K, 2K)` (`4K–8K`) | `100.00±0.00 /` **`99.74±0.45`** | **`100.00 / 100.00`** | `100.00±0.00 / 97.40±2.51` | `+0.00 /` **`+2.34`** | *`100.00`* |
| **`[2K, 4K)` (`8K–16K`)** | **`99.48±0.45 / 73.44±24.37`** | **`100.00 / 96.09`** | `98.70±0.90 / 58.85±25.56` | **`+0.78 / +14.59`** | *`97.06`* |
| **`[4K, 8K)` (`16K–32K`)** | **`94.01±1.97 / 25.52±7.00`** | **`96.09 / 33.59`** | `89.32±6.83 / 19.01±5.54` | **`+4.69 / +6.51`** | *`80.60`* |
| **`[8K, 16K)` (`32K–64K`)** | **`71.61±10.55 / 7.81±4.75`** | **`82.03 / 13.28`** | `63.28±6.77 / 5.99±4.30` | **`+8.33 / +1.82`** | *`60.56`* |
| **`[16K, 32K)` (`64K–128K`)** | **`53.91±10.57`** `/ 2.34±2.71` | **`64.84`** `/ 5.47` | `50.26±2.39 /` **`4.69±2.07`** | **`+3.65`** `/ -2.35` | *`51.56`* |
| `[32K, 64K)` (`128K–512K`) | `45.44±3.32 / 2.08±2.39` | `49.22 /` **`4.69`** | **`47.40±3.63 / 2.21±1.26`** | `-1.96 / -0.13` | *`37.21`* |

**Register-Width Breakdown (`n = 3,456` pooled):** `v2.7.1` wins all three non-abelian permutation widths—`m = 4` (`+1.39% MC / +5.32% EM`), `m = 8` (`+3.59% / +3.24%`), and `m = 16` (`+2.08% / +1.74%`)—while tying abelian 2-register swaps `m = 2` (`-1.04% / -0.23%`), matching Cartan–Dieudonné theory (`S_2 = Z_2` needs only rank-1 reflections, whereas `S_4, S_8, S_16` contain 3-cycles and non-abelian subgroups).

---

#### B. Full 4-Tier Krohn–Rhodes Hierarchy (`n = 9,216` Paired Rows = `3 Seeds x 4 Tiers x 768 Rows`, `0` OOM)

| Tier / Slice (`n` paired) | **`v2.7.1` `S=3` MC / EM** | **`GDN(±)` `S=3` MC / EM** | **Delta MC `[95% CI]` (`p`, wins)** | **Delta EM `[95% CI]` (`p`, wins)** |
|---|---:|---:|---:|---:|
| **Grand Mean — All (`9,216`)** | **`92.02±1.06 / 66.87±4.67`** | `90.38±0.42 / 65.57±1.23` | **`+1.65`** `[+1.15,+2.16]` (`<1e-4`, `3/3`) | **`+1.30`** `[+0.73,+1.87]` (`<1e-4`, `2/3`) |
| **Grand Mean — OOL (`5,376`)** | **`89.68±1.56 / 61.59±3.22`** | `87.50±0.35 / 58.09±1.94` | **`+2.18`** `[+1.43,+2.92]` (`<1e-4`, `3/3`) | **`+3.50`** `[+2.70,+4.30]` (`<1e-4`, `2/3`) |
| **Grand Mean — `>=1K` (`3,840`)** | **`87.73±1.80 / 56.33±2.61`** | `85.10±0.30 / 51.30±3.13` | **`+2.63`** `[+1.64,+3.62]` (`<1e-4`, `3/3`) | **`+5.03`** `[+4.01,+6.02]` (`<1e-4`, `2/3`) |
| **Grand Mean — `64K` (`384`)** | **`76.56±3.91 / 34.90±5.97`** | `73.96±4.51 / 30.99±9.32` | `+2.60` `[-1.82,+7.03]` (`0.249`) | **`+3.91`** `[+1.04,+7.03]` (`0.0146`) |
| **Grand Mean — All-Filler OOL (`fp>0`, `2,706`)** | **`83.92±2.41 / 43.87±5.07`** | `80.56±0.94 / 41.69±1.76` | **`+3.36`** `[+2.03,+4.66]` (`<1e-4`, `3/3`) | **`+2.18`** `[+1.03,+3.36]` (`<1e-4`, `2/3`) |
| **Grand Mean — Strict OOD-Filler (`med/hard`, `1,812`)** | **`78.64 / 26.55`** | `73.95 / 25.61` | **`+4.69`** `[+2.87,+6.46]` (`<1e-4`) | `+0.94` (`0.254` ns) |
| `r-trivial` All (`2,304`) | `98.35±0.27 / 80.95±4.64` | `98.26±0.20 /` **`83.33±2.10`** | `+0.09` `[-0.22,+0.39]` (`0.623`, `2/3`) | **`-2.39`** `[-3.34,-1.43]` (`<1e-4`, `2/3`)* |
| `aperiodic` All (`2,304`) | **`98.44±0.91`** `/ 76.17±6.99` | `97.66±0.98 / 76.52±2.34` | **`+0.78`** `[+0.22,+1.39]` (`0.0088`, `3/3`) | `-0.35` `[-1.69,+0.95]` (`0.626`, `1/3`) |
| `aperiodic` OOL / `64K` (`1,344`/`96`) | **`98.81 / 77.23`** (`64K` **`95.8/54.2`**) | `97.54 / 74.93` (`89.6/35.4`) | **`+1.26`** (`0.0014`) / **`+6.25`** (`0.026`) | **`+2.31`** (`0.0158`) / **`+18.75`** (`0.0006`) |
| **`solvable` All (`2,304`)** | **`89.41±2.36 / 57.34±4.55`** | `86.02±1.05 / 52.47±3.08` | **`+3.39`** `[+2.13,+4.69]` (`<1e-4`, `3/3`) | **`+4.86`** `[+3.73,+6.03]` (`<1e-4`, `2/3`) |
| **`solvable` OOL (`1,344`)** | **`85.27±3.65 / 45.54±6.07`** | `80.65±0.85 / 36.09±4.25` | **`+4.61`** `[+2.60,+6.62]` (`<1e-4`, `3/3`) | **`+9.45`** `[+7.81,+11.09]` (`<1e-4`, `3/3`) |
| **`solvable` `>=1K` (`960`)** | **`83.12±3.99 / 35.10±7.22`** | `77.29±1.00 / 23.23±6.93` | **`+5.83`** `[+3.33,+8.33]` (`<1e-4`, `3/3`) | **`+11.88`** `[+9.79,+14.06]` (`<1e-4`, `3/3`) |
| **`solvable` All-Filler OOL (`fp>0`, `687`)** | **`76.27±6.99 / 28.09±6.36`** | `68.70±2.56 / 19.94±3.50` | **`+7.57`** `[+4.22,+10.92]` (`0.0002`, `3/3`) | **`+8.15`** `[+6.11,+10.33]` (`<1e-4`, `3/3`) |
| **`solvable` Strict OOD-Filler (`med/hard`, `480`)** | **`69.58 / 12.29`** | `59.38 / 5.62` | **`+10.21`** | **`+6.67`** |
| **`periodic` All (`2,304`)** | **`81.90±0.85 / 53.04±4.89`** | `79.56±0.45 / 49.96±1.06` | **`+2.34`** `[+0.91,+3.78]` (`0.0016`, `3/3`) | **`+3.08`** `[+2.00,+4.21]` (`<1e-4`, `2/3`) |
| **`periodic` OOL (`1,344`)** | **`75.45±1.39 / 41.00±3.50`** | `72.47±0.93 / 37.35±3.03` | **`+2.98`** `[+0.74,+5.21]` (`0.0078`, `3/3`) | **`+3.65`** `[+2.08,+5.21]` (`<1e-4`, `2/3`) |
| **`periodic` `>=1K` (`960`)** | **`69.90±1.83 / 28.96±4.43`** | `66.35±1.41 / 24.69±4.33` | **`+3.54`** `[+0.73,+6.35]` (`0.0162`, `3/3`) | **`+4.27`** `[+2.29,+6.35]` (`<1e-4`, `2/3`) |
| **`periodic` All-Filler OOL (`fp>0`, `693`)** | **`63.92±2.18 / 23.67±4.77`** | `59.45±2.14 / 20.35±1.98` | **`+4.47`** `[+0.87,+8.23]` (`0.0192`, `3/3`) | **`+3.32`** `[+1.30,+5.34]` (`0.0008`, `2/3`) |
| **`periodic` Strict OOD-Filler (`med/hard`, `447`)** | **`50.78 / 5.15`** | `44.30 / 2.24` | **`+6.49`** | **`+2.91`** |

*\*Honest nuance on `r-trivial` EM: `v2.7.1` won `s42` (`82.29 vs 81.38`) and `s137` (`84.77 vs 83.07`), but `s2026` dragged the pooled 3-seed `r-trivial` EM (`75.78 vs 85.55`), producing `-2.39%` overall despite `2/3` seed wins.*

![StateBench Tiers 1-4 & OOL Scaling](figures/fig1_statebench_tier1_4_ool_scaling.png)

---

### 4.2 Exact `2x2` Causal Factorial & Gate #11 Deeper Iso-FLOP Control (`seed 42`)

To rule out confounders from (i) `pre0.dw_conv`, (ii) extra sequential depth / recurrent state, or (iii) wider state dimensions, every model below trained on exact `seed 42` (`~275–276.5M` tokens, `completion_only`, `4stage`, `0` OOM):

| Model Variant (`s42`, `~276M` tok) | Params (`d_ff`) | Body FLOPs (`vs GDN±`) | `Fig-2 1,152` Macro MC / **EM** (Wtd) | `Δ(v2.7.1 - Model)` Fig-2 (`p`) | 4-Tier Grand All MC / **EM** | 4-Tier Grand OOL MC / **EM** | `solvable` OOL / `64K` MC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v2.7.1` (`L4..L9 sparse k=2 +preDW`)** | `38.03M` (`816`) | **`1.037x`** | **`86.52 / 56.64`** (`82.38/50.87`) | *ref* | **`93.07 / 69.34`** | **`91.24 / 63.45`** | **`89.29 / 78.1`** |
| `k=1 + preDW` (**exact 1-var ctrl**) | `38.04M` (`904`) | `1.000x` | `78.91 / 51.66` (`72.92/45.92`) | **`+7.62 / +4.98`** (`<1e-4`) | `88.18 / 67.42` | `84.43 / 60.99` | `70.31 / 12.5` |
| `GDN(±)` (`L=12, k=1`, no `preDW`) | `38.03M` (`904`) | `1.000x` | `80.47 / 45.46` (`77.26/40.71`) | **`+6.05 / +11.18`** (`<1e-4`) | `90.85 / 64.62` | `87.89 / 57.81` | `81.25 / 62.5` |
| Dense `v2.7` (`L0..L11 k=2 +preDW`) | `38.03M` (`728`) | `1.073x` | `75.44 / 39.75` (`72.57/35.42`) | **`+11.08 / +16.89`** (`<1e-4`) | `90.23 / 60.19` | `86.89 / 50.84` | `81.25 / 75.0` |
| **`L=16 GDN(±) +preDW` (Gate #11)** | `38.02M` (`568`) | **`1.023x`** (`1.33x` `S`) | `77.59 / 44.09` (`74.39/39.50`) | **`+8.94 / +12.55`** (`<1e-4`) | `90.49 / 63.96` | `87.95 / 54.85` | `82.59 / 59.4` |
| `v2.6.5` (`1+10+1, T=4 +preDW`) | `38.02M` (`888`) | `3.501x` | `75.93 / 44.53` (`72.05/40.19`) | `+10.59 / +12.11` | `88.12 / 67.29` | `83.93 / 58.26` | `68.97 / 37.5` |
| Dense `v2.7 49.8M` (`d=512, dh=128`) | `49.84M` (`792`) | `3.249x` | `69.82 / 38.18` (`66.23/34.03`) | `+16.70 / +18.46` | `87.53 / 68.03` | `82.65 / 58.65` | `68.30 / 40.6` |

**Causal Interpretation:**
- `pre0.dw_conv` alone (`k=1 + preDW` vs `GDN(±)`) boosts mid-range GenEM (`45.46 -> 51.66%`) **at the cost of collapsing ultra-long horizon tracking** (`[32K, 64K)` Fig-2 MC `51.6 -> 25.0%`; `solvable 64K` `62.5 -> 12.5%`).
- Adding **dense** `k=2` across `L0..L11` (`75.44%` at `38M`, `69.82%` at `49.8M`) restores `64K` survival but destroys mid-range crowded `m=8, 16` tracking via early-layer double-write interference.
- **Layer-Selective Sparse `k=2` (`v2.7.1`)** is strictly super-additive: it eliminates the `k=1+preDW` ultra-long collapse (`+24.2` pts at `[32K, 64K)`, `+65.6` pts on `solvable 64K`) while sweeping all 4 register widths `m in {2, 4, 8, 16}` (`+11.5 / +10.4 / +9.4 / +6.6` MC over `k=1+preDW`, `0/10,000` bootstrap flips) and crushing the iso-FLOP, `+33.3%`-deeper, `+33.3%`-larger-state `L=16 GDN(±)` control (`+8.94 MC / +12.55 EM`, `p < 1e-4`) using `25%` fewer layers and `25%` smaller recurrent state.

---

## 5. Mechanistic Proof: Why Layer-Selective Sparse Rank-2 Works

### 5.1 Frozen-State Linear-Probe Anatomy (`GDN(±) 38M`, `periodic` OOL)

Before designing `v2.7.1`, we ran zero-shot ID-trained Ridge probes (`ID [128..1K)` -> zero-shot OOL `[2K..16K)`, `active_set = exact set(final_state)`) across all 12 layers of `GDN(±) 38M`:
1. **Primary Memory-Bank Readout Lives at `L3`:** Layer-by-layer residual decoding `x_l` jumps sharply from `L2` (`9.4%` ID) to **`L3` (`83.0%` ID, `70.6%` @ `2K`, `35.9%` @ `4K`)**, refining across `L4..L10` (`+5..+10 pts`).
2. **Error Decomposition (`[2K, 16K)`):** At `[2K, 4K)` and `[4K, 8K)`, **`73.1%` and `58.2%` of all teacher-forced errors are in-set variable swaps** (predicting another live register's value, with `+10.6..+20.6 pts` still in Top-5 logits), while query vectors do **not** drift (`cos(q_OOL, q_ID) = 0.995–0.997`) and hidden linear slack in `h_final` / `x_0..x_11` is minimal (`<= +2.9 pts`). By `[8K, 16K)` (`33K–41K` tokens), `67.1%` of errors become true prefix state decay. Thus, improving `GDN(±)` requires **sharpening prefix swap transitions without polluting `L0..L3` memory storage**.

### 5.2 Direct Post-Intervention Gate, State-Norm & Schema-Retention Verification (`m=16`, `4,096` tok, `fp=0.25 fd=easy`)

Inspecting the exact same `m=16` (`3,260` code / `836` filler tokens) prefix across all three `276.5M`-token `s42` checkpoints confirms every link in the causal chain:

| Mechanistic Measurement (`m=16, 4K` tok) | `GDN(±) 38M` (`k=1`) | Dense `v2.7` (`L0..L11`) | **`v2.7.1` (`L4..L9, b1=-2.5`)** | Causal Effect (`v2.7.1` vs Dense) |
|---|---:|---:|---:|---|
| Full-`1,152` Fig-2 Macro MC / EM | `80.47 / 45.46%` | `75.44 / 39.75%` | **`86.52 / 56.64%`** | **`+11.08 MC / +16.89 EM`** |
| Global write load `mean(b0+b1)` (code / fil) | `0.808 / 0.685` | `1.345 / 0.835` | **`0.880 / 0.759`** | **`-34.6%` code write load** (`1.09x` `GDN±`) |
| `L0..L3` mean filler writes | `0.469` | `0.887` | **`0.348`** | **`-2.55x`** (`1.35x` cleaner than `GDN±`) |
| Primary readout layer `L3` filler writes | `0.391` | `1.363` (`0.546+0.817`) | **`0.259`** | **`-5.26x`** |
| Primary readout layer `||S_L3||_F` (`max ||S||_F`) | `46.4` (`129.4`) | `185.0` (`185.0`) | **`73.4` (`131.8`)** | **`-2.52x` `||S_L3||_F`** |
| FFN width `d_ff` / mean `||W_down||_F` | `904` / `20.28` | `728` / `17.92` | **`816` / `18.80`** | **`+88 d_ff`**, `+4.9% ||W_down||_F` |
| `20.5K`-tok `aperiodic m=2` schema-forgetting cases | `4/4` exact | `0/4` (`c,d` hallucinated) | **`4/4` exact (`100%`)** | **100% cured** |

**Emergent Conditional `b_1` Selectivity on `L4..L9` (`v2.7.1` vs Dense `v2.7 L4`):**

| Layer (`k=2`) | `a_H3` code / fil (`<0.99` c/f) | `b_1` by token: `var / <- / ; / filler` | `b_1 > 1.5` (code / **filler**) | `cos(k_0, k_1)` | Learned `b1_bias` (`H0..H3`) |
|---|---:|---:|---:|---:|---|
| **`L4`** (`v2.7.1`) | `0.9997 / 1.0000` (`0.0 / 0.0%`) | **`0.13 / 0.01 / 0.01 / 0.01`** | `0.9% /` **`0.0%`** | `+0.070` | `[-2.55, -2.56, -2.60, -2.67]` |
| *(Dense `v2.7 L4`)* | *`0.9974 / 1.0000`* (`4.4 / 0.0%`) | *`1.07 / 0.74 / 1.42 / 1.03`* | *`42.3% / 28.8%`* | *`+0.117`* | *`[-0.4..+0.5]`* |
| **`L5`** (`v2.7.1`) | `0.9999 / 1.0000` (`0.1 / 0.0%`) | `0.17 / 0.05 / 0.13 / 0.42` | `1.4% / 20.7%` | `+0.078` | `[-2.46, -2.49, -2.64, -2.74]` |
| **`L6`** (`v2.7.1`) | `0.9879 / 0.9706` (`47.1 / 92.6%`) | **`0.17 / 0.08 / 0.10 / 0.03`** | `0.7% /` **`0.0%`** | `+0.060` | `[-2.52, -2.59, -2.60, -2.60]` |
| **`L7`** (`v2.7.1`) | `0.9962 / 0.9998` (`1.9 / 0.0%`) | **`0.11 / 0.07 / 0.04 / 0.01`** | `0.0% /` **`0.0%`** | `+0.060` | `[-2.59, -2.55, -2.62, -2.54]` |
| **`L8`** (`v2.7.1`) | `0.9821 / 0.9515` (`39.4 / 96.2%`) | `0.40 / 0.54 / 0.70 / 0.92` | `10.5% / 46.0%` | `+0.049` | `[-2.52, -2.51, -2.68, -2.44]` |
| **`L9`** (`v2.7.1`) | `0.9994 / 0.9999` (`0.7 / 0.0%`) | **`0.39 / 0.03 / 0.08 / 0.05`** | **`3.2% / 0.0%`** | `+0.090` | `[-2.45, -2.58, -2.49, -2.63]` |

Across `L4, L6, L7, L9`, learned `b1_bias` remains near `-2.55` while `W_b1` fires **`5.7x–13.0x` more strongly on variable tokens (`a..p, TMP`) than on `<-`, `;`, or filler** (`0.0%` filler Householder reflections `b_1 > 1.5`, compared to `28.8%` in dense `v2.7 L4`), with near-orthogonal second keys (`cos(k_0, k_1) = +0.05..+0.09`, forming ~85° planar rotation planes). Simultaneously, `8/12` layers (`L0..L5, L7, L9, L11`) maintain `a_H3 = 0.9956–1.0000` (`0.0% < 0.99` on filler), while `L6` and `L8` specialize as dedicated short-horizon scratchpad/filler-clearing layers.

---

## 6. Controlled Mechanistic Ablations A, B, and C

### 6.1 Ablation A & C — Spectral Expressivity (`β <= 1` vs `β <= 2` vs `k=2`) & Stale-Copy Cure (`p2c` 35M Matched `107M`-Token Suite, `periodic n = 768`)

| Ablation | Architecture (`35M` iso-param, `p2c` suite) | OOM (`4` tiers) | `periodic` All MC / **EM** | `periodic` ID MC / EM | `periodic` OOL MC / **EM** | `periodic >=1K` MC / EM | `solvable` All MC / EM |
|---|---|---:|---:|---:|---:|---:|---:|
| **A (Attn)** | `Standard Transformer (RoPE)` | `31` | `19.56 / 0.26` | `22.19 / 0.31` | `17.67 / 0.22` | `15.99 / 0.00` | `24.63 / 0.00` |
| **A (`β<=1`)** | `GDN+` (`β in (0, 1)`) | `0` | `63.02 / 25.52` | `86.25 / 53.75` | `46.43 / 5.36` | `43.12 / 4.38` | `75.26 / 30.21` |
| **A (`β<=2`)** | `GDN(±)` (`β in (0, 2)`, `T=1`) | `0` | `71.35 / 40.89` | — | — | — | `77.08 / 41.02` |
| **C (Hybrid)** | `v2.5` Control (`RoPE W=512`, `T=4`) | `0` | `74.87 / 41.41` | `90.94 / 67.19` | `63.39 / 22.99` | `52.81 / 9.06` | `86.07 / 41.15` |
| **C (Hybrid)** | `v2.6.3` Horizon Split (`W=32`, `T=4`) | `0` | `57.81 / 33.33` | `89.38 / 70.62` | `35.27 / 6.70` | `21.88 / 2.19` | `57.03 / 20.57` |
| **C (Hybrid)** | `v2.6.3` Delta-Veto (`T=4`) | `0` | `70.31 / 44.27` | `89.06 / 72.81` | `56.92 / 23.88` | `45.62 / 8.44` | — |
| **C (Pure)** | `v2.6.3` Pure-Delta (`T=4`) | `0` | **`76.95 / 46.48`** | `89.69 / 75.94` | **`67.86 / 25.45`** | **`59.06 / 9.38`** | **`86.33 / 48.18`** |

- **Ablation A:** Extending $\beta \in (0, 1) \to (0, 2)$ delivers `+8.33% MC / +15.37% EM` on `periodic` (`GDN+ -> GDN(±)`), while Quadratic RoPE Transformers collapse to chance (`19.56%` MC, `0.26%` EM, `31` OOMs across the 4 tiers).
- **Ablation C (Stale-Copy Cure):** Any sliding-window softmax attention branch (`Horizon W=32`: `35.27%` OOL; `Delta-Veto`: `56.92%` OOL; `RoPE W=512`: `63.39%` OOL) creates a stale-value copy shortcut that underperforms pure `H-DeltaScan` (`67.86%` OOL at `p2c`, climbing to `76.56%` OOL in `v2.7.1`).

### 6.2 Ablation B — Test-Time Latent Depth `T = 1 -> 16` & Law #7 Banach Contraction

| Model (`periodic`, matched `example_id` across `T`) | `n` | `T=1` All (OOL) | `T=2` All (OOL) | `T=4` All (OOL) | `T=8` All (OOL) | `T=16` All (OOL) | `T=1 -> 16` OOL MC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v2.6.3` No-Lyapunov (`p2c`) | `192` | `69.27/38.54` (`59.82`) | `69.79/38.02` (`60.71`) | `69.79/38.02` (`59.82`) | `71.35/38.02` (`61.61`) | `70.31/38.54` (`59.82`) | `+0.00` (flat/osc.) |
| `v2.6.3` Lyapunov (`p2c`) | `192` | `72.40/42.71` (`62.50`) | `73.44/42.71` (`64.29`) | `74.48/42.71` (`66.07`) | `72.92/43.23` (`63.39`) | `72.92/36.98` (`62.50`) | `+0.00` (EM `-5.73` drop) |
| **`v2.6.5` Banach `38M` (`p2h`)** | `208` | `70.19/45.19` (`57.81`) | `71.15/45.19` (`59.38`) | `70.67/45.67` (`58.59`) | `71.63/46.63` (`60.16`) | **`72.12/45.19` (`60.94`)** | **`+3.13 pts`** (0 collapse!) |
| `v2.6.5` Banach `49M` (`2+8+2`) | `192` | `72.40/46.88` (`57.14`) | `72.40/46.88` (`57.14`) | `71.88/46.35` (`57.14`) | `71.88/46.35` (`58.04`) | `71.88/45.83` (`58.04`) | `+0.90 pts` (0 collapse!) |

**Honest Assessment of Latent Recurrence:** Convex Law #7 Banach contraction (`v2.6.5`) eliminates the `T=16` generative collapse seen in `v2.6.3` (`-5.73 pts` EM -> `0.00` drop) and delivers net-positive `T=1 -> 16` OOL MC scaling (`+3.13 pts`, `57.81% -> 60.94%` on `n=208`, with a minor dip at `T=4` [`58.59%`] `< T=2` [`59.38%`], zero `T=16` collapse, and peak GenEM `+1.44 pts` at `T=8`). However, on single-format formal `integer-code-modular`, running `T=4` across 10 core layers (`3.501x` body FLOPs) trails `T=1` `v2.7.1` (`1.037x` FLOPs) by `>10 pts` on Figure-2 OOL (`75.93%` vs `86.52%`), whereas on **5-format heterogeneous natural language** (Section 7), the tied `T=4` Banach core + EMA regularizer dramatically outperforms untied `T=1` `v2.7.1` at `lr=1e-3`.

![Mechanistic Ablations A, B, and C](figures/fig2_mechanistic_ablations_abc.png)

---

## 7. Phase 3: Natural-Language 5-Format Generalization & Zero-Spin Frontier Comparison

Models were trained strictly on `n <= 256` (`max_seq_len = 6,144`, `20,000` steps, `409.2M` tokens pooled across 5 surface forms: `integer-code-modular`, `people-in-rooms`, `spreadsheet-cells-modular`, `cube-painting`, `status-lights`) and evaluated strictly **zero-CoT** up to `1M` tokens (`0` OOM across all `3,864` `v2.6.5` rows and `5,978` `v2.7.1` rows):

### 7.1 Per-Format `periodic` Generalization (`colab_p3_v265` `T=4` Champion vs `colab_p3_v271` `T=1`)

| Format (`periodic`) | Model (Mode) | `n` | All MC / **EM** | ID (`<256`) | OOL (`>=256`) | **`16K`** MC/**EM** | **`32K`** MC/**EM** | **`64K`** MC/**EM** | `128K` / `256K` EM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`people-in-rooms`** | `v2.6.5` RAW | `754` | `84.75 /` **`66.71`** | `99.35 / 96.41` | `74.78 /` **`46.43`** | `100.0 /` **`79.7`** | `90.3 / 14.5` | `46.9 / 0.0` | `1.7 / 3.6` |
| | `v2.6.5` EMA | `754` | **`85.54`** `/ 66.05` | `99.35 / 96.08` | **`76.12`** `/ 45.54` | `100.0 / 75.0` | `90.3 / 14.5` | `53.1 / 0.0` | `0.0 / 3.6` |
| | `v2.7.1` EMA | `754` | `76.26 / 61.54` | `96.41 / 92.48` | `62.50 / 40.40` | `96.9 / 48.4` | `64.5 / 8.1` | `25.0 / 0.0` | `0.0 / 0.0` |
| **`integer-code-modular`** | `v2.6.5` RAW | `768` | `80.99 / 52.47` | `91.25 / 72.81` | `73.66 / 37.95` | `83.6 / 18.0` | `66.7 / 9.5` | `44.6 / 3.1` | `2.9 / 3.4` |
| | `v2.6.5` EMA | `768` | **`82.16 / 55.34`** | `91.56 / 74.06` | **`75.45 / 41.96`** | `85.2 /` **`34.4`** | `66.7 / 9.5` | **`50.8 / 6.2`** | `2.9 / 3.4` |
| | `v2.7.1` EMA | `768` | `76.69 /` **`56.25`** | `89.69 /` **`79.69`** | `67.41 / 39.51` | `85.2 / 23.0` | `47.6 / 9.5` | `32.3 / 3.1` | `2.9 / 0.0` |
| **`spreadsheet-cells`** | `v2.6.5` RAW | `208` | **`79.81 / 65.38`** | `93.75 / 92.50` | **`71.09 / 48.44`** | **`100.0 / 100.0`** | **`100.0 / 62.5`** | **`87.5 / 25.0`** | `0.0 / 0.0` |
| | `v2.7.1` EMA | `208` | `75.96 / 59.13` | `97.50 / 92.50` | `62.50 / 38.28` | `100.0 / 75.0` | `87.5 / 25.0` | `56.2 / 6.2` | `0.0 / 0.0` |
| **`cube-painting`** | `v2.6.5` RAW | `208` | **`79.81 / 57.21`** | `100.00 / 87.50` | **`67.19 / 38.28`** | **`100.0 / 81.2`** | **`93.8 / 37.5`** | **`62.5 / 12.5`** | `6.2 / 0.0` |
| | `v2.7.1` EMA | `208` | `75.96 / 46.63` | `95.00 / 80.00` | `64.06 / 25.78` | `100.0 / 43.8` | `75.0 / 6.2` | `43.8 / 0.0` | `0.0 / 0.0` |
| **`status-lights`** | `v2.6.5` RAW | `208` | `75.96 / 56.25` | `96.25 / 86.25` | `63.28 /` **`37.50`** | `100.0 / 75.0` | `93.8 /` **`37.5`** | `62.5 /` **`18.8`** | `0.0 / 0.0` |
| | `v2.7.1` EMA | `208` | **`79.33`** `/ 56.25` | `100.00 / 87.50` | **`66.41`** `/ 36.72` | `100.0 /` **`87.5`** | `100.0 / 31.2` | **`75.0`** `/ 6.2` | `0.0 / 0.0` |

- **Cross-Format Positive Transfer (`colab_p3_v265` on Full-`1,152` `ICM` Figure-2 OOL):** **`80.86% [78.96, 82.67]` Macro MC / `47.46% [45.75, 49.12]` EM** (`77.34 / 42.45%` wtd), improving `+4.93 MC / +2.93 EM` over single-format `v2.6.5` (`75.93 / 44.53%`) despite `~3.4x` fewer `icm`-specific tokens. By contrast, `colab_p3_v271` (`lr=1e-3`, `T=1`, zero KD) overfit ID (`ICM` ID EM `79.69%` vs `74.06%`) and reached `71.29% / 41.89%` Fig-2, indicating that multi-format `6,144`-token training benefits from stronger regularization (`lr=6e-4`, tied depth, or mild KD).

### 7.2 Zero-Spin External Context vs Proprietary Frontier LLMs (Ai2 Fig. 5, `periodic`) & Open Pretrained Models (Ai2 Fig. 4)

| Model & Regime (Explicitly Separated) | `16K` GenEM | `32K` GenEM | `64K` GenEM | `128K` / `256K` GenEM |
|---|---:|---:|---:|---:|
| **`v2.7.1 38M` (`s42`, Formal Direct-Trained `<=4K`, `ICM` Fig-2, Zero-CoT)** | **`96.1%`** | **`33.6%`** | **`13.3%`** | `5.5%` / `4.7%` |
| **`v2.6.5 38M` (5-Fmt Direct-Trained `<=6K`, 5-Fmt Unweighted Mean RAW, Zero-CoT)** | `70.8%` | **`32.3%`** | **`11.9%`** (`12.5%` EMA) | `2.2%` / `1.4%` |
| **`v2.6.5 38M` (5-Fmt Direct-Trained `<=6K`, 4-NL Mean excl. `ICM`, Zero-CoT)** | `84.0%` | `38.0%` | `14.1%` | `2.0%` / `0.9%` |
| *Claude Opus 5.5 (Zero-Shot Proprietary Frontier LLM, Ai2 Fig. 5, `N=30`/pt)* | *`83.33%`* | *`26.67%`* | *`3.33%`* | *—* |
| *Gemini 3.8 Flash (Zero-Shot Proprietary Frontier LLM, Ai2 Fig. 5, `N=30`/pt)* | *`13.33%`* | *—* | *—* | *—* |
| *GPT-6-Sol / GPT-6-Luna (Zero-Shot Proprietary Frontier LLMs, Ai2 Fig. 5)* | *`6.67%` / `0.00%`* | *`0.00%` / —* | *—* | *—* |

- **Figure-4 `max_across_formats` 5-Way MC Context:** `colab_p3_v265` (`38M` 5-format direct-trained `<= 6K`) scores **`100.0%` (`16K`) / `100.0%` (`32K`) / `87.5%` (`64K`) / `57.1%` (`128K`) / `51.7%` (`256K` EMA)**, whereas general-pretrained zero-shot `Olmo-3 7B`, `Olmo-Hybrid 7B`, and `Olmicro 2.7B` remain near random 5-way chance (`17–26%`) on `periodic`. *(Again, direct StateBench training vs general zero-shot pretraining are distinct regimes.)*

![v2.7.1 Mechanistic b1 Selectivity & Phase 3 5-Format NL](figures/fig3_v271_mechanistic_and_nl_5format.png)

---

## 8. Gate #8: Strictly O(1) VRAM & O(N) Speed Scaling (`1K -> 256K` Tokens)

Directly measured on a single NVIDIA RTX 3090 (`24 GB`, `bf16` weights/compute, `fp32` recurrent state carry enforced, `100%` finite logits, `0` OOM) from `results/statebench/runs/p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42/memory_profile_256k.json`:

| Context `N` | `v2.7.1` `cs=1024` Peak VRAM | `v2.7.1` `cs=1024` Speed | `v2.7.1` `cs=2048` Peak VRAM | `v2.7.1` `cs=2048` Speed | `GDN(±)` `cs=2048` Peak VRAM | `GDN(±)` `cs=2048` Speed |
|---:|---:|---:|---:|---:|---:|---:|
| `1,024` | `0.6577 GiB` | `78.8K tok/s` (`0.013s`) | `0.6577 GiB` | `73.3K tok/s` (`0.014s`) | `0.6577 GiB` | `101.8K tok/s` (`0.010s`) |
| `4,096` | `0.6586 GiB` | `91.8K tok/s` (`0.045s`) | `1.2337 GiB` | `89.1K tok/s` (`0.046s`) | `1.2337 GiB` | `121.8K tok/s` (`0.034s`) |
| `16,384` | `0.6586 GiB` | `95.8K tok/s` (`0.171s`) | `1.2338 GiB` | `99.6K tok/s` (`0.165s`) | `1.2338 GiB` | `138.2K tok/s` (`0.118s`) |
| `65,536` | `0.6590 GiB` | `96.2K tok/s` (`0.681s`) | `1.2342 GiB` | `100.8K tok/s` (`0.650s`) | `1.2342 GiB` | `141.5K tok/s` (`0.463s`) |
| `131,072` | `0.6595 GiB` | `96.5K tok/s` (`1.358s`) | `1.2347 GiB` | `101.5K tok/s` (`1.291s`) | `1.2346 GiB` | `142.3K tok/s` (`0.921s`) |
| **`262,144`** | **`0.6615 GiB`** | **`96.6K tok/s` (`2.715s`)** | **`1.2366 GiB`** | **`101.6K tok/s` (`2.580s`)** | **`1.2366 GiB`** | **`142.7K tok/s` (`1.836s`)** |

- **Exact `O(1)` Memory:** From `4K -> 256K` (`64x` sequence length), activation+state memory above base (`peak_above_base_mib`) grows by **`+0.00 MiB`** (`590.64 MiB` at `cs=1024`; `1179.64 MiB` at `cs=2048`), with identical `0.7500 MiB` (`786,432 B`) `fp32` `delta_state` as `GDN(±)` (total state `0.8213 MiB` vs `0.8027 MiB`, `+19 KiB` for `k=2` short-conv ring buffers on `L4..L9`).
- **Exact `O(N)` Time:** `256K / 64K` throughput ratio is **`1.0074x`** (`cs=2048`) and **`1.0034x`** (`cs=1024`); `v2.7.1` runs at `0.712x` `GDN(±)` wall-clock speed (`2.58s` vs `1.84s` for `256K` tokens) while delivering `+6.05 MC / +11.18 EM` (`s42`) and `+1.94 MC / +2.85 EM` (`S=3`).

---

## 9. Limitations & Honest Disclosures

1. **Seed Variance (`s2026` Reversal on Figure-2):** While `v2.7.1` wins `3/3` seeds on 4-tier Grand Mean MC, `solvable` OOL MC/EM, and `periodic` mixed-filler OOL MC, and beats Ai2 `275M` on `3/3` seeds (`86.52%`, `82.57%`, `80.08%`), seed `2026` trailed `GDN(±) s2026` on clean Figure-2 (`80.08%` vs `83.06%`) and `r-trivial` EM (`75.78%` vs `85.55%`). Note also that `v2.7.1 s2026` trained on Blackwell (`cu130`) whereas `GDN(±) s2026` trained on RTX 3090 (`cu128`).
2. **Ultra-Long `[32K, 64K)` `periodic` Plateau:** On `S=3` Figure-2 `[32K, 64K)` (`128K–512K` tokens), `v2.7.1` (`45.44%`) and `GDN(±)` (`47.40%`) are statistically tied (`-1.96%`, `p = 0.22` on mixed-filler `64K`), while `v2.7.1`'s main gains concentrate in `[2K, 32K)` (`8K–128K` tokens) and `solvable` (`+11.46%` at `64K`).
3. **Multi-Format Phase 3 Sensitivity:** `v2.7.1` trained at `lr = 1e-3` without KD overfit ID on the 5-format `6,144`-token NL mix (`71.29%` Fig-2 vs `v2.6.5`'s `80.86%`). Tuning `lr` (`6e-4`) and EMA/regularization for multi-format `v2.7.1` remains clean future work.
4. **Regime Scope:** All models are specialized `38M` state-tracking models directly trained on StateBench (`n <= 256`), not general-purpose pretrained LLMs.

---

## 10. Reproducibility & Artifacts

- **End-to-End CPU Verification & Saved-Run Regeneration (`CUDA_VISIBLE_DEVICES=-1`, 0 MB GPU):**
  ```bash
  # Full CPU unit & integration test suite (iso-param, Cartan-Dieudonne SO(d), streaming parity, Muon, DDP)
  CUDA_VISIBLE_DEVICES=-1 python -m pytest -q experiments/statebench/tests/

  # 6-Gate CPU smoke check (zero-leakage split builder, iso-param, Householder, streaming fork, 2-step round-trip, plots)
  CUDA_VISIBLE_DEVICES=-1 python scripts/reproduce_statebench_sota.py --mode cpu-smoke

  # Recompute all tables, paired bootstraps, and 300-DPI publication figures from saved JSON/JSONL logs
  CUDA_VISIBLE_DEVICES=-1 python scripts/reproduce_statebench_sota.py --mode eval-saved
  ```
- **Flagship `v2.7.1` Training Command (`38,031,992` params, exact `s42 / s137 / s2026` CLI flags):**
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
- **Official-Parity Streaming Evaluation (`fp32` State Carry Enforced, `0` OOM up to `256K–1M` tokens):**
  ```bash
  LRT_TRITON_SCAN=1 python experiments/statebench/evaluator.py \
    --ckpt <OUT_DIR>/last.pt --hf-config integer-code-modular--periodic \
    --hf-split test --joiner '\n' --device cuda --dtype bfloat16 \
    --chunk-size 2048 --compare-mode direct_trained \
    --output-json <OUT_DIR>/eval_periodic_fig2_full1152_T1.json
  ```
- **Key Artifacts (Relative Repository Paths):**
  - Core Architecture & Fused WY Kernel: [`src/models/hyper_delta_v26.py`](../../src/models/hyper_delta_v26.py), [`experiments/statebench/kernels/triton_h_deltascan_v26.py`](../../experiments/statebench/kernels/triton_h_deltascan_v26.py), [`experiments/statebench/baselines.py`](../../experiments/statebench/baselines.py)
  - Paired `S=3` Bootstrap Summary: [`results/statebench/paired_s3_v271_vs_gdn_pm.json`](paired_s3_v271_vs_gdn_pm.json)
  - Full Analysis Summary: [`results/statebench/analysis_summary.json`](analysis_summary.json)
  - Staged HF Model Card: [`results/statebench/HF_MODEL_CARD_STAGED.md`](HF_MODEL_CARD_STAGED.md)
  - Draft Ai2 Author Outreach (Local Review Only): [`results/statebench/AI2_AUTHOR_OUTREACH_DRAFT.md`](AI2_AUTHOR_OUTREACH_DRAFT.md)
  - Publication Figures (300 DPI): [`fig1_statebench_tier1_4_ool_scaling.png`](figures/fig1_statebench_tier1_4_ool_scaling.png), [`fig2_mechanistic_ablations_abc.png`](figures/fig2_mechanistic_ablations_abc.png), [`fig3_v271_mechanistic_and_nl_5format.png`](figures/fig3_v271_mechanistic_and_nl_5format.png)
  - 256K `O(1)` VRAM Profile: [`memory_profile_256k.json`](runs/p2i_v271_38M_sparse_k2_L4to9_15k_275M_s42/memory_profile_256k.json)
