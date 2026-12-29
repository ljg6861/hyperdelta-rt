# Scientific Proof & Falsification Protocol (`EVAL_PROTOCOL.md`)

**Project:** Latent-Space Recurrent Transformer (Zero Chain-of-Thought)  
**Owner:** `@verifier` (Independent Reviewer, Protocol Designer & Auditor)  
**Scope:** Non-negotiable scientific standards governing benchmarks, baselines, training, evaluation, ablations, mechanistic diagnostics, and breakthrough claims across `src/` and `results/`.

> **Prime Directive:** Extraordinary architectural claims require extraordinary, falsification-first proof. Any violation of **Section 2 (Anti-Leakage & Split Integrity)**, **Section 3 (Fairness & Baseline Parity)**, or **Section 5 (Reproducibility)** automatically invalidates the affected results (`VERDICT: INVALID`), regardless of headline scores.

---

## 1. Verdict Taxonomy & The 5-Pillar "Eureka / Breakthrough" Bar

Every candidate architecture is graded into exactly one verdict tier after passing all hard audit gates:

| Verdict Tier | Definition |
|---|---|
| **`INVALID`** | Fails any Anti-Leakage, Causal Mask, Zero-CoT, FLOP/Param accounting, Baseline Parity, VRAM ceiling, or Reproducibility gate. All metrics are void until fixed and re-run. |
| **`MIRAGE / INCREMENTAL`** | Passes audit gates, but gains vanish at Iso-FLOP parity, degrade real Language Modeling, collapse OOD at $4\times$–$8\times T_{\text{train}}$, rely on un-tuned baselines, or fail leave-one-out ablations. |
| **`PROMISING`** | Passes all audit gates and beats all baselines on $\ge 2$ pillars, but falls short of the quantitative breakthrough threshold on one or more of the 5 pillars. |
| **`EUREKA / BREAKTHROUGH`** | Passes **all** audit gates AND meets **every** quantitative threshold across **all 5 pillars** below, confirmed across **$\ge 3$ independent seeds** with statistical significance. |

### Quantitative Thresholds Across All 5 Pillars

#### Pillar 1: OOD Algorithmic & Depth Generalization (Pure Latent, ZERO CoT)
Evaluated across the 4 reasoning benchmarks (`s5_group`, `graph_reasoning`, `csp_sudoku` [6x6+ hard / CSP], `compositional_math`) using **strict full-instance exact match** (e.g., entire solved Sudoku grid, entire multi-digit number, final $S_5$ element, exact shortest-path distance / valid shortest-path plan):
1. **OOD Absolute Competence:** $\ge 80\%$ exact-match accuracy on $\ge 3/4$ benchmarks at $2\times$ OOD difficulty/length, and $> 50\%$ at $4\times$ OOD where the Iso-Parameter Standard Transformer drops to $< 20\%$ or near chance.
2. **Beat Standard Transformers OOD:** Macro-averaged OOD exact-match gain of **$\ge +15.0\text{ pp}$** over the Iso-Parameter Standard Transformer AND **$\ge +10.0\text{ pp}$** over the Iso-FLOP Standard Transformer (winning on $\ge 3/4$ tasks, with no regression $> 2.0\text{ pp}$ on the 4th).
3. **Beat Best Recurrent Baseline OOD:** Macro-averaged OOD exact-match gain of **$\ge +8.0\text{ pp}$** over the **strongest** individually tuned recurrent baseline (`looped_transformer`, `huginn_recurrent`, `dual_stream_recursive`) per task on the hardest OOD tier ($S_5$ length $\ge 32$, Graph hops $\ge 8$, Hard 6x6+ Sudoku/CSP requiring backtracking, Compositional Math depth $\ge 5$ / 7–8 digits), significant at $p < 0.01$.

#### Pillar 2: Test-Time Compute Scaling Monotonicity (ZERO CoT, Zero Retraining)
Evaluated without weight updates across $T_{\text{test}} \in \{1, 2, 4, 8, 16, 32, 64\}$ covering at least $[0.25\times, 4\times]$ (and up to $8\times$) of $T_{\text{train}}$:
1. **Extrapolation Gain:** Scaling $T_{\text{test}}$ from $T_{\text{train}}$ to $4\times T_{\text{train}}$ yields a statistically significant OOD exact-match gain of **$\ge +10.0\text{ pp}$** on hard OOD splits across $\ge 3/4$ reasoning tasks.
2. **Monotonicity:** Spearman rank correlation $\rho(\log_2 T_{\text{test}}, \text{OOD Accuracy}) \ge 0.85$ from $T = 1$ through $4\times T_{\text{train}}$.
3. **Extreme-Depth Non-Collapse:** At $8\times T_{\text{train}}$ (or $T_{\text{test}} = 64$), OOD accuracy stays within **$\le 2.0\text{ pp}$** of peak accuracy (no divergence or "overthinking" collapse), and latent L2 norm ratio $\|h^{(t)}\|_2 / \|h^{(1)}\|_2 \in [0.1, 10.0]$.

#### Pillar 3: Efficiency & Pareto Dominance (vs Iso-Param, Iso-FLOP & Explicit CoT)
1. **Pareto Frontier Dominance:** Strictly Pareto-dominates Iso-Param Standard, Iso-FLOP Standard, and all 3 recurrent baselines on both `(Inference FLOPs, OOD Accuracy)` and `(RTX 4080 Wall-Clock ms/example, OOD Accuracy)`.
2. **Explicit-CoT Efficiency Win:** Matches or exceeds Standard Transformer + Explicit CoT (within $\le 2.0\text{ pp}$ or strictly higher exact-match accuracy) on $\ge 2$ reasoning tasks while using **$\le 50\%$ of CoT's total inference FLOPs**, **$\le 50\%$ of CoT's wall-clock latency**, and **0 generated reasoning tokens**.
3. **Hardware Reality (RTX 4080):** Strictly **$\le 4.5\text{ GB}$** peak allocated/reserved VRAM during training and evaluation. Autoregressive KV-cache per token must be $O(1)$ in recurrence depth $T$ (or strictly $\le 1.0\times$ Iso-Param Standard Transformer KV-cache at matched context length).

#### Pillar 4: Real Language Modeling Competitiveness & Superiority
Evaluated on held-out document-disjoint real text (`language_modeling.py`, identical tokenizer, context window, and training token budget):
1. **Iso-Param Superiority:** Reduces held-out Perplexity (PPL) by **$\ge 2.0\%$ relative** (and lowers Bits-Per-Byte, BPB) vs the Iso-Parameter Standard Transformer, with **every single seed** ($\ge 3/3$) outperforming the baseline mean and paired per-document NLL test $p < 0.01$.
2. **Iso-FLOP Competitiveness & Recurrent Dominance:** Matches or beats the Iso-FLOP Standard Transformer (at worst $\le +0.5\%$ relative PPL; strictly better for full superiority) AND strictly beats the strongest Iso-FLOP recurrent baseline.
3. **Strict Causality + Test-Time Stability:** Passes the zero-future-leakage perturbation audit at all $T_{\text{test}}$, and scaling $T_{\text{test}}$ from $T_{\text{train}}$ to $2\times T_{\text{train}}$ causes zero degradation (BPB $\le$ baseline at $T_{\text{train}}$; ideally improves on high-entropy tokens).

#### Pillar 5: Mechanistic Proof & Component Necessity
1. **Ablation Necessity:** Every claimed architectural component passes leave-one-out ablation (Section 4.3); zero kitchen-sink components with $\le 0$ net gain remain.
2. **Genuine Latent Revision:** On hard OOD examples, step-wise `Wrong -> Right` logit-lens transitions exceed `Right -> Wrong` flips by **$\ge 2.0\times$**.
3. **Representation Health:** Singular-value effective rank $\text{erank}(H^{(t)}) / d \ge 0.15$ (or $\ge 50\%$ of step-1 rank) across all $t \le 8 T_{\text{train}}$ — proving no representational collapse.
4. **Adaptive Compute Validity (if halting is claimed):** Spearman $\rho(\text{steps\_used}, \text{difficulty}) \ge 0.40$ ($p < 10^{-4}$) AND achieves $\ge 25\%$ compute savings vs fixed max-$T$ with $\le 1.0\text{ pp}$ accuracy loss.
5. **Causal Intervention & Invariance:** Corrupting the proposed latent mechanism at intermediate step $t^*$ drops hard OOD accuracy by $\ge 15\text{ pp}$ more than easy ID accuracy; symmetry/relabeling perturbations change accuracy by $\le 2.0\text{ pp}$.

---

## 2. Strict Anti-Leakage, Zero-CoT & Split Integrity Rules

### 2.1 Hash-Verified Disjoint Splits & Symmetry Deduplication
Every benchmark dataset MUST be deterministically generated from an explicit `(seed, split_name, task_config)` tuple and expose a canonical string/bytes representation per example for SHA-256 hashing.
- **Exact Disjointness:** $\text{Hashes}(\text{Train}) \cap \text{Hashes}(\text{ID-Val}) = \emptyset$, $\text{Hashes}(\text{Train}) \cap \text{Hashes}(\text{ID-Test}) = \emptyset$, and $\text{Hashes}(\text{Train}) \cap \text{Hashes}(\text{OOD-Test}_k) = \emptyset$ for all $k$.
- **Task-Specific Leakage Defenses (Mandatory for `src/benchmarks/`):**
  1. **`s5_group.py` ($S_5$ Group Composition):**
     - Train lengths `4..16`, ID-Val/ID-Test length `16`, OOD lengths `24, 32, 48, 64`.
     - Canonical hash = exact word sequence `(g_1, ..., g_L)`.
     - Generator sampling must produce a near-uniform target distribution over all $|S_5| = 120$ elements (empirical KL divergence from uniform $< 0.05$ nats; chance $= 0.833\%$).
     - **Supervision Rule:** Headline pure-latent evaluation MUST supervise **final element prediction only** (ZERO autoregressive prefix decoding and ZERO intermediate prefix supervision). If auxiliary prefix supervision is ever explored in an ablation, it MUST be explicitly tagged `[AUX-PREFIX-SUP]`, applied identically to all baselines, and NEVER counted as a pure final-answer zero-CoT headline result.
  2. **`graph_reasoning.py` (Shortest Path / Multi-Hop Planning):**
     - Strict structural separation: Train max hops `1..5` (smaller graphs), OOD hops `6..12` on strictly larger graphs.
     - Node IDs MUST be randomly permuted per instance so node-index ordering cannot leak distance.
     - Canonical hash = `(canonical_edge_set, src, dst)` after sorting edges.
     - Balanced class/distance distribution (prevent trivial "unreachable" or mode-prediction shortcuts; report macro-F1 / exact distance match + valid shortest-path next-hop accuracy).
  3. **`csp_sudoku.py` (Constraint Satisfaction / Backtracking):**
     - **CRITICAL CARDINALITY RULE:** Complete $4 \times 4$ Sudoku has only **288 valid grids** total (only **2** up to symmetry). Therefore, $4 \times 4$ Sudoku is **strictly restricted to fast unit/smoke diagnostics** and CANNOT be used for OOD or breakthrough claims!
     - **Headline CSP Requirement:** Must use **$6 \times 6$ Sudoku** ($28.2\text{M}$ valid grids) and/or **hard 3-SAT / Boolean Circuit CSP**.
     - Every puzzle MUST have a **verified unique solution** (checked by an exact solver).
     - **Symmetry Deduplication:** Splits MUST be disjoint under digit relabeling (relabel solved grid digits by first-appearance order in row-major scan before hashing, plus disallow exact puzzle-clue matches).
     - **Verified Backtracking Difficulty:** Difficulty splits (`ID: easy/medium` vs `OOD: hard/minimal-clue`) MUST be certified by a deterministic constraint-propagation + backtracking solver: `OOD-Hard` puzzles MUST require **strictly $> 0$ search backtracks** (i.e., unsolvable by pure singles/local constraint propagation alone).
     - Primary metric: **Whole-grid Exact Match** (all cells correct AND valid constraints); per-cell accuracy is secondary only.
  4. **`compositional_math.py` (Nested Modular Arithmetic & Multi-Digit Carry Chains):**
     - Disjoint nesting depths (`Train: 1..3`, `OOD: 4..6`) and operand digit counts (`Train: <= 4`, `OOD: 6..8`).
     - Deduplicate by canonicalized expression string / AST hash.
     - Balanced modular residue target distribution (chance $= 1/p$).
     - Primary metric for multi-digit arithmetic: **Full-Number Exact Match** (per-digit accuracy hides carry-chain failures and is secondary only).
     - Explicit CoT formatted targets MUST live behind an opt-in flag (`format="cot"`) used ONLY for the Explicit-CoT comparator baseline.
  5. **`language_modeling.py` (Real Autoregressive LM):**
     - **Document-First Splitting:** Raw documents MUST be split into `Train / Val / Test` **before** tokenization and sequence packing/chunking. Never pack into chunks first and randomly split chunks (which leaks document continuations across splits).
     - Verify zero document-hash overlap and $< 0.1\%$ 16-token sliding-window overlap between Train and Val/Test.
     - Report both **Perplexity (PPL)** and tokenizer-invariant **Bits-Per-Byte (BPB)** (`total_nats / (total_utf8_bytes * ln(2))`).

### 2.2 Strict Causal Mask & Zero Target Leakage Audit
1. **Autoregressive Causal Perturbation Test (Mandatory for LM & all causal modes):**
   For any model operating in causal mode, given input $x = (x_1, \dots, x_N)$ and perturbed input $\tilde{x}$ differing ONLY at position $k \in \{2, \dots, N\}$:
   $$\max_{i < k} \left\| \text{logits}(x; T)_i - \text{logits}(\tilde{x}; T)_i \right\|_\infty \le \epsilon$$
   with $\epsilon = 10^{-5}$ in `fp32` (and $\le 10^{-3}$ in `bf16`), tested across **multiple recurrence depths** $T \in \{1, 2, 4, 8, 16\}$.
   - *Why this is ruthless:* Recurrent transformers frequently leak future information on step $t \ge 2$ via sequence-wide LayerNorm/RMSNorm, global memory pooling, unmasked cross-step attention, or sequence-level halting signals. Any non-zero delta at $i < k$ triggers immediate `VERDICT: INVALID`.
2. **Non-Autoregressive Target Isolation:**
   - Target labels MUST NEVER appear inside `input_ids` or `attention_mask`.
   - Padding tokens MUST be masked so changing pad-token values/contents produces zero delta on valid positions.
   - Problem difficulty / ground-truth hop count / ground-truth backtrack depth MUST NEVER be passed to the model. (Fixed-$T$ evaluation sweeps pass the same uniform scalar `num_steps=T` to all models on all examples; adaptive halting must decide when to halt strictly from `input_ids`.)

### 2.3 Strict Zero-Chain-of-Thought (Zero-CoT) Verification
For all pure-latent reasoning claims:
- `generated_reasoning_tokens == 0` (direct readout from latent state to answer tokens; no intermediate text generation).
- `num_pause_or_filler_tokens == 0` unless explicitly declared as an architectural input-padding mechanism AND given identically to every baseline (in which case it is counted in sequence length $N$ and FLOPs).
- Zero intermediate trace loss / step-by-step CoT targets during training (only final answer / final grid supervision).

---

## 3. Fairness, Accounting & Baseline Parity Rules

### 3.1 Exact Parameter Accounting (`src/metrics.py`)
Every model report MUST log and verify:
1. `total_params`: all trainable parameters (`sum(p.numel() for p in m.parameters() if p.requires_grad)`).
2. `non_embed_params`: trainable parameters excluding token embeddings and untied LM/classification heads.
3. `effective_depth`: `prelude_layers + T * core_layers + coda_layers` (for transparent disclosure alongside unique parameter count).
4. **Iso-Parameter Tolerance:** $|\text{Params}_{\text{model}} - \text{Params}_{\text{ref}}| / \text{Params}_{\text{ref}} \le 3.0\%$ on **both** `total_params` and `non_embed_params` (with identical embedding weight-tying policy across compared models).

### 3.2 Exact FLOPs Accounting (Analytical + Empirical Cross-Check)
Hand-wavy `6ND` approximations are **prohibited** because they miscount $O(N^2 d)$ attention, recurrent input-injection adapters, multi-stream mixing, memory read/write ops, and halting heads.
- `estimate_flops(model, batch_size, seq_len, num_steps)` MUST analytically count all MACs $\times 2$ across: linear projections, QKV/output projections, attention score & value matmuls ($O(N^2 d)$), MLP/SwiGLU, recurrent adapters/gates, memory operations, and output head (exact for both forward and training $\approx 3\times$ forward or exact accounting for truncated BPTT where backward passes only run on the last $k$ steps!).
- **Mandatory Audit Cross-Check:** `tests/test_harness_audit.py` will compare `estimate_flops` against PyTorch's native `torch.utils.flop_counter.FlopCounterMode` on every baseline and every novel model at $T \in \{1, 4, 8\}$. Discrepancy MUST be **$\le 10\%$** (otherwise the estimator is rejected as inaccurate).
- **Iso-FLOP Tolerance:** Forward inference FLOPs per example within **$\pm 5.0\%$** at $T_{\text{train}}$ (and separately at headline $T_{\text{test}}$ for test-time scaling comparisons).
- **Training Compute Disclosure:** Always report both **training FLOPs** (accurately reflecting truncated BPTT if used) and **inference FLOPs per example** at each $T_{\text{test}}$.

### 3.3 Zero-Handicap Baselines & Equal Tuning Budget
Every headline comparison MUST include ALL 4 baseline families, implemented cleanly without artificial handicaps:
1. **Standard Transformer (`standard_transformer.py`):** Modern Llama/GPT design (RMSNorm, SwiGLU, RoPE, SDPA/FlashAttention). Evaluated in three configurations:
   - *Iso-Parameter* ($\pm 3\%$ params)
   - *Iso-FLOP* ($\pm 5\%$ FLOPs via increased depth/width)
   - *Explicit CoT* (same parameter scale, generating explicit intermediate reasoning tokens on tasks supporting CoT).
2. **Looped / Universal Transformer (`looped_transformer.py`):** Weight-tied modern Transformer block (RMSNorm, SwiGLU, RoPE) + explicit step conditioning (step embedding / AdaRMSNorm) + optional ACT halting.
3. **Huginn Recurrent Depth (`huginn_recurrent.py`):** Faithful Geiping et al. (2025) structure — Prelude + Recurrent Core with proper input-injection adapter (e.g., concatenated/gated projection of Prelude output and recurrent state) + Coda + Sandwich/RMSNorm stabilization + randomized training depth $T_{\text{train}}$ + truncated BPTT ($k$ unrolled gradient steps).
4. **Dual-Timescale Recursive (`dual_stream_recursive.py`):** Faithful HRM/TRM structure — nested fast inner latent loop $z_L$ inside slow outer strategic loop $z_H$, explicit state coupling, deep supervision / proper gradient flow across cycles.

**Equal Tuning Budget Mandate:**
- Identical optimizer (AdamW), cosine LR schedule with warmup, gradient clipping, token/example budget, batch size, and bf16 precision policy across all models.
- **Learning Rate Sweep Parity:** Every baseline AND every novel architecture MUST undergo the **exact same** LR sweep on `ID-Val` (minimum 3 log-spaced LRs, e.g., `{3e-4, 1e-3, 3e-3}`, plus weight decay check if changed) before locking hyperparameters.
- **Zero Test-Set Peeking:** Hyperparameters, early-stopping checkpoints, and halting thresholds are selected strictly on `ID-Val`. Evaluating `OOD-Test` or `ID-Test` to pick a checkpoint or tune a hyperparameter is forbidden.

### 3.4 Multi-Seed Statistical Rigor
- **Phase 2/3 Prototyping:** 1 seed allowed; MUST be labeled `[SCREENING — NOT CLAIM-READY]`.
- **Headline / Final Claims:** Minimum **$S \ge 3$ independent random seeds** (e.g., `[42, 137, 2025]`; $S = 5$ recommended if margins on LM are tight), controlling both weight initialization and data order.
- **Reporting Mandate:** Report **mean $\pm$ sample std** AND every **individual seed score** in tables/JSONL.
- **Zero Cherry-Picking / Seed Stability:** All $S$ seeds must converge without NaN/Inf divergence. Dropping a diverged seed invalidates the claim.
- **Significance Bar:**
  - Reasoning OOD accuracy: Paired bootstrap 95% CI (10,000 resamples over test instances) + across-seed two-sided Welch's/paired $t$-test with **$p < 0.01$** (and Cohen's $d \ge 1.5$ for breakthrough margins).
  - Language Modeling BPB/PPL: **Every individual seed** beats the baseline mean AND paired per-document NLL test **$p < 0.01$**.

---

## 4. Adversarial & Mechanistic Audit Checklist

Before any architecture can be promoted to `PROMISING` or `EUREKA`, all 5 audit modules below MUST be executed and logged:

### 4.1 OOD Depth Extrapolation Stress Test ($2\times$–$8\times T_{\text{train}}$)
- Sweep $T_{\text{test}} \in \{1, 2, 4, 8, 16, 32, 64\}$ with frozen weights.
- Report: exact-match accuracy, cross-entropy loss, Spearman $\rho(\log_2 T_{\text{test}}, \text{Acc})$, peak accuracy step $T^*$, and late-step degradation $\Delta_{\text{collapse}} = \text{Acc}(T^*) - \text{Acc}(8 T_{\text{train}})$.

### 4.2 Compute-Normalized Pareto Frontier
- Plot and tabulate all models on 3 axes vs primary metric (OOD Exact Match / LM BPB):
  1. **Inference FLOPs / example**
  2. **RTX 4080 Wall-Clock Latency (ms / example)** (5 warmup iters, $\ge 20$ timed iters with `torch.cuda.synchronize()`, fixed batch size)
  3. **Peak VRAM (MB)** and **KV-Cache Footprint (bytes/token)**.
- Flag any **"FLOP Mirage"** where an architecture has low theoretical FLOPs but $> 2.5\times$ worse wall-clock latency than an Iso-FLOP Standard Transformer due to un-fused sequential memory-bound kernels.

### 4.3 Leave-One-Out Ablation Necessity Table (Anti-Kitchen-Sink Test)
For every architectural mechanism $C_1, \dots, C_m$ in the proposed model, construct an ablation replacing $C_i$ with the simplest standard baseline equivalent while keeping parameters within $\pm 3\%$:

| Variant | Mechanism Removed / Replaced | Params | OOD Acc | $4\times T$ Gain | LM BPB | Verdict |
|---|---|---|---|---|---|---|
| Full Model | None | $P$ | ... | ... | ... | Reference |
| `- C_1` | Remove $C_1$ | $P \pm 3\%$ | $\Delta_1$ | ... | ... | Necessary iff significant drop |
| ... | ... | ... | ... | ... | ... | ... |

- Any component whose removal does not significantly hurt at least one headline pillar MUST be deleted from the final architecture.

### 4.4 Latent Trajectory & Mechanistic Diagnostics
Requires `ModelOutput(..., return_latents=True)` returning per-step latent tensors (or compact per-step diagnostics for long $T$):
1. **Norm & Fixed-Point Dynamics:** Track per-step $\|h^{(t)}\|_2$, residual delta $\|\Delta h^{(t)}\|_2 = \|h^{(t)} - h^{(t-1)}\|_2$, and $\cos(h^{(t)}, h^{(t-1)})$ for $t = 1 \dots 8 T_{\text{train}}$. Verify bounded trajectories (no explosion, no premature freeze at $t=2$ on hard inputs).
2. **Effective Rank (Anti-Collapse):** For step-$t$ representations $H^{(t)} \in \mathbb{R}^{M \times d}$ (centered across tokens/batch), compute singular values $\sigma_i$, normalized spectrum $p_i = \sigma_i / \sum_j \sigma_j$, and
   $$\text{erank}(H^{(t)}) = \exp\!\left(-\sum_i p_i \log(p_i + 10^{-12})\right).$$
   Verify $\text{erank}(H^{(t)}) / d \ge 0.15$ (or $\ge 50\%$ of step-1 rank) across deep unrolling.
3. **Convergence & Self-Correction (Logit-Lens Revision Audit):** Apply the model's Coda + readout head at every intermediate step $t = 1 \dots T_{\text{test}}$ (recording per-example correctness $c_i^{(t)} \in \{0, 1\}$):
   - Count `Wrong -> Right` ($c_i^{(t)} = 0 \to c_i^{(T)} = 1$) vs `Right -> Wrong` ($c_i^{(t)} = 1 \to c_i^{(T)} = 0$) from $t=1$ (and $t=T_{\text{train}}$) to $T_{\text{test}}$.
   - Measure `First-Correct Step` distribution stratified by problem difficulty.
4. **Adaptive Compute Correlation (if halting/gating is present):**
   - Compute Spearman $\rho$ and Pearson $r$ between `steps_used` and ground-truth instance difficulty (hop count, Sudoku backtracks, math AST depth, $S_5$ length, LM token surprisal).
   - Compare adaptive halting vs fixed-$T$ at equal average FLOPs.
5. **Causal Intervention & Shortcut Falsification:**
   - **Intermediate State Perturbation:** Zeroing or shuffling the proposed latent reasoning state (e.g., workspace/memory/error signal) at step $t^* = \lfloor T/2 \rfloor$ must degrade hard OOD accuracy disproportionately vs easy ID accuracy (differential drop $\ge 15\text{ pp}$).
   - **Symmetry / Relabeling Invariance:** Randomly relabeling graph node IDs or Sudoku digits at test time must preserve accuracy within $\le 2.0\text{ pp}$.

### 4.5 Hardware Profiling Rules (RTX 4080)
- **Strict VRAM Ceiling:** `torch.cuda.max_memory_allocated() <= 4500 MB` AND `torch.cuda.max_memory_reserved() <= 4600 MB` (mandatory hard safety limit because ~7.5–8 GB is free on the shared 16 GB RTX 4080; NEVER kill user processes).
- **Mandatory GPU Serialization:** Every GPU run MUST acquire `src/gpu_lock.py` and call `torch.cuda.empty_cache()` on exit.

---

## 5. Reproducibility & Structured Logging Contract (Required for `src/trainer.py`)

Every training or evaluation run MUST emit a self-contained JSONL record in `results/` containing at minimum:
```json
{
  "run_id": "string",
  "timestamp_utc": "ISO-8601",
  "code_fingerprint": "git commit or SHA-256 of src/",
  "hardware": {"gpu": "RTX 4080", "torch": "2.x", "cuda": "12.x", "dtype": "bfloat16"},
  "task": "s5_group | graph_reasoning | csp_sudoku | compositional_math | language_modeling",
  "dataset_manifest": {"split_hashes": {"train": "...", "id_val": "...", "id_test": "...", "ood_test": "..."}, "zero_overlap_verified": true},
  "model": {"name": "...", "config": {}, "total_params": 0, "non_embed_params": 0, "weight_tied": true},
  "training": {"seed": 42, "steps": 0, "tokens_seen": 0, "lr": 0.0, "T_train": 0, "train_flops": 0, "wall_clock_sec": 0.0, "peak_vram_mb": 0.0, "diverged": false},
  "eval": {
    "id_val": {},
    "id_test": {},
    "ood_by_T": {"2": {"acc": 0.0, "loss": 0.0, "flops_per_ex": 0, "ms_per_ex": 0.0, "avg_steps": 2.0}}
  }
}
```
Re-running the exact same seed and config MUST reproduce training loss and eval metrics within deterministic tolerance (`< 1e-5` deterministic CPU/CUDA; `< 1e-3` relative under standard bf16 SDPA).

---

## 6. Automated Harness Audit Gates (`tests/test_harness_audit.py`)

Upon completion of `bench-eng`'s harness, `@verifier` will independently run `tests/test_harness_audit.py` enforcing the following mandatory gates before Phase 2/3 baseline or novel results are accepted:

1. **Gate 1 — Environment & GPU Lock:** `env_config.json` resolves to a valid CUDA PyTorch interpreter on RTX 4080; `src/gpu_lock.py` enforces cross-process mutual exclusion cleanly without stale-lock deadlocks.
2. **Gate 2 — Split Integrity & Zero-Leakage:** All 5 benchmarks generate deterministically, pass 0% SHA-256 hash overlap across Train/ID-Val/ID-Test/OOD-Test, pass symmetry/canonical dedup (Sudoku digit-relabel invariance, Graph canonical edges, LM document-level disjointness), verify unique Sudoku solutions & non-zero OOD backtrack depth (on 6x6+), verify non-degenerate target balance, and confirm zero target tokens / zero CoT tokens in pure-latent inputs.
3. **Gate 3 — Strict Causal Integrity:** All 4 baselines in causal/LM mode pass the input-perturbation audit ($\max_{i<k} |\Delta \text{logit}_i| \le \epsilon$) across $T_{\text{test}} \in \{1, 2, 4, 8, 16\}$.
4. **Gate 4 — Exact Parameter & FLOP Verification:** `count_params` matches exact PyTorch trainable/non-embedding counts; `estimate_flops` agrees with `torch.utils.flop_counter.FlopCounterMode` within $\pm 10\%$ across all 4 baselines at $T \in \{1, 4, 8\}$.
5. **Gate 5 — Baseline Fairness & Non-Handicap Audit:**
   - All baselines conform strictly to `ModelOutput(logits, aux_loss, steps_used, halt_probs, latents, metrics)` and accept arbitrary `num_steps` and `return_latents=True`.
   - Architectural fidelity verified: Standard Transformer uses RoPE + SwiGLU + RMSNorm; Looped Transformer shares core weights with step conditioning; Huginn implements Prelude + Input-Injection Core + Coda + truncated BPTT; Dual-Stream implements genuine nested $z_L / z_H$ recursion.
   - Gradient flow audit: one forward + backward step produces finite, non-zero gradients on all trainable active parameters with zero NaNs/Infs.
6. **Gate 6 — Determinism & VRAM Ceiling:** Two independent runs with identical seed produce matching outputs and losses; GPU smoke run stays strictly $\le 4500\text{ MB}$ peak VRAM.
