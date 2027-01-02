# Ai2 StateBench — Official Protocol Lock

> **Status:** LOCKED (Phase 1 Ground-Truth Specification)  
> **Scope:** Authoritative protocol for data generation, leak-free splits, tokenizer/formatting parity, scoring metrics, and baseline comparisons against Ai2 StateBench for `HyperDelta-RT v2.6` (zero-CoT) and matched iso-parameter baselines.

---

## 1. Authoritative Source Registry & Errata

Every specification in this document was verified directly against the official primary sources:

| Artifact | Verified Official Location / Pin | Notes |
|---|---|---|
| **Paper (arXiv)** | [`arXiv:2611.03094`](https://arxiv.org/abs/2611.03094) — *A Fine-Grained Hierarchy and Benchmark for State Tracking in Language Models* (Jackson Petty, William Merrill, Ashish Sabharwal; Ai2 / NYU / TTIC; Nov 2026, ICLR 2027 style) | **ERRATUM:** `arXiv:2612.02821` is *DR Tulu 2: Scaling Simulated Environments for Deep Research Agents*. The official StateBench paper is **`arXiv:2611.03094`**. |
| **Blog Post** | [`https://allenai.org/blog/statebench`](https://allenai.org/blog/statebench) (Nov 3, 2026) | Summarizes the 4-tier Krohn–Rhodes hierarchy and headline findings for open pretrained, frontier API, and directly trained 275M models. |
| **Official Generator Repo** | [`https://github.com/allenai/state-bench`](https://github.com/allenai/state-bench) (cloned read-only at `experiments/statebench/vendor/state-bench/`, gitignored) | Contains all canonical trace generators, 4-tier derivations, anti-shortcut distractor generators, 8 surface formatters, sensitivity partitioning, and Dolma tokenization scripts. |
| **HuggingFace Dataset** | [`allenai/state-bench`](https://huggingface.co/datasets/allenai/state-bench) | **Test split only** (stratified by exact OLMo-3 token length). Revisions: **`main` (StateBench v2, 4 tiers w/ `solvable`)** = `ceb0bbf5e992d2012432a82ef28a76c44ce908ef`; **`v1-lc` (3 tiers w/ RULER)** = `9d2eb42612dfcea27ffe7abef14db9d86e77d7b8`; **`v1-with-ruler`** = `4b36445e120abdc2cb664b1501ae400aac81f8c4`; `olmo-eval` v1 pin = `683d249128a0d387eda27c8cfc8c1f9df0389495`. |
| **Official Evaluator Harness** | [`allenai/olmo-eval`](https://github.com/allenai/olmo-eval) @ commit `e21cc26cde89d3f347d48d4b122d03f7d64c9761` (`src/olmo_eval/evals/tasks/state_bench_lc.py` & `src/olmo_eval/common/metrics/base.py`) | Defines exact prompt/continuation formatting and `LogprobPerTokenMCAccuracyMetric` (`acc_per_token`). |
| **Olmicro 275M–2.7B Reference** | [`allenai/olmicro-275m-base`](https://huggingface.co/allenai/olmicro-275m-base), [`allenai/olmicro`](https://github.com/allenai/olmicro) (`src/olmicro/recipes.py`, `docs/evaluation.md`, `scripts/eval/olmo_eval/suite.yaml`) | Exact architecture, training schedule, and critical **`float32` recurrent state** evaluation requirement (`mamba_ssm_cache_dtype: float32`). |
| **Machine-Readable Baselines** | `experiments/statebench/official_baselines.json` | Every plotted curve from Figures 2, 4, 5, 6, 7, and 8 extracted to ±0.01% directly from the vector PDF streams of `arXiv:2611.03094`. |

---

## 2. Exact Four-Tier Algebraic Hierarchy (Paper vs. Code Naming Lock)

StateBench structures finite-monoid word problems into a strict nested Krohn–Rhodes hierarchy:

$$\mathsf{R\text{-}trv} \;\subsetneq\; \mathsf{Aprd} \;\subsetneq\; \mathsf{Sol} \;\subsetneq\; \mathsf{Fin}$$

**CRITICAL NAMING LOCK:** The paper and the official codebase/HuggingFace dataset use slightly different strings for tiers 3 and 4. All logging and aggregation scripts MUST map cleanly between them:

| Tier | Paper Name & Symbol | Code / HF `Complexity` Enum | Krohn–Rhodes Irreducible Factors | Formal Language / Logic / Circuit Class | Canonical State Update Semantics | Expressivity Boundary (arXiv:2611.03094 §3) |
|---:|---|---|---|---|---|---|
| 1 | **R-trivial** ($\mathsf{R\text{-}trv}$) | `r-trivial` | $U_1$ only | $\mathrm{LTL}[\mathsf{past}]$ | Immutable assignment (`x <- x_0`): every subsequent write to `x` repeats its first value. | $\mathrm{SMAT}_f = \mathsf{R\text{-}trv}$ |
| 2 | **Aperiodic** ($\mathsf{Aprd}$) | `aperiodic` | $U_2$ (flip-flop) only | Star-free / $\mathrm{FO}[<] = \mathrm{LTL}$ / regular $\mathrm{AC}^0$ | Mutable assignment by constant value (`x <- K`): overwrites target with literal. | $\mathrm{SMAT}_m \subsetneq \mathsf{Aprd}$; $\mathrm{GDN}^+_f \supsetneq \mathsf{Aprd}$ (Thm 1) |
| 3 | **Soluble** ($\mathsf{Sol}$) | `solvable` | $U_2$ and cyclic prime groups $\mathbb{Z}_p$ | $\mathrm{FO}[<] + \mathrm{MOD}$ / regular $\mathrm{ACC}^0 = \mathrm{TC}^0$ (if $\mathrm{TC}^0 \neq \mathrm{NC}^1$) | Self-referential modular increment (`x <- (x + d) mod N`): target reads only itself; no inter-variable copying. | $\mathrm{AHAT}_\ell \cap \mathsf{Fin} = \mathsf{Sol}$ (Cor 1, assuming $\mathrm{TC}^0 \neq \mathrm{NC}^1$); $\mathrm{GDN}^+_f$ solves some periodic/soluble (e.g., $(aa)^*$ via rounding, Lem 3) |
| 4 | **General finite** ($\mathsf{Fin}$) | `periodic` | $U_2$ + non-abelian finite simple groups (e.g. $A_5 \subset S_5$ for $m \ge 5$) | All regular languages / $\mathrm{MSO}$ / regular $\mathrm{NC}^1$ | Assignment by reference (`TMP <- a; a <- b; b <- TMP`): eager copy between registers, generating $S_m$. | $\mathrm{GDN}^\pm_f = \mathsf{Fin}$ (requires negative eigenvalues $\beta_t \in [0, 2]$); $\mathrm{SMAT}_\ell, \mathrm{AHAT}_\ell \not\supseteq \mathsf{Fin}$ (unless $\mathrm{TC}^0 = \mathrm{NC}^1$) |

---

## 3. Exact Trace Generation, 4-Family Derivation, and Anti-Shortcut Distractors

Verified directly from `vendor/state-bench/src/state_bench/{model,generation,semantics,distractors,rendering,scheduling,io}.py`:

### 3.1 Periodic Source Trace (`generation.py`)
Every example across all 4 tiers starts from a single `periodic` source trace:
1. **Registers:** Configured `num_variables` $m \in \{2, 4, 8, 16\}$ counts **ordinary variables only**. Every swap-periodic trace ALSO allocates one scratch register at index $m$ (`temporary_variable = m`, rendered as `TMP`, `scratch cell`, `mixing cube`, `Taylor`, `buffer light`, or `temporary`). Total registers = $m + 1$.
2. **Value domain:** `num_values = 100`.
3. **Initialization:** All $m + 1$ registers receive an initial `AssignConstant` in shuffled order (`num_initial_assignments = m + 1`). Initial ordinary-variable values are sampled to maximize diversity (`min(m, num_values)` distinct values, so distinct for all $m \le 16$).
4. **Extra assignments (`num_extra_assignments` = $n$):**
   - Total operations in trace: `num_assignments` $= (m + 1) + n$.
   - A count of aperiodic constant resets $c$ is drawn **log-uniformly** from `aperiodic_constants = [1, 64]` (capped at $n - 3$), sweeping sensitivity coverage uniformly across `[~0.2, 1.0]` independent of trace length. (A separate diagnostic config `periodic_test.yaml` sets `[0, 0]` for pure periodic traces.)
   - Remaining $n - c$ reference assignments are partitioned into `swap_count = (n - c) // 3` three-step swaps (`TMP <- left; left <- right; right <- TMP`) plus `scratch_load_count = (n - c) % 3` prefix scratch loads (`TMP <- src`).
   - Swap pairs `(left, right)` are greedily balanced across ordinary variables so participation stays uniform (`_balanced_swap_pairs`).
   - Constant resets are injected over the **first 80% of swaps** (`_constant_injection_counts`), targeting the variable with the most remaining future swaps (tie-broken by fewest prior resets) and choosing a novel value absent from live ordinary registers (`_choose_constant_reset`).
5. **Query (`query_mode: all`):** Queries **all $m + 1$ registers** `(0, 1, ..., m-1, m)` in ascending index order — **including the scratch register `TMP`**.

### 3.2 Exact 4-Family Derivation (`derive_variants`)
Given one periodic source trace, the three simpler families are derived deterministically in a single forward traversal:
- **`periodic`**: original trace (`AssignConstant` + `AssignVariable`).
- **`solvable`**: every `AssignVariable(target=a, source=b)` that writes value $v$ over `a`'s current value $u$ is rewritten as `AssignIncrement(target=a, delta=(v - u) % num_values)`. Identity copies ($v = u$) become `delta = 0`. Constants stay unchanged.
- **`aperiodic`**: every `AssignVariable` is replaced by `AssignConstant(target=a, value=v)`.
- **`r-trivial`**: every assignment to `a` (after its first) is replaced by `AssignConstant(target=a, value=first_values[a])`.

**Invariance property:** `periodic`, `solvable`, and `aperiodic` hold the **exact same value in every register after every step** and share the **exact same `final_state`**. All four families share identical `num_variables`, `num_values`, `num_assignments`, target write sequence, query, and filler schedule, joining via `source_example_id` and `source_instance_id`.

### 3.3 Anti-Shortcut Multiple-Choice Distractors (`distractors.py`)
Each evaluation row provides 1 correct `completion` + 4 unique `incorrect_completions` → shuffled 5-item `choices` list + `correct_choice_index` (chance accuracy = **20.0%**):
- **Scratch register held fixed:** In every distractor, the `TMP` coordinate equals its exact gold value so models cannot cheat by reading only the last `TMP <- ...` line.
- **Periodic cue-matching:** Distractors reuse the exact value multiset of the gold state, match the gold state's agreement with each variable's initial literal AND its agreement with the 1-hop last-copy-source initial value, and are sampled without replacement weighted by $\prod_{i: \hat{y}_i \neq y_i} \max(\log(1 + \text{depth}_i), 0.05)$ so perturbations concentrate on deep dependency chains.
- **Solvable distractors:** Prefer multiset rearrangements and then modular perturbations by ±$\delta$ drawn from increments actually observed in the trace (`_add_increment_offset_substitutions`), followed by seen-value substitutions.
- **Aperiodic / R-trivial distractors:** Value-preserving rearrangements followed by seen-value substitutions.

### 3.4 Provenance & Sensitivity Metadata (`semantics.py`)
- `final_dependency_lengths`: eager-copy / self-increment hop counts back to the most recent `AssignConstant` (ordinary variables only).
- `sensitivity_coverage`: fraction of `(semantic_step_boundary, ordinary_variable)` pairs whose counterfactual perturbation changes at least one queried ordinary output (computed via exact reverse bitset propagation; complete 3-op `TMP` swaps count as one semantic boundary).

---

## 4. Formal/Symbolic vs. Natural-Language Long-Document StateBench

**CRITICAL CLARIFICATION:** Unlike external narrative benchmarks, **StateBench has no separate naturalistic story corpus**. Every task across both formal/symbolic and natural-language long-document regimes is rendered from the **exact same canonical monoid traces** (`canonical/test`) through declarative surface formatters (`configs/formats/*.yaml`), with optional interleaved no-op filler lines (`easy`, `medium`, `hard`) scaling contexts up to **64K–1M+ tokens**.

*(Note: Paper Section 5 / Figure 3 right also computes the sensitivity distribution of Python programs from **CRUXEval** (Gu et al., 2024) strictly as a motivational comparison to show real code exhibits high periodic sensitivity; CRUXEval is not an evaluated split inside `allenai/state-bench`.)*

### 4.1 Complete Registry of Official Surface Formatters

| Category | Formatter Name | HF Release | Families Rendered | Vocab (Values) | Temp Var | Templates (`const` / `ref` / `inc` / `assertion`) | Answer Prompt | Test Rows (`main` v2) |
|---|---|---|---|---|---|---|---|---:|
| **Formal / Code** | `integer-code-modular` | `main` (v2) | `r-trivial`, `aperiodic`, `solvable`, `periodic` | `"0".."99"` (0-based) | `TMP` | `$t <- $v;` / `$t <- $s;` / `$t <- ($t + $d) mod $m;` / `$var ?= $val;` | `null` | **4,080 × 4** = 16,320 |
| **Formal / Code** | `integer-code` | `v1-lc`, `v1-with-ruler` | `r-trivial`, `aperiodic`, `periodic` | `"1".."100"` (1-based) | `TMP` | Same as above (no `assign_increment`) | `null` | 4,080 × 3 (v1 only) |
| **NL / Structured** | `spreadsheet-cells-modular` | `main` (v2) | `r-trivial`, `aperiodic`, `solvable`, `periodic` | `"0".."99"` (0-based) | `scratch cell` | `Enter $v in $t.` / `Copy the current contents of $s into $t.` / `Add $d to the contents of $t, keeping the result modulo $m.` / `$var contains $val.` | `Final cell contents:` | **2,720 × 4** = 10,880 |
| **NL / Structured** | `spreadsheet-cells` | `v1-lc`, `v1-with-ruler` | `r-trivial`, `aperiodic`, `periodic` | `"1".."100"` (1-based) | `scratch cell` | Same as above (no `assign_increment`) | `Final cell contents:` | 2,720 × 3 (v1 only) |
| **NL / Entity Tracking** | `people-in-rooms` | `main` (v2), v1 | `r-trivial`, `aperiodic`, `periodic` | 100 room names (`kitchen`..`bungalow`); vars `Alice`..`Peter` | `Taylor` | `$t enters the $v.` / `$t moves to $s's current location.` / — / `$var is in the $val.` | `Final locations:` | **2,720 × 3** = 8,160 |
| **NL / Object State** | `cube-painting` | `main` (v2), v1 | `r-trivial`, `aperiodic`, `periodic` | 100 colors (`red`..`umber`); vars `cube 1`..`cube 16` | `mixing cube` | `Paint $t $v.` / `Paint $t the same color as $s.` / — / `$var is $val.` | `Final colors:` | **2,720 × 3** = 8,160 |
| **NL / Object State** | `status-lights` | `main` (v2), v1 | `r-trivial`, `aperiodic`, `periodic` | 100 colors; vars `light A`..`light P` | `buffer light` | `Set $t to $v.` / `Set $t to the color currently displayed by $s.` / — / `$var displays $val.` | `Final light colors:` | **2,720 × 3** = 8,160 |
| **NL / Long-Doc Haystack** | `ruler` | `v1-lc`, `v1-with-ruler` **only** | `r-trivial`, `aperiodic`, `periodic` | Random 7-digit ints; 49 noun vars (`acorn`..`window`) | `temporary` | `One of the special magic numbers for $t is: $v.` / `The special magic number for $t becomes the number currently assigned to $s.` / — / `$var is $val.` (+ Paul Graham essay filler `ruler-essay.txt`) | `What are all the special magic numbers for $query_variables mentioned in the provided text?` | 2,720 × 3 (v1 only) |

**Layout details (exact from YAML):**
- `block_separator: "\n\n"`, `completion_separator: " "`, `trailing_newline: false` across ALL formatters.
- `instruction_separator: " "` when `num_filler_lines == 0` (except `ruler`, which uses `"\n"`), and **always `"\n"`** when `num_filler_lines > 0` (`_render_program_with_filler`).
- **Hard filler distraction (adversarial stale-copying trap!):** Every formatter includes `filler_hard` that injects explicit stale/negated assignments (e.g., `// stale log; do not execute: a <- 86;`, `Archived note, not a movement: Alice was previously in the garden.`). This directly tests resistance to stale-copying shortcuts.

### 4.2 Exact HuggingFace `allenai/state-bench` (`main` = v2) Split Sizes & Token Strata

Published `main` (`ceb0bbf5e992d2012432a82ef28a76c44ce908ef`) holds **16,320 canonical test rows** and **51,680 rendered test rows** across 17 configs. Every rendered config is partitioned into half-open exact OLMo-3 (`allenai/Olmo-3-1025-7B`) prefix token strata (`test__<stratum>`, `token_length_is_estimate: false`, `add_special_tokens: false`):

| Token Stratum | Half-Open Token Interval | `icm--periodic` | `icm--solvable` | `icm--aperiodic` | `icm--r-trivial` | `scm--solvable` | `pir--periodic` | `cube--periodic` | `lights--periodic` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tokens_under_2k` | `[0, 2048)` | 2,278 | 2,072 | 2,278 | 2,278 | 1,441 | 1,598 | 1,559 | 1,579 |
| `tokens_4k` | `[2048, 4096)` | 322 | 345 | 322 | 322 | 313 | 275 | 289 | 269 |
| `tokens_8k` | `[4096, 8192)` | 296 | 290 | 296 | 296 | 198 | 203 | 200 | 200 |
| `tokens_16k` | `[8192, 16384)` | 192 | 189 | 192 | 192 | 96 | 97 | 96 | 96 |
| `tokens_32k` | `[16384, 32768)` | 192 | 192 | 192 | 192 | 96 | 91 | 96 | 96 |
| `tokens_64k` | `[32768, 65536)` | 192 | 192 | 192 | 192 | 96 | 96 | 96 | 96 |
| `tokens_128k` | `[65536, 131072)` | 192 | 192 | 192 | 192 | 96 | 93 | 96 | 96 |
| `tokens_256k` | `[131072, 262144)` | 288 | 192 | 192 | 192 | 96 | 104 | 96 | 96 |
| `tokens_512k` | `[262144, 524288)` | 96 | 192 | 192 | 192 | 96 | 163 | 96 | 96 |
| `tokens_1m` | `[524288, 1048576)` | 32 | 224 | 32 | 32 | 96 | *(none)* | 96 | 96 |
| `tokens_2m_plus` | `[1048576, ∞)` | *(none)* | *(none)* | *(none)* | *(none)* | 96 | *(none)* | *(none)* | *(none)* |
| **Total rows** | | **4,080** | **4,080** | **4,080** | **4,080** | **2,720** | **2,720** | **2,720** | **2,720** |

*(Abbreviations: `icm` = `integer-code-modular`, `scm` = `spreadsheet-cells-modular`, `pir` = `people-in-rooms`, `cube` = `cube-painting`, `lights` = `status-lights`. `integer-code-modular` has 4,080 rows = 3 conditions × 4 variable counts × 340 samples; other formats have 2,720 rows = 2 conditions × 4 variable counts × 340 samples.)*

**Exact Rendered Record Schema (40 columns on HF `main`):**  
`example_id`, `source_example_id`, `source_instance_id`, `instance_id`, `formatter`, `formatter_config_hash`, `prefix`, `completion`, `complexity`, `num_variables`, `num_values`, `surface_variables`, `temporary_variable`, `surface_values`, `num_assignments`, `incorrect_completions`, `choices`, `correct_choice_index`, `filler_proportion`, `actual_filler_proportion`, `filler_distraction`, `num_filler_lines`, `final_dependency_lengths`, `max_dependency_length`, `mean_dependency_length`, `modal_dependency_length`, `sensitivity_state_count`, `sensitivity_output_count`, `sensitivity_density`, `sensitivity_coverage`, `mean_live_fanout`, `num_extra_assignments`, `target_extra_assignments`, `final_state`, `id`, `text` (`f"{prefix}\n{completion}"`), `source` (`"state-bench"`), `token_length`, `token_length_is_estimate`, `token_stratum`.

---

## 5. Strictly Leak-Free Split Protocol (Train / Val / ID-Test / OOL-Test)

**CRITICAL FINDING:** `allenai/state-bench` on HuggingFace contains **ONLY the `test` split**. Training data MUST be generated locally/remotely with `vendor/state-bench` (`configs/experiments/solvable.yaml` / `default.yaml`) using `disjoint_from: [test]`.

### 5.1 Disjointness Invariant (Zero Leakage Across All 4 Families)
`state_bench/io.py` computes a deterministic 20-hex SHA-256 semantic digest (`instance_id`) over `(complexity, num_variables, num_values, temporary_variable, query, final_state, operations)`.
- When generating `test` first (`state-bench build <config> --splits test`), the pipeline writes ALL semantic IDs across **all four derived families** (even omitted ones) to `<output_dir>/semantics/test.ids`.
- When generating any downstream split (`validation`, `train`) with `disjoint_from: [test]` (and `train` with `disjoint_from: [test, validation]`), any periodic source whose derived 4-family tuple collides on ANY `instance_id` with an excluded split is deterministically resampled.
- **Verification Gate:** Before any training run starts, assert `len(train_ids & val_ids) == 0`, `len(train_ids & test_ids) == 0`, `len(val_ids & test_ids) == 0` over BOTH `instance_id` and `source_instance_id`.

### 5.2 Locked Split Definitions

| Split | Generator Source | Assignment Depth (`extra_assignments`) | Variables $m$ | Values $N$ | Filler | Formatters | Role |
|---|---|---|---:|---:|---|---|---|
| **Official Test (Frozen)** | HF `allenai/state-bench` `main` (`ceb0bbf5`) + `v1-with-ruler` (`4b36445e`) for `ruler` | Cond 1: `32` (padded 0–90% easy/med/hard); Cond 2 & 4: log2 buckets `8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 64000` | `{2, 4, 8, 16}` | 100 | Cond 1: `{0, 0.25, 0.5, 0.75, 0.9}` × `{easy, med, hard}`; Cond 2: `0.0`; Cond 4 (`icm` only): `0.25` × `{easy, med, hard}` stratified | All 5 v2 formats (+ `ruler` on v1 tag) | Partitioned into **ID-Test** ($n \le 256$) and **OOL-Test** ($n \in [257, 64000]$, up to $250\times$ train cutoff). NEVER touched during training or checkpoint selection. |
| **Train (Direct Training)** | `vendor/state-bench` matching `solvable.yaml` / `default.yaml` `train` condition, `disjoint_from: [test, val]` | Log-spaced `min=8, max=256, growth_factor=2.0, sample_decay=1.0, jitter=0.0` → uniform over `{8, 16, 32, 64, 128, 256}` | `{2, 4, 8, 16}` | 100 (`"0".."99"` unified across all 4 tiers!) | `{0.0, 0.25}` × `{easy}` | `integer-code-modular` (unified 0-based vocab so all 4 tiers share identical tokenization) | Per-tier training (`r-trivial`, `aperiodic`, `solvable`, `periodic`) matching Ai2 Fig 2 diagonal protocol, plus optional joint multi-tier training clearly labeled as such. |
| **Validation (ID-Val)** | Separate split `val` generated with `disjoint_from: [test]` BEFORE `train` (`train` has `disjoint_from: [test, val]`), e.g. `256` sources per width (`1,024` per tier) | Same ID distribution `{8, 16, 32, 64, 128, 256}` | `{2, 4, 8, 16}` | 100 (`"0".."99"`) | `{0.0, 0.25}` × `{easy}` | `integer-code-modular` | **Sole split used for hyperparameter tuning, LR schedule verification, and checkpoint selection.** Strictly $n \le 256$ so OOL generalization ($n > 256$) remains 100% blind. |

> **Vocabulary Lock Note:** In `default.yaml` (v1), `integer-code` used `"1".."100"`, whereas `solvable.yaml` (v2) switched to `"0".."99"` (`integer-code-modular`) so `(x + d) mod 100` is arithmetically truthful. Our direct-training suite MUST use **`integer-code-modular` (`"0".."99"`) across ALL FOUR tiers** so that every tier is evaluated directly against HF `allenai/state-bench` `main` (`v2`) with zero vocabulary mismatch.

---

## 6. Ai2 Direct-Training & Pretrained Recipes (Exact Reference)

### 6.1 Ai2 Directly-Trained 275M Models (`arXiv:2611.03094` §5, Fig 2, 6, 7)
- **Six Architectures (all 275M total params / ~211.3M non-embedding, based on Olmicro 275M):**
  1. `Transformer (RoPE)`
  2. `Transformer (NoPE)`
  3. `GDN (+)` — Gated DeltaNet with $\beta_t \in [0, 1]$ (`linear_allow_neg_eigval = False`, nonnegative eigenvalues $\in [0, 1]$)
  4. `GDN (±)` — Gated DeltaNet with $\beta_t \in [0, 2]$ (`linear_allow_neg_eigval = True`, eigenvalues $\in [-1, 1]$)
  5. `Hybrid (+)` — 4:1 GDN(+) : NoPE Full Attention (8 GDN + 2 Attn layers)
  6. `Hybrid (±)` — 4:1 GDN(±) : NoPE Full Attention (8 GDN + 2 Attn layers; exact `allenai/olmicro-275m-base` architecture: `d_model=640`, `d_ff=5120`, `n_layers=10`, `head_dim=128`, `n_heads=8`, `linear_num_key_heads=8`, `linear_num_value_heads=8`, `linear_key_head_dim=128`, `linear_value_head_dim=256`, `linear_conv_kernel_dim=4`, `use_attention_gate=True`, `use_head_qk_norm=True`, `embed_scale=sqrt(640)=25.298`, `vocab_size=100352`)
- **Tokenizer:** `allenai/Olmo-3-1025-7B` (Dolma2 BPE, `eos_token_id=100257`, `pad_token_id=100277`, NO BOS token).
- **Document serialization:** `text = f"{prefix}\n{completion}"` (Dolma uint32 packed streams via `scripts/tokenize_dataset.py`).
- **Objective & Compute Budget:** Standard causal LM next-token cross-entropy loss (full sequence, no completion-only masking) trained from random initialization for **1× Chinchilla compute-optimal tokens** (~4.23B tokens = 20 × 211.3M non-embedding params, or ~5.51B = 20 × 275.5M total params; `default.yaml` generates `15,400,000` sources per variable width to cover multi-billion-token Dolma shards).
- **Sensitivity Curriculum Ablation (Fig 6 & Fig 7):** `scripts/partition_train_by_sensitivity.py` sorts `periodic` train rows by ascending `sensitivity_coverage` into 16 equal-byte-mass buckets (`--sens-00` through `--sens-15`) and feeds buckets sequentially. Result: negligible effect on GDN/Hybrid/NoPE; helps Transformer-RoPE only in-distribution (lifts ID accuracy from ~15% to 50–89%, still collapses to chance ~16% OOL).

### 6.2 Ai2 Pretrained Open Models (`arXiv:2611.03094` §6, Fig 4, 8, 9)
All pretrained models shared Dolma 3 data with **8K pretraining + midtraining** and **64K long-context extension**:
- `Transformer (NoPE, 275M)`, `GDN (±, 275M)`, `Hybrid (±, 275M)` (`allenai/olmicro-275m-base`, 423B pretrain + 100B midtrain + 100B LC = 623B tokens)
- `Hybrid (±, 2.7B)` (`allenai/olmicro-2.7b-base`, 30 layers [24 GDN + 6 NoPE Attn], `d_model=1536`, 5.27T tokens)
- `Transformer (7B)` (`allenai/Olmo-3-1025-7B`, 32 layers [24 sliding + 8 full RoPE], `d_model=4096`, `rope_theta=500000`, 5.93T tokens; evaluated only up to 64K stratum)
- `Hybrid (±, 7B)` (`allenai/Olmo-Hybrid-7B`, 32 layers [24 GDN± + 8 NoPE full attn, 3:1 ratio], `d_model=3840`, `30` heads, 5.50T tokens)

---

## 7. Exact Scoring & Evaluation Parity Protocol for HyperDelta-RT (Zero-CoT)

To guarantee **100% parity** with Ai2's official evaluation AND eliminate every possible confounder, all `HyperDelta-RT v2.6` and baseline evaluations MUST obey the following six locked rules:

### Rule 1 — Strict Zero-CoT Execution
- Models receive `prefix` directly and are scored directly on `choices` (MC mode) or generate `completion` directly via greedy decoding (`max_new_tokens = len(gold_completion_tokens) + 16`, stop at `\n` or EOS) with **zero chain-of-thought tokens, zero scratchpad, and zero tool use**.
- Latent thinking in `HyperDelta-RT v2.6` executes purely internally across silent depth `T ∈ {1, 2, 4, 8, 16}` with strictly flat $O(1)$ recurrent state memory in sequence length $N$ (and $O(T)$ across latent thinking passes $t \in \{0, \dots, T-1\}$ to guarantee exact streaming-vs-parallel equivalence — ~0.13 MB/layer, ~16 MB total at $T=16$, completely independent of $N$).

### Rule 2 — Exact Official 5-Way Multiple-Choice Scoring (`olmo-eval` Parity)
Verified from `allenai/olmo-eval@e21cc26c` (`state_bench_lc.py` & `LogprobPerTokenMCAccuracyMetric`):
- **Score per candidate choice $c_k \in \text{row["choices"]}$ ($k \in \{0,1,2,3,4\}$):**
  $$\text{score}(c_k) = \frac{1}{|T_k|} \sum_{j=1}^{|T_k|} \log P_\theta\!\left(t_{k,j} \;\middle|\; \text{prefix}, t_{k,<j}\right)$$
  where $T_k = \text{tokenize}(\text{joiner} + c_k)$ are the continuation tokens aligned after `tokenize(prefix)` (compute `prefix` state ONCE via chunked streaming prefill, then fork/branch the `O(1)` recurrent state $S$ + bounded local KV cache across all 5 short continuations!).
- **Prediction & Accuracy:** $\hat{k} = \arg\max_{k} \text{score}(c_k)$ (first max tie-break matching Python `list.index(max(...))`); instance score = `1.0` if $\hat{k} == \text{correct\_choice\_index}$ else `0.0`.
- **CRITICAL JOINER SUBTLETY LOCK:**
  - In `allenai/olmo-eval` (`state_bench_lc.py` L262), pretrained base models are scored with a **leading single space** (`continuations = tuple(f" {choice}" for choice in choices)`).
  - In `allenai/state-bench` (`io.py` `_document_fields`), direct-training Dolma documents join prefix and completion with a **single newline** (`text = f"{prefix}\n{completion}"`).
  - **Protocol Lock:**
    * **Phase 3 Pretrained Model Eval** (`HyperDelta-125M`, `HyperDelta-59M-BabyLM-v25-w3A`, and any HF pretrained checkpoint): MUST use exact `olmo-eval` leading space `joiner = " "` for 100% parity with Fig 4 & Fig 8 (and optionally log `"\n"` as a secondary diagnostic).
    * **Phase 2 Direct-Trained Model Eval** (from-scratch `HyperDelta-RT v2.6` vs iso-param `Standard Transformer`, `Vanilla GDN+`, `GDN±`, `HyperDelta v2.5 control`): Train on exact `prefix + "\n" + completion` and evaluate MC logprobs with matching `joiner = "\n"` (AND run a sanity audit with `joiner = " "` on a 256-sample slice to confirm zero format sensitivity).

### Rule 3 — Secondary Metric: Zero-CoT Generative Exact Match (Frontier LLM Parity)
To compare directly against Ai2's Frontier LLM benchmark (Fig 5, chance = 0%), every directly-trained model MUST ALSO be evaluated generatively via greedy decoding from the post-prefix recurrent state:
- **Exact State Match (`gen_em`):** 1.0 iff parsed `(var -> val)` dictionary (or stripped canonical string) matches all $m + 1$ queried registers in `completion` identically.
- **Ordinary-Variable Exact Match (`gen_em_ord`)** & **Per-Variable Accuracy (`gen_var_acc`)**: logged as diagnostics alongside `gen_em`.

### Rule 4 — Mandatory `float32` Recurrent State Precision (`mamba_ssm_cache_dtype`)
Verified from `allenai/olmicro/docs/evaluation.md` and `suite.yaml`:
> *"Keep the Gated DeltaNet recurrent state in fp32, as in training and transformers. vLLM's default (the model dtype, bf16) changes the scores without any error."*
- All chunk-streamed inference and training state carries (`S` in `triton_h_deltascan_v26` and `vanilla_gdn`) MUST keep persistent recurrent state `S` in **`torch.float32`** even when weights/activations run in `torch.bfloat16`.

### Rule 5 — Strictly Zero Left-Truncation & Exact Bucketing
- **Never left-truncate prompts:** Initial variable values appear at the very start of `prefix`; dropping prefix tokens makes every instance mathematically unanswerable.
- Recurrent/hybrid models (`HyperDelta-RT v2.6`, `Vanilla GDN`, `Hybrid`) MUST evaluate the full prompt via chunk-streamed $O(1)$ state prefill up to `64,000` assignments / `256K+` tokens.
- Standard Transformer baselines (`RoPE` / `NoPE`) evaluate up to GPU VRAM limits without silent truncation; any stratum exceeding VRAM is recorded explicitly as `OOM` (never silently left-truncated).
- **Primary Reporting Axes (Exact Parity with Paper):**
  1. **Direct-Trained Models (Fig 2 parity):** Accuracy by log2 assignment bucket `[8, 16)`, `[16, 32)`, `[32, 64)`, `[64, 128)`, `[128, 256)` (**ID**), `[256, 512)`, `[512, 1024)`, `[1024, 2048)` (**4×**), `[2048, 4096)`, `[4096, 8192)`, `[8192, 16384)`, `[16384, 32768)`, `[32768, 65536)` (**250×**), with 95% Wilson confidence intervals, plus breakdown by `sensitivity_coverage` deciles (Fig 6 parity).
  2. **Pretrained Models (Fig 4 & Fig 8 parity):** Accuracy by exact OLMo-3 `token_stratum` (`tokens_under_2k`, `tokens_4k`, `tokens_8k`, `tokens_16k`, `tokens_32k`, `tokens_64k`, `tokens_128k`, `tokens_256k`), reported BOTH per-format (across all 5 v2 formats + `ruler` on v1) AND `max_across_formats` (Fig 4 exact aggregation), with 95% Wilson CIs.

### Rule 6 — Loss Masking Parity & Tokenizer Option for Controlled Direct-Training
- **Ai2 Reference Objective:** Unmasked full-document causal LM cross-entropy over `prefix + "\n" + completion` (tokenizing with `allenai/Olmo-3-1025-7B`).
- **Controlled Iso-Parameter Suite:** Whether we use `allenai/Olmo-3-1025-7B` (exact HF tokenizer parity) OR a compact StateBench-specific tokenizer for fast ~15M–50M scaling experiments, **all compared architectures (`Standard Transformer`, `Vanilla GDN+`, `GDN±`, `HyperDelta v2.5 control`, `HyperDelta-RT v2.6`) MUST share the exact same tokenizer, exact same training byte/token stream, exact same loss masking setting (default: full-sequence LM loss matching Ai2, with optional completion-only loss ablation explicitly tagged), and matched total + non-embedding parameter counts (within ≤ 2%)**.

---

## 8. Key Official Baseline Numbers (Summary of `official_baselines.json`)

All exact per-bucket, per-format, and per-sensitivity numbers live in `experiments/statebench/official_baselines.json`. Below are the key headline reference slices extracted directly from the vector PDFs of `arXiv:2611.03094`:

### 8.1 Frontier Proprietary LLMs — Generative Exact Match (Fig 5; N=30/bucket, chance = 0%)

| Model | Tier | `<2K` (447) | `4K` (2.5K) | `8K` (5.1K) | `16K` (10.3K) | `32K` (20.5K) | `64K` (41.0K) |
|---|---|---:|---:|---:|---:|---:|---:|
| `claude-opus-5-5` | `r-trivial` / `aperiodic` | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| `claude-opus-5-5` | **`solvable`** | 100.0 | 96.67 | 100.0 | 86.67 | 33.33 | 53.33 |
| `claude-opus-5-5` | **`periodic` (General finite)** | 100.0 | 100.0 | 93.33 | 83.33 | 26.67 | **3.33** |
| `gemini-3.8-flash` | **`solvable`** | 100.0 | 90.0 | 56.67 | **3.33** | — | — |
| `gemini-3.8-flash` | **`periodic` (General finite)** | 100.0 | 90.0 | 80.0 | **13.33** | — | — |
| `gpt-6-sol` | **`solvable`** | 100.0 | 86.67 | 76.67 | 36.67 | **3.33** | — |
| `gpt-6-sol` | **`periodic` (General finite)** | 93.33 | 86.67 | 63.33 | 6.67 | **0.00** | — |
| `gpt-6-luna` | **`solvable`** | 96.67 | 60.0 | 30.0 | **0.00** | — | — |
| `gpt-6-luna` | **`periodic` (General finite)** | 90.0 | 46.67 | 50.0 | **0.00** | — | — |

### 8.2 Directly-Trained 275M Models — 5-Way MC Logprob Accuracy (Fig 2; train $n \le 256$, chance = 20%)

| Model (275M, 1× Chinchilla) | Tier | ID `[128,256)` | OOL `[256,512)` | OOL `[512,1K)` | OOL 4× `[1K,2K)` | OOL `[2K,4K)` | OOL `[4K,8K)` | OOL `[8K,16K)` | OOL `[16K,32K)` | OOL 250× `[32K,64K)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Transformer (RoPE)` | `r-trivial` | 100.0 | 100.0 | 100.0 | 100.0 | 97.06 | 71.64 | 57.75 | 23.44 | 31.82 |
| `Transformer (RoPE)` | `aperiodic` | 100.0 | 100.0 | 100.0 | 100.0 | 76.47 | 23.88 | 21.13 | 21.87 | 13.64 |
| `Transformer (RoPE)` | `solvable` | 100.0 | 100.0 | 100.0 | 60.56 | 22.06 | 19.40 | 18.31 | 20.31 | — |
| `Transformer (RoPE)` | **`periodic`** | **18.75** | 10.94 | 15.62 | 18.60 | 17.65 | 16.42 | 9.86 | 15.62 | 23.26 |
| `Transformer (NoPE)` | **`periodic`** | **14.06** | 13.28 | 16.41 | 16.28 | 16.18 | 8.96 | 12.68 | 15.62 | 12.79 |
| `GDN (+)` ($\beta \in [0,1]$) | `r-trivial` / `aperiodic` / `solvable` | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 97.2 / 100 / 100 | 98.4 / 100 / 100 | 100 / 100 / — |
| `GDN (+)` ($\beta \in [0,1]$) | **`periodic`** | 100.0 | 100.0 | 82.86 | **41.86** | 42.65 | 44.78 | 45.07 | 48.44 | **40.70** |
| `Hybrid (+)` | **`periodic`** | 100.0 | 97.66 | 82.86 | **53.49** | 41.18 | 47.76 | 43.66 | — | — |
| `Hybrid (±)` ($\beta \in [0,2]$) | **`periodic`** | 100.0 | 100.0 | 100.0 | 100.0 | 80.88 | 56.72 | 43.66 | 42.19 | **46.51** |
| `GDN (±)` ($\beta \in [0,2]$) | **`periodic`** | 100.0 | 100.0 | 100.0 | 100.0 | **97.06** | **80.60** | **60.56** | **51.56** | **37.21** |

> **Key Scientific Target for HyperDelta-RT v2.6:** Even Ai2's strongest 275M `GDN (±)` collapses from `97.06%` at 2K–4K assignments down to `60.56%` (8K–16K), `51.56%` (16K–32K), and **`37.21%` (32K–64K)** on `periodic` (`General finite`), and Ai2's `Hybrid (±)` degrades *even earlier* (`80.88%` at 2K–4K, `56.72%` at 4K–8K, `43.66%` at 8K–16K) — mirroring our exact BabyLM stale-copying discovery where unweighted full attention interferes with delta overwrite gradients!

### 8.3 Pretrained Open Models — Max Across 6 Formats, 5-Way MC Accuracy (Fig 4; chance = 20%)

| Pretrained Model | Tier | `<2K` | `4K` | `8K` | `16K` | `32K` | `64K` | `128K` | `256K` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Transformer (7B, Olmo-3)` | `r-trivial` / `aperiodic` / `periodic` | 100 / 83 / 28 | 100 / 83 / 19 | 100 / 72 / 21 | 100 / 66 / 24 | 100 / 67 / 26 | 100 / 58 / 25 | — | — |
| `Hybrid (±, 7B, Olmo-Hybrid)` | `r-trivial` / `aperiodic` / `periodic` | 100 / 81 / 27 | 100 / 82 / 31 | 100 / 73 / 24 | 100 / 50 / 20 | 100 / 45 / 24 | 100 / 42 / 23 | 100 / 31 / 25 | 100 / 39 / 18 |
| `Hybrid (±, 2.7B, Olmicro)` | `r-trivial` / `aperiodic` / `periodic` | 100 / 75 / 26 | 100 / 73 / 21 | 100 / 66 / 23 | 100 / 47 / 18 | 100 / 37 / 22 | 100 / 32 / 23 | 99 / 29 / 22 | 99 / 40 / 21 |
| `Hybrid (±, 275M, Olmicro)` | `r-trivial` / `aperiodic` / `periodic` | 100 / 78 / 31 | 100 / 76 / 24 | 100 / 56 / 22 | 100 / 40 / 21 | 100 / 48 / 24 | 100 / 42 / 20 | 99 / 37 / 27 | 100 / 35 / 26 |
| `GDN (±, 275M)` | `r-trivial` / `aperiodic` / `periodic` | 99 / 74 / 23 | 100 / 68 / 20 | 100 / 58 / 24 | 100 / 60 / 17 | 100 / 51 / 24 | 100 / 50 / 25 | 100 / 45 / 21 | 100 / 45 / 21 |
| `Transformer (NoPE, 275M)` | `r-trivial` / `aperiodic` / `periodic` | 99 / 69 / 27 | 99 / 60 / 20 | 89 / 45 / 25 | 66 / 33 / 21 | 36 / 28 / 22 | 31 / 33 / 20 | 25 / 32 / 19 | 20 / 30 / 19 |

---

## 9. Verification Checklist for Downstream Phases

- [x] Official repo cloned to `experiments/statebench/vendor/state-bench` and gitignored via `experiments/statebench/.gitignore`.
- [x] Official arXiv paper (`arXiv:2611.03094`), blog (`allenai.org/blog/statebench`), HF dataset (`allenai/state-bench`), `allenai/olmo-eval@e21cc26c`, and `allenai/olmicro` inspected end-to-end.
- [x] All 6 official paper result figures extracted from vector PDF streams to `experiments/statebench/official_baselines.json`.
- [ ] Phase 2 (`@trainer`): Generate leak-free `val` + `train` splits in `integer-code-modular` with `disjoint_from: [test]` verified (`0` semantic overlap on `instance_id` and `source_instance_id`).
- [ ] Phase 2/3 (`@architect` / `@trainer`): Verify `float32` recurrent state carry in `triton_h_deltascan_v26` and exact `LogprobPerTokenMCAccuracyMetric` + zero-CoT generative EM scoring.
