"""Leak-free Ai2 StateBench data pipeline, zero-leakage verifier, and tokenization loaders.

Wraps the official vendored `allenai/state-bench` generator
(`experiments/statebench/vendor/state-bench/src`) while remaining runnable in both
full environments (with `orjson` and `datasets`) and lightweight local CPU environments
(stdlib `json` fallback).

Key invariants enforced by this module (see `PROTOCOL_LOCK.md`):
1. Official HF `allenai/state-bench` (`main`, commit `ceb0bbf5e992d2012432a82ef28a76c44ce908ef`)
   hosts ONLY the `test` split. `val` and `train` MUST be generated with strict disjointness
   against BOTH `instance_id` AND `source_instance_id` across ALL 4 derived families
   (`r-trivial`, `aperiodic`, `solvable`, `periodic`).
2. `train` and `val` are strictly capped at `num_extra_assignments <= 256` (log-spaced
   `{8, 16, 32, 64, 128, 256}`), preserving `n in (256, 64000]` as pure OOL evaluation.
3. Phase 2 direct training uses unified `integer-code-modular` (`"0".."99"`) across ALL 4
   tiers so every tier shares an identical vocabulary and matches HF `main` (v2).
   Phase 3 multi-format training renders all 5 v2 formatters (`integer-code-modular`,
   `spreadsheet-cells-modular`, `people-in-rooms`, `cube-painting`, `status-lights`),
   emitting `solvable` only for increment-capable modular formatters.
4. Serialization matches official `state-bench` (`text = f"{prefix}\n{completion}"`) with
   official OLMo-3 Dolma2 tokenizer defaults (`allenai/Olmo-3-1025-7B`, `eos=100257`,
   `pad=100277`, `add_special_tokens=False`), returning BOTH `input_ids` and exact
   `completion_mask` so full-sequence LM loss and completion-weighted loss share the exact
   same token stream.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

try:
    import orjson as _orjson
except ImportError:
    _orjson = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Vendor Path & Official Constants
# ---------------------------------------------------------------------------

STATEBENCH_DIR = Path(__file__).resolve().parent
VENDOR_ROOT = STATEBENCH_DIR / "vendor" / "state-bench"
VENDOR_SRC = VENDOR_ROOT / "src"
VENDOR_CONFIGS = VENDOR_ROOT / "configs"
VENDOR_FORMATS = VENDOR_CONFIGS / "formats"
VENDOR_EXPERIMENTS = VENDOR_CONFIGS / "experiments"

if VENDOR_SRC.is_dir() and str(VENDOR_SRC) not in sys.path:
    sys.path.insert(0, str(VENDOR_SRC))

from state_bench.config import (  # noqa: E402
    AssignmentRange,
    ConditionSpec,
    FillerDistraction,
    FillerSpec,
    FormatterSpec,
    LogSpacedAssignmentSchedule,
    condition_uses_formatter,
    condition_uses_split,
    formatter_renders_family,
    load_experiment,
    load_formatter,
)
from state_bench.distractors import generate_incorrect_states  # noqa: E402
from state_bench.generation import (  # noqa: E402
    DERIVED_FAMILIES,
    derive_variants,
    generate_periodic_source,
)
from state_bench.model import Complexity, QueryMode  # noqa: E402
from state_bench.rendering import render_instance  # noqa: E402
from state_bench.scheduling import (  # noqa: E402
    AssignmentPlanItem,
    FillerPlanItem,
    build_assignment_plan,
    build_filler_plan,
    build_stratified_filler_plan,
    iter_balanced_filler_plan,
    iter_randomized_assignment_plan,
)
from state_bench.semantics import dependency_summary, sensitivity_summary  # noqa: E402

OFFICIAL_HF_REPO = "allenai/state-bench"
OFFICIAL_HF_REVISION_V2 = "ceb0bbf5e992d2012432a82ef28a76c44ce908ef"
OFFICIAL_HF_REVISION_V1_RULER = "4b36445e120abdc2cb664b1501ae400aac81f8c4"

OFFICIAL_TOKENIZER_NAME = "allenai/Olmo-3-1025-7B"
OFFICIAL_EOS_TOKEN_ID = 100257
OFFICIAL_PAD_TOKEN_ID = 100277
OFFICIAL_VOCAB_SIZE = 100352

PHASE2_FORMATTERS: tuple[str, ...] = ("integer-code-modular",)
PHASE3_V2_FORMATTERS: tuple[str, ...] = (
    "integer-code-modular",
    "spreadsheet-cells-modular",
    "people-in-rooms",
    "cube-painting",
    "status-lights",
)
ALL_FAMILIES: tuple[Complexity, ...] = DERIVED_FAMILIES
DEFAULT_NUM_VARIABLES: tuple[int, ...] = (2, 4, 8, 16)
DEFAULT_NUM_VALUES = 100
DEFAULT_APERIODIC_CONSTANTS = (1, 64)
DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS = 256


class LeakageError(RuntimeError):
    """Raised when train/val/test semantic disjointness or ID length caps are violated."""


# ---------------------------------------------------------------------------
# Exact JSON & Seed Parity Helpers (mirroring state_bench.io)
# ---------------------------------------------------------------------------


def _dumps_jsonl(record: Mapping[str, Any]) -> str:
    if _orjson is not None:
        return _orjson.dumps(record).decode("utf-8")
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def _loads_jsonl(line: str | bytes) -> dict[str, Any]:
    if _orjson is not None:
        return _orjson.loads(line)
    if isinstance(line, bytes):
        line = line.decode("utf-8")
    return json.loads(line)


def derive_seed(root_seed: int, *parts: str) -> int:
    """Exact replica of `state_bench.io.derive_seed`."""
    content = "\0".join((str(root_seed), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(content).digest()[:8], "big")


def _example_id(
    *,
    dataset: str,
    split: str,
    complexity: str,
    num_variables: int,
    num_values: int,
    condition_index: int,
    sample_index: int,
    target_extra_assignments: int | None,
    filler_proportion: float,
    filler_distraction: str | None,
) -> str:
    """Exact replica of `state_bench.io._example_id`."""
    value = (
        f"{dataset}\0{split}\0{complexity}\0{num_variables}\0{num_values}\0"
        f"{condition_index}\0{sample_index}"
    )
    if target_extra_assignments is not None:
        value += f"\0{target_extra_assignments}"
    if filler_proportion != 0 or filler_distraction is not None:
        value += f"\0{filler_proportion:.17g}\0{filler_distraction or 'none'}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def _derived_example_id(source_example_id: str, complexity: Complexity) -> str:
    """Exact replica of `state_bench.io._derived_example_id`."""
    return hashlib.sha256(f"{source_example_id}\0{complexity.value}".encode("utf-8")).hexdigest()[:24]


def _document_fields(*, example_id: str, prefix: str, completion: str) -> dict[str, str]:
    """Exact replica of `state_bench.io._document_fields`."""
    return {
        "id": example_id,
        "text": f"{prefix}\n{completion}",
        "source": "state-bench",
    }


def load_v2_formatters(formatter_names: Sequence[str]) -> tuple[FormatterSpec, ...]:
    """Load official formatter YAMLs from `vendor/state-bench/configs/formats/`."""
    specs: list[FormatterSpec] = []
    for name in formatter_names:
        yaml_path = VENDOR_FORMATS / f"{name}.yaml"
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Official formatter YAML not found: {yaml_path}")
        specs.append(load_formatter(yaml_path))
    return tuple(specs)


# ---------------------------------------------------------------------------
# Semantic ID Sets (Test Disjointness Anchor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticIdSet:
    """Immutable semantic IDs used to guarantee zero cross-split leakage."""

    instance_ids: frozenset[str]
    source_instance_ids: frozenset[str]
    provenance: str = ""

    @property
    def all_ids(self) -> frozenset[str]:
        return self.instance_ids | self.source_instance_ids

    def union(self, other: SemanticIdSet) -> SemanticIdSet:
        return SemanticIdSet(
            instance_ids=self.instance_ids | other.instance_ids,
            source_instance_ids=self.source_instance_ids | other.source_instance_ids,
            provenance=f"{self.provenance} + {other.provenance}".strip(" +"),
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "provenance": self.provenance,
            "num_instance_ids": len(self.instance_ids),
            "num_source_instance_ids": len(self.source_instance_ids),
            "instance_ids": sorted(self.instance_ids),
            "source_instance_ids": sorted(self.source_instance_ids),
        }
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> SemanticIdSet:
        p = Path(path)
        if p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            return cls(
                instance_ids=frozenset(data["instance_ids"]),
                source_instance_ids=frozenset(data["source_instance_ids"]),
                provenance=str(data.get("provenance", str(p))),
            )
        # Support official `semantics/test.ids` line-delimited format
        ids = frozenset(line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        return cls(instance_ids=ids, source_instance_ids=ids, provenance=f"ids_file:{p}")


def load_official_test_semantic_ids(
    *,
    cache_path: str | Path | None = None,
    hf_cache_dir: str | Path | None = None,
    revision: str = OFFICIAL_HF_REVISION_V2,
    allow_hf_download: bool = True,
    allow_local_regenerate: bool = True,
    config_yaml: str | Path | None = None,
) -> SemanticIdSet:
    """Load the official StateBench test split's `instance_id` & `source_instance_id` sets.

    Resolution order:
    1. Cached JSON or `semantics/test.ids` at `cache_path` (if it exists).
    2. Official HuggingFace `allenai/state-bench` `canonical/test` split at `revision`
       (when `datasets` is installed and `allow_hf_download=True`).
    3. Exact deterministic regeneration from `vendor/state-bench/configs/experiments/solvable.yaml`
       (when `allow_local_regenerate=True`). Note: regenerating `test` includes up to 64K-assignment
       traces (~10–25s CPU); prefer caching to `cache_path` or loading from HF `canonical`.
    """
    if cache_path is not None and Path(cache_path).is_file():
        return SemanticIdSet.load(cache_path)

    if allow_hf_download:
        try:
            from datasets import load_dataset

            ds = load_dataset(
                OFFICIAL_HF_REPO,
                "canonical",
                split="test",
                revision=revision,
                cache_dir=str(hf_cache_dir) if hf_cache_dir is not None else None,
            )
            inst_ids = frozenset(str(x) for x in ds["instance_id"])
            src_ids = frozenset(str(x) for x in ds["source_instance_id"])
            result = SemanticIdSet(
                instance_ids=inst_ids,
                source_instance_ids=src_ids,
                provenance=f"hf:{OFFICIAL_HF_REPO}@{revision}:canonical/test",
            )
            if cache_path is not None:
                result.save(cache_path)
            return result
        except Exception:
            if not allow_local_regenerate:
                raise

    if not allow_local_regenerate:
        raise RuntimeError("Could not load official test semantic IDs from cache or HF.")

    yaml_path = Path(config_yaml) if config_yaml is not None else (VENDOR_EXPERIMENTS / "solvable.yaml")
    loaded = load_experiment(yaml_path)
    spec = loaded.spec
    test_spec = spec.splits["test"]

    inst_ids_set: set[str] = set()
    src_ids_set: set[str] = set()

    for cond_idx, condition in enumerate(spec.generation.conditions):
        if not condition_uses_split(condition, "test"):
            continue
        for num_variables in condition.num_variables:
            if isinstance(condition.extra_assignments, AssignmentRange):
                assignment_plan: Sequence[AssignmentPlanItem] = tuple(
                    AssignmentPlanItem(
                        condition.extra_assignments.min,
                        condition.extra_assignments.max,
                        None,
                    )
                    for _ in range(test_spec.samples_per_condition)
                )
            else:
                assignment_plan = build_assignment_plan(
                    condition.extra_assignments,
                    total_samples=test_spec.samples_per_condition,
                    rng=random.Random(
                        derive_seed(
                            spec.dataset.seed,
                            "assignment-plan",
                            "test",
                            str(cond_idx),
                            str(num_variables),
                        )
                    ),
                )
            filler_rng = random.Random(
                derive_seed(
                    spec.dataset.seed,
                    "filler-plan",
                    "test",
                    str(cond_idx),
                    str(num_variables),
                )
            )
            if condition.filler.stratify_by_assignment_bucket:
                filler_plan = build_stratified_filler_plan(
                    condition.filler,
                    assignment_plan=tuple(assignment_plan),
                    rng=filler_rng,
                )
            else:
                filler_plan = build_filler_plan(
                    condition.filler,
                    total_samples=test_spec.samples_per_condition,
                    rng=filler_rng,
                )
            for sample_idx, (plan_item, filler_item) in enumerate(
                zip(assignment_plan, filler_plan, strict=True)
            ):
                source_example_id = _example_id(
                    dataset=spec.dataset.name,
                    split="test",
                    complexity=f"{condition.complexity.value}-source",
                    num_variables=num_variables,
                    num_values=condition.num_values,
                    condition_index=cond_idx,
                    sample_index=sample_idx,
                    target_extra_assignments=plan_item.target_extra_assignments,
                    filler_proportion=filler_item.proportion,
                    filler_distraction=filler_item.distraction,
                )
                sem_seed = derive_seed(spec.dataset.seed, "semantic", source_example_id)
                source = generate_periodic_source(
                    num_variables=num_variables,
                    num_values=condition.num_values,
                    min_extra_assignments=plan_item.min_extra_assignments,
                    max_extra_assignments=plan_item.max_extra_assignments,
                    query_mode=spec.generation.query_mode,
                    distinct_initial_values=spec.generation.distinct_initial_values,
                    require_strict_witness=spec.generation.require_strict_witness,
                    min_aperiodic_constants=spec.generation.aperiodic_constants.min,
                    max_aperiodic_constants=spec.generation.aperiodic_constants.max,
                    rng=random.Random(sem_seed),
                )
                variants = derive_variants(source, families=DERIVED_FAMILIES)
                src_ids_set.add(source.instance_id)
                for inst in variants:
                    inst_ids_set.add(inst.instance_id)

    result = SemanticIdSet(
        instance_ids=frozenset(inst_ids_set),
        source_instance_ids=frozenset(src_ids_set),
        provenance=f"regenerated:{yaml_path.name}:seed={spec.dataset.seed}",
    )
    if cache_path is not None:
        result.save(cache_path)
    return result


# ---------------------------------------------------------------------------
# Leak-Free Split Generation (Phase 2 Unified + Phase 3 Multi-Format)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitBuildConfig:
    """Configuration for generating leak-free `val` and `train` StateBench splits."""

    output_dir: Path
    mode: Literal["phase2_formal", "phase3_multiformat"] = "phase2_formal"
    dataset_name: str = "state-tracking-long-context-v1"
    seed: int = 13
    train_samples_per_width: int = 4096
    val_samples_per_width: int = 256
    num_variables: tuple[int, ...] = DEFAULT_NUM_VARIABLES
    num_values: int = DEFAULT_NUM_VALUES
    min_extra_assignments: int = 8
    max_extra_assignments: int = DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS
    aperiodic_constants: tuple[int, int] = DEFAULT_APERIODIC_CONSTANTS
    filler_proportions: tuple[float, ...] = (0.0, 0.25)
    filler_distraction_levels: tuple[FillerDistraction, ...] = ("easy",)
    families: tuple[Complexity, ...] = ALL_FAMILIES
    formatters: tuple[str, ...] | None = None
    include_choices_in_train: bool = False
    include_choices_in_val: bool = True
    num_distractors: int = 4
    shuffle_choices: bool = True

    def resolved_formatters(self) -> tuple[str, ...]:
        if self.formatters is not None:
            return tuple(self.formatters)
        if self.mode == "phase2_formal":
            return PHASE2_FORMATTERS
        if self.mode == "phase3_multiformat":
            return PHASE3_V2_FORMATTERS
        raise ValueError(f"Unknown mode: {self.mode!r}")


def _generate_disjoint_split(
    *,
    split_name: str,
    samples_per_width: int,
    cfg: SplitBuildConfig,
    formatter_specs: tuple[FormatterSpec, ...],
    excluded_ids: frozenset[str],
    include_choices: bool,
    condition_index: int,
) -> tuple[dict[str, Path], SemanticIdSet, dict[str, int]]:
    """Generate one split disjoint from `excluded_ids` across ALL 4 derived families."""
    if cfg.max_extra_assignments > DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS and split_name in ("train", "val"):
        raise ValueError(
            f"Split {split_name!r} max_extra_assignments={cfg.max_extra_assignments} exceeds "
            f"locked ID cap {DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS}!"
        )

    schedule = LogSpacedAssignmentSchedule(
        distribution="log-spaced",
        min=cfg.min_extra_assignments,
        max=cfg.max_extra_assignments,
        growth_factor=2.0,
        sample_decay=1.0,
        jitter_fraction=0.0,
        min_samples_per_bucket=1,
    )
    filler_spec = FillerSpec(
        proportions=list(cfg.filler_proportions),
        distraction_levels=list(cfg.filler_distraction_levels),
    )

    rendered_dir = cfg.output_dir / "rendered"
    rendered_dir.mkdir(parents=True, exist_ok=True)

    handles: dict[str, Any] = {}
    paths: dict[str, Path] = {}
    counts: Counter[str] = Counter()
    emitted_instance_ids: set[str] = set()
    emitted_source_ids: set[str] = set()

    for fmt in formatter_specs:
        for fam in cfg.families:
            if not formatter_renders_family(fmt, fam):
                continue
            cname = f"{fmt.name}--{fam.value}"
            p = rendered_dir / cname / f"{split_name}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            paths[cname] = p
            handles[cname] = p.open("w", encoding="utf-8")

    try:
        for num_vars in cfg.num_variables:
            assign_rng = random.Random(
                derive_seed(cfg.seed, "assignment-plan", split_name, str(condition_index), str(num_vars))
            )
            filler_rng = random.Random(
                derive_seed(cfg.seed, "filler-plan", split_name, str(condition_index), str(num_vars))
            )
            if samples_per_width >= 100_000:
                assign_plan: Iterable[AssignmentPlanItem] = iter_randomized_assignment_plan(
                    schedule, total_samples=samples_per_width, rng=assign_rng
                )
                filler_plan: Iterable[FillerPlanItem] = iter_balanced_filler_plan(
                    filler_spec, total_samples=samples_per_width, rng=filler_rng
                )
            else:
                assign_plan = build_assignment_plan(
                    schedule, total_samples=samples_per_width, rng=assign_rng
                )
                filler_plan = build_filler_plan(
                    filler_spec, total_samples=samples_per_width, rng=filler_rng
                )

            for sample_idx, (plan_item, filler_item) in enumerate(
                zip(assign_plan, filler_plan, strict=True)
            ):
                source_example_id = _example_id(
                    dataset=cfg.dataset_name,
                    split=split_name,
                    complexity="periodic-source",
                    num_variables=num_vars,
                    num_values=cfg.num_values,
                    condition_index=condition_index,
                    sample_index=sample_idx,
                    target_extra_assignments=plan_item.target_extra_assignments,
                    filler_proportion=filler_item.proportion,
                    filler_distraction=filler_item.distraction,
                )

                # Deterministic resampling until ALL 4 derived families + source are disjoint
                sem_seed = derive_seed(cfg.seed, "semantic", source_example_id)
                source = None
                variants_map: dict[Complexity, Any] = {}
                for retry in range(10_000):
                    rseed = (
                        sem_seed
                        if retry == 0
                        else derive_seed(cfg.seed, "semantic-retry", source_example_id, str(retry))
                    )
                    cand_source = generate_periodic_source(
                        num_variables=num_vars,
                        num_values=cfg.num_values,
                        min_extra_assignments=plan_item.min_extra_assignments,
                        max_extra_assignments=plan_item.max_extra_assignments,
                        query_mode=QueryMode.ALL,
                        distinct_initial_values=False,
                        require_strict_witness=True,
                        min_aperiodic_constants=cfg.aperiodic_constants[0],
                        max_aperiodic_constants=cfg.aperiodic_constants[1],
                        rng=random.Random(rseed),
                    )
                    derived = derive_variants(cand_source, families=DERIVED_FAMILIES)
                    cand_ids = {cand_source.instance_id} | {inst.instance_id for inst in derived}
                    if not (cand_ids & excluded_ids):
                        source = cand_source
                        variants_map = dict(zip(DERIVED_FAMILIES, derived, strict=True))
                        break
                if source is None:
                    raise RuntimeError(
                        f"Failed to sample disjoint trace for {source_example_id} after 10000 retries"
                    )

                emitted_source_ids.add(source.instance_id)
                for inst in variants_map.values():
                    emitted_instance_ids.add(inst.instance_id)

                for fam in cfg.families:
                    inst = variants_map[fam]
                    example_id = _derived_example_id(source_example_id, fam)
                    sens = sensitivity_summary(inst)
                    deps = dependency_summary(inst) if include_choices else None
                    incorrect_states = (
                        generate_incorrect_states(
                            inst,
                            num_distractors=cfg.num_distractors,
                            rng=random.Random(derive_seed(cfg.seed, "distractors", example_id)),
                        )
                        if include_choices
                        else ()
                    )
                    num_extra = len(inst.operations) - inst.num_initial_assignments

                    for fmt in formatter_specs:
                        if not formatter_renders_family(fmt, fam):
                            continue
                        cname = f"{fmt.name}--{fam.value}"
                        surf_rng = random.Random(
                            derive_seed(cfg.seed, "surface", source_example_id, fmt.name)
                        )
                        rendered = render_instance(
                            inst,
                            fmt,
                            rng=surf_rng,
                            incorrect_states=incorrect_states,
                            shuffle_choices=cfg.shuffle_choices,
                            filler_proportion=filler_item.proportion,
                            filler_distraction=filler_item.distraction,
                            include_diagnostics=include_choices,
                            dependencies=deps,
                            sensitivity=sens,
                        )
                        record: dict[str, Any] = {
                            "example_id": example_id,
                            "source_example_id": source_example_id,
                            "source_instance_id": source.instance_id,
                            "instance_id": rendered.instance_id,
                            "formatter": rendered.formatter,
                            "complexity": rendered.complexity,
                            "num_variables": rendered.num_variables,
                            "num_values": rendered.num_values,
                            "num_assignments": rendered.num_assignments,
                            "num_extra_assignments": num_extra,
                            "target_extra_assignments": plan_item.target_extra_assignments,
                            "prefix": rendered.prefix,
                            "completion": rendered.completion,
                            "filler_proportion": rendered.filler_proportion,
                            "actual_filler_proportion": rendered.actual_filler_proportion,
                            "filler_distraction": rendered.filler_distraction,
                            "num_filler_lines": rendered.num_filler_lines,
                            "sensitivity_state_count": rendered.sensitivity_state_count,
                            "sensitivity_output_count": rendered.sensitivity_output_count,
                            "sensitivity_density": rendered.sensitivity_density,
                            "sensitivity_coverage": rendered.sensitivity_coverage,
                            "mean_live_fanout": rendered.mean_live_fanout,
                            "final_state": list(inst.final_state),
                            "surface_variables": list(rendered.surface_variables),
                            "temporary_variable": rendered.temporary_variable,
                            "surface_values": list(rendered.surface_values),
                            **_document_fields(
                                example_id=example_id,
                                prefix=rendered.prefix,
                                completion=rendered.completion,
                            ),
                        }
                        if include_choices:
                            record["incorrect_completions"] = list(rendered.incorrect_completions)
                            record["choices"] = list(rendered.choices)
                            record["correct_choice_index"] = rendered.correct_choice_index
                            record["final_dependency_lengths"] = list(rendered.final_dependency_lengths)
                            record["max_dependency_length"] = rendered.max_dependency_length
                            record["mean_dependency_length"] = rendered.mean_dependency_length
                            record["modal_dependency_length"] = rendered.modal_dependency_length

                        handles[cname].write(_dumps_jsonl(record) + "\n")
                        counts[cname] += 1
    finally:
        for h in handles.values():
            h.close()

    split_ids = SemanticIdSet(
        instance_ids=frozenset(emitted_instance_ids),
        source_instance_ids=frozenset(emitted_source_ids),
        provenance=f"generated:{split_name}",
    )
    return paths, split_ids, dict(counts)


def build_leak_free_splits(
    cfg: SplitBuildConfig,
    *,
    test_ids: SemanticIdSet,
    run_verification: bool = True,
) -> dict[str, Any]:
    """Generate leak-free `val` (`disjoint_from: [test]`) and `train` (`disjoint_from: [test, val]`).

    Persists semantic ID sets under `<output_dir>/semantics/` and runs `verify_zero_leakage`
    before returning a manifest summary.
    """
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    sem_dir = cfg.output_dir / "semantics"
    sem_dir.mkdir(parents=True, exist_ok=True)
    test_ids.save(sem_dir / "test_ids.json")

    formatter_specs = load_v2_formatters(cfg.resolved_formatters())

    # 1. Build `val` strictly disjoint from `test`
    val_paths, val_ids, val_counts = _generate_disjoint_split(
        split_name="val",
        samples_per_width=cfg.val_samples_per_width,
        cfg=cfg,
        formatter_specs=formatter_specs,
        excluded_ids=test_ids.all_ids,
        include_choices=cfg.include_choices_in_val,
        condition_index=10,
    )
    val_ids.save(sem_dir / "val_ids.json")

    # 2. Build `train` strictly disjoint from `test U val`
    train_excluded = test_ids.all_ids | val_ids.all_ids
    train_paths, train_ids, train_counts = _generate_disjoint_split(
        split_name="train",
        samples_per_width=cfg.train_samples_per_width,
        cfg=cfg,
        formatter_specs=formatter_specs,
        excluded_ids=train_excluded,
        include_choices=cfg.include_choices_in_train,
        condition_index=2,  # matches condition_index=2 in default.yaml / solvable.yaml
    )
    train_ids.save(sem_dir / "train_ids.json")

    leakage_report: dict[str, Any] | None = None
    if run_verification:
        leakage_report = verify_zero_leakage(
            train_path=list(train_paths.values()),
            val_path=list(val_paths.values()),
            test_ids=test_ids,
            max_allowed_extra_assignments=cfg.max_extra_assignments,
        )

    manifest = {
        "mode": cfg.mode,
        "dataset_name": cfg.dataset_name,
        "seed": cfg.seed,
        "formatters": list(cfg.resolved_formatters()),
        "families": [f.value for f in cfg.families],
        "max_extra_assignments": cfg.max_extra_assignments,
        "val_counts": val_counts,
        "train_counts": train_counts,
        "val_files": {k: str(v) for k, v in sorted(val_paths.items())},
        "train_files": {k: str(v) for k, v in sorted(train_paths.items())},
        "leakage_report": leakage_report,
    }
    (cfg.output_dir / "pipeline_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# Hard Zero-Leakage Verification Gate
# ---------------------------------------------------------------------------


def _iter_jsonl_files(path_or_paths: str | Path | Sequence[str | Path]) -> list[Path]:
    items = [path_or_paths] if isinstance(path_or_paths, (str, Path)) else list(path_or_paths)
    files: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        else:
            raise FileNotFoundError(f"Split path does not exist: {p}")
    return files


def _scan_split_ids_and_lengths(
    path_or_paths: str | Path | Sequence[str | Path],
    *,
    split_label: str,
) -> tuple[set[str], set[str], int, int]:
    inst_ids: set[str] = set()
    src_ids: set[str] = set()
    max_extra = -1
    row_count = 0
    for fp in _iter_jsonl_files(path_or_paths):
        with fp.open("rb") as f:
            for line_no, raw in enumerate(f, start=1):
                if not raw.strip():
                    continue
                rec = _loads_jsonl(raw)
                row_count += 1
                iid = rec.get("instance_id")
                sid = rec.get("source_instance_id")
                if not isinstance(iid, str) or not isinstance(sid, str):
                    raise LeakageError(
                        f"{split_label}:{fp}:{line_no} missing string instance_id or source_instance_id"
                    )
                inst_ids.add(iid)
                src_ids.add(sid)
                extra = rec.get("num_extra_assignments")
                if extra is None:
                    # Infer from num_assignments - (num_variables + (temporary_variable is not None))
                    n_assn = int(rec["num_assignments"])
                    n_var = int(rec["num_variables"])
                    has_tmp = 1 if rec.get("temporary_variable") is not None else 0
                    extra = n_assn - (n_var + has_tmp)
                max_extra = max(max_extra, int(extra))
    return inst_ids, src_ids, max_extra, row_count


def verify_zero_leakage(
    train_path: str | Path | Sequence[str | Path],
    val_path: str | Path | Sequence[str | Path] | None,
    test_ids: SemanticIdSet | str | Path,
    *,
    max_allowed_extra_assignments: int = DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS,
) -> dict[str, Any]:
    """Hard gate asserting zero semantic leakage and strict ID assignment bounds.

    Checks:
    1. `0` overlap between `train` and `test` on BOTH `instance_id` AND `source_instance_id`.
    2. `0` overlap between `val` and `test` on BOTH `instance_id` AND `source_instance_id`.
    3. `0` overlap between `train` and `val` on BOTH `instance_id` AND `source_instance_id`.
    4. Cross-field overlap (`train.instance_id & test.source_instance_id`, etc.) is ALSO `0`.
    5. `max(num_extra_assignments) <= max_allowed_extra_assignments` (256) on both `train` and `val`.
    """
    if isinstance(test_ids, (str, Path)):
        p = Path(test_ids)
        if p.is_dir() or p.suffix == ".jsonl":
            t_inst, t_src, _, _ = _scan_split_ids_and_lengths(p, split_label="test")
            test_set = SemanticIdSet(frozenset(t_inst), frozenset(t_src), provenance=str(p))
        else:
            test_set = SemanticIdSet.load(p)
    else:
        test_set = test_ids

    tr_inst, tr_src, tr_max_extra, tr_rows = _scan_split_ids_and_lengths(train_path, split_label="train")
    if tr_rows == 0:
        raise LeakageError("train_path contains 0 rows!")

    val_inst: set[str] = set()
    val_src: set[str] = set()
    val_max_extra = -1
    val_rows = 0
    if val_path is not None:
        val_inst, val_src, val_max_extra, val_rows = _scan_split_ids_and_lengths(val_path, split_label="val")
        if val_rows == 0:
            raise LeakageError("val_path contains 0 rows!")

    tr_all = tr_inst | tr_src
    val_all = val_inst | val_src
    test_all = test_set.all_ids

    violations: list[str] = []

    tr_test_inst = tr_inst & test_set.instance_ids
    tr_test_src = tr_src & test_set.source_instance_ids
    tr_test_any = tr_all & test_all
    if tr_test_inst or tr_test_src or tr_test_any:
        violations.append(
            f"TRAIN/TEST leakage: instance_id={len(tr_test_inst)}, "
            f"source_instance_id={len(tr_test_src)}, any={len(tr_test_any)} "
            f"(sample={sorted(tr_test_any)[:5]})"
        )

    val_test_inst = val_inst & test_set.instance_ids
    val_test_src = val_src & test_set.source_instance_ids
    val_test_any = val_all & test_all
    if val_test_inst or val_test_src or val_test_any:
        violations.append(
            f"VAL/TEST leakage: instance_id={len(val_test_inst)}, "
            f"source_instance_id={len(val_test_src)}, any={len(val_test_any)} "
            f"(sample={sorted(val_test_any)[:5]})"
        )

    tr_val_inst = tr_inst & val_inst
    tr_val_src = tr_src & val_src
    tr_val_any = tr_all & val_all
    if tr_val_inst or tr_val_src or tr_val_any:
        violations.append(
            f"TRAIN/VAL leakage: instance_id={len(tr_val_inst)}, "
            f"source_instance_id={len(tr_val_src)}, any={len(tr_val_any)} "
            f"(sample={sorted(tr_val_any)[:5]})"
        )

    if tr_max_extra > max_allowed_extra_assignments:
        violations.append(
            f"TRAIN OOL cap violated: max(num_extra_assignments)={tr_max_extra} > {max_allowed_extra_assignments}"
        )
    if val_rows > 0 and val_max_extra > max_allowed_extra_assignments:
        violations.append(
            f"VAL OOL cap violated: max(num_extra_assignments)={val_max_extra} > {max_allowed_extra_assignments}"
        )

    if violations:
        raise LeakageError("Zero-leakage gate FAILED:\n  - " + "\n  - ".join(violations))

    return {
        "passed": True,
        "train_rows": tr_rows,
        "train_unique_instance_ids": len(tr_inst),
        "train_unique_source_instance_ids": len(tr_src),
        "train_max_extra_assignments": tr_max_extra,
        "val_rows": val_rows,
        "val_unique_instance_ids": len(val_inst),
        "val_unique_source_instance_ids": len(val_src),
        "val_max_extra_assignments": val_max_extra,
        "test_instance_ids": len(test_set.instance_ids),
        "test_source_instance_ids": len(test_set.source_instance_ids),
        "max_allowed_extra_assignments": max_allowed_extra_assignments,
        "overlaps": {
            "train_test": 0,
            "val_test": 0,
            "train_val": 0,
        },
    }


# ---------------------------------------------------------------------------
# Tokenizer Protocol & Exact Prefix + "\n" + Completion Tokenization
# ---------------------------------------------------------------------------


class TokenizerProtocol(Protocol):
    eos_token_id: int | None
    pad_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...


def load_statebench_tokenizer(
    name_or_path: str = OFFICIAL_TOKENIZER_NAME,
    *,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Any:
    """Load official OLMo-3 Dolma2 tokenizer (or any HF fast tokenizer) with strict ID defaults."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        name_or_path,
        use_fast=True,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        local_files_only=local_files_only,
    )
    if tok.eos_token_id is None and name_or_path == OFFICIAL_TOKENIZER_NAME:
        tok.eos_token_id = OFFICIAL_EOS_TOKEN_ID
    if tok.pad_token_id is None:
        tok.pad_token_id = (
            OFFICIAL_PAD_TOKEN_ID
            if name_or_path == OFFICIAL_TOKENIZER_NAME
            else (tok.eos_token_id if tok.eos_token_id is not None else 0)
        )
    return tok


class ByteLevelTestTokenizer:
    """Zero-network deterministic byte-level tokenizer (vocab=258) for fast CPU unit tests."""

    def __init__(self) -> None:
        self.vocab_size = 258
        self.eos_token_id = 256
        self.pad_token_id = 257

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for tid in token_ids:
            t = int(tid)
            if t in (self.eos_token_id, self.pad_token_id):
                if skip_special_tokens:
                    continue
            if 0 <= t < 256:
                raw.append(t)
        return raw.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class TokenizedExample:
    input_ids: list[int]
    completion_mask: list[int]  # 0 on prompt+joiner, 1 on completion (+EOS if enabled)
    prompt_len: int
    boundary_merged: bool


def tokenize_example(
    prefix: str,
    completion: str,
    tokenizer: TokenizerProtocol,
    *,
    joiner: str = "\n",
    append_eos: bool = True,
    eos_token_id: int | None = None,
) -> TokenizedExample:
    """Serialize `prefix + joiner + completion` (+ optional EOS) with exact `completion_mask`.

    Preserves exact full-string BPE tokenization (`prefix + joiner + completion`) while cleanly
    identifying the first completion token index even if a BPE merge straddles the joiner boundary.
    """
    prompt_str = prefix + joiner
    full_str = prompt_str + completion
    prefix_ids = [int(t) for t in tokenizer.encode(prompt_str, add_special_tokens=False)]
    full_ids = [int(t) for t in tokenizer.encode(full_str, add_special_tokens=False)]

    boundary_merged = False
    if len(full_ids) >= len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
        prompt_len = len(prefix_ids)
    else:
        boundary_merged = True
        # Find longest common prefix between prefix_ids and full_ids
        lcp = 0
        limit = min(len(prefix_ids), len(full_ids))
        while lcp < limit and prefix_ids[lcp] == full_ids[lcp]:
            lcp += 1
        prompt_len = lcp

    if append_eos:
        eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        if eos is None:
            eos = OFFICIAL_EOS_TOKEN_ID
        full_ids.append(int(eos))

    mask = [0] * prompt_len + [1] * (len(full_ids) - prompt_len)
    return TokenizedExample(
        input_ids=full_ids,
        completion_mask=mask,
        prompt_len=prompt_len,
        boundary_merged=boundary_merged,
    )


# ---------------------------------------------------------------------------
# Fast Pre-Tokenized Memory-Mapped Builder & PyTorch Datasets
# ---------------------------------------------------------------------------


def build_tokenized_memmap(
    jsonl_paths: str | Path | Sequence[str | Path],
    output_prefix: str | Path,
    tokenizer: TokenizerProtocol,
    *,
    joiner: str = "\n",
    append_eos: bool = True,
    eos_token_id: int | None = None,
    max_examples: int | None = None,
) -> dict[str, Any]:
    """Stream JSONL files into flat uint32 tokens + uint8 completion_mask + int64 doc offsets.

    Produces:
      - `<output_prefix>.tokens.bin` (uint32)
      - `<output_prefix>.mask.bin`   (uint8, 1 on completion+EOS tokens, 0 on prefix+joiner)
      - `<output_prefix>.offsets.npy` (int64, length `num_docs + 1`)
      - `<output_prefix>.meta.json`
    """
    prefix_path = Path(output_prefix)
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    tokens_path = Path(f"{prefix_path}.tokens.bin")
    mask_path = Path(f"{prefix_path}.mask.bin")
    offsets_path = Path(f"{prefix_path}.offsets.npy")
    meta_path = Path(f"{prefix_path}.meta.json")

    files = _iter_jsonl_files(jsonl_paths)
    offsets: list[int] = [0]
    total_tokens = 0
    total_completion_tokens = 0
    num_docs = 0
    boundary_merges = 0
    max_doc_len = 0

    with tokens_path.open("wb") as tf, mask_path.open("wb") as mf:
        for fp in files:
            with fp.open("rb") as src:
                for raw in src:
                    if not raw.strip():
                        continue
                    if max_examples is not None and num_docs >= max_examples:
                        break
                    rec = _loads_jsonl(raw)
                    tok = tokenize_example(
                        str(rec["prefix"]),
                        str(rec["completion"]),
                        tokenizer,
                        joiner=joiner,
                        append_eos=append_eos,
                        eos_token_id=eos_token_id,
                    )
                    arr_tok = np.asarray(tok.input_ids, dtype=np.uint32)
                    arr_msk = np.asarray(tok.completion_mask, dtype=np.uint8)
                    tf.write(arr_tok.tobytes())
                    mf.write(arr_msk.tobytes())
                    n = len(tok.input_ids)
                    total_tokens += n
                    total_completion_tokens += int(arr_msk.sum())
                    max_doc_len = max(max_doc_len, n)
                    num_docs += 1
                    if tok.boundary_merged:
                        boundary_merges += 1
                    offsets.append(total_tokens)
            if max_examples is not None and num_docs >= max_examples:
                break

    np.save(offsets_path, np.asarray(offsets, dtype=np.int64))
    meta = {
        "num_docs": num_docs,
        "total_tokens": total_tokens,
        "total_completion_tokens": total_completion_tokens,
        "max_doc_len": max_doc_len,
        "boundary_merges": boundary_merges,
        "joiner": joiner,
        "append_eos": append_eos,
        "eos_token_id": (
            eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", OFFICIAL_EOS_TOKEN_ID)
        ),
        "pad_token_id": getattr(tokenizer, "pad_token_id", OFFICIAL_PAD_TOKEN_ID),
        "tokens_path": str(tokens_path),
        "mask_path": str(mask_path),
        "offsets_path": str(offsets_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


class PackedStateBenchDataset(Dataset[dict[str, torch.Tensor]]):
    """Fixed-`seq_len` contiguous packed dataset (Dolma style) backed by memory-mapped binaries.

    Each item returns `seq_len` tokens with aligned next-token `labels` and `completion_mask`
    (shifted identically to `labels`, so `completion_mask[i]` indicates whether predicting
    `labels[i]` = `tokens[start + i + 1]` is a completion/EOS target).
    """

    def __init__(self, memmap_prefix: str | Path, seq_len: int, *, stride: int | None = None) -> None:
        self.prefix = Path(memmap_prefix)
        self.meta = json.loads(Path(f"{self.prefix}.meta.json").read_text(encoding="utf-8"))
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len
        if self.seq_len < 2 or self.stride < 1:
            raise ValueError(f"Invalid seq_len={self.seq_len} or stride={self.stride}")
        self.total_tokens = int(self.meta["total_tokens"])
        self._tokens_path = Path(f"{self.prefix}.tokens.bin")
        self._mask_path = Path(f"{self.prefix}.mask.bin")
        self._tokens: np.memmap | None = None
        self._mask: np.memmap | None = None

        # Need seq_len + 1 tokens to form (input_ids[0..L-1], labels[1..L])
        if self.total_tokens < self.seq_len + 1:
            self._num_chunks = 0
        else:
            self._num_chunks = 1 + (self.total_tokens - (self.seq_len + 1)) // self.stride

    def _ensure_open(self) -> tuple[np.memmap, np.memmap]:
        if self._tokens is None or self._mask is None:
            self._tokens = np.memmap(self._tokens_path, dtype=np.uint32, mode="r", shape=(self.total_tokens,))
            self._mask = np.memmap(self._mask_path, dtype=np.uint8, mode="r", shape=(self.total_tokens,))
        return self._tokens, self._mask

    def __len__(self) -> int:
        return self._num_chunks

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0 or idx >= self._num_chunks:
            raise IndexError(idx)
        tokens, mask = self._ensure_open()
        start = idx * self.stride
        end = start + self.seq_len + 1
        chunk = np.asarray(tokens[start:end], dtype=np.int64)
        cmask = np.asarray(mask[start:end], dtype=np.bool_)
        return {
            "input_ids": torch.from_numpy(chunk[:-1].copy()),
            "labels": torch.from_numpy(chunk[1:].copy()),
            "completion_mask": torch.from_numpy(cmask[1:].copy()),
            "attention_mask": torch.ones(self.seq_len, dtype=torch.bool),
        }


class PaddedStateBenchDataset(Dataset[dict[str, torch.Tensor]]):
    """Document-level right-padded dataset backed by pre-tokenized memmap binaries.

    Preserves exact document boundaries (1 example per row, zero cross-document packing).
    Pads on the right with `pad_token_id` and sets padded `labels` to `-100`.
    """

    def __init__(
        self,
        memmap_prefix: str | Path,
        *,
        max_seq_len: int | None = None,
        pad_token_id: int | None = None,
    ) -> None:
        self.prefix = Path(memmap_prefix)
        self.meta = json.loads(Path(f"{self.prefix}.meta.json").read_text(encoding="utf-8"))
        self.total_tokens = int(self.meta["total_tokens"])
        self.offsets = np.load(Path(f"{self.prefix}.offsets.npy"))
        self.num_docs = int(len(self.offsets) - 1)
        self.max_seq_len = int(max_seq_len) if max_seq_len is not None else int(self.meta["max_doc_len"])
        self.pad_token_id = (
            int(pad_token_id) if pad_token_id is not None else int(self.meta.get("pad_token_id", OFFICIAL_PAD_TOKEN_ID))
        )
        self._tokens_path = Path(f"{self.prefix}.tokens.bin")
        self._mask_path = Path(f"{self.prefix}.mask.bin")
        self._tokens: np.memmap | None = None
        self._mask: np.memmap | None = None

    def _ensure_open(self) -> tuple[np.memmap, np.memmap]:
        if self._tokens is None or self._mask is None:
            self._tokens = np.memmap(self._tokens_path, dtype=np.uint32, mode="r", shape=(self.total_tokens,))
            self._mask = np.memmap(self._mask_path, dtype=np.uint8, mode="r", shape=(self.total_tokens,))
        return self._tokens, self._mask

    def __len__(self) -> int:
        return self.num_docs

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0 or idx >= self.num_docs:
            raise IndexError(idx)
        tokens, mask = self._ensure_open()
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        doc_tok = np.asarray(tokens[s:e], dtype=np.int64)
        doc_msk = np.asarray(mask[s:e], dtype=np.bool_)
        # Truncate only if caller explicitly chose max_seq_len < doc_len (never on eval!)
        if len(doc_tok) > self.max_seq_len:
            doc_tok = doc_tok[: self.max_seq_len]
            doc_msk = doc_msk[: self.max_seq_len]
        L = len(doc_tok)
        return {
            "input_ids": torch.from_numpy(doc_tok.copy()),
            "completion_mask": torch.from_numpy(doc_msk.copy()),
            "length": torch.tensor(L, dtype=torch.long),
        }

    def collate_fn(self, batch: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Right-pad a variable-length batch cleanly for causal next-token training."""
        max_len = max(int(item["input_ids"].numel()) for item in batch)
        # Need length >= 2 for shifted (input_ids, labels)
        seq_out = max(1, max_len - 1)
        B = len(batch)
        input_ids = torch.full((B, seq_out), self.pad_token_id, dtype=torch.long)
        labels = torch.full((B, seq_out), -100, dtype=torch.long)
        comp_mask = torch.zeros((B, seq_out), dtype=torch.bool)
        attn_mask = torch.zeros((B, seq_out), dtype=torch.bool)

        for i, item in enumerate(batch):
            tok = item["input_ids"]
            msk = item["completion_mask"]
            L = int(tok.numel())
            if L < 2:
                continue
            n = L - 1
            input_ids[i, :n] = tok[:-1]
            labels[i, :n] = tok[1:]
            comp_mask[i, :n] = msk[1:]
            attn_mask[i, :n] = True

        return {
            "input_ids": input_ids,
            "labels": labels,
            "completion_mask": comp_mask,
            "attention_mask": attn_mask,
        }


class StreamingJsonlStateBenchDataset(IterableDataset[dict[str, torch.Tensor]]):
    """Memory-light streaming JSONL loader that packs tokenized examples into `seq_len` windows.

    Supports multi-worker DataLoader sharding and deterministic epoch-level buffer shuffling.
    """

    def __init__(
        self,
        jsonl_paths: str | Path | Sequence[str | Path],
        tokenizer: TokenizerProtocol,
        *,
        seq_len: int = 2048,
        joiner: str = "\n",
        append_eos: bool = True,
        shuffle_buffer: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.files = _iter_jsonl_files(jsonl_paths)
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.joiner = joiner
        self.append_eos = append_eos
        self.shuffle_buffer = int(shuffle_buffer)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _iter_raw_records(self) -> Iterator[dict[str, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        files = list(self.files)
        rng = random.Random(self.seed + 1009 * self._epoch + worker_id)
        if self.shuffle_buffer > 0:
            rng.shuffle(files)

        buf: list[dict[str, Any]] = []
        row_idx = 0
        for fp in files:
            with fp.open("rb") as f:
                for raw in f:
                    if not raw.strip():
                        continue
                    if row_idx % num_workers != worker_id:
                        row_idx += 1
                        continue
                    row_idx += 1
                    rec = _loads_jsonl(raw)
                    if self.shuffle_buffer <= 0:
                        yield rec
                    else:
                        buf.append(rec)
                        if len(buf) >= self.shuffle_buffer:
                            pick = rng.randrange(len(buf))
                            buf[pick], buf[-1] = buf[-1], buf[pick]
                            yield buf.pop()
        if buf:
            rng.shuffle(buf)
            yield from buf

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        tok_buf: list[int] = []
        msk_buf: list[int] = []
        need = self.seq_len + 1
        for rec in self._iter_raw_records():
            tok = tokenize_example(
                str(rec["prefix"]),
                str(rec["completion"]),
                self.tokenizer,
                joiner=self.joiner,
                append_eos=self.append_eos,
            )
            tok_buf.extend(tok.input_ids)
            msk_buf.extend(tok.completion_mask)
            while len(tok_buf) >= need:
                chunk_tok = tok_buf[:need]
                chunk_msk = msk_buf[:need]
                del tok_buf[: self.seq_len]
                del msk_buf[: self.seq_len]
                yield {
                    "input_ids": torch.tensor(chunk_tok[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk_tok[1:], dtype=torch.long),
                    "completion_mask": torch.tensor(chunk_msk[1:], dtype=torch.bool),
                    "attention_mask": torch.ones(self.seq_len, dtype=torch.bool),
                }


__all__ = [
    "ALL_FAMILIES",
    "ByteLevelTestTokenizer",
    "DEFAULT_APERIODIC_CONSTANTS",
    "DEFAULT_NUM_VALUES",
    "DEFAULT_NUM_VARIABLES",
    "DEFAULT_TRAIN_MAX_EXTRA_ASSIGNMENTS",
    "LeakageError",
    "OFFICIAL_EOS_TOKEN_ID",
    "OFFICIAL_HF_REPO",
    "OFFICIAL_HF_REVISION_V1_RULER",
    "OFFICIAL_HF_REVISION_V2",
    "OFFICIAL_PAD_TOKEN_ID",
    "OFFICIAL_TOKENIZER_NAME",
    "OFFICIAL_VOCAB_SIZE",
    "PHASE2_FORMATTERS",
    "PHASE3_V2_FORMATTERS",
    "PackedStateBenchDataset",
    "PaddedStateBenchDataset",
    "SemanticIdSet",
    "SplitBuildConfig",
    "StreamingJsonlStateBenchDataset",
    "TokenizedExample",
    "TokenizerProtocol",
    "build_leak_free_splits",
    "build_tokenized_memmap",
    "derive_seed",
    "load_official_test_semantic_ids",
    "load_statebench_tokenizer",
    "load_v2_formatters",
    "tokenize_example",
    "verify_zero_leakage",
]
