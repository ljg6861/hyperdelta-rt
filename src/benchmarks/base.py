"""Common dataset, split-manifest, SHA-256 anti-leakage verification, and collation utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from torch.utils.data import Dataset

from src.common import IGNORE_INDEX, TaskSpec


def sha256_str(text: str) -> str:
    """Return hex SHA-256 digest of a canonical UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_digest(hashes: Sequence[str]) -> str:
    """Deterministic aggregate SHA-256 digest over a split's sorted example hashes."""
    h = hashlib.sha256()
    for item in sorted(hashes):
        h.update(item.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass
class ExampleRecord:
    """Single benchmark example with explicit leakage-audit hashes and metadata."""

    input_ids: List[int]
    labels: List[int]
    example_hash: str
    canonical_hash: str
    difficulty: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)


class BenchmarkDataset(Dataset):
    """In-memory deterministic PyTorch Dataset wrapping ExampleRecords."""

    def __init__(
        self,
        records: List[ExampleRecord],
        split_name: str,
        task_spec: TaskSpec,
    ) -> None:
        self.records = records
        self.split_name = split_name
        self.task_spec = task_spec

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        inp = torch.tensor(rec.input_ids, dtype=torch.long)
        lbl = torch.tensor(rec.labels, dtype=torch.long)
        mask = torch.ones_like(inp, dtype=torch.bool)
        return {
            "input_ids": inp,
            "labels": lbl,
            "attention_mask": mask,
            "example_hash": rec.example_hash,
            "canonical_hash": rec.canonical_hash,
            "difficulty": float(rec.difficulty),
            "meta": rec.meta,
        }

    def example_hashes(self) -> List[str]:
        return [r.example_hash for r in self.records]

    def canonical_hashes(self) -> List[str]:
        return [r.canonical_hash for r in self.records]


@dataclass
class BenchmarkSplits:
    """Container for strictly disjoint Train / ID-Val / ID-Test / OOD-Test splits."""

    task_spec: TaskSpec
    train: BenchmarkDataset
    id_val: BenchmarkDataset
    id_test: BenchmarkDataset
    ood_tests: Dict[str, BenchmarkDataset]
    manifest: Dict[str, Any]


def verify_and_build_manifest(
    train: BenchmarkDataset,
    id_val: BenchmarkDataset,
    id_test: BenchmarkDataset,
    ood_tests: Dict[str, BenchmarkDataset],
    extra_manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify strict 0-overlap on both exact and symmetry-canonical SHA-256 hashes.

    Raises AssertionError if ANY overlap is detected between Train and any eval split,
    or between ID-Val / ID-Test / OOD-Test splits.
    """
    named_splits: List[Tuple[str, BenchmarkDataset]] = [
        ("train", train),
        ("id_val", id_val),
        ("id_test", id_test),
    ] + list(ood_tests.items())

    ex_sets: Dict[str, Set[str]] = {}
    canon_sets: Dict[str, Set[str]] = {}
    split_hashes: Dict[str, str] = {}
    split_sizes: Dict[str, int] = {}

    for name, ds in named_splits:
        ex_h = ds.example_hashes()
        can_h = ds.canonical_hashes()
        ex_sets[name] = set(ex_h)
        canon_sets[name] = set(can_h)
        split_hashes[name] = split_digest(ex_h)
        split_sizes[name] = len(ds)

    # Check pairwise disjointness across all splits
    names = [n for n, _ in named_splits]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ni, nj = names[i], names[j]
            ex_overlap = ex_sets[ni] & ex_sets[nj]
            can_overlap = canon_sets[ni] & canon_sets[nj]
            if ex_overlap:
                raise AssertionError(
                    f"Exact example hash overlap ({len(ex_overlap)}) between '{ni}' and '{nj}'"
                )
            if can_overlap:
                raise AssertionError(
                    f"Canonical hash overlap ({len(can_overlap)}) between '{ni}' and '{nj}'"
                )

    manifest: Dict[str, Any] = {
        "split_hashes": split_hashes,
        "split_sizes": split_sizes,
        "zero_overlap_verified": True,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    return manifest


def make_collate_fn(pad_token_id: int = 0, ignore_index: int = IGNORE_INDEX):
    """Create a padding collate_fn for variable-length benchmark batches."""

    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(item["input_ids"].size(0) for item in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        labels = torch.full((bsz, max_len), ignore_index, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        difficulties = torch.zeros(bsz, dtype=torch.float32)

        for i, item in enumerate(batch):
            L = item["input_ids"].size(0)
            input_ids[i, :L] = item["input_ids"]
            labels[i, :L] = item["labels"]
            attention_mask[i, :L] = item["attention_mask"]
            difficulties[i] = item["difficulty"]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "difficulty": difficulties,
            "example_hashes": [item["example_hash"] for item in batch],
            "meta": [item["meta"] for item in batch],
        }

    return _collate
