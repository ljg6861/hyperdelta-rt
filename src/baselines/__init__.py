"""Baseline model registry and factory."""

from __future__ import annotations

from typing import Any

from src.baselines.dual_stream_recursive import DualStreamRecursiveTransformer
from src.baselines.huginn_recurrent import HuginnRecurrentTransformer
from src.baselines.looped_transformer import LoopedTransformer
from src.baselines.standard_transformer import StandardTransformer
from src.common import BaseModel, ModelConfig


BASELINE_CLASSES = {
    "standard": StandardTransformer,
    "standard_transformer": StandardTransformer,
    "looped": LoopedTransformer,
    "looped_transformer": LoopedTransformer,
    "huginn": HuginnRecurrentTransformer,
    "huginn_recurrent": HuginnRecurrentTransformer,
    "dual_stream": DualStreamRecursiveTransformer,
    "dual_stream_recursive": DualStreamRecursiveTransformer,
}


def build_baseline(name: str, config: ModelConfig, **kwargs: Any) -> BaseModel:
    """Instantiate any baseline model by name."""
    key = name.lower()
    if key not in BASELINE_CLASSES:
        raise ValueError(f"Unknown baseline '{name}'. Available: {list(BASELINE_CLASSES)}")
    return BASELINE_CLASSES[key](config=config, **kwargs)


__all__ = [
    "StandardTransformer",
    "LoopedTransformer",
    "HuginnRecurrentTransformer",
    "DualStreamRecursiveTransformer",
    "BASELINE_CLASSES",
    "build_baseline",
]
