"""Deterministic cross-shard and microbatch gradient reduction for lacquer curing."""

from .contracts import (
    FilmModelWeights,
    MergedGradient,
    SampleGradientRecord,
    ShardGradientBundle,
)
from .service import SunningMergeService

__all__ = [
    "FilmModelWeights",
    "MergedGradient",
    "SampleGradientRecord",
    "ShardGradientBundle",
    "SunningMergeService",
]
