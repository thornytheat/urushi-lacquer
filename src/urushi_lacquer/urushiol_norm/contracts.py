"""Data contracts for lacquer feature normalization and sentinel isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class FeatureMomentSummary:
    """Shift-stabilized sufficient statistics for the four lacquer refining features."""

    valid_count: int
    anchor: Tuple[float, float, float, float]
    means: Tuple[float, float, float, float]
    stds: Tuple[float, float, float, float]
    zero_var_flags: Tuple[bool, bool, bool, bool]
    sum_shifted_int: Tuple[int, int, int, int]
    sum_sq_shifted_int: Tuple[int, int, int, int]

    def to_dict(self) -> Dict[str, object]:
        return {
            "valid_count": self.valid_count,
            "means": list(self.means),
            "stds": list(self.stds),
            "zero_var_flags": list(self.zero_var_flags),
        }


@dataclass(frozen=True)
class SentinelDiagnostics:
    """Counts of sensor sentinel rejections and masked slots during normalization."""

    total_slots: int
    valid_slots: int
    padding_masked: int
    retracted_masked: int
    sentinel_masked: int
    clamped_feature_count: int


@dataclass(frozen=True)
class NormalizedSample:
    """Normalized refining observation with guaranteed zeroed masked features."""

    sample_id: str
    vat_id: str
    features: Tuple[float, float, float, float]
    gloss_60deg: float
    film_hardness: float
    sample_weight: float
    effective_mask: float
    sentinel_reason: str = ""


@dataclass(frozen=True)
class NormalizedVatMicroBatch:
    """Normalized microbatch preserving shard index and active counts."""

    shard_id: int
    microbatch_index: int
    samples: Tuple[NormalizedSample, ...]
    valid_count: int
    masked_count: int


@dataclass(frozen=True)
class NormalizedVatShard:
    """All normalized microbatches belonging to one vat shard."""

    shard_id: int
    vat_ids: Tuple[str, ...]
    microbatches: Tuple[NormalizedVatMicroBatch, ...]
    valid_count: int
    masked_count: int


@dataclass(frozen=True)
class NormalizedVatBatch:
    """Full normalized lacquer batch bound to an explicit refining rule version."""

    batch_id: str
    sap_lot: str
    rule_version: str
    payload_digest: str
    shards: Tuple[NormalizedVatShard, ...]
    moments: FeatureMomentSummary
    diagnostics: SentinelDiagnostics
