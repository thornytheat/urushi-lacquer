"""Public service facade for lacquer feature normalization and moment merging."""

from __future__ import annotations

from typing import Sequence, Tuple

from ..lacquer_repo.contracts import RefiningRuleVersion, ScalingAnchor
from ..sap_partition.contracts import PartitionedVatBatch, SapSample
from .contracts import FeatureMomentSummary, NormalizedVatBatch
from .enzyme_scaler import (
    compute_shifted_moments,
    inspect_sample_sentinel,
    merge_moment_summaries,
    normalize_partitioned_batch,
)


class UrushiolNormService:
    """Applies shift-stabilized scaling, sentinel masking, and associative stats merging."""

    def normalize_batch(
        self,
        partitioned: PartitionedVatBatch,
        rule: RefiningRuleVersion,
        use_batch_moments: bool = False,
    ) -> NormalizedVatBatch:
        return normalize_partitioned_batch(
            partitioned=partitioned,
            rule=rule,
            use_batch_moments=use_batch_moments,
        )

    def estimate_shard_moments(
        self,
        samples: Sequence[SapSample],
        anchor: ScalingAnchor,
        min_std_floor: float = 1e-6,
    ) -> FeatureMomentSummary:
        pairs: Sequence[Tuple[SapSample, float]] = [
            (s, 0.0 if (s.is_padding or s.is_retracted) else 1.0) for s in samples
        ]
        return compute_shifted_moments(pairs, anchor=anchor, min_std_floor=min_std_floor)

    def merge_moments(
        self,
        summaries: Sequence[FeatureMomentSummary],
        min_std_floor: float = 1e-6,
    ) -> FeatureMomentSummary:
        return merge_moment_summaries(summaries=summaries, min_std_floor=min_std_floor)

    def validate_sample(self, sample: SapSample) -> Tuple[bool, str]:
        return inspect_sample_sentinel(sample, 0.0 if sample.is_padding else 1.0)
