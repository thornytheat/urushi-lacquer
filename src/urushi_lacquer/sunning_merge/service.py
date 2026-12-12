"""Public service facade for deterministic cross-shard lacquer gradient merging."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from ..urushiol_norm.contracts import NormalizedVatBatch, NormalizedVatMicroBatch
from .contracts import FilmModelWeights, MergedGradient, ShardGradientBundle
from .tree_merge import (
    combine_bundles,
    finalize_merged_gradient,
    reduce_microbatch,
    reduce_normalized_batch_by_shard,
)


class SunningMergeService:
    """Produces reorder-, batch-, and shard-invariant gradients across sunning vats."""

    def compute_shard_bundles(
        self,
        batch: NormalizedVatBatch,
        weights: FilmModelWeights,
    ) -> List[ShardGradientBundle]:
        return reduce_normalized_batch_by_shard(batch=batch, weights=weights)

    def compute_microbatch_bundles(
        self,
        batch: NormalizedVatBatch,
        weights: FilmModelWeights,
    ) -> List[ShardGradientBundle]:
        bundles: List[ShardGradientBundle] = []
        for shard in batch.shards:
            for mb in shard.microbatches:
                bundles.append(
                    reduce_microbatch(
                        microbatch=mb,
                        rule_version=batch.rule_version,
                        weights=weights,
                    )
                )
        return bundles

    def compute_single_microbatch_bundle(
        self,
        microbatch: NormalizedVatMicroBatch,
        rule_version: str,
        weights: FilmModelWeights,
    ) -> ShardGradientBundle:
        return reduce_microbatch(
            microbatch=microbatch,
            rule_version=rule_version,
            weights=weights,
        )

    def combine_shard_bundles(
        self,
        bundles: Sequence[ShardGradientBundle],
        shard_id: int = -1,
    ) -> ShardGradientBundle:
        return combine_bundles(bundles=bundles, shard_id=shard_id)

    def merge_bundles(
        self,
        bundles: Sequence[ShardGradientBundle],
        shard_factors: Optional[Dict[int, float]] = None,
    ) -> MergedGradient:
        return finalize_merged_gradient(bundles=bundles, shard_factors=shard_factors)

    def merge_normalized_batch(
        self,
        batch: NormalizedVatBatch,
        weights: FilmModelWeights,
        shard_factors: Optional[Dict[int, float]] = None,
    ) -> MergedGradient:
        bundles = self.compute_shard_bundles(batch=batch, weights=weights)
        return self.merge_bundles(bundles=bundles, shard_factors=shard_factors)
