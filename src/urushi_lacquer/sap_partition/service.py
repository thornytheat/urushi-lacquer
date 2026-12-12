"""Public service facade for raw lacquer vat partitioning and window alignment."""

from __future__ import annotations

from typing import Dict, List, Sequence

from .contracts import PartitionPlan, PartitionedVatBatch, SapSample, StirWindow
from .vat_slicer import compute_canonical_payload_digest, partition_lacquer_samples


class SapPartitionService:
    """Orchestrates stir-window intake, sharding, and padding mask generation."""

    def partition_batch(
        self,
        batch_id: str,
        samples: Sequence[SapSample],
        plan: PartitionPlan | None = None,
    ) -> PartitionedVatBatch:
        active_plan = plan or PartitionPlan()
        return partition_lacquer_samples(batch_id=batch_id, samples=samples, plan=active_plan)

    def partition_from_dicts(
        self,
        batch_id: str,
        raw_records: Sequence[Dict[str, object]],
        batch_size: int = 16,
        num_shards: int = 1,
        pad_to_batch: bool = False,
        window_start: float | None = None,
        window_end: float | None = None,
    ) -> PartitionedVatBatch:
        samples: List[SapSample] = [SapSample.from_dict(rec) for rec in raw_records]
        window = (
            StirWindow(start_hour=window_start, end_hour=window_end)
            if window_start is not None and window_end is not None
            else None
        )
        plan = PartitionPlan(
            batch_size=batch_size,
            num_shards=num_shards,
            pad_to_batch=pad_to_batch,
            window=window,
        )
        return self.partition_batch(batch_id=batch_id, samples=samples, plan=plan)

    def payload_digest(self, samples: Sequence[SapSample]) -> str:
        return compute_canonical_payload_digest(samples)

    def count_active_samples(self, partitioned: PartitionedVatBatch) -> int:
        return sum(shard.active_count for shard in partitioned.shards)
