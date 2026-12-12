"""Core vat slicing, window filtering, sharding, and padding mask kernel."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Sequence, Tuple

from .contracts import PartitionPlan, PartitionedVatBatch, SapSample, VatMicroBatch, VatShardSlice


def make_padding_sample(shard_id: int, batch_idx: int, slot_idx: int) -> SapSample:
    """Construct a masked empty-vat padding slot with deliberate extreme values."""
    return SapSample(
        f"__pad_s{shard_id}_b{batch_idx}_p{slot_idx}", "PAD-LOT", f"PAD-VAT-{shard_id}",
        -1.0, 9.9e5, 9.9e5, 9.9e5, -999.0, 9.9e5, 9.9e5, 0.0, True, False,
    )


def compute_canonical_payload_digest(samples: Sequence[SapSample]) -> str:
    """Compute an order-invariant SHA-256 digest of non-padding lacquer samples."""
    rows = [
        (
            s.sample_id, s.sap_lot, s.vat_id, round(float(s.stir_hour), 8),
            round(float(s.urushiol_pct), 8), round(float(s.laccase_unit), 8),
            round(float(s.vat_temp_c), 8), round(float(s.cure_rh_pct), 8),
            round(float(s.gloss_60deg), 8), round(float(s.film_hardness), 8),
            round(float(s.sample_weight), 8), bool(s.is_retracted),
        )
        for s in samples if not s.is_padding
    ]
    rows.sort(key=lambda r: str(r[0]))
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def assign_shard_index(sample: SapSample, num_shards: int) -> int:
    """Deterministically map a sample to a shard index via its physical sunning vat."""
    if num_shards == 1:
        return 0
    suffix = sample.vat_id.rsplit("-", 1)[-1]
    if suffix.isdigit():
        return (int(suffix) - 1) % num_shards
    digest = hashlib.blake2b(sample.vat_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_shards


def filter_and_deduplicate(samples: Sequence[SapSample], plan: PartitionPlan) -> Tuple[List[SapSample], int, int, int]:
    """Apply half-open stir window filtering and optional canonical key deduplication."""
    kept: List[SapSample] = []
    seen: set[str] = set()
    dropped_win = dropped_dup = retracted = 0
    for item in samples:
        if item.is_padding:
            continue
        if plan.deduplicate:
            if item.sample_id in seen:
                dropped_dup += 1
                continue
            seen.add(item.sample_id)
        if plan.window is not None and not plan.window.contains(item.stir_hour):
            dropped_win += 1
            continue
        if item.is_retracted:
            retracted += 1
        kept.append(item)
    return kept, dropped_win, dropped_dup, retracted


def slice_shard_microbatches(shard_id: int, shard_samples: Sequence[SapSample], plan: PartitionPlan) -> VatShardSlice:
    """Slice one shard into microbatches with explicit zero masks on padded/retracted slots."""
    mbs: List[VatMicroBatch] = []
    tot_act = tot_pad = 0
    vats = tuple(sorted({s.vat_id for s in shard_samples if not s.is_padding}))
    for b_idx, start in enumerate(range(0, len(shard_samples), plan.batch_size)):
        chunk = list(shard_samples[start : start + plan.batch_size])
        masks = [0.0 if (s.is_padding or s.is_retracted or s.sample_weight <= 0.0) else 1.0 for s in chunk]
        act_c = sum(1 for m in masks if m > 0.0)
        pad_c = 0
        if plan.pad_to_batch and len(chunk) < plan.batch_size:
            for p_idx in range(plan.batch_size - len(chunk)):
                chunk.append(make_padding_sample(shard_id, b_idx, p_idx))
                masks.append(0.0)
                pad_c += 1
        tot_act += act_c
        tot_pad += pad_c
        mbs.append(VatMicroBatch(shard_id, b_idx, tuple(chunk), tuple(masks), act_c, pad_c))
    return VatShardSlice(shard_id, vats, tuple(mbs), tot_act, tot_pad)


def partition_lacquer_samples(batch_id: str, samples: Sequence[SapSample], plan: PartitionPlan) -> PartitionedVatBatch:
    """Run complete windowing, deduplication, sharding, and microbatch padding."""
    filtered, dropped_win, dropped_dup, retracted = filter_and_deduplicate(samples, plan)
    digest = compute_canonical_payload_digest(filtered)
    buckets: Dict[int, List[SapSample]] = {i: [] for i in range(plan.num_shards)}
    for item in filtered:
        buckets[assign_shard_index(item, plan.num_shards)].append(item)
    shards = tuple(slice_shard_microbatches(i, buckets[i], plan) for i in range(plan.num_shards))
    sap_lot = filtered[0].sap_lot if filtered else "LOT-EMPTY"
    return PartitionedVatBatch(
        batch_id, sap_lot, shards, len(samples), sum(s.active_count for s in shards),
        dropped_win, dropped_dup, retracted, sum(s.padding_count for s in shards), digest,
    )
