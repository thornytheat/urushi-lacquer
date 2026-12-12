"""Shifted variance scaling, sentinel hygrometer rejection, and zero-mask kernel."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import List, Sequence, Tuple

from ..lacquer_repo.contracts import RefiningRuleVersion, ScalingAnchor
from ..sap_partition.contracts import PartitionedVatBatch, SapSample
from .contracts import (
    FeatureMomentSummary,
    NormalizedSample,
    NormalizedVatBatch,
    NormalizedVatMicroBatch,
    NormalizedVatShard,
    SentinelDiagnostics,
)

MOMENT_FIXED_SCALE = 10**9
SENTINEL_CODES = (-999.0, -9999.0, 9999.0)


def inspect_sample_sentinel(sample: SapSample, slot_mask: float) -> Tuple[bool, str]:
    """Validate finiteness and physical lacquer sensor bounds; reject sentinels."""
    if sample.is_padding or slot_mask <= 0.0:
        return False, "padding_or_zero_mask"
    if sample.is_retracted:
        return False, "retracted_sample"
    if not math.isfinite(sample.sample_weight) or sample.sample_weight <= 0.0:
        return False, "invalid_weight"
    vals = (*sample.raw_feature_tuple(), sample.gloss_60deg, sample.film_hardness)
    if any(not math.isfinite(v) for v in vals):
        return False, "non_finite_reading"
    if any(abs(f - code) <= 1e-6 for f in sample.raw_feature_tuple() for code in SENTINEL_CODES):
        return False, "hygrometer_or_sensor_sentinel"
    if not (0.0 < sample.urushiol_pct <= 100.0):
        return False, "urushiol_out_of_range"
    if not (0.0 <= sample.laccase_unit <= 500.0):
        return False, "laccase_out_of_range"
    if not (-20.0 <= sample.vat_temp_c <= 90.0):
        return False, "vat_temp_out_of_range"
    if not (0.0 <= sample.cure_rh_pct <= 100.0):
        return False, "cure_rh_out_of_range"
    return True, ""


def finalize_moment_summary(
    valid_count: int, anchor: Tuple[float, float, float, float],
    sum_shifted_int: Tuple[int, int, int, int], sum_sq_shifted_int: Tuple[int, int, int, int],
    min_std_floor: float,
) -> FeatureMomentSummary:
    """Convert exact shifted integer sufficient statistics into stable mean/std."""
    if valid_count <= 0:
        return FeatureMomentSummary(0, anchor, anchor, (1.0, 1.0, 1.0, 1.0), (True, True, True, True), (0, 0, 0, 0), (0, 0, 0, 0))
    scale_dec = Decimal(MOMENT_FIXED_SCALE)
    n_dec = Decimal(valid_count)
    means: List[float] = []
    stds: List[float] = []
    zero_flags: List[bool] = []
    for i in range(4):
        m_shift = Decimal(sum_shifted_int[i]) / (n_dec * scale_dec)
        ex2 = Decimal(sum_sq_shifted_int[i]) / (n_dec * scale_dec * scale_dec)
        std_val = math.sqrt(max(0.0, float(ex2 - m_shift * m_shift)))
        is_zero = std_val < min_std_floor
        means.append(float(Decimal(str(anchor[i])) + m_shift))
        stds.append(1.0 if is_zero else std_val)
        zero_flags.append(is_zero)
    return FeatureMomentSummary(
        valid_count, anchor, tuple(means), tuple(stds), tuple(zero_flags),  # type: ignore[arg-type]
        sum_shifted_int, sum_sq_shifted_int,
    )


def compute_shifted_moments(
    samples: Sequence[Tuple[SapSample, float]], anchor: ScalingAnchor, min_std_floor: float,
) -> FeatureMomentSummary:
    """Compute shift-stabilized exact feature moments across valid samples."""
    anchor_vec = anchor.means
    sum_s = [0, 0, 0, 0]
    sum_sq = [0, 0, 0, 0]
    valid = 0
    for sample, mask in samples:
        if not inspect_sample_sentinel(sample, mask)[0]:
            continue
        valid += 1
        feats = sample.raw_feature_tuple()
        for i in range(4):
            sc = int(round((feats[i] - anchor_vec[i]) * MOMENT_FIXED_SCALE))
            sum_s[i] += sc
            sum_sq[i] += sc * sc
    return finalize_moment_summary(valid, anchor_vec, tuple(sum_s), tuple(sum_sq), min_std_floor)  # type: ignore[arg-type]


def merge_moment_summaries(summaries: Sequence[FeatureMomentSummary], min_std_floor: float) -> FeatureMomentSummary:
    """Associatively merge exact shifted sufficient statistics from multiple shards."""
    if not summaries:
        return finalize_moment_summary(0, (70.0, 28.0, 32.0, 78.0), (0, 0, 0, 0), (0, 0, 0, 0), min_std_floor)
    anchor = summaries[0].anchor
    sum_s = [0, 0, 0, 0]
    sum_sq = [0, 0, 0, 0]
    for s in summaries:
        if s.anchor != anchor:
            raise ValueError("Cannot merge FeatureMomentSummary with mismatched anchors")
        for i in range(4):
            sum_s[i] += s.sum_shifted_int[i]
            sum_sq[i] += s.sum_sq_shifted_int[i]
    return finalize_moment_summary(sum(s.valid_count for s in summaries), anchor, tuple(sum_s), tuple(sum_sq), min_std_floor)  # type: ignore[arg-type]


def scale_feature_vector(
    raw_features: Tuple[float, float, float, float], means: Tuple[float, float, float, float],
    stds: Tuple[float, float, float, float], zero_var_flags: Tuple[bool, bool, bool, bool],
    z_clip: float, min_std_floor: float,
) -> Tuple[Tuple[float, float, float, float], int]:
    """Scale features with zero-variance protection and symmetric z-clamping."""
    scaled: List[float] = []
    clamped = 0
    for i in range(4):
        if zero_var_flags[i] or stds[i] < min_std_floor:
            scaled.append(0.0)
            continue
        z = (raw_features[i] - means[i]) / stds[i]
        if abs(z) > z_clip:
            z = z_clip if z > 0 else -z_clip
            clamped += 1
        scaled.append(z)
    return tuple(scaled), clamped  # type: ignore[return-value]


def normalize_partitioned_batch(
    partitioned: PartitionedVatBatch, rule: RefiningRuleVersion, use_batch_moments: bool = False,
) -> NormalizedVatBatch:
    """Normalize every shard and microbatch with zero-contribution masking."""
    pairs = [(s, m) for sh in partitioned.shards for mb in sh.microbatches for s, m in zip(mb.samples, mb.slot_masks)]
    moments = compute_shifted_moments(pairs, rule.anchor_stats, rule.min_std_floor)
    if use_batch_moments and moments.valid_count > 0:
        means, stds, zflags = moments.means, moments.stds, moments.zero_var_flags
    else:
        means = rule.anchor_stats.means
        stds = tuple(1.0 if s < rule.min_std_floor else s for s in rule.anchor_stats.stds)
        zflags = tuple(s < rule.min_std_floor for s in rule.anchor_stats.stds)

    norm_shards: List[NormalizedVatShard] = []
    tot = val = pad_m = ret_m = sen_m = clamp_n = 0
    for shard in partitioned.shards:
        norm_mbs: List[NormalizedVatMicroBatch] = []
        sh_v = sh_m = 0
        for mb in shard.microbatches:
            items: List[NormalizedSample] = []
            mb_v = mb_m = 0
            for s, mask in zip(mb.samples, mb.slot_masks):
                tot += 1
                ok, reason = inspect_sample_sentinel(s, mask)
                if not ok:
                    mb_m += 1
                    if s.is_padding or mask <= 0.0:
                        pad_m += 1
                    elif s.is_retracted:
                        ret_m += 1
                    else:
                        sen_m += 1
                    items.append(NormalizedSample(s.sample_id, s.vat_id, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0.0, reason))
                    continue
                vec, cl = scale_feature_vector(s.raw_feature_tuple(), means, stds, zflags, rule.z_clip, rule.min_std_floor)
                clamp_n += cl
                mb_v += 1
                val += 1
                items.append(NormalizedSample(s.sample_id, s.vat_id, vec, float(s.gloss_60deg), float(s.film_hardness), float(s.sample_weight), 1.0, ""))
            sh_v += mb_v
            sh_m += mb_m
            norm_mbs.append(NormalizedVatMicroBatch(mb.shard_id, mb.microbatch_index, tuple(items), mb_v, mb_m))
        norm_shards.append(NormalizedVatShard(shard.shard_id, shard.vat_ids, tuple(norm_mbs), sh_v, sh_m))

    diag = SentinelDiagnostics(tot, val, pad_m, ret_m, sen_m, clamp_n)
    return NormalizedVatBatch(partitioned.batch_id, partitioned.sap_lot, rule.version_id, partitioned.payload_digest, tuple(norm_shards), moments, diag)
