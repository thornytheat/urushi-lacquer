"""Canonical key-sorted pairwise tree reduction and exact fixed-point merging."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, getcontext
from typing import Dict, List, Optional, Sequence, Tuple

from ..urushiol_norm.contracts import (
    NormalizedSample,
    NormalizedVatBatch,
    NormalizedVatMicroBatch,
    NormalizedVatShard,
)
from .contracts import FilmModelWeights, MergedGradient, SampleGradientRecord, ShardGradientBundle

ACCUM_SCALE = 10**12
DOWNWEIGHT_SCALE = 10**6
PARAM_DIM = 10
getcontext().prec = 40


def _qint(value: float) -> int:
    return int(round(float(value) * ACCUM_SCALE))


def pairwise_tree_fsum(values: Sequence[float]) -> float:
    """Balanced binary tree reduction using extended-precision math.fsum."""
    n = len(values)
    if n <= 8:
        return math.fsum(values) if n else 0.0
    mid = n // 2
    return math.fsum((pairwise_tree_fsum(values[:mid]), pairwise_tree_fsum(values[mid:])))


def compute_sample_gradient(sample: NormalizedSample, weights: FilmModelWeights) -> Optional[SampleGradientRecord]:
    """Compute exact weighted per-sample gradient; masked slots return None."""
    if sample.effective_mask <= 0.0 or sample.sample_weight <= 0.0:
        return None
    pred_gloss, pred_hard = weights.predict(sample.features)
    err_g = pred_gloss - sample.gloss_60deg
    err_h = pred_hard - sample.film_hardness
    x0, x1, x2, x3 = sample.features
    w = sample.sample_weight * sample.effective_mask
    grad = (
        w * err_g * x0, w * err_g * x1, w * err_g * x2, w * err_g * x3, w * err_g,
        w * err_h * x0, w * err_h * x1, w * err_h * x2, w * err_h * x3, w * err_h,
    )
    return SampleGradientRecord(
        sample.sample_id, sample.vat_id, w, w * 0.5 * err_g * err_g, w * 0.5 * err_h * err_h,
        grad, w * sample.gloss_60deg, w * sample.film_hardness, math.hypot(err_g / 10.0, err_h),
    )


def reduce_samples_to_bundle(
    shard_id: int, vat_ids: Tuple[str, ...], rule_version: str,
    samples: Sequence[NormalizedSample], weights: FilmModelWeights,
) -> ShardGradientBundle:
    """Sort valid samples by canonical sample_id and reduce with tree + exact ints."""
    records: List[SampleGradientRecord] = []
    masked_count = 0
    for sample in samples:
        rec = compute_sample_gradient(sample, weights)
        if rec is None:
            masked_count += 1
        else:
            records.append(rec)
    records.sort(key=lambda r: r.sample_id)

    w_int = g_loss_int = h_loss_int = g_tgt_int = h_tgt_int = 0
    grad_ints = [0] * PARAM_DIM
    max_res = 0.0
    for rec in records:
        w_int += _qint(rec.weight)
        g_loss_int += _qint(rec.loss_gloss)
        h_loss_int += _qint(rec.loss_hardness)
        g_tgt_int += _qint(rec.gloss_target)
        h_tgt_int += _qint(rec.hardness_target)
        max_res = max(max_res, rec.residual_norm)
        for i in range(PARAM_DIM):
            grad_ints[i] += _qint(rec.grad_vector[i])

    tree_grad = tuple(pairwise_tree_fsum([r.grad_vector[i] for r in records]) for i in range(PARAM_DIM))
    mean_g = float(Decimal(g_loss_int) / Decimal(w_int)) if w_int > 0 else 0.0
    mean_h = float(Decimal(h_loss_int) / Decimal(w_int)) if w_int > 0 else 0.0
    return ShardGradientBundle(
        shard_id, vat_ids, rule_version, len(records), masked_count, w_int, g_loss_int, h_loss_int,
        tuple(grad_ints), tree_grad, g_tgt_int, h_tgt_int, mean_g, mean_h, max_res,
    )


def reduce_microbatch(microbatch: NormalizedVatMicroBatch, rule_version: str, weights: FilmModelWeights) -> ShardGradientBundle:
    vat_ids = tuple(sorted({s.vat_id for s in microbatch.samples if s.effective_mask > 0.0}))
    return reduce_samples_to_bundle(microbatch.shard_id, vat_ids, rule_version, microbatch.samples, weights)


def reduce_shard(shard: NormalizedVatShard, rule_version: str, weights: FilmModelWeights) -> ShardGradientBundle:
    bundles = [reduce_microbatch(mb, rule_version, weights) for mb in shard.microbatches]
    if not bundles:
        return reduce_samples_to_bundle(shard.shard_id, shard.vat_ids, rule_version, (), weights)
    return combine_bundles(bundles, shard_id=shard.shard_id, vat_ids=shard.vat_ids)


def combine_bundles(
    bundles: Sequence[ShardGradientBundle], shard_id: int = -1, vat_ids: Optional[Tuple[str, ...]] = None,
) -> ShardGradientBundle:
    """Associatively combine multiple shard/microbatch bundles with exact int sums."""
    if not bundles:
        raise ValueError("Cannot combine an empty sequence of ShardGradientBundle")
    rv = bundles[0].rule_version
    valid = masked = w_int = g_loss = h_loss = g_tgt = h_tgt = 0
    grad_ints = [0] * PARAM_DIM
    max_res = 0.0
    vats: set[str] = set()
    for b in bundles:
        if b.rule_version != rv:
            raise ValueError(f"Rule version mismatch during bundle merge: {b.rule_version} != {rv}")
        valid += b.valid_count
        masked += b.masked_count
        w_int += b.weight_sum_int
        g_loss += b.gloss_loss_num_int
        h_loss += b.hardness_loss_num_int
        g_tgt += b.gloss_target_sum_int
        h_tgt += b.hardness_target_sum_int
        max_res = max(max_res, b.max_sample_residual)
        vats.update(b.vat_ids)
        for i in range(PARAM_DIM):
            grad_ints[i] += b.grad_num_ints[i]
    tree_grad = tuple(pairwise_tree_fsum([b.tree_grad_num[i] for b in bundles]) for i in range(PARAM_DIM))
    mean_g = float(Decimal(g_loss) / Decimal(w_int)) if w_int > 0 else 0.0
    mean_h = float(Decimal(h_loss) / Decimal(w_int)) if w_int > 0 else 0.0
    return ShardGradientBundle(
        shard_id, vat_ids if vat_ids is not None else tuple(sorted(vats)), rv,
        valid, masked, w_int, g_loss, h_loss, tuple(grad_ints), tree_grad, g_tgt, h_tgt, mean_g, mean_h, max_res,
    )


def compute_grad_digest(gradients: Sequence[float]) -> str:
    formatted = [f"{float(v):.12f}" for v in gradients]
    return hashlib.sha256(json.dumps(formatted, separators=(",", ":")).encode("utf-8")).hexdigest()


def _zero_merged(rule_version: str, masked_count: int) -> MergedGradient:
    zeros = (0.0,) * PARAM_DIM
    return MergedGradient(
        rule_version, 0, masked_count, 0.0, zeros, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        compute_grad_digest(zeros), 0, (0,) * PARAM_DIM, 0, 0,
    )


def finalize_merged_gradient(
    bundles: Sequence[ShardGradientBundle], shard_factors: Optional[Dict[int, float]] = None,
) -> MergedGradient:
    """Finalize cross-shard bundles into normalized gradients with optional downweighting."""
    if not bundles:
        return _zero_merged("unknown", 0)
    rv = bundles[0].rule_version
    valid = masked = w_scaled = g_loss = h_loss = g_tgt = h_tgt = 0
    grad_scaled = [0] * PARAM_DIM
    tree_nums: List[List[float]] = [[] for _ in range(PARAM_DIM)]

    for b in bundles:
        if b.rule_version != rv:
            raise ValueError(f"Mismatched rule_version in finalize_merged_gradient: {b.rule_version} != {rv}")
        factor = max(0.0, min(1.0, 1.0 if shard_factors is None else float(shard_factors.get(b.shard_id, 1.0))))
        f_int = int(round(factor * DOWNWEIGHT_SCALE))
        if f_int == 0:
            masked += b.valid_count + b.masked_count
            continue
        valid += b.valid_count
        masked += b.masked_count
        w_scaled += b.weight_sum_int * f_int
        g_loss += b.gloss_loss_num_int * f_int
        h_loss += b.hardness_loss_num_int * f_int
        g_tgt += b.gloss_target_sum_int * f_int
        h_tgt += b.hardness_target_sum_int * f_int
        for i in range(PARAM_DIM):
            grad_scaled[i] += b.grad_num_ints[i] * f_int
            tree_nums[i].append(b.tree_grad_num[i] * factor)

    if w_scaled <= 0:
        return _zero_merged(rv, masked)
    w_dec = Decimal(w_scaled)
    eff_w = float(w_dec / Decimal(ACCUM_SCALE * DOWNWEIGHT_SCALE))
    grads = tuple(float(Decimal(grad_scaled[i]) / w_dec) for i in range(PARAM_DIM))
    tree_grads = [pairwise_tree_fsum(tree_nums[i]) / eff_w for i in range(PARAM_DIM)]
    parity = max(abs(grads[i] - tree_grads[i]) for i in range(PARAM_DIM))
    return MergedGradient(
        rv, valid, masked, eff_w, grads, float(Decimal(g_loss) / w_dec), float(Decimal(h_loss) / w_dec),
        float(Decimal(g_tgt) / w_dec), float(Decimal(h_tgt) / w_dec), math.sqrt(math.fsum(g * g for g in grads)),
        parity, compute_grad_digest(grads), w_scaled // DOWNWEIGHT_SCALE,
        tuple(v // DOWNWEIGHT_SCALE for v in grad_scaled), g_loss // DOWNWEIGHT_SCALE, h_loss // DOWNWEIGHT_SCALE,
    )


def reduce_normalized_batch_by_shard(batch: NormalizedVatBatch, weights: FilmModelWeights) -> List[ShardGradientBundle]:
    return [reduce_shard(shard, batch.rule_version, weights) for shard in batch.shards]
