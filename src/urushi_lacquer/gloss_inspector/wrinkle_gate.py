"""Wrinkled vat outlier scoring, drift gating, and retraction delta kernel."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from typing import Dict, List, Optional, Sequence, Tuple

from ..lacquer_repo.contracts import RefiningRuleVersion
from ..sunning_merge.contracts import MergedGradient, ShardGradientBundle
from .contracts import BatchDriftVerdict, ShardScreeningReport, ShardWrinkleDecision


def compute_shard_anomaly_scores(bundles: Sequence[ShardGradientBundle]) -> Dict[int, float]:
    """Compute robust per-shard anomaly scores using loss median/MAD and residual peaks."""
    valid = [b for b in bundles if b.valid_count > 0]
    if not valid:
        return {b.shard_id: 0.0 for b in bundles}
    losses = [math.sqrt(max(0.0, b.mean_loss_gloss)) / 5.0 + math.sqrt(max(0.0, b.mean_loss_hardness)) for b in valid]
    med = statistics.median(losses)
    mad = statistics.median([abs(v - med) for v in losses]) if len(losses) > 1 else 0.0
    scale = max(0.75, 1.4826 * mad)
    scores: Dict[int, float] = {}
    for b in bundles:
        if b.valid_count == 0:
            scores[b.shard_id] = 0.0
            continue
        metric = math.sqrt(max(0.0, b.mean_loss_gloss)) / 5.0 + math.sqrt(max(0.0, b.mean_loss_hardness))
        robust_z = abs(metric - med) / scale if len(valid) >= 2 else 0.0
        scores[b.shard_id] = max(robust_z, b.max_sample_residual / 2.2)
    return scores


def evaluate_wrinkle_quarantine(
    batch_id: str, bundles: Sequence[ShardGradientBundle], rule: RefiningRuleVersion,
) -> ShardScreeningReport:
    """Screen vat shards for scorched/wrinkled lacquer anomalies and assign weights."""
    scores = compute_shard_anomaly_scores(bundles)
    limit = rule.wrinkle_sigma_limit
    hard_limit = limit * 1.45
    decisions: List[ShardWrinkleDecision] = []
    factors: Dict[int, float] = {}
    quarantined = downweighted = accepted = 0

    for b in bundles:
        score = scores.get(b.shard_id, 0.0)
        if b.valid_count == 0:
            action, factor, reason = "ACCEPT", 1.0, "empty_shard"
            accepted += 1
        elif score >= hard_limit:
            action, factor, reason = "QUARANTINE", 0.0, f"severe_wrinkle_outlier(score={score:.2f}>={hard_limit:.2f})"
            quarantined += 1
        elif score >= limit:
            factor = max(0.10, round(0.5 * (1.0 - (score - limit) / max(1e-6, hard_limit - limit)), 4))
            action, reason = "DOWNWEIGHT", f"moderate_wrinkle_shift(score={score:.2f}>={limit:.2f})"
            downweighted += 1
        else:
            action, factor, reason = "ACCEPT", 1.0, "within_film_spec"
            accepted += 1
        factors[b.shard_id] = factor
        decisions.append(ShardWrinkleDecision(b.shard_id, b.vat_ids, round(score, 6), action, factor, reason))

    return ShardScreeningReport(batch_id, rule.version_id, tuple(decisions), factors, quarantined, downweighted, accepted)


def judge_batch_drift(
    batch_id: str, merged: MergedGradient, rule: RefiningRuleVersion,
    baseline_metrics: Optional[Dict[str, float]] = None,
) -> BatchDriftVerdict:
    """Evaluate batch-level gloss/hardness loss and gradient drift against baseline."""
    if merged.valid_count == 0:
        return BatchDriftVerdict(batch_id, rule.version_id, "WARN", 0.0, 0.0, 0.0, 0.0, "no_valid_samples_after_masking")
    base_g = max(1.0, float((baseline_metrics or {}).get("loss_gloss", 8.0)))
    base_h = max(0.25, float((baseline_metrics or {}).get("loss_hardness", 0.8)))
    drift = max(merged.loss_gloss / base_g, merged.loss_hardness / base_h, merged.grad_l2_norm / max(1.0, rule.max_grad_norm))
    if drift >= rule.wrinkle_sigma_limit * 2.0:
        status, reason = "REJECT", f"batch_drift_exceeds_reject_gate(ratio={drift:.2f})"
    elif drift >= rule.wrinkle_sigma_limit * 0.85:
        status, reason = "WARN", f"batch_drift_above_warn_gate(ratio={drift:.2f})"
    else:
        status, reason = "PASS", "batch_within_drift_envelope"
    return BatchDriftVerdict(batch_id, rule.version_id, status, merged.loss_gloss, merged.loss_hardness, merged.grad_l2_norm, round(drift, 6), reason)


def compute_retraction_gradient_delta(
    original_merged: MergedGradient, recomputed_merged: MergedGradient,
) -> Tuple[float, str]:
    """Compute exact L2 shift and SHA-256 digest of gradient change after retraction."""
    diffs = [recomputed_merged.gradients[i] - original_merged.gradients[i] for i in range(len(original_merged.gradients))]
    shift_l2 = math.sqrt(math.fsum(d * d for d in diffs))
    digest = hashlib.sha256(json.dumps([f"{d:.12f}" for d in diffs], separators=(",", ":")).encode("utf-8")).hexdigest()
    return shift_l2, digest
