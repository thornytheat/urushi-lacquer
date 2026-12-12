"""Public service facade for gloss drift gating, quarantine, retraction, and rollback."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from ..cure_scheduler.service import CureSchedulerService
from ..lacquer_repo.service import LacquerRepoService
from ..sunning_merge.contracts import FilmModelWeights, MergedGradient, ShardGradientBundle
from .contracts import (
    BatchDriftVerdict,
    LateRetractionReport,
    RollbackIsolationReport,
    ShardScreeningReport,
)
from .wrinkle_gate import (
    compute_retraction_gradient_delta,
    evaluate_wrinkle_quarantine,
    judge_batch_drift,
)


class GlossInspectorService:
    """Guards film quality updates via wrinkle screening, drift checks, and rollback."""

    def __init__(self, repo: LacquerRepoService) -> None:
        self._repo = repo

    def screen_shards(
        self,
        batch_id: str,
        bundles: Sequence[ShardGradientBundle],
        persist_quarantine: bool = True,
    ) -> ShardScreeningReport:
        active_rule = self._repo.get_active_rule()
        report = evaluate_wrinkle_quarantine(
            batch_id=batch_id,
            bundles=bundles,
            rule=active_rule,
        )
        if persist_quarantine:
            for dec in report.decisions:
                if dec.action in {"QUARANTINE", "DOWNWEIGHT"}:
                    vat_label = dec.vat_ids[0] if dec.vat_ids else f"SHARD-{dec.shard_id}"
                    self._repo.record_quarantine(
                        batch_id=batch_id,
                        vat_id=vat_label,
                        rule_version=active_rule.version_id,
                        reason=dec.reason,
                        anomaly_score=dec.anomaly_score,
                        downweight_factor=dec.downweight_factor,
                    )
        return report

    def check_batch_drift(
        self,
        batch_id: str,
        merged: MergedGradient,
        baseline_metrics: Optional[Dict[str, float]] = None,
    ) -> BatchDriftVerdict:
        active_rule = self._repo.get_active_rule()
        return judge_batch_drift(
            batch_id=batch_id,
            merged=merged,
            rule=active_rule,
            baseline_metrics=baseline_metrics,
        )

    def audit_late_retraction(
        self,
        batch_id: str,
        retracted_keys: Tuple[str, ...],
        original_merged: MergedGradient,
        recomputed_merged: MergedGradient,
        reason: str = "late_cure_lab_retraction",
    ) -> LateRetractionReport:
        active_rule = self._repo.get_active_rule()
        shift_l2, delta_digest = compute_retraction_gradient_delta(
            original_merged=original_merged,
            recomputed_merged=recomputed_merged,
        )
        event = self._repo.record_retraction(
            batch_id=batch_id,
            rule_version=active_rule.version_id,
            reason=reason,
            retracted_keys=retracted_keys,
            delta_digest=delta_digest,
        )
        residual_clean = recomputed_merged.valid_count <= original_merged.valid_count
        return LateRetractionReport(
            retraction_id=event.retraction_id,
            batch_id=batch_id,
            rule_version=active_rule.version_id,
            retracted_keys=event.retracted_keys,
            gradient_shift_l2=shift_l2,
            delta_digest=delta_digest,
            residual_clean=residual_clean,
        )

    def execute_safe_rollback(
        self,
        target_version_id: str,
        scheduler: CureSchedulerService,
    ) -> RollbackIsolationReport:
        prev_version = self._repo.get_active_rule().version_id
        restored_rule = self._repo.rollback_rule_version(target_version_id)
        purged = scheduler.invalidate_for_version(restored_rule.version_id)

        matching_ckpts = self._repo.list_checkpoints(rule_version=restored_rule.version_id)
        if matching_ckpts:
            latest = matching_ckpts[0]
            scheduler.reset_weights(
                weights=FilmModelWeights.from_vector(latest.weights_vector),
                cure_round=latest.cure_round,
                rule=restored_rule,
            )
            ckpt_id = latest.checkpoint_id
            cure_round = latest.cure_round
        else:
            ckpt_id = ""
            cure_round = scheduler.get_state().cure_round

        return RollbackIsolationReport(
            previous_version=prev_version,
            active_version=restored_rule.version_id,
            purged_dirty_microbatches=purged,
            restored_checkpoint_id=ckpt_id,
            restored_cure_round=cure_round,
        )
