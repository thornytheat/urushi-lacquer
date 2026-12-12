"""Public service facade for microbatch gradient accumulation and curing step schedule."""

from __future__ import annotations

from typing import Optional, Sequence

from ..lacquer_repo.contracts import RefiningRuleVersion, VersionMismatchError
from ..lacquer_repo.service import LacquerRepoService
from ..sunning_merge.contracts import FilmModelWeights, MergedGradient, ShardGradientBundle
from .contracts import AccumulatorSnapshot, CureScheduleState, CureStepResult
from .film_accum import ExactMicrobatchAccumulator, compute_cure_round_lr


class CureSchedulerService:
    """Manages version-isolated microbatch gradient accumulation and parameter steps."""

    def __init__(
        self,
        repo: LacquerRepoService,
        initial_weights: Optional[FilmModelWeights] = None,
        checkpoint_id: str = "primary-film-model",
    ) -> None:
        self._repo = repo
        self._checkpoint_id = checkpoint_id
        active_rule = self._repo.get_active_rule()
        self._accumulator = ExactMicrobatchAccumulator(active_rule.version_id)
        self._weights = initial_weights or FilmModelWeights()
        self._cure_round = 0
        self._revision = 0

    def get_state(self) -> CureScheduleState:
        active_rule = self._repo.get_active_rule()
        return CureScheduleState(
            rule_version=active_rule.version_id,
            cure_round=self._cure_round,
            current_lr=compute_cure_round_lr(active_rule, self._cure_round),
            weights=self._weights,
            checkpoint_revision=self._revision,
        )

    def get_accumulator_snapshot(self) -> AccumulatorSnapshot:
        return self._accumulator.snapshot()

    def invalidate_for_version(self, target_version_id: str) -> int:
        """Purge dirty buffered microbatches when active rule version changes."""
        return self._accumulator.reset(target_version_id)

    def accumulate_bundle(self, bundle: ShardGradientBundle) -> AccumulatorSnapshot:
        active_rule = self._repo.get_active_rule()
        self._accumulator.add_bundle(bundle, active_rule.version_id)
        return self._accumulator.snapshot()

    def accumulate_merged(self, merged: MergedGradient) -> AccumulatorSnapshot:
        active_rule = self._repo.get_active_rule()
        self._accumulator.add_merged_gradient(merged, active_rule.version_id)
        return self._accumulator.snapshot()

    def step_accumulated(self, persist_checkpoint: bool = True) -> CureStepResult:
        active_rule = self._repo.get_active_rule()
        if self._accumulator.rule_version != active_rule.version_id:
            raise VersionMismatchError(
                f"Cannot step dirty accumulator ({self._accumulator.rule_version}) "
                f"under active rule ({active_rule.version_id})"
            )
        result = self._accumulator.finalize_step(
            weights=self._weights,
            rule=active_rule,
            cure_round=self._cure_round,
        )
        self._weights = result.updated_weights
        self._cure_round = result.cure_round
        if persist_checkpoint and result.valid_samples_consumed > 0:
            ckpt = self._repo.save_checkpoint(
                checkpoint_id=self._checkpoint_id,
                rule_version=active_rule.version_id,
                cure_round=self._cure_round,
                expected_revision=self._revision,
                weights_vector=self._weights.as_vector(),
                metrics={
                    "loss_gloss": result.loss_gloss,
                    "loss_hardness": result.loss_hardness,
                    "raw_grad_norm": result.raw_grad_norm,
                    "clipped_grad_norm": result.clipped_grad_norm,
                    "effective_lr": result.effective_lr,
                },
            )
            self._revision = ckpt.revision
        return result

    def apply_bundles_as_single_step(
        self,
        bundles: Sequence[ShardGradientBundle],
        persist_checkpoint: bool = False,
    ) -> CureStepResult:
        for bundle in bundles:
            self.accumulate_bundle(bundle)
        return self.step_accumulated(persist_checkpoint=persist_checkpoint)

    def reset_weights(
        self,
        weights: FilmModelWeights,
        cure_round: int = 0,
        rule: Optional[RefiningRuleVersion] = None,
    ) -> None:
        active_rule = rule or self._repo.get_active_rule()
        self._weights = weights
        self._cure_round = cure_round
        self._accumulator.reset(active_rule.version_id)
