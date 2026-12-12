"""Exact fixed-point microbatch accumulator, global L2 clipping, and cure LR decay."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Tuple

from ..lacquer_repo.contracts import RefiningRuleVersion, VersionMismatchError
from ..sunning_merge.contracts import FilmModelWeights, MergedGradient, ShardGradientBundle
from .contracts import AccumulatorSnapshot, CureStepResult

PARAM_DIM = 10
BIAS_INDICES = {4, 9}
MIN_LR_FLOOR = 1e-5
getcontext().prec = 40


def compute_cure_round_lr(rule: RefiningRuleVersion, cure_round: int) -> float:
    """Compute deterministic exponential cure-round learning rate with floor."""
    if cure_round < 0:
        raise ValueError("cure_round cannot be negative")
    return max(MIN_LR_FLOOR, rule.lr_init * (rule.lr_decay ** cure_round))


def clip_gradient_global_l2(
    gradients: Tuple[float, ...], max_grad_norm: float,
) -> Tuple[Tuple[float, ...], float, float, bool]:
    """Apply global L2 norm clipping to a finalized 10-D lacquer gradient vector."""
    raw_norm = math.sqrt(math.fsum(g * g for g in gradients))
    if max_grad_norm <= 0.0 or raw_norm <= max_grad_norm or raw_norm == 0.0:
        return gradients, raw_norm, raw_norm, False
    scale = max_grad_norm / raw_norm
    clipped = tuple(g * scale for g in gradients)
    return clipped, raw_norm, math.sqrt(math.fsum(g * g for g in clipped)), True


def apply_l2_regularization(
    gradients: Tuple[float, ...], weights: FilmModelWeights, l2_reg: float,
) -> Tuple[float, ...]:
    """Add L2 penalty on non-bias lacquer feature weights."""
    if l2_reg <= 0.0:
        return gradients
    w_vec = weights.as_vector()
    return tuple(gradients[i] if i in BIAS_INDICES else gradients[i] + l2_reg * w_vec[i] for i in range(PARAM_DIM))


class ExactMicrobatchAccumulator:
    """O(1)-memory exact integer gradient accumulator bound to one rule version."""

    def __init__(self, rule_version: str) -> None:
        self._rule_version = rule_version
        self._buffered_count = self._valid_count = self._weight_sum_int = 0
        self._gloss_loss_int = self._hard_loss_int = 0
        self._grad_ints = [0] * PARAM_DIM

    @property
    def rule_version(self) -> str:
        return self._rule_version

    def snapshot(self) -> AccumulatorSnapshot:
        return AccumulatorSnapshot(
            self._rule_version, self._buffered_count, self._valid_count,
            self._weight_sum_int, self._buffered_count == 0,
        )

    def reset(self, new_rule_version: str) -> int:
        dropped = self._buffered_count
        self._rule_version = new_rule_version
        self._buffered_count = self._valid_count = self._weight_sum_int = 0
        self._gloss_loss_int = self._hard_loss_int = 0
        self._grad_ints = [0] * PARAM_DIM
        return dropped

    def _validate_version(self, incoming_version: str, active_rule_version: str) -> None:
        if incoming_version != active_rule_version:
            raise VersionMismatchError(f"Rejected stale version {incoming_version}; active rule is {active_rule_version}")
        if self._rule_version != active_rule_version:
            if self._buffered_count > 0:
                raise VersionMismatchError(
                    f"Dirty accumulator bound to {self._rule_version} cannot accept active rule {active_rule_version}"
                )
            self._rule_version = active_rule_version

    def add_bundle(self, bundle: ShardGradientBundle, active_rule_version: str) -> None:
        self._validate_version(bundle.rule_version, active_rule_version)
        self._buffered_count += 1
        self._valid_count += bundle.valid_count
        self._weight_sum_int += bundle.weight_sum_int
        self._gloss_loss_int += bundle.gloss_loss_num_int
        self._hard_loss_int += bundle.hardness_loss_num_int
        for i in range(PARAM_DIM):
            self._grad_ints[i] += bundle.grad_num_ints[i]

    def add_merged_gradient(self, merged: MergedGradient, active_rule_version: str) -> None:
        self._validate_version(merged.rule_version, active_rule_version)
        self._buffered_count += 1
        self._valid_count += merged.valid_count
        self._weight_sum_int += merged.weight_sum_int
        self._gloss_loss_int += merged.gloss_loss_num_int
        self._hard_loss_int += merged.hardness_loss_num_int
        for i in range(PARAM_DIM):
            self._grad_ints[i] += merged.grad_num_ints[i]

    def finalize_step(self, weights: FilmModelWeights, rule: RefiningRuleVersion, cure_round: int) -> CureStepResult:
        if self._rule_version != rule.version_id:
            raise VersionMismatchError(f"Accumulator version {self._rule_version} mismatches rule {rule.version_id}")
        before_ck = weights.checksum()
        lr = compute_cure_round_lr(rule, cure_round)
        consumed_mb, consumed_v = self._buffered_count, self._valid_count
        if self._weight_sum_int <= 0:
            self.reset(rule.version_id)
            return CureStepResult(rule.version_id, cure_round, lr, consumed_mb, 0, 0.0, 0.0, False, 0.0, 0.0, 0.0, before_ck, before_ck, weights)

        w_dec = Decimal(self._weight_sum_int)
        mean_grads = tuple(float(Decimal(self._grad_ints[i]) / w_dec) for i in range(PARAM_DIM))
        loss_g = float(Decimal(self._gloss_loss_int) / w_dec)
        loss_h = float(Decimal(self._hard_loss_int) / w_dec)
        reg_grads = apply_l2_regularization(mean_grads, weights, rule.l2_reg)
        clipped, raw_norm, clip_norm, was_clipped = clip_gradient_global_l2(reg_grads, rule.max_grad_norm)
        old_vec = weights.as_vector()
        new_vec = tuple(old_vec[i] - lr * clipped[i] for i in range(PARAM_DIM))
        delta_l2 = math.sqrt(math.fsum((new_vec[i] - old_vec[i]) ** 2 for i in range(PARAM_DIM)))
        updated = FilmModelWeights.from_vector(new_vec)
        self.reset(rule.version_id)
        return CureStepResult(
            rule.version_id, cure_round + 1, lr, consumed_mb, consumed_v, raw_norm, clip_norm,
            was_clipped, loss_g, loss_h, delta_l2, before_ck, updated.checksum(), updated,
        )
