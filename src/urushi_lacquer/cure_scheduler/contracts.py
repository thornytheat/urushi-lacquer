"""Data contracts for lacquer curing microbatch accumulation and step scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from ..sunning_merge.contracts import FilmModelWeights


@dataclass(frozen=True)
class AccumulatorSnapshot:
    """Observable state of the pending microbatch gradient accumulator."""

    rule_version: str
    buffered_microbatches: int
    accumulated_valid_count: int
    accumulated_weight_int: int
    is_empty: bool


@dataclass(frozen=True)
class CureScheduleState:
    """Current curing round, active rule version, and latest model weights."""

    rule_version: str
    cure_round: int
    current_lr: float
    weights: FilmModelWeights
    checkpoint_revision: int = 0


@dataclass(frozen=True)
class CureStepResult:
    """Audit output of one finalized microbatch-accumulated optimization step."""

    rule_version: str
    cure_round: int
    effective_lr: float
    microbatches_consumed: int
    valid_samples_consumed: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    loss_gloss: float
    loss_hardness: float
    weight_delta_l2: float
    weights_before_checksum: str
    weights_after_checksum: str
    updated_weights: FilmModelWeights

    def to_dict(self) -> Dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "cure_round": self.cure_round,
            "effective_lr": self.effective_lr,
            "microbatches_consumed": self.microbatches_consumed,
            "valid_samples_consumed": self.valid_samples_consumed,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "loss_gloss": self.loss_gloss,
            "loss_hardness": self.loss_hardness,
            "weight_delta_l2": self.weight_delta_l2,
            "weights_before_checksum": self.weights_before_checksum,
            "weights_after_checksum": self.weights_after_checksum,
            "updated_weights": self.updated_weights.to_dict(),
        }
