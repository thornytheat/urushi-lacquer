"""Data contracts for lacquer gloss drift gating, wrinkle quarantine, and rollback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ShardWrinkleDecision:
    """Screening outcome for a single sunning vat shard."""

    shard_id: int
    vat_ids: Tuple[str, ...]
    anomaly_score: float
    action: str  # ACCEPT, DOWNWEIGHT, QUARANTINE
    downweight_factor: float
    reason: str


@dataclass(frozen=True)
class ShardScreeningReport:
    """Aggregate screening output across all shards in a batch."""

    batch_id: str
    rule_version: str
    decisions: Tuple[ShardWrinkleDecision, ...]
    shard_factors: Dict[int, float]
    quarantined_count: int
    downweighted_count: int
    accepted_count: int


@dataclass(frozen=True)
class BatchDriftVerdict:
    """Inter-batch gloss and hardness drift gate evaluation."""

    batch_id: str
    rule_version: str
    status: str  # PASS, WARN, REJECT
    gloss_loss: float
    hardness_loss: float
    grad_l2_norm: float
    drift_ratio: float
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "rule_version": self.rule_version,
            "status": self.status,
            "gloss_loss": self.gloss_loss,
            "hardness_loss": self.hardness_loss,
            "grad_l2_norm": self.grad_l2_norm,
            "drift_ratio": self.drift_ratio,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class LateRetractionReport:
    """Audit report for late curing laboratory sample retraction."""

    retraction_id: str
    batch_id: str
    rule_version: str
    retracted_keys: Tuple[str, ...]
    gradient_shift_l2: float
    delta_digest: str
    residual_clean: bool


@dataclass(frozen=True)
class RollbackIsolationReport:
    """Summary of atomic rule version rollback and dirty accumulator purge."""

    previous_version: str
    active_version: str
    purged_dirty_microbatches: int
    restored_checkpoint_id: str
    restored_cure_round: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "previous_version": self.previous_version,
            "active_version": self.active_version,
            "purged_dirty_microbatches": self.purged_dirty_microbatches,
            "restored_checkpoint_id": self.restored_checkpoint_id,
            "restored_cure_round": self.restored_cure_round,
        }
