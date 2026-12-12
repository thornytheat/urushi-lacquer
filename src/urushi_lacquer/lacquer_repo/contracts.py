"""Data contracts and domain exceptions for lacquer ledger persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple


class RepoError(Exception):
    """Base error for lacquer repository operations."""


class IdempotencyConflictError(RepoError):
    """Raised when a duplicate batch_id carries a conflicting payload digest."""


class OptimisticLockError(RepoError):
    """Raised when a checkpoint update supplies a stale revision number."""


class VersionMismatchError(RepoError):
    """Raised when incoming batch/gradient version conflicts with active version."""


class RepoNotFoundError(RepoError):
    """Raised when a requested rule version or checkpoint does not exist."""


@dataclass(frozen=True)
class ScalingAnchor:
    """Reference normalization center and scale for the four lacquer features."""

    means: Tuple[float, float, float, float] = (70.0, 28.0, 32.0, 78.0)
    stds: Tuple[float, float, float, float] = (5.0, 6.0, 4.0, 4.0)

    def to_dict(self) -> Dict[str, List[float]]:
        return {"means": list(self.means), "stds": list(self.stds)}

    @classmethod
    def from_dict(cls, raw: Dict[str, List[float]]) -> "ScalingAnchor":
        means = tuple(float(v) for v in raw["means"])
        stds = tuple(float(v) for v in raw["stds"])
        if len(means) != 4 or len(stds) != 4:
            raise ValueError("ScalingAnchor requires 4 feature means and stds")
        return cls(means=means, stds=stds)  # type: ignore[arg-type]


@dataclass(frozen=True)
class RefiningRuleVersion:
    """Versioned refining hyperparameters governing scaling, clipping, and gating."""

    version_id: str
    version_seq: int
    status: str = "ACTIVE"
    lr_init: float = 0.08
    lr_decay: float = 0.94
    max_grad_norm: float = 12.0
    min_std_floor: float = 1e-6
    z_clip: float = 6.0
    wrinkle_sigma_limit: float = 4.5
    l2_reg: float = 1e-3
    anchor_stats: ScalingAnchor = field(default_factory=ScalingAnchor)
    created_at: str = ""

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["anchor_stats"] = self.anchor_stats.to_dict()
        return data


@dataclass(frozen=True)
class BatchLedgerEntry:
    """Idempotent ledger entry for one committed or retracted sunning batch."""

    batch_id: str
    sap_lot: str
    rule_version: str
    sample_count: int
    valid_count: int
    payload_digest: str
    grad_digest: str
    status: str
    committed_at: str
    idempotent_hit: bool = False


@dataclass(frozen=True)
class FilmCheckpointRecord:
    """Persisted film model checkpoint with optimistic concurrency revision."""

    checkpoint_id: str
    rule_version: str
    cure_round: int
    revision: int
    weights_vector: Tuple[float, ...]
    metrics: Dict[str, float]
    checksum: str
    updated_at: str

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["weights_vector"] = list(self.weights_vector)
        return data


@dataclass(frozen=True)
class QuarantineShardRecord:
    """Audit record for an abnormal wrinkled or outlier vat shard."""

    quarantine_id: str
    batch_id: str
    vat_id: str
    rule_version: str
    reason: str
    anomaly_score: float
    downweight_factor: float
    created_at: str


@dataclass(frozen=True)
class RetractionEventRecord:
    """Audit record for a late curing laboratory retraction."""

    retraction_id: str
    batch_id: str
    rule_version: str
    reason: str
    retracted_keys: Tuple[str, ...]
    delta_digest: str
    created_at: str
