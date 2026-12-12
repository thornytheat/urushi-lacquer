"""Data contracts for reconciliation digests, 5-mode parity replay, and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ModeExecutionDigest:
    """Single scheduling topology execution fingerprint."""

    mode_name: str
    batch_size: int
    num_shards: int
    padded: bool
    shuffled: bool
    valid_count: int
    masked_count: int
    grad_digest: str
    weights_checksum: str
    loss_gloss: float
    loss_hardness: float
    tree_parity_delta: float
    final_weights: Tuple[float, ...]
    final_gradients: Tuple[float, ...]


@dataclass(frozen=True)
class FiveModeParityReport:
    """Comparison across single, microbatch, full-batch, shuffled, and padded-shard modes."""

    rule_version: str
    sample_count: int
    modes: Tuple[ModeExecutionDigest, ...]
    max_grad_diff: float
    max_weight_diff: float
    all_digests_match: bool
    passed: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "rule_version": self.rule_version, "sample_count": self.sample_count,
            "max_grad_diff": self.max_grad_diff, "max_weight_diff": self.max_weight_diff,
            "all_digests_match": self.all_digests_match, "passed": self.passed,
            "modes": [
                {
                    "mode_name": m.mode_name, "batch_size": m.batch_size, "num_shards": m.num_shards,
                    "padded": m.padded, "shuffled": m.shuffled, "valid_count": m.valid_count,
                    "masked_count": m.masked_count, "grad_digest": m.grad_digest,
                    "weights_checksum": m.weights_checksum, "tree_parity_delta": m.tree_parity_delta,
                }
                for m in self.modes
            ],
        }


@dataclass(frozen=True)
class VersionIsolationReplayReport:
    """Verification report for dirty-accumulator rejection across rule version swaps."""

    stale_rejected: bool
    rollback_purged_count: int
    active_version_after: str
    passed: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BatchReconciliationReport:
    """Pre/post-batch accounting, quarantine, drift, and checksum reconciliation."""

    batch_id: str
    sap_lot: str
    rule_version: str
    idempotent_hit: bool
    total_input: int
    valid_count: int
    padding_masked: int
    sentinel_masked: int
    retracted_count: int
    quarantined_shards: int
    downweighted_shards: int
    drift_status: str
    drift_ratio: float
    pre_loss_gloss: float
    post_loss_gloss: float
    pre_loss_hardness: float
    post_loss_hardness: float
    cure_round: int
    weight_delta_l2: float
    weights_checksum: str
    reconcile_digest: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ScalingBenchmarkReport:
    """Throughput, P95 microbatch latency, and tracemalloc peak memory metrics."""

    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_latency_ms: float
    peak_kb: float
    double_scale_ratio: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "items": self.items, "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3), "items_per_sec": round(self.items_per_sec, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 4), "peak_kb": round(self.peak_kb, 2),
            "double_scale_ratio": round(self.double_scale_ratio, 3),
        }
