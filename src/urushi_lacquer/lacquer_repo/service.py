"""Public service facade for SQLite WAL rule versions, batches, and checkpoints."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Sequence, Tuple

from .contracts import (
    BatchLedgerEntry,
    FilmCheckpointRecord,
    QuarantineShardRecord,
    RefiningRuleVersion,
    RetractionEventRecord,
    ScalingAnchor,
)
from .repo_sqlite import SqliteLacquerStore


class LacquerRepoService:
    """High-level repository service managing lacquer rules, ledger, and checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._store = SqliteLacquerStore(db_path=db_path)
        if self._store.fetch_active_rule_version() is None:
            self._store.insert_rule_version(RefiningRuleVersion(version_id="rule-v1", version_seq=1), activate=True)

    def close(self) -> None:
        self._store.close()

    def get_active_rule(self) -> RefiningRuleVersion:
        active = self._store.fetch_active_rule_version()
        if active is None:
            active = self._store.insert_rule_version(RefiningRuleVersion(version_id="rule-v1", version_seq=1), activate=True)
        return active

    def get_rule(self, version_id: str) -> RefiningRuleVersion:
        return self._store.fetch_rule_version(version_id)

    def list_rules(self) -> List[RefiningRuleVersion]:
        return self._store.list_rule_versions()

    def register_rule_version(
        self, version_id: str, lr_init: float = 0.08, lr_decay: float = 0.94,
        max_grad_norm: float = 12.0, min_std_floor: float = 1e-6, z_clip: float = 6.0,
        wrinkle_sigma_limit: float = 4.5, l2_reg: float = 1e-3,
        anchor_stats: Optional[ScalingAnchor] = None, activate: bool = True,
    ) -> RefiningRuleVersion:
        next_seq = max((r.version_seq for r in self._store.list_rule_versions()), default=0) + 1
        rule = RefiningRuleVersion(
            version_id=version_id, version_seq=next_seq, status="ACTIVE" if activate else "SUPERSEDED",
            lr_init=lr_init, lr_decay=lr_decay, max_grad_norm=max_grad_norm, min_std_floor=min_std_floor,
            z_clip=z_clip, wrinkle_sigma_limit=wrinkle_sigma_limit, l2_reg=l2_reg,
            anchor_stats=anchor_stats or ScalingAnchor(),
        )
        return self._store.insert_rule_version(rule, activate=activate)

    def rollback_rule_version(self, target_version_id: str) -> RefiningRuleVersion:
        return self._store.rollback_to_version(target_version_id)

    def commit_batch_ledger(
        self, batch_id: str, sap_lot: str, rule_version: str, sample_count: int,
        valid_count: int, payload_digest: str, grad_digest: str, status: str = "COMMITTED",
    ) -> BatchLedgerEntry:
        return self._store.upsert_batch_idempotent(
            batch_id, sap_lot, rule_version, sample_count, valid_count, payload_digest, grad_digest, status
        )

    def save_checkpoint(
        self, checkpoint_id: str, rule_version: str, cure_round: int, expected_revision: int,
        weights_vector: Sequence[float], metrics: Dict[str, float],
    ) -> FilmCheckpointRecord:
        return self._store.save_checkpoint_optimistic(
            checkpoint_id, rule_version, cure_round, expected_revision,
            weights_vector, metrics, self.compute_weights_checksum(weights_vector),
        )

    def get_checkpoint(self, checkpoint_id: str) -> FilmCheckpointRecord:
        return self._store.fetch_checkpoint(checkpoint_id)

    def list_checkpoints(self, rule_version: Optional[str] = None) -> List[FilmCheckpointRecord]:
        return self._store.list_checkpoints(rule_version=rule_version)

    def record_quarantine(
        self, batch_id: str, vat_id: str, rule_version: str, reason: str,
        anomaly_score: float, downweight_factor: float,
    ) -> QuarantineShardRecord:
        qid = "quar-" + hashlib.sha256(f"{batch_id}:{vat_id}:{rule_version}".encode("utf-8")).hexdigest()[:12]
        return self._store.insert_quarantine(qid, batch_id, vat_id, rule_version, reason, anomaly_score, downweight_factor)

    def list_quarantined(self, rule_version: Optional[str] = None) -> List[QuarantineShardRecord]:
        return self._store.list_quarantined(rule_version=rule_version)

    def record_retraction(
        self, batch_id: str, rule_version: str, reason: str,
        retracted_keys: Tuple[str, ...], delta_digest: str,
    ) -> RetractionEventRecord:
        sorted_keys = tuple(sorted(retracted_keys))
        rid = "retr-" + hashlib.sha256(f"{batch_id}:{json.dumps(sorted_keys)}".encode("utf-8")).hexdigest()[:12]
        return self._store.insert_retraction(rid, batch_id, rule_version, reason, sorted_keys, delta_digest)

    def list_retractions(self) -> List[RetractionEventRecord]:
        return self._store.list_retractions()

    @staticmethod
    def compute_weights_checksum(weights_vector: Sequence[float]) -> str:
        formatted = [f"{float(v):.12f}" for v in weights_vector]
        return hashlib.sha256(json.dumps(formatted, separators=(",", ":")).encode("utf-8")).hexdigest()
