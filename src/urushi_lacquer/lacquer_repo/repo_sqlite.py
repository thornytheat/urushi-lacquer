"""SQLite WAL storage engine for lacquer refining versions and checkpoints."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .contracts import (
    BatchLedgerEntry, FilmCheckpointRecord, IdempotencyConflictError, OptimisticLockError,
    QuarantineShardRecord, RefiningRuleVersion, RepoNotFoundError, RetractionEventRecord, ScalingAnchor,
)

SCHEMA_STMTS = (
    "CREATE TABLE IF NOT EXISTS refining_rule_versions (version_id TEXT PRIMARY KEY, version_seq INTEGER NOT NULL UNIQUE, status TEXT NOT NULL, lr_init REAL NOT NULL, lr_decay REAL NOT NULL, max_grad_norm REAL NOT NULL, min_std_floor REAL NOT NULL, z_clip REAL NOT NULL, wrinkle_sigma_limit REAL NOT NULL, l2_reg REAL NOT NULL, anchor_json TEXT NOT NULL, created_at TEXT NOT NULL);",
    "CREATE TABLE IF NOT EXISTS vat_batch_ledger (batch_id TEXT PRIMARY KEY, sap_lot TEXT NOT NULL, rule_version TEXT NOT NULL, sample_count INTEGER NOT NULL, valid_count INTEGER NOT NULL, payload_digest TEXT NOT NULL, grad_digest TEXT NOT NULL, status TEXT NOT NULL, committed_at TEXT NOT NULL, FOREIGN KEY(rule_version) REFERENCES refining_rule_versions(version_id));",
    "CREATE TABLE IF NOT EXISTS film_checkpoints (checkpoint_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, cure_round INTEGER NOT NULL, revision INTEGER NOT NULL, weights_json TEXT NOT NULL, metrics_json TEXT NOT NULL, checksum TEXT NOT NULL, updated_at TEXT NOT NULL, FOREIGN KEY(rule_version) REFERENCES refining_rule_versions(version_id));",
    "CREATE TABLE IF NOT EXISTS quarantined_shards (quarantine_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, vat_id TEXT NOT NULL, rule_version TEXT NOT NULL, reason TEXT NOT NULL, anomaly_score REAL NOT NULL, downweight_factor REAL NOT NULL, created_at TEXT NOT NULL);",
    "CREATE TABLE IF NOT EXISTS retraction_events (retraction_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, rule_version TEXT NOT NULL, reason TEXT NOT NULL, retracted_keys_json TEXT NOT NULL, delta_digest TEXT NOT NULL, created_at TEXT NOT NULL);",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SqliteLacquerStore:
    """Low-level SQLite WAL store for lacquer batches, rules, and checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        for stmt in SCHEMA_STMTS:
            self._conn.execute(stmt)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _row_to_rule(self, r: sqlite3.Row) -> RefiningRuleVersion:
        return RefiningRuleVersion(
            str(r["version_id"]), int(r["version_seq"]), str(r["status"]),
            float(r["lr_init"]), float(r["lr_decay"]), float(r["max_grad_norm"]),
            float(r["min_std_floor"]), float(r["z_clip"]), float(r["wrinkle_sigma_limit"]),
            float(r["l2_reg"]), ScalingAnchor.from_dict(json.loads(str(r["anchor_json"]))), str(r["created_at"]),
        )

    def insert_rule_version(self, rule: RefiningRuleVersion, activate: bool = True) -> RefiningRuleVersion:
        ts = rule.created_at or _utc_now()
        vals = (
            rule.version_id, rule.version_seq, "ACTIVE" if activate else rule.status,
            rule.lr_init, rule.lr_decay, rule.max_grad_norm, rule.min_std_floor,
            rule.z_clip, rule.wrinkle_sigma_limit, rule.l2_reg,
            json.dumps(rule.anchor_stats.to_dict(), sort_keys=True), ts,
        )
        with self._conn:
            if activate:
                self._conn.execute("UPDATE refining_rule_versions SET status = 'SUPERSEDED' WHERE status = 'ACTIVE'")
            self._conn.execute("INSERT INTO refining_rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", vals)
        return self.fetch_rule_version(rule.version_id)

    def fetch_rule_version(self, version_id: str) -> RefiningRuleVersion:
        row = self._conn.execute("SELECT * FROM refining_rule_versions WHERE version_id = ?", (version_id,)).fetchone()
        if row is None:
            raise RepoNotFoundError(f"Unknown refining rule version: {version_id}")
        return self._row_to_rule(row)

    def fetch_active_rule_version(self) -> Optional[RefiningRuleVersion]:
        row = self._conn.execute("SELECT * FROM refining_rule_versions WHERE status = 'ACTIVE' ORDER BY version_seq DESC LIMIT 1").fetchone()
        return None if row is None else self._row_to_rule(row)

    def list_rule_versions(self) -> List[RefiningRuleVersion]:
        return [self._row_to_rule(r) for r in self._conn.execute("SELECT * FROM refining_rule_versions ORDER BY version_seq ASC").fetchall()]

    def rollback_to_version(self, target_version_id: str) -> RefiningRuleVersion:
        target = self.fetch_rule_version(target_version_id)
        with self._conn:
            self._conn.execute("UPDATE refining_rule_versions SET status = 'ROLLED_BACK' WHERE version_seq > ?", (target.version_seq,))
            self._conn.execute("UPDATE refining_rule_versions SET status = 'SUPERSEDED' WHERE version_seq < ?", (target.version_seq,))
            self._conn.execute("UPDATE refining_rule_versions SET status = 'ACTIVE' WHERE version_id = ?", (target_version_id,))
        return self.fetch_rule_version(target_version_id)

    def upsert_batch_idempotent(
        self, batch_id: str, sap_lot: str, rule_version: str, sample_count: int,
        valid_count: int, payload_digest: str, grad_digest: str, status: str = "COMMITTED",
    ) -> BatchLedgerEntry:
        row = self._conn.execute("SELECT * FROM vat_batch_ledger WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is not None:
            if str(row["payload_digest"]) != payload_digest:
                raise IdempotencyConflictError(f"Batch {batch_id} already exists with a different payload digest")
            return BatchLedgerEntry(str(row["batch_id"]), str(row["sap_lot"]), str(row["rule_version"]), int(row["sample_count"]), int(row["valid_count"]), str(row["payload_digest"]), str(row["grad_digest"]), str(row["status"]), str(row["committed_at"]), True)
        ts = _utc_now()
        with self._conn:
            self._conn.execute("INSERT INTO vat_batch_ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (batch_id, sap_lot, rule_version, sample_count, valid_count, payload_digest, grad_digest, status, ts))
        return BatchLedgerEntry(batch_id, sap_lot, rule_version, sample_count, valid_count, payload_digest, grad_digest, status, ts, False)

    def save_checkpoint_optimistic(
        self, checkpoint_id: str, rule_version: str, cure_round: int, expected_revision: int,
        weights_vector: Sequence[float], metrics: Dict[str, float], checksum: str,
    ) -> FilmCheckpointRecord:
        ts = _utc_now()
        w_json, m_json = json.dumps([float(v) for v in weights_vector]), json.dumps(metrics, sort_keys=True)
        with self._conn:
            row = self._conn.execute("SELECT revision FROM film_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
            if row is None:
                if expected_revision != 0:
                    raise OptimisticLockError(f"Checkpoint {checkpoint_id} missing; expected rev 0, got {expected_revision}")
                self._conn.execute("INSERT INTO film_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (checkpoint_id, rule_version, cure_round, 1, w_json, m_json, checksum, ts))
            else:
                cur = self._conn.execute("UPDATE film_checkpoints SET rule_version=?, cure_round=?, revision=?, weights_json=?, metrics_json=?, checksum=?, updated_at=? WHERE checkpoint_id=? AND revision=?", (rule_version, cure_round, expected_revision + 1, w_json, m_json, checksum, ts, checkpoint_id, expected_revision))
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Checkpoint {checkpoint_id} conflict: expected {expected_revision}, actual {int(row['revision'])}")
        return self.fetch_checkpoint(checkpoint_id)

    def fetch_checkpoint(self, checkpoint_id: str) -> FilmCheckpointRecord:
        r = self._conn.execute("SELECT * FROM film_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
        if r is None:
            raise RepoNotFoundError(f"Checkpoint not found: {checkpoint_id}")
        return FilmCheckpointRecord(str(r["checkpoint_id"]), str(r["rule_version"]), int(r["cure_round"]), int(r["revision"]), tuple(float(x) for x in json.loads(str(r["weights_json"]))), {k: float(v) for k, v in json.loads(str(r["metrics_json"])).items()}, str(r["checksum"]), str(r["updated_at"]))

    def list_checkpoints(self, rule_version: Optional[str] = None) -> List[FilmCheckpointRecord]:
        sql = "SELECT checkpoint_id FROM film_checkpoints WHERE rule_version = ? ORDER BY updated_at DESC, checkpoint_id ASC" if rule_version else "SELECT checkpoint_id FROM film_checkpoints ORDER BY updated_at DESC, checkpoint_id ASC"
        rows = self._conn.execute(sql, (rule_version,) if rule_version else ()).fetchall()
        return [self.fetch_checkpoint(str(r["checkpoint_id"])) for r in rows]

    def insert_quarantine(self, quarantine_id: str, batch_id: str, vat_id: str, rule_version: str, reason: str, anomaly_score: float, downweight_factor: float) -> QuarantineShardRecord:
        ts = _utc_now()
        with self._conn:
            self._conn.execute("INSERT OR REPLACE INTO quarantined_shards VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (quarantine_id, batch_id, vat_id, rule_version, reason, anomaly_score, downweight_factor, ts))
        return QuarantineShardRecord(quarantine_id, batch_id, vat_id, rule_version, reason, anomaly_score, downweight_factor, ts)

    def list_quarantined(self, rule_version: Optional[str] = None) -> List[QuarantineShardRecord]:
        sql = "SELECT * FROM quarantined_shards WHERE rule_version = ? ORDER BY created_at DESC" if rule_version else "SELECT * FROM quarantined_shards ORDER BY created_at DESC"
        rows = self._conn.execute(sql, (rule_version,) if rule_version else ()).fetchall()
        return [QuarantineShardRecord(str(r["quarantine_id"]), str(r["batch_id"]), str(r["vat_id"]), str(r["rule_version"]), str(r["reason"]), float(r["anomaly_score"]), float(r["downweight_factor"]), str(r["created_at"])) for r in rows]

    def insert_retraction(self, retraction_id: str, batch_id: str, rule_version: str, reason: str, retracted_keys: Tuple[str, ...], delta_digest: str) -> RetractionEventRecord:
        ts = _utc_now()
        with self._conn:
            self._conn.execute("UPDATE vat_batch_ledger SET status = 'RETRACTED' WHERE batch_id = ?", (batch_id,))
            self._conn.execute("INSERT INTO retraction_events VALUES (?, ?, ?, ?, ?, ?, ?)", (retraction_id, batch_id, rule_version, reason, json.dumps(list(retracted_keys)), delta_digest, ts))
        return RetractionEventRecord(retraction_id, batch_id, rule_version, reason, retracted_keys, delta_digest, ts)

    def list_retractions(self) -> List[RetractionEventRecord]:
        rows = self._conn.execute("SELECT * FROM retraction_events ORDER BY created_at DESC").fetchall()
        return [RetractionEventRecord(str(r["retraction_id"]), str(r["batch_id"]), str(r["rule_version"]), str(r["reason"]), tuple(json.loads(str(r["retracted_keys_json"]))), str(r["delta_digest"]), str(r["created_at"])) for r in rows]
