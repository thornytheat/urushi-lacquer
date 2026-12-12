"""Unit tests for lacquer_repo: SQLite WAL mode, rule rollback, idempotency, and locks."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from urushi_lacquer.lacquer_repo import (
    IdempotencyConflictError,
    LacquerRepoService,
    OptimisticLockError,
    RepoNotFoundError,
)


class TestLacquerRepo(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = LacquerRepoService(":memory:")

    def tearDown(self) -> None:
        self.repo.close()

    def test_wal_mode_enabled_on_file_sqlite_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "lacquer_wal.db")
            repo = LacquerRepoService(db_file)
            repo.register_rule_version("rule-v2", lr_init=0.06, activate=True)
            repo.close()

            conn = sqlite3.connect(db_file)
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            conn.close()
            self.assertEqual(str(mode).lower(), "wal")

            reopened = LacquerRepoService(db_file)
            self.assertEqual(reopened.get_active_rule().version_id, "rule-v2")
            reopened.close()

    def test_default_rule_version_bootstrapped(self) -> None:
        active = self.repo.get_active_rule()
        self.assertEqual(active.version_id, "rule-v1")
        self.assertEqual(active.status, "ACTIVE")
        self.assertEqual(active.version_seq, 1)

    def test_rule_version_upgrade_and_atomic_rollback(self) -> None:
        self.repo.register_rule_version("rule-v2", lr_init=0.05, activate=True)
        self.repo.register_rule_version("rule-v3", lr_init=0.03, activate=True)
        self.assertEqual(self.repo.get_active_rule().version_id, "rule-v3")

        restored = self.repo.rollback_rule_version("rule-v1")
        self.assertEqual(restored.version_id, "rule-v1")
        self.assertEqual(restored.status, "ACTIVE")
        self.assertEqual(self.repo.get_rule("rule-v2").status, "ROLLED_BACK")
        self.assertEqual(self.repo.get_rule("rule-v3").status, "ROLLED_BACK")

        with self.assertRaises(RepoNotFoundError):
            self.repo.rollback_rule_version("rule-unknown")

    def test_batch_ledger_idempotent_replay_returns_existing(self) -> None:
        first = self.repo.commit_batch_ledger(
            batch_id="batch-001",
            sap_lot="LOT-A",
            rule_version="rule-v1",
            sample_count=16,
            valid_count=15,
            payload_digest="dig-aaa",
            grad_digest="grad-111",
        )
        second = self.repo.commit_batch_ledger(
            batch_id="batch-001",
            sap_lot="LOT-A",
            rule_version="rule-v1",
            sample_count=16,
            valid_count=15,
            payload_digest="dig-aaa",
            grad_digest="grad-111",
        )
        self.assertFalse(first.idempotent_hit)
        self.assertTrue(second.idempotent_hit)
        self.assertEqual(first.grad_digest, second.grad_digest)

    def test_batch_ledger_conflicting_digest_raises(self) -> None:
        self.repo.commit_batch_ledger(
            batch_id="batch-002",
            sap_lot="LOT-B",
            rule_version="rule-v1",
            sample_count=12,
            valid_count=12,
            payload_digest="dig-orig",
            grad_digest="grad-orig",
        )
        with self.assertRaises(IdempotencyConflictError):
            self.repo.commit_batch_ledger(
                batch_id="batch-002",
                sap_lot="LOT-B",
                rule_version="rule-v1",
                sample_count=12,
                valid_count=12,
                payload_digest="dig-tampered",
                grad_digest="grad-orig",
            )

    def test_checkpoint_optimistic_lock_rejects_stale_revision(self) -> None:
        w0 = tuple(float(i) for i in range(10))
        c1 = self.repo.save_checkpoint(
            checkpoint_id="ckpt-main",
            rule_version="rule-v1",
            cure_round=1,
            expected_revision=0,
            weights_vector=w0,
            metrics={"loss_gloss": 1.2},
        )
        self.assertEqual(c1.revision, 1)

        c2 = self.repo.save_checkpoint(
            checkpoint_id="ckpt-main",
            rule_version="rule-v1",
            cure_round=2,
            expected_revision=1,
            weights_vector=w0,
            metrics={"loss_gloss": 0.9},
        )
        self.assertEqual(c2.revision, 2)

        with self.assertRaises(OptimisticLockError):
            self.repo.save_checkpoint(
                checkpoint_id="ckpt-main",
                rule_version="rule-v1",
                cure_round=3,
                expected_revision=1,
                weights_vector=w0,
                metrics={"loss_gloss": 0.8},
            )

    def test_quarantine_and_retraction_records_persisted(self) -> None:
        self.repo.commit_batch_ledger(
            batch_id="batch-q",
            sap_lot="LOT-Q",
            rule_version="rule-v1",
            sample_count=8,
            valid_count=8,
            payload_digest="dq",
            grad_digest="gq",
        )
        q = self.repo.record_quarantine(
            batch_id="batch-q",
            vat_id="VAT-04",
            rule_version="rule-v1",
            reason="wrinkle",
            anomaly_score=7.5,
            downweight_factor=0.0,
        )
        r = self.repo.record_retraction(
            batch_id="batch-q",
            rule_version="rule-v1",
            reason="late_lab_reject",
            retracted_keys=("s2", "s1"),
            delta_digest="dd-01",
        )
        self.assertEqual(len(self.repo.list_quarantined("rule-v1")), 1)
        self.assertEqual(q.downweight_factor, 0.0)
        self.assertEqual(r.retracted_keys, ("s1", "s2"))
        self.assertEqual(len(self.repo.list_retractions()), 1)


if __name__ == "__main__":
    unittest.main()
