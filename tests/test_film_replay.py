"""Unit tests for film_replay: 5-mode parity, reconciliation, retraction, and benchmark."""

from __future__ import annotations

import unittest

from urushi_lacquer.film_replay import FilmReplayService, generate_sunning_dataset
from urushi_lacquer.sap_partition import PartitionPlan, SapSample


class TestFilmReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FilmReplayService()

    def tearDown(self) -> None:
        self.svc.repo.close()

    def test_five_mode_equivalence_passes_within_strict_tolerance(self) -> None:
        dataset = generate_sunning_dataset(count=45, seed=1712, include_sentinels=True)
        parity = self.svc.verify_five_mode_equivalence(samples=dataset, tolerance=1e-11)

        self.assertTrue(parity.passed)
        self.assertTrue(parity.all_digests_match)
        self.assertLessEqual(parity.max_grad_diff, 1e-11)
        self.assertLessEqual(parity.max_weight_diff, 1e-11)
        self.assertEqual(len(parity.modes), 5)

    def test_version_swap_isolation_replay_passes(self) -> None:
        iso = self.svc.verify_version_swap_isolation()
        self.assertTrue(iso.passed)
        self.assertTrue(iso.stale_rejected)
        self.assertEqual(iso.rollback_purged_count, 1)
        self.assertEqual(iso.active_version_after, "rule-v1")

    def test_end_to_end_reconciliation_reduces_loss_and_quarantines_wrinkled_vat(self) -> None:
        dataset = generate_sunning_dataset(
            count=64,
            seed=1712,
            include_sentinels=True,
            include_wrinkled_vat=True,
        )
        plan = PartitionPlan(batch_size=16, num_shards=4, pad_to_batch=True)
        rep = self.svc.process_and_reconcile_batch("rec-01", dataset, plan=plan, enable_quarantine=True)

        self.assertFalse(rep.idempotent_hit)
        self.assertEqual(rep.sentinel_masked, 2)
        self.assertGreaterEqual(rep.quarantined_shards + rep.downweighted_shards, 1)
        self.assertEqual(rep.cure_round, 1)
        self.assertLessEqual(rep.post_loss_gloss, rep.pre_loss_gloss)
        self.assertEqual(len(rep.reconcile_digest), 64)

    def test_idempotent_batch_reconciliation_does_not_double_step(self) -> None:
        dataset = generate_sunning_dataset(count=32, seed=88, include_sentinels=True)
        r1 = self.svc.process_and_reconcile_batch("idem-01", dataset, enable_quarantine=False)
        r2 = self.svc.process_and_reconcile_batch("idem-01", dataset, enable_quarantine=False)

        self.assertFalse(r1.idempotent_hit)
        self.assertTrue(r2.idempotent_hit)
        self.assertEqual(r2.weight_delta_l2, 0.0)
        self.assertEqual(r1.weights_checksum, r2.weights_checksum)
        self.assertEqual(r2.cure_round, r1.cure_round)

    def test_late_retraction_zero_residual_parity(self) -> None:
        dataset = generate_sunning_dataset(count=30, seed=404, include_sentinels=False)
        retracted_ids = {dataset[2].sample_id, dataset[9].sample_id, dataset[14].sample_id}
        marked = [
            SapSample(**{**s.to_dict(), "is_retracted": s.sample_id in retracted_ids})  # type: ignore[arg-type]
            for s in dataset
        ]
        excluded = [s for s in dataset if s.sample_id not in retracted_ids]

        svc_a = FilmReplayService()
        svc_b = FilmReplayService()
        try:
            rep_a = svc_a.process_and_reconcile_batch("ret-a", marked, enable_quarantine=False)
            rep_b = svc_b.process_and_reconcile_batch("ret-b", excluded, enable_quarantine=False)
            self.assertEqual(rep_a.valid_count, rep_b.valid_count)
            self.assertEqual(rep_a.weights_checksum, rep_b.weights_checksum)
            self.assertAlmostEqual(rep_a.pre_loss_gloss, rep_b.pre_loss_gloss, places=12)
        finally:
            svc_a.repo.close()
            svc_b.repo.close()

    def test_scaling_benchmark_reports_linear_throughput_and_memory(self) -> None:
        bench = self.svc.run_scaling_benchmark(items=256, batch_size=32)
        self.assertEqual(bench.items, 256)
        self.assertGreater(bench.items_per_sec, 100.0)
        self.assertGreaterEqual(bench.p95_latency_ms, 0.0)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertLess(bench.double_scale_ratio, 6.0)


if __name__ == "__main__":
    unittest.main()
