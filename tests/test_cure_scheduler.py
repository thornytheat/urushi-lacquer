"""Unit tests for cure_scheduler: microbatch accumulation, clipping, LR decay, and version lock."""

from __future__ import annotations

import unittest

from urushi_lacquer.cure_scheduler import CureSchedulerService
from urushi_lacquer.film_replay import generate_sunning_dataset
from urushi_lacquer.lacquer_repo import LacquerRepoService, VersionMismatchError
from urushi_lacquer.sap_partition import PartitionPlan, SapPartitionService
from urushi_lacquer.sunning_merge import FilmModelWeights, SunningMergeService
from urushi_lacquer.urushiol_norm import UrushiolNormService


class TestCureScheduler(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = LacquerRepoService(":memory:")
        self.part = SapPartitionService()
        self.norm = UrushiolNormService()
        self.merge = SunningMergeService()
        self.dataset = generate_sunning_dataset(count=24, seed=55, include_sentinels=False)

    def tearDown(self) -> None:
        self.repo.close()

    def test_microbatch_accumulation_equals_full_batch_step_with_clipping(self) -> None:
        self.repo.register_rule_version("rule-tight-clip", max_grad_norm=0.5, activate=True)
        rule = self.repo.get_active_rule()
        init_w = FilmModelWeights()

        p_full = self.part.partition_batch("full", self.dataset, PartitionPlan(batch_size=24))
        n_full = self.norm.normalize_batch(p_full, rule)
        b_full = self.merge.compute_microbatch_bundles(n_full, init_w)

        p_mb = self.part.partition_batch("mb", self.dataset, PartitionPlan(batch_size=6))
        n_mb = self.norm.normalize_batch(p_mb, rule)
        b_mb = self.merge.compute_microbatch_bundles(n_mb, init_w)

        s_full = CureSchedulerService(self.repo, initial_weights=init_w)
        s_mb = CureSchedulerService(self.repo, initial_weights=init_w)

        res_full = s_full.apply_bundles_as_single_step(b_full, persist_checkpoint=False)
        res_mb = s_mb.apply_bundles_as_single_step(b_mb, persist_checkpoint=False)

        self.assertTrue(res_full.was_clipped)
        self.assertTrue(res_mb.was_clipped)
        self.assertEqual(res_full.weights_after_checksum, res_mb.weights_after_checksum)
        self.assertEqual(res_full.updated_weights.as_vector(), res_mb.updated_weights.as_vector())

    def test_cure_round_lr_exponential_decay_and_floor(self) -> None:
        self.repo.register_rule_version("rule-lr", lr_init=0.1, lr_decay=0.5, activate=True)
        sched = CureSchedulerService(self.repo)
        self.assertAlmostEqual(sched.get_state().current_lr, 0.1, places=8)

        p = self.part.partition_batch("lr", self.dataset[:8], PartitionPlan(batch_size=8))
        n = self.norm.normalize_batch(p, self.repo.get_active_rule())
        b = self.merge.compute_shard_bundles(n, sched.get_state().weights)
        r1 = sched.apply_bundles_as_single_step(b, persist_checkpoint=False)
        self.assertAlmostEqual(r1.effective_lr, 0.1, places=8)
        self.assertAlmostEqual(sched.get_state().current_lr, 0.05, places=8)

        sched.reset_weights(FilmModelWeights(), cure_round=100)
        self.assertAlmostEqual(sched.get_state().current_lr, 1e-5, places=10)

    def test_global_l2_clipping_caps_large_gradients(self) -> None:
        self.repo.register_rule_version("rule-cap", max_grad_norm=0.25, activate=True)
        sched = CureSchedulerService(self.repo)
        p = self.part.partition_batch("cap", self.dataset, PartitionPlan(batch_size=24))
        n = self.norm.normalize_batch(p, self.repo.get_active_rule())
        b = self.merge.compute_shard_bundles(n, sched.get_state().weights)
        res = sched.apply_bundles_as_single_step(b, persist_checkpoint=False)

        self.assertTrue(res.was_clipped)
        self.assertGreater(res.raw_grad_norm, 0.25)
        self.assertAlmostEqual(res.clipped_grad_norm, 0.25, places=9)

    def test_stale_rule_version_bundle_rejected(self) -> None:
        sched = CureSchedulerService(self.repo)
        v1 = self.repo.get_active_rule()
        p = self.part.partition_batch("stale", self.dataset[:8], PartitionPlan(batch_size=4))
        n = self.norm.normalize_batch(p, v1)
        bundles = self.merge.compute_microbatch_bundles(n, sched.get_state().weights)
        sched.accumulate_bundle(bundles[0])

        self.repo.register_rule_version("rule-v2", lr_init=0.04, activate=True)
        with self.assertRaises(VersionMismatchError):
            sched.accumulate_bundle(bundles[1])
        with self.assertRaises(VersionMismatchError):
            sched.step_accumulated(persist_checkpoint=False)

    def test_dirty_accumulator_invalidation_clears_buffered_state(self) -> None:
        sched = CureSchedulerService(self.repo)
        p = self.part.partition_batch("inv", self.dataset[:8], PartitionPlan(batch_size=4))
        n = self.norm.normalize_batch(p, self.repo.get_active_rule())
        bundles = self.merge.compute_microbatch_bundles(n, sched.get_state().weights)
        sched.accumulate_bundle(bundles[0])
        self.assertEqual(sched.get_accumulator_snapshot().buffered_microbatches, 1)

        dropped = sched.invalidate_for_version("rule-v2")
        self.assertEqual(dropped, 1)
        snap = sched.get_accumulator_snapshot()
        self.assertTrue(snap.is_empty)
        self.assertEqual(snap.rule_version, "rule-v2")

    def test_checkpoint_persisted_with_incrementing_revision(self) -> None:
        sched = CureSchedulerService(self.repo, checkpoint_id="ckpt-sched")
        p = self.part.partition_batch("ck", self.dataset[:8], PartitionPlan(batch_size=8))
        n = self.norm.normalize_batch(p, self.repo.get_active_rule())

        for expected_rev in (1, 2):
            b = self.merge.compute_shard_bundles(n, sched.get_state().weights)
            res = sched.apply_bundles_as_single_step(b, persist_checkpoint=True)
            ckpt = self.repo.get_checkpoint("ckpt-sched")
            self.assertEqual(ckpt.revision, expected_rev)
            self.assertEqual(ckpt.checksum, res.weights_after_checksum)


if __name__ == "__main__":
    unittest.main()
