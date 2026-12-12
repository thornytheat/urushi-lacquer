"""Unit tests for sunning_merge: cross-shard determinism, tree reduction, and zero-masking."""

from __future__ import annotations

import random
import unittest

from urushi_lacquer.film_replay import generate_sunning_dataset
from urushi_lacquer.lacquer_repo import RefiningRuleVersion
from urushi_lacquer.sap_partition import PartitionPlan, SapPartitionService
from urushi_lacquer.sunning_merge import FilmModelWeights, SunningMergeService
from urushi_lacquer.urushiol_norm import UrushiolNormService


class TestSunningMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.part = SapPartitionService()
        self.norm = UrushiolNormService()
        self.merge = SunningMergeService()
        self.rule = RefiningRuleVersion(version_id="rule-v1", version_seq=1)
        self.weights = FilmModelWeights()
        self.dataset = generate_sunning_dataset(count=36, seed=77, include_sentinels=True)

    def _run_merge(self, samples, batch_size: int, num_shards: int, pad: bool):
        plan = PartitionPlan(batch_size=batch_size, num_shards=num_shards, pad_to_batch=pad)
        p = self.part.partition_batch("m-test", samples, plan)
        n = self.norm.normalize_batch(p, self.rule)
        bundles = self.merge.compute_microbatch_bundles(n, self.weights)
        return self.merge.merge_bundles(bundles)

    def test_single_vs_microbatch_vs_full_batch_equivalence(self) -> None:
        g_single = self._run_merge(self.dataset, batch_size=1, num_shards=1, pad=False)
        g_micro = self._run_merge(self.dataset, batch_size=5, num_shards=1, pad=False)
        g_full = self._run_merge(self.dataset, batch_size=len(self.dataset), num_shards=1, pad=False)

        self.assertEqual(g_single.grad_digest, g_micro.grad_digest)
        self.assertEqual(g_single.grad_digest, g_full.grad_digest)
        self.assertEqual(g_single.gradients, g_full.gradients)
        self.assertAlmostEqual(g_single.loss_gloss, g_full.loss_gloss, places=12)

    def test_shuffled_sample_order_exact_invariance(self) -> None:
        rev = list(reversed(self.dataset))
        shuf = list(self.dataset)
        random.Random(1234).shuffle(shuf)

        g_orig = self._run_merge(self.dataset, batch_size=6, num_shards=1, pad=False)
        g_rev = self._run_merge(rev, batch_size=6, num_shards=1, pad=False)
        g_shuf = self._run_merge(shuf, batch_size=7, num_shards=1, pad=False)

        self.assertEqual(g_orig.grad_digest, g_rev.grad_digest)
        self.assertEqual(g_orig.grad_digest, g_shuf.grad_digest)
        self.assertEqual(g_orig.gradients, g_shuf.gradients)

    def test_padded_multi_shard_zero_leakage(self) -> None:
        g_ref = self._run_merge(self.dataset, batch_size=len(self.dataset), num_shards=1, pad=False)
        g_shard = self._run_merge(self.dataset, batch_size=5, num_shards=4, pad=True)

        self.assertEqual(g_ref.valid_count, g_shard.valid_count)
        self.assertEqual(g_ref.grad_digest, g_shard.grad_digest)
        self.assertEqual(g_ref.gradients, g_shard.gradients)
        self.assertGreater(g_shard.masked_count, g_ref.masked_count)

    def test_tree_fsum_parity_with_fixed_point_accumulator(self) -> None:
        g = self._run_merge(self.dataset, batch_size=4, num_shards=3, pad=True)
        self.assertLess(g.tree_parity_delta, 1e-10)
        self.assertGreater(g.grad_l2_norm, 0.0)

    def test_shard_downweight_factor_zero_excludes_shard(self) -> None:
        plan = PartitionPlan(batch_size=8, num_shards=2, pad_to_batch=False)
        p = self.part.partition_batch("dw", self.dataset, plan)
        n = self.norm.normalize_batch(p, self.rule)
        bundles = self.merge.compute_shard_bundles(n, self.weights)

        only_zero = self.merge.merge_bundles(bundles, shard_factors={0: 1.0, 1: 0.0})
        direct_zero = self.merge.merge_bundles([bundles[0]])
        self.assertEqual(only_zero.grad_digest, direct_zero.grad_digest)
        self.assertEqual(only_zero.valid_count, direct_zero.valid_count)

    def test_empty_or_all_masked_batch_returns_zero_gradient(self) -> None:
        retracted = [
            s.__class__(**{**s.to_dict(), "is_retracted": True})  # type: ignore[arg-type]
            for s in self.dataset[:6]
        ]
        g = self._run_merge(retracted, batch_size=4, num_shards=2, pad=True)
        self.assertEqual(g.valid_count, 0)
        self.assertEqual(g.gradients, (0.0,) * 10)
        self.assertEqual(g.loss_gloss, 0.0)

    def test_mismatched_rule_version_bundle_merge_raises(self) -> None:
        plan = PartitionPlan(batch_size=8, num_shards=1)
        p = self.part.partition_batch("mm", self.dataset[:8], plan)
        n1 = self.norm.normalize_batch(p, RefiningRuleVersion(version_id="v1", version_seq=1))
        n2 = self.norm.normalize_batch(p, RefiningRuleVersion(version_id="v2", version_seq=2))
        b1 = self.merge.compute_shard_bundles(n1, self.weights)[0]
        b2 = self.merge.compute_shard_bundles(n2, self.weights)[0]

        with self.assertRaises(ValueError):
            self.merge.merge_bundles([b1, b2])


if __name__ == "__main__":
    unittest.main()
