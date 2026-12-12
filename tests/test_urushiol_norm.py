"""Unit tests for urushiol_norm: sentinel masking, zero-variance guard, and shifted stats."""

from __future__ import annotations

import math
import unittest

from urushi_lacquer.lacquer_repo import RefiningRuleVersion, ScalingAnchor
from urushi_lacquer.sap_partition import PartitionPlan, SapPartitionService, SapSample
from urushi_lacquer.urushiol_norm import UrushiolNormService


def _sample(
    sample_id: str,
    urushiol: float = 70.0,
    laccase: float = 28.0,
    temp: float = 32.0,
    rh: float = 78.0,
    gloss: float = 85.0,
    hardness: float = 4.8,
) -> SapSample:
    return SapSample(
        sample_id=sample_id,
        sap_lot="LOT-NORM",
        vat_id="VAT-01",
        stir_hour=10.0,
        urushiol_pct=urushiol,
        laccase_unit=laccase,
        vat_temp_c=temp,
        cure_rh_pct=rh,
        gloss_60deg=gloss,
        film_hardness=hardness,
    )


class TestUrushiolNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.part = SapPartitionService()
        self.norm = UrushiolNormService()
        self.rule = RefiningRuleVersion(version_id="rule-v1", version_seq=1)

    def test_failed_hygrometer_sentinel_is_masked_zero(self) -> None:
        samples = [
            _sample("ok-1", urushiol=72.0, rh=79.0),
            _sample("bad-rh", urushiol=72.0, rh=-999.0),
            _sample("bad-nan", urushiol=float("nan"), rh=79.0),
            _sample("bad-inf", urushiol=71.0, temp=float("inf")),
        ]
        partitioned = self.part.partition_batch("b-sent", samples, PartitionPlan(batch_size=4))
        result = self.norm.normalize_batch(partitioned, self.rule)

        self.assertEqual(result.diagnostics.valid_slots, 1)
        self.assertEqual(result.diagnostics.sentinel_masked, 3)
        mb = result.shards[0].microbatches[0]
        for bad in mb.samples[1:]:
            self.assertEqual(bad.effective_mask, 0.0)
            self.assertEqual(bad.features, (0.0, 0.0, 0.0, 0.0))
            self.assertTrue(all(math.isfinite(x) for x in bad.features))

    def test_padding_extreme_values_never_pollute_moments(self) -> None:
        samples = [
            _sample("p-1", urushiol=68.0, laccase=25.0, temp=30.0, rh=76.0),
            _sample("p-2", urushiol=72.0, laccase=31.0, temp=34.0, rh=80.0),
            _sample("p-3", urushiol=74.0, laccase=29.0, temp=33.0, rh=78.0),
        ]
        p_clean = self.part.partition_batch("clean", samples, PartitionPlan(batch_size=3, pad_to_batch=False))
        p_padded = self.part.partition_batch("padded", samples, PartitionPlan(batch_size=8, pad_to_batch=True))

        n_clean = self.norm.normalize_batch(p_clean, self.rule, use_batch_moments=True)
        n_padded = self.norm.normalize_batch(p_padded, self.rule, use_batch_moments=True)

        self.assertEqual(n_clean.moments.means, n_padded.moments.means)
        self.assertEqual(n_clean.moments.stds, n_padded.moments.stds)
        self.assertEqual(n_padded.diagnostics.padding_masked, 5)

    def test_zero_variance_feature_guard_prevents_nan(self) -> None:
        samples = [
            _sample("zv-1", urushiol=70.0, laccase=26.0, temp=32.0, rh=78.0),
            _sample("zv-2", urushiol=70.0, laccase=30.0, temp=32.0, rh=78.0),
            _sample("zv-3", urushiol=70.0, laccase=34.0, temp=32.0, rh=78.0),
        ]
        partitioned = self.part.partition_batch("b-zv", samples, PartitionPlan(batch_size=4))
        result = self.norm.normalize_batch(partitioned, self.rule, use_batch_moments=True)

        self.assertTrue(result.moments.zero_var_flags[0])
        self.assertFalse(result.moments.zero_var_flags[1])
        self.assertTrue(result.moments.zero_var_flags[2])
        for s in result.shards[0].microbatches[0].samples:
            self.assertEqual(s.features[0], 0.0)
            self.assertEqual(s.features[2], 0.0)
            self.assertTrue(all(math.isfinite(x) for x in s.features))

    def test_shifted_moment_stability_with_large_offset(self) -> None:
        base = 75.0
        deltas = (-2e-4, -1e-4, 0.0, 1e-4, 2e-4)
        samples = [
            _sample(f"sh-{i}", urushiol=base + d, laccase=28.0 + d, temp=32.0 + d, rh=78.0 + d)
            for i, d in enumerate(deltas)
        ]
        anchor = ScalingAnchor(means=(75.0, 28.0, 32.0, 78.0), stds=(1.0, 1.0, 1.0, 1.0))
        summary = self.norm.estimate_shard_moments(samples, anchor=anchor, min_std_floor=1e-9)
        expected_std = math.sqrt(sum(d * d for d in deltas) / len(deltas))
        self.assertAlmostEqual(summary.means[0], base, places=10)
        self.assertAlmostEqual(summary.stds[0], expected_std, places=9)

    def test_associative_moment_merge_matches_full_batch(self) -> None:
        samples = [
            _sample(f"m-{i}", urushiol=66.0 + i * 0.5, laccase=20.0 + i, temp=28.0 + i * 0.3, rh=75.0 + i * 0.2)
            for i in range(12)
        ]
        anchor = self.rule.anchor_stats
        full = self.norm.estimate_shard_moments(samples, anchor=anchor)
        part_a = self.norm.estimate_shard_moments(samples[:5], anchor=anchor)
        part_b = self.norm.estimate_shard_moments(samples[5:9], anchor=anchor)
        part_c = self.norm.estimate_shard_moments(samples[9:], anchor=anchor)
        merged = self.norm.merge_moments([part_c, part_a, part_b])

        self.assertEqual(full.valid_count, merged.valid_count)
        self.assertEqual(full.means, merged.means)
        self.assertEqual(full.stds, merged.stds)

    def test_z_clip_bounds_extreme_valid_readings(self) -> None:
        tight_rule = RefiningRuleVersion(version_id="rule-clip", version_seq=2, z_clip=2.0)
        samples = [_sample("ext-1", urushiol=99.0, laccase=490.0, temp=88.0, rh=99.0)]
        partitioned = self.part.partition_batch("b-clip", samples, PartitionPlan(batch_size=2))
        result = self.norm.normalize_batch(partitioned, tight_rule)

        norm_s = result.shards[0].microbatches[0].samples[0]
        self.assertEqual(norm_s.features, (2.0, 2.0, 2.0, 2.0))
        self.assertEqual(result.diagnostics.clamped_feature_count, 4)


if __name__ == "__main__":
    unittest.main()
