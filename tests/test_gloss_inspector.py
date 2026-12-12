"""Unit tests for gloss_inspector: wrinkle quarantine, drift gating, retraction, rollback."""

from __future__ import annotations

import math
import unittest

from urushi_lacquer.cure_scheduler import CureSchedulerService
from urushi_lacquer.film_replay import generate_sunning_dataset
from urushi_lacquer.gloss_inspector import GlossInspectorService
from urushi_lacquer.lacquer_repo import LacquerRepoService
from urushi_lacquer.sap_partition import PartitionPlan, SapPartitionService, SapSample
from urushi_lacquer.sunning_merge import FilmModelWeights, SunningMergeService
from urushi_lacquer.urushiol_norm import UrushiolNormService


def _build_wrinkled_shard_samples() -> list[SapSample]:
    clean = generate_sunning_dataset(count=24, seed=99, include_sentinels=False)
    output: list[SapSample] = []
    for idx, item in enumerate(clean):
        if idx >= 18:
            output.append(
                SapSample(
                    sample_id=item.sample_id,
                    sap_lot=item.sap_lot,
                    vat_id="VAT-WRINKLE",
                    stir_hour=item.stir_hour,
                    urushiol_pct=item.urushiol_pct,
                    laccase_unit=item.laccase_unit,
                    vat_temp_c=item.vat_temp_c,
                    cure_rh_pct=item.cure_rh_pct,
                    gloss_60deg=item.gloss_60deg - 58.0,
                    film_hardness=max(0.5, item.film_hardness - 3.9),
                )
            )
        else:
            output.append(item)
    return output


class TestGlossInspector(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = LacquerRepoService(":memory:")
        self.part = SapPartitionService()
        self.norm = UrushiolNormService()
        self.merge = SunningMergeService()
        self.inspector = GlossInspectorService(self.repo)
        self.weights = FilmModelWeights()

    def tearDown(self) -> None:
        self.repo.close()

    def test_wrinkled_vat_shard_quarantined_and_persisted(self) -> None:
        samples = _build_wrinkled_shard_samples()
        rule = self.repo.get_active_rule()
        # Separate clean shards vs wrinkled shard directly via microbatch bundles
        clean_p = self.part.partition_batch("c", samples[:18], PartitionPlan(batch_size=6, num_shards=3))
        bad_p = self.part.partition_batch("w", samples[18:], PartitionPlan(batch_size=6, num_shards=1))
        b_clean = self.merge.compute_shard_bundles(self.norm.normalize_batch(clean_p, rule), self.weights)
        b_bad = self.merge.compute_shard_bundles(self.norm.normalize_batch(bad_p, rule), self.weights)
        # Re-index bad bundle as shard_id 99
        bad_bundle = b_bad[0].__class__(**{**b_bad[0].__dict__, "shard_id": 99})
        bundles = list(b_clean) + [bad_bundle]

        report = self.inspector.screen_shards("batch-wrinkle", bundles, persist_quarantine=True)
        self.assertEqual(report.quarantined_count, 1)
        self.assertEqual(report.shard_factors[99], 0.0)
        persisted = self.repo.list_quarantined(rule_version=rule.version_id)
        self.assertEqual(len(persisted), 1)
        self.assertEqual(persisted[0].vat_id, "VAT-WRINKLE")

    def test_normal_shards_all_accepted(self) -> None:
        samples = generate_sunning_dataset(count=24, seed=11, include_sentinels=False)
        rule = self.repo.get_active_rule()
        p = self.part.partition_batch("ok", samples, PartitionPlan(batch_size=6, num_shards=4))
        bundles = self.merge.compute_shard_bundles(self.norm.normalize_batch(p, rule), self.weights)

        report = self.inspector.screen_shards("batch-ok", bundles, persist_quarantine=True)
        self.assertEqual(report.quarantined_count, 0)
        self.assertEqual(report.downweighted_count, 0)
        self.assertEqual(report.accepted_count, 4)
        self.assertEqual(len(self.repo.list_quarantined()), 0)

    def test_batch_drift_gate_pass_warn_reject(self) -> None:
        rule = self.repo.get_active_rule()
        clean = generate_sunning_dataset(count=16, seed=12, include_sentinels=False)
        p = self.part.partition_batch("d-pass", clean, PartitionPlan(batch_size=16))
        m_pass = self.merge.merge_normalized_batch(self.norm.normalize_batch(p, rule), self.weights)
        v_pass = self.inspector.check_batch_drift("d-pass", m_pass)
        self.assertEqual(v_pass.status, "PASS")

        shifted = [
            SapSample(**{**s.to_dict(), "gloss_60deg": s.gloss_60deg - 15.0})  # type: ignore[arg-type]
            for s in clean
        ]
        p_warn = self.part.partition_batch("d-warn", shifted, PartitionPlan(batch_size=16))
        m_warn = self.merge.merge_normalized_batch(self.norm.normalize_batch(p_warn, rule), self.weights)
        v_warn = self.inspector.check_batch_drift(
            "d-warn", m_warn, baseline_metrics={"loss_gloss": 25.0, "loss_hardness": 0.8}
        )
        self.assertIn(v_warn.status, {"WARN", "REJECT"})

        extreme = [
            SapSample(**{**s.to_dict(), "gloss_60deg": s.gloss_60deg - 65.0})  # type: ignore[arg-type]
            for s in clean
        ]
        p_rej = self.part.partition_batch("d-rej", extreme, PartitionPlan(batch_size=16))
        m_rej = self.merge.merge_normalized_batch(self.norm.normalize_batch(p_rej, rule), self.weights)
        v_rej = self.inspector.check_batch_drift("d-rej", m_rej)
        self.assertEqual(v_rej.status, "REJECT")

    def test_late_retraction_audits_exact_gradient_delta(self) -> None:
        rule = self.repo.get_active_rule()
        samples = generate_sunning_dataset(count=16, seed=21, include_sentinels=False)
        p_orig = self.part.partition_batch("b-ret-1", samples, PartitionPlan(batch_size=16))
        m_orig = self.merge.merge_normalized_batch(self.norm.normalize_batch(p_orig, rule), self.weights)
        self.repo.commit_batch_ledger(
            "b-ret-1", "LOT-SX", rule.version_id, 16, 16, p_orig.payload_digest, m_orig.grad_digest
        )

        retracted_ids = (samples[0].sample_id, samples[1].sample_id)
        updated = [
            SapSample(**{**s.to_dict(), "is_retracted": s.sample_id in retracted_ids})  # type: ignore[arg-type]
            for s in samples
        ]
        p_new = self.part.partition_batch("b-ret-1", updated, PartitionPlan(batch_size=16))
        m_new = self.merge.merge_normalized_batch(self.norm.normalize_batch(p_new, rule), self.weights)

        rep = self.inspector.audit_late_retraction("b-ret-1", retracted_ids, m_orig, m_new)
        self.assertTrue(rep.residual_clean)
        self.assertGreater(rep.gradient_shift_l2, 0.0)
        self.assertEqual(len(self.repo.list_retractions()), 1)

    def test_safe_rollback_purges_dirty_accumulators_and_restores_checkpoint(self) -> None:
        sched = CureSchedulerService(self.repo, checkpoint_id="ckpt-rb")
        samples = generate_sunning_dataset(count=12, seed=31, include_sentinels=False)

        v1 = self.repo.get_active_rule()
        p1 = self.part.partition_batch("rb-1", samples, PartitionPlan(batch_size=6))
        b1 = self.merge.compute_microbatch_bundles(self.norm.normalize_batch(p1, v1), sched.get_state().weights)
        step1 = sched.apply_bundles_as_single_step(b1, persist_checkpoint=True)

        v2 = self.repo.register_rule_version("rule-v2", lr_init=0.05, activate=True)
        sched.invalidate_for_version(v2.version_id)
        p2 = self.part.partition_batch("rb-2", samples, PartitionPlan(batch_size=6))
        b2 = self.merge.compute_microbatch_bundles(self.norm.normalize_batch(p2, v2), sched.get_state().weights)
        sched.accumulate_bundle(b2[0])

        rb = self.inspector.execute_safe_rollback("rule-v1", sched)
        self.assertEqual(rb.previous_version, "rule-v2")
        self.assertEqual(rb.active_version, "rule-v1")
        self.assertEqual(rb.purged_dirty_microbatches, 1)
        self.assertEqual(sched.get_state().weights.checksum(), step1.weights_after_checksum)
        self.assertTrue(sched.get_accumulator_snapshot().is_empty)

    def test_quarantine_downweight_stabilizes_merged_gradient(self) -> None:
        samples = _build_wrinkled_shard_samples()
        rule = self.repo.get_active_rule()
        p_clean = self.part.partition_batch("sc", samples[:18], PartitionPlan(batch_size=6, num_shards=3))
        p_bad = self.part.partition_batch("sb", samples[18:], PartitionPlan(batch_size=6, num_shards=1))
        b_clean = self.merge.compute_shard_bundles(self.norm.normalize_batch(p_clean, rule), self.weights)
        b_bad = self.merge.compute_shard_bundles(self.norm.normalize_batch(p_bad, rule), self.weights)
        bad_bundle = b_bad[0].__class__(**{**b_bad[0].__dict__, "shard_id": 7})

        unfiltered = self.merge.merge_bundles(list(b_clean) + [bad_bundle])
        screen = self.inspector.screen_shards("stab", list(b_clean) + [bad_bundle], persist_quarantine=False)
        filtered = self.merge.merge_bundles(list(b_clean) + [bad_bundle], shard_factors=screen.shard_factors)
        truth = self.merge.merge_bundles(b_clean)

        err_unfiltered = math.sqrt(sum((unfiltered.gradients[i] - truth.gradients[i]) ** 2 for i in range(10)))
        err_filtered = math.sqrt(sum((filtered.gradients[i] - truth.gradients[i]) ** 2 for i in range(10)))
        self.assertLess(err_filtered, 1e-12)
        self.assertGreater(err_unfiltered, 5.0)


if __name__ == "__main__":
    unittest.main()
