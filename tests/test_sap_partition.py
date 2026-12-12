"""Unit tests for sap_partition: stir window, deduplication, sharding, and padding masks."""

from __future__ import annotations

import random
import unittest

from urushi_lacquer.sap_partition import (
    PartitionPlan,
    SapPartitionService,
    SapSample,
    StirWindow,
)


def _make_sample(
    sample_id: str,
    stir_hour: float = 10.0,
    vat_id: str = "VAT-01",
    is_retracted: bool = False,
) -> SapSample:
    return SapSample(
        sample_id=sample_id,
        sap_lot="LOT-TEST-01",
        vat_id=vat_id,
        stir_hour=stir_hour,
        urushiol_pct=71.2,
        laccase_unit=29.5,
        vat_temp_c=31.0,
        cure_rh_pct=79.0,
        gloss_60deg=86.5,
        film_hardness=5.1,
        sample_weight=1.0,
        is_retracted=is_retracted,
    )


class TestSapPartition(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SapPartitionService()

    def test_half_open_stir_window_boundary(self) -> None:
        samples = [
            _make_sample("s-before", stir_hour=7.999),
            _make_sample("s-start", stir_hour=8.0),
            _make_sample("s-mid", stir_hour=12.5),
            _make_sample("s-end", stir_hour=16.0),
            _make_sample("s-after", stir_hour=18.2),
        ]
        plan = PartitionPlan(batch_size=8, num_shards=1, window=StirWindow(8.0, 16.0))
        res = self.svc.partition_batch("b-win", samples, plan)

        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.dropped_out_of_window, 3)
        kept_ids = [s.sample_id for s in res.shards[0].microbatches[0].samples]
        self.assertEqual(kept_ids, ["s-start", "s-mid"])

    def test_duplicate_sample_id_deduplication(self) -> None:
        samples = [
            _make_sample("dup-01", stir_hour=9.0),
            _make_sample("dup-01", stir_hour=9.0),
            _make_sample("uniq-02", stir_hour=9.5),
        ]
        plan = PartitionPlan(batch_size=4, deduplicate=True)
        res = self.svc.partition_batch("b-dup", samples, plan)

        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.dropped_duplicates, 1)

    def test_padding_slots_have_zero_mask_and_extreme_values(self) -> None:
        samples = [_make_sample(f"p-{i}") for i in range(5)]
        plan = PartitionPlan(batch_size=4, num_shards=1, pad_to_batch=True)
        res = self.svc.partition_batch("b-pad", samples, plan)

        self.assertEqual(res.active_count, 5)
        self.assertEqual(res.padding_count, 3)
        second_mb = res.shards[0].microbatches[1]
        self.assertEqual(len(second_mb.samples), 4)
        self.assertEqual(second_mb.slot_masks, (1.0, 0.0, 0.0, 0.0))
        self.assertTrue(second_mb.samples[1].is_padding)
        self.assertGreater(second_mb.samples[1].urushiol_pct, 1e5)

    def test_retracted_samples_receive_zero_mask(self) -> None:
        samples = [
            _make_sample("r-1", is_retracted=False),
            _make_sample("r-2", is_retracted=True),
            _make_sample("r-3", is_retracted=False),
        ]
        res = self.svc.partition_batch("b-ret", samples, PartitionPlan(batch_size=4))
        mb = res.shards[0].microbatches[0]
        self.assertEqual(res.retracted_count, 1)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(mb.slot_masks, (1.0, 0.0, 1.0))

    def test_multi_shard_assignment_is_order_invariant(self) -> None:
        samples = [_make_sample(f"ord-{i:03d}", vat_id=f"VAT-{(i % 3) + 1}") for i in range(30)]
        shuffled = list(samples)
        random.Random(42).shuffle(shuffled)

        plan = PartitionPlan(batch_size=5, num_shards=4, pad_to_batch=True)
        r1 = self.svc.partition_batch("b-1", samples, plan)
        r2 = self.svc.partition_batch("b-2", shuffled, plan)

        self.assertEqual(r1.payload_digest, r2.payload_digest)
        self.assertEqual(self.svc.count_active_samples(r1), 30)
        for s1, s2 in zip(r1.shards, r2.shards):
            ids1 = sorted(x.sample_id for mb in s1.microbatches for x in mb.samples if not x.is_padding)
            ids2 = sorted(x.sample_id for mb in s2.microbatches for x in mb.samples if not x.is_padding)
            self.assertEqual(ids1, ids2)

    def test_partition_from_dicts_and_invalid_plan(self) -> None:
        raw = [_make_sample("dict-1", stir_hour=10.0).to_dict()]
        res = self.svc.partition_from_dicts(
            batch_id="b-dict",
            raw_records=raw,
            batch_size=2,
            pad_to_batch=True,
            window_start=8.0,
            window_end=12.0,
        )
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.padding_count, 1)

        with self.assertRaises(ValueError):
            PartitionPlan(batch_size=0)
        with self.assertRaises(ValueError):
            StirWindow(start_hour=12.0, end_hour=10.0)


if __name__ == "__main__":
    unittest.main()
