"""Reconciliation pipeline, 5-mode equivalence replayer, and O(N) scaling benchmark."""

from __future__ import annotations

import hashlib
import json
import random
import time
import tracemalloc
from typing import List, Optional, Sequence

from ..cure_scheduler.service import CureSchedulerService
from ..gloss_inspector.service import GlossInspectorService
from ..lacquer_repo.contracts import VersionMismatchError
from ..lacquer_repo.service import LacquerRepoService
from ..sap_partition.contracts import PartitionPlan, SapSample, StirWindow
from ..sap_partition.service import SapPartitionService
from ..sunning_merge.contracts import FilmModelWeights
from ..sunning_merge.service import SunningMergeService
from ..urushiol_norm.service import UrushiolNormService
from .contracts import (
    BatchReconciliationReport,
    FiveModeParityReport,
    ModeExecutionDigest,
    ScalingBenchmarkReport,
    VersionIsolationReplayReport,
)


def generate_sunning_dataset(
    count: int = 64, seed: int = 1712, include_sentinels: bool = True,
    include_wrinkled_vat: bool = False, sap_lot: str = "LOT-SX-202604",
) -> List[SapSample]:
    """Generate deterministic raw lacquer refining observations across sunning vats."""
    rng = random.Random(seed)
    vats = ("VAT-01", "VAT-02", "VAT-03", "VAT-04")
    samples: List[SapSample] = []
    for idx in range(count):
        vat_id = vats[idx % len(vats)]
        urushiol = 65.0 + rng.uniform(0.0, 11.5)
        laccase = 19.0 + rng.uniform(0.0, 19.0)
        vat_temp = 27.5 + rng.uniform(0.0, 10.5)
        cure_rh = 74.0 + rng.uniform(0.0, 9.5)
        stir_hour = 8.0 + (idx % 10) * 0.75
        z0, z1, z2, z3 = (urushiol - 70.0) / 5.0, (laccase - 28.0) / 6.0, (vat_temp - 32.0) / 4.0, (cure_rh - 78.0) / 4.0
        gloss = 85.2 + 3.6 * z0 + 1.5 * z1 - 0.7 * z2 + 1.2 * z3 + rng.gauss(0.0, 0.45)
        hardness = 4.8 + 0.72 * z0 + 0.30 * z1 - 0.12 * z2 + 0.25 * z3 + rng.gauss(0.0, 0.08)
        if include_sentinels and count >= 20 and idx in (5, 17):
            cure_rh = -999.0
        if include_wrinkled_vat and vat_id == "VAT-04":
            gloss -= 52.0
            hardness -= 3.8
        samples.append(
            SapSample(
                f"{sap_lot}-s{idx:05d}", sap_lot, vat_id, stir_hour, round(urushiol, 4),
                round(laccase, 4), round(vat_temp, 4), round(cure_rh, 4),
                round(gloss, 4), round(hardness, 4), 1.0,
            )
        )
    return samples


class FilmReplayService:
    """Coordinates full lacquer pipeline execution, reconciliation, parity, and benchmarks."""

    def __init__(self, repo: Optional[LacquerRepoService] = None) -> None:
        self.repo = repo or LacquerRepoService(":memory:")
        self.partitioner = SapPartitionService()
        self.normalizer = UrushiolNormService()
        self.merger = SunningMergeService()
        self.scheduler = CureSchedulerService(self.repo)
        self.inspector = GlossInspectorService(self.repo)

    def process_and_reconcile_batch(
        self, batch_id: str, samples: Sequence[SapSample],
        plan: Optional[PartitionPlan] = None, enable_quarantine: bool = True,
    ) -> BatchReconciliationReport:
        active_rule = self.repo.get_active_rule()
        active_plan = plan or PartitionPlan(batch_size=16, num_shards=4, pad_to_batch=True)
        partitioned = self.partitioner.partition_batch(batch_id, samples, active_plan)
        normalized = self.normalizer.normalize_batch(partitioned, active_rule)
        pre_weights = self.scheduler.get_state().weights
        shard_bundles = self.merger.compute_shard_bundles(normalized, pre_weights)

        if enable_quarantine:
            screening = self.inspector.screen_shards(batch_id, shard_bundles, persist_quarantine=True)
            shard_factors, q_cnt, dw_cnt = screening.shard_factors, screening.quarantined_count, screening.downweighted_count
        else:
            shard_factors, q_cnt, dw_cnt = None, 0, 0

        merged = self.merger.merge_bundles(shard_bundles, shard_factors=shard_factors)
        drift = self.inspector.check_batch_drift(batch_id, merged)
        entry = self.repo.commit_batch_ledger(
            batch_id, partitioned.sap_lot, active_rule.version_id, partitioned.total_input,
            merged.valid_count, partitioned.payload_digest, merged.grad_digest,
            "QUARANTINED" if drift.status == "REJECT" else "COMMITTED",
        )

        if entry.idempotent_hit or drift.status == "REJECT":
            post_w, delta_l2 = pre_weights, 0.0
            cure_round = self.scheduler.get_state().cure_round
            post_lg, post_lh = merged.loss_gloss, merged.loss_hardness
        else:
            self.scheduler.accumulate_merged(merged)
            step = self.scheduler.step_accumulated(persist_checkpoint=True)
            post_w, delta_l2, cure_round = step.updated_weights, step.weight_delta_l2, step.cure_round
            post_m = self.merger.merge_bundles(self.merger.compute_shard_bundles(normalized, post_w), shard_factors)
            post_lg, post_lh = post_m.loss_gloss, post_m.loss_hardness

        rec_payload = {
            "batch_id": batch_id, "rule_version": active_rule.version_id, "payload_digest": partitioned.payload_digest,
            "grad_digest": merged.grad_digest, "weights_checksum": post_w.checksum(), "valid_count": merged.valid_count,
        }
        rec_digest = hashlib.sha256(json.dumps(rec_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return BatchReconciliationReport(
            batch_id, partitioned.sap_lot, active_rule.version_id, entry.idempotent_hit,
            partitioned.total_input, merged.valid_count, normalized.diagnostics.padding_masked,
            normalized.diagnostics.sentinel_masked, partitioned.retracted_count, q_cnt, dw_cnt,
            drift.status, drift.drift_ratio, merged.loss_gloss, post_lg, merged.loss_hardness,
            post_lh, cure_round, delta_l2, post_w.checksum(), rec_digest,
        )

    def _execute_single_mode(
        self, mode_name: str, samples: Sequence[SapSample], initial_weights: FilmModelWeights,
        batch_size: int, num_shards: int, padded: bool, shuffled: bool,
    ) -> ModeExecutionDigest:
        active_rule = self.repo.get_active_rule()
        ordered = list(samples)
        if shuffled:
            random.Random(90210).shuffle(ordered)
        plan = PartitionPlan(batch_size, num_shards, padded, StirWindow(0.0, 24.0))
        partitioned = self.partitioner.partition_batch(f"replay-{mode_name}", ordered, plan)
        normalized = self.normalizer.normalize_batch(partitioned, active_rule)
        mb_bundles = self.merger.compute_microbatch_bundles(normalized, initial_weights)
        merged = self.merger.merge_bundles(mb_bundles)
        step = CureSchedulerService(self.repo, initial_weights=initial_weights).apply_bundles_as_single_step(
            mb_bundles, persist_checkpoint=False
        )
        return ModeExecutionDigest(
            mode_name, batch_size, num_shards, padded, shuffled, merged.valid_count, merged.masked_count,
            merged.grad_digest, step.weights_after_checksum, merged.loss_gloss, merged.loss_hardness,
            merged.tree_parity_delta, step.updated_weights.as_vector(), merged.gradients,
        )

    def verify_five_mode_equivalence(
        self, samples: Optional[Sequence[SapSample]] = None,
        initial_weights: Optional[FilmModelWeights] = None, tolerance: float = 1e-11,
    ) -> FiveModeParityReport:
        dataset = list(samples) if samples is not None else generate_sunning_dataset(count=48)
        weights = initial_weights or FilmModelWeights()
        n = max(1, len(dataset))
        configs = (
            ("single", 1, 1, False, False), ("microbatch", 5, 1, False, False),
            ("full_batch", n, 1, False, False), ("shuffled", 7, 1, False, True),
            ("padded_multi_shard", 6, 4, True, True),
        )
        digests = tuple(self._execute_single_mode(nm, dataset, weights, bs, ns, pd, sh) for nm, bs, ns, pd, sh in configs)
        ref = digests[0]
        max_g = max_w = 0.0
        all_match = True
        for item in digests[1:]:
            max_g = max(max_g, max(abs(ref.final_gradients[i] - item.final_gradients[i]) for i in range(10)))
            max_w = max(max_w, max(abs(ref.final_weights[i] - item.final_weights[i]) for i in range(10)))
            if item.grad_digest != ref.grad_digest or item.weights_checksum != ref.weights_checksum:
                all_match = False
        passed = max_g <= tolerance and max_w <= tolerance and all_match
        return FiveModeParityReport(self.repo.get_active_rule().version_id, len(dataset), digests, max_g, max_w, all_match, passed)

    def verify_version_swap_isolation(self, samples: Optional[Sequence[SapSample]] = None) -> VersionIsolationReplayReport:
        dataset = list(samples) if samples is not None else generate_sunning_dataset(count=24)
        iso_repo = LacquerRepoService(":memory:")
        iso_sched, iso_insp = CureSchedulerService(iso_repo), GlossInspectorService(iso_repo)
        v1 = iso_repo.get_active_rule()
        p1 = self.partitioner.partition_batch("iso-b1", dataset[:12], PartitionPlan(8, 2, False))
        b1 = self.merger.compute_shard_bundles(self.normalizer.normalize_batch(p1, v1), iso_sched.get_state().weights)
        iso_sched.accumulate_bundle(b1[0])
        iso_repo.register_rule_version("rule-v2", lr_init=0.05, activate=True)
        stale_rejected = False
        try:
            iso_sched.accumulate_bundle(b1[1])
        except VersionMismatchError:
            stale_rejected = True
        rb = iso_insp.execute_safe_rollback("rule-v1", iso_sched)
        active_after = iso_repo.get_active_rule().version_id
        iso_repo.close()
        ok = stale_rejected and rb.purged_dirty_microbatches == 1 and active_after == "rule-v1"
        return VersionIsolationReplayReport(stale_rejected, rb.purged_dirty_microbatches, active_after, ok)

    def run_scaling_benchmark(self, items: int = 1000, batch_size: int = 32) -> ScalingBenchmarkReport:
        def _measure(n_items: int) -> tuple[float, float, float]:
            dataset = generate_sunning_dataset(count=n_items, seed=1712, include_sentinels=True)
            rule = self.repo.get_active_rule()
            weights = FilmModelWeights()
            plan = PartitionPlan(batch_size=batch_size, num_shards=4, pad_to_batch=True)
            tracemalloc.start()
            t0 = time.perf_counter()
            norm = self.normalizer.normalize_batch(self.partitioner.partition_batch("bench", dataset, plan), rule)
            latencies: List[float] = []
            bundles = []
            for shard in norm.shards:
                for mb in shard.microbatches:
                    m0 = time.perf_counter()
                    bundles.append(self.merger.compute_single_microbatch_bundle(mb, rule.version_id, weights))
                    latencies.append((time.perf_counter() - m0) * 1000.0)
            self.merger.merge_bundles(bundles)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            latencies.sort()
            p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else 0.0
            return elapsed_ms, p95, peak_bytes / 1024.0

        base_ms, p95_ms, peak_kb = _measure(items)
        half_ms, _, _ = _measure(max(64, items // 2))
        return ScalingBenchmarkReport(items, batch_size, base_ms, items / max(1e-6, base_ms / 1000.0), p95_ms, peak_kb, base_ms / max(0.001, half_ms))
