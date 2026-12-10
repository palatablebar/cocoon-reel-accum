"""Five-mode batch parity verifier and tracemalloc streaming memory benchmark service."""

from __future__ import annotations

import random
import time
import tracemalloc
from dataclasses import replace
from typing import Sequence

from cocoon_reel_accum.basin_batch_feed import (
    BasinBatchFeedService,
    FeedPolicy,
    ReelSample,
    generate_synthetic_samples,
)
from cocoon_reel_accum.denier_weight_step import DenierWeightStepService
from cocoon_reel_accum.filature_shard_sum import FilatureShardSumService, ShardAccumulator
from cocoon_reel_accum.reel_epoch_ledger import EpochSpec
from cocoon_reel_accum.sericin_mask_norm import NormPolicy, SericinMaskNormService
from cocoon_reel_accum.slub_outlier_guard import SlubGuardPolicy, SlubOutlierGuardService

from .models import FiveModeParityReport, MemoryBenchReport, ModeOutcome


def _policies_for_epoch(epoch: EpochSpec) -> tuple[FeedPolicy, NormPolicy, SlubGuardPolicy]:
    return (
        FeedPolicy(watermark_ts_ms=epoch.watermark_ts_ms, sentinel_floor=epoch.sentinel_floor),
        NormPolicy(
            epoch_version=epoch.epoch_version,
            tension_anchor=epoch.tension_anchor,
            tension_scale=epoch.tension_scale,
            sericin_anchor=epoch.sericin_anchor,
            sericin_scale=epoch.sericin_scale,
            use_epoch_anchor=True,
        ),
        SlubGuardPolicy(
            epoch_version=epoch.epoch_version,
            slub_threshold=epoch.slub_threshold,
            temp_scale=epoch.temp_scale,
        ),
    )


class ReelEquivBenchService:
    """Verifies five-mode numerical parity and measures streaming throughput and memory scaling."""

    def __init__(self) -> None:
        self._feed = BasinBatchFeedService()
        self._norm = SericinMaskNormService()
        self._guard = SlubOutlierGuardService()
        self._reducer = FilatureShardSumService(max_history_shards=64)
        self._stepper = DenierWeightStepService()

    def _reduce_stream(
        self,
        samples: Sequence[ReelSample],
        epoch: EpochSpec,
        chunk_size: int | None = None,
        shard_by_position: bool = False,
    ) -> tuple[ShardAccumulator, tuple[float, float, float]]:
        feed_pol, norm_pol, slub_pol = _policies_for_epoch(epoch)
        acc = ShardAccumulator.empty(epoch.epoch_version)
        reducer = FilatureShardSumService(max_history_shards=64)

        if shard_by_position:
            full_feed = self._feed.ingest_batch(samples, feed_pol, epoch.epoch_version, "sharded")
            shards = self._feed.split_by_position(full_feed)
            for pos_id in sorted(shards.keys()):
                guard_b = self._guard.evaluate_batch(self._norm.normalize_batch(shards[pos_id], norm_pol), slub_pol)
                contrib = reducer.compute_contribution(guard_b, epoch.anchor_weights, f"pos-{pos_id}")
                part = reducer.add_contribution(ShardAccumulator.empty(epoch.epoch_version), contrib, retain=False)
                acc = reducer.merge_accumulators(acc, part)
        else:
            step = len(samples) if not chunk_size or chunk_size <= 0 else chunk_size
            for idx in range(0, len(samples), step):
                feed_b = self._feed.ingest_batch(samples[idx : idx + step], feed_pol, epoch.epoch_version, f"c-{idx}")
                guard_b = self._guard.evaluate_batch(self._norm.normalize_batch(feed_b, norm_pol), slub_pol)
                contrib = reducer.compute_contribution(guard_b, epoch.anchor_weights, f"c-{idx}")
                acc = reducer.add_contribution(acc, contrib, retain=False)

        next_state, _ = self._stepper.recompute_from_anchor(epoch, acc)
        return acc, next_state.weights

    def _delta_vs_ref(
        self,
        ref_acc: ShardAccumulator,
        ref_w: tuple[float, float, float],
        cand_acc: ShardAccumulator,
        cand_w: tuple[float, float, float],
    ) -> float:
        rep = self._reducer.compare_accumulators(ref_acc, cand_acc, tolerance=0.0)
        return max(rep.max_abs_delta, self._stepper.max_weight_delta(ref_w, cand_w))

    def verify_five_mode_parity(
        self,
        samples: Sequence[ReelSample],
        epoch: EpochSpec,
        tolerance: float = 1e-12,
        seed: int = 7,
    ) -> FiveModeParityReport:
        """Compare full, single, micro-batch, shuffled, and sharded runs plus padding/offset invariance."""
        ref_acc, ref_w = self._reduce_stream(samples, epoch, chunk_size=None)
        shuffled = list(samples)
        random.Random(seed).shuffle(shuffled)

        mode_specs = [
            ("full_batch", ref_acc, ref_w),
            ("single_record", *self._reduce_stream(samples, epoch, chunk_size=1)),
            ("micro_batch_4", *self._reduce_stream(samples, epoch, chunk_size=4)),
            ("shuffled_order", *self._reduce_stream(shuffled, epoch, chunk_size=5)),
            ("position_sharded", *self._reduce_stream(samples, epoch, shard_by_position=True)),
        ]

        outcomes: list[ModeOutcome] = []
        max_delta = 0.0
        for name, acc, weights in mode_specs:
            delta = 0.0 if name == "full_batch" else self._delta_vs_ref(ref_acc, ref_w, acc, weights)
            max_delta = max(max_delta, delta)
            outcomes.append(
                ModeOutcome(name, acc.clean_count, acc.mean_gradients(), acc.mean_loss(), weights, delta)
            )

        padded = list(samples) + [
            ReelSample(
                f"pad-{i}", "basin-pad", "pos-pad", epoch.watermark_ts_ms - 10, 99900 + i,
                -9999.0 if i % 2 == 0 else None, None, 0.0, 0.0,
                filament_broken=(i % 3 == 0), is_padding=(i % 2 == 0),
            )
            for i in range(6)
        ]
        pad_acc, pad_w = self._reduce_stream(padded, epoch, chunk_size=4)
        pad_delta = self._delta_vs_ref(ref_acc, ref_w, pad_acc, pad_w)

        shift = 10_000_000.0
        quant_base = [
            replace(
                s,
                tension_cn=None if s.tension_cn is None or s.tension_cn <= epoch.sentinel_floor else round(s.tension_cn * 16.0) / 16.0,
            )
            for s in samples
        ]
        qref_acc, qref_w = self._reduce_stream(quant_base, epoch, chunk_size=4)
        shifted_samples = [
            replace(s, tension_cn=None if s.tension_cn is None else s.tension_cn + shift)
            for s in quant_base
        ]
        shifted_epoch = replace(epoch, tension_anchor=epoch.tension_anchor + shift)
        shift_acc, shift_w = self._reduce_stream(shifted_samples, shifted_epoch, chunk_size=4)
        offset_delta = self._delta_vs_ref(qref_acc, qref_w, shift_acc, shift_w)

        all_ok = (
            max_delta <= tolerance
            and pad_delta <= tolerance
            and offset_delta <= max(tolerance, 1e-10)
            and all(m.clean_count == ref_acc.clean_count for m in outcomes)
        )
        return FiveModeParityReport(
            epoch.epoch_version, tolerance, all_ok, max_delta, pad_delta, offset_delta, tuple(outcomes)
        )

    def _run_mem_pass(
        self,
        items: int,
        batches: int,
        max_history_shards: int,
    ) -> tuple[float, list[float], float, int]:
        epoch = EpochSpec(epoch_version=1, revision=1, watermark_ts_ms=1_700_000_000_000)
        feed_pol, norm_pol, slub_pol = _policies_for_epoch(epoch)
        per_batch = max(1, items // max(1, batches))
        reducer = FilatureShardSumService(max_history_shards=max_history_shards)
        acc = ShardAccumulator.empty(1)
        latencies_ms: list[float] = []

        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for b_idx in range(batches):
                batch_samples = generate_synthetic_samples(
                    count=per_batch, seed=100 + b_idx, watermark_ts_ms=epoch.watermark_ts_ms, include_faults=True
                )
                b_t0 = time.perf_counter()
                feed_b = self._feed.ingest_batch(batch_samples, feed_pol, 1, f"bench-{b_idx}")
                guard_b = self._guard.evaluate_batch(self._norm.normalize_batch(feed_b, norm_pol), slub_pol)
                contrib = reducer.compute_contribution(guard_b, epoch.anchor_weights, f"bench-{b_idx}")
                acc = reducer.add_contribution(acc, contrib, retain=True)
                latencies_ms.append((time.perf_counter() - b_t0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        return elapsed_ms, latencies_ms, peak_bytes / 1024.0, reducer.retained_history_size

    def run_streaming_benchmark(
        self,
        items: int = 600,
        batches: int = 12,
        max_history_shards: int = 32,
    ) -> MemoryBenchReport:
        """Benchmark throughput, P95 latency, and bounded O(N) streaming memory scaling."""
        safe_items, safe_batches = max(24, items), max(4, batches)
        elapsed_ms, latencies, peak_1x, retained_1x = self._run_mem_pass(safe_items, safe_batches, max_history_shards)
        _, _, peak_2x, retained_2x = self._run_mem_pass(safe_items * 2, safe_batches * 2, max_history_shards)

        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
        p95_ms = sorted_lat[p95_idx] if sorted_lat else 0.0
        sps = (safe_items / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0
        ratio = (peak_2x / peak_1x) if peak_1x > 0.0 else 1.0
        linear_ok = (retained_2x <= max_history_shards) and (ratio <= 2.6)

        return MemoryBenchReport(
            safe_items, safe_batches, elapsed_ms, sps, p95_ms, peak_1x, peak_2x,
            ratio, max(retained_1x, retained_2x), linear_ok,
        )
