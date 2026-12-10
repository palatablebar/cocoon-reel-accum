"""Dedicated unit tests for reel_equiv_bench five-mode parity and streaming memory probe."""

from __future__ import annotations

import unittest

from cocoon_reel_accum.basin_batch_feed import generate_synthetic_samples
from cocoon_reel_accum.reel_epoch_ledger import EpochSpec
from cocoon_reel_accum.reel_equiv_bench import ReelEquivBenchService


class TestReelEquivBench(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = ReelEquivBenchService()
        self.epoch = EpochSpec(
            epoch_version=1,
            revision=1,
            watermark_ts_ms=1_700_000_000_000,
        )

    def test_five_mode_parity_holds_below_1e_12_with_faults(self) -> None:
        samples = generate_synthetic_samples(count=36, seed=19, include_faults=True)
        report = self.bench.verify_five_mode_parity(samples, self.epoch, tolerance=1e-12, seed=19)
        self.assertTrue(report.all_equivalent)
        self.assertLessEqual(report.max_abs_delta, 1e-12)
        self.assertEqual(len(report.modes), 5)

    def test_padding_and_broken_end_injection_preserves_zero_delta(self) -> None:
        samples = generate_synthetic_samples(count=24, seed=5, include_faults=False)
        report = self.bench.verify_five_mode_parity(samples, self.epoch, tolerance=1e-12, seed=5)
        self.assertLessEqual(report.padding_invariant_delta, 1e-12)

    def test_large_baseline_offset_shift_preserves_precision(self) -> None:
        samples = generate_synthetic_samples(count=24, seed=8, base_offset=5_000_000.0, include_faults=True)
        shifted_epoch = EpochSpec(
            epoch_version=1,
            revision=1,
            watermark_ts_ms=1_700_000_000_000,
            tension_anchor=5_000_018.5,
        )
        report = self.bench.verify_five_mode_parity(samples, shifted_epoch, tolerance=1e-12, seed=8)
        self.assertTrue(report.all_equivalent)
        self.assertLessEqual(report.offset_invariant_delta, 1e-10)

    def test_all_five_modes_report_identical_clean_counts(self) -> None:
        samples = generate_synthetic_samples(count=30, seed=13, include_faults=True)
        report = self.bench.verify_five_mode_parity(samples, self.epoch, seed=13)
        counts = {m.clean_count for m in report.modes}
        self.assertEqual(len(counts), 1)
        self.assertGreater(next(iter(counts)), 0)

    def test_streaming_benchmark_reports_bounded_history_and_linear_memory(self) -> None:
        mem_rep = self.bench.run_streaming_benchmark(items=160, batches=10, max_history_shards=6)
        self.assertTrue(mem_rep.linear_memory_ok)
        self.assertLessEqual(mem_rep.retained_shards, 6)
        self.assertGreater(mem_rep.samples_per_sec, 0.0)
        self.assertGreaterEqual(mem_rep.p95_latency_ms, 0.0)

    def test_report_serialization_contains_expected_keys(self) -> None:
        samples = generate_synthetic_samples(count=16, seed=3, include_faults=True)
        parity_dict = self.bench.verify_five_mode_parity(samples, self.epoch).to_dict()
        self.assertIn("all_equivalent", parity_dict)
        self.assertIn("modes", parity_dict)
        bench_dict = self.bench.run_streaming_benchmark(items=80, batches=4, max_history_shards=4).to_dict()
        self.assertIn("memory_growth_ratio", bench_dict)
        self.assertIn("peak_mem_kib", bench_dict)


if __name__ == "__main__":
    unittest.main()
