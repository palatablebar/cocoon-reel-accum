"""Dedicated unit tests for sericin_mask_norm shifted moments and mask zero-contribution."""

from __future__ import annotations

import unittest

from cocoon_reel_accum.basin_batch_feed import BasinBatchFeedService, FeedPolicy, ReelSample
from cocoon_reel_accum.sericin_mask_norm import NormPolicy, SericinMaskNormService


class TestSericinMaskNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = BasinBatchFeedService()
        self.norm = SericinMaskNormService()
        self.fpol = FeedPolicy(watermark_ts_ms=50_000)

    def _make(self, sid: str, tension: float | None, sericin: float | None = 0.24, **kw: object) -> ReelSample:
        return ReelSample(
            sample_id=sid,
            basin_id="b1",
            position_id="p1",
            event_ts_ms=40_000,
            sample_seq=int(kw.pop("sample_seq", 1)),
            tension_cn=tension,
            sericin_ratio=sericin,
            denier_error=float(kw.pop("denier_error", 0.5)),
            slub_score=0.2,
            filament_broken=bool(kw.pop("filament_broken", False)),
            is_padding=bool(kw.pop("is_padding", False)),
        )

    def test_large_offset_shifted_stats_no_catastrophic_cancellation(self) -> None:
        base_vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        shifted_vals = [100_000_000.0 + v for v in base_vals]
        s_base = self.norm.compute_shifted_stats(base_vals)
        s_shift = self.norm.compute_shifted_stats(shifted_vals)
        self.assertAlmostEqual(float(s_base.variance_decimal()), float(s_shift.variance_decimal()), places=12)
        self.assertAlmostEqual(float(s_shift.mean_decimal()) - 100_000_000.0, 3.0, places=12)

    def test_merge_shifted_stats_matches_full_batch_exactly(self) -> None:
        vals = [10_000_000.0 + i * 0.37 for i in range(12)]
        full = self.norm.compute_shifted_stats(vals)
        left = self.norm.compute_shifted_stats(vals[:5])
        right = self.norm.compute_shifted_stats(vals[5:])
        merged = self.norm.merge_shifted_stats(left, right)
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(float(merged.mean_decimal()), float(full.mean_decimal()), places=12)
        self.assertAlmostEqual(float(merged.variance_decimal()), float(full.variance_decimal()), places=12)

    def test_zero_variance_bucket_is_guarded_without_nan(self) -> None:
        samples = [
            self._make("a", 500_000.0, 0.25, sample_seq=1),
            self._make("b", 500_000.0, 0.25, sample_seq=2),
            self._make("c", 500_000.0, 0.25, sample_seq=3),
        ]
        fb = self.feed.ingest_batch(samples, self.fpol, epoch_version=1, batch_id="const")
        pol = NormPolicy(epoch_version=1, use_epoch_anchor=False)
        nb = self.norm.normalize_batch(fb, pol)
        self.assertTrue(nb.tension_stats.zero_variance_guarded)
        self.assertTrue(nb.sericin_stats.zero_variance_guarded)
        for item in nb.samples:
            self.assertEqual(item.norm_tension, 0.0)
            self.assertEqual(item.norm_sericin, 0.0)

    def test_empty_or_all_masked_bucket_is_guarded(self) -> None:
        samples = [
            self._make("pad", -9999.0, None, is_padding=True, sample_seq=1),
            self._make("brk", 1_000_018.0, 0.24, filament_broken=True, sample_seq=2),
        ]
        fb = self.feed.ingest_batch(samples, self.fpol, epoch_version=1, batch_id="empty")
        nb = self.norm.normalize_batch(fb, NormPolicy(epoch_version=1))
        self.assertTrue(nb.empty_bucket_guarded)
        self.assertEqual(nb.active_count, 0)
        self.assertEqual(nb.masked_count, 2)
        self.assertTrue(all(s.norm_tension == 0.0 and not s.active_mask for s in nb.samples))

    def test_masked_and_sentinel_samples_contribute_zero_to_moments(self) -> None:
        clean = [
            self._make("c1", 1_000_016.0, 0.22, sample_seq=1),
            self._make("c2", 1_000_020.0, 0.26, sample_seq=2),
            self._make("c3", 1_000_024.0, 0.28, sample_seq=3),
        ]
        dirty = clean + [
            self._make("p1", -9999.0, 999.0, is_padding=True, sample_seq=4),
            self._make("b1", 1_999_999.0, 0.99, filament_broken=True, sample_seq=5),
            self._make("n1", None, 0.25, sample_seq=6),
        ]
        pol = NormPolicy(epoch_version=1, use_epoch_anchor=False)
        n_clean = self.norm.normalize_batch(self.feed.ingest_batch(clean, self.fpol, 1, "c"), pol)
        n_dirty = self.norm.normalize_batch(self.feed.ingest_batch(dirty, self.fpol, 1, "d"), pol)
        self.assertEqual(n_clean.tension_stats.count, n_dirty.tension_stats.count)
        self.assertAlmostEqual(
            float(n_clean.tension_stats.variance_decimal()),
            float(n_dirty.tension_stats.variance_decimal()),
            places=12,
        )
        active_dirty = [s.norm_tension for s in n_dirty.samples if s.active_mask]
        active_clean = [s.norm_tension for s in n_clean.samples if s.active_mask]
        for a, b in zip(active_clean, active_dirty):
            self.assertAlmostEqual(a, b, places=12)

    def test_epoch_anchor_mode_matches_across_batch_splits(self) -> None:
        samples = [
            self._make("x1", 1_000_017.0, 0.22, sample_seq=1),
            self._make("x2", 1_000_021.0, 0.27, sample_seq=2),
        ]
        pol = NormPolicy(epoch_version=2, use_epoch_anchor=True)
        full = self.norm.normalize_batch(self.feed.ingest_batch(samples, self.fpol, 2, "f"), pol)
        single_a = self.norm.normalize_batch(self.feed.ingest_batch([samples[0]], self.fpol, 2, "a"), pol)
        self.assertAlmostEqual(full.samples[0].norm_tension, single_a.samples[0].norm_tension, places=14)

    def test_epoch_mismatch_raises_value_error(self) -> None:
        fb = self.feed.ingest_batch([self._make("x1", 1_000_018.0)], self.fpol, epoch_version=1, batch_id="e1")
        with self.assertRaises(ValueError):
            self.norm.normalize_batch(fb, NormPolicy(epoch_version=2))


if __name__ == "__main__":
    unittest.main()
