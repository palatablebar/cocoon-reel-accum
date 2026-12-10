"""Dedicated unit tests for slub_outlier_guard impulse isolation and stable weighting."""

from __future__ import annotations

import math
import unittest

from cocoon_reel_accum.sericin_mask_norm import FeatureMomentStats, NormalizedBatch, NormalizedSample
from cocoon_reel_accum.slub_outlier_guard import (
    SlubGuardPolicy,
    SlubOutlierGuardService,
    compute_stable_weights,
    safe_logistic,
)
from decimal import Decimal


class TestSlubOutlierGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SlubOutlierGuardService()

    def _batch(self, samples: list[NormalizedSample], epoch: int = 1) -> NormalizedBatch:
        empty = FeatureMomentStats(0, Decimal("0"), Decimal("0"), Decimal("0"), True)
        active = sum(1 for s in samples if s.active_mask)
        return NormalizedBatch(
            batch_id="gb1",
            epoch_version=epoch,
            samples=tuple(samples),
            tension_stats=empty,
            sericin_stats=empty,
            active_count=active,
            masked_count=len(samples) - active,
            slot_offsets=(0, len(samples)),
            empty_bucket_guarded=(active == 0),
        )

    def _ns(self, sid: str, pos: str = "pos-A", slub: float = 0.5, nt: float = 0.3, active: bool = True) -> NormalizedSample:
        return NormalizedSample(
            sample_id=sid,
            basin_id="b1",
            position_id=pos,
            event_ts_ms=1000,
            sample_seq=1,
            active_mask=active,
            mask_reason="active" if active else "padding",
            norm_tension=nt,
            norm_sericin=0.1,
            denier_error=0.2,
            slub_score=slub,
        )

    def test_extreme_positive_and_negative_logits_no_overflow_or_underflow(self) -> None:
        huge = compute_stable_weights([1_000_000.0, 999_999.0, 999_998.0], temperature=1.0)
        tiny = compute_stable_weights([-1_000_000.0, -1_000_002.0, -1_000_005.0], temperature=0.5)
        self.assertAlmostEqual(sum(huge), 1.0, places=12)
        self.assertAlmostEqual(sum(tiny), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in huge))
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in tiny))

    def test_safe_logistic_handles_extreme_magnitudes_and_nan(self) -> None:
        self.assertAlmostEqual(safe_logistic(1e9), 1.0, places=12)
        self.assertGreaterEqual(safe_logistic(-1e9, floor=1e-6), 1e-6)
        self.assertEqual(safe_logistic(math.nan, floor=1e-6), 1e-6)

    def test_slub_impulse_outliers_isolated_with_zero_weight(self) -> None:
        nb = self._batch([
            self._ns("clean1", slub=0.8),
            self._ns("clean2", slub=1.2),
            self._ns("spike", slub=19.5),
        ])
        pol = SlubGuardPolicy(epoch_version=1, slub_threshold=8.0)
        gb = self.svc.evaluate_batch(nb, pol)
        self.assertEqual(gb.active_clean_count, 2)
        self.assertEqual(gb.outlier_count, 1)
        self.assertEqual(gb.isolated_sample_ids, ("spike",))
        by_id = {s.sample_id: s for s in gb.samples}
        self.assertEqual(by_id["spike"].reliability_weight, 0.0)
        self.assertGreater(by_id["clean1"].reliability_weight, 0.5)

    def test_tension_excursion_triggers_isolation(self) -> None:
        nb = self._batch([self._ns("excursion", slub=0.2, nt=9.5)])
        pol = SlubGuardPolicy(epoch_version=1, slub_threshold=8.0, tension_residual_cap=6.0)
        gb = self.svc.evaluate_batch(nb, pol)
        self.assertEqual(gb.outlier_count, 1)
        self.assertEqual(gb.samples[0].isolation_reason, "tension_excursion_outlier")

    def test_position_shard_quarantine_isolates_faulty_position(self) -> None:
        nb = self._batch([
            self._ns("bad1", pos="pos-X", slub=22.0),
            self._ns("bad2", pos="pos-X", slub=20.0),
            self._ns("bad3", pos="pos-X", slub=1.0),
            self._ns("ok1", pos="pos-Y", slub=0.5),
        ])
        pol = SlubGuardPolicy(
            epoch_version=1,
            shard_outlier_ratio_limit=0.6,
            quarantine_whole_position=True,
        )
        gb = self.svc.evaluate_batch(nb, pol)
        self.assertEqual(gb.flagged_positions, ("pos-X",))
        self.assertEqual(gb.active_clean_count, 1)
        self.assertEqual(gb.outlier_count, 3)

    def test_masked_items_stay_zero_weight_and_attention_sums_to_one(self) -> None:
        nb = self._batch([
            self._ns("c1", slub=0.4, active=True),
            self._ns("c2", slub=1.1, active=True),
            self._ns("pad", slub=99.0, active=False),
        ])
        gb = self.svc.evaluate_batch(nb, SlubGuardPolicy(epoch_version=1))
        self.assertEqual(gb.masked_count, 1)
        self.assertAlmostEqual(gb.attention_sum, 1.0, places=12)
        self.assertEqual(gb.samples[2].reliability_weight, 0.0)

    def test_epoch_mismatch_and_invalid_policy_rejected(self) -> None:
        nb = self._batch([self._ns("c1")], epoch=1)
        with self.assertRaises(ValueError):
            self.svc.evaluate_batch(nb, SlubGuardPolicy(epoch_version=2))
        with self.assertRaises(ValueError):
            SlubGuardPolicy(epoch_version=1, temp_scale=0.0)


if __name__ == "__main__":
    unittest.main()
