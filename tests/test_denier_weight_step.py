"""Dedicated unit tests for denier_weight_step gradient clipping, decay, and epoch isolation."""

from __future__ import annotations

import math
import unittest

from cocoon_reel_accum.denier_weight_step import (
    DenierWeightStepService,
    ModelStepState,
    StepPolicy,
    clip_gradient_vector,
)
from cocoon_reel_accum.filature_shard_sum import ShardAccumulator, quantize_decimal
from cocoon_reel_accum.reel_epoch_ledger import EpochSpec


class TestDenierWeightStep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = DenierWeightStepService()
        self.epoch = EpochSpec(
            epoch_version=1,
            revision=1,
            watermark_ts_ms=10_000,
            learning_rate=0.1,
            weight_decay=0.02,
            grad_clip_norm=1.0,
            anchor_weights=(0.5, -0.25, 0.1),
            current_weights=(0.5, -0.25, 0.1),
        )

    def _acc(self, epoch: int, g0: float, g1: float, g2: float, clean: int = 4) -> ShardAccumulator:
        return ShardAccumulator(
            epoch_version=epoch,
            shard_count=1,
            retracted_count=0,
            clean_count=clean,
            outlier_count=0,
            masked_count=0,
            weight_mass=quantize_decimal(1.0),
            grad_tension=quantize_decimal(g0),
            grad_sericin=quantize_decimal(g1),
            grad_bias=quantize_decimal(g2),
            weighted_loss=quantize_decimal(0.25),
        )

    def test_gradient_clipping_caps_l2_norm_exactly(self) -> None:
        clipped, norm, was_clipped = clip_gradient_vector((3.0, 4.0, 0.0), max_norm=2.5)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(norm, 5.0, places=12)
        self.assertAlmostEqual(math.sqrt(sum(c * c for c in clipped)), 2.5, places=12)

    def test_clip_rejects_non_finite_gradient(self) -> None:
        with self.assertRaises(ValueError):
            clip_gradient_vector((math.nan, 0.1, 0.0), max_norm=1.0)
        with self.assertRaises(ValueError):
            clip_gradient_vector((0.1, math.inf, 0.0), max_norm=1.0)

    def test_decayed_step_applies_weight_decay_only_to_feature_weights(self) -> None:
        state = self.svc.state_from_epoch(self.epoch)
        policy = self.svc.policy_from_epoch(self.epoch)
        acc = self._acc(epoch=1, g0=0.4, g1=-0.2, g2=0.1)
        next_state, res = self.svc.apply_accumulated_step(state, acc, policy)

        self.assertFalse(res.was_clipped)
        self.assertFalse(res.skipped_empty)
        self.assertAlmostEqual(next_state.weights[0], 0.5 * (1.0 - 0.002) - 0.1 * 0.4, places=12)
        self.assertAlmostEqual(next_state.weights[1], -0.25 * (1.0 - 0.002) - 0.1 * (-0.2), places=12)
        self.assertAlmostEqual(next_state.weights[2], 0.1 - 0.1 * 0.1, places=12)

    def test_empty_accumulator_skips_update_without_decay_drift(self) -> None:
        state = self.svc.state_from_epoch(self.epoch)
        policy = self.svc.policy_from_epoch(self.epoch)
        next_state, res = self.svc.apply_accumulated_step(state, ShardAccumulator.empty(1), policy)
        self.assertTrue(res.skipped_empty)
        self.assertEqual(next_state.weights, state.weights)
        self.assertEqual(next_state.step_count, 0)

    def test_stale_epoch_accumulator_is_rejected(self) -> None:
        state = self.svc.state_from_epoch(self.epoch)
        policy = self.svc.policy_from_epoch(self.epoch)
        stale_acc = self._acc(epoch=2, g0=0.2, g1=0.2, g2=0.2)
        with self.assertRaises(ValueError):
            self.svc.apply_accumulated_step(state, stale_acc, policy)

    def test_stale_state_epoch_is_rejected(self) -> None:
        wrong_state = ModelStepState(epoch_version=9, anchor_weights=(0.0, 0.0, 0.0), weights=(0.0, 0.0, 0.0))
        policy = StepPolicy(epoch_version=1)
        with self.assertRaises(ValueError):
            self.svc.apply_accumulated_step(wrong_state, self._acc(1, 0.1, 0.1, 0.1), policy)

    def test_recompute_from_anchor_is_deterministic_after_reset(self) -> None:
        acc = self._acc(epoch=1, g0=2.0, g1=2.0, g2=1.0)
        s1, r1 = self.svc.recompute_from_anchor(self.epoch, acc)
        s2, r2 = self.svc.recompute_from_anchor(self.epoch, acc)
        self.assertTrue(r1.was_clipped)
        self.assertEqual(self.svc.max_weight_delta(s1.weights, s2.weights), 0.0)
        self.assertEqual(r1.to_dict()["new_weights"], r2.to_dict()["new_weights"])


if __name__ == "__main__":
    unittest.main()
