"""Dedicated unit tests for filature_shard_sum Decimal reduction, retraction, and bounded window."""

from __future__ import annotations

import random
import unittest

from cocoon_reel_accum.filature_shard_sum import (
    FilatureShardSumService,
    ShardAccumulator,
    ShardContribution,
)
from cocoon_reel_accum.slub_outlier_guard import GuardedBatch, GuardedSample


class TestFilatureShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FilatureShardSumService(max_history_shards=4)
        self.weights = (0.12, -0.05, 0.03)

    def _gs(self, sid: str, nt: float, ns: float, err: float, rw: float = 0.9, active: bool = True, out: bool = False) -> GuardedSample:
        return GuardedSample(
            sample_id=sid,
            basin_id="b1",
            position_id="p1",
            event_ts_ms=1000,
            sample_seq=1,
            active_mask=active,
            is_outlier=out,
            isolation_reason="clean" if (active and not out) else "isolated",
            norm_tension=nt,
            norm_sericin=ns,
            denier_error=err,
            effective_slub_score=0.5,
            reliability_weight=rw if (active and not out) else 0.0,
            attention_share=0.25,
        )

    def _gbatch(self, bid: str, samples: list[GuardedSample], epoch: int = 1) -> GuardedBatch:
        clean = sum(1 for s in samples if s.active_mask and not s.is_outlier)
        out = sum(1 for s in samples if s.active_mask and s.is_outlier)
        masked = sum(1 for s in samples if not s.active_mask)
        return GuardedBatch(
            batch_id=bid,
            epoch_version=epoch,
            samples=tuple(samples),
            isolated_sample_ids=tuple(s.sample_id for s in samples if s.is_outlier),
            flagged_positions=(),
            active_clean_count=clean,
            outlier_count=out,
            masked_count=masked,
            attention_sum=1.0 if clean else 0.0,
            slot_offsets=(0, len(samples)),
        )

    def test_single_micro_full_and_shuffled_reduction_exact_equivalence(self) -> None:
        samples = [
            self._gs(f"s{i}", (i - 5) * 0.31, (i % 3 - 1) * 0.42, (i % 4 - 1.5) * 0.7, 0.8 + (i % 3) * 0.05)
            for i in range(12)
        ]
        full_c = self.svc.compute_contribution(self._gbatch("full", samples), self.weights)
        full_acc = self.svc.add_contribution(ShardAccumulator.empty(1), full_c, retain=False)

        single_acc = ShardAccumulator.empty(1)
        for s in samples:
            c = self.svc.compute_contribution(self._gbatch(s.sample_id, [s]), self.weights)
            single_acc = self.svc.add_contribution(single_acc, c, retain=False)

        rng = random.Random(11)
        shuffled = list(samples)
        rng.shuffle(shuffled)
        micro_acc = ShardAccumulator.empty(1)
        for i in range(0, len(shuffled), 3):
            c = self.svc.compute_contribution(self._gbatch(f"m{i}", shuffled[i : i + 3]), self.weights)
            micro_acc = self.svc.add_contribution(micro_acc, c, retain=False)

        self.assertEqual(full_acc.grad_tension, single_acc.grad_tension)
        self.assertEqual(full_acc.grad_sericin, micro_acc.grad_sericin)
        self.assertEqual(full_acc.grad_bias, single_acc.grad_bias)
        self.assertTrue(self.svc.compare_accumulators(full_acc, micro_acc).reconciled)

    def test_multi_shard_merge_equals_full_reduction(self) -> None:
        samples = [self._gs(f"k{i}", i * 0.25, -i * 0.1, 0.5 - i * 0.15) for i in range(8)]
        c_all = self.svc.compute_contribution(self._gbatch("all", samples), self.weights)
        acc_all = self.svc.add_contribution(ShardAccumulator.empty(1), c_all, retain=False)

        acc_a = self.svc.add_contribution(
            ShardAccumulator.empty(1),
            self.svc.compute_contribution(self._gbatch("a", samples[:3]), self.weights),
            retain=False,
        )
        acc_b = self.svc.add_contribution(
            ShardAccumulator.empty(1),
            self.svc.compute_contribution(self._gbatch("b", samples[3:]), self.weights),
            retain=False,
        )
        merged = self.svc.merge_accumulators(acc_a, acc_b)
        rep = self.svc.compare_accumulators(acc_all, merged)
        self.assertTrue(rep.reconciled)
        self.assertEqual(rep.max_abs_delta, 0.0)

    def test_retract_contribution_restores_exact_prior_totals(self) -> None:
        s_a = [self._gs("a1", 0.5, 0.2, 0.8), self._gs("a2", -0.4, 0.1, -0.3)]
        s_b = [self._gs("b1", 1.1, -0.6, 1.4), self._gs("b2", 0.9, 0.3, 0.2)]
        ca = self.svc.compute_contribution(self._gbatch("sa", s_a), self.weights)
        cb = self.svc.compute_contribution(self._gbatch("sb", s_b), self.weights)

        acc_only_a = self.svc.add_contribution(ShardAccumulator.empty(1), ca, retain=False)
        acc_both = self.svc.add_contribution(acc_only_a, cb, retain=True)
        acc_after = self.svc.retract_contribution(acc_both, cb)

        self.assertEqual(acc_after.clean_count, acc_only_a.clean_count)
        self.assertEqual(acc_after.grad_tension, acc_only_a.grad_tension)
        self.assertEqual(acc_after.weight_mass, acc_only_a.weight_mass)
        self.assertEqual(acc_after.retracted_count, 1)

    def test_bounded_history_window_evicts_oldest_shards(self) -> None:
        acc = ShardAccumulator.empty(1)
        for i in range(10):
            c = self.svc.compute_contribution(
                self._gbatch(f"sh-{i}", [self._gs(f"x{i}", 0.2, 0.1, 0.3)]),
                self.weights,
            )
            acc = self.svc.add_contribution(acc, c, retain=True)
        self.assertEqual(self.svc.retained_history_size, 4)
        self.assertIsNone(self.svc.get_retained_shard("sh-0"))
        self.assertIsNotNone(self.svc.get_retained_shard("sh-9"))

    def test_masked_and_outlier_samples_produce_zero_gradient(self) -> None:
        batch = self._gbatch("zero", [
            self._gs("m1", 5.0, 5.0, 5.0, active=False),
            self._gs("o1", 5.0, 5.0, 5.0, active=True, out=True),
        ])
        contrib = self.svc.compute_contribution(batch, self.weights)
        self.assertEqual(contrib.clean_count, 0)
        self.assertEqual(contrib.as_mean_gradients(), (0.0, 0.0, 0.0))
        self.assertEqual(contrib.mean_loss(), 0.0)

    def test_storage_dict_roundtrip_preserves_exact_decimal(self) -> None:
        contrib = self.svc.compute_contribution(
            self._gbatch("rt", [self._gs("r1", 0.73, -0.29, 1.15)]),
            self.weights,
        )
        restored = ShardContribution.from_storage_dict(contrib.to_storage_dict())
        self.assertEqual(restored.weight_mass, contrib.weight_mass)
        self.assertEqual(restored.grad_tension, contrib.grad_tension)
        self.assertEqual(restored.grad_sericin, contrib.grad_sericin)
        self.assertEqual(restored.grad_bias, contrib.grad_bias)

    def test_epoch_mismatch_rejected_in_add_merge_and_retract(self) -> None:
        c2 = self.svc.compute_contribution(self._gbatch("e2", [self._gs("x", 0.1, 0.1, 0.1)], epoch=2), self.weights)
        acc1 = ShardAccumulator.empty(1)
        with self.assertRaises(ValueError):
            self.svc.add_contribution(acc1, c2)
        with self.assertRaises(ValueError):
            self.svc.merge_accumulators(acc1, ShardAccumulator.empty(2))
        with self.assertRaises(ValueError):
            self.svc.retract_contribution(acc1, c2)


if __name__ == "__main__":
    unittest.main()
