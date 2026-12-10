"""Dedicated unit tests for basin_batch_feed watermark gating, masking, and canonical order."""

from __future__ import annotations

import math
import unittest

from cocoon_reel_accum.basin_batch_feed import (
    BasinBatchFeedService,
    FeedPolicy,
    ReelSample,
    generate_synthetic_samples,
    is_valid_scalar,
)


class TestBasinBatchFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BasinBatchFeedService()
        self.policy = FeedPolicy(watermark_ts_ms=10_000, sentinel_floor=-9000.0)

    def _sample(self, sid: str, ts: int = 9_500, **overrides: object) -> ReelSample:
        base = {
            "sample_id": sid,
            "basin_id": "basin-01",
            "position_id": "pos-A",
            "event_ts_ms": ts,
            "sample_seq": 1,
            "tension_cn": 1_000_020.0,
            "sericin_ratio": 0.25,
            "denier_error": 0.4,
            "slub_score": 0.5,
            "filament_broken": False,
            "is_padding": False,
        }
        base.update(overrides)
        return ReelSample(**base)  # type: ignore[arg-type]

    def test_causal_watermark_quarantines_future_samples(self) -> None:
        items = [
            self._sample("past", ts=9_999),
            self._sample("edge", ts=10_000),
            self._sample("future", ts=10_001),
        ]
        batch = self.svc.ingest_batch(items, self.policy, epoch_version=1, batch_id="b1")
        self.assertEqual(batch.active_count, 2)
        self.assertEqual(len(batch.future_quarantined), 1)
        self.assertEqual(batch.future_quarantined[0].sample_id, "future")

    def test_canonical_order_and_digest_invariant_to_shuffling(self) -> None:
        s1 = self._sample("s1", ts=9_100, sample_seq=1, position_id="pos-A")
        s2 = self._sample("s2", ts=9_200, sample_seq=2, position_id="pos-B")
        s3 = self._sample("s3", ts=9_300, sample_seq=3, position_id="pos-A")

        forward = self.svc.ingest_batch([s1, s2, s3], self.policy, epoch_version=1, batch_id="f")
        reversed_b = self.svc.ingest_batch([s3, s1, s2], self.policy, epoch_version=1, batch_id="r")
        self.assertEqual(forward.digest, reversed_b.digest)
        self.assertEqual(
            [r.sample.sample_id for r in forward.records],
            [r.sample.sample_id for r in reversed_b.records],
        )

    def test_padding_broken_and_sentinels_are_masked_out(self) -> None:
        items = [
            self._sample("good"),
            self._sample("pad", is_padding=True),
            self._sample("broken", filament_broken=True),
            self._sample("sentinel", tension_cn=-9999.0),
            self._sample("nan_val", sericin_ratio=math.nan),
            self._sample("none_val", denier_error=None),
        ]
        batch = self.svc.ingest_batch(items, self.policy, epoch_version=1, batch_id="mask")
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.masked_count, 5)
        reasons = {r.sample.sample_id: r.mask_reason for r in batch.records}
        self.assertEqual(reasons["good"], "active")
        self.assertEqual(reasons["pad"], "padding")
        self.assertEqual(reasons["broken"], "filament_broken")
        self.assertEqual(reasons["sentinel"], "missing_tension_sentinel")

    def test_digest_ignores_injected_padding_records(self) -> None:
        clean = [self._sample("a", ts=9_100), self._sample("b", ts=9_200)]
        padded = clean + [self._sample("pad1", is_padding=True), self._sample("brk1", filament_broken=True)]
        b_clean = self.svc.ingest_batch(clean, self.policy, epoch_version=1, batch_id="c")
        b_pad = self.svc.ingest_batch(padded, self.policy, epoch_version=1, batch_id="p")
        self.assertEqual(b_clean.digest, b_pad.digest)

    def test_split_by_position_preserves_active_counts(self) -> None:
        items = [
            self._sample("a1", position_id="pos-A", sample_seq=1),
            self._sample("b1", position_id="pos-B", sample_seq=2),
            self._sample("a2", position_id="pos-A", sample_seq=3, is_padding=True),
        ]
        batch = self.svc.ingest_batch(items, self.policy, epoch_version=1, batch_id="sh")
        shards = self.svc.split_by_position(batch)
        self.assertEqual(sorted(shards.keys()), ["pos-A", "pos-B"])
        self.assertEqual(shards["pos-A"].active_count, 1)
        self.assertEqual(shards["pos-A"].masked_count, 1)
        self.assertEqual(shards["pos-B"].active_count, 1)

    def test_batch_size_limit_and_scalar_validator(self) -> None:
        tiny_pol = FeedPolicy(watermark_ts_ms=10_000, max_batch_size=1)
        with self.assertRaises(ValueError):
            self.svc.ingest_batch([self._sample("a"), self._sample("b")], tiny_pol, 1, "over")
        self.assertFalse(is_valid_scalar(None))
        self.assertFalse(is_valid_scalar(float("inf")))
        self.assertFalse(is_valid_scalar(-9500.0))
        self.assertTrue(is_valid_scalar(18.2))

    def test_synthetic_generator_and_dict_roundtrip(self) -> None:
        samples = generate_synthetic_samples(count=25, seed=9, include_faults=True)
        self.assertEqual(len(samples), 25)
        rebuilt = ReelSample.from_dict(samples[0].to_dict())
        self.assertEqual(rebuilt, samples[0])


if __name__ == "__main__":
    unittest.main()
