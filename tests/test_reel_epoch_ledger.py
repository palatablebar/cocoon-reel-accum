"""Dedicated unit tests for reel_epoch_ledger SQLite WAL, optimistic lock, and rollback."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from cocoon_reel_accum.reel_epoch_ledger import (
    EpochSpec,
    EpochStateError,
    OptimisticLockError,
    ReelEpochLedgerService,
)


class TestReelEpochLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = ReelEpochLedgerService(db_path=":memory:")
        self.ep1 = self.ledger.ensure_initial_epoch(
            EpochSpec(epoch_version=1, revision=1, watermark_ts_ms=10_000)
        )

    def tearDown(self) -> None:
        self.ledger.close()

    def test_file_backed_ledger_enables_sqlite_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(pathlib.Path(tmpdir) / "ledger.db")
            svc = ReelEpochLedgerService(db_path=db_file)
            try:
                svc.ensure_initial_epoch(EpochSpec(epoch_version=1, revision=1, watermark_ts_ms=10_000))
                snap = svc.ledger_snapshot()
                self.assertEqual(snap.db_mode, "wal")
            finally:
                svc.close()

    def test_idempotent_commit_deduplicates_duplicate_commit_key(self) -> None:
        payload = {"shard_key": "k1", "epoch_version": 1, "clean_count": 3}
        first = self.ledger.record_commit(1, "k1", payload, "dig-1", (0.1, 0.2, 0.3), expected_revision=1)
        second = self.ledger.record_commit(1, "k1", payload, "dig-1", (0.9, 0.9, 0.9), expected_revision=1)
        self.assertFalse(first.deduplicated)
        self.assertTrue(second.deduplicated)
        self.assertEqual(second.revision, first.revision)
        self.assertEqual(self.ledger.get_active_epoch().current_weights, (0.1, 0.2, 0.3))

    def test_optimistic_lock_rejects_stale_revision_on_commit_and_advance(self) -> None:
        self.ledger.record_commit(1, "k1", {"clean_count": 1}, "d1", (0.1, 0.0, 0.0), expected_revision=1)
        with self.assertRaises(OptimisticLockError):
            self.ledger.record_commit(1, "k2", {"clean_count": 1}, "d2", (0.2, 0.0, 0.0), expected_revision=1)
        with self.assertRaises(OptimisticLockError):
            self.ledger.advance_epoch(
                EpochSpec(epoch_version=2, revision=2, watermark_ts_ms=20_000),
                expected_revision=1,
            )

    def test_retract_commit_excludes_shard_and_is_idempotent(self) -> None:
        self.ledger.record_commit(1, "k1", {"shard_key": "k1"}, "d1", (0.1, 0.0, 0.0))
        self.ledger.record_commit(1, "k2", {"shard_key": "k2"}, "d2", (0.2, 0.0, 0.0))

        r1 = self.ledger.retract_commit("k2", reason="sensor_fault")
        r2 = self.ledger.retract_commit("k2", reason="sensor_fault")
        self.assertFalse(r1.deduplicated)
        self.assertTrue(r2.deduplicated)
        self.assertIsNotNone(r1.retracted_payload)
        effective = self.ledger.list_effective_commits(1)
        self.assertEqual([c.commit_key for c in effective], ["k1"])

    def test_advance_and_rollback_restore_target_epoch_anchor_weights(self) -> None:
        self.ledger.record_commit(1, "k1", {"shard_key": "k1"}, "d1", (0.15, -0.05, 0.02))
        rev = self.ledger.get_active_epoch().revision
        ep2 = self.ledger.advance_epoch(
            EpochSpec(
                epoch_version=2,
                revision=rev + 1,
                watermark_ts_ms=20_000,
                anchor_weights=(0.15, -0.05, 0.02),
                current_weights=(0.15, -0.05, 0.02),
            ),
            expected_revision=rev,
        )
        self.assertEqual(ep2.epoch_version, 2)
        self.ledger.record_commit(2, "k-ep2", {"shard_key": "k-ep2"}, "d2", (0.4, 0.4, 0.4))

        rb = self.ledger.rollback_to_epoch(target_epoch=1, expected_revision=self.ledger.get_active_epoch().revision)
        self.assertEqual(rb.previous_epoch, 2)
        self.assertEqual(rb.active_epoch, 1)
        self.assertEqual(rb.restored_weights, (0.0, 0.0, 0.0))
        self.assertEqual(self.ledger.get_active_epoch().epoch_version, 1)

    def test_stale_epoch_commit_and_unknown_retraction_raise_state_error(self) -> None:
        with self.assertRaises(EpochStateError):
            self.ledger.record_commit(99, "bad", {}, "d", (0.0, 0.0, 0.0))
        with self.assertRaises(EpochStateError):
            self.ledger.retract_commit("missing-key", reason="none")

    def test_snapshot_reports_epoch_commit_and_retraction_counts(self) -> None:
        self.ledger.record_commit(1, "c1", {"a": 1}, "d1", (0.1, 0.1, 0.1))
        self.ledger.record_commit(1, "c2", {"a": 2}, "d2", (0.2, 0.2, 0.2))
        self.ledger.retract_commit("c2", reason="late_fault")
        snap = self.ledger.ledger_snapshot()
        self.assertEqual(snap.effective_commit_count, 1)
        self.assertEqual(snap.retraction_count, 1)
        self.assertEqual(snap.recent_commit_keys, ("c1",))


if __name__ == "__main__":
    unittest.main()
