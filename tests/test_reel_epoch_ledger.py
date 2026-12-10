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
    RetentionPolicy,
    RetentionWindowError,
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

    def test_same_commit_key_in_two_epochs_is_independent(self) -> None:
        payload = {"shard_key": "shared", "epoch_version": 1, "clean_count": 2}
        self.ledger.record_commit(1, "shared", payload, "d1", (0.1, 0.0, 0.0))
        rev = self.ledger.get_active_epoch().revision
        self.ledger.advance_epoch(
            EpochSpec(epoch_version=2, revision=rev + 1, watermark_ts_ms=10_000), expected_revision=rev
        )
        ep2_payload = {"shard_key": "shared", "epoch_version": 2, "clean_count": 3}
        self.ledger.record_commit(2, "shared", ep2_payload, "d2", (0.2, 0.0, 0.0), expected_revision=rev + 1)

        # Retract the epoch-1 shard by its owning epoch; epoch 2 must be untouched.
        r1 = self.ledger.retract_commit("shared", reason="fault", epoch_version=1)
        self.assertEqual(r1.epoch_version, 1)
        self.assertEqual([c.commit_key for c in self.ledger.list_effective_commits(1)], [])
        self.assertEqual([c.commit_key for c in self.ledger.list_effective_commits(2)], ["shared"])
        self.assertEqual(self.ledger.epoch_aggregate(1).commit_count, 0)
        self.assertEqual(self.ledger.epoch_aggregate(2).commit_count, 1)

    def test_retraction_in_old_epoch_excludes_only_that_epoch_on_active_lookup(self) -> None:
        self.ledger.record_commit(1, "k", {"shard_key": "k", "epoch_version": 1, "clean_count": 1}, "d1", (0.1, 0.0, 0.0))
        self.ledger.retract_commit("k", reason="fault")
        rev = self.ledger.get_active_epoch().revision
        self.ledger.advance_epoch(
            EpochSpec(epoch_version=2, revision=rev + 1, watermark_ts_ms=10_000), expected_revision=rev
        )
        self.ledger.record_commit(2, "k", {"shard_key": "k", "epoch_version": 2, "clean_count": 2}, "d2", (0.2, 0.0, 0.0))
        # The active epoch's same-named shard must be effective, not shadowed by the old retraction.
        self.assertEqual([c.commit_key for c in self.ledger.list_effective_commits(2)], ["k"])
        self.assertEqual(self.ledger.ledger_snapshot().effective_commit_count, 1)

    def test_epoch_aggregate_tracks_commit_and_retraction_exactly(self) -> None:
        p1 = {
            "shard_key": "a", "epoch_version": 1, "clean_count": 2,
            "outlier_count": 0, "masked_count": 1, "weight_mass": "1.500000000000000000",
            "grad_tension": "0.250000000000000000", "grad_sericin": "-0.100000000000000000",
            "grad_bias": "0.075000000000000000", "weighted_loss": "0.500000000000000000",
        }
        self.ledger.record_commit(1, "a", p1, "d1", (0.0, 0.0, 0.0))
        agg = self.ledger.epoch_aggregate(1)
        self.assertEqual(agg.commit_count, 1)
        self.assertEqual(str(agg.weight_mass), "1.500000000000000000")
        self.ledger.retract_commit("a", reason="fault")
        zero = self.ledger.epoch_aggregate(1)
        self.assertEqual(zero.commit_count, 0)
        self.assertEqual(zero.weight_mass, 0)

    def test_retraction_rejects_duplicate_in_same_epoch_only(self) -> None:
        self.ledger.record_commit(1, "k", {"shard_key": "k"}, "d1", (0.0, 0.0, 0.0))
        r1 = self.ledger.retract_commit("k", reason="x")
        r2 = self.ledger.retract_commit("k", reason="x")
        self.assertFalse(r1.deduplicated)
        self.assertTrue(r2.deduplicated)
        self.assertIsNone(r2.retracted_payload)

    def test_archive_compacts_details_into_checkpoint_with_audit_receipt(self) -> None:
        policy = RetentionPolicy(archive_trigger_commits=6, retain_last_commits=2)
        ledger = ReelEpochLedgerService(db_path=":memory:", retention_policy=policy)
        try:
            ledger.ensure_initial_epoch(EpochSpec(epoch_version=1, revision=1, watermark_ts_ms=10_000))
            for i in range(9):
                payload = {
                    "shard_key": f"a{i}", "epoch_version": 1, "clean_count": 3,
                    "outlier_count": 0, "masked_count": 0,
                    "weight_mass": "1.000000000000000000",
                    "grad_tension": "0.100000000000000000",
                    "grad_sericin": "0.020000000000000000",
                    "grad_bias": "0.005000000000000000",
                    "weighted_loss": "0.100000000000000000",
                }
                ledger.record_commit(1, f"a{i}", payload, f"d{i}", (0.0, 0.0, 0.0))
            receipt = ledger.maybe_archive(1)
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.archived_commit_count, 7)
            self.assertEqual(receipt.retained_commit_count, 2)
            self.assertEqual(len(ledger.list_effective_commits(1)), 2)
            checkpoint = ledger.get_checkpoint(1)
            self.assertIsNotNone(checkpoint)
            agg = ledger.epoch_aggregate(1)
            self.assertEqual(agg.commit_count, 9)
            self.assertEqual(len(ledger.list_archive_receipts(1)), 1)
            self.assertEqual(receipt.retention_policy, policy)
        finally:
            ledger.close()

    def test_archived_commit_is_outside_retraction_window(self) -> None:
        policy = RetentionPolicy(archive_trigger_commits=4, retain_last_commits=1)
        ledger = ReelEpochLedgerService(db_path=":memory:", retention_policy=policy)
        try:
            ledger.ensure_initial_epoch(EpochSpec(epoch_version=1, revision=1, watermark_ts_ms=10_000))
            for i in range(6):
                ledger.record_commit(
                    1, f"z{i}", {"shard_key": f"z{i}", "epoch_version": 1, "clean_count": 1},
                    f"dz{i}", (0.0, 0.0, 0.0),
                )
            self.assertIsNotNone(ledger.maybe_archive(1))
            with self.assertRaises(RetentionWindowError):
                ledger.retract_commit("z0", reason="too_late")
            self.assertFalse(ledger.retract_commit("z5", reason="in_window").deduplicated)
        finally:
            ledger.close()

    def test_legacy_globally_unique_retraction_table_is_migrated_to_epoch_scoped(self) -> None:
        import sqlite3

        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(pathlib.Path(tmpdir) / "legacy.db")
            conn = sqlite3.connect(db)
            conn.executescript(
                "CREATE TABLE retraction_log (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "epoch_version INTEGER NOT NULL, commit_key TEXT NOT NULL UNIQUE, "
                "reason TEXT NOT NULL, retracted_at_ms INTEGER NOT NULL);"
            )
            conn.execute(
                "INSERT INTO retraction_log (epoch_version, commit_key, reason, retracted_at_ms) "
                "VALUES (1, 'shared', 'legacy_fault', 1)"
            )
            conn.commit()
            conn.close()

            ledger = ReelEpochLedgerService(db_path=db)
            try:
                ledger.ensure_initial_epoch(EpochSpec(epoch_version=1, revision=1, watermark_ts_ms=10_000))
                # Same key becomes retractable in a different epoch after migration.
                rev = ledger.get_active_epoch().revision
                ledger.advance_epoch(
                    EpochSpec(epoch_version=2, revision=rev + 1, watermark_ts_ms=10_000),
                    expected_revision=rev,
                )
                ledger.record_commit(2, "shared", {"shard_key": "shared", "epoch_version": 2, "clean_count": 1},
                                     "d2", (0.0, 0.0, 0.0))
                r = ledger.retract_commit("shared", reason="ep2_fault", epoch_version=2)
                self.assertFalse(r.deduplicated)
                self.assertEqual(ledger.get_active_epoch().epoch_version, 2)
                # Legacy retraction for epoch 1 must remain preserved and idempotent.
                legacy = ledger.retract_commit("shared", reason="whatever", epoch_version=1)
                self.assertTrue(legacy.deduplicated)
            finally:
                ledger.close()

    def test_replay_from_checkpoint_plus_window_matches_persisted_aggregate(self) -> None:
        policy = RetentionPolicy(archive_trigger_commits=4, retain_last_commits=2)
        ledger = ReelEpochLedgerService(db_path=":memory:", retention_policy=policy)
        try:
            ledger.ensure_initial_epoch(EpochSpec(epoch_version=1, revision=1, watermark_ts_ms=10_000))
            for i in range(10):
                ledger.record_commit(
                    1, f"r{i}",
                    {"shard_key": f"r{i}", "epoch_version": 1, "clean_count": 2, "outlier_count": 0,
                     "masked_count": 0, "weight_mass": "1.000000000000000000",
                     "grad_tension": "0.010000000000000000", "grad_sericin": "0.020000000000000000",
                     "grad_bias": "0.030000000000000000", "weighted_loss": "0.100000000000000000"},
                    f"dr{i}", (0.0, 0.0, 0.0),
                )
            while ledger.maybe_archive(1) is not None:
                pass
            replayed = ledger.replay_from_checkpoint_and_window(1)
            persisted = ledger.replay_epoch_accumulator(1)
            self.assertEqual(replayed.clean_count, persisted.clean_count)
            self.assertEqual(replayed.weight_mass, persisted.weight_mass)
            self.assertEqual(replayed.grad_tension, persisted.grad_tension)
            self.assertEqual(replayed.grad_sericin, persisted.grad_sericin)
            self.assertEqual(replayed.grad_bias, persisted.grad_bias)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
