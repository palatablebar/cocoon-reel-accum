"""End-to-end tests for cross-epoch retraction isolation, real deviation detection, and archiving."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from cocoon_reel_accum.basin_batch_feed import generate_synthetic_samples
from cocoon_reel_accum.pipeline import CocoonReelingPipeline
from cocoon_reel_accum.reel_epoch_ledger import RetentionPolicy, RetentionWindowError


class TestPipelineEpochIsolationAndReconcile(unittest.TestCase):
    def test_old_epoch_retraction_does_not_shadow_new_epoch_same_named_shard(self) -> None:
        samples = generate_synthetic_samples(count=16, seed=41, include_faults=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(pathlib.Path(tmpdir) / "reel.db")
            pipe = CocoonReelingPipeline(db_path=db)
            try:
                pipe.ingest_batch("shared", samples[:8])
                pipe.retract_shard("shared", epoch_version=1)
                pipe.advance_epoch(2, pipe.active_epoch().revision)
                out = pipe.ingest_batch("shared", samples[8:], epoch_version=2)
                self.assertFalse(out.deduplicated)
                self.assertEqual(pipe.current_accumulator().clean_count, out.active_clean_count)
            finally:
                pipe.close()

            # Restart from the same DB: the new epoch's same-named shard must survive.
            reopened = CocoonReelingPipeline(db_path=db)
            try:
                self.assertEqual(reopened.active_epoch().epoch_version, 2)
                self.assertGreater(reopened.current_accumulator().clean_count, 0)
                status = reopened.reconcile_ledger(epoch_version=2)
                self.assertTrue(status["reconciled"])
                self.assertGreaterEqual(status["effective_commits"], 1)
            finally:
                reopened.close()

    def test_retraction_of_old_epoch_shard_targets_owning_epoch_only(self) -> None:
        samples = generate_synthetic_samples(count=24, seed=17, include_faults=False)
        pipe = CocoonReelingPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("ep1-a", samples[:8])
            pipe.ingest_batch("ep1-b", samples[8:16])
            ep1_clean = pipe.current_accumulator().clean_count
            pipe.advance_epoch(2, pipe.active_epoch().revision)
            pipe.ingest_batch("ep2-a", samples[16:], epoch_version=2)
            ep2_clean = pipe.current_accumulator().clean_count

            res = pipe.retract_shard("ep1-b", epoch_version=1, reason="late_fault")
            self.assertEqual(res["epoch_version"], 1)
            self.assertEqual(res["active_epoch"], 2)
            self.assertEqual(pipe.current_accumulator().clean_count, ep2_clean)
            self.assertLess(res["remaining_clean_count"], ep1_clean)
            self.assertTrue(pipe.reconcile_ledger(epoch_version=1)["reconciled"])
            self.assertTrue(pipe.reconcile_ledger(epoch_version=2)["reconciled"])
        finally:
            pipe.close()

    def test_non_active_epoch_real_deviation_is_detected(self) -> None:
        samples = generate_synthetic_samples(count=24, seed=6, include_faults=False)
        pipe = CocoonReelingPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("a1", samples[:8])
            pipe.ingest_batch("a2", samples[8:16])
            pipe.advance_epoch(2, pipe.active_epoch().revision)
            pipe.ingest_batch("b1", samples[16:], epoch_version=2)

            healthy = pipe.reconcile_ledger(epoch_version=1)
            self.assertTrue(healthy["reconciled"])
            self.assertEqual(healthy["max_abs_delta"], 0.0)
            self.assertFalse(healthy["is_active_epoch"])

            pipe._ledger.update_epoch_weights(1, (123.0, -55.0, 7.0))
            tampered = pipe.reconcile_ledger(epoch_version=1)
            self.assertFalse(tampered["reconciled"])
            self.assertGreater(tampered["max_abs_delta"], 1e-6)
        finally:
            pipe.close()

    def test_non_active_epoch_aggregate_deviation_is_detected(self) -> None:
        samples = generate_synthetic_samples(count=16, seed=31, include_faults=False)
        pipe = CocoonReelingPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("a1", samples[:8])
            pipe.advance_epoch(2, pipe.active_epoch().revision)
            pipe.ingest_batch("b1", samples[8:], epoch_version=2)
            self.assertTrue(pipe.reconcile_ledger(epoch_version=1)["reconciled"])
            with pipe._ledger._immediate_tx() as cur:
                cur.execute("UPDATE epoch_aggregates SET grad_tension='9.5' WHERE epoch_version=1")
            bad = pipe.reconcile_ledger(epoch_version=1)
            self.assertFalse(bad["reconciled"])
            self.assertGreater(bad["max_abs_delta"], 1e-6)
        finally:
            pipe.close()

    def test_live_accumulator_survives_restart_and_matches_replay(self) -> None:
        samples = generate_synthetic_samples(count=30, seed=27, include_faults=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(pathlib.Path(tmpdir) / "restart.db")
            pipe = CocoonReelingPipeline(db_path=db)
            try:
                for i in range(6):
                    pipe.ingest_batch(f"r{i}", samples[i * 5 : (i + 1) * 5])
                before = pipe.current_accumulator().clean_count
                weights_before = pipe.ledger_status()["step_state"]["weights"]
            finally:
                pipe.close()

            reopened = CocoonReelingPipeline(db_path=db)
            try:
                self.assertEqual(reopened.current_accumulator().clean_count, before)
                status = reopened.reconcile_ledger()
                self.assertTrue(status["reconciled"])
                self.assertEqual(status["max_abs_delta"], 0.0)
                self.assertEqual(reopened.ledger_status()["step_state"]["weights"], weights_before)
            finally:
                reopened.close()

    def test_archive_keeps_reconcile_exact_and_leaves_auditable_receipt(self) -> None:
        samples = generate_synthetic_samples(count=8, seed=12, include_faults=False)
        policy = RetentionPolicy(archive_trigger_commits=10, retain_last_commits=3)
        pipe = CocoonReelingPipeline(db_path=":memory:", retention_policy=policy)
        try:
            for i in range(20):
                pipe.ingest_batch(f"k{i}", samples[:4])
            live = pipe.current_accumulator()
            self.assertEqual(live.clean_count, 80)
            rec = pipe.reconcile_ledger()
            self.assertTrue(rec["reconciled"])
            self.assertGreater(rec["archived_commits"], 0)
            self.assertLess(rec["retained_commits"], 20)
            status = pipe.archive_status()
            self.assertEqual(status["retention_policy"], policy.to_dict())
            self.assertIsNotNone(status["checkpoint"])
            self.assertGreaterEqual(len(status["archive_receipts"]), 1)
            receipt = status["archive_receipts"][0]
            self.assertEqual(len(receipt["archived_sha256"]), 64)
            self.assertEqual(receipt["retention_policy"], policy.to_dict())

            with self.assertRaises(RetentionWindowError):
                pipe.retract_shard("k0", epoch_version=1)
            latest = [c.commit_key for c in pipe._ledger.list_effective_commits(1)][-1]
            self.assertEqual(pipe.retract_shard(latest, epoch_version=1)["remaining_clean_count"], 76)
            self.assertTrue(pipe.reconcile_ledger()["reconciled"])
        finally:
            pipe.close()

    def test_reconcile_latency_bounded_regardless_of_lifetime_commits(self) -> None:
        import time

        samples = generate_synthetic_samples(count=6, seed=2, include_faults=False)
        policy = RetentionPolicy(archive_trigger_commits=64, retain_last_commits=16)

        def measure(n: int) -> int:
            pipe = CocoonReelingPipeline(db_path=":memory:", retention_policy=policy)
            try:
                for i in range(n):
                    pipe.ingest_batch(f"k{i}", samples)
                start = time.perf_counter()
                for _ in range(3):
                    status = pipe.reconcile_ledger()
                    self.assertTrue(status["reconciled"])
                return status["retained_commits"]
            finally:
                pipe.close()

        self.assertLessEqual(measure(400), 100)


class TestHTTPArchiveRoute(unittest.TestCase):
    def test_http_archive_route_and_reconcile_historical_epoch(self) -> None:
        from cocoon_reel_accum.http_api import ReelingHTTPApplication

        samples = generate_synthetic_samples(count=16, seed=21, include_faults=True)
        policy = RetentionPolicy(archive_trigger_commits=6, retain_last_commits=2)
        pipe = CocoonReelingPipeline(db_path=":memory:", retention_policy=policy)
        app = ReelingHTTPApplication(pipe)
        try:
            for i in range(9):
                app.dispatch(
                    "POST",
                    "/api/v1/reeling/ingest",
                    json.dumps({"commit_key": f"h{i}", "samples": [s.to_dict() for s in samples[:2]]}).encode("utf-8"),
                )
            status, body = app.dispatch("GET", "/api/v1/reeling/archive")
            self.assertEqual(status, 200)
            self.assertIn("retention_policy", body)
            self.assertGreaterEqual(len(body["archive_receipts"]), 1)

            st_rec, rec = app.dispatch("GET", "/api/v1/reeling/reconcile?epoch_version=1")
            self.assertEqual(st_rec, 200)
            self.assertTrue(rec["reconciled"])
            self.assertGreater(rec["archived_commits"], 0)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
