"""Dedicated unit tests for CLI subcommands and pure-stdlib HTTP API routes."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from cocoon_reel_accum.basin_batch_feed import generate_synthetic_samples
from cocoon_reel_accum.cli import main as cli_main
from cocoon_reel_accum.http_api import ReelingHTTPApplication, create_http_server
from cocoon_reel_accum.pipeline import CocoonReelingPipeline


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = CocoonReelingPipeline(db_path=":memory:")
        self.app = ReelingHTTPApplication(self.pipeline)
        self.samples = generate_synthetic_samples(count=20, seed=21, include_faults=True)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_cli_demo_outputs_valid_json_and_zero_exit(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo", "--seed", "11"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_mode_equivalent"])
        self.assertTrue(data["reconciled"])
        self.assertLessEqual(data["five_mode_max_delta"], 1e-12)

    def test_cli_bench_and_fault_replay_pass(self) -> None:
        bench_buf = io.StringIO()
        with redirect_stdout(bench_buf):
            b_code = cli_main(["bench", "--items", "120", "--batches", "6"])
        self.assertEqual(b_code, 0)
        b_data = json.loads(bench_buf.getvalue())
        self.assertTrue(b_data["linear_memory_ok"])

        fault_buf = io.StringIO()
        with redirect_stdout(fault_buf):
            f_code = cli_main(["fault-replay", "--seed", "7"])
        self.assertEqual(f_code, 0)
        f_data = json.loads(fault_buf.getvalue())
        self.assertTrue(f_data["all_passed"])
        self.assertTrue(f_data["optimistic_lock_conflict_caught"])

    def test_http_healthz_routes_and_404(self) -> None:
        st_h, body_h = self.app.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")

        st_r, body_r = self.app.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/reeling/ingest", paths)
        self.assertIn("/api/v1/reeling/epoch-rollback", paths)

        st_404, body_404 = self.app.dispatch("GET", "/api/v1/reeling/nonexistent")
        self.assertEqual(st_404, 404)
        self.assertEqual(body_404["error"], "not_found")

    def test_http_ingest_ledger_and_reconcile_end_to_end(self) -> None:
        req = {
            "commit_key": "http-b1",
            "samples": [s.to_dict() for s in self.samples[:10]],
        }
        st_i, body_i = self.app.dispatch("POST", "/api/v1/reeling/ingest", json.dumps(req).encode("utf-8"))
        self.assertEqual(st_i, 200)
        self.assertFalse(body_i["deduplicated"])

        st_dup, body_dup = self.app.dispatch("POST", "/api/v1/reeling/ingest", json.dumps(req).encode("utf-8"))
        self.assertEqual(st_dup, 200)
        self.assertTrue(body_dup["deduplicated"])

        st_l, body_l = self.app.dispatch("GET", "/api/v1/reeling/ledger")
        self.assertEqual(st_l, 200)
        self.assertEqual(body_l["effective_commit_count"], 1)

        st_rec, body_rec = self.app.dispatch("GET", "/api/v1/reeling/reconcile?epoch_version=1")
        self.assertEqual(st_rec, 200)
        self.assertTrue(body_rec["reconciled"])
        self.assertEqual(body_rec["max_abs_delta"], 0.0)

    def test_http_epoch_advance_rollback_and_retract(self) -> None:
        self.app.dispatch(
            "POST",
            "/api/v1/reeling/ingest",
            json.dumps({"commit_key": "b1", "samples": [s.to_dict() for s in self.samples[:10]]}).encode("utf-8"),
        )
        self.app.dispatch(
            "POST",
            "/api/v1/reeling/ingest",
            json.dumps({"commit_key": "b2", "samples": [s.to_dict() for s in self.samples[10:]]}).encode("utf-8"),
        )
        _, ledger = self.app.dispatch("GET", "/api/v1/reeling/ledger")
        rev = ledger["active_epoch"]["revision"]

        st_adv, _ = self.app.dispatch(
            "POST",
            "/api/v1/reeling/epoch-rollback",
            json.dumps({"action": "advance", "new_epoch_version": 2, "expected_revision": rev}).encode("utf-8"),
        )
        self.assertEqual(st_adv, 200)

        st_rb, rb_body = self.app.dispatch(
            "POST",
            "/api/v1/reeling/epoch-rollback",
            json.dumps({"action": "rollback", "target_epoch": 1, "expected_revision": rev + 1}).encode("utf-8"),
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_body["active_epoch"], 1)

        st_ret, ret_body = self.app.dispatch(
            "POST",
            "/api/v1/reeling/epoch-rollback",
            json.dumps({"action": "retract", "commit_key": "b2", "reason": "faulty_reel"}).encode("utf-8"),
        )
        self.assertEqual(st_ret, 200)
        self.assertFalse(ret_body["deduplicated"])

    def test_http_conflict_and_bad_request_responses(self) -> None:
        st_bad, _ = self.app.dispatch("POST", "/api/v1/reeling/ingest", b"{not-json")
        self.assertEqual(st_bad, 400)

        st_conflict, body_c = self.app.dispatch(
            "POST",
            "/api/v1/reeling/epoch-rollback",
            json.dumps({"action": "rollback", "target_epoch": 1, "expected_revision": 999}).encode("utf-8"),
        )
        self.assertEqual(st_conflict, 409)
        self.assertEqual(body_c["error"], "state_conflict")

    def test_live_ephemeral_threading_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
