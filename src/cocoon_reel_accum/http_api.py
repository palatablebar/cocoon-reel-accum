"""Standard-library ThreadingHTTPServer API for cocoon reeling accumulation."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .basin_batch_feed import ReelSample
from .pipeline import CocoonReelingPipeline
from .reel_epoch_ledger import EpochStateError, OptimisticLockError

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active epoch check"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {
        "method": "POST",
        "path": "/api/v1/reeling/ingest",
        "summary": "Ingest reeling tension batch, accumulate quantized gradients, commit idempotently",
    },
    {
        "method": "GET",
        "path": "/api/v1/reeling/ledger",
        "summary": "Inspect active epoch spec, commit counters, live accumulator, and weights",
    },
    {
        "method": "GET",
        "path": "/api/v1/reeling/reconcile",
        "summary": "Replay any epoch from checkpoint + window and verify against the exact aggregate",
    },
    {
        "method": "GET",
        "path": "/api/v1/reeling/archive",
        "summary": "Inspect retention policy, archive checkpoint, and audit receipts",
    },
    {
        "method": "POST",
        "path": "/api/v1/reeling/epoch-rollback",
        "summary": "Rollback active epoch, retract late-faulty shard, or advance epoch under optimistic lock",
    },
)


class ReelingHTTPApplication:
    """Framework-free JSON request dispatcher testable directly or via ThreadingHTTPServer."""

    def __init__(self, pipeline: CocoonReelingPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                snap = self._pipeline.ledger_status()
                active = snap["active_epoch"]
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "active_epoch": active["epoch_version"],
                    "revision": active["revision"],
                    "db_mode": snap["db_mode"],
                }

            if upper_method == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTE_CATALOG)}

            if upper_method == "GET" and path == "/api/v1/reeling/ledger":
                return int(HTTPStatus.OK), self._pipeline.ledger_status()

            if upper_method == "GET" and path == "/api/v1/reeling/reconcile":
                epoch_param = query.get("epoch_version", [None])[0]
                epoch_ver = int(epoch_param) if epoch_param is not None else None
                return int(HTTPStatus.OK), self._pipeline.reconcile_ledger(epoch_version=epoch_ver)

            if upper_method == "GET" and path == "/api/v1/reeling/archive":
                epoch_param = query.get("epoch_version", [None])[0]
                epoch_ver = int(epoch_param) if epoch_param is not None else None
                return int(HTTPStatus.OK), self._pipeline.archive_status(epoch_version=epoch_ver)

            if upper_method == "POST" and path == "/api/v1/reeling/ingest":
                payload = self._decode_json_body(body_bytes)
                return self._handle_ingest(payload)

            if upper_method == "POST" and path == "/api/v1/reeling/epoch-rollback":
                payload = self._decode_json_body(body_bytes)
                return self._handle_epoch_action(payload)

            return int(HTTPStatus.NOT_FOUND), {"error": "not_found", "path": path, "method": upper_method}
        except (OptimisticLockError, EpochStateError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": "state_conflict", "detail": str(exc)}
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "detail": str(exc)}

    def _decode_json_body(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        data = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def _handle_ingest(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        commit_key = str(payload.get("commit_key", "")).strip()
        if not commit_key:
            raise ValueError("commit_key is required")
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list):
            raise ValueError("samples must be a JSON array")

        samples = [ReelSample.from_dict(item) for item in raw_samples]
        epoch_ver = payload.get("epoch_version")
        expected_rev = payload.get("expected_revision")
        outcome = self._pipeline.ingest_batch(
            commit_key=commit_key,
            samples=samples,
            epoch_version=None if epoch_ver is None else int(epoch_ver),
            expected_revision=None if expected_rev is None else int(expected_rev),
        )
        return int(HTTPStatus.OK), outcome.to_dict()

    def _handle_epoch_action(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", "rollback")).strip().lower()
        if action == "rollback":
            if "target_epoch" not in payload or "expected_revision" not in payload:
                raise ValueError("rollback requires target_epoch and expected_revision")
            res = self._pipeline.rollback_epoch(
                target_epoch=int(payload["target_epoch"]),
                expected_revision=int(payload["expected_revision"]),
            )
            return int(HTTPStatus.OK), res

        if action == "retract":
            commit_key = str(payload.get("commit_key", "")).strip()
            if not commit_key:
                raise ValueError("retract requires commit_key")
            reason = str(payload.get("reason", "late_faulty_position"))
            exp_rev = payload.get("expected_revision")
            ep_ver = payload.get("epoch_version")
            res = self._pipeline.retract_shard(
                commit_key=commit_key,
                reason=reason,
                expected_revision=None if exp_rev is None else int(exp_rev),
                epoch_version=None if ep_ver is None else int(ep_ver),
            )
            return int(HTTPStatus.OK), res

        if action == "advance":
            if "new_epoch_version" not in payload or "expected_revision" not in payload:
                raise ValueError("advance requires new_epoch_version and expected_revision")
            spec = self._pipeline.advance_epoch(
                new_epoch_version=int(payload["new_epoch_version"]),
                expected_revision=int(payload["expected_revision"]),
                learning_rate=(
                    None if payload.get("learning_rate") is None else float(payload["learning_rate"])
                ),
                slub_threshold=(
                    None if payload.get("slub_threshold") is None else float(payload["slub_threshold"])
                ),
                watermark_ts_ms=(
                    None if payload.get("watermark_ts_ms") is None else int(payload["watermark_ts_ms"])
                ),
            )
            return int(HTTPStatus.OK), {"action": "advance", "active_epoch": spec.to_dict()}

        raise ValueError(f"unsupported action '{action}'")


def create_http_server(
    host: str,
    port: int,
    pipeline: CocoonReelingPipeline,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to ReelingHTTPApplication."""
    app = ReelingHTTPApplication(pipeline)

    class _ReelingRequestHandler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = app.dispatch(self.command, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._serve()

        def do_POST(self) -> None:  # noqa: N802
            self._serve()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _ReelingRequestHandler)
    server.daemon_threads = True
    return server
