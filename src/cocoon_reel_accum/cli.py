"""Command-line interface for cocoon reeling micro-batch alignment service."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from .basin_batch_feed import generate_synthetic_samples
from .http_api import create_http_server
from .pipeline import CocoonReelingPipeline


def run_demo(seed: int = 42, db_path: str = ":memory:") -> dict[str, Any]:
    """Run an end-to-end silk reeling demo with multi-shard commits and parity verification."""
    pipeline = CocoonReelingPipeline(db_path=db_path)
    try:
        samples = generate_synthetic_samples(count=48, seed=seed, include_faults=True)
        parity = pipeline.verify_parity(samples, seed=seed)

        first = pipeline.ingest_batch("basin-shift-01", samples[:24])
        second = pipeline.ingest_batch("basin-shift-02", samples[24:])
        reconcile = pipeline.reconcile_ledger()
        status = pipeline.ledger_status()

        return {
            "command": "demo",
            "active_epoch": status["active_epoch"]["epoch_version"],
            "revision": status["active_epoch"]["revision"],
            "watermark_ts_ms": status["active_epoch"]["watermark_ts_ms"],
            "five_mode_equivalent": parity.all_equivalent,
            "five_mode_max_delta": parity.max_abs_delta,
            "padding_invariant_delta": parity.padding_invariant_delta,
            "offset_invariant_delta": parity.offset_invariant_delta,
            "isolated_future_count": first.future_quarantined_count + second.future_quarantined_count,
            "isolated_slub_count": first.outlier_count + second.outlier_count,
            "masked_padding_broken_count": first.masked_count + second.masked_count,
            "clean_accumulated_count": first.active_clean_count + second.active_clean_count,
            "weights": list(second.weights),
            "checkpoint_digest": reconcile["checkpoint_digest"],
            "reconciled": reconcile["reconciled"],
        }
    finally:
        pipeline.close()


def run_bench(items: int = 600, batches: int = 12) -> dict[str, Any]:
    """Run streaming throughput, P95 latency, and tracemalloc O(N) memory benchmark."""
    pipeline = CocoonReelingPipeline(db_path=":memory:")
    try:
        report = pipeline.run_benchmark(items=items, batches=batches)
        out = report.to_dict()
        out["command"] = "bench"
        return out
    finally:
        pipeline.close()


def run_fault_replay(seed: int = 7) -> dict[str, Any]:
    """Verify five-mode parity, optimistic lock conflict, rollback isolation, and retraction."""
    pipeline = CocoonReelingPipeline(db_path=":memory:")
    try:
        report = pipeline.run_fault_replay(seed=seed)
        report["command"] = "fault-replay"
        return report
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="cocoon-reel-accum",
        description="Silk reeling cocoon unwinding tension micro-batch gradient alignment CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end silk reeling pipeline demo")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--db", default=":memory:")

    p_bench = sub.add_parser("bench", help="Run throughput, P95, and memory scaling benchmark")
    p_bench.add_argument("--items", type=int, default=600)
    p_bench.add_argument("--batches", type=int, default=12)

    p_fault = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode parity, lock conflict, rollback, and shard retraction",
    )
    p_fault.add_argument("--seed", type=int, default=7)

    p_serve = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--db", default=os.environ.get("REEL_LEDGER_DB", ":memory:"))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        result = run_demo(seed=args.seed, db_path=args.db)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["five_mode_equivalent"] and result["reconciled"] else 1

    if args.command == "bench":
        result = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["linear_memory_ok"] else 1

    if args.command in ("fault-replay", "fuzz"):
        result = run_fault_replay(seed=args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["all_passed"] else 1

    if args.command == "serve":
        pipeline = CocoonReelingPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
