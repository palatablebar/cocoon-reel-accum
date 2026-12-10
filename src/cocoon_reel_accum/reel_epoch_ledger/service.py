"""SQLite WAL event-sourced ledger with BEGIN IMMEDIATE optimistic locking."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .models import (
    CommitReceipt,
    CommittedShardRecord,
    EpochSpec,
    EpochStateError,
    LedgerSnapshot,
    OptimisticLockError,
    RetractionReceipt,
    RollbackReceipt,
)

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    (
        "CREATE TABLE IF NOT EXISTS reel_epochs ("
        "epoch_version INTEGER PRIMARY KEY, revision INTEGER NOT NULL, "
        "watermark_ts_ms INTEGER NOT NULL, learning_rate REAL NOT NULL, "
        "weight_decay REAL NOT NULL, grad_clip_norm REAL NOT NULL, "
        "slub_threshold REAL NOT NULL, temp_scale REAL NOT NULL, "
        "sentinel_floor REAL NOT NULL, tension_anchor REAL NOT NULL, "
        "tension_scale REAL NOT NULL, sericin_anchor REAL NOT NULL, "
        "sericin_scale REAL NOT NULL, anchor_weights_json TEXT NOT NULL, "
        "current_weights_json TEXT NOT NULL, shadow_epoch_version INTEGER, "
        "is_active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS basin_commits ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_version INTEGER NOT NULL, "
        "commit_key TEXT NOT NULL, shard_payload_json TEXT NOT NULL, "
        "feed_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL, "
        "UNIQUE(epoch_version, commit_key))"
    ),
    (
        "CREATE TABLE IF NOT EXISTS retraction_log ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_version INTEGER NOT NULL, "
        "commit_key TEXT NOT NULL UNIQUE, reason TEXT NOT NULL, "
        "retracted_at_ms INTEGER NOT NULL)"
    ),
)

_INSERT_EPOCH_SQL = (
    "INSERT INTO reel_epochs ("
    "epoch_version, revision, watermark_ts_ms, learning_rate, weight_decay, "
    "grad_clip_norm, slub_threshold, temp_scale, sentinel_floor, "
    "tension_anchor, tension_scale, sericin_anchor, sericin_scale, "
    "anchor_weights_json, current_weights_json, shadow_epoch_version, "
    "is_active, created_at_ms"
    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)"
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _epoch_params(spec: EpochSpec, revision: int) -> tuple[Any, ...]:
    return (
        spec.epoch_version, revision, spec.watermark_ts_ms, spec.learning_rate,
        spec.weight_decay, spec.grad_clip_norm, spec.slub_threshold, spec.temp_scale,
        spec.sentinel_floor, spec.tension_anchor, spec.tension_scale, spec.sericin_anchor,
        spec.sericin_scale, json.dumps(list(spec.anchor_weights)),
        json.dumps(list(spec.current_weights)), spec.shadow_epoch_version, _now_ms(),
    )


def _row_to_epoch(row: sqlite3.Row) -> EpochSpec:
    anchor = tuple(float(v) for v in json.loads(row["anchor_weights_json"]))
    current = tuple(float(v) for v in json.loads(row["current_weights_json"]))
    return EpochSpec(
        epoch_version=int(row["epoch_version"]),
        revision=int(row["revision"]),
        watermark_ts_ms=int(row["watermark_ts_ms"]),
        learning_rate=float(row["learning_rate"]),
        weight_decay=float(row["weight_decay"]),
        grad_clip_norm=float(row["grad_clip_norm"]),
        slub_threshold=float(row["slub_threshold"]),
        temp_scale=float(row["temp_scale"]),
        sentinel_floor=float(row["sentinel_floor"]),
        tension_anchor=float(row["tension_anchor"]),
        tension_scale=float(row["tension_scale"]),
        sericin_anchor=float(row["sericin_anchor"]),
        sericin_scale=float(row["sericin_scale"]),
        anchor_weights=(anchor[0], anchor[1], anchor[2]),
        current_weights=(current[0], current[1], current[2]),
        shadow_epoch_version=row["shadow_epoch_version"],
    )


class ReelEpochLedgerService:
    """Manages versioned reeling epochs, idempotent shard commits, retractions, and rollbacks."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._db_mode = self._configure_pragmas()
        with self._immediate_tx() as cur:
            for stmt in _SCHEMA_STATEMENTS:
                cur.execute(stmt)

    def _configure_pragmas(self) -> str:
        self._conn.execute("PRAGMA busy_timeout=5000").close()
        if self._db_path == ":memory:":
            return "memory"
        mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
        self._conn.execute("PRAGMA synchronous=NORMAL")
        return str(mode_row[0]).lower() if mode_row else "wal"

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            finally:
                cur.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def ensure_initial_epoch(self, spec: EpochSpec) -> EpochSpec:
        """Bootstrap epoch 1 if ledger is empty; otherwise return active epoch."""
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT * FROM reel_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if row is not None:
                return _row_to_epoch(row)
            cur.execute(_INSERT_EPOCH_SQL, _epoch_params(spec, spec.revision))
            return spec

    def get_active_epoch(self) -> EpochSpec:
        """Fetch currently active epoch specification."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM reel_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise EpochStateError("no active epoch initialized in ledger")
            return _row_to_epoch(row)

    def get_epoch(self, epoch_version: int) -> EpochSpec:
        """Fetch a specific epoch version."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM reel_epochs WHERE epoch_version = ?", (epoch_version,)
            ).fetchone()
            if row is None:
                raise EpochStateError(f"epoch version {epoch_version} does not exist")
            return _row_to_epoch(row)

    def advance_epoch(self, new_spec: EpochSpec, expected_revision: int) -> EpochSpec:
        """Activate a new process epoch version guarded by optimistic revision lock."""
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT * FROM reel_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if active is None:
                raise EpochStateError("cannot advance before initializing an epoch")
            current_rev = int(active["revision"])
            if current_rev != expected_revision:
                raise OptimisticLockError(
                    f"stale revision {expected_revision}, current active revision is {current_rev}"
                )
            if new_spec.epoch_version <= int(active["epoch_version"]):
                raise EpochStateError("new epoch_version must exceed current active epoch_version")
            next_rev = current_rev + 1
            cur.execute("UPDATE reel_epochs SET is_active = 0 WHERE is_active = 1")
            cur.execute(_INSERT_EPOCH_SQL, _epoch_params(new_spec, next_rev))
            row = cur.execute(
                "SELECT * FROM reel_epochs WHERE epoch_version = ?", (new_spec.epoch_version,)
            ).fetchone()
            return _row_to_epoch(row)

    def record_commit(
        self,
        epoch_version: int,
        commit_key: str,
        shard_payload: dict[str, Any],
        feed_digest: str,
        updated_weights: tuple[float, float, float],
        expected_revision: int | None = None,
    ) -> CommitReceipt:
        """Persist shard commit idempotently under BEGIN IMMEDIATE optimistic lock."""
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT * FROM reel_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if active is None:
                raise EpochStateError("no active epoch in ledger")
            active_ver, current_rev = int(active["epoch_version"]), int(active["revision"])
            if active_ver != epoch_version:
                raise EpochStateError(f"stale epoch commit {epoch_version}; active epoch is {active_ver}")

            existing = cur.execute(
                "SELECT feed_digest FROM basin_commits WHERE epoch_version = ? AND commit_key = ?",
                (epoch_version, commit_key),
            ).fetchone()
            if existing is not None:
                return CommitReceipt(epoch_version, commit_key, current_rev, True, str(existing["feed_digest"]))
            if expected_revision is not None and current_rev != expected_revision:
                raise OptimisticLockError(
                    f"stale revision {expected_revision}, current active revision is {current_rev}"
                )

            next_rev = current_rev + 1
            cur.execute(
                "INSERT INTO basin_commits (epoch_version, commit_key, shard_payload_json, feed_digest, created_at_ms) "
                "VALUES (?, ?, ?, ?, ?)",
                (epoch_version, commit_key, json.dumps(shard_payload, sort_keys=True), feed_digest, _now_ms()),
            )
            cur.execute(
                "UPDATE reel_epochs SET current_weights_json = ?, revision = ? WHERE epoch_version = ?",
                (json.dumps(list(updated_weights)), next_rev, epoch_version),
            )
            return CommitReceipt(epoch_version, commit_key, next_rev, False, feed_digest)

    def retract_commit(
        self,
        commit_key: str,
        reason: str,
        expected_revision: int | None = None,
    ) -> RetractionReceipt:
        """Idempotently retract an already committed shard on the active epoch."""
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT * FROM reel_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if active is None:
                raise EpochStateError("no active epoch in ledger")
            active_ver, current_rev = int(active["epoch_version"]), int(active["revision"])

            already = cur.execute(
                "SELECT epoch_version, reason FROM retraction_log WHERE commit_key = ?", (commit_key,)
            ).fetchone()
            if already is not None:
                return RetractionReceipt(int(already["epoch_version"]), commit_key, current_rev, True, str(already["reason"]), None)
            if expected_revision is not None and current_rev != expected_revision:
                raise OptimisticLockError(
                    f"stale revision {expected_revision}, current active revision is {current_rev}"
                )

            row = cur.execute(
                "SELECT shard_payload_json FROM basin_commits WHERE epoch_version = ? AND commit_key = ?",
                (active_ver, commit_key),
            ).fetchone()
            if row is None:
                raise EpochStateError(f"commit_key '{commit_key}' not found in active epoch {active_ver}")

            next_rev = current_rev + 1
            cur.execute(
                "INSERT INTO retraction_log (epoch_version, commit_key, reason, retracted_at_ms) VALUES (?, ?, ?, ?)",
                (active_ver, commit_key, reason, _now_ms()),
            )
            cur.execute("UPDATE reel_epochs SET revision = ? WHERE epoch_version = ?", (next_rev, active_ver))
            return RetractionReceipt(active_ver, commit_key, next_rev, False, reason, json.loads(row["shard_payload_json"]))

    def rollback_to_epoch(self, target_epoch: int, expected_revision: int) -> RollbackReceipt:
        """Atomically roll back active processing to a prior epoch and restore anchor weights."""
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT * FROM reel_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if active is None:
                raise EpochStateError("no active epoch in ledger")
            current_rev, prev_ver = int(active["revision"]), int(active["epoch_version"])
            if current_rev != expected_revision:
                raise OptimisticLockError(
                    f"stale revision {expected_revision}, current active revision is {current_rev}"
                )
            target = cur.execute("SELECT * FROM reel_epochs WHERE epoch_version = ?", (target_epoch,)).fetchone()
            if target is None:
                raise EpochStateError(f"target rollback epoch {target_epoch} not found")

            next_rev = current_rev + 1
            aw = tuple(float(v) for v in json.loads(target["anchor_weights_json"]))
            restored = (aw[0], aw[1], aw[2])
            cur.execute("UPDATE reel_epochs SET is_active = 0 WHERE is_active = 1")
            cur.execute(
                "UPDATE reel_epochs SET is_active = 1, revision = ?, current_weights_json = ? WHERE epoch_version = ?",
                (next_rev, json.dumps(list(restored)), target_epoch),
            )
            return RollbackReceipt(prev_ver, target_epoch, next_rev, restored)

    def update_epoch_weights(
        self,
        epoch_version: int,
        weights: tuple[float, float, float],
        expected_revision: int | None = None,
    ) -> int:
        """Persist recomputed weights after retraction or rollback replay."""
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT revision FROM reel_epochs WHERE epoch_version = ?", (epoch_version,)).fetchone()
            if row is None:
                raise EpochStateError(f"epoch {epoch_version} not found")
            current_rev = int(row["revision"])
            if expected_revision is not None and current_rev != expected_revision:
                raise OptimisticLockError(
                    f"stale revision {expected_revision}, current revision is {current_rev}"
                )
            next_rev = current_rev + 1
            cur.execute(
                "UPDATE reel_epochs SET current_weights_json = ?, revision = ? WHERE epoch_version = ?",
                (json.dumps(list(weights)), next_rev, epoch_version),
            )
            return next_rev

    def list_effective_commits(self, epoch_version: int) -> list[CommittedShardRecord]:
        """Return all non-retracted commits for an epoch in deterministic order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.epoch_version, c.commit_key, c.shard_payload_json, c.feed_digest, c.created_at_ms "
                "FROM basin_commits c LEFT JOIN retraction_log r ON r.commit_key = c.commit_key "
                "WHERE c.epoch_version = ? AND r.commit_key IS NULL ORDER BY c.id ASC",
                (epoch_version,),
            ).fetchall()
            return [
                CommittedShardRecord(
                    int(r["id"]), int(r["epoch_version"]), str(r["commit_key"]),
                    json.loads(r["shard_payload_json"]), str(r["feed_digest"]), int(r["created_at_ms"]),
                )
                for r in rows
            ]

    def ledger_snapshot(self) -> LedgerSnapshot:
        """Build a consistent diagnostic snapshot of active epoch and commit counters."""
        with self._lock:
            active = self.get_active_epoch()
            total_epochs = int(self._conn.execute("SELECT COUNT(*) FROM reel_epochs").fetchone()[0])
            retraction_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM retraction_log WHERE epoch_version = ?", (active.epoch_version,)
                ).fetchone()[0]
            )
            eff = self._conn.execute(
                "SELECT c.commit_key FROM basin_commits c LEFT JOIN retraction_log r ON r.commit_key = c.commit_key "
                "WHERE c.epoch_version = ? AND r.commit_key IS NULL ORDER BY c.id DESC",
                (active.epoch_version,),
            ).fetchall()
            return LedgerSnapshot(
                self._db_mode, active, total_epochs, len(eff), retraction_count,
                tuple(str(r["commit_key"]) for r in eff[:10]),
            )
