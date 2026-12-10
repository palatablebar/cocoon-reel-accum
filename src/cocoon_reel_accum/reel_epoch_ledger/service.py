"""SQLite WAL event-sourced ledger with BEGIN IMMEDIATE optimistic locking.

Retraction records are scoped to ``(epoch_version, commit_key)`` so a retraction in
one rules epoch can never shadow a same-named shard in another epoch. Reconciliation
replays a durable aggregate / archive checkpoint plus the retained detail window, so
long shifts stay O(window) while any epoch still reports real numeric deviation.

Archiving compacts old commit details into an exact Decimal checkpoint and leaves an
audit receipt (hash chain) behind. The retention policy is the system's adjudication
between fast reconciliation (fewer detail rows) and a deep retroactive retraction
window; archived shards are outside that window and retraction is rejected with
``RetentionWindowError`` while the receipt proves what was compacted.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from decimal import Decimal
from typing import Any, Iterator

from .models import (
    ArchiveReceipt,
    CheckpointRecord,
    CommitReceipt,
    CommittedShardRecord,
    EpochAggregate,
    EpochSpec,
    EpochStateError,
    LedgerSnapshot,
    OptimisticLockError,
    RetentionPolicy,
    RetentionWindowError,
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
        "commit_key TEXT NOT NULL, reason TEXT NOT NULL, "
        "retracted_at_ms INTEGER NOT NULL, "
        "UNIQUE(epoch_version, commit_key))"
    ),
    (
        "CREATE TABLE IF NOT EXISTS epoch_aggregates ("
        "epoch_version INTEGER PRIMARY KEY, commit_count INTEGER NOT NULL, "
        "clean_count INTEGER NOT NULL, outlier_count INTEGER NOT NULL, "
        "masked_count INTEGER NOT NULL, weight_mass TEXT NOT NULL, "
        "grad_tension TEXT NOT NULL, grad_sericin TEXT NOT NULL, "
        "grad_bias TEXT NOT NULL, weighted_loss TEXT NOT NULL, "
        "updated_at_ms INTEGER NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS archive_checkpoints ("
        "epoch_version INTEGER PRIMARY KEY, through_commit_id INTEGER NOT NULL, "
        "archived_sha256 TEXT NOT NULL, archived_commit_count INTEGER NOT NULL, "
        "clean_count INTEGER NOT NULL, outlier_count INTEGER NOT NULL, "
        "masked_count INTEGER NOT NULL, weight_mass TEXT NOT NULL, "
        "grad_tension TEXT NOT NULL, grad_sericin TEXT NOT NULL, "
        "grad_bias TEXT NOT NULL, weighted_loss TEXT NOT NULL, "
        "checkpoint_digest TEXT NOT NULL, retract_window_start_commit_id INTEGER NOT NULL, "
        "created_at_ms INTEGER NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS archive_audit ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_version INTEGER NOT NULL, "
        "archived_commit_count INTEGER NOT NULL, retained_commit_count INTEGER NOT NULL, "
        "archived_sha256 TEXT NOT NULL, checkpoint_commit_id INTEGER NOT NULL, "
        "archive_seq INTEGER NOT NULL, retention_policy_json TEXT NOT NULL, "
        "retract_window_start_commit_id INTEGER NOT NULL, "
        "revision INTEGER NOT NULL, created_at_ms INTEGER NOT NULL)"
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

_ZERO = Decimal("0")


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


def _decimal(value: Any) -> Decimal:
    from cocoon_reel_accum.filature_shard_sum.models import quantize_decimal

    return quantize_decimal(str(value))


def _aggregate_add(aggregate: dict[str, Any], payload: dict[str, Any], sign: int) -> dict[str, Any]:
    """Add or subtract an exact quantized shard payload from an aggregate dict."""
    out = dict(aggregate)
    out["commit_count"] = max(0, int(out["commit_count"]) + sign)
    for name in ("clean_count", "outlier_count", "masked_count"):
        out[name] = max(0, int(out[name]) + sign * int(payload.get(name, 0)))
    for name in ("weight_mass", "grad_tension", "grad_sericin", "grad_bias", "weighted_loss"):
        out[name] = _decimal(_decimal(out[name]) + sign * _decimal(payload.get(name, "0")))
    return out


def _aggregate_row(epoch_version: int) -> dict[str, Any]:
    return {
        "epoch_version": epoch_version,
        "commit_count": 0,
        "clean_count": 0,
        "outlier_count": 0,
        "masked_count": 0,
        "weight_mass": _ZERO,
        "grad_tension": _ZERO,
        "grad_sericin": _ZERO,
        "grad_bias": _ZERO,
        "weighted_loss": _ZERO,
    }


def _row_to_aggregate(row: sqlite3.Row) -> EpochAggregate:
    return EpochAggregate(
        epoch_version=int(row["epoch_version"]),
        commit_count=int(row["commit_count"]),
        clean_count=int(row["clean_count"]),
        outlier_count=int(row["outlier_count"]),
        masked_count=int(row["masked_count"]),
        weight_mass=_decimal(row["weight_mass"]),
        grad_tension=_decimal(row["grad_tension"]),
        grad_sericin=_decimal(row["grad_sericin"]),
        grad_bias=_decimal(row["grad_bias"]),
        weighted_loss=_decimal(row["weighted_loss"]),
    )


class ReelEpochLedgerService:
    """Manages versioned reeling epochs, idempotent shard commits, retractions, rollbacks, and archiving."""

    def __init__(
        self,
        db_path: str = ":memory:",
        retention_policy: RetentionPolicy | None = None,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._retention_policy = retention_policy or RetentionPolicy()
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._db_mode = self._configure_pragmas()
        with self._immediate_tx() as cur:
            self._migrate_legacy_retraction_scope(cur)
            for stmt in _SCHEMA_STATEMENTS:
                cur.execute(stmt)
            self._backfill_aggregates(cur)

    def _migrate_legacy_retraction_scope(self, cur: sqlite3.Cursor) -> None:
        """Upgrade a legacy retraction_log whose commit_key was globally UNIQUE.

        The legacy global uniqueness is what let an old-epoch retraction shadow a
        same-named shard in a newer epoch. Rebuild the table scoped by
        ``(epoch_version, commit_key)`` preserving every existing retraction.
        """
        table = cur.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='retraction_log'"
        ).fetchone()
        if table is None:
            return
        ddl = str(table["sql"]).lower()
        scoped = "unique(epoch_version, commit_key)" in ddl.replace(" ", "")
        global_unique = "commit_key text not null unique" in ddl or "unique(commit_key)" in ddl.replace(" ", "")
        if scoped and not global_unique:
            return
        cur.execute("ALTER TABLE retraction_log RENAME TO retraction_log_legacy")
        cur.execute(
            "CREATE TABLE retraction_log ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, epoch_version INTEGER NOT NULL, "
            "commit_key TEXT NOT NULL, reason TEXT NOT NULL, "
            "retracted_at_ms INTEGER NOT NULL, UNIQUE(epoch_version, commit_key))"
        )
        cur.execute(
            "INSERT OR IGNORE INTO retraction_log (epoch_version, commit_key, reason, retracted_at_ms) "
            "SELECT epoch_version, commit_key, reason, retracted_at_ms FROM retraction_log_legacy ORDER BY id ASC"
        )
        cur.execute("DROP TABLE retraction_log_legacy")

    def _backfill_aggregates(self, cur: sqlite3.Cursor) -> None:
        """Rebuild missing/empty epoch aggregates for a legacy ledger from retained commits."""
        for epoch_row in cur.execute("SELECT epoch_version FROM reel_epochs").fetchall():
            ver = int(epoch_row["epoch_version"])
            existing = cur.execute(
                "SELECT commit_count FROM epoch_aggregates WHERE epoch_version = ?", (ver,)
            ).fetchone()
            if existing is not None and int(existing["commit_count"]) > 0:
                continue
            rows = cur.execute(
                "SELECT c.shard_payload_json FROM basin_commits c LEFT JOIN retraction_log r "
                "ON r.epoch_version = c.epoch_version AND r.commit_key = c.commit_key "
                "WHERE c.epoch_version = ? AND r.commit_key IS NULL ORDER BY c.id ASC",
                (ver,),
            ).fetchall()
            checkpoint = cur.execute(
                "SELECT * FROM archive_checkpoints WHERE epoch_version = ?", (ver,)
            ).fetchone()
            if not rows and checkpoint is None:
                continue
            agg = self._checkpoint_dict(checkpoint, ver)
            for row in rows:
                agg = _aggregate_add(agg, json.loads(row["shard_payload_json"]), +1)
            self._write_aggregate(cur, ver, agg)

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

    @property
    def retention_policy(self) -> RetentionPolicy:
        """Return the system retention/archiving adjudication policy."""
        return self._retention_policy

    # ------------------------------------------------------------------ epochs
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

    # ------------------------------------------------------------------ commits
    def record_commit(
        self,
        epoch_version: int,
        commit_key: str,
        shard_payload: dict[str, Any],
        feed_digest: str,
        updated_weights: tuple[float, float, float],
        expected_revision: int | None = None,
    ) -> CommitReceipt:
        """Persist shard commit idempotently and fold it into the exact epoch aggregate."""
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
            self._write_aggregate(
                cur, epoch_version, _aggregate_add(self._read_aggregate_dict(cur, epoch_version), shard_payload, +1)
            )
            cur.execute(
                "UPDATE reel_epochs SET current_weights_json = ?, revision = ? WHERE epoch_version = ?",
                (json.dumps(list(updated_weights)), next_rev, epoch_version),
            )
            return CommitReceipt(epoch_version, commit_key, next_rev, False, feed_digest)

    def _resolve_owning_epoch(
        self,
        cur: sqlite3.Cursor,
        commit_key: str,
        epoch_version: int | None,
    ) -> int:
        """Find the epoch a commit belongs to; never guess when the key is ambiguous."""
        if epoch_version is not None:
            return epoch_version
        active_row = cur.execute("SELECT epoch_version FROM reel_epochs WHERE is_active = 1 LIMIT 1").fetchone()
        if active_row is None:
            raise EpochStateError("no active epoch in ledger")
        active_ver = int(active_row["epoch_version"])
        if self._is_retained(cur, active_ver, commit_key):
            return active_ver
        owned = cur.execute(
            "SELECT DISTINCT epoch_version FROM basin_commits WHERE commit_key = ?", (commit_key,)
        ).fetchall()
        owners = [int(r["epoch_version"]) for r in owned]
        if len(owners) == 1:
            return owners[0]
        if len(owners) > 1:
            raise EpochStateError(
                f"commit_key '{commit_key}' is ambiguous across epochs {sorted(owners)}; "
                "specify epoch_version to retract"
            )
        already = cur.execute(
            "SELECT epoch_version FROM retraction_log WHERE commit_key = ? ORDER BY id DESC LIMIT 1",
            (commit_key,),
        ).fetchone()
        if already is not None:
            return int(already["epoch_version"])
        checkpoint = cur.execute(
            "SELECT epoch_version FROM archive_checkpoints WHERE epoch_version = ?", (active_ver,)
        ).fetchone()
        if checkpoint is not None:
            raise RetentionWindowError(
                f"commit_key '{commit_key}' is not retained in epoch {active_ver}; it may have been "
                "archived and is outside the retraction window"
            )
        raise EpochStateError(f"commit_key '{commit_key}' not found in ledger")

    def _is_retained(self, cur: sqlite3.Cursor, epoch_version: int, commit_key: str) -> bool:
        return cur.execute(
            "SELECT 1 FROM basin_commits WHERE epoch_version = ? AND commit_key = ?",
            (epoch_version, commit_key),
        ).fetchone() is not None

    def retract_commit(
        self,
        commit_key: str,
        reason: str,
        expected_revision: int | None = None,
        epoch_version: int | None = None,
    ) -> RetractionReceipt:
        """Idempotently retract a committed shard on its own epoch only."""
        with self._immediate_tx() as cur:
            owning_ver = self._resolve_owning_epoch(cur, commit_key, epoch_version)
            epoch_row = cur.execute(
                "SELECT revision FROM reel_epochs WHERE epoch_version = ?", (owning_ver,)
            ).fetchone()
            if epoch_row is None:
                raise EpochStateError(f"epoch version {owning_ver} does not exist")
            current_rev = int(epoch_row["revision"])

            already = cur.execute(
                "SELECT epoch_version, reason FROM retraction_log WHERE epoch_version = ? AND commit_key = ?",
                (owning_ver, commit_key),
            ).fetchone()
            if already is not None:
                return RetractionReceipt(
                    int(already["epoch_version"]), commit_key, current_rev, True, str(already["reason"]), None
                )
            if expected_revision is not None and current_rev != expected_revision:
                raise OptimisticLockError(
                    f"stale revision {expected_revision}, current revision is {current_rev}"
                )

            row = cur.execute(
                "SELECT shard_payload_json FROM basin_commits WHERE epoch_version = ? AND commit_key = ?",
                (owning_ver, commit_key),
            ).fetchone()
            if row is None:
                checkpoint = cur.execute(
                    "SELECT through_commit_id, archived_sha256 FROM archive_checkpoints WHERE epoch_version = ?",
                    (owning_ver,),
                ).fetchone()
                if checkpoint is not None:
                    raise RetentionWindowError(
                        f"commit_key '{commit_key}' in epoch {owning_ver} was archived through commit id "
                        f"{int(checkpoint['through_commit_id'])} and is outside the retraction window "
                        f"(archived_sha256={str(checkpoint['archived_sha256'])[:16]})"
                    )
                raise EpochStateError(f"commit_key '{commit_key}' not found in epoch {owning_ver}")

            payload = json.loads(row["shard_payload_json"])
            next_rev = current_rev + 1
            cur.execute(
                "INSERT INTO retraction_log (epoch_version, commit_key, reason, retracted_at_ms) VALUES (?, ?, ?, ?)",
                (owning_ver, commit_key, reason, _now_ms()),
            )
            self._write_aggregate(
                cur, owning_ver, _aggregate_add(self._read_aggregate_dict(cur, owning_ver), payload, -1)
            )
            cur.execute("UPDATE reel_epochs SET revision = ? WHERE epoch_version = ?", (next_rev, owning_ver))
            return RetractionReceipt(owning_ver, commit_key, next_rev, False, reason, payload)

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

    # -------------------------------------------------------------- aggregates
    def _read_aggregate_dict(self, cur: sqlite3.Cursor, epoch_version: int) -> dict[str, Any]:
        row = cur.execute("SELECT * FROM epoch_aggregates WHERE epoch_version = ?", (epoch_version,)).fetchone()
        if row is None:
            return _aggregate_row(epoch_version)
        return {
            "epoch_version": epoch_version,
            "commit_count": int(row["commit_count"]),
            "clean_count": int(row["clean_count"]),
            "outlier_count": int(row["outlier_count"]),
            "masked_count": int(row["masked_count"]),
            "weight_mass": _decimal(row["weight_mass"]),
            "grad_tension": _decimal(row["grad_tension"]),
            "grad_sericin": _decimal(row["grad_sericin"]),
            "grad_bias": _decimal(row["grad_bias"]),
            "weighted_loss": _decimal(row["weighted_loss"]),
        }

    def _write_aggregate(self, cur: sqlite3.Cursor, epoch_version: int, agg: dict[str, Any]) -> None:
        cur.execute(
            "INSERT INTO epoch_aggregates (epoch_version, commit_count, clean_count, outlier_count, "
            "masked_count, weight_mass, grad_tension, grad_sericin, grad_bias, weighted_loss, updated_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(epoch_version) DO UPDATE SET commit_count=excluded.commit_count, "
            "clean_count=excluded.clean_count, outlier_count=excluded.outlier_count, "
            "masked_count=excluded.masked_count, weight_mass=excluded.weight_mass, "
            "grad_tension=excluded.grad_tension, grad_sericin=excluded.grad_sericin, "
            "grad_bias=excluded.grad_bias, weighted_loss=excluded.weighted_loss, "
            "updated_at_ms=excluded.updated_at_ms",
            (
                epoch_version, int(agg["commit_count"]), int(agg["clean_count"]),
                int(agg["outlier_count"]), int(agg["masked_count"]),
                str(_decimal(agg["weight_mass"])), str(_decimal(agg["grad_tension"])),
                str(_decimal(agg["grad_sericin"])), str(_decimal(agg["grad_bias"])),
                str(_decimal(agg["weighted_loss"])), _now_ms(),
            ),
        )

    def epoch_aggregate(self, epoch_version: int) -> EpochAggregate:
        """Return the persisted exact aggregate for one epoch."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM epoch_aggregates WHERE epoch_version = ?", (epoch_version,)
            ).fetchone()
            if row is None:
                agg = _aggregate_row(epoch_version)
                return EpochAggregate(
                    epoch_version=epoch_version,
                    commit_count=0, clean_count=0, outlier_count=0, masked_count=0,
                    weight_mass=agg["weight_mass"], grad_tension=agg["grad_tension"],
                    grad_sericin=agg["grad_sericin"], grad_bias=agg["grad_bias"],
                    weighted_loss=agg["weighted_loss"],
                )
            return _row_to_aggregate(row)

    def replay_epoch_accumulator(self, epoch_version: int) -> Any:
        """Rebuild an epoch accumulator in O(1) from the persisted exact aggregate."""
        return self.epoch_aggregate(epoch_version).to_accumulator()

    def replay_from_checkpoint_and_window(self, epoch_version: int) -> Any:
        """Rebuild one epoch from its archive checkpoint plus the retained detail window.

        This reference is derived independently of ``epoch_aggregates`` so reconciliation
        can detect real deviation (tampering, dropped/lost commits) in any epoch. Cost is
        O(retained window) rather than O(lifetime commits).
        """
        from cocoon_reel_accum.filature_shard_sum import FilatureShardSumService, ShardAccumulator, ShardContribution

        reducer = FilatureShardSumService(max_history_shards=1)
        checkpoint = self.get_checkpoint(epoch_version)
        acc = checkpoint.to_accumulator() if checkpoint is not None else ShardAccumulator.empty(epoch_version)
        for rec in self.list_effective_commits(epoch_version):
            acc = reducer.add_contribution(
                acc, ShardContribution.from_storage_dict(rec.shard_payload), retain=False
            )
        return acc

    # --------------------------------------------------------------- retention
    def list_effective_commits(self, epoch_version: int) -> list[CommittedShardRecord]:
        """Return all non-retracted retained commits for an epoch in deterministic order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.epoch_version, c.commit_key, c.shard_payload_json, c.feed_digest, c.created_at_ms "
                "FROM basin_commits c LEFT JOIN retraction_log r "
                "ON r.epoch_version = c.epoch_version AND r.commit_key = c.commit_key "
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

    def get_checkpoint(self, epoch_version: int) -> CheckpointRecord | None:
        """Fetch the archive checkpoint for one epoch if details have been compacted."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM archive_checkpoints WHERE epoch_version = ?", (epoch_version,)
            ).fetchone()
            if row is None:
                return None
            return CheckpointRecord(
                epoch_version=int(row["epoch_version"]),
                through_commit_id=int(row["through_commit_id"]),
                archived_sha256=str(row["archived_sha256"]),
                archived_commit_count=int(row["archived_commit_count"]),
                clean_count=int(row["clean_count"]),
                outlier_count=int(row["outlier_count"]),
                masked_count=int(row["masked_count"]),
                weight_mass=_decimal(row["weight_mass"]),
                grad_tension=_decimal(row["grad_tension"]),
                grad_sericin=_decimal(row["grad_sericin"]),
                grad_bias=_decimal(row["grad_bias"]),
                weighted_loss=_decimal(row["weighted_loss"]),
                checkpoint_digest=str(row["checkpoint_digest"]),
                created_at_ms=int(row["created_at_ms"]),
                retract_window_start_commit_id=int(row["retract_window_start_commit_id"]),
            )

    def archive_epoch(self, epoch_version: int, retain_last: int, trigger: int) -> ArchiveReceipt | None:
        """Compact old commit detail into a checkpoint; return audit receipt or None if idle."""
        with self._immediate_tx() as cur:
            epoch_row = cur.execute(
                "SELECT revision FROM reel_epochs WHERE epoch_version = ?", (epoch_version,)
            ).fetchone()
            if epoch_row is None:
                raise EpochStateError(f"epoch version {epoch_version} does not exist")
            revision = int(epoch_row["revision"])
            rows = cur.execute(
                "SELECT c.id, c.commit_key, c.shard_payload_json, c.feed_digest, c.created_at_ms "
                "FROM basin_commits c LEFT JOIN retraction_log r "
                "ON r.epoch_version = c.epoch_version AND r.commit_key = c.commit_key "
                "WHERE c.epoch_version = ? ORDER BY c.id ASC",
                (epoch_version,),
            ).fetchall()
            effective = [r for r in rows if self._is_effective(cur, epoch_version, str(r["commit_key"]))]
            if len(effective) <= max(trigger, retain_last):
                return None

            archive_rows = effective[: len(effective) - retain_last]
            through_id = int(archive_rows[-1]["id"])
            prev = cur.execute(
                "SELECT * FROM archive_checkpoints WHERE epoch_version = ?", (epoch_version,)
            ).fetchone()
            base = self._checkpoint_dict(prev, epoch_version)
            for r in archive_rows:
                base = _aggregate_add(base, json.loads(r["shard_payload_json"]), +1)
            batch_hasher = hashlib.sha256()
            prev_digest = str(prev["archived_sha256"]) if prev is not None else "0" * 64
            batch_hasher.update(prev_digest.encode("utf-8"))
            for r in archive_rows:
                batch_hasher.update(str(r["commit_key"]).encode("utf-8"))
                batch_hasher.update(str(r["shard_payload_json"]).encode("utf-8"))
            archived_sha256 = batch_hasher.hexdigest()
            checkpoint_digest = hashlib.sha256(
                f"{epoch_version}|{through_id}|{archived_sha256}|{base['commit_count']}|"
                f"{base['weight_mass']}|{base['grad_tension']}|{base['grad_sericin']}|{base['grad_bias']}|"
                f"{base['weighted_loss']}".encode("utf-8")
            ).hexdigest()[:16]

            retained_effective = len(effective) - len(archive_rows)
            window_start = through_id + 1
            cur.execute(
                "INSERT INTO archive_checkpoints (epoch_version, through_commit_id, archived_sha256, "
                "archived_commit_count, clean_count, outlier_count, masked_count, weight_mass, "
                "grad_tension, grad_sericin, grad_bias, weighted_loss, checkpoint_digest, "
                "retract_window_start_commit_id, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(epoch_version) DO UPDATE SET through_commit_id=excluded.through_commit_id, "
                "archived_sha256=excluded.archived_sha256, archived_commit_count=excluded.archived_commit_count, "
                "clean_count=excluded.clean_count, outlier_count=excluded.outlier_count, "
                "masked_count=excluded.masked_count, weight_mass=excluded.weight_mass, "
                "grad_tension=excluded.grad_tension, grad_sericin=excluded.grad_sericin, "
                "grad_bias=excluded.grad_bias, weighted_loss=excluded.weighted_loss, "
                "checkpoint_digest=excluded.checkpoint_digest, "
                "retract_window_start_commit_id=excluded.retract_window_start_commit_id, "
                "created_at_ms=excluded.created_at_ms",
                (
                    epoch_version, through_id, archived_sha256, base["commit_count"],
                    base["clean_count"], base["outlier_count"], base["masked_count"],
                    str(base["weight_mass"]), str(base["grad_tension"]), str(base["grad_sericin"]),
                    str(base["grad_bias"]), str(base["weighted_loss"]), checkpoint_digest,
                    window_start, _now_ms(),
                ),
            )
            for r in archive_rows:
                cur.execute(
                    "DELETE FROM basin_commits WHERE epoch_version = ? AND commit_key = ?",
                    (epoch_version, str(r["commit_key"])),
                )
            archive_seq = int(
                cur.execute("SELECT COALESCE(MAX(archive_seq), 0) + 1 FROM archive_audit").fetchone()[0]
            )
            policy = self._retention_policy
            cur.execute(
                "INSERT INTO archive_audit (epoch_version, archived_commit_count, retained_commit_count, "
                "archived_sha256, checkpoint_commit_id, archive_seq, retention_policy_json, "
                "retract_window_start_commit_id, revision, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    epoch_version, len(archive_rows), retained_effective, archived_sha256, through_id,
                    archive_seq, json.dumps(policy.to_dict(), sort_keys=True), window_start,
                    revision, _now_ms(),
                ),
            )
            return ArchiveReceipt(
                epoch_version=epoch_version,
                archived_commit_count=len(archive_rows),
                retained_commit_count=retained_effective,
                archived_sha256=archived_sha256,
                checkpoint_commit_id=through_id,
                revision=revision,
                retention_policy=policy,
                archive_seq=archive_seq,
                retract_window_start_commit_id=window_start,
            )

    def maybe_archive(
        self,
        epoch_version: int,
        policy: RetentionPolicy | None = None,
    ) -> ArchiveReceipt | None:
        """Apply the system retention policy: archive only when detail volume warrants it.

        The retained-detail count is derived in O(1) from the exact aggregate and the
        checkpoint cursor, so per-ingest adjudication never scans the commit history.
        """
        effective_policy = policy or self._retention_policy
        if not effective_policy.enabled:
            return None
        total = self.epoch_aggregate(epoch_version).commit_count
        checkpoint = self.get_checkpoint(epoch_version)
        archived = 0 if checkpoint is None else checkpoint.archived_commit_count
        retained = total - archived
        if retained <= max(effective_policy.archive_trigger_commits, effective_policy.retain_last_commits):
            return None
        return self.archive_epoch(
            epoch_version,
            retain_last=effective_policy.retain_last_commits,
            trigger=effective_policy.archive_trigger_commits,
        )

    def _is_effective(self, cur: sqlite3.Cursor, epoch_version: int, commit_key: str) -> bool:
        return cur.execute(
            "SELECT 1 FROM retraction_log WHERE epoch_version = ? AND commit_key = ?",
            (epoch_version, commit_key),
        ).fetchone() is None

    def _checkpoint_dict(self, prev: sqlite3.Row | None, epoch_version: int) -> dict[str, Any]:
        """Base aggregate for archive accumulation; empty epoch when no prior checkpoint."""
        if prev is None:
            return _aggregate_row(epoch_version)
        return {
            "commit_count": int(prev["archived_commit_count"]),
            "clean_count": int(prev["clean_count"]),
            "outlier_count": int(prev["outlier_count"]),
            "masked_count": int(prev["masked_count"]),
            "weight_mass": _decimal(prev["weight_mass"]),
            "grad_tension": _decimal(prev["grad_tension"]),
            "grad_sericin": _decimal(prev["grad_sericin"]),
            "grad_bias": _decimal(prev["grad_bias"]),
            "weighted_loss": _decimal(prev["weighted_loss"]),
        }

    def list_archive_receipts(self, epoch_version: int) -> list[ArchiveReceipt]:
        """Return all persisted archive audit receipts for one epoch."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM archive_audit WHERE epoch_version = ? ORDER BY archive_seq ASC",
                (epoch_version,),
            ).fetchall()
            return [
                ArchiveReceipt(
                    epoch_version=int(r["epoch_version"]),
                    archived_commit_count=int(r["archived_commit_count"]),
                    retained_commit_count=int(r["retained_commit_count"]),
                    archived_sha256=str(r["archived_sha256"]),
                    checkpoint_commit_id=int(r["checkpoint_commit_id"]),
                    revision=int(r["revision"]),
                    retention_policy=RetentionPolicy(
                        enabled=True,
                        archive_trigger_commits=int(
                            json.loads(r["retention_policy_json"]).get("archive_trigger_commits", 256)
                        ),
                        retain_last_commits=int(
                            json.loads(r["retention_policy_json"]).get("retain_last_commits", 64)
                        ),
                    ),
                    archive_seq=int(r["archive_seq"]),
                    retract_window_start_commit_id=int(r["retract_window_start_commit_id"]),
                )
                for r in rows
            ]

    # -------------------------------------------------------------- diagnostics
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
            effective = self.epoch_aggregate(active.epoch_version).commit_count
            eff = self._conn.execute(
                "SELECT c.commit_key FROM basin_commits c LEFT JOIN retraction_log r "
                "ON r.epoch_version = c.epoch_version AND r.commit_key = c.commit_key "
                "WHERE c.epoch_version = ? AND r.commit_key IS NULL ORDER BY c.id DESC",
                (active.epoch_version,),
            ).fetchall()
            return LedgerSnapshot(
                self._db_mode, active, total_epochs, effective, retraction_count,
                tuple(str(r["commit_key"]) for r in eff[:10]),
            )
