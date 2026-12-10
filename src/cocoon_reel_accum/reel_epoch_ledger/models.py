"""Data contracts for SQLite WAL epoch ledger, commits, retractions, and rollbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a concurrent transaction modifies the active epoch revision."""


class EpochStateError(ValueError):
    """Raised when an epoch transition, commit, or retraction violates ledger state."""


@dataclass(frozen=True)
class EpochSpec:
    """Versioned reeling process parameters and model anchor weights."""

    epoch_version: int
    revision: int
    watermark_ts_ms: int
    learning_rate: float = 0.08
    weight_decay: float = 0.005
    grad_clip_norm: float = 2.5
    slub_threshold: float = 8.0
    temp_scale: float = 1.5
    sentinel_floor: float = -9000.0
    tension_anchor: float = 1_000_018.5
    tension_scale: float = 2.0
    sericin_anchor: float = 0.24
    sericin_scale: float = 0.05
    anchor_weights: tuple[float, float, float] = (0.0, 0.0, 0.0)
    current_weights: tuple[float, float, float] = (0.0, 0.0, 0.0)
    shadow_epoch_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize epoch specification to JSON-safe dict."""
        return {
            "epoch_version": self.epoch_version,
            "revision": self.revision,
            "watermark_ts_ms": self.watermark_ts_ms,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
            "slub_threshold": self.slub_threshold,
            "temp_scale": self.temp_scale,
            "sentinel_floor": self.sentinel_floor,
            "tension_anchor": self.tension_anchor,
            "tension_scale": self.tension_scale,
            "sericin_anchor": self.sericin_anchor,
            "sericin_scale": self.sericin_scale,
            "anchor_weights": list(self.anchor_weights),
            "current_weights": list(self.current_weights),
            "shadow_epoch_version": self.shadow_epoch_version,
        }


@dataclass(frozen=True)
class CommittedShardRecord:
    """Persisted shard commit entry retrieved for event-sourced reconciliation."""

    commit_id: int
    epoch_version: int
    commit_key: str
    shard_payload: dict[str, Any]
    feed_digest: str
    created_at_ms: int


@dataclass(frozen=True)
class CommitReceipt:
    """Result returned when committing a batch shard into the SQLite WAL ledger."""

    epoch_version: int
    commit_key: str
    revision: int
    deduplicated: bool
    feed_digest: str


@dataclass(frozen=True)
class RetractionReceipt:
    """Result returned after retracting a late-faulty shard commit."""

    epoch_version: int
    commit_key: str
    revision: int
    deduplicated: bool
    reason: str
    retracted_payload: dict[str, Any] | None


@dataclass(frozen=True)
class RollbackReceipt:
    """Result returned after rolling back active processing to a prior epoch."""

    previous_epoch: int
    active_epoch: int
    revision: int
    restored_weights: tuple[float, float, float]


@dataclass(frozen=True)
class LedgerSnapshot:
    """Point-in-time summary of the SQLite WAL epoch ledger."""

    db_mode: str
    active_epoch: EpochSpec
    total_epochs: int
    effective_commit_count: int
    retraction_count: int
    recent_commit_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot for HTTP and CLI diagnostics."""
        return {
            "db_mode": self.db_mode,
            "active_epoch": self.active_epoch.to_dict(),
            "total_epochs": self.total_epochs,
            "effective_commit_count": self.effective_commit_count,
            "retraction_count": self.retraction_count,
            "recent_commit_keys": list(self.recent_commit_keys),
        }
