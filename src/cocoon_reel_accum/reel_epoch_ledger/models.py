"""Data contracts for SQLite WAL epoch ledger, commits, retractions, and rollbacks."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from cocoon_reel_accum.filature_shard_sum.models import ShardAccumulator


class OptimisticLockError(RuntimeError):
    """Raised when a concurrent transaction modifies the active epoch revision."""


class EpochStateError(ValueError):
    """Raised when an epoch transition, commit, or retraction violates ledger state."""


class RetentionWindowError(EpochStateError):
    """Raised when a commit has been archived and is outside the retraction window."""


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


@dataclass(frozen=True)
class CheckpointRecord:
    """Durable replay checkpoint: aggregate of commits archived before the retained window."""

    epoch_version: int
    through_commit_id: int
    archived_sha256: str
    archived_commit_count: int
    clean_count: int
    outlier_count: int
    masked_count: int
    weight_mass: Decimal
    grad_tension: Decimal
    grad_sericin: Decimal
    grad_bias: Decimal
    weighted_loss: Decimal
    checkpoint_digest: str
    created_at_ms: int
    retract_window_start_commit_id: int = 0

    def to_accumulator(self) -> ShardAccumulator:
        """Rebuild the archived aggregate as a ShardAccumulator for incremental replay."""
        return ShardAccumulator(
            epoch_version=self.epoch_version,
            shard_count=self.archived_commit_count,
            retracted_count=0,
            clean_count=self.clean_count,
            outlier_count=self.outlier_count,
            masked_count=self.masked_count,
            weight_mass=self.weight_mass,
            grad_tension=self.grad_tension,
            grad_sericin=self.grad_sericin,
            grad_bias=self.grad_bias,
            weighted_loss=self.weighted_loss,
        )


@dataclass(frozen=True)
class EpochAggregate:
    """Persisted exact aggregate of all effective (non-retracted) commits for one epoch."""

    epoch_version: int
    commit_count: int
    clean_count: int
    outlier_count: int
    masked_count: int
    weight_mass: Decimal
    grad_tension: Decimal
    grad_sericin: Decimal
    grad_bias: Decimal
    weighted_loss: Decimal

    def to_accumulator(self) -> ShardAccumulator:
        """Rebuild the persisted aggregate as a ShardAccumulator."""
        return ShardAccumulator(
            epoch_version=self.epoch_version,
            shard_count=self.commit_count,
            retracted_count=0,
            clean_count=self.clean_count,
            outlier_count=self.outlier_count,
            masked_count=self.masked_count,
            weight_mass=self.weight_mass,
            grad_tension=self.grad_tension,
            grad_sericin=self.grad_sericin,
            grad_bias=self.grad_bias,
            weighted_loss=self.weighted_loss,
        )


@dataclass(frozen=True)
class RetentionPolicy:
    """System-adjudicated balance between fast reconciliation and retraction window depth."""

    enabled: bool = True
    archive_trigger_commits: int = 256
    retain_last_commits: int = 64

    def __post_init__(self) -> None:
        if self.archive_trigger_commits <= 0:
            raise ValueError("archive_trigger_commits must be positive")
        if self.retain_last_commits <= 0:
            raise ValueError("retain_last_commits must be positive")
        if self.archive_trigger_commits <= self.retain_last_commits:
            raise ValueError("archive_trigger_commits must exceed retain_last_commits")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the retention decision inputs for audit."""
        return {
            "enabled": self.enabled,
            "archive_trigger_commits": self.archive_trigger_commits,
            "retain_last_commits": self.retain_last_commits,
        }


@dataclass(frozen=True)
class ArchiveReceipt:
    """Audit evidence emitted whenever archived commit details are compacted into a checkpoint."""

    epoch_version: int
    archived_commit_count: int
    retained_commit_count: int
    archived_sha256: str
    checkpoint_commit_id: int
    revision: int
    retention_policy: RetentionPolicy
    archive_seq: int
    retract_window_start_commit_id: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize archive receipt for CLI/HTTP audit trail. No detail rows remain."""
        return {
            "epoch_version": self.epoch_version,
            "archived_commit_count": self.archived_commit_count,
            "retained_commit_count": self.retained_commit_count,
            "archived_sha256": self.archived_sha256,
            "checkpoint_commit_id": self.checkpoint_commit_id,
            "revision": self.revision,
            "retention_policy": self.retention_policy.to_dict(),
            "archive_seq": self.archive_seq,
            "retract_window_start_commit_id": self.retract_window_start_commit_id,
        }
