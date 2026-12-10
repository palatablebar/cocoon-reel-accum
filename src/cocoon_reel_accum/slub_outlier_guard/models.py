"""Data contracts for slub impulse outlier guarding and stable confidence weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SlubGuardPolicy:
    """Epoch-scoped thresholds and temperature scaling for slub impulse guarding."""

    epoch_version: int
    slub_threshold: float = 8.0
    tension_residual_cap: float = 6.0
    temp_scale: float = 1.5
    weight_floor: float = 1e-6
    shard_outlier_ratio_limit: float = 0.65
    quarantine_whole_position: bool = False
    adaptive_decay_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.temp_scale <= 0.0:
            raise ValueError("temp_scale must be positive")
        if self.weight_floor < 0.0:
            raise ValueError("weight_floor must be non-negative")
        if not (0.0 < self.shard_outlier_ratio_limit <= 1.0):
            raise ValueError("shard_outlier_ratio_limit must be in (0, 1]")


@dataclass(frozen=True)
class GuardedSample:
    """Normalized reeling sample annotated with outlier status and bounded reliability weight."""

    sample_id: str
    basin_id: str
    position_id: str
    event_ts_ms: int
    sample_seq: int
    active_mask: bool
    is_outlier: bool
    isolation_reason: str
    norm_tension: float
    norm_sericin: float
    denier_error: float
    effective_slub_score: float
    reliability_weight: float
    attention_share: float


@dataclass(frozen=True)
class GuardedBatch:
    """Batch after slub outlier isolation and overflow-safe weight normalization."""

    batch_id: str
    epoch_version: int
    samples: tuple[GuardedSample, ...]
    isolated_sample_ids: tuple[str, ...]
    flagged_positions: tuple[str, ...]
    active_clean_count: int
    outlier_count: int
    masked_count: int
    attention_sum: float
    slot_offsets: tuple[int, ...]

    def summary(self) -> dict[str, Any]:
        """Return compact telemetry summary for slub outlier isolation."""
        return {
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "active_clean_count": self.active_clean_count,
            "outlier_count": self.outlier_count,
            "masked_count": self.masked_count,
            "flagged_positions": list(self.flagged_positions),
            "attention_sum": self.attention_sum,
        }
