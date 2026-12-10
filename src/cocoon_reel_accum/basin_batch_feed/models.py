"""Data contracts for reeling basin tension sampling and causal watermark masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReelSample:
    """Single filament tension and sericin reading from a silk reeling position."""

    sample_id: str
    basin_id: str
    position_id: str
    event_ts_ms: int
    sample_seq: int
    tension_cn: float | None
    sericin_ratio: float | None
    denier_error: float | None
    slub_score: float = 0.0
    filament_broken: bool = False
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, str, int, int, str]:
        """Return deterministic ordering key independent of arrival order."""
        return (
            self.basin_id,
            self.position_id,
            self.event_ts_ms,
            self.sample_seq,
            self.sample_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample to a plain dictionary."""
        return {
            "sample_id": self.sample_id,
            "basin_id": self.basin_id,
            "position_id": self.position_id,
            "event_ts_ms": self.event_ts_ms,
            "sample_seq": self.sample_seq,
            "tension_cn": self.tension_cn,
            "sericin_ratio": self.sericin_ratio,
            "denier_error": self.denier_error,
            "slub_score": self.slub_score,
            "filament_broken": self.filament_broken,
            "is_padding": self.is_padding,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ReelSample:
        """Parse and validate a sample dictionary."""
        return cls(
            sample_id=str(payload["sample_id"]),
            basin_id=str(payload["basin_id"]),
            position_id=str(payload["position_id"]),
            event_ts_ms=int(payload["event_ts_ms"]),
            sample_seq=int(payload.get("sample_seq", 0)),
            tension_cn=None if payload.get("tension_cn") is None else float(payload["tension_cn"]),
            sericin_ratio=None if payload.get("sericin_ratio") is None else float(payload["sericin_ratio"]),
            denier_error=None if payload.get("denier_error") is None else float(payload["denier_error"]),
            slub_score=float(payload.get("slub_score", 0.0)),
            filament_broken=bool(payload.get("filament_broken", False)),
            is_padding=bool(payload.get("is_padding", False)),
        )


@dataclass(frozen=True)
class FeedPolicy:
    """Causal watermark and sentinel masking policy for basin feed ingestion."""

    watermark_ts_ms: int
    sentinel_floor: float = -9000.0
    max_batch_size: int = 8192

    def __post_init__(self) -> None:
        if self.watermark_ts_ms < 0:
            raise ValueError("watermark_ts_ms must be non-negative")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")


@dataclass(frozen=True)
class MaskedSample:
    """Canonicalized reeling sample annotated with active validity mask."""

    sample: ReelSample
    active_mask: bool
    mask_reason: str
    canonical_rank: int


@dataclass(frozen=True)
class FeedBatch:
    """Canonical, watermark-fenced batch prepared for normalization."""

    batch_id: str
    epoch_version: int
    watermark_ts_ms: int
    records: tuple[MaskedSample, ...]
    future_quarantined: tuple[ReelSample, ...]
    active_count: int
    masked_count: int
    slot_offsets: tuple[int, ...]
    digest: str

    def active_records(self) -> tuple[MaskedSample, ...]:
        """Return only active non-masked records in canonical order."""
        return tuple(rec for rec in self.records if rec.active_mask)

    def summary(self) -> dict[str, Any]:
        """Return compact diagnostic summary for telemetry and API output."""
        return {
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "watermark_ts_ms": self.watermark_ts_ms,
            "total_in_window": len(self.records),
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "future_quarantined_count": len(self.future_quarantined),
            "digest": self.digest,
        }
