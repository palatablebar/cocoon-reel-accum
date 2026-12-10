"""Data models for shifted-center masked normalization of silk reeling features."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class NormPolicy:
    """Epoch-scoped scaling and zero-variance guard parameters."""

    epoch_version: int
    tension_anchor: float = 1_000_018.5
    tension_scale: float = 2.0
    sericin_anchor: float = 0.24
    sericin_scale: float = 0.05
    min_variance_eps: float = 1e-12
    use_epoch_anchor: bool = True

    def __post_init__(self) -> None:
        if self.tension_scale <= 0.0 or self.sericin_scale <= 0.0:
            raise ValueError("normalization scales must be positive")
        if self.min_variance_eps <= 0.0:
            raise ValueError("min_variance_eps must be positive")


@dataclass(frozen=True)
class FeatureMomentStats:
    """Exact shifted-center sufficient statistics safe under large baseline offsets."""

    count: int
    anchor: Decimal
    sum_diff: Decimal
    sum_sq_diff: Decimal
    zero_variance_guarded: bool

    def mean_decimal(self) -> Decimal:
        """Compute exact arithmetic mean in Decimal."""
        if self.count <= 0:
            return Decimal("0")
        return self.anchor + (self.sum_diff / Decimal(self.count))

    def variance_decimal(self) -> Decimal:
        """Compute exact population variance in shifted coordinates."""
        if self.count < 2:
            return Decimal("0")
        n = Decimal(self.count)
        raw_var = (self.sum_sq_diff - (self.sum_diff * self.sum_diff) / n) / n
        return raw_var if raw_var > Decimal("0") else Decimal("0")

    def std_float(self, min_variance_eps: float = 1e-12) -> float:
        """Return positive standard deviation or 1.0 when variance is guarded."""
        var = self.variance_decimal()
        if self.count < 2 or var <= Decimal(str(min_variance_eps)):
            return 1.0
        return float(var.sqrt())

    def to_dict(self) -> dict[str, Any]:
        """Serialize shifted statistics for diagnostics and reconciliation."""
        return {
            "count": self.count,
            "mean": float(self.mean_decimal()),
            "variance": float(self.variance_decimal()),
            "zero_variance_guarded": self.zero_variance_guarded,
        }


@dataclass(frozen=True)
class NormalizedSample:
    """Single masked and standardized reeling feature vector."""

    sample_id: str
    basin_id: str
    position_id: str
    event_ts_ms: int
    sample_seq: int
    active_mask: bool
    mask_reason: str
    norm_tension: float
    norm_sericin: float
    denier_error: float
    slub_score: float


@dataclass(frozen=True)
class NormalizedBatch:
    """Batch of standardized reeling samples with exact shifted moment diagnostics."""

    batch_id: str
    epoch_version: int
    samples: tuple[NormalizedSample, ...]
    tension_stats: FeatureMomentStats
    sericin_stats: FeatureMomentStats
    active_count: int
    masked_count: int
    slot_offsets: tuple[int, ...]
    empty_bucket_guarded: bool

    def summary(self) -> dict[str, Any]:
        """Return compact normalization summary."""
        return {
            "batch_id": self.batch_id,
            "epoch_version": self.epoch_version,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "empty_bucket_guarded": self.empty_bucket_guarded,
            "tension_stats": self.tension_stats.to_dict(),
            "sericin_stats": self.sericin_stats.to_dict(),
        }
