"""Data contracts for quantized fixed-precision Decimal shard accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Any

DECIMAL_PREC = 28
DECIMAL_QUANTUM = Decimal("0.000000000000000001")


def quantize_decimal(value: float | Decimal | str) -> Decimal:
    """Convert scalar to a fixed-precision 18-decimal-place Decimal."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN
        dec = value if isinstance(value, Decimal) else Decimal(repr(float(value)) if isinstance(value, float) else str(value))
        return dec.quantize(DECIMAL_QUANTUM)


@dataclass(frozen=True)
class ShardContribution:
    """Exact quantized gradient and loss contribution from one committed shard or micro-batch."""

    shard_key: str
    epoch_version: int
    clean_count: int
    outlier_count: int
    masked_count: int
    weight_mass: Decimal
    grad_tension: Decimal
    grad_sericin: Decimal
    grad_bias: Decimal
    weighted_loss: Decimal
    slot_offsets: tuple[int, ...] = (0, 0)

    def as_mean_gradients(self) -> tuple[float, float, float]:
        """Compute normalized mean gradient vector safely when weight_mass > 0."""
        if self.clean_count <= 0 or self.weight_mass <= Decimal("0"):
            return (0.0, 0.0, 0.0)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return (
                float(self.grad_tension / self.weight_mass),
                float(self.grad_sericin / self.weight_mass),
                float(self.grad_bias / self.weight_mass),
            )

    def mean_loss(self) -> float:
        """Compute normalized weighted squared error loss."""
        if self.clean_count <= 0 or self.weight_mass <= Decimal("0"):
            return 0.0
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return float(self.weighted_loss / self.weight_mass)

    def to_storage_dict(self) -> dict[str, Any]:
        """Serialize exact quantized Decimal strings for SQLite ledger persistence."""
        return {
            "shard_key": self.shard_key,
            "epoch_version": self.epoch_version,
            "clean_count": self.clean_count,
            "outlier_count": self.outlier_count,
            "masked_count": self.masked_count,
            "weight_mass": str(self.weight_mass),
            "grad_tension": str(self.grad_tension),
            "grad_sericin": str(self.grad_sericin),
            "grad_bias": str(self.grad_bias),
            "weighted_loss": str(self.weighted_loss),
        }

    @classmethod
    def from_storage_dict(cls, payload: dict[str, Any]) -> ShardContribution:
        """Reconstruct exact quantized contribution from persisted string fields."""
        return cls(
            shard_key=str(payload["shard_key"]),
            epoch_version=int(payload["epoch_version"]),
            clean_count=int(payload["clean_count"]),
            outlier_count=int(payload["outlier_count"]),
            masked_count=int(payload["masked_count"]),
            weight_mass=quantize_decimal(str(payload["weight_mass"])),
            grad_tension=quantize_decimal(str(payload["grad_tension"])),
            grad_sericin=quantize_decimal(str(payload["grad_sericin"])),
            grad_bias=quantize_decimal(str(payload["grad_bias"])),
            weighted_loss=quantize_decimal(str(payload["weighted_loss"])),
        )


@dataclass(frozen=True)
class ShardAccumulator:
    """Order-invariant fixed-precision accumulator across micro-batches and position shards."""

    epoch_version: int
    shard_count: int
    retracted_count: int
    clean_count: int
    outlier_count: int
    masked_count: int
    weight_mass: Decimal
    grad_tension: Decimal
    grad_sericin: Decimal
    grad_bias: Decimal
    weighted_loss: Decimal

    @classmethod
    def empty(cls, epoch_version: int) -> ShardAccumulator:
        """Construct zeroed accumulator anchored to an epoch version."""
        zero = quantize_decimal(Decimal("0"))
        return cls(
            epoch_version=epoch_version,
            shard_count=0,
            retracted_count=0,
            clean_count=0,
            outlier_count=0,
            masked_count=0,
            weight_mass=zero,
            grad_tension=zero,
            grad_sericin=zero,
            grad_bias=zero,
            weighted_loss=zero,
        )

    def mean_gradients(self) -> tuple[float, float, float]:
        """Compute normalized mean gradient vector across all accumulated shards."""
        if self.clean_count <= 0 or self.weight_mass <= Decimal("0"):
            return (0.0, 0.0, 0.0)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return (
                float(self.grad_tension / self.weight_mass),
                float(self.grad_sericin / self.weight_mass),
                float(self.grad_bias / self.weight_mass),
            )

    def mean_loss(self) -> float:
        """Compute weighted average loss across all accumulated shards."""
        if self.clean_count <= 0 or self.weight_mass <= Decimal("0"):
            return 0.0
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return float(self.weighted_loss / self.weight_mass)

    def to_dict(self) -> dict[str, Any]:
        """Serialize accumulator summary for API responses and audits."""
        return {
            "epoch_version": self.epoch_version,
            "shard_count": self.shard_count,
            "retracted_count": self.retracted_count,
            "clean_count": self.clean_count,
            "outlier_count": self.outlier_count,
            "masked_count": self.masked_count,
            "weight_mass": str(self.weight_mass),
            "mean_gradients": list(self.mean_gradients()),
            "mean_loss": self.mean_loss(),
        }


@dataclass(frozen=True)
class ShardReductionReport:
    """Result of comparing two accumulators or reconciling shards."""

    epoch_version: int
    reconciled: bool
    max_abs_delta: float
    left_clean_count: int
    right_clean_count: int
    snapshot_seq: int = 0
