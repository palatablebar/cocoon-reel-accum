"""Data contracts for five-mode equivalence verification and O(N) streaming benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModeOutcome:
    """Numerical output for one batching/ordering execution mode."""

    mode_name: str
    clean_count: int
    mean_gradients: tuple[float, float, float]
    mean_loss: float
    final_weights: tuple[float, float, float]
    max_delta_vs_full: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize mode outcome for diagnostic JSON reporting."""
        return {
            "mode_name": self.mode_name,
            "clean_count": self.clean_count,
            "mean_gradients": list(self.mean_gradients),
            "mean_loss": self.mean_loss,
            "final_weights": list(self.final_weights),
            "max_delta_vs_full": self.max_delta_vs_full,
        }


@dataclass(frozen=True)
class FiveModeParityReport:
    """Comparison across single, micro-batch, full-batch, shuffled, and position-sharded runs."""

    epoch_version: int
    tolerance: float
    all_equivalent: bool
    max_abs_delta: float
    padding_invariant_delta: float
    offset_invariant_delta: float
    modes: tuple[ModeOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize full five-mode parity report."""
        return {
            "epoch_version": self.epoch_version,
            "tolerance": self.tolerance,
            "all_equivalent": self.all_equivalent,
            "max_abs_delta": self.max_abs_delta,
            "padding_invariant_delta": self.padding_invariant_delta,
            "offset_invariant_delta": self.offset_invariant_delta,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class MemoryBenchReport:
    """Throughput, P95 latency, and tracemalloc bounded memory benchmark report."""

    items: int
    batches: int
    elapsed_ms: float
    samples_per_sec: float
    p95_latency_ms: float
    peak_mem_kib: float
    double_scale_peak_kib: float
    memory_growth_ratio: float
    retained_shards: int
    linear_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics to JSON-safe dictionary."""
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "samples_per_sec": round(self.samples_per_sec, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "peak_mem_kib": round(self.peak_mem_kib, 2),
            "double_scale_peak_kib": round(self.double_scale_peak_kib, 2),
            "memory_growth_ratio": round(self.memory_growth_ratio, 3),
            "retained_shards": self.retained_shards,
            "linear_memory_ok": self.linear_memory_ok,
        }
