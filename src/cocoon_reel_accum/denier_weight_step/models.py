"""Data contracts for denier gradient accumulation stepping and epoch isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StepPolicy:
    """Epoch-scoped optimizer hyperparameters for denier control weight updates."""

    epoch_version: int
    learning_rate: float = 0.08
    weight_decay: float = 0.005
    grad_clip_norm: float = 2.5

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive")


@dataclass(frozen=True)
class ModelStepState:
    """Immutable parameter state anchored to a single active epoch version."""

    epoch_version: int
    anchor_weights: tuple[float, float, float]
    weights: tuple[float, float, float]
    step_count: int = 0
    last_grad_norm: float = 0.0
    was_clipped: bool = False
    last_mean_loss: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize model step state for telemetry and API output."""
        return {
            "epoch_version": self.epoch_version,
            "anchor_weights": list(self.anchor_weights),
            "weights": list(self.weights),
            "step_count": self.step_count,
            "last_grad_norm": self.last_grad_norm,
            "was_clipped": self.was_clipped,
            "last_mean_loss": self.last_mean_loss,
        }


@dataclass(frozen=True)
class StepUpdateResult:
    """Diagnostic record emitted for every accumulated gradient update."""

    epoch_version: int
    previous_weights: tuple[float, float, float]
    new_weights: tuple[float, float, float]
    raw_gradients: tuple[float, float, float]
    clipped_gradients: tuple[float, float, float]
    raw_grad_norm: float
    was_clipped: bool
    mean_loss: float
    clean_sample_count: int
    skipped_empty: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize update metrics to JSON-safe dictionary."""
        return {
            "epoch_version": self.epoch_version,
            "previous_weights": list(self.previous_weights),
            "new_weights": list(self.new_weights),
            "raw_gradients": list(self.raw_gradients),
            "clipped_gradients": list(self.clipped_gradients),
            "raw_grad_norm": self.raw_grad_norm,
            "was_clipped": self.was_clipped,
            "mean_loss": self.mean_loss,
            "clean_sample_count": self.clean_sample_count,
            "skipped_empty": self.skipped_empty,
        }
