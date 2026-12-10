"""Denier deviation micro-batch gradient clipping, decay stepping, and epoch fencing."""

from __future__ import annotations

import math

from cocoon_reel_accum.filature_shard_sum.models import ShardAccumulator
from cocoon_reel_accum.reel_epoch_ledger.models import EpochSpec

from .models import ModelStepState, StepPolicy, StepUpdateResult


def clip_gradient_vector(
    gradients: tuple[float, float, float],
    max_norm: float,
) -> tuple[tuple[float, float, float], float, bool]:
    """Clip a 3D gradient vector by L2 norm while rejecting non-finite components."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive")
    for comp in gradients:
        if math.isnan(comp) or math.isinf(comp):
            raise ValueError("gradient vector contains non-finite value")

    norm = math.sqrt(math.fsum(c * c for c in gradients))
    if norm <= max_norm or norm == 0.0:
        return gradients, norm, False

    scale = max_norm / norm
    clipped = (gradients[0] * scale, gradients[1] * scale, gradients[2] * scale)
    return clipped, norm, True


class DenierWeightStepService:
    """Applies clipped decayed micro-batch updates with strict epoch-version isolation."""

    def policy_from_epoch(self, epoch: EpochSpec) -> StepPolicy:
        """Build optimizer step policy from the active ledger EpochSpec."""
        return StepPolicy(
            epoch_version=epoch.epoch_version,
            learning_rate=epoch.learning_rate,
            weight_decay=epoch.weight_decay,
            grad_clip_norm=epoch.grad_clip_norm,
        )

    def state_from_epoch(self, epoch: EpochSpec, reset_to_anchor: bool = False) -> ModelStepState:
        """Construct an isolated parameter state bound to the specified epoch."""
        weights = epoch.anchor_weights if reset_to_anchor else epoch.current_weights
        return ModelStepState(
            epoch_version=epoch.epoch_version,
            anchor_weights=epoch.anchor_weights,
            weights=weights,
            step_count=0,
            last_grad_norm=0.0,
            was_clipped=False,
            last_mean_loss=0.0,
        )

    def apply_accumulated_step(
        self,
        state: ModelStepState,
        accumulator: ShardAccumulator,
        policy: StepPolicy,
    ) -> tuple[ModelStepState, StepUpdateResult]:
        """Step denier model weights from a reduced shard accumulator under epoch fencing."""
        if state.epoch_version != policy.epoch_version:
            raise ValueError(
                f"stale state epoch {state.epoch_version} != policy epoch {policy.epoch_version}"
            )
        if accumulator.epoch_version != policy.epoch_version:
            raise ValueError(
                f"stale accumulator epoch {accumulator.epoch_version} != policy epoch {policy.epoch_version}"
            )

        if accumulator.clean_count <= 0 or accumulator.weight_mass <= 0:
            result = StepUpdateResult(
                epoch_version=state.epoch_version,
                previous_weights=state.weights,
                new_weights=state.weights,
                raw_gradients=(0.0, 0.0, 0.0),
                clipped_gradients=(0.0, 0.0, 0.0),
                raw_grad_norm=0.0,
                was_clipped=False,
                mean_loss=0.0,
                clean_sample_count=0,
                skipped_empty=True,
            )
            return state, result

        raw_grads = accumulator.mean_gradients()
        clipped_grads, raw_norm, was_clipped = clip_gradient_vector(raw_grads, policy.grad_clip_norm)
        mean_loss = accumulator.mean_loss()

        decay_factor = 1.0 - (policy.learning_rate * policy.weight_decay)
        lr = policy.learning_rate
        prev = state.weights
        updated = (
            prev[0] * decay_factor - lr * clipped_grads[0],
            prev[1] * decay_factor - lr * clipped_grads[1],
            prev[2] - lr * clipped_grads[2],
        )

        next_state = ModelStepState(
            epoch_version=state.epoch_version,
            anchor_weights=state.anchor_weights,
            weights=updated,
            step_count=state.step_count + 1,
            last_grad_norm=raw_norm,
            was_clipped=was_clipped,
            last_mean_loss=mean_loss,
        )
        result = StepUpdateResult(
            epoch_version=state.epoch_version,
            previous_weights=prev,
            new_weights=updated,
            raw_gradients=raw_grads,
            clipped_gradients=clipped_grads,
            raw_grad_norm=raw_norm,
            was_clipped=was_clipped,
            mean_loss=mean_loss,
            clean_sample_count=accumulator.clean_count,
            skipped_empty=False,
        )
        return next_state, result

    def recompute_from_anchor(
        self,
        epoch: EpochSpec,
        accumulator: ShardAccumulator,
    ) -> tuple[ModelStepState, StepUpdateResult]:
        """Deterministically recompute epoch weights from anchor + surviving accumulator."""
        policy = self.policy_from_epoch(epoch)
        base_state = self.state_from_epoch(epoch, reset_to_anchor=True)
        return self.apply_accumulated_step(base_state, accumulator, policy)

    def max_weight_delta(
        self,
        left: tuple[float, float, float],
        right: tuple[float, float, float],
    ) -> float:
        """Compute L-infinity distance between two 3D weight vectors."""
        return max(
            abs(left[0] - right[0]),
            abs(left[1] - right[1]),
            abs(left[2] - right[2]),
        )
