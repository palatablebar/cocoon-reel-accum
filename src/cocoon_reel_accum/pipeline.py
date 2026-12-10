"""End-to-end silk reeling pipeline coordinating all seven domain subpackages."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, replace
from typing import Any, Sequence

from .basin_batch_feed import BasinBatchFeedService, FeedPolicy, ReelSample, generate_synthetic_samples
from .denier_weight_step import DenierWeightStepService, ModelStepState
from .filature_shard_sum import FilatureShardSumService, ShardAccumulator, ShardContribution
from .reel_epoch_ledger import EpochSpec, EpochStateError, OptimisticLockError, ReelEpochLedgerService
from .reel_equiv_bench import FiveModeParityReport, MemoryBenchReport, ReelEquivBenchService
from .sericin_mask_norm import NormPolicy, SericinMaskNormService
from .slub_outlier_guard import SlubGuardPolicy, SlubOutlierGuardService


@dataclass(frozen=True)
class IngestOutcome:
    """Structured result of ingesting and accumulating a reeling sample batch."""

    epoch_version: int
    revision: int
    commit_key: str
    deduplicated: bool
    feed_digest: str
    active_clean_count: int
    outlier_count: int
    masked_count: int
    future_quarantined_count: int
    weights: tuple[float, float, float]
    mean_gradients: tuple[float, float, float]
    mean_loss: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize ingest outcome for HTTP and CLI responses."""
        return {
            "epoch_version": self.epoch_version,
            "revision": self.revision,
            "commit_key": self.commit_key,
            "deduplicated": self.deduplicated,
            "feed_digest": self.feed_digest,
            "active_clean_count": self.active_clean_count,
            "outlier_count": self.outlier_count,
            "masked_count": self.masked_count,
            "future_quarantined_count": self.future_quarantined_count,
            "weights": list(self.weights),
            "mean_gradients": list(self.mean_gradients),
            "mean_loss": self.mean_loss,
        }


class CocoonReelingPipeline:
    """Orchestrates epoch-versioned reeling ingestion, reduction, stepping, and reconciliation."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_watermark_ts_ms: int = 1_700_000_000_000,
        max_history_shards: int = 128,
    ) -> None:
        self._lock = threading.RLock()
        self._ledger = ReelEpochLedgerService(db_path=db_path)
        self._feed = BasinBatchFeedService()
        self._norm = SericinMaskNormService()
        self._guard = SlubOutlierGuardService()
        self._reducer = FilatureShardSumService(max_history_shards=max_history_shards)
        self._stepper = DenierWeightStepService()
        self._bench = ReelEquivBenchService()

        active_epoch = self._ledger.ensure_initial_epoch(
            EpochSpec(epoch_version=1, revision=1, watermark_ts_ms=initial_watermark_ts_ms)
        )
        self._accumulator = ShardAccumulator.empty(active_epoch.epoch_version)
        self._step_state: ModelStepState = self._stepper.state_from_epoch(active_epoch)
        self._rebuild_active_state_from_ledger()

    def close(self) -> None:
        """Close backing SQLite ledger connection."""
        with self._lock:
            self._ledger.close()

    def _policies_from_epoch(self, epoch: EpochSpec) -> tuple[FeedPolicy, NormPolicy, SlubGuardPolicy]:
        return (
            FeedPolicy(watermark_ts_ms=epoch.watermark_ts_ms, sentinel_floor=epoch.sentinel_floor),
            NormPolicy(
                epoch_version=epoch.epoch_version,
                tension_anchor=epoch.tension_anchor,
                tension_scale=epoch.tension_scale,
                sericin_anchor=epoch.sericin_anchor,
                sericin_scale=epoch.sericin_scale,
                use_epoch_anchor=True,
            ),
            SlubGuardPolicy(
                epoch_version=epoch.epoch_version,
                slub_threshold=epoch.slub_threshold,
                temp_scale=epoch.temp_scale,
            ),
        )

    def _rebuild_active_state_from_ledger(self) -> None:
        active = self._ledger.get_active_epoch()
        commits = self._ledger.list_effective_commits(active.epoch_version)
        self._reducer.reset_history()
        acc = ShardAccumulator.empty(active.epoch_version)
        for rec in commits:
            acc = self._reducer.add_contribution(
                acc, ShardContribution.from_storage_dict(rec.shard_payload), retain=True
            )
        self._accumulator = acc
        self._step_state, _ = self._stepper.recompute_from_anchor(active, acc)

    def active_epoch(self) -> EpochSpec:
        """Return currently active epoch spec."""
        with self._lock:
            return self._ledger.get_active_epoch()

    def current_accumulator(self) -> ShardAccumulator:
        """Return current live ShardAccumulator for the active epoch."""
        with self._lock:
            return self._accumulator

    def ingest_batch(
        self,
        commit_key: str,
        samples: Sequence[ReelSample],
        epoch_version: int | None = None,
        expected_revision: int | None = None,
    ) -> IngestOutcome:
        """Process one reeling batch across all downstream modules and commit idempotently."""
        if not commit_key.strip():
            raise ValueError("commit_key must be non-empty")

        with self._lock:
            active = self._ledger.get_active_epoch()
            target_ver = active.epoch_version if epoch_version is None else epoch_version
            if target_ver != active.epoch_version:
                raise EpochStateError(
                    f"epoch mismatch: requested {target_ver}, active epoch is {active.epoch_version}"
                )

            feed_pol, norm_pol, slub_pol = self._policies_from_epoch(active)
            feed_b = self._feed.ingest_batch(samples, feed_pol, active.epoch_version, commit_key)
            guard_b = self._guard.evaluate_batch(self._norm.normalize_batch(feed_b, norm_pol), slub_pol)
            contrib = self._reducer.compute_contribution(guard_b, active.anchor_weights, commit_key)

            candidate_acc = self._reducer.add_contribution(self._accumulator, contrib, retain=False)
            candidate_state, _ = self._stepper.recompute_from_anchor(active, candidate_acc)
            receipt = self._ledger.record_commit(
                active.epoch_version, commit_key, contrib.to_storage_dict(),
                feed_b.digest, candidate_state.weights, expected_revision,
            )
            if not receipt.deduplicated:
                self._accumulator = self._reducer.add_contribution(self._accumulator, contrib, retain=True)
                self._step_state = candidate_state

            return IngestOutcome(
                active.epoch_version, receipt.revision, commit_key, receipt.deduplicated,
                receipt.feed_digest, guard_b.active_clean_count, guard_b.outlier_count,
                guard_b.masked_count, len(feed_b.future_quarantined), self._step_state.weights,
                self._accumulator.mean_gradients(), self._accumulator.mean_loss(),
            )

    def advance_epoch(
        self,
        new_epoch_version: int,
        expected_revision: int,
        learning_rate: float | None = None,
        slub_threshold: float | None = None,
        watermark_ts_ms: int | None = None,
    ) -> EpochSpec:
        """Advance process rules to a new epoch and isolate prior-epoch accumulators."""
        with self._lock:
            curr = self._ledger.get_active_epoch()
            new_spec = replace(
                curr,
                epoch_version=new_epoch_version,
                revision=expected_revision + 1,
                watermark_ts_ms=curr.watermark_ts_ms if watermark_ts_ms is None else watermark_ts_ms,
                learning_rate=curr.learning_rate if learning_rate is None else learning_rate,
                slub_threshold=curr.slub_threshold if slub_threshold is None else slub_threshold,
                anchor_weights=self._step_state.weights,
                current_weights=self._step_state.weights,
            )
            activated = self._ledger.advance_epoch(new_spec, expected_revision=expected_revision)
            self._rebuild_active_state_from_ledger()
            return activated

    def retract_shard(
        self,
        commit_key: str,
        reason: str = "late_faulty_position",
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Retract a committed shard exactly and recompute surviving epoch weights."""
        with self._lock:
            receipt = self._ledger.retract_commit(commit_key, reason, expected_revision)
            active = self._ledger.get_active_epoch()
            final_rev = receipt.revision
            if not receipt.deduplicated and receipt.retracted_payload is not None:
                contrib = ShardContribution.from_storage_dict(receipt.retracted_payload)
                self._accumulator = self._reducer.retract_contribution(self._accumulator, contrib)
                self._step_state, _ = self._stepper.recompute_from_anchor(active, self._accumulator)
                final_rev = self._ledger.update_epoch_weights(
                    active.epoch_version, self._step_state.weights, expected_revision=receipt.revision
                )
            return {
                "action": "retract",
                "epoch_version": active.epoch_version,
                "commit_key": commit_key,
                "deduplicated": receipt.deduplicated,
                "revision": final_rev,
                "weights": list(self._step_state.weights),
                "remaining_clean_count": self._accumulator.clean_count,
            }

    def rollback_epoch(self, target_epoch: int, expected_revision: int) -> dict[str, Any]:
        """Roll back to a prior epoch, discarding stale accumulators and replaying surviving commits."""
        with self._lock:
            receipt = self._ledger.rollback_to_epoch(target_epoch, expected_revision)
            self._rebuild_active_state_from_ledger()
            final_rev = self._ledger.update_epoch_weights(
                target_epoch, self._step_state.weights, expected_revision=receipt.revision
            )
            return {
                "action": "rollback",
                "previous_epoch": receipt.previous_epoch,
                "active_epoch": receipt.active_epoch,
                "revision": final_rev,
                "weights": list(self._step_state.weights),
                "surviving_clean_count": self._accumulator.clean_count,
            }

    def reconcile_ledger(self, epoch_version: int | None = None) -> dict[str, Any]:
        """Replay SQLite WAL commits and verify exact numerical reconciliation with live state."""
        with self._lock:
            active = self._ledger.get_active_epoch()
            target_ver = active.epoch_version if epoch_version is None else epoch_version
            epoch = self._ledger.get_epoch(target_ver)
            commits = self._ledger.list_effective_commits(target_ver)
            replayed_acc = self._reducer.reduce_all(
                target_ver, (ShardContribution.from_storage_dict(c.shard_payload) for c in commits), retain=False
            )
            replayed_state, _ = self._stepper.recompute_from_anchor(epoch, replayed_acc)

            if target_ver == active.epoch_version:
                cmp = self._reducer.compare_accumulators(self._accumulator, replayed_acc)
                w_delta = self._stepper.max_weight_delta(self._step_state.weights, replayed_state.weights)
                max_delta, reconciled = max(cmp.max_abs_delta, w_delta), cmp.reconciled and w_delta <= 1e-12
            else:
                max_delta, reconciled = 0.0, True

            digest_src = f"{target_ver}:{len(commits)}:{replayed_acc.weight_mass}:{replayed_acc.grad_tension}"
            return {
                "epoch_version": target_ver,
                "reconciled": reconciled,
                "max_abs_delta": max_delta,
                "effective_commits": len(commits),
                "replayed_clean_count": replayed_acc.clean_count,
                "replayed_weights": list(replayed_state.weights),
                "checkpoint_digest": hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16],
            }

    def ledger_status(self) -> dict[str, Any]:
        """Return combined ledger snapshot and live accumulator diagnostics."""
        with self._lock:
            snap = self._ledger.ledger_snapshot().to_dict()
            snap["live_accumulator"] = self._accumulator.to_dict()
            snap["step_state"] = self._step_state.to_dict()
            return snap

    def verify_parity(self, samples: Sequence[ReelSample], seed: int = 7) -> FiveModeParityReport:
        """Run five-mode parity verification against current active epoch settings."""
        with self._lock:
            active = self._ledger.get_active_epoch()
        return self._bench.verify_five_mode_parity(samples, active, seed=seed)

    def run_benchmark(self, items: int = 600, batches: int = 12) -> MemoryBenchReport:
        """Execute streaming throughput and tracemalloc memory scaling benchmark."""
        return self._bench.run_streaming_benchmark(items=items, batches=batches)

    def run_fault_replay(self, seed: int = 7) -> dict[str, Any]:
        """Replay five-mode parity, concurrent lock conflict, rollback isolation, and retraction."""
        samples = generate_synthetic_samples(count=48, seed=seed, include_faults=True)
        parity = self.verify_parity(samples, seed=seed)
        replay_pipe = CocoonReelingPipeline(db_path=":memory:")
        try:
            half = len(samples) // 2
            res_a = replay_pipe.ingest_batch("shard-a", samples[:half])
            res_b = replay_pipe.ingest_batch("shard-b", samples[half:])
            dup_b = replay_pipe.ingest_batch("shard-b", samples[half:])

            lock_conflict_caught = False
            try:
                replay_pipe.advance_epoch(new_epoch_version=2, expected_revision=1)
            except OptimisticLockError:
                lock_conflict_caught = True

            replay_pipe.advance_epoch(2, replay_pipe.active_epoch().revision, learning_rate=0.05)
            stale_epoch_rejected = False
            try:
                replay_pipe.ingest_batch("stale-ep1", samples[:4], epoch_version=1)
            except EpochStateError:
                stale_epoch_rejected = True

            replay_pipe.ingest_batch("ep2-batch", samples[:12], epoch_version=2)
            rb_res = replay_pipe.rollback_epoch(1, replay_pipe.active_epoch().revision)
            retract_res = replay_pipe.retract_shard("shard-b", reason="broken_tension_sensor")
            reconcile_res = replay_pipe.reconcile_ledger(epoch_version=1)

            ref_pipe = CocoonReelingPipeline(db_path=":memory:")
            try:
                ref_only_a = ref_pipe.ingest_batch("shard-a", samples[:half])
                retract_delta = self._stepper.max_weight_delta(tuple(retract_res["weights"]), ref_only_a.weights)
            finally:
                ref_pipe.close()

            all_passed = (
                parity.all_equivalent and dup_b.deduplicated and lock_conflict_caught
                and stale_epoch_rejected and rb_res["active_epoch"] == 1
                and retract_delta <= 1e-12 and reconcile_res["reconciled"]
            )
            return {
                "all_passed": all_passed,
                "five_mode_parity": parity.to_dict(),
                "idempotent_replay_verified": dup_b.deduplicated,
                "optimistic_lock_conflict_caught": lock_conflict_caught,
                "stale_epoch_isolated": stale_epoch_rejected,
                "rollback_active_epoch": rb_res["active_epoch"],
                "retraction_vs_clean_delta": retract_delta,
                "ledger_reconciliation": reconcile_res,
                "initial_shard_a_clean": res_a.active_clean_count,
                "initial_shard_b_clean": res_b.active_clean_count,
            }
        finally:
            replay_pipe.close()
