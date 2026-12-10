"""End-to-end silk reeling pipeline coordinating all seven domain subpackages."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, replace
from typing import Any, Sequence

from .basin_batch_feed import BasinBatchFeedService, FeedPolicy, ReelSample, generate_synthetic_samples
from .denier_weight_step import DenierWeightStepService, ModelStepState
from .filature_shard_sum import FilatureShardSumService, ShardAccumulator, ShardContribution
from .reel_epoch_ledger import (
    EpochSpec,
    EpochStateError,
    OptimisticLockError,
    ReelEpochLedgerService,
    RetentionPolicy,
    RetentionWindowError,
)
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
        retention_policy: RetentionPolicy | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._ledger = ReelEpochLedgerService(db_path=db_path, retention_policy=retention_policy)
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
        self._last_archive_receipt: dict[str, Any] | None = None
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
        self._reducer.reset_history()
        self._accumulator = self._ledger.replay_epoch_accumulator(active.epoch_version)
        for rec in self._ledger.list_effective_commits(active.epoch_version):
            self._reducer.retain_only(ShardContribution.from_storage_dict(rec.shard_payload))
        self._step_state, _ = self._stepper.recompute_from_anchor(active, self._accumulator)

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
                self._maybe_archive(active.epoch_version)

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

    def _maybe_archive(self, epoch_version: int) -> None:
        """Let the ledger's retention policy adjudicate whether to compact archived details."""
        receipt = self._ledger.maybe_archive(epoch_version)
        if receipt is not None:
            self._last_archive_receipt = receipt.to_dict()

    def retract_shard(
        self,
        commit_key: str,
        reason: str = "late_faulty_position",
        expected_revision: int | None = None,
        epoch_version: int | None = None,
    ) -> dict[str, Any]:
        """Retract a committed shard on its owning epoch and recompute that epoch's weights."""
        with self._lock:
            receipt = self._ledger.retract_commit(
                commit_key, reason, expected_revision, epoch_version=epoch_version
            )
            owning_ver = receipt.epoch_version
            active = self._ledger.get_active_epoch()
            is_active = owning_ver == active.epoch_version
            final_rev = receipt.revision
            if not receipt.deduplicated and receipt.retracted_payload is not None:
                contrib = ShardContribution.from_storage_dict(receipt.retracted_payload)
                if is_active:
                    self._accumulator = self._reducer.retract_contribution(self._accumulator, contrib)
                    self._step_state, _ = self._stepper.recompute_from_anchor(active, self._accumulator)
                    final_rev = self._ledger.update_epoch_weights(
                        owning_ver, self._step_state.weights, expected_revision=receipt.revision
                    )
                    weights = list(self._step_state.weights)
                    remaining_clean = self._accumulator.clean_count
                else:
                    epoch = self._ledger.get_epoch(owning_ver)
                    replayed = self._ledger.replay_epoch_accumulator(owning_ver)
                    state, _ = self._stepper.recompute_from_anchor(epoch, replayed)
                    final_rev = self._ledger.update_epoch_weights(
                        owning_ver, state.weights, expected_revision=receipt.revision
                    )
                    weights = list(state.weights)
                    remaining_clean = replayed.clean_count
            else:
                weights = list(self._step_state.weights)
                remaining_clean = self._accumulator.clean_count
            return {
                "action": "retract",
                "epoch_version": owning_ver,
                "active_epoch": active.epoch_version,
                "commit_key": commit_key,
                "deduplicated": receipt.deduplicated,
                "revision": final_rev,
                "weights": weights,
                "remaining_clean_count": remaining_clean,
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
        """Independently replay any epoch and verify it against its durable aggregate.

        Active epoch: compare live accumulator/weights against replay.
        Any epoch (active or historical): compare replay (checkpoint + retained window)
        against the persisted exact aggregate, so real deviation in ANY epoch is caught
        while cost stays O(retained window) instead of O(lifetime commits).
        """
        with self._lock:
            active = self._ledger.get_active_epoch()
            target_ver = active.epoch_version if epoch_version is None else epoch_version
            epoch = self._ledger.get_epoch(target_ver)
            replayed_acc = self._ledger.replay_from_checkpoint_and_window(target_ver)
            replayed_state, _ = self._stepper.recompute_from_anchor(epoch, replayed_acc)
            persisted_acc = self._ledger.replay_epoch_accumulator(target_ver)

            if target_ver == active.epoch_version:
                live_cmp = self._reducer.compare_accumulators(self._accumulator, replayed_acc)
                w_delta = self._stepper.max_weight_delta(self._step_state.weights, replayed_state.weights)
                dup_cmp = self._reducer.compare_accumulators(persisted_acc, replayed_acc)
                max_delta = max(live_cmp.max_abs_delta, w_delta, dup_cmp.max_abs_delta)
                reconciled = (
                    live_cmp.reconciled and dup_cmp.reconciled
                    and w_delta <= 1e-12
                    and self._accumulator.clean_count == replayed_acc.clean_count
                )
            else:
                persisted_cmp = self._reducer.compare_accumulators(persisted_acc, replayed_acc)
                live_w_delta = self._stepper.max_weight_delta(epoch.current_weights, replayed_state.weights)
                max_delta = max(persisted_cmp.max_abs_delta, live_w_delta)
                reconciled = persisted_cmp.reconciled and live_w_delta <= 1e-12

            checkpoint = self._ledger.get_checkpoint(target_ver)
            retained = len(self._ledger.list_effective_commits(target_ver))
            archived = 0 if checkpoint is None else checkpoint.archived_commit_count
            total = archived + retained
            digest_src = (
                f"{target_ver}:{total}:{replayed_acc.weight_mass}:{replayed_acc.grad_tension}:"
                f"{replayed_acc.clean_count}:{replayed_acc.grad_bias}:{replayed_acc.weighted_loss}"
            )
            return {
                "epoch_version": target_ver,
                "is_active_epoch": target_ver == active.epoch_version,
                "reconciled": reconciled,
                "max_abs_delta": max_delta,
                "effective_commits": total,
                "retained_commits": retained,
                "archived_commits": archived,
                "replayed_clean_count": replayed_acc.clean_count,
                "replayed_weights": list(replayed_state.weights),
                "checkpoint_digest": hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16],
            }

    def ledger_status(self) -> dict[str, Any]:
        """Return combined ledger snapshot and live accumulator diagnostics."""
        with self._lock:
            snap = self._ledger.ledger_snapshot().to_dict()
            active_ver = snap["active_epoch"]["epoch_version"]
            snap["live_accumulator"] = self._accumulator.to_dict()
            snap["step_state"] = self._step_state.to_dict()
            checkpoint = self._ledger.get_checkpoint(active_ver)
            snap["archive_checkpoint"] = (
                None
                if checkpoint is None
                else {
                    "through_commit_id": checkpoint.through_commit_id,
                    "archived_commit_count": checkpoint.archived_commit_count,
                    "archived_sha256": checkpoint.archived_sha256,
                    "checkpoint_digest": checkpoint.checkpoint_digest,
                    "retract_window_start_commit_id": checkpoint.retract_window_start_commit_id,
                }
            )
            snap["last_archive_receipt"] = self._last_archive_receipt
            return snap

    def archive_status(self, epoch_version: int | None = None) -> dict[str, Any]:
        """Expose restore/retention adjudication: policy, checkpoint, and audit receipts."""
        with self._lock:
            active = self._ledger.get_active_epoch()
            ver = active.epoch_version if epoch_version is None else epoch_version
            checkpoint = self._ledger.get_checkpoint(ver)
            receipts = self._ledger.list_archive_receipts(ver)
            return {
                "epoch_version": ver,
                "retention_policy": self._ledger.retention_policy.to_dict(),
                "checkpoint": None if checkpoint is None else {
                    "through_commit_id": checkpoint.through_commit_id,
                    "archived_commit_count": checkpoint.archived_commit_count,
                    "archived_sha256": checkpoint.archived_sha256,
                    "checkpoint_digest": checkpoint.checkpoint_digest,
                    "retract_window_start_commit_id": checkpoint.retract_window_start_commit_id,
                },
                "retained_commits": len(self._ledger.list_effective_commits(ver)),
                "archive_receipts": [r.to_dict() for r in receipts],
            }

    def verify_parity(self, samples: Sequence[ReelSample], seed: int = 7) -> FiveModeParityReport:
        """Run five-mode parity verification against current active epoch settings."""
        with self._lock:
            active = self._ledger.get_active_epoch()
        return self._bench.verify_five_mode_parity(samples, active, seed=seed)

    def run_benchmark(self, items: int = 600, batches: int = 12) -> MemoryBenchReport:
        """Execute streaming throughput and tracemalloc memory scaling benchmark."""
        return self._bench.run_streaming_benchmark(items=items, batches=batches)

    def run_fault_replay(self, seed: int = 7) -> dict[str, Any]:
        """Replay five-mode parity, lock conflict, rollback, retraction, cross-epoch isolation, archival."""
        samples = generate_synthetic_samples(count=48, seed=seed, include_faults=True)
        parity = self.verify_parity(samples, seed=seed)
        replay_pipe = CocoonReelingPipeline(db_path=":memory:")
        ref_pipe = CocoonReelingPipeline(db_path=":memory:")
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
            replay_pipe.ingest_batch("same-name", samples[12:20], epoch_version=2)
            ep2_before = replay_pipe.current_accumulator().clean_count
            rb_res = replay_pipe.rollback_epoch(1, replay_pipe.active_epoch().revision)
            retract_res = replay_pipe.retract_shard("shard-b", reason="broken_tension_sensor")
            reconcile_res = replay_pipe.reconcile_ledger(epoch_version=1)

            ref_only_a = ref_pipe.ingest_batch("shard-a", samples[:half])
            retract_delta = self._stepper.max_weight_delta(tuple(retract_res["weights"]), ref_only_a.weights)

            # Cross-epoch same-named shard isolation: an epoch-1 retraction must not shadow epoch 2.
            replay_pipe.retract_shard("shard-a", epoch_version=1, reason="late_fault")
            isolated_pipe = CocoonReelingPipeline(db_path=":memory:")
            try:
                isolated_pipe.ingest_batch("dup-key", samples[:8])
                isolated_pipe.retract_shard("dup-key", epoch_version=1)
                isolated_pipe.advance_epoch(2, isolated_pipe.active_epoch().revision)
                fresh = isolated_pipe.ingest_batch("dup-key", samples[8:16], epoch_version=2)
                ep2_after_old_retract = {
                    "same_named_shard_effective": not fresh.deduplicated,
                    "ep2_clean_count": isolated_pipe.current_accumulator().clean_count,
                    "ep2_reconcile": isolated_pipe.reconcile_ledger(epoch_version=2)["reconciled"],
                }
                cross_epoch_isolated = (
                    fresh.deduplicated is False
                    and ep2_after_old_retract["ep2_clean_count"] == fresh.active_clean_count
                    and ep2_after_old_retract["ep2_reconcile"]
                )
            finally:
                isolated_pipe.close()

            # Any-epoch real deviation detection: historical epoch reconciles cleanly, and a
            # tampered historical epoch (one still holding active state) is caught.
            isolate_pipe = CocoonReelingPipeline(db_path=":memory:")
            try:
                isolate_pipe.ingest_batch("h-a", samples[:8])
                isolate_pipe.ingest_batch("h-b", samples[8:16])
                isolate_pipe.advance_epoch(2, isolate_pipe.active_epoch().revision)
                isolate_pipe.ingest_batch("h-c", samples[16:24], epoch_version=2)
                historic_ok = isolate_pipe.reconcile_ledger(epoch_version=1)["reconciled"]
                isolate_pipe._ledger.update_epoch_weights(1, (999.0, -999.0, 999.0))
                historic_tampered = isolate_pipe.reconcile_ledger(epoch_version=1)
            finally:
                isolate_pipe.close()

            # Archival adjudication + receipt, with retained-window retraction still exact.
            arch_pipe = CocoonReelingPipeline(
                db_path=":memory:",
                retention_policy=RetentionPolicy(archive_trigger_commits=8, retain_last_commits=3),
            )
            try:
                for i in range(16):
                    arch_pipe.ingest_batch(f"a-{i}", samples[:2])
                arch_reconcile = arch_pipe.reconcile_ledger()
                arch_status = arch_pipe.archive_status()
                retained_key = [c.commit_key for c in arch_pipe._ledger.list_effective_commits(1)][-1]
                arch_retract = arch_pipe.retract_shard(retained_key, epoch_version=1)
                archived_rejected = False
                try:
                    arch_pipe.retract_shard("a-0", epoch_version=1)
                except RetentionWindowError:
                    archived_rejected = True
                arch_reconcile_after = arch_pipe.reconcile_ledger()["reconciled"]
                archive_ok = (
                    arch_reconcile["reconciled"]
                    and arch_reconcile["archived_commits"] > 0
                    and len(arch_status["archive_receipts"]) >= 1
                    and arch_retract["deduplicated"] is False
                    and archived_rejected
                    and arch_reconcile_after
                )
            finally:
                arch_pipe.close()

            all_passed = (
                parity.all_equivalent and dup_b.deduplicated and lock_conflict_caught
                and stale_epoch_rejected and rb_res["active_epoch"] == 1
                and retract_delta <= 1e-12 and reconcile_res["reconciled"]
                and cross_epoch_isolated and historic_ok
                and not historic_tampered["reconciled"] and historic_tampered["max_abs_delta"] > 1e-6
                and archive_ok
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
                "cross_epoch_same_name": {
                    **ep2_after_old_retract,
                    "isolated": cross_epoch_isolated,
                    "ep2_clean_before_rollback": ep2_before,
                },
                "historical_epoch_reconciliation": {
                    "healthy_reconciled": historic_ok,
                    "tampered_reconciled": historic_tampered["reconciled"],
                    "tampered_max_abs_delta": historic_tampered["max_abs_delta"],
                },
                "archive_adjudication": {
                    "ok": archive_ok,
                    "archived_commits": arch_reconcile["archived_commits"],
                    "retained_commits": arch_reconcile["retained_commits"],
                    "receipt_count": len(arch_status["archive_receipts"]),
                    "archived_retraction_rejected": archived_rejected,
                },
                "initial_shard_a_clean": res_a.active_clean_count,
                "initial_shard_b_clean": res_b.active_clean_count,
            }
        finally:
            replay_pipe.close()
            ref_pipe.close()
