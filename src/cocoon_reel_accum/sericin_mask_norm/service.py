"""Shifted-center standardization and masked zero-contribution service."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Iterable

from cocoon_reel_accum.basin_batch_feed.models import FeedBatch

from .models import (
    FeatureMomentStats,
    NormPolicy,
    NormalizedBatch,
    NormalizedSample,
)

_NORM_PREC = 34


def _empty_stats() -> FeatureMomentStats:
    return FeatureMomentStats(
        count=0,
        anchor=Decimal("0"),
        sum_diff=Decimal("0"),
        sum_sq_diff=Decimal("0"),
        zero_variance_guarded=True,
    )


def _to_dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


class SericinMaskNormService:
    """Computes shifted-center moments and standardized features with zero mask leakage."""

    def compute_shifted_stats(
        self,
        values: Iterable[float],
        min_variance_eps: float = 1e-12,
    ) -> FeatureMomentStats:
        """Compute shifted-center moments in high-precision Decimal to prevent cancellation."""
        val_list = list(values)
        if not val_list:
            return _empty_stats()

        with localcontext() as ctx:
            ctx.prec = _NORM_PREC
            anchor = _to_dec(val_list[0])
            sum_diff = Decimal("0")
            sum_sq_diff = Decimal("0")
            for raw in val_list:
                diff = _to_dec(raw) - anchor
                sum_diff += diff
                sum_sq_diff += diff * diff

            count = len(val_list)
            if count < 2:
                guarded = True
            else:
                n = Decimal(count)
                var = (sum_sq_diff - (sum_diff * sum_diff) / n) / n
                guarded = var <= Decimal(str(min_variance_eps))

            return FeatureMomentStats(
                count=count,
                anchor=anchor,
                sum_diff=sum_diff,
                sum_sq_diff=sum_sq_diff,
                zero_variance_guarded=guarded,
            )

    def merge_shifted_stats(
        self,
        left: FeatureMomentStats,
        right: FeatureMomentStats,
        min_variance_eps: float = 1e-12,
    ) -> FeatureMomentStats:
        """Merge two partial shifted moment summaries with exact algebraic equivalence."""
        if left.count == 0:
            return right
        if right.count == 0:
            return left

        with localcontext() as ctx:
            ctx.prec = _NORM_PREC
            anchor = left.anchor
            delta = right.anchor - anchor
            n_right = Decimal(right.count)

            right_sum_in_left = right.sum_diff + n_right * delta
            right_sq_in_left = (
                right.sum_sq_diff
                + Decimal("2") * delta * right.sum_diff
                + n_right * delta * delta
            )

            total_count = left.count + right.count
            total_sum = left.sum_diff + right_sum_in_left
            total_sq = left.sum_sq_diff + right_sq_in_left

            if total_count < 2:
                guarded = True
            else:
                n_total = Decimal(total_count)
                var = (total_sq - (total_sum * total_sum) / n_total) / n_total
                guarded = var <= Decimal(str(min_variance_eps))

            return FeatureMomentStats(
                count=total_count,
                anchor=anchor,
                sum_diff=total_sum,
                sum_sq_diff=total_sq,
                zero_variance_guarded=guarded,
            )

    def normalize_batch(
        self,
        feed_batch: FeedBatch,
        policy: NormPolicy,
        tension_stats_override: FeatureMomentStats | None = None,
        sericin_stats_override: FeatureMomentStats | None = None,
    ) -> NormalizedBatch:
        """Normalize active samples while guaranteeing zero contribution from masked items."""
        if feed_batch.epoch_version != policy.epoch_version:
            raise ValueError(
                f"epoch mismatch: feed batch {feed_batch.epoch_version} != policy {policy.epoch_version}"
            )

        active_tensions = [
            float(rec.sample.tension_cn)
            for rec in feed_batch.records
            if rec.active_mask and rec.sample.tension_cn is not None
        ]
        active_sericins = [
            float(rec.sample.sericin_ratio)
            for rec in feed_batch.records
            if rec.active_mask and rec.sample.sericin_ratio is not None
        ]

        t_stats = (
            tension_stats_override
            if tension_stats_override is not None
            else self.compute_shifted_stats(active_tensions, policy.min_variance_eps)
        )
        s_stats = (
            sericin_stats_override
            if sericin_stats_override is not None
            else self.compute_shifted_stats(active_sericins, policy.min_variance_eps)
        )
        empty_bucket = len(active_tensions) == 0

        with localcontext() as ctx:
            ctx.prec = _NORM_PREC
            if policy.use_epoch_anchor:
                t_center = _to_dec(policy.tension_anchor)
                t_scale = _to_dec(policy.tension_scale)
                s_center = _to_dec(policy.sericin_anchor)
                s_scale = _to_dec(policy.sericin_scale)
                t_zero_var = False
                s_zero_var = False
            else:
                t_center = t_stats.mean_decimal()
                t_zero_var = t_stats.zero_variance_guarded
                t_scale = Decimal("1") if t_zero_var else _to_dec(t_stats.std_float(policy.min_variance_eps))
                s_center = s_stats.mean_decimal()
                s_zero_var = s_stats.zero_variance_guarded
                s_scale = Decimal("1") if s_zero_var else _to_dec(s_stats.std_float(policy.min_variance_eps))

            normalized: list[NormalizedSample] = []
            for rec in feed_batch.records:
                sample = rec.sample
                if not rec.active_mask:
                    normalized.append(
                        NormalizedSample(
                            sample_id=sample.sample_id,
                            basin_id=sample.basin_id,
                            position_id=sample.position_id,
                            event_ts_ms=sample.event_ts_ms,
                            sample_seq=sample.sample_seq,
                            active_mask=False,
                            mask_reason=rec.mask_reason,
                            norm_tension=0.0,
                            norm_sericin=0.0,
                            denier_error=0.0,
                            slub_score=0.0,
                        )
                    )
                    continue

                t_val = _to_dec(float(sample.tension_cn))
                s_val = _to_dec(float(sample.sericin_ratio))
                norm_t = 0.0 if t_zero_var else float((t_val - t_center) / t_scale)
                norm_s = 0.0 if s_zero_var else float((s_val - s_center) / s_scale)
                normalized.append(
                    NormalizedSample(
                        sample_id=sample.sample_id,
                        basin_id=sample.basin_id,
                        position_id=sample.position_id,
                        event_ts_ms=sample.event_ts_ms,
                        sample_seq=sample.sample_seq,
                        active_mask=True,
                        mask_reason="active",
                        norm_tension=norm_t,
                        norm_sericin=norm_s,
                        denier_error=float(sample.denier_error),
                        slub_score=float(sample.slub_score),
                    )
                )

        return NormalizedBatch(
            batch_id=feed_batch.batch_id,
            epoch_version=feed_batch.epoch_version,
            samples=tuple(normalized),
            tension_stats=t_stats,
            sericin_stats=s_stats,
            active_count=feed_batch.active_count,
            masked_count=feed_batch.masked_count,
            slot_offsets=feed_batch.slot_offsets,
            empty_bucket_guarded=empty_bucket,
        )
