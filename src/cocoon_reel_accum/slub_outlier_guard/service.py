"""Slub impulse outlier quarantine and overflow/underflow-safe weight normalization."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

from cocoon_reel_accum.sericin_mask_norm.models import NormalizedBatch, NormalizedSample

from .models import GuardedBatch, GuardedSample, SlubGuardPolicy


def safe_logistic(logit: float, floor: float = 1e-6) -> float:
    """Evaluate bounded logistic reliability weight without exp overflow or underflow."""
    if math.isnan(logit):
        return floor
    if logit >= 0.0:
        z = -min(logit, 700.0)
        val = 1.0 / (1.0 + math.exp(z))
    else:
        z = max(logit, -700.0)
        ez = math.exp(z)
        val = ez / (1.0 + ez)
    return val if val >= floor else floor


def compute_stable_weights(
    logits: Sequence[float],
    temperature: float = 1.0,
    weight_floor: float = 1e-12,
) -> tuple[float, ...]:
    """Compute shifted-max normalized exponential weights immune to extreme magnitudes."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not logits:
        return ()

    max_logit = max(logits)
    exps: list[float] = []
    for raw in logits:
        shifted = (raw - max_logit) / temperature
        clamped = max(min(shifted, 0.0), -700.0)
        val = math.exp(clamped)
        exps.append(val if val >= weight_floor else weight_floor)

    total = math.fsum(exps)
    if total <= 0.0 or math.isnan(total) or math.isinf(total):
        uniform = 1.0 / len(logits)
        return tuple(uniform for _ in logits)
    return tuple(val / total for val in exps)


class SlubOutlierGuardService:
    """Detects filament slub/break spikes, isolates bad shards, and assigns bounded weights."""

    def effective_score(self, sample: NormalizedSample) -> float:
        """Combine raw slub impulse score with normalized tension excursion."""
        return sample.slub_score + 0.35 * abs(sample.norm_tension) + 0.15 * abs(sample.norm_sericin)

    def evaluate_batch(
        self,
        normalized: NormalizedBatch,
        policy: SlubGuardPolicy,
    ) -> GuardedBatch:
        """Isolate slub outliers and assign overflow-safe reliability & attention weights."""
        if normalized.epoch_version != policy.epoch_version:
            raise ValueError(
                f"epoch mismatch: normalized batch {normalized.epoch_version} != policy {policy.epoch_version}"
            )

        pos_active: dict[str, int] = defaultdict(int)
        pos_outliers: dict[str, int] = defaultdict(int)
        prelim: list[tuple[NormalizedSample, bool, str, float]] = []

        for sample in normalized.samples:
            if not sample.active_mask:
                prelim.append((sample, False, sample.mask_reason, 0.0))
                continue

            pos_active[sample.position_id] += 1
            eff_score = self.effective_score(sample)
            if eff_score > policy.slub_threshold:
                pos_outliers[sample.position_id] += 1
                prelim.append((sample, True, "slub_impulse_outlier", eff_score))
            elif abs(sample.norm_tension) > policy.tension_residual_cap:
                pos_outliers[sample.position_id] += 1
                prelim.append((sample, True, "tension_excursion_outlier", eff_score))
            else:
                prelim.append((sample, False, "clean", eff_score))

        flagged_positions = tuple(
            sorted(
                pos
                for pos, cnt in pos_active.items()
                if cnt > 0 and (pos_outliers[pos] / cnt) >= policy.shard_outlier_ratio_limit
            )
        )
        flagged_set = set(flagged_positions)

        clean_indices: list[int] = []
        clean_logits: list[float] = []
        for idx, (sample, is_outlier, _, eff_score) in enumerate(prelim):
            if not sample.active_mask:
                continue
            quarantined_by_shard = policy.quarantine_whole_position and sample.position_id in flagged_set
            if not is_outlier and not quarantined_by_shard:
                clean_indices.append(idx)
                clean_logits.append(-eff_score)

        attention_weights = compute_stable_weights(
            clean_logits,
            temperature=policy.temp_scale,
            weight_floor=policy.weight_floor,
        )
        attention_by_idx = dict(zip(clean_indices, attention_weights))

        guarded_samples: list[GuardedSample] = []
        isolated_ids: list[str] = []
        active_clean_count = 0
        outlier_count = 0
        masked_count = 0

        for idx, (sample, is_outlier, reason, eff_score) in enumerate(prelim):
            if not sample.active_mask:
                masked_count += 1
                guarded_samples.append(
                    GuardedSample(
                        sample_id=sample.sample_id,
                        basin_id=sample.basin_id,
                        position_id=sample.position_id,
                        event_ts_ms=sample.event_ts_ms,
                        sample_seq=sample.sample_seq,
                        active_mask=False,
                        is_outlier=False,
                        isolation_reason=reason,
                        norm_tension=0.0,
                        norm_sericin=0.0,
                        denier_error=0.0,
                        effective_slub_score=0.0,
                        reliability_weight=0.0,
                        attention_share=0.0,
                    )
                )
                continue

            quarantined_by_shard = policy.quarantine_whole_position and sample.position_id in flagged_set
            final_outlier = is_outlier or quarantined_by_shard
            final_reason = "position_shard_quarantined" if (quarantined_by_shard and not is_outlier) else reason

            if final_outlier:
                outlier_count += 1
                isolated_ids.append(sample.sample_id)
                rel_weight = 0.0
                attn = 0.0
            else:
                active_clean_count += 1
                margin = (policy.slub_threshold - eff_score) / policy.temp_scale
                rel_weight = safe_logistic(margin, floor=policy.weight_floor) * policy.adaptive_decay_factor
                attn = attention_by_idx.get(idx, 0.0)

            guarded_samples.append(
                GuardedSample(
                    sample_id=sample.sample_id,
                    basin_id=sample.basin_id,
                    position_id=sample.position_id,
                    event_ts_ms=sample.event_ts_ms,
                    sample_seq=sample.sample_seq,
                    active_mask=True,
                    is_outlier=final_outlier,
                    isolation_reason=final_reason,
                    norm_tension=sample.norm_tension,
                    norm_sericin=sample.norm_sericin,
                    denier_error=sample.denier_error,
                    effective_slub_score=eff_score,
                    reliability_weight=rel_weight,
                    attention_share=attn,
                )
            )

        return GuardedBatch(
            batch_id=normalized.batch_id,
            epoch_version=normalized.epoch_version,
            samples=tuple(guarded_samples),
            isolated_sample_ids=tuple(isolated_ids),
            flagged_positions=flagged_positions,
            active_clean_count=active_clean_count,
            outlier_count=outlier_count,
            masked_count=masked_count,
            attention_sum=math.fsum(attention_weights) if attention_weights else 0.0,
            slot_offsets=normalized.slot_offsets,
        )
