"""Ingestion, causal watermark gating, masking, and canonical sorting service."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from typing import Iterable

from .models import FeedBatch, FeedPolicy, MaskedSample, ReelSample


def is_valid_scalar(value: float | None, sentinel_floor: float = -9000.0) -> bool:
    """Check whether a sensor scalar is finite and above the missing-value sentinel floor."""
    if value is None:
        return False
    if not isinstance(value, (int, float)):
        return False
    if math.isnan(value) or math.isinf(value):
        return False
    return value > sentinel_floor


def _compute_active_digest(records: tuple[MaskedSample, ...], epoch_version: int) -> str:
    """Hash canonical active samples so padding and arrival order do not alter the digest."""
    hasher = hashlib.sha256()
    hasher.update(f"epoch:{epoch_version}|".encode("utf-8"))
    for rec in records:
        if not rec.active_mask:
            continue
        s = rec.sample
        line = json.dumps(
            [
                s.basin_id,
                s.position_id,
                s.event_ts_ms,
                s.sample_seq,
                s.sample_id,
                f"{s.tension_cn:.12f}",
                f"{s.sericin_ratio:.12f}",
                f"{s.denier_error:.12f}",
                f"{s.slub_score:.12f}",
            ],
            separators=(",", ":"),
        )
        hasher.update(line.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()[:16]


class BasinBatchFeedService:
    """Enforces causal watermark fences, sentinel masking, and deterministic canonical ordering."""

    def evaluate_mask(self, sample: ReelSample, sentinel_floor: float) -> tuple[bool, str]:
        """Classify whether a sample participates in accumulation or is masked out."""
        if sample.is_padding:
            return False, "padding"
        if sample.filament_broken:
            return False, "filament_broken"
        if not is_valid_scalar(sample.tension_cn, sentinel_floor):
            return False, "missing_tension_sentinel"
        if not is_valid_scalar(sample.sericin_ratio, sentinel_floor):
            return False, "missing_sericin_sentinel"
        if not is_valid_scalar(sample.denier_error, sentinel_floor):
            return False, "missing_denier_sentinel"
        if math.isnan(sample.slub_score) or math.isinf(sample.slub_score):
            return False, "non_finite_slub_score"
        return True, "active"

    def ingest_batch(
        self,
        samples: Iterable[ReelSample],
        policy: FeedPolicy,
        epoch_version: int,
        batch_id: str,
    ) -> FeedBatch:
        """Partition future samples beyond watermark, sort canonically, and attach masks."""
        raw_list = list(samples)
        if len(raw_list) > policy.max_batch_size:
            raise ValueError(
                f"batch size {len(raw_list)} exceeds policy max_batch_size {policy.max_batch_size}"
            )
        in_window: list[ReelSample] = []
        future_items: list[ReelSample] = []
        for sample in raw_list:
            if sample.event_ts_ms > policy.watermark_ts_ms:
                future_items.append(sample)
            else:
                in_window.append(sample)

        in_window.sort(key=lambda item: item.canonical_key())
        future_items.sort(key=lambda item: item.canonical_key())

        masked_records: list[MaskedSample] = []
        active_count = 0
        masked_count = 0
        for idx, sample in enumerate(in_window):
            active, reason = self.evaluate_mask(sample, policy.sentinel_floor)
            if active:
                active_count += 1
            else:
                masked_count += 1
            masked_records.append(
                MaskedSample(
                    sample=sample,
                    active_mask=active,
                    mask_reason=reason,
                    canonical_rank=idx,
                )
            )

        rec_tuple = tuple(masked_records)
        digest = _compute_active_digest(rec_tuple, epoch_version)
        return FeedBatch(
            batch_id=batch_id,
            epoch_version=epoch_version,
            watermark_ts_ms=policy.watermark_ts_ms,
            records=rec_tuple,
            future_quarantined=tuple(future_items),
            active_count=active_count,
            masked_count=masked_count,
            slot_offsets=(0, len(rec_tuple)),
            digest=digest,
        )

    def split_by_position(self, batch: FeedBatch) -> dict[str, FeedBatch]:
        """Split a canonical feed batch into per-position shards preserving order and masks."""
        grouped: dict[str, list[MaskedSample]] = defaultdict(list)
        for rec in batch.records:
            grouped[rec.sample.position_id].append(rec)

        shards: dict[str, FeedBatch] = {}
        for pos_id in sorted(grouped.keys()):
            items = grouped[pos_id]
            reranked = tuple(
                MaskedSample(
                    sample=rec.sample,
                    active_mask=rec.active_mask,
                    mask_reason=rec.mask_reason,
                    canonical_rank=idx,
                )
                for idx, rec in enumerate(items)
            )
            active_cnt = sum(1 for r in reranked if r.active_mask)
            masked_cnt = len(reranked) - active_cnt
            shards[pos_id] = FeedBatch(
                batch_id=f"{batch.batch_id}:{pos_id}",
                epoch_version=batch.epoch_version,
                watermark_ts_ms=batch.watermark_ts_ms,
                records=reranked,
                future_quarantined=(),
                active_count=active_cnt,
                masked_count=masked_cnt,
                slot_offsets=(0, len(reranked)),
                digest=_compute_active_digest(reranked, batch.epoch_version),
            )
        return shards


def generate_synthetic_samples(
    count: int,
    seed: int = 42,
    watermark_ts_ms: int = 1_700_000_000_000,
    base_offset: float = 1_000_000.0,
    include_faults: bool = True,
) -> list[ReelSample]:
    """Generate realistic silk reeling samples with optional large offset, padding, and faults."""
    rng = random.Random(seed)
    basins = ("basin-01", "basin-02", "basin-03")
    positions = ("pos-A", "pos-B", "pos-C", "pos-D")
    samples: list[ReelSample] = []

    for idx in range(count):
        basin = basins[idx % len(basins)]
        pos = positions[(idx // 2) % len(positions)]
        ts = watermark_ts_ms - (count - idx) * 25
        tension = base_offset + 18.5 + rng.uniform(-2.4, 2.4)
        sericin = 0.24 + rng.uniform(-0.04, 0.04)
        denier_err = rng.uniform(-1.5, 1.5)
        slub_score = rng.uniform(-1.5, 2.2)
        broken = False
        padding = False

        if include_faults and idx > 0 and idx % 19 == 0:
            ts = watermark_ts_ms + 500 + idx
        elif include_faults and idx > 0 and idx % 17 == 0:
            padding = True
            tension = -9999.0
        elif include_faults and idx > 0 and idx % 13 == 0:
            broken = True
        elif include_faults and idx > 0 and idx % 11 == 0:
            slub_score = 18.5 + rng.uniform(0.0, 5.0)

        samples.append(
            ReelSample(
                sample_id=f"s-{seed}-{idx:05d}",
                basin_id=basin,
                position_id=pos,
                event_ts_ms=ts,
                sample_seq=idx,
                tension_cn=tension,
                sericin_ratio=sericin,
                denier_error=denier_err,
                slub_score=slub_score,
                filament_broken=broken,
                is_padding=padding,
            )
        )
    return samples
