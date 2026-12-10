"""Public facade for cocoon basin reeling sample feed and watermark gating."""

from .models import FeedBatch, FeedPolicy, MaskedSample, ReelSample
from .service import BasinBatchFeedService, generate_synthetic_samples, is_valid_scalar

__all__ = [
    "BasinBatchFeedService",
    "FeedBatch",
    "FeedPolicy",
    "MaskedSample",
    "ReelSample",
    "generate_synthetic_samples",
    "is_valid_scalar",
]
