"""Public facade for slub impulse outlier detection and overflow-safe weighting."""

from .models import (
    GuardedBatch,
    GuardedSample,
    SlubGuardPolicy,
)
from .service import SlubOutlierGuardService, compute_stable_weights, safe_logistic

__all__ = [
    "GuardedBatch",
    "GuardedSample",
    "SlubGuardPolicy",
    "SlubOutlierGuardService",
    "compute_stable_weights",
    "safe_logistic",
]
