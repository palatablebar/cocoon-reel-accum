"""Public facade for fixed-precision Decimal multi-position shard reduction."""

from .models import (
    DECIMAL_QUANTUM,
    ShardAccumulator,
    ShardContribution,
    ShardReductionReport,
    quantize_decimal,
)
from .service import FilatureShardSumService

__all__ = [
    "DECIMAL_QUANTUM",
    "FilatureShardSumService",
    "ShardAccumulator",
    "ShardContribution",
    "ShardReductionReport",
    "quantize_decimal",
]
