"""Extract stage (s02): sample frames from each split video and flag technical issues.

Layers: ``domain`` (pure frame metrics, keep/discard rules and config model).
Adapters (ffmpeg, CSV I/O), application and cli come next. Rule: flag, don't
delete; only black, frozen or corrupt frames are discarded.
"""

from .domain.config import ExtractConfig
from .domain.errors import ExtractError
from .domain.metrics import FrameMetrics, compute_metrics
from .domain.rules import (
    DISCARDED, FLAG_BLURRY, FLAG_DARK, FLAG_SATURATED, KEPT, REASON_BLACK, REASON_CORRUPT,
    REASON_FROZEN, FrameDecision, classify, corrupt_decision,
)

__all__ = [
    "DISCARDED", "FLAG_BLURRY", "FLAG_DARK", "FLAG_SATURATED", "KEPT", "REASON_BLACK",
    "REASON_CORRUPT", "REASON_FROZEN", "ExtractConfig", "ExtractError", "FrameDecision",
    "FrameMetrics", "classify", "compute_metrics", "corrupt_decision",
]
