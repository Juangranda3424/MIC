"""Extract stage (s02): sample frames from each split video and flag technical issues.

Layers: ``domain`` (pure frame metrics, keep/discard rules, sampling step and
config model), ``ports`` (extractor and loader contracts), ``adapters``
(ffmpeg, Pillow, CSV and JSON I/O), ``application`` (use case) and ``cli``.
Rule: flag, don't delete; only black, frozen or corrupt frames are marked
discarded, and their files stay on disk. Run with
``python -m ml.data_cleaning.s01_extract --input <raw videos root>``.
Flag thresholds are calibrated from frames judged by hand with
``python -m ml.data_cleaning.s01_extract.calibrate {sample,review,fit}``.
"""

from .application.extract_frames import (
    INDEX_COLUMNS, ExtractResult, VideoJob, extract_frames, plan_jobs, summary_lines,
)
from .domain.config import ExtractConfig
from .domain.errors import ExtractError
from .domain.metrics import FrameMetrics, compute_metrics
from .domain.rules import (
    DISCARDED, FLAG_BLURRY, FLAG_DARK, FLAG_SATURATED, KEPT, REASON_BLACK, REASON_CORRUPT,
    REASON_FROZEN, FrameDecision, classify, corrupt_decision,
)
from .domain.sampling import sampling_step
from .ports import ExtractedFrame, ExtractionFailed, FrameExtractor, FrameLoader

__all__ = [
    "DISCARDED", "FLAG_BLURRY", "FLAG_DARK", "FLAG_SATURATED", "INDEX_COLUMNS", "KEPT",
    "REASON_BLACK", "REASON_CORRUPT", "REASON_FROZEN", "ExtractConfig", "ExtractError",
    "ExtractResult", "ExtractedFrame", "ExtractionFailed", "FrameDecision", "FrameExtractor",
    "FrameLoader", "FrameMetrics", "VideoJob", "classify", "compute_metrics", "corrupt_decision",
    "extract_frames", "plan_jobs", "sampling_step", "summary_lines",
]
