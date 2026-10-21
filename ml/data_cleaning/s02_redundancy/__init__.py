"""Redundancy stage (s02): near-duplicate frame groups per video, flag-don't-delete.

Layers: ``domain`` (pure pHash / Hamming / thumbnail MSE, grouping rule,
config model, review sampling and judgments), ``ports`` (feature loader
contract), ``adapters`` (Pillow, CSV and JSON I/O, review server and page),
``application`` (use cases) and ``cli``. Run with
``python -m ml.data_cleaning.s02_redundancy``; measure over-pruning by hand with
``python -m ml.data_cleaning.s02_redundancy.review {sample,serve,report}``.
"""

from .application.find_redundancy import (
    OUTPUT_COLUMNS, RedundancyResult, find_redundancy, summary_lines,
)
from .domain.config import RedundancyConfig
from .domain.errors import RedundancyError
from .domain.grouping import FrameFeatures, GroupDecision, group_frames, in_windows
from .domain.phash import hamming, phash, thumb_mse

__all__ = [
    "OUTPUT_COLUMNS", "FrameFeatures", "GroupDecision", "RedundancyConfig", "RedundancyError",
    "RedundancyResult", "find_redundancy", "group_frames", "hamming", "in_windows", "phash",
    "summary_lines", "thumb_mse",
]
