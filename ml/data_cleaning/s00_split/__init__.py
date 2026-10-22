"""Split stage (s01): assign manifest videos to train/val/test and freeze the test set.

Layers: ``domain`` (pure config model, assignment and leakage checks),
``adapters`` (CSV and JSON I/O), ``application`` (use case) and ``cli``
(argument parsing). Run with ``python -m ml.data_cleaning.s00_split``.
"""

from .application.assign_splits import (
    SplitResult, assign_splits, freeze_test, summary_lines, unfreeze_test,
)
from .domain.assignment import OUTPUT_COLUMNS
from .domain.config import SPLITS, FrozenVideo, SplitConfig
from .domain.errors import SplitError

__all__ = [
    "OUTPUT_COLUMNS", "SPLITS", "FrozenVideo", "SplitConfig", "SplitError", "SplitResult",
    "assign_splits", "freeze_test", "summary_lines", "unfreeze_test",
]
