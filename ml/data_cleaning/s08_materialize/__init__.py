"""Materialize stage (s08): train / val / test in the Ultralytics layout, with leakage checks.

Layers: ``domain`` (frame selection, YOLO lines, leakage checks, config),
``adapters`` (sha256 + stage-2 pHash, output tree with marker-guarded
overwrite and hardlink/copy placement, JSON config and report),
``application`` (plan → check → write) and ``cli``. Run with
``python -m ml.data_cleaning.s08_materialize``.
"""

from .application.materialize import (
    MaterializeInputs, Plan, build_report, plan_dataset, summary_lines, write_dataset,
)
from .domain.config import MaterializeConfig
from .domain.errors import MaterializeError
from .domain.leakage import CheckResult, blocking_failed, run_checks
from .domain.selection import Box, SelectedFrame, Selection, select_frames
from .domain.yolo import label_text, yolo_line

__all__ = [
    "Box", "CheckResult", "MaterializeConfig", "MaterializeError", "MaterializeInputs", "Plan",
    "SelectedFrame", "Selection", "blocking_failed", "build_report", "label_text",
    "plan_dataset", "run_checks", "select_frames", "summary_lines", "write_dataset",
    "yolo_line",
]
