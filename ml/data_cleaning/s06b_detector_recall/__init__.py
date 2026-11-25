"""Detector recall stage (s06b): which objects need the SAM 3 fallback (S4).

Compares the pre-annotation proposals of one detector (``s05a_preannotate``)
with the human-reviewed boxes (``s05r_review import``) on a sample of reviewed
frames per object, and decides per object ``ok``, ``sam3_fallback`` (recall
below the threshold) or ``insufficient_sample``.

Layers: ``domain`` (IoU, matching, sample, decision), ``adapters`` (versioned
outputs), ``application`` (read inputs, summary, meta) and ``cli``. Run with
``python -m ml.data_cleaning.s06b_detector_recall``.
"""

from .application.measure import read_inputs, summary_lines
from .domain.errors import RecallError
from .domain.recall import (
    DECISIONS, RECALL_COLUMNS, RecallInputs, RecallParams, RecallResult, count_matches, iou,
    measure_recall,
)

__all__ = [
    "DECISIONS", "RECALL_COLUMNS", "RecallError", "RecallInputs", "RecallParams", "RecallResult",
    "count_matches", "iou", "measure_recall", "read_inputs", "summary_lines",
]
