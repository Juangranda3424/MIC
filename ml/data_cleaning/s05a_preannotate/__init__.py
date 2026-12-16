"""Pre-annotation stage (s05a): ``objeto_no_peligroso`` proposals for human review.

Layers: ``domain`` (detection → proposal: remap to the object list, confidence
filter, clipping; config model), ``ports`` (detector contract), ``adapters``
(ultralytics YOLO COCO / YOLOE / optional SAM 3 detectors, JSON config, versioned output folder),
``application`` (use case, COCO document, summary, meta) and ``cli``. Run with
``python -m ml.data_cleaning.s05a_preannotate``. ``ultralytics`` is imported
only by ``adapters/ultralytics_detectors.py``.
"""

from .application.preannotate import (
    FRAME_COLUMNS, PROPOSAL_COLUMNS, PreannotateResult, build_meta, coco_document,
    preannotate, summary_lines,
)
from .domain.config import PreannotateConfig
from .domain.errors import PreannotateError
from .domain.proposals import Detection, Proposal, to_proposal

__all__ = [
    "FRAME_COLUMNS", "PROPOSAL_COLUMNS", "Detection", "PreannotateConfig", "PreannotateError",
    "PreannotateResult", "Proposal", "build_meta", "coco_document", "preannotate",
    "summary_lines", "to_proposal",
]
