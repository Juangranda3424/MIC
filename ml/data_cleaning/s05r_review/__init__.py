"""Review exchange stage (s05r): proposals ↔ CVAT for the mandatory human review of ``objeto_no_peligroso``.

Layers: ``domain`` (batch planning, box validation and clipping, error),
``application`` (``export_batches``: proposals → CVAT batches, COCO 1.0
documents, labels, summary, meta; ``import_reviews``: CVAT exports → reviewed
boxes and per-frame review status), ``adapters`` (CVAT export files, staged
versioned output folders) and ``cli``. Run with
``python -m ml.data_cleaning.s05r_review export|import``. Stdlib only.
"""

from .application.export_batches import (
    BATCH_COLUMNS, ExportFrame, ReviewBatch, cvat_coco_document, labels_document, plan_export,
)
from .application.import_reviews import (
    BOX_COLUMNS, STATUS_COLUMNS, CvatExport, ImportResult, import_reviews,
)
from .domain.batching import plan_batches
from .domain.boxes import clip_box
from .domain.errors import ReviewError

__all__ = [
    "BATCH_COLUMNS", "BOX_COLUMNS", "STATUS_COLUMNS", "CvatExport", "ExportFrame", "ImportResult",
    "ReviewBatch", "ReviewError", "clip_box", "cvat_coco_document", "import_reviews",
    "labels_document", "plan_batches", "plan_export",
]
