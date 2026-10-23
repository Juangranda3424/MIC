"""Import-labels stage (s05, import half of stage 5): existing label files → per-frame labels.

Layers: ``domain`` (label model, class mapping by name, box placement:
scaling, clipping, zero-area drop), ``ports`` (label reader and locator contracts),
``adapters`` (COCO and VOC readers, versioned output folder), ``application`` (use
case, summary, meta) and ``cli``. Run with
``python -m ml.data_cleaning.s05_import_labels --input <raw dataset root>``.
Pseudo-labelling / tracking (stage 5b) needs a trained model and is not built.
"""

from .application.import_labels import (
    BOX_COLUMNS, FRAME_COLUMNS, LABEL_STATES, ImportResult, build_meta, import_labels,
    summary_lines,
)
from .domain.errors import ImportLabelsError
from .domain.geometry import PlacedBox, place_box
from .domain.labels import LabelBox, LabelDocument, LabelImage, resolve_class

__all__ = [
    "BOX_COLUMNS", "FRAME_COLUMNS", "LABEL_STATES", "ImportLabelsError", "ImportResult",
    "LabelBox", "LabelDocument", "LabelImage", "PlacedBox", "build_meta", "import_labels",
    "place_box", "resolve_class", "summary_lines",
]
