"""Unified model categories (PROC-01 "Clases del modelo"), shared by every stage.

Every dataset class label and every own-recording name code maps to one of
four unified categories. ``sin_objeto`` is the negative class and needs no
bounding-box annotations; the other three do.
"""

from __future__ import annotations

ARMA_DE_FUEGO = "arma_de_fuego"
CUCHILLO = "cuchillo"
OBJETO_NO_PELIGROSO = "objeto_no_peligroso"
SIN_OBJETO = "sin_objeto"

UNIFIED_CATEGORIES = frozenset({ARMA_DE_FUEGO, CUCHILLO, OBJETO_NO_PELIGROSO, SIN_OBJETO})
LABELED_CATEGORIES = frozenset({ARMA_DE_FUEGO, CUCHILLO, OBJETO_NO_PELIGROSO})

DETECTION_CLASSES = (ARMA_DE_FUEGO, CUCHILLO, OBJETO_NO_PELIGROSO)
"""Detection classes in model order (PROC-01): the index is the YOLO class id.

Single source of truth for the materialized labels and the export ``data.yaml``.
``sin_objeto`` has no id: its frames get an empty label file.
"""


def detection_class_id(name: str) -> int:
    """Return the YOLO class id of a detection class.

    Raises:
        ValueError: ``name`` is not a detection class (``sin_objeto`` included).
    """
    try:
        return DETECTION_CLASSES.index(name)
    except ValueError:
        raise ValueError(f"not a detection class: {name!r} "
                         f"(expected one of {', '.join(DETECTION_CLASSES)})") from None
