"""Unified model categories (PROC-01 "Clases del modelo"), shared by every stage.

Every dataset class label and every own-recording name code maps to one of
four unified categories. ``sin_objeto`` is the negative class and needs no
bounding-box annotations; the other three do.

A dataset profile may also exclude raw labels (``excluded_labels``): they have
no unified category and the data that shows them is removed from the dataset,
never kept as background or negative.
"""

from __future__ import annotations

from collections.abc import Mapping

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


def excluded_reason(label: str | None, excluded_labels: Mapping[str, str],
                    case_sensitive: bool = True) -> str:
    """Return why a raw label is excluded, or ``""`` when it is not excluded.

    Args:
        label: Raw dataset class label or folder name.
        excluded_labels: Raw label → exclusion reason (from the profile).
        case_sensitive: When False, labels are compared case-insensitively.
    """
    label = label or ""
    if case_sensitive:
        return excluded_labels.get(label, "")
    folded = label.casefold()
    return next((v for k, v in excluded_labels.items() if k.casefold() == folded), "")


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
