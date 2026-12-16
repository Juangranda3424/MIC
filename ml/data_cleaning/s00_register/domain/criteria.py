"""Domain: video-level acceptance criteria (PROC-01) as pure functions."""

from __future__ import annotations

from collections.abc import Mapping

from .categories import LABELED_CATEGORIES, UNIFIED_CATEGORIES
from .naming import REQUIRED_METADATA

MIN_WIDTH = 640
MIN_HEIGHT = 480
MIN_FPS = 15

STATUS_ACCEPTED = "accepted"
STATUS_PENDING_LABEL = "pending_label"
STATUS_EXCLUDED = "excluded"


def as_float(value) -> float | None:
    """Coerce a probe value to float.

    Args:
        value: Number, numeric string, ``""`` or None.

    Returns:
        The float value, or None when it is blank or not numeric.
    """
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def round_or_blank(value, digits: int = 3):
    """Round a numeric probe value for the manifest.

    Args:
        value: Number, numeric string, ``""`` or None.
        digits: Decimal places to keep.

    Returns:
        The rounded float, or ``""`` when the value is not numeric.
    """
    number = as_float(value)
    return "" if number is None else round(number, digits)


def evaluate_row(
    row: Mapping, min_width: float = MIN_WIDTH, min_height: float = MIN_HEIGHT,
    min_fps: float = MIN_FPS, excluded_reason: str = "",
) -> tuple[str, str]:
    """Apply the acceptance rules to one manifest row; the first failing rule wins.

    Rules, in order: excluded label (``excluded_reason``), unreadable, duplicate, unknown_category, missing_metadata,
    low_resolution, low_fps. License/consent is not a criterion: it is stated
    only in the final dataset document.

    Args:
        row: Manifest row; ``category`` holds the unified category and probe
            fields may be numbers, strings or blank.
        min_width: Minimum width in pixels (from the profile's ``acceptance``).
        min_height: Minimum height in pixels.
        min_fps: Minimum frame rate.
        excluded_reason: Why the profile excludes the video's raw label
            (``""`` when it does not); used as the ``exclusion_reason``.

    Returns:
        ``(status, exclusion_reason)``: ``("excluded", <code>)``,
        ``("pending_label", "")`` for categories that need bounding boxes
        (``LABELED_CATEGORIES``) without label.json, or
        ``("accepted", "")``.
    """
    if excluded_reason:
        return STATUS_EXCLUDED, excluded_reason
    width = as_float(row.get("width"))
    height = as_float(row.get("height"))
    fps = as_float(row.get("fps"))
    if width is None or height is None:
        return STATUS_EXCLUDED, "unreadable"
    if row.get("duplicate_of"):
        return STATUS_EXCLUDED, "duplicate"
    category = row.get("category", "")
    if category not in UNIFIED_CATEGORIES:
        return STATUS_EXCLUDED, "unknown_category"
    if not all(row.get(k) for k in REQUIRED_METADATA):
        return STATUS_EXCLUDED, "missing_metadata"
    if width < min_width or height < min_height:
        return STATUS_EXCLUDED, "low_resolution"
    if fps is None or fps < min_fps:
        return STATUS_EXCLUDED, "low_fps"
    if category in LABELED_CATEGORIES and row.get("has_label_json") != "true":
        return STATUS_PENDING_LABEL, ""
    return STATUS_ACCEPTED, ""
