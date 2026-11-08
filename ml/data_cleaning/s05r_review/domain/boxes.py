"""Domain: validate a reviewed COCO box and clip it to its image."""

from __future__ import annotations

import math

from .errors import ReviewError


def clip_box(bbox, img_width: int, img_height: int) -> tuple[float, float, float, float] | None:
    """Return ``bbox`` (``[x, y, w, h]`` pixels) clipped to the image, or None when it lies outside.

    Raises:
        ReviewError: ``bbox`` is not four finite numbers, or its width or
            height is not positive.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in bbox):
        raise ReviewError(f"bbox must be four finite numbers [x, y, w, h], got {bbox!r}")
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        raise ReviewError(f"bbox {list(bbox)} has a non-positive width or height")
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, img_width), min(y + h, img_height)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0
