"""Domain: place a label box on the extracted frame (scale, clip, drop if empty).

Coordinate spaces (profile ``labels.coordinate_space``):
- ``declared_image_size``: box pixels refer to the image size declared in the
  label file; they are scaled by ``frame / declared`` on each axis.
- ``native``: box pixels already are frame pixels; no scaling.

After scaling the box is clipped to ``[0, frame_w] x [0, frame_h]``. A box
whose clipped area is below ``MIN_AREA`` square pixels is dropped (None).
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ImportLabelsError
from .labels import LabelBox

DECLARED_IMAGE_SIZE = "declared_image_size"
NATIVE = "native"
MIN_AREA = 1.0
_EPS = 1e-9


@dataclass(frozen=True)
class PlacedBox:
    """A box in frame pixels (top-left origin) and whether clipping changed it."""

    x_min: float
    y_min: float
    width: float
    height: float
    clipped: bool


def place_box(box: LabelBox, declared: tuple[int, int] | None, frame: tuple[int, int],
              coordinate_space: str) -> PlacedBox | None:
    """Return ``box`` in frame pixels, clipped to the frame, or None when its area is < 1 px.

    Args:
        box: Box as written in the label file.
        declared: ``(width, height)`` the label file declares for the image.
        frame: ``(width, height)`` of the extracted frame.
        coordinate_space: ``declared_image_size`` or ``native``.

    Raises:
        ImportLabelsError: Unknown coordinate space, or a missing / non-positive
            declared size when it is needed for scaling.
    """
    frame_w, frame_h = frame
    if coordinate_space == DECLARED_IMAGE_SIZE:
        if not declared or declared[0] <= 0 or declared[1] <= 0:
            raise ImportLabelsError(f"cannot scale: declared image size {declared!r}")
        sx, sy = frame_w / declared[0], frame_h / declared[1]
    elif coordinate_space == NATIVE:
        sx = sy = 1.0
    else:
        raise ImportLabelsError(f"unknown coordinate space {coordinate_space!r}")
    x1, y1 = box.x * sx, box.y * sy
    x2, y2 = (box.x + box.width) * sx, (box.y + box.height) * sy
    cx1, cy1 = max(0.0, x1), max(0.0, y1)
    cx2, cy2 = min(float(frame_w), x2), min(float(frame_h), y2)
    width, height = cx2 - cx1, cy2 - cy1
    if width <= 0 or height <= 0 or width * height < MIN_AREA:
        return None
    clipped = any(abs(a - b) > _EPS for a, b in ((x1, cx1), (y1, cy1), (x2, cx2), (y2, cy2)))
    return PlacedBox(cx1, cy1, width, height, clipped)
