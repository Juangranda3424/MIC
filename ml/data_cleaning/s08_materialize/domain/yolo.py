"""Domain: YOLO label lines (``class cx cy w h``, normalized to [0, 1], 6 decimals)."""

from __future__ import annotations

from ...common.categories import detection_class_id
from .errors import MaterializeError
from .selection import Box


def yolo_line(class_id: int, box: Box, img_width: int, img_height: int) -> str:
    """Return one YOLO line for a box in frame pixels.

    Raises:
        MaterializeError: Non-positive image or box size, or a box outside the frame.
    """
    if img_width <= 0 or img_height <= 0:
        raise MaterializeError(f"image size must be positive, got {img_width}x{img_height}")
    if box.width <= 0 or box.height <= 0:
        raise MaterializeError(f"box size must be positive, got {box.width}x{box.height}")
    if (box.x < 0 or box.y < 0 or box.x + box.width > img_width
            or box.y + box.height > img_height):
        raise MaterializeError(f"box {box} is outside the {img_width}x{img_height} frame")
    values = ((box.x + box.width / 2) / img_width, (box.y + box.height / 2) / img_height,
              box.width / img_width, box.height / img_height)
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in values)


def label_text(boxes: tuple[Box, ...], img_width: int, img_height: int) -> str:
    """Return the label file content: one line per box, or "" (empty / negative frame).

    Raises:
        MaterializeError: A box is invalid or its class is not a detection class.
    """
    lines = []
    for box in boxes:
        try:
            class_id = detection_class_id(box.class_name)
        except ValueError as exc:
            raise MaterializeError(str(exc)) from None
        lines.append(yolo_line(class_id, box, img_width, img_height) + "\n")
    return "".join(lines)
