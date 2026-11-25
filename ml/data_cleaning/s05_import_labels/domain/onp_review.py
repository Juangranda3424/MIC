"""Domain: the reviewed non-dangerous object (ONP) labels written by ``s05r_review import``.

A frame is ONP-reviewed when its ``review_status.csv`` row says
``reviewed == true``; only reviewed frames can become background (S7, D2).
Reviewed boxes are in the pixels of the image shown in CVAT
(``img_width`` x ``img_height``) and carry the ONP object key (subtype).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...common.categories import OBJETO_NO_PELIGROSO
from ...common.onp_objects import onp_object
from .errors import ImportLabelsError

STATUS_COLUMNS = ["frame_id", "video_id", "split", "reviewed"]
BOX_COLUMNS = ["frame_id", "class_name", "object", "x_min", "y_min", "width", "height",
               "img_width", "img_height"]
_FLAGS = {"true": True, "false": False}


@dataclass(frozen=True)
class ReviewedBox:
    """One reviewed ONP box: object key and box in CVAT image pixels."""

    object: str
    x: float
    y: float
    width: float
    height: float
    img_width: int
    img_height: int


@dataclass(frozen=True)
class OnpReview:
    """Reviewed frames (``frame_id`` → ``(video_id, split)``) and their boxes."""

    frames: dict[str, tuple[str, str]]
    boxes: dict[str, tuple[ReviewedBox, ...]] = field(default_factory=dict)
    source: str = ""


def parse_onp_review(status_rows: list[dict], box_rows: list[dict], source: str) -> OnpReview:
    """Return the ONP review of ``review_status.csv`` and ``reviewed_boxes.csv`` rows.

    Args:
        status_rows: Rows with STATUS_COLUMNS.
        box_rows: Rows with BOX_COLUMNS.
        source: Label of the review (its folder), recorded in the label meta.

    Raises:
        ImportLabelsError: A ``reviewed`` value is not true/false, a frame is
            listed twice, a box belongs to a frame that is not reviewed, its
            class is not ``objeto_no_peligroso``, its object is not in the ONP
            list, a number is invalid or not finite, a box size is negative or
            an image size is not positive.
    """
    frames: dict[str, tuple[str, str]] = {}
    seen: set[str] = set()
    for row in status_rows:
        fid = row["frame_id"]
        flag = _FLAGS.get(row["reviewed"].strip().lower())
        if flag is None:
            raise ImportLabelsError(f"onp review: frame {fid!r} has reviewed "
                                    f"{row['reviewed']!r} (expected true or false)")
        if fid in seen:
            raise ImportLabelsError(f"onp review: frame {fid!r} is listed twice")
        seen.add(fid)
        if flag:
            frames[fid] = (row["video_id"], row["split"])
    boxes: dict[str, list[ReviewedBox]] = {}
    for row in box_rows:
        fid = row["frame_id"]
        if fid not in frames:
            raise ImportLabelsError(f"onp review: box on frame {fid!r}, which is not reviewed")
        if row["class_name"] != OBJETO_NO_PELIGROSO:
            raise ImportLabelsError(f"onp review: box on frame {fid!r} has class "
                                    f"{row['class_name']!r} (expected {OBJETO_NO_PELIGROSO})")
        try:
            onp_object(row["object"])
            box = ReviewedBox(row["object"], float(row["x_min"]), float(row["y_min"]),
                              float(row["width"]), float(row["height"]),
                              int(row["img_width"]), int(row["img_height"]))
            _check_box(box)
        except ValueError as exc:
            raise ImportLabelsError(f"onp review: box on frame {fid!r}: {exc}") from None
        boxes.setdefault(fid, []).append(box)
    return OnpReview(frames, {fid: tuple(found) for fid, found in boxes.items()}, source)


def _check_box(box: ReviewedBox) -> None:
    """Raise ValueError unless the box numbers are finite, its size >= 0 and the image > 0."""
    if not all(math.isfinite(v) for v in (box.x, box.y, box.width, box.height)):
        raise ValueError("box numbers must be finite")
    if box.width < 0 or box.height < 0:
        raise ValueError("box width and height must not be negative")
    if box.img_width <= 0 or box.img_height <= 0:
        raise ValueError("image width and height must be positive")
