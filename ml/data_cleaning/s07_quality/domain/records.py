"""Domain: the joined frame and box records every quality metric reads."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameRecord:
    """One kept frame: frames index + manifest + label state + redundancy decision.

    ``luma_mean`` is None when the index holds no value; ``selected`` is the
    redundancy stage ``selected`` column (True when no redundancy index is given).
    """

    frame_id: str
    video_id: str
    split: str
    category: str
    camera_id: str
    location_id: str
    subject_id: str
    environment: str
    label_state: str
    box_count: int
    luma_mean: float | None
    selected: bool
    width: int
    height: int


@dataclass(frozen=True)
class BoxRecord:
    """One box in frame pixels (top-left origin), from the labels ``boxes.csv``.

    ``original_class`` is the raw native class or the ONP object (subtype); blank
    when the labels predate that column.
    """

    frame_id: str
    split: str
    class_name: str
    x: float
    y: float
    width: float
    height: float
    img_width: int
    img_height: int
    original_class: str = ""
