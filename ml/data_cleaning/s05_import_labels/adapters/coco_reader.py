"""Adapter: read a COCO label file into a ``LabelDocument`` (classes by category name).

Only ``categories`` (id, name), ``images`` (id, width, height) and
``annotations`` (id, image_id, category_id, bbox) are used. Category ids are
local to each file, so every box carries its category *name*.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..domain.labels import LabelBox, LabelDocument, LabelImage


def read_coco(path: Path) -> LabelDocument | None:
    """Return the parsed COCO file at ``path``, or None when it does not exist.

    Raises:
        ValueError: Invalid JSON or structure (missing sections, unknown image
            or category id, a bbox that is not 4 non-negative-size numbers).
        OSError: The file exists but cannot be read.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return _parse(data)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid COCO file ({exc!r})") from exc


def _parse(data) -> LabelDocument:
    if not isinstance(data, dict):
        raise ValueError("top level is not an object")
    for key in ("categories", "images", "annotations"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"missing list {key!r}")
    names = {int(c["id"]): str(c["name"]) for c in data["categories"]}
    images = {}
    for entry in data["images"]:
        image_id = int(entry["id"])
        images[image_id] = LabelImage(image_id=image_id, width=int(entry["width"]),
                                      height=int(entry["height"]))
    for ann in data["annotations"]:
        image_id, category_id = int(ann["image_id"]), int(ann["category_id"])
        if image_id not in images:
            raise ValueError(f"annotation {ann.get('id')} points to unknown image {image_id}")
        if category_id not in names:
            raise ValueError(f"annotation {ann.get('id')} has unknown category {category_id}")
        x, y, w, h = _bbox(ann["bbox"])
        images[image_id].boxes.append(LabelBox(annotation_id=str(ann["id"]),
                                               class_name=names[category_id],
                                               x=x, y=y, width=w, height=h))
    return LabelDocument(images=images)


def _bbox(value) -> tuple[float, float, float, float]:
    """Validate ``[x, y, w, h]``: four finite numbers (no bools), ``w`` and ``h`` >= 0."""
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"bbox {value!r} is not [x, y, w, h]")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in value):
        raise ValueError(f"bbox {value!r} holds a non-number")
    if value[2] < 0 or value[3] < 0:
        raise ValueError(f"bbox {value!r} has a negative size")
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])
