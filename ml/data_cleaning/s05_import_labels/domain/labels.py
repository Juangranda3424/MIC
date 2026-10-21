"""Domain: parsed label documents (format-independent) and class mapping by name.

A reader adapter turns a label file into a ``LabelDocument``: one ``LabelImage``
per label image id, each with its declared size and its boxes. Boxes carry
the class *name* as written in the file; ids are file-local and never used
for mapping.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LabelBox:
    """One box as written in the label file: ``[x, y, width, height]`` pixels, top-left origin."""

    annotation_id: str
    class_name: str
    x: float
    y: float
    width: float
    height: float


@dataclass
class LabelImage:
    """One labelled image: its id, the size the file declares for it and its boxes."""

    image_id: int
    width: int
    height: int
    boxes: list[LabelBox] = field(default_factory=list)


@dataclass
class LabelDocument:
    """A parsed label file: label image id → ``LabelImage``."""

    images: dict[int, LabelImage] = field(default_factory=dict)


def resolve_class(name: str, category_map: Mapping[str, str], case_sensitive: bool) -> str:
    """Map a label class name to its unified category through the profile map.

    Returns:
        The unified category, or ``""`` when the name is not in the map.
    """
    if case_sensitive:
        return category_map.get(name, "")
    folded = name.casefold()
    return next((v for k, v in category_map.items() if k.casefold() == folded), "")
