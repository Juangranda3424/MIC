"""Structural validation of a YOLO dataset tree before it is exported.

Rules: every image has a label file and every label file an image (matched by
file stem inside the split); label lines are ``class cx cy w h`` with an
integer class id in range and four numbers in [0, 1]; an empty label file
means "no object"; no split is empty; a class with boxes in one split has
boxes in every split; every image opens (header check, by the adapter); and,
when the materialized index is given, it lists exactly the images on disk.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .data_yaml import SPLITS


@dataclass(frozen=True)
class SplitListing:
    """What the adapter found in one split.

    ``images``: stem -> relative image path. ``labels``: stem -> (relative
    label path, text). ``unreadable``: relative image path -> reason.
    """

    images: Mapping[str, str]
    labels: Mapping[str, tuple[str, str]]
    unreadable: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationResult:
    """All errors (empty when valid) and per-split counts seen on disk."""

    errors: tuple[str, ...]
    counts: dict[str, dict]

    @property
    def ok(self) -> bool:
        return not self.errors


def parse_label(text: str, n_classes: int) -> tuple[list[int], list[str]]:
    """Return the class ids of a label file's lines and the errors found (1-based lines)."""
    ids: list[int] = []
    errors: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        where = f"line {number}"
        if len(parts) != 5:
            errors.append(f"{where}: expected 5 values (class cx cy w h), got {len(parts)}")
            continue
        try:
            class_id = int(parts[0])
        except ValueError:
            errors.append(f"{where}: class id {parts[0]!r} is not an integer")
            continue
        if not 0 <= class_id < n_classes:
            errors.append(f"{where}: class id {class_id} out of range 0..{n_classes - 1}")
            continue
        try:
            values = [float(p) for p in parts[1:]]
        except ValueError:
            errors.append(f"{where}: a coordinate is not a number")
            continue
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values):
            errors.append(f"{where}: coordinate out of [0, 1]")
            continue
        ids.append(class_id)
    return ids, errors


def _check_split(split: str, listing: SplitListing, classes: Sequence[str],
                 errors: list[str]) -> dict:
    """Append the split's errors; return its counts."""
    boxes: dict[str, int] = {}
    empty = 0
    for stem, rel in sorted(listing.images.items()):
        if stem not in listing.labels:
            errors.append(f"{rel}: no label file")
    for rel, reason in sorted(listing.unreadable.items()):
        errors.append(f"{rel}: unreadable image ({reason})")
    for stem, (rel, text) in sorted(listing.labels.items()):
        if stem not in listing.images:
            errors.append(f"{rel}: no image")
        ids, problems = parse_label(text, len(classes))
        errors.extend(f"{rel}: {problem}" for problem in problems)
        if not ids and not problems:
            empty += 1
        for class_id in ids:
            boxes[classes[class_id]] = boxes.get(classes[class_id], 0) + 1
    if not listing.images:
        errors.append(f"split {split} has no images")
    return {"images": len(listing.images), "empty_labels": empty, "boxes": boxes}


def validate_dataset(listings: Mapping[str, SplitListing], classes: Sequence[str],
                     index_images: set[str] | None = None) -> ValidationResult:
    """Validate train/val/test listings; ``index_images`` are the index's image paths."""
    errors: list[str] = []
    counts: dict[str, dict] = {}
    for split in SPLITS:
        listing = listings.get(split, SplitListing(images={}, labels={}))
        counts[split] = _check_split(split, listing, classes, errors)
    for class_id, name in enumerate(classes):
        present = [s for s in SPLITS if counts[s]["boxes"].get(name)]
        missing = [s for s in SPLITS if s not in present]
        if present and missing:
            errors.append(f"class {name} (id {class_id}) has boxes in {', '.join(present)} "
                          f"but none in {', '.join(missing)}")
    if index_images is not None:
        on_disk = {rel for listing in listings.values() for rel in listing.images.values()}
        errors.extend(f"{rel}: not in materialized_index.csv"
                      for rel in sorted(on_disk - index_images))
        errors.extend(f"{rel}: listed in materialized_index.csv but missing"
                      for rel in sorted(index_images - on_disk))
    return ValidationResult(errors=tuple(errors), counts=counts)
