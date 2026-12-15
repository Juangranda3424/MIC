"""Count reviewed ONP instances per object x split x dataset and the cells below a minimum.

Only boxes with ``box_source == onp_review`` count: they are the boxes a human
confirmed in CVAT (``s05r_review import`` -> ``s05_import_labels``). Native
weapon boxes are ignored. Every object of the list (``common/onp_objects.py``)
appears in the inventory for every split and dataset, zeros included: an
object with no reviewed instance is exactly the gap the own recordings fill.

The minimum is a floor per split that flags an object absent or nearly absent
in that split, summed over datasets; it is not a training-sufficiency target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ...common.onp_objects import ONP_OBJECTS, OnpObject
from .errors import InventoryError

SPLITS = ("train", "val", "test")
DEFAULT_MINIMUMS = {"train": 30, "val": 10, "test": 10}
"""Reviewed instances per object and split below which a gap is reported (D3)."""

INVENTORY_COLUMNS = ["object", "confused_with", "detector", "split", "dataset", "instances",
                     "frames", "videos"]
GAP_COLUMNS = ["object", "split", "instances", "minimum", "missing", "datasets"]

NATIVE_SOURCE, ONP_SOURCE = "native", "onp_review"
BOX_SOURCES = (NATIVE_SOURCE, ONP_SOURCE)
NOT_REVIEWED = ("unlabeled", "missing_in_labels", "excluded")
"""``label_state`` values of a frame that does not count as reviewed: its ONP
review is not confirmed (s05 S7) or the frame is excluded from the dataset."""


@dataclass(frozen=True)
class DatasetLabels:
    """One label version: dataset name, ``frames.csv`` rows and ``boxes.csv`` rows."""

    name: str
    frame_rows: list[dict]
    box_rows: list[dict]


@dataclass
class InventoryResult:
    """Inventory rows (INVENTORY_COLUMNS), gap rows (GAP_COLUMNS) and totals for the meta."""

    rows: list[dict] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)
    totals: dict = field(default_factory=dict)


@dataclass
class _Cell:
    instances: int = 0
    frames: set = field(default_factory=set)
    videos: set = field(default_factory=set)


def validate_minimums(minimums: dict) -> dict[str, int]:
    """Return ``minimums`` as ``{split: int}``; every split named, every value >= 0.

    Raises:
        InventoryError: A split is missing or a value is not a non-negative integer.
    """
    if set(minimums) != set(SPLITS):
        raise InventoryError("minimums must name train, val, test: "
                             f"got {', '.join(sorted(minimums)) or 'nothing'}")
    checked = {}
    for split in SPLITS:
        value = minimums[split]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise InventoryError(f"minimum for {split} must be a non-negative integer, "
                                 f"got {value!r}")
        checked[split] = value
    return checked


def build_inventory(datasets: list[DatasetLabels], minimums: dict) -> InventoryResult:
    """Count reviewed ONP boxes and report the cells below ``minimums``.

    Args:
        datasets: Label versions in report order; names must be unique.
        minimums: ``{"train": n, "val": n, "test": n}`` reviewed instances per object.

    Raises:
        InventoryError: No dataset, duplicated name, bad minimum, a box with an unknown
            ``box_source``, ``split`` or ``original_class``, or a frame with an unknown split.
    """
    minimums = validate_minimums(minimums)
    if not datasets:
        raise InventoryError("no dataset given")
    names: list[str] = []
    for dataset in datasets:
        if dataset.name in names:
            raise InventoryError(f"duplicated dataset name '{dataset.name}'")
        names.append(dataset.name)

    objects = {obj.key: obj for obj in ONP_OBJECTS}
    cells = {(obj.key, split, name): _Cell()
             for obj in ONP_OBJECTS for split in SPLITS for name in names}
    reviewed = {name: dict.fromkeys(SPLITS, 0) for name in names}
    for dataset in datasets:
        _count_frames(dataset, reviewed[dataset.name])
        _count_boxes(dataset, objects, cells)

    rows = [_inventory_row(objects[key], split, name, cells[(key, split, name)])
            for key in objects for split in SPLITS for name in names]
    gaps = []
    for key in objects:
        for split in SPLITS:
            per_dataset = [(name, cells[(key, split, name)].instances) for name in names]
            total = sum(count for _, count in per_dataset)
            if total < minimums[split]:
                gaps.append({"object": key, "split": split, "instances": total,
                             "minimum": minimums[split], "missing": minimums[split] - total,
                             "datasets": ";".join(f"{n}={c}" for n, c in per_dataset)})
    by_dataset = {name: {split: sum(cells[(key, split, name)].instances for key in objects)
                         for split in SPLITS} for name in names}
    totals = {
        "datasets": names,
        "onp_instances": {split: sum(by_dataset[n][split] for n in names) for split in SPLITS},
        "onp_instances_by_dataset": by_dataset,
        "reviewed_frames": reviewed,
        "minimums": dict(minimums),
        "cells_below_minimum": len(gaps),
    }
    return InventoryResult(rows=rows, gaps=gaps, totals=totals)


def _count_frames(dataset: DatasetLabels, reviewed: dict[str, int]) -> None:
    for row in dataset.frame_rows:
        split = row["split"]
        if split not in SPLITS:
            raise InventoryError(f"{dataset.name}: frames.csv frame {row['frame_id']}: "
                                 f"split '{split}' is not train, val or test")
        if row["label_state"] not in NOT_REVIEWED:
            reviewed[split] += 1


def _count_boxes(dataset: DatasetLabels, objects: dict[str, OnpObject],
                 cells: dict[tuple, _Cell]) -> None:
    for box in dataset.box_rows:
        where = f"{dataset.name}: boxes.csv box {box['box_id']}"
        source = box["box_source"]
        if source not in BOX_SOURCES:
            raise InventoryError(f"{where}: box_source '{source}' is not native or onp_review")
        if source != ONP_SOURCE:
            continue
        split = box["split"]
        if split not in SPLITS:
            raise InventoryError(f"{where}: split '{split}' is not train, val or test")
        key = box["original_class"]
        if key not in objects:
            raise InventoryError(f"{where}: original_class '{key}' is not an object of the "
                                 "list (common/onp_objects.py)")
        cell = cells[(key, split, dataset.name)]
        cell.instances += 1
        cell.frames.add(box["frame_id"])
        cell.videos.add(box["video_id"])


def _inventory_row(obj: OnpObject, split: str, name: str, cell: _Cell) -> dict:
    return {"object": obj.key, "confused_with": obj.confused_with, "detector": obj.detector,
            "split": split, "dataset": name, "instances": cell.instances,
            "frames": len(cell.frames), "videos": len(cell.videos)}
