"""Domain: pure quality metrics over joined frame and box records.

Every function is deterministic and does no I/O. Splits are always reported in
``train, val, test`` order (plus ``all`` where noted); percentages are 0..100.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np

from ...common.categories import DETECTION_CLASSES, LABELED_CATEGORIES, OBJETO_NO_PELIGROSO
from ...common.splits import KNOWN_SPLITS
from .records import BoxRecord, FrameRecord

BACKGROUND_STATES = ("empty", "negative")
# Relative box area bins (fraction of the frame), edges in ascending order.
AREA_BIN_EDGES = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0)
MAX_EXAMPLES = 10
BLANK = "(blank)"
WEAPON_CLASSES = tuple(c for c in DETECTION_CLASSES if c != OBJETO_NO_PELIGROSO)


def _pct(part: int, whole: int) -> float | None:
    return round(100.0 * part / whole, 3) if whole else None


def distribution(values: Iterable[float]) -> dict:
    """Return count, mean, population std, min, p5, p50, p95 and max (None when empty)."""
    data = np.asarray(list(values), dtype=float)
    if data.size == 0:
        return {"count": 0, **{k: None for k in ("mean", "std", "min", "p5", "p50", "p95",
                                                  "max")}}
    p5, p50, p95 = np.percentile(data, [5, 50, 95])
    return {"count": int(data.size), "mean": round(float(data.mean()), 4),
            "std": round(float(data.std()), 4), "min": round(float(data.min()), 6),
            "p5": round(float(p5), 6), "p50": round(float(p50), 6),
            "p95": round(float(p95), 6), "max": round(float(data.max()), 6)}


def group_distribution(pairs: Iterable[tuple[str, float]]) -> dict[str, dict]:
    """Return ``distribution`` per key of ``(key, value)`` pairs, keys sorted."""
    groups: dict[str, list[float]] = defaultdict(list)
    for key, value in pairs:
        groups[key].append(value)
    return {key: distribution(groups[key]) for key in sorted(groups)}


def coverage(frames: list[FrameRecord], boxes: list[BoxRecord], dimension: str) -> dict:
    """Frames, videos, boxes and selected frames per ``dimension`` value and split.

    ``dimension`` is a ``FrameRecord`` field (e.g. ``camera_id``); blank values
    are reported as ``(blank)``. Only splits that hold frames of that value
    appear, plus ``all``.
    """
    box_count = Counter(b.frame_id for b in boxes)
    cells: dict[str, dict[str, dict]] = defaultdict(dict)
    videos: dict[tuple[str, str], set] = defaultdict(set)
    for f in frames:
        value = getattr(f, dimension) or BLANK
        for split in (f.split, "all"):
            cell = cells[value].setdefault(split, {"frames": 0, "videos": 0, "boxes": 0,
                                                   "selected_frames": 0})
            cell["frames"] += 1
            cell["boxes"] += box_count[f.frame_id]
            cell["selected_frames"] += int(f.selected)
            videos[(value, split)].add(f.video_id)
    for (value, split), ids in videos.items():
        cells[value][split]["videos"] = len(ids)
    order = (*KNOWN_SPLITS, "all")
    return {value: {s: cells[value][s] for s in sorted(cells[value], key=_split_key(order))}
            for value in sorted(cells)}


def _split_key(order: tuple[str, ...]):
    return lambda split: (order.index(split) if split in order else len(order), split)


def class_sufficiency(frames: list[FrameRecord], boxes: list[BoxRecord], min_images: int,
                      min_instances: int, train_split: str = "train") -> dict:
    """Images (frames with >= 1 box) and instances per class and split, and the train gap.

    Classes are those with boxes plus the box-taking categories of the frames
    (a category with frames but no boxes shows a full gap). ``selected_*``
    counts only frames kept by the redundancy stage.
    """
    selected = {f.frame_id: f.selected for f in frames}
    classes = {b.class_name for b in boxes} | {f.category for f in frames
                                               if f.category in LABELED_CATEGORIES}
    result = {}
    for name in sorted(classes):
        per_split = {}
        for split in KNOWN_SPLITS:
            mine = [b for b in boxes if b.class_name == name and b.split == split]
            images = {b.frame_id for b in mine}
            chosen = [b for b in mine if selected.get(b.frame_id, True)]
            per_split[split] = {"images": len(images), "instances": len(mine),
                                "selected_images": len({b.frame_id for b in chosen}),
                                "selected_instances": len(chosen)}
        train = per_split.get(train_split, {"images": 0, "instances": 0})
        result[name] = {"per_split": per_split, "target_images": min_images,
                        "target_instances": min_instances,
                        "gap_images": max(0, min_images - train["images"]),
                        "gap_instances": max(0, min_instances - train["instances"])}
    return result


def background_share(frames: list[FrameRecord], min_pct: float, max_pct: float) -> dict:
    """Share of background frames (label state empty or negative) per split.

    ``in_range`` compares ``pct`` with ``min_pct..max_pct`` (None for an empty split).
    """
    result = {}
    for split in KNOWN_SPLITS:
        mine = [f for f in frames if f.split == split]
        back = [f for f in mine if f.label_state in BACKGROUND_STATES]
        chosen = [f for f in mine if f.selected]
        chosen_back = [f for f in back if f.selected]
        pct = _pct(len(back), len(mine))
        result[split] = {"frames": len(mine), "background": len(back), "pct": pct,
                         "selected_frames": len(chosen),
                         "selected_background": len(chosen_back),
                         "selected_pct": _pct(len(chosen_back), len(chosen)),
                         "in_range": None if pct is None else min_pct <= pct <= max_pct}
    return result


def _is_tiny(b: BoxRecord, min_side_px: int, imgsz: int | None,
             max_relative_area: float | None) -> bool:
    scale = imgsz / max(b.img_width, b.img_height) if imgsz else 1.0
    if min(b.width, b.height) * scale < min_side_px:
        return True
    return max_relative_area is not None and _relative_area(b) < max_relative_area


def _relative_area(b: BoxRecord) -> float:
    return (b.width * b.height) / (b.img_width * b.img_height)


def _heatmap(boxes: list[BoxRecord], grid: int) -> list[list[int]]:
    """Box-center counts on a ``grid`` x ``grid`` grid (rows top to bottom)."""
    cells = [[0] * grid for _ in range(grid)]
    for b in boxes:
        col = min(grid - 1, max(0, int((b.x + b.width / 2) / b.img_width * grid)))
        row = min(grid - 1, max(0, int((b.y + b.height / 2) / b.img_height * grid)))
        cells[row][col] += 1
    return cells


def box_geometry(boxes: list[BoxRecord], min_side_px: int, imgsz: int | None, grid: int = 10,
                 max_relative_area: float | None = None) -> dict:
    """Relative area distribution and histogram, tiny boxes and center heatmaps.

    A box is tiny when its shortest side, after letterboxing the frame to
    ``imgsz`` (None = frame pixels), is under ``min_side_px``, or its relative
    area is under ``max_relative_area`` when set.
    """

    def summary(mine: list[BoxRecord]) -> dict:
        tiny = sum(_is_tiny(b, min_side_px, imgsz, max_relative_area) for b in mine)
        return {"count": len(mine), "tiny": tiny, "tiny_pct": _pct(tiny, len(mine)),
                "relative_area": distribution(_relative_area(b) for b in mine),
                "heatmap": _heatmap(mine, grid)}

    areas = np.asarray([_relative_area(b) for b in boxes], dtype=float)
    counts, _ = np.histogram(np.clip(areas, 0.0, 1.0), bins=AREA_BIN_EDGES)
    overall = summary(boxes)
    return {
        "count": overall["count"],
        "tiny_rule": {"min_side_px": min_side_px, "imgsz": imgsz,
                      "max_relative_area": max_relative_area},
        "tiny": {"count": overall["tiny"], "pct": overall["tiny_pct"]},
        "relative_area": overall["relative_area"],
        "histogram": [{"lo": lo, "hi": hi, "count": int(n)}
                      for lo, hi, n in zip(AREA_BIN_EDGES, AREA_BIN_EDGES[1:], counts)],
        "heatmap": overall["heatmap"],
        "per_split": {s: summary([b for b in boxes if b.split == s]) for s in KNOWN_SPLITS},
    }


def lighting(frames: list[FrameRecord]) -> dict:
    """Luma (0..255) spread: between frames, per split and camera, and between videos.

    ``between_videos`` is the distribution of per-video mean luma (overall as
    ``all`` and per split); ``within_video_std_mean`` is the mean of the
    per-video std over videos with at least 2 frames. Frames without luma are skipped.
    """
    lit = [f for f in frames if f.luma_mean is not None]
    per_video: dict[str, list[float]] = defaultdict(list)
    video_split: dict[str, str] = {}
    for f in lit:
        per_video[f.video_id].append(f.luma_mean)
        video_split[f.video_id] = f.split
    means = {v: float(np.mean(vals)) for v, vals in per_video.items()}
    spreads = [float(np.std(vals)) for vals in per_video.values() if len(vals) > 1]
    between = {"all": distribution(means.values())}
    for split in KNOWN_SPLITS:
        between[split] = distribution(m for v, m in means.items() if video_split[v] == split)
    return {
        "overall": distribution(f.luma_mean for f in lit),
        "per_split": {s: distribution(f.luma_mean for f in lit if f.split == s)
                      for s in KNOWN_SPLITS},
        "per_camera": group_distribution((f.camera_id or BLANK, f.luma_mean) for f in lit),
        "between_videos": between,
        "within_video_std_mean": round(float(np.mean(spreads)), 4) if spreads else None,
    }


def unknown_box_frames(frames: list[FrameRecord], boxes: list[BoxRecord]) -> list[str]:
    """Frame ids of boxes whose frame is not a kept, labelled frame (file order)."""
    known = {f.frame_id for f in frames}
    return [b.frame_id for b in boxes if b.frame_id not in known]


def out_of_bounds_boxes(boxes: list[BoxRecord], tolerance: float = 0.01) -> list[str]:
    """Frame ids of boxes with a non-positive size or outside their frame."""
    bad = []
    for b in boxes:
        if (b.width <= 0 or b.height <= 0 or b.x < -tolerance or b.y < -tolerance
                or b.x + b.width > b.img_width + tolerance
                or b.y + b.height > b.img_height + tolerance):
            bad.append(b.frame_id)
    return bad


def box_count_mismatches(frames: list[FrameRecord], boxes: list[BoxRecord]) -> list[str]:
    """Frame ids whose ``box_count`` differs from the boxes listed for them."""
    counts = Counter(b.frame_id for b in boxes)
    return [f.frame_id for f in frames if f.box_count != counts[f.frame_id]]


def frames_in_state(frames: list[FrameRecord], state: str) -> list[str]:
    """Frame ids with the given label state."""
    return [f.frame_id for f in frames if f.label_state == state]


def box_iou(a: BoxRecord, b: BoxRecord) -> float:
    """Intersection over union of two pixel boxes (0.0 when the union is empty)."""
    inter_w = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    inter_h = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    inter = max(0.0, inter_w) * max(0.0, inter_h)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def onp_weapon_overlap(frames: list[FrameRecord], boxes: list[BoxRecord],
                       iou_threshold: float) -> dict:
    """Pairs of an ``objeto_no_peligroso`` box and a weapon box of the same frame.

    A pair counts when its IoU is >= ``iou_threshold`` (the same object labelled
    as weapon and as non-dangerous). Only boxes of ``frames`` are considered;
    ``applicable`` is False when none of them is an ONP box. Examples (file
    order, up to ``MAX_EXAMPLES``) give the frame, ONP object, weapon class and IoU.
    """
    split_of = {f.frame_id: f.split for f in frames}
    by_frame: dict[str, list[BoxRecord]] = defaultdict(list)
    for b in boxes:
        if b.frame_id in split_of:
            by_frame[b.frame_id].append(b)
    considered = [b for mine in by_frame.values() for b in mine]
    onp = [b for b in considered if b.class_name == OBJETO_NO_PELIGROSO]
    pairs = []
    for o in onp:
        for w in by_frame[o.frame_id]:
            if w.class_name in WEAPON_CLASSES:
                iou = box_iou(o, w)
                if iou >= iou_threshold:
                    pairs.append({"frame_id": o.frame_id, "split": split_of[o.frame_id],
                                  "onp_object": o.original_class or BLANK,
                                  "weapon_class": w.class_name, "iou": round(iou, 4)})
    per_split = Counter(p["split"] for p in pairs)
    return {"iou_threshold": iou_threshold, "applicable": bool(onp), "onp_boxes": len(onp),
            "weapon_boxes": sum(b.class_name in WEAPON_CLASSES for b in considered),
            "pairs": len(pairs), "frames": len({p["frame_id"] for p in pairs}),
            "per_split": {s: per_split[s] for s in KNOWN_SPLITS},
            "examples": pairs[:MAX_EXAMPLES]}


def integrity_summary(checks: dict[str, list[str]], discarded: dict[str, int]) -> dict:
    """Count each integrity check (every listed id is one error) and keep examples."""
    errors = {name: len(ids) for name, ids in checks.items()}
    return {"errors": errors, "total_errors": sum(errors.values()),
            "examples": {name: ids[:MAX_EXAMPLES] for name, ids in checks.items() if ids},
            "discarded_by_reason": dict(sorted(discarded.items()))}
