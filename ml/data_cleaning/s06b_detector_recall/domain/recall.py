"""Recall of a pre-annotation detector per object on a manually reviewed sample (S4, D4).

The sample of an object is its first ``sample_size`` frames in review order
(``review_status.csv``) that are reviewed, hold at least one reviewed box of
that object and were processed by the pre-annotation run (``status == ok`` in
the s05a ``frames.csv``). Its instances are the reviewed boxes of the object
in those frames. An instance is detected when a proposal of the same frame,
same object and the measured detector overlaps it with IoU >= ``iou``; the
matching is one-to-one and greedy, highest IoU first.

Decision: ``insufficient_sample`` when fewer than ``sample_size`` frames are
available (the counts are still reported), else ``sam3_fallback`` when recall
is below ``threshold`` and ``ok`` when it reaches it.

Boxes are ``(x_min, y_min, width, height)`` in pixels. A proposal or reviewed
box whose image size differs from the s05a frame size is an error: boxes are
never rescaled silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...common.onp_objects import DETECTORS, ONP_OBJECTS, objects_for_detector
from .errors import RecallError

OK, SAM3_FALLBACK, INSUFFICIENT = "ok", "sam3_fallback", "insufficient_sample"
DECISIONS = (OK, SAM3_FALLBACK, INSUFFICIENT)
FRAME_OK = "ok"  # s05a frames.csv status of a processed frame

RECALL_COLUMNS = ["object", "query", "detector", "sample_frames", "instances", "detected",
                  "recall", "threshold", "decision"]

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class RecallParams:
    """Measured detector, sample size, recall threshold and matching IoU (defaults: D4)."""

    detector: str = "yoloe"
    sample_size: int = 50
    threshold: float = 0.5
    iou: float = 0.5


@dataclass(frozen=True)
class RecallInputs:
    """s05a ``proposals.csv`` / ``frames.csv`` rows and s05r ``reviewed_boxes.csv`` /
    ``review_status.csv`` rows."""

    proposal_rows: list[dict]
    frame_rows: list[dict]
    box_rows: list[dict]
    status_rows: list[dict]


@dataclass
class RecallResult:
    """Recall rows (RECALL_COLUMNS), sample frame ids per object, fallback objects, counts."""

    rows: list[dict] = field(default_factory=list)
    samples: dict[str, list[str]] = field(default_factory=dict)
    sam3_objects: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two ``(x, y, w, h)`` boxes; 0 when they only touch."""
    inter_w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    inter_h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def count_matches(instances: list[Box], proposals: list[Box], min_iou: float) -> int:
    """Return the instances matched one-to-one by a proposal with IoU >= ``min_iou``.

    Greedy: candidate pairs are taken by decreasing IoU (ties in instance, then
    proposal order); a pair is kept when neither side is matched yet.
    """
    pairs = sorted(((iou(box, prop), i, j) for i, box in enumerate(instances)
                    for j, prop in enumerate(proposals)), key=lambda p: (-p[0], p[1], p[2]))
    used_instances, used_proposals = set(), set()
    for value, i, j in pairs:
        if value < min_iou:
            break
        if i not in used_instances and j not in used_proposals:
            used_instances.add(i)
            used_proposals.add(j)
    return len(used_instances)


def validate_params(params: RecallParams) -> RecallParams:
    """Return ``params`` when valid.

    Raises:
        RecallError: Unknown detector, sample size < 1, threshold or IoU outside (0, 1].
    """
    if params.detector not in DETECTORS:
        raise RecallError(f"unknown detector {params.detector!r} "
                          f"(expected one of {', '.join(DETECTORS)})")
    size = params.sample_size
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise RecallError(f"sample size must be an integer >= 1, got {size!r}")
    if not 0 < params.threshold <= 1:
        raise RecallError(f"threshold must be > 0 and <= 1, got {params.threshold!r}")
    if not 0 < params.iou <= 1:
        raise RecallError(f"iou must be > 0 and <= 1, got {params.iou!r}")
    return params


def measure_recall(inputs: RecallInputs, params: RecallParams) -> RecallResult:
    """Measure the recall of ``params.detector`` per catalog object and decide the fallback.

    Raises:
        RecallError: Invalid parameter, unknown object key, malformed number or
            ``reviewed`` value, or an image size that differs from the s05a frame size.
    """
    validate_params(params)
    keys = {obj.key for obj in ONP_OBJECTS}
    sizes = _frame_sizes(inputs.frame_rows)
    reviewed_boxes = _reviewed_boxes(inputs.box_rows, keys, sizes)
    proposals = _proposals(inputs.proposal_rows, keys, sizes, params.detector)
    reviewed_frames = _reviewed_frames(inputs.status_rows)

    result = RecallResult()
    for obj in objects_for_detector(params.detector):
        sample = [fid for fid in reviewed_frames
                  if fid in sizes and reviewed_boxes.get((fid, obj.key))][:params.sample_size]
        instances = detected = 0
        for fid in sample:
            found = reviewed_boxes[(fid, obj.key)]
            instances += len(found)
            detected += count_matches(found, proposals.get((fid, obj.key), []), params.iou)
        if len(sample) < params.sample_size:
            decision = INSUFFICIENT
        else:
            decision = OK if detected / instances >= params.threshold else SAM3_FALLBACK
        result.samples[obj.key] = sample
        result.rows.append({"object": obj.key, "query": obj.query, "detector": params.detector,
                            "sample_frames": len(sample), "instances": instances,
                            "detected": detected,
                            "recall": f"{detected / instances:.4f}" if instances else "",
                            "threshold": params.threshold, "decision": decision})
        if decision == SAM3_FALLBACK:
            result.sam3_objects.append(obj.key)
    result.counts = {
        "objects": len(result.rows),
        "reviewed_frames": len(reviewed_frames),
        "processed_frames": len(sizes),
        "by_decision": {d: sum(r["decision"] == d for r in result.rows) for d in DECISIONS},
    }
    return result


def _frame_sizes(frame_rows: list[dict]) -> dict[str, tuple[int, int]]:
    """``{frame_id: (width, height)}`` of the frames the pre-annotation run read."""
    sizes = {}
    for row in frame_rows:
        if row["status"] == FRAME_OK:
            where = f"frames.csv frame {row['frame_id']}"
            sizes[row["frame_id"]] = (_int(row, "width", where), _int(row, "height", where))
    return sizes


def _reviewed_frames(status_rows: list[dict]) -> list[str]:
    frames = []
    for row in status_rows:
        value = row["reviewed"]
        if value not in ("true", "false"):
            raise RecallError(f"review_status.csv frame {row['frame_id']}: "
                              f"reviewed {value!r} is not true or false")
        if value == "true":
            frames.append(row["frame_id"])
    return frames


def _reviewed_boxes(box_rows: list[dict], keys: set[str],
                    sizes: dict[str, tuple[int, int]]) -> dict[tuple[str, str], list[Box]]:
    boxes: dict[tuple[str, str], list[Box]] = {}
    for row in box_rows:
        where = f"reviewed_boxes.csv frame {row['frame_id']}"
        _check_object(row, keys, where)
        _check_size(row, sizes, "reviewed box")
        boxes.setdefault((row["frame_id"], row["object"]), []).append(_box(row, where))
    return boxes


def _proposals(proposal_rows: list[dict], keys: set[str], sizes: dict[str, tuple[int, int]],
               detector: str) -> dict[tuple[str, str], list[Box]]:
    proposals: dict[tuple[str, str], list[Box]] = {}
    for row in proposal_rows:
        where = f"proposals.csv proposal {row['proposal_id']}"
        _check_object(row, keys, where)
        _check_size(row, sizes, "proposal")
        box = _box(row, where)
        if row["detector"] == detector:
            proposals.setdefault((row["frame_id"], row["object"]), []).append(box)
    return proposals


def _check_object(row: dict, keys: set[str], where: str) -> None:
    if row["object"] not in keys:
        raise RecallError(f"{where}: object {row['object']!r} is not an object of the list "
                          "(common/onp_objects.py)")


def _check_size(row: dict, sizes: dict[str, tuple[int, int]], what: str) -> None:
    """Compare the row image size with the s05a frame size (frames it did not read are skipped)."""
    expected = sizes.get(row["frame_id"])
    if expected is None:
        return
    where = f"frame {row['frame_id']}"
    actual = (_int(row, "img_width", where), _int(row, "img_height", where))
    if actual != expected:
        raise RecallError(f"{where}: {what} size {actual[0]}x{actual[1]} differs from the "
                          f"pre-annotation frame size {expected[0]}x{expected[1]}")


def _box(row: dict, where: str) -> Box:
    return tuple(_float(row, col, where) for col in ("x_min", "y_min", "width", "height"))


def _float(row: dict, col: str, where: str) -> float:
    try:
        value = float(row[col])
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise RecallError(f"{where}: {col} {row[col]!r} is not a finite number")
    return value


def _int(row: dict, col: str, where: str) -> int:
    value = _float(row, col, where)
    if value != int(value) or value <= 0:
        raise RecallError(f"{where}: {col} {row[col]!r} is not a positive integer")
    return int(value)
