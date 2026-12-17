"""Use case: kept frames → ``objeto_no_peligroso`` proposals for human review, plus summary and meta.

Only frames with status ``kept`` in frames_index.csv take part, in index order;
with a redundancy index only rows with ``selected == true``. Every configured
detector runs on every frame; each detection is remapped to its object
(``common/onp_objects.py``; YOLOE objects routed to SAM 3 by the config belong
to ``sam3`` only), filtered by confidence and clipped to the frame
(``domain/proposals.py``). A frame a detector cannot read is ``unreadable``:
it gets no proposals and is reported, and the run goes on.

With native ONP boxes (the dataset's own hand-labelled objects, profile
``onp_native_labels``) each one is also a proposal, detector ``native``, confidence 1.0,
never filtered by confidence.

The outputs are proposals, not labels: no later stage reads them until they
are reviewed by hand.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ...common.categories import OBJETO_NO_PELIGROSO
from ...common.onp_objects import ONP_OBJECTS
from ...s05_import_labels.application.native_onp import NativeOnp
from ..domain.config import PreannotateConfig
from ..domain.proposals import (NATIVE, NATIVE_DUPLICATE_IOU, drop_native_duplicates,
                                native_proposal, to_proposal)
from ..ports import Detector

INDEX_COLUMNS = ["frame_id", "video_id", "split", "rel_path", "width", "height", "status"]
REDUNDANCY_COLUMNS = ["frame_id", "selected"]
PROPOSAL_COLUMNS = ["proposal_id", "frame_id", "video_id", "split", "class_name", "object",
                    "detector", "query", "confidence", "x_min", "y_min", "width", "height",
                    "img_width", "img_height"]
FRAME_COLUMNS = ["frame_id", "video_id", "split", "rel_path", "width", "height",
                 "proposal_count", "status"]
KEPT = "kept"  # frames_index status written by s01_extract
OK, UNREADABLE = "ok", "unreadable"
MAX_LISTED_IDS = 10

ProgressHook = Callable[[int, int, str], None]


@dataclass
class PreannotateResult:
    """Frame rows (FRAME_COLUMNS), proposal rows (PROPOSAL_COLUMNS), failures and counters."""

    frames: list[dict] = field(default_factory=list)
    proposals: list[dict] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    dropped_low_confidence: int = 0
    dropped_small: int = 0
    not_selected: int = 0
    detector_info: list[dict] = field(default_factory=list)
    native: NativeOnp | None = None
    """The native ONP boxes the run proposed (None: not requested)."""
    dropped_native_duplicate: int = 0
    """Detector proposals dropped as repeats of a native box (same object, IoU >= 0.5)."""


def preannotate(index_rows: list[dict], frames_dir: Path, detectors: list[Detector],
                config: PreannotateConfig, redundancy_rows: list[dict] | None = None,
                limit: int | None = None, on_frame: ProgressHook | None = None,
                native: NativeOnp | None = None) -> PreannotateResult:
    """Run every detector on the selected frames and collect the proposals.

    Args:
        index_rows: frames_index.csv rows (INDEX_COLUMNS required).
        frames_dir: Root that ``rel_path`` is relative to.
        detectors: Detectors in run order; inject fakes in tests.
        config: Minimum confidence and the objects of every detector (the
            other settings belong to the detectors).
        redundancy_rows: redundancy_index.csv rows (REDUNDANCY_COLUMNS), or None
            to use every kept frame.
        limit: Process only the first ``limit`` selected frames (None = all).
        on_frame: Optional ``(number, total, frame_id)`` progress hook.
        native: Native ONP boxes of the dataset labels (``native_onp_boxes``); each
            becomes a proposal with detector ``native`` after the detector ones,
            never filtered by confidence; a detector proposal of the same object
            over a native box (IoU >= 0.5) is dropped as a duplicate. None: not requested.

    Raises:
        ValueError: A kept frame is missing from the redundancy rows, ``limit``
            is below 1, or a ``width`` / ``height`` is not an integer.
        PreannotateError: A detector returned a non-finite value or a query
            outside its objects.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    result = PreannotateResult(detector_info=[{"detector": d.name, **d.info} for d in detectors],
                               native=native)
    frames = _selected_frames(index_rows, redundancy_rows, result)
    if limit is not None:
        frames = frames[:limit]
    sizes = _frame_sizes(frames)
    objects = {d.name: config.objects(d.name) for d in detectors}
    for number, row in enumerate(frames, start=1):
        width, height = sizes[row["frame_id"]]
        proposals, status = [], OK
        try:
            for detector in detectors:
                for detection in detector.detect(frames_dir / row["rel_path"]):
                    proposal = to_proposal(detector.name, detection, width, height,
                                           config.confidence, objects[detector.name])
                    if proposal is not None:
                        proposals.append(proposal)
                    elif detection.confidence < config.confidence:
                        result.dropped_low_confidence += 1
                    else:
                        result.dropped_small += 1
            if native is not None:
                own = [native_proposal(box) for box in native.boxes.get(row["frame_id"], ())]
                proposals, duplicates = drop_native_duplicates(proposals, own)
                result.dropped_native_duplicate += duplicates
                proposals.extend(own)
        except OSError as exc:
            proposals, status = [], UNREADABLE
            result.failures.append(f"{row['frame_id']} ({row['rel_path']}): {exc}")
        for proposal in proposals:
            result.proposals.append({
                "proposal_id": f"p{len(result.proposals) + 1:06d}",
                "frame_id": row["frame_id"], "video_id": row["video_id"],
                "split": row["split"], "class_name": proposal.class_name,
                "object": proposal.object_key, "detector": proposal.detector,
                "query": proposal.query, "confidence": f"{proposal.confidence:.4f}",
                "x_min": f"{proposal.x:.2f}", "y_min": f"{proposal.y:.2f}",
                "width": f"{proposal.width:.2f}", "height": f"{proposal.height:.2f}",
                "img_width": str(width), "img_height": str(height)})
        result.frames.append({
            "frame_id": row["frame_id"], "video_id": row["video_id"], "split": row["split"],
            "rel_path": row["rel_path"], "width": str(width), "height": str(height),
            "proposal_count": str(len(proposals)), "status": status})
        if on_frame:
            on_frame(number, len(frames), row["frame_id"])
    return result


def selected_frames(index_rows: list[dict], redundancy_rows: list[dict] | None = None,
                    limit: int | None = None) -> list[dict]:
    """Return the frames ``preannotate`` would process (same selection and ``limit``).

    Raises:
        ValueError: Same input errors as ``preannotate``.
    """
    frames = _selected_frames(index_rows, redundancy_rows, PreannotateResult())
    return frames if limit is None else frames[:limit]


def check_inputs(index_rows: list[dict], redundancy_rows: list[dict] | None = None,
                 limit: int | None = None) -> int:
    """Run the cheap input checks of ``preannotate`` and return the frames to process.

    Call it before loading any model, so bad inputs fail fast.

    Raises:
        ValueError: Same input errors as ``preannotate``.
    """
    frames = _selected_frames(index_rows, redundancy_rows, PreannotateResult())
    if limit is not None:
        frames = frames[:limit]
    _frame_sizes(frames)
    return len(frames)


def _frame_sizes(frames: list[dict]) -> dict[str, tuple[int, int]]:
    """Return ``{frame_id: (width, height)}``.

    Raises:
        ValueError: A ``width`` / ``height`` is not a positive integer.
    """
    sizes = {}
    for row in frames:
        try:
            width, height = int(row["width"]), int(row["height"])
        except ValueError:
            width = height = 0
        if width <= 0 or height <= 0:
            raise ValueError(f"frame {row['frame_id']} has an invalid size "
                             f"{row['width']!r} x {row['height']!r} in the frames index")
        sizes[row["frame_id"]] = (width, height)
    return sizes


def _selected_frames(index_rows: list[dict], redundancy_rows: list[dict] | None,
                     result: PreannotateResult) -> list[dict]:
    """Return the kept (and, with redundancy rows, selected) frames in index order.

    Raises:
        ValueError: A kept frame has no redundancy row.
    """
    kept = [row for row in index_rows if row["status"] == KEPT]
    if redundancy_rows is None:
        return kept
    selected = {row["frame_id"]: row["selected"] == "true" for row in redundancy_rows}
    missing = [row["frame_id"] for row in kept if row["frame_id"] not in selected]
    if missing:
        listed = ", ".join(missing[:MAX_LISTED_IDS])
        more = f" and {len(missing) - MAX_LISTED_IDS} more" if len(missing) > MAX_LISTED_IDS else ""
        raise ValueError(f"{len(missing)} kept frames are not in the redundancy index: "
                         f"{listed}{more}; re-run s02_redundancy")
    result.not_selected = sum(1 for row in kept if not selected[row["frame_id"]])
    return [row for row in kept if selected[row["frame_id"]]]


def coco_document(result: PreannotateResult) -> dict:
    """Return the proposals as a COCO detection document (one category per object).

    Category ids follow the object list order (``celular`` = 1); image ids
    follow the frame order and every processed frame is listed, unreadable ones
    included. Each annotation keeps its ``score`` and ``detector``.
    """
    categories = [{"id": i, "name": obj.key, "supercategory": OBJETO_NO_PELIGROSO}
                  for i, obj in enumerate(ONP_OBJECTS, start=1)]
    category_ids = {obj.key: i for i, obj in enumerate(ONP_OBJECTS, start=1)}
    images, image_ids = [], {}
    for image_id, row in enumerate(result.frames, start=1):
        image_ids[row["frame_id"]] = image_id
        images.append({"id": image_id, "file_name": row["rel_path"], "width": int(row["width"]),
                       "height": int(row["height"]), "frame_id": row["frame_id"]})
    annotations = []
    for ann_id, row in enumerate(result.proposals, start=1):
        bbox = [round(float(row[key]), 2) for key in ("x_min", "y_min", "width", "height")]
        annotations.append({"id": ann_id, "image_id": image_ids[row["frame_id"]],
                            "category_id": category_ids[row["object"]], "bbox": bbox,
                            "area": round(bbox[2] * bbox[3], 2), "iscrowd": 0,
                            "score": float(row["confidence"]), "detector": row["detector"]})
    return {"info": {"description": f"{OBJETO_NO_PELIGROSO} pre-annotation proposals "
                                    "(not reviewed)"},
            "images": images, "annotations": annotations, "categories": categories}


def summary_lines(result: PreannotateResult, config: PreannotateConfig) -> list[str]:
    """Return the run summary: frames, proposals per object / detector / split, drops."""
    counts = _counts(result)
    videos = {row["video_id"] for row in result.frames}
    lines = [
        f"pre-annotate: {counts['frames']} frames in {len(videos)} videos, "
        f"detectors {', '.join(counts['proposals_by_detector']) or 'none'}",
        f"proposals: {counts['proposals']} ({_fmt(counts['proposals_by_object'])})",
        f"proposals by detector: {_fmt(counts['proposals_by_detector'])}",
    ]
    by_split = Counter(row["split"] for row in result.proposals)
    for split, frames in counts["frames_by_split"].items():
        lines.append(f"split {split}: {frames} frames, {by_split[split]} proposals")
    lines.append(f"dropped: {result.dropped_low_confidence} below confidence "
                 f"{config.confidence}, {result.dropped_small} under 1 px² after clipping")
    if result.native is not None:
        lines.append(f"dropped as native duplicates (same object, IoU >= {NATIVE_DUPLICATE_IOU}): "
                     f"{result.dropped_native_duplicate}")
    lines.append(f"not selected (redundancy): {result.not_selected}")
    lines.append(f"unreadable frames: {counts['unreadable']}")
    return lines


def build_meta(result: PreannotateResult, config: PreannotateConfig, version: str,
               created_at: str, inputs: dict, native_labels: dict | None = None) -> dict:
    """Return the ``meta.json`` content of one output version (traceability, S10).

    With native proposals ``meta["native"]`` records their source (``native_labels``:
    the profile's raw class → object map); ``detectors`` lists only real detectors.
    """
    meta = {"version": version, "created_at": created_at, "inputs": inputs,
            "config": config.to_dict(), "detectors": result.detector_info,
            "counts": _counts(result)}
    if result.native is not None:
        meta["native"] = {"detector": NATIVE, "confidence": 1.0, "labels": native_labels or {},
                          "missing_label_files": result.native.missing_files,
                          "dropped_small": result.native.dropped}
    return meta


def _counts(result: PreannotateResult) -> dict:
    """Return the frame / proposal counters shared by the summary and ``meta.json``."""
    by_object = Counter(row["object"] for row in result.proposals)
    by_detector = Counter(row["detector"] for row in result.proposals)
    counts = {
        "frames": len(result.frames),
        "unreadable": sum(1 for row in result.frames if row["status"] == UNREADABLE),
        "proposals": len(result.proposals),
        "proposals_by_object": {obj.key: by_object[obj.key] for obj in ONP_OBJECTS
                                if by_object[obj.key]},
        "proposals_by_detector": {name: by_detector[name] for name in
                                  [info["detector"] for info in result.detector_info]
                                  + ([NATIVE] if result.native is not None else [])},
        "frames_by_split": dict(Counter(row["split"] for row in result.frames)),
        "dropped_low_confidence": result.dropped_low_confidence,
        "dropped_small": result.dropped_small,
        "not_selected": result.not_selected,
    }
    if result.native is not None:
        counts["dropped_native_duplicate"] = result.dropped_native_duplicate
    return counts


def _fmt(counts: dict) -> str:
    """Format ``{name: count}`` as ``name N, ...`` (``none`` when empty)."""
    return ", ".join(f"{name} {count}" for name, count in counts.items()) or "none"
