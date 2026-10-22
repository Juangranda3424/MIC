"""Use case: existing label files → per-frame label states and box rows, plus summary and meta.

Only frames with status ``kept`` in frames_index.csv take part. The label file
of a video is ``<input root>/<manifest rel_path parent>/<labels.file_name>``
(``location: beside_video``) and is read once per video. Label states:

- ``positive``: labelled video, the frame has at least one box.
- ``empty``: labelled video, the frame has zero boxes (weapon not visible yet;
  kept as background).
- ``negative``: no label file and the video category is ``sin_objeto``.
- ``unlabeled``: no label file and another category (label it by hand at stage 5).
- ``missing_in_labels``: labelled video, but the frame's image id is not in the
  file (an error).

A box whose class does not map to a category that takes boxes
(``arma_de_fuego``, ``cuchillo``, ``objeto_no_peligroso``) is an error and is
not written.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ...common.categories import LABELED_CATEGORIES, SIN_OBJETO
from ...common.profile import DatasetProfile
from ..domain.errors import ImportLabelsError
from ..domain.geometry import DECLARED_IMAGE_SIZE, place_box
from ..domain.labels import LabelDocument, resolve_class
from ..ports import LabelReader

INDEX_COLUMNS = ["frame_id", "video_id", "split", "category", "source_frame", "width",
                 "height", "status"]
MANIFEST_COLUMNS = ["video_id", "rel_path"]
FRAME_COLUMNS = ["frame_id", "video_id", "split", "category", "label_state", "box_count",
                 "source"]
BOX_COLUMNS = ["box_id", "frame_id", "video_id", "split", "class_name", "x_min", "y_min",
               "width", "height", "img_width", "img_height", "source_annotation_id", "clipped"]
KEPT = "kept"  # frames_index status written by s01_extract
POSITIVE, EMPTY, NEGATIVE, UNLABELED, MISSING = (
    "positive", "empty", "negative", "unlabeled", "missing_in_labels")
LABEL_STATES = (POSITIVE, EMPTY, NEGATIVE, UNLABELED, MISSING)


@dataclass
class ImportResult:
    """Frame rows (FRAME_COLUMNS), box rows (BOX_COLUMNS), errors and counters."""

    frames: list[dict] = field(default_factory=list)
    boxes: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    label_files: int = 0
    clipped: int = 0
    dropped: int = 0
    scaled_frames: int = 0
    coordinate_space: str = DECLARED_IMAGE_SIZE


def import_labels(index_rows: list[dict], manifest_rows: list[dict], input_root: Path,
                  profile: DatasetProfile, reader: LabelReader) -> ImportResult:
    """Build the label table of every kept frame.

    Args:
        index_rows: frames_index.csv rows (INDEX_COLUMNS required).
        manifest_rows: manifest.csv rows (MANIFEST_COLUMNS required); ``rel_path``
            is relative to ``input_root``.
        input_root: Raw dataset root (read only).
        profile: Dataset profile; its ``labels`` block and category map are used.
        reader: Reads one label file; inject a fake in tests.

    Raises:
        ImportLabelsError: The profile has no labels, or a kept frame's video is
            not in the manifest.
        ValueError: A label file is invalid or a number in the index is not numeric.
        OSError: A label file cannot be read.
    """
    spec = profile.labels
    if spec is None:
        raise ImportLabelsError(f"profile {profile.name!r} has no labels block "
                                "(nothing to import)")
    videos = {row["video_id"]: row["rel_path"] for row in manifest_rows}
    result = ImportResult(coordinate_space=spec.coordinate_space)
    source = f"{spec.format}:{spec.file_name}"
    documents: dict[str, LabelDocument | None] = {}
    for row in index_rows:
        if row["status"] != KEPT:
            continue
        video_id = row["video_id"]
        if video_id not in documents:
            if video_id not in videos:
                raise ImportLabelsError(f"video {video_id!r} of frame {row['frame_id']!r} "
                                        "is not in the manifest")
            folder = PurePosixPath(videos[video_id]).parent
            documents[video_id] = reader(input_root / folder / spec.file_name)
            result.label_files += documents[video_id] is not None
        _frame(row, documents[video_id], source, profile, result)
    return result


def _frame(row: dict, document: LabelDocument | None, source: str, profile: DatasetProfile,
           result: ImportResult) -> None:
    """Append the frame row (and its box rows) of one kept frame to ``result``."""
    spec = profile.labels
    out = {key: row[key] for key in ("frame_id", "video_id", "split", "category")}
    if document is None:
        state = NEGATIVE if row["category"] == SIN_OBJETO else UNLABELED
        result.frames.append({**out, "label_state": state, "box_count": "0", "source": ""})
        return
    image_id = int(row["source_frame"]) + spec.frame_id_offset
    image = document.images.get(image_id)
    if image is None:
        result.errors.append(f"{MISSING}: {row['frame_id']} (image_id {image_id} not in "
                             f"{spec.file_name} of {row['video_id']})")
        result.frames.append({**out, "label_state": MISSING, "box_count": "0", "source": source})
        return
    frame = (int(row["width"]), int(row["height"]))
    if spec.coordinate_space == DECLARED_IMAGE_SIZE and (image.width, image.height) != frame:
        result.scaled_frames += 1
    count = 0
    for box in image.boxes:
        unified = resolve_class(box.class_name, profile.category_map,
                                profile.category_case_sensitive)
        if unified not in LABELED_CATEGORIES:
            result.errors.append(f"class: {row['frame_id']} annotation {box.annotation_id} "
                                 f"class {box.class_name!r} maps to {unified or 'nothing'!r}, "
                                 "not to a category that takes boxes")
            continue
        placed = place_box(box, (image.width, image.height), frame, spec.coordinate_space)
        if placed is None:
            result.dropped += 1
            continue
        result.clipped += placed.clipped
        result.boxes.append({
            "box_id": f"{row['frame_id']}_b{count:02d}", "frame_id": row["frame_id"],
            "video_id": row["video_id"], "split": row["split"], "class_name": unified,
            "x_min": f"{placed.x_min:.2f}", "y_min": f"{placed.y_min:.2f}",
            "width": f"{placed.width:.2f}", "height": f"{placed.height:.2f}",
            "img_width": str(frame[0]), "img_height": str(frame[1]),
            "source_annotation_id": box.annotation_id,
            "clipped": "true" if placed.clipped else "false",
        })
        count += 1
    state = POSITIVE if count else EMPTY
    result.frames.append({**out, "label_state": state, "box_count": str(count), "source": source})


def _per_split(result: ImportResult) -> dict[str, dict]:
    """Return ``{split: {"frames": n, "label_states": {...}, "boxes": n, "classes": {...}}}``."""
    splits: dict[str, dict] = defaultdict(lambda: {"frames": 0, "label_states": Counter(),
                                                   "boxes": 0, "classes": Counter()})
    for row in result.frames:
        splits[row["split"]]["frames"] += 1
        splits[row["split"]]["label_states"][row["label_state"]] += 1
    for row in result.boxes:
        splits[row["split"]]["boxes"] += 1
        splits[row["split"]]["classes"][row["class_name"]] += 1
    return {split: {**data, "label_states": dict(data["label_states"]),
                    "classes": dict(data["classes"])} for split, data in sorted(splits.items())}


def _states(rows: list[dict]) -> Counter:
    return Counter(row["label_state"] for row in rows)


def _fmt(counts: Counter | dict, order: tuple = ()) -> str:
    keys = [k for k in order if counts.get(k)] + sorted(k for k in counts if k not in order)
    return ", ".join(f"{k} {counts[k]}" for k in keys) or "none"


def summary_lines(result: ImportResult) -> list[str]:
    """Return the run summary: label states, classes, per split, clipping and errors."""
    videos = {row["video_id"] for row in result.frames}
    lines = [
        f"import labels: {len(result.frames)} kept frames in {len(videos)} videos, "
        f"{result.label_files} label files read",
        f"label states: {_fmt(_states(result.frames), LABEL_STATES)}",
        f"boxes: {len(result.boxes)} ({_fmt(Counter(b['class_name'] for b in result.boxes))})",
    ]
    for split, data in _per_split(result).items():
        lines.append(f"split {split}: {data['frames']} frames ("
                     f"{_fmt(data['label_states'], LABEL_STATES)}), {data['boxes']} boxes")
    lines.append(f"coordinate space: {result.coordinate_space}, frames scaled "
                 f"{result.scaled_frames}; boxes clipped {result.clipped}, "
                 f"dropped {result.dropped} (area < 1 px after clipping)")
    lines.append(f"errors: {len(result.errors)}")
    return lines


def build_meta(result: ImportResult, profile: DatasetProfile, version: str,
               created_at: str) -> dict:
    """Return the ``meta.json`` content of one output version."""
    spec = profile.labels
    return {
        "version": version,
        "profile": profile.name,
        "created_at": created_at,
        "labels": {"format": spec.format, "file_name": spec.file_name,
                   "frame_id_offset": spec.frame_id_offset,
                   "coordinate_space": spec.coordinate_space},
        "inputs": {"kept_frames": len(result.frames),
                   "videos": len({row["video_id"] for row in result.frames}),
                   "label_files": result.label_files},
        "label_states": {state: _states(result.frames)[state] for state in LABEL_STATES},
        "classes": dict(sorted(Counter(b["class_name"] for b in result.boxes).items())),
        "boxes": {"total": len(result.boxes), "clipped": result.clipped,
                  "dropped": result.dropped, "scaled_frames": result.scaled_frames},
        "per_split": _per_split(result),
        "errors": len(result.errors),
    }
