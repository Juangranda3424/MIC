"""Use case: existing label files → per-frame label states and box rows, plus summary and meta.

Only frames with status ``kept`` in frames_index.csv take part. Where labels
are read from depends on ``labels.location``:

- ``beside_video`` (COCO): the label file of a video is ``<input root>/<manifest
  rel_path parent>/<labels.file_name>``, read once per video; a frame's image id
  is ``source_frame + frame_id_offset``.
- ``beside_image`` (VOC, image-sequence input): the manifest ``rel_path`` is the
  segment's image folder and each kept frame reads its own
  ``<segment>_frame_<N>.xml`` there (found by segment and ``source_frame``
  through ``frames.file_regex``). A frame without its xml is
  ``missing_in_labels``.

The second label source is the reviewed non-dangerous object (ONP) review of
``s05r_review import`` (S6). A frame is background only when its ONP review is
confirmed (S7); without a review it stays ``unlabeled`` (D2: no weapon-only
mode).

Excluded data (profile ``excluded_labels``): every frame of a video whose
manifest ``source_category`` is excluded (its label file is not read), and
every frame with at least one native box of an excluded label, is ``excluded``:
no box is written for it (native or ONP) and later stages never use it, so it
is never background or negative.

Label states:

- ``excluded``: excluded data, with its ``exclusion_reason``; wins over every
  other state decided from a readable label (not an error).
- ``positive``: ONP-reviewed and at least one box (native or ONP).
- ``empty``: ONP-reviewed, zero boxes, video category other than ``sin_objeto``
  (weapon not visible yet; kept as background).
- ``negative``: ONP-reviewed, zero boxes, video category ``sin_objeto``.
- ``unlabeled``: no confirmed ONP review, or no native label file for a video
  whose category needs one (``arma_de_fuego``, ``cuchillo``). Native and
  reviewed ONP boxes are still written so no label work is lost.
- ``missing_in_labels``: labelled video, but the frame's image id is not in the
  file, or (``beside_image``) the frame has no xml (an error; wins over the review).

A native box whose class is in the profile's ``onp_native_labels`` (hand-labelled
non-dangerous objects) is skipped and counted, never imported: those boxes arrive only
through the reviewed ONP source (``s05a_preannotate`` preloads them in CVAT).

A box whose class does not map to a category that takes boxes
(``arma_de_fuego``, ``cuchillo``, ``objeto_no_peligroso``) is an error and is
not written. Every box row records ``box_source`` (``native`` or
``onp_review``) and ``original_class`` (the raw native class name, or the ONP
object key). ONP boxes are scaled from the CVAT image size to the frame. A
reviewed frame that is not kept, or whose video or split differs from the
index, is an error and the frame is not treated as reviewed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ...common.categories import LABELED_CATEGORIES, OBJETO_NO_PELIGROSO, SIN_OBJETO
from ...common.profile import DatasetProfile
from ..domain.errors import ImportLabelsError
from ..domain.geometry import DECLARED_IMAGE_SIZE, place_box
from ..domain.labels import LabelBox, LabelDocument, LabelImage, resolve_class
from ..domain.onp_review import OnpReview
from ..ports import LabelLocator, LabelReader

INDEX_COLUMNS = ["frame_id", "video_id", "split", "category", "source_frame", "width",
                 "height", "status"]
MANIFEST_COLUMNS = ["video_id", "rel_path", "source_category"]
FRAME_COLUMNS = ["frame_id", "video_id", "split", "category", "label_state", "box_count",
                 "source", "exclusion_reason"]
BOX_COLUMNS = ["box_id", "frame_id", "video_id", "split", "class_name", "x_min", "y_min",
               "width", "height", "img_width", "img_height", "source_annotation_id", "clipped",
               "box_source", "original_class"]
KEPT = "kept"  # frames_index status written by s01_extract
BESIDE_IMAGE = "beside_image"
POSITIVE, EMPTY, NEGATIVE, UNLABELED, MISSING, EXCLUDED = (
    "positive", "empty", "negative", "unlabeled", "missing_in_labels", "excluded")
LABEL_STATES = (POSITIVE, EMPTY, NEGATIVE, UNLABELED, MISSING, EXCLUDED)
NATIVE_SOURCE, ONP_SOURCE = "native", "onp_review"
BOX_SOURCES = (NATIVE_SOURCE, ONP_SOURCE)
NO_NATIVE_LABELS = frozenset({SIN_OBJETO, OBJETO_NO_PELIGROSO})
"""Video categories whose frames need no native label file (the ONP review decides)."""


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
    onp_source: str | None = None
    onp_reviewed: int = 0
    excluded_labels: Counter = field(default_factory=Counter)  # raw label -> excluded frames
    skipped_onp_native: Counter = field(default_factory=Counter)  # raw label -> skipped boxes


def import_labels(index_rows: list[dict], manifest_rows: list[dict], input_root: Path,
                  profile: DatasetProfile, reader: LabelReader,
                  locator: LabelLocator | None = None,
                  onp: OnpReview | None = None) -> ImportResult:
    """Build the label table of every kept frame.

    Args:
        index_rows: frames_index.csv rows (INDEX_COLUMNS required).
        manifest_rows: manifest.csv rows (MANIFEST_COLUMNS required); ``rel_path``
            is relative to ``input_root`` and ``source_category`` is the raw
            video label checked against the excluded labels.
        input_root: Raw dataset root (read only).
        profile: Dataset profile; its ``labels`` block and category map are used.
        reader: Reads one label file; inject a fake in tests.
        locator: Finds the per-image label files of a folder; required for
            ``beside_image`` labels, unused otherwise.
        onp: Reviewed ONP labels; None means no review (every frame ``unlabeled``).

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
    videos = {row["video_id"]: row for row in manifest_rows}
    result = ImportResult(coordinate_space=spec.coordinate_space,
                          onp_source=None if onp is None else onp.source)
    reviewed = _reviewed_frames(index_rows, onp, result)
    if spec.location == BESIDE_IMAGE:
        _import_beside_image(index_rows, videos, input_root, profile, reader, locator, result,
                             onp, reviewed)
        return result
    source = f"{spec.format}:{spec.file_name}"
    documents: dict[str, LabelDocument | None] = {}
    for row in index_rows:
        if row["status"] != KEPT:
            continue
        video_id = row["video_id"]
        video = _video(videos, row)
        if _excluded_video(row, video, profile, result):
            continue
        if video_id not in documents:
            folder = PurePosixPath(video["rel_path"]).parent
            documents[video_id] = reader(input_root / folder / spec.file_name)
            result.label_files += documents[video_id] is not None
        _frame(row, documents[video_id], source, profile, result, onp, reviewed)
    return result


def _reviewed_frames(index_rows: list[dict], onp: OnpReview | None,
                     result: ImportResult) -> set[str]:
    """Return the kept frames whose ONP review matches the index; list mismatches as errors."""
    if onp is None:
        return set()
    kept = {row["frame_id"]: (row["video_id"], row["split"]) for row in index_rows
            if row["status"] == KEPT}
    reviewed = set()
    for fid, (video_id, split) in sorted(onp.frames.items()):
        if fid not in kept:
            result.errors.append(f"{ONP_SOURCE}: {fid} is reviewed but not a kept frame")
        elif kept[fid] != (video_id, split):
            result.errors.append(f"{ONP_SOURCE}: {fid} video/split {video_id}/{split} differ "
                                 f"from the index {kept[fid][0]}/{kept[fid][1]}")
        else:
            reviewed.add(fid)
    result.onp_reviewed = len(reviewed)
    return reviewed


def _video(videos: dict[str, dict], row: dict) -> dict:
    """Return the manifest row of the frame's video."""
    if row["video_id"] not in videos:
        raise ImportLabelsError(f"video {row['video_id']!r} of frame {row['frame_id']!r} "
                                "is not in the manifest")
    return videos[row["video_id"]]


def _excluded_video(row: dict, video: dict, profile: DatasetProfile,
                    result: ImportResult) -> bool:
    """Exclude the frame when the raw label of its video is excluded."""
    label = video["source_category"]
    reason = profile.exclusion_reason(label)
    if reason:
        _exclude(row, "", label, reason, result)
    return bool(reason)


def _exclude(row: dict, source: str, label: str, reason: str, result: ImportResult) -> None:
    """Append an ``excluded`` frame row (no boxes) and count the label that caused it."""
    result.excluded_labels[label] += 1
    result.frames.append(_frame_row(row, EXCLUDED, 0, source, reason))


def _frame_row(row: dict, state: str, count: int, source: str, reason: str = "") -> dict:
    """Return one ``frames.csv`` row (FRAME_COLUMNS)."""
    return {**{key: row[key] for key in ("frame_id", "video_id", "split", "category")},
            "label_state": state, "box_count": str(count), "source": source,
            "exclusion_reason": reason}


def _import_beside_image(index_rows: list[dict], videos: dict[str, dict], input_root: Path,
                         profile: DatasetProfile, reader: LabelReader,
                         locator: LabelLocator | None, result: ImportResult,
                         onp: OnpReview | None, reviewed: set[str]) -> None:
    """Read the xml beside each kept frame's image (``beside_image``) into ``result``."""
    if locator is None or profile.frames is None:
        raise ImportLabelsError(f"profile {profile.name!r}: 'beside_image' labels need "
                                "image-sequence input and a label locator")
    source = f"{profile.labels.format}:{BESIDE_IMAGE}"
    folders: dict[str, dict[tuple[str, int], Path]] = {}
    for row in index_rows:
        if row["status"] != KEPT:
            continue
        video = _video(videos, row)
        if _excluded_video(row, video, profile, result):
            continue
        folder = video["rel_path"]
        document = beside_image_document(row, folder, input_root, profile, reader, locator,
                                         folders)
        if document is None:
            result.errors.append(f"{MISSING}: {row['frame_id']} (no xml for frame "
                                 f"{row['source_frame']} of {row['video_id']} in {folder})")
            result.frames.append(_frame_row(row, MISSING, 0, source))
            continue
        result.label_files += 1
        (image_id,) = document.images  # one image per VOC file
        _frame(row, document, source, profile, result, onp, reviewed, image_id)


def beside_image_document(row: dict, folder: str, input_root: Path, profile: DatasetProfile,
                          reader: LabelReader, locator: LabelLocator,
                          folders: dict[str, dict[tuple[str, int], Path]]) -> LabelDocument | None:
    """Return the VOC document beside the image of one kept frame, or None when it has none.

    ``folder`` is the manifest ``rel_path`` of the frame's segment; ``folders`` caches the
    ``locator`` result per folder (shared by every frame of a run).
    """
    if folder not in folders:
        folders[folder] = locator(input_root / folder, profile.frames.file_regex)
    path = folders[folder].get((row["video_id"], int(row["source_frame"])))
    return None if path is None else reader(path)


def _frame(row: dict, document: LabelDocument | None, source: str, profile: DatasetProfile,
           result: ImportResult, onp: OnpReview | None, reviewed: set[str],
           image_id: int | None = None) -> None:
    """Append the frame row (and its box rows) of one kept frame to ``result``.

    ``image_id`` is the frame's image in ``document``; by default
    ``source_frame + frame_id_offset``.
    """
    frame = (int(row["width"]), int(row["height"]))
    # a weapon video without its native label file can never be complete
    native_missing = document is None and row["category"] not in NO_NATIVE_LABELS
    if document is None:
        source, count = "", 0
    else:
        if image_id is None:
            image_id = int(row["source_frame"]) + profile.labels.frame_id_offset
        image = document.images.get(image_id)
        if image is None:
            result.errors.append(f"{MISSING}: {row['frame_id']} (image_id {image_id} not in "
                                 f"{profile.labels.file_name} of {row['video_id']})")
            result.frames.append(_frame_row(row, MISSING, 0, source))
            return
        # the whole frame goes, whatever else it shows
        for box in image.boxes:
            reason = profile.exclusion_reason(box.class_name)
            if reason:
                _exclude(row, source, box.class_name, reason, result)
                return
        count = _native_boxes(row, image, profile, result, frame)
    if row["frame_id"] in reviewed:
        for box in onp.boxes.get(row["frame_id"], ()):
            count += _add_box(row, frame, LabelBox("", OBJETO_NO_PELIGROSO, box.x, box.y,
                                                   box.width, box.height),
                              (box.img_width, box.img_height), DECLARED_IMAGE_SIZE,
                              OBJETO_NO_PELIGROSO, ONP_SOURCE, box.object, count, result)
    if native_missing or row["frame_id"] not in reviewed:
        state = UNLABELED
    else:
        state = POSITIVE if count else NEGATIVE if row["category"] == SIN_OBJETO else EMPTY
    result.frames.append(_frame_row(row, state, count, source))


def _native_boxes(row: dict, image: LabelImage, profile: DatasetProfile,
                  result: ImportResult, frame: tuple[int, int]) -> int:
    """Add the native box rows of one labelled image; return their count."""
    spec = profile.labels
    if spec.coordinate_space == DECLARED_IMAGE_SIZE and (image.width, image.height) != frame:
        result.scaled_frames += 1
    count = 0
    for box in image.boxes:
        if profile.onp_native_object(box.class_name) is not None:
            result.skipped_onp_native[box.class_name] += 1  # arrives through the ONP review
            continue
        unified = resolve_class(box.class_name, profile.category_map,
                                profile.category_case_sensitive)
        if unified not in LABELED_CATEGORIES:
            result.errors.append(f"class: {row['frame_id']} annotation {box.annotation_id} "
                                 f"class {box.class_name!r} maps to {unified or 'nothing'!r}, "
                                 "not to a category that takes boxes")
            continue
        count += _add_box(row, frame, box, (image.width, image.height), spec.coordinate_space,
                          unified, NATIVE_SOURCE, box.class_name, count, result)
    return count


def _add_box(row: dict, frame: tuple[int, int], box: LabelBox, declared: tuple[int, int],
             coordinate_space: str, class_name: str, box_source: str, original_class: str,
             count: int, result: ImportResult) -> int:
    """Place ``box`` on the frame and append its row; return 1, or 0 when it is dropped."""
    placed = place_box(box, declared, frame, coordinate_space)
    if placed is None:
        result.dropped += 1
        return 0
    result.clipped += placed.clipped
    result.boxes.append({
        "box_id": f"{row['frame_id']}_b{count:02d}", "frame_id": row["frame_id"],
        "video_id": row["video_id"], "split": row["split"], "class_name": class_name,
        "x_min": f"{placed.x_min:.2f}", "y_min": f"{placed.y_min:.2f}",
        "width": f"{placed.width:.2f}", "height": f"{placed.height:.2f}",
        "img_width": str(frame[0]), "img_height": str(frame[1]),
        "source_annotation_id": box.annotation_id,
        "clipped": "true" if placed.clipped else "false",
        "box_source": box_source, "original_class": original_class,
    })
    return 1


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


def _sources(rows: list[dict]) -> Counter:
    return Counter(row["box_source"] for row in rows)


def _states(rows: list[dict]) -> Counter:
    return Counter(row["label_state"] for row in rows)


def _excluded(result: ImportResult) -> dict:
    """Return the excluded counts: frames, videos, by reason and by raw label."""
    rows = [row for row in result.frames if row["label_state"] == EXCLUDED]
    return {"frames": len(rows), "videos": len({row["video_id"] for row in rows}),
            "by_reason": dict(sorted(Counter(r["exclusion_reason"] for r in rows).items())),
            "by_label": dict(sorted(result.excluded_labels.items()))}


def _fmt(counts: Counter | dict, order: tuple = ()) -> str:
    keys = [k for k in order if counts.get(k)] + sorted(k for k in counts if k not in order)
    return ", ".join(f"{k} {counts[k]}" for k in keys) or "none"


def summary_lines(result: ImportResult) -> list[str]:
    """Return the run summary: label states, excluded data, classes, per split,
    clipping and errors."""
    videos = {row["video_id"] for row in result.frames}
    lines = [
        f"import labels: {len(result.frames)} kept frames in {len(videos)} videos, "
        f"{result.label_files} label files read",
        f"label states: {_fmt(_states(result.frames), LABEL_STATES)}",
        f"boxes: {len(result.boxes)} ({_fmt(Counter(b['class_name'] for b in result.boxes))})",
        f"boxes by source: {_fmt(_sources(result.boxes), BOX_SOURCES)}",
        (f"onp review {result.onp_source}: {result.onp_reviewed} of {len(result.frames)} "
         "kept frames reviewed (the rest are unlabeled)" if result.onp_source is not None
         else "onp review: none given, every frame is unlabeled (D2)"),
    ]
    if result.skipped_onp_native:
        lines.append(f"skipped native onp boxes: {sum(result.skipped_onp_native.values())} "
                     f"({_fmt(result.skipped_onp_native)}; they arrive through the onp review)")
    excluded = _excluded(result)
    if excluded["frames"]:
        lines.append(f"excluded: {excluded['frames']} frames in {excluded['videos']} videos "
                     f"({_fmt(excluded['by_reason'])}; labels {_fmt(excluded['by_label'])})")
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
    boxes = {"total": len(result.boxes), "clipped": result.clipped,
             "dropped": result.dropped, "scaled_frames": result.scaled_frames,
             "by_source": dict(sorted(_sources(result.boxes).items()))}
    if result.skipped_onp_native:
        boxes["skipped_onp_native"] = dict(sorted(result.skipped_onp_native.items()))
    return {
        "version": version,
        "profile": profile.name,
        "created_at": created_at,
        "labels": {"format": spec.format, "file_name": spec.file_name,
                   "frame_id_offset": spec.frame_id_offset,
                   "coordinate_space": spec.coordinate_space},
        "inputs": {"kept_frames": len(result.frames),
                   "videos": len({row["video_id"] for row in result.frames}),
                   "label_files": result.label_files,
                   "onp_review": result.onp_source,
                   "onp_reviewed_frames": result.onp_reviewed},
        "label_states": {state: _states(result.frames)[state] for state in LABEL_STATES},
        "excluded": {"labels": dict(profile.excluded_labels), **_excluded(result)},
        "classes": dict(sorted(Counter(b["class_name"] for b in result.boxes).items())),
        "boxes": boxes,
        "per_split": _per_split(result),
        "errors": len(result.errors),
    }
