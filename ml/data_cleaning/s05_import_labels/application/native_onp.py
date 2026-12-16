"""Use case: the native boxes of non-dangerous objects of the kept frames (for ``s05a_preannotate``).

``s05_import_labels`` skips the boxes whose class is in the profile's
``onp_native_labels``; this reads them from the same label files, with the same
frame ↔ label file resolution (manifest ``rel_path``, ``labels.location``,
``source_frame``, ``frame_id_offset``) and the same placement on the frame
(``coordinate_space``, clipping, drop below 1 px²), so ``s05a_preannotate`` can
propose them for review. A frame with an excluded label (or of an excluded
video) gives no boxes; a frame without its label file is counted and gives none
(``s05_import_labels`` reports it as an error).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ...common.profile import DatasetProfile
from ..domain.errors import ImportLabelsError
from ..domain.geometry import place_box
from ..domain.labels import LabelDocument
from ..ports import LabelLocator, LabelReader
from .import_labels import BESIDE_IMAGE, KEPT, _video, beside_image_document


@dataclass(frozen=True)
class NativeOnpBox:
    """One native box in frame pixels (top-left origin), its raw class and ONP object key."""

    object_key: str
    raw_class: str
    x: float
    y: float
    width: float
    height: float


@dataclass
class NativeOnp:
    """``boxes``: frame id → native boxes; counters of the frames and boxes left out."""

    boxes: dict[str, list[NativeOnpBox]] = field(default_factory=dict)
    missing_files: int = 0
    dropped: int = 0


def native_onp_boxes(index_rows: list[dict], manifest_rows: list[dict], input_root: Path,
                     profile: DatasetProfile, reader: LabelReader,
                     locator: LabelLocator | None = None) -> NativeOnp:
    """Read the native ONP boxes of every kept frame of ``index_rows``.

    Args:
        index_rows: frames_index.csv rows (``frame_id``, ``video_id``, ``source_frame``,
            ``width``, ``height``, ``status`` required).
        manifest_rows: manifest.csv rows (``video_id``, ``rel_path``, ``source_category``).
        input_root: Raw dataset root (read only).
        profile: Dataset profile with ``labels`` (and normally ``onp_native_labels``).
        reader: Reads one label file; inject a fake in tests.
        locator: Finds the per-image label files of a folder (``beside_image`` only).

    Raises:
        ImportLabelsError: The profile has no labels, ``beside_image`` without a
            locator, or a kept frame's video is not in the manifest.
        ValueError: A label file is invalid or a number in the index is not numeric.
        OSError: A label file cannot be read.
    """
    spec = profile.labels
    if spec is None:
        raise ImportLabelsError(f"profile {profile.name!r} has no labels block")
    found = NativeOnp()
    if not profile.onp_native_labels:
        return found
    beside_image = spec.location == BESIDE_IMAGE
    if beside_image and (locator is None or profile.frames is None):
        raise ImportLabelsError(f"profile {profile.name!r}: 'beside_image' labels need "
                                "image-sequence input and a label locator")
    videos = {row["video_id"]: row for row in manifest_rows}
    folders: dict[str, dict[tuple[str, int], Path]] = {}
    documents: dict[str, LabelDocument | None] = {}
    for row in index_rows:
        if row["status"] != KEPT:
            continue
        video = _video(videos, row)
        if profile.exclusion_reason(video["source_category"]):
            continue
        image_id = None
        if beside_image:
            document = beside_image_document(row, video["rel_path"], input_root, profile,
                                             reader, locator, folders)
            if document is not None:
                (image_id,) = document.images
        else:
            if row["video_id"] not in documents:
                folder = PurePosixPath(video["rel_path"]).parent
                documents[row["video_id"]] = reader(input_root / folder / spec.file_name)
            document = documents[row["video_id"]]
            image_id = int(row["source_frame"]) + spec.frame_id_offset
        image = None if document is None else document.images.get(image_id)
        if image is None:
            found.missing_files += 1
            continue
        if any(profile.exclusion_reason(box.class_name) for box in image.boxes):
            continue  # s05_import_labels excludes the whole frame
        frame = (int(row["width"]), int(row["height"]))
        for box in image.boxes:
            key = profile.onp_native_object(box.class_name)
            if key is None:
                continue
            placed = place_box(box, (image.width, image.height), frame, spec.coordinate_space)
            if placed is None:
                found.dropped += 1
                continue
            found.boxes.setdefault(row["frame_id"], []).append(NativeOnpBox(
                key, box.class_name, placed.x_min, placed.y_min, placed.width, placed.height))
    return found
