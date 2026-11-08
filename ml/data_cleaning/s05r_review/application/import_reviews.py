"""Use case: CVAT COCO 1.0 exports of reviewed batches → reviewed boxes and per-frame review status.

Images are matched to frames by file-name stem (``<frame_id>.jpg``, any
folder). Each export must hold exactly the frames of one batch of
``batches.csv`` (CVAT exports every image of a task), and each batch may be
imported once. A frame is *reviewed* when its batch is imported: export a
CVAT task only after its job is completed. Frames of batches not imported
yet stay ``reviewed=false``. Boxes are clipped to their image; a box left
with no area after clipping is dropped and counted.

Every rule break is a ``ReviewError`` (the run exits 2 and writes nothing).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from ...common.categories import OBJETO_NO_PELIGROSO
from ..domain.boxes import clip_box
from ..domain.errors import ReviewError
from .export_batches import OBJECT_KEYS, category_names, image_size

BATCH_COLUMNS = ["batch_id", "frame_id", "video_id", "split"]
BOX_COLUMNS = ["frame_id", "video_id", "split", "batch_id", "class_name", "object", "x_min",
               "y_min", "width", "height", "img_width", "img_height"]
STATUS_COLUMNS = ["frame_id", "video_id", "split", "batch_id", "reviewed", "n_boxes"]
MAX_LISTED_IDS = 10


@dataclass
class CvatExport:
    """One ``--cvat-export``: its label (path) and the COCO documents it holds."""

    label: str
    documents: list[dict]


@dataclass
class ImportResult:
    """Box rows (BOX_COLUMNS), status rows (STATUS_COLUMNS), imported batches and counters."""

    boxes: list[dict] = field(default_factory=list)
    status: list[dict] = field(default_factory=list)
    imported: dict[str, str] = field(default_factory=dict)  # batch_id -> export label
    pending_batches: list[str] = field(default_factory=list)
    dropped_outside: int = 0


def import_reviews(batch_rows: list[dict], exports: list[CvatExport]) -> ImportResult:
    """Check every export against ``batches.csv`` and build the reviewed rows.

    Args:
        batch_rows: ``batches.csv`` rows of the export version (BATCH_COLUMNS).
        exports: The CVAT exports to import, one batch each.

    Raises:
        ReviewError: Duplicate frame in ``batches.csv``; an export with an
            unknown label, an image outside ``batches.csv``, frames of more
            than one batch or missing frames of its batch, a bad image size,
            an annotation on an unknown image or category, or a bbox with a
            non-positive size; or a batch imported twice.
    """
    frames, batch_frames = _index_batches(batch_rows)
    result = ImportResult()
    boxes_by_frame: dict[str, list[tuple[str, tuple]]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for export in exports:
        batch_id, frame_boxes, frame_sizes, dropped = _read_export(export, frames, batch_frames)
        if batch_id in result.imported:
            raise ReviewError(f"{batch_id} is imported twice ({result.imported[batch_id]} and "
                              f"{export.label}); pass each batch's export once")
        result.imported[batch_id] = export.label
        boxes_by_frame.update(frame_boxes)
        sizes.update(frame_sizes)
        result.dropped_outside += dropped
    for row in batch_rows:
        fid = row["frame_id"]
        reviewed = row["batch_id"] in result.imported
        found = boxes_by_frame.get(fid, [])
        result.status.append({"frame_id": fid, "video_id": row["video_id"],
                              "split": row["split"], "batch_id": row["batch_id"],
                              "reviewed": "true" if reviewed else "false",
                              "n_boxes": str(len(found)) if reviewed else ""})
        for obj, (x, y, w, h) in found:
            width, height = sizes[fid]
            result.boxes.append({"frame_id": fid, "video_id": row["video_id"],
                                 "split": row["split"], "batch_id": row["batch_id"],
                                 "class_name": OBJETO_NO_PELIGROSO, "object": obj,
                                 "x_min": f"{x:.2f}", "y_min": f"{y:.2f}", "width": f"{w:.2f}",
                                 "height": f"{h:.2f}", "img_width": str(width),
                                 "img_height": str(height)})
    result.pending_batches = [b for b in batch_frames if b not in result.imported]
    return result


def summary_lines(result: ImportResult) -> list[str]:
    """Return the run summary: reviewed / pending frames, boxes per object, drops."""
    counts = _counts(result)
    return [
        f"imported batches: {', '.join(result.imported) or 'none'}",
        f"reviewed frames: {counts['reviewed_frames']} of {counts['frames']} "
        f"({counts['pending_frames']} pending in {len(result.pending_batches)} batches)",
        f"boxes: {counts['boxes']} ({_fmt(counts['boxes_by_object'])})",
        f"dropped outside the image: {result.dropped_outside}",
    ]


def build_import_meta(result: ImportResult, version: str, created_at: str, inputs: dict) -> dict:
    """Return the ``meta.json`` content of one import version."""
    return {"version": version, "created_at": created_at, "inputs": inputs,
            "imports": [{"batch_id": b, "cvat_export": label}
                        for b, label in result.imported.items()],
            "counts": _counts(result)}


def _index_batches(batch_rows: list[dict]) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Return ``{frame_id: row}`` and ``{batch_id: [frame_id, ...]}`` in file order.

    Raises:
        ReviewError: A frame appears twice.
    """
    frames: dict[str, dict] = {}
    batch_frames: dict[str, list[str]] = {}
    for row in batch_rows:
        if row["frame_id"] in frames:
            raise ReviewError(f"frame {row['frame_id']} appears twice in batches.csv")
        frames[row["frame_id"]] = row
        batch_frames.setdefault(row["batch_id"], []).append(row["frame_id"])
    return frames, batch_frames


def _read_export(export: CvatExport, frames: dict[str, dict],
                 batch_frames: dict[str, list[str]]):
    """Check one export and return ``(batch_id, boxes by frame, sizes by frame, dropped)``.

    Raises:
        ReviewError: See ``import_reviews``.
    """
    label = export.label
    boxes: dict[str, list[tuple[str, tuple]]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    dropped = 0
    for doc in export.documents:
        if not isinstance(doc, dict) or not all(isinstance(doc.get(k), list)
                                                for k in ("images", "annotations", "categories")):
            raise ReviewError(f"{label}: not a COCO document (images, annotations, categories)")
        categories = category_names(doc["categories"], label)
        image_frames = {}
        for image in doc["images"]:
            file_name = str(image.get("file_name", ""))
            fid = PurePosixPath(file_name.replace("\\", "/")).stem
            if fid not in frames:
                raise ReviewError(f"{label}: image {file_name!r} is not in batches.csv "
                                  "(file name stem must be a frame_id)")
            if fid in sizes:
                raise ReviewError(f"{label}: frame {fid} appears twice")
            sizes[fid] = image_size(image, f"{label}: image {file_name!r}")
            boxes[fid] = []
            image_frames[image.get("id")] = fid
        for ann in doc["annotations"]:
            fid = image_frames.get(ann.get("image_id"))
            if fid is None or ann.get("category_id") not in categories:
                raise ReviewError(f"{label}: annotation {ann.get('id')} points to an unknown "
                                  "image or category")
            try:
                box = clip_box(ann.get("bbox"), *sizes[fid])
            except ReviewError as exc:
                raise ReviewError(f"{label}: frame {fid}, annotation {ann.get('id')}: {exc}") from exc
            if box is None:
                dropped += 1
            else:
                boxes[fid].append((categories[ann["category_id"]], box))
    batch_ids = sorted({frames[fid]["batch_id"] for fid in sizes})
    if not batch_ids:
        raise ReviewError(f"{label}: the export has no images")
    if len(batch_ids) > 1:
        raise ReviewError(f"{label}: covers frames of more than one batch "
                          f"({', '.join(batch_ids)}); export one CVAT task per batch")
    batch_id = batch_ids[0]
    missing = [fid for fid in batch_frames[batch_id] if fid not in sizes]
    if missing:
        raise ReviewError(f"{label}: misses {len(missing)} frames of {batch_id}: "
                          f"{_listed(missing)}; upload every image of the batch to its task")
    return batch_id, boxes, sizes, dropped


def _counts(result: ImportResult) -> dict:
    """Return the counters shared by the summary and ``meta.json``."""
    reviewed = [row for row in result.status if row["reviewed"] == "true"]
    by_object = Counter(row["object"] for row in result.boxes)
    boxes_by_batch = Counter(row["batch_id"] for row in result.boxes)
    frames_by_batch = Counter(row["batch_id"] for row in reviewed)
    return {
        "frames": len(result.status), "reviewed_frames": len(reviewed),
        "pending_frames": len(result.status) - len(reviewed), "boxes": len(result.boxes),
        "boxes_by_object": {key: by_object[key] for key in OBJECT_KEYS if by_object[key]},
        "batches": {b: {"frames": frames_by_batch[b], "boxes": boxes_by_batch[b]}
                    for b in result.imported},
        "pending_batches": result.pending_batches,
        "dropped_outside_image": result.dropped_outside,
    }


def _fmt(counts: dict) -> str:
    """Format ``{name: count}`` as ``name N, ...`` (``none`` when empty)."""
    return ", ".join(f"{name} {count}" for name, count in counts.items()) or "none"


def _listed(ids: list[str]) -> str:
    """Return the first MAX_LISTED_IDS ids, then ``and N more``."""
    more = f" and {len(ids) - MAX_LISTED_IDS} more" if len(ids) > MAX_LISTED_IDS else ""
    return ", ".join(ids[:MAX_LISTED_IDS]) + more
