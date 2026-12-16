"""Use case: one s05a proposal version → CVAT review batches (COCO 1.0), plus summary and meta.

Every image of ``proposals_coco.json`` goes to exactly one batch
(``domain/batching.py``); ``video_id`` and ``split`` come from the version's
``frames.csv``. Each batch becomes one CVAT task: flat ``<frame_id>.jpg``
image copies and an ``instances_default.json`` in plain COCO 1.0 (ids
renumbered per batch, ``segmentation: []``, no ``score`` / ``detector``), so
CVAT's COCO importer accepts it. Categories are the 14 objects of
``common/onp_objects.py`` in list order (``celular`` = 1), matched by name.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ...common.categories import OBJETO_NO_PELIGROSO
from ...common.onp_objects import ONP_OBJECTS
from ..domain.batching import plan_batches
from ..domain.errors import ReviewError

FRAME_COLUMNS = ["frame_id", "video_id", "split"]
BATCH_COLUMNS = ["batch_id", "frame_id", "video_id", "split", "n_proposals"]
OBJECT_KEYS = tuple(obj.key for obj in ONP_OBJECTS)
CATEGORY_IDS = {key: i for i, key in enumerate(OBJECT_KEYS, start=1)}
MAX_LISTED_IDS = 10


@dataclass
class ExportFrame:
    """One frame of a batch: identity, source image, size and its proposals ``(object, bbox)``."""

    frame_id: str
    video_id: str
    split: str
    source: Path
    width: int
    height: int
    proposals: list[tuple[str, list[float]]] = field(default_factory=list)

    @property
    def image_name(self) -> str:
        """Flat file name inside the batch: ``<frame_id><source suffix>``."""
        return f"{self.frame_id}{self.source.suffix}"


@dataclass
class ReviewBatch:
    """One CVAT task: its id and frames in batch order."""

    batch_id: str
    frames: list[ExportFrame]


def plan_export(coco: dict, frame_rows: list[dict], frames_dir: Path,
                batch_size: int) -> list[ReviewBatch]:
    """Check the proposal set and split its images into review batches.

    Args:
        coco: ``proposals_coco.json`` of one s05a version.
        frame_rows: That version's ``frames.csv`` rows (FRAME_COLUMNS required).
        frames_dir: Root that each image ``file_name`` is relative to.
        batch_size: Maximum frames per batch.

    Raises:
        ReviewError: Malformed COCO document, unknown category, duplicate
            frame, frame missing from ``frames.csv``, or missing frame files.
        ValueError: ``batch_size`` is below 1.
    """
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            raise ReviewError(f"proposals COCO document has no {key!r} list")
    categories = category_names(coco["categories"], "proposals COCO document")
    rows = {row["frame_id"]: row for row in frame_rows}
    frames: dict[str, ExportFrame] = {}
    by_image_id: dict[int, ExportFrame] = {}
    for image in coco["images"]:
        file_name = image.get("file_name", "")
        frame_id = image.get("frame_id") or PurePosixPath(file_name).stem
        if frame_id in frames:
            raise ReviewError(f"frame {frame_id} appears twice in the proposals COCO document")
        if frame_id not in rows:
            raise ReviewError(f"frame {frame_id} of the proposals is not in frames.csv")
        width, height = image_size(image, f"proposals image {frame_id}")
        frame = ExportFrame(frame_id, rows[frame_id]["video_id"], rows[frame_id]["split"],
                            frames_dir / file_name, width, height)
        frames[frame_id] = by_image_id[image.get("id")] = frame
    for ann in coco["annotations"]:
        if ann.get("image_id") not in by_image_id or ann.get("category_id") not in categories:
            raise ReviewError(f"proposal annotation {ann.get('id')} points to an unknown "
                              "image or category")
        by_image_id[ann["image_id"]].proposals.append(
            (categories[ann["category_id"]], [float(v) for v in ann["bbox"]]))
    missing = [f.frame_id for f in frames.values() if not f.source.is_file()]
    if missing:
        raise ReviewError(f"{len(missing)} frame files are missing under the frames dir: "
                          f"{_listed(missing)}")
    plan = plan_batches(((f.video_id, f.frame_id) for f in frames.values()), batch_size)
    return [ReviewBatch(f"batch_{number:03d}", [frames[fid] for fid in batch])
            for number, batch in enumerate(plan, start=1)]


def cvat_coco_document(batch: ReviewBatch) -> dict:
    """Return the batch as a plain COCO 1.0 document for CVAT's importer."""
    images, annotations = [], []
    for image_id, frame in enumerate(batch.frames, start=1):
        images.append({"id": image_id, "file_name": frame.image_name,
                       "width": frame.width, "height": frame.height})
        for obj, bbox in frame.proposals:
            annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                "category_id": CATEGORY_IDS[obj], "segmentation": [],
                                "area": round(bbox[2] * bbox[3], 2), "bbox": bbox, "iscrowd": 0})
    return {"info": {"description": f"{OBJETO_NO_PELIGROSO} proposals, {batch.batch_id} "
                                    "(to review)"},
            "licenses": [], "images": images, "annotations": annotations,
            "categories": [{"id": CATEGORY_IDS[key], "name": key,
                            "supercategory": OBJETO_NO_PELIGROSO} for key in OBJECT_KEYS]}


def labels_document() -> list[dict]:
    """Return the CVAT raw label list (task constructor): the 14 objects in list order."""
    return [{"name": key, "attributes": []} for key in OBJECT_KEYS]


def batch_rows(batches: list[ReviewBatch]) -> list[dict]:
    """Return the ``batches.csv`` rows (BATCH_COLUMNS), batch then frame order."""
    return [{"batch_id": batch.batch_id, "frame_id": f.frame_id, "video_id": f.video_id,
             "split": f.split, "n_proposals": str(len(f.proposals))}
            for batch in batches for f in batch.frames]


def build_export_meta(batches: list[ReviewBatch], batch_size: int, version: str,
                      created_at: str, source: dict, frames_dir: Path) -> dict:
    """Return the ``meta.json`` content of one export version."""
    return {"version": version, "created_at": created_at, "source": source,
            "frames_dir": str(frames_dir.resolve()), "batch_size": batch_size,
            "counts": _counts(batches)}


def summary_lines(batches: list[ReviewBatch], batch_size: int) -> list[str]:
    """Return the run summary: totals, then one line per batch."""
    counts = _counts(batches)
    lines = [f"export: {counts['frames']} frames in {counts['videos']} videos, "
             f"{counts['proposals']} proposals -> {counts['batches']} batches of up to "
             f"{batch_size} frames"]
    for batch_id, item in counts["by_batch"].items():
        lines.append(f"{batch_id}: {item['frames']} frames, {item['videos']} videos, "
                     f"{item['proposals']} proposals")
    return lines


def review_instructions(batches: list[ReviewBatch]) -> str:
    """Return ``HOW_TO_REVIEW.md``: the CVAT steps for every batch of this export."""
    first = batches[0].batch_id if batches else "batch_001"
    return f"""# How to review these batches in CVAT

Batches: {', '.join(b.batch_id for b in batches) or 'none'}. One CVAT task per batch.

1. Create a task (one per `batch_NNN/`). In *Labels*, open *Raw* and paste the content of
   `labels.json` (the 14 non-dangerous objects).
2. Upload every file of `batch_NNN/images/` as the task data (no subfolders).
3. Open the task: *Actions* → *Upload annotations* → format **COCO 1.0** → select
   `batch_NNN/annotations/instances_default.json`. The proposals appear as boxes.
4. Review **every** frame of the job:
   - delete false positives;
   - fix box edges and the object type (label);
   - draw every missed instance of the 14 objects, held or not.
5. Mark the job as completed (*Menu* → *Finish the job*). Export only completed tasks: an
   imported batch counts as fully reviewed.
6. *Actions* → *Export task dataset* → format **COCO 1.0** (*Save images* is not needed).
7. Import the reviewed exports (one `--cvat-export` per task zip, each batch once):

```bash
python -m ml.data_cleaning.s05r_review import --batches <this folder> \\
    --cvat-export task_{first}.zip [--cvat-export ...] --version v1
```
"""


def _counts(batches: list[ReviewBatch]) -> dict:
    """Return the frame / video / proposal counters of the summary and ``meta.json``."""
    frames = [f for batch in batches for f in batch.frames]
    by_object = Counter(obj for f in frames for obj, _ in f.proposals)
    return {
        "frames": len(frames), "videos": len({f.video_id for f in frames}),
        "proposals": sum(len(f.proposals) for f in frames), "batches": len(batches),
        "proposals_by_object": {key: by_object[key] for key in OBJECT_KEYS if by_object[key]},
        "frames_by_split": dict(Counter(f.split for f in frames)),
        "by_batch": {batch.batch_id: {"frames": len(batch.frames),
                                      "videos": len({f.video_id for f in batch.frames}),
                                      "proposals": sum(len(f.proposals) for f in batch.frames)}
                     for batch in batches},
    }


def image_size(image: dict, label: str) -> tuple[int, int]:
    """Return a COCO image's ``(width, height)``.

    Raises:
        ReviewError: Missing, non-integer or non-positive size.
    """
    width, height = image.get("width"), image.get("height")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (width, height)):
        raise ReviewError(f"{label} has an invalid size {width!r} x {height!r}")
    return width, height


def category_names(categories: list, document: str) -> dict:
    """Return ``{category id: object key}``.

    Raises:
        ReviewError: A category name is not one of the 14 objects.
    """
    names = {}
    unknown = []
    for cat in categories:
        if not isinstance(cat, dict) or cat.get("name") not in CATEGORY_IDS:
            unknown.append(str(cat.get("name") if isinstance(cat, dict) else cat))
            continue
        names[cat.get("id")] = cat["name"]
    if unknown:
        raise ReviewError(f"{document}: unknown label(s) {', '.join(unknown)}; expected only "
                          f"the non-dangerous objects ({', '.join(OBJECT_KEYS)})")
    return names


def _listed(ids: list[str]) -> str:
    """Return the first MAX_LISTED_IDS ids, then ``and N more``."""
    more = f" and {len(ids) - MAX_LISTED_IDS} more" if len(ids) > MAX_LISTED_IDS else ""
    return ", ".join(ids[:MAX_LISTED_IDS]) + more
