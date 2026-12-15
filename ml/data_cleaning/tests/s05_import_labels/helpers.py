"""Shared fixtures for the import-labels stage tests (index rows, COCO dicts, fake reader)."""

from __future__ import annotations

import csv
from pathlib import Path

from ml.data_cleaning.common.profile import DatasetProfile, load_profile
from ml.data_cleaning.s05_import_labels.domain.labels import LabelBox, LabelDocument, LabelImage
from ml.data_cleaning.s05_import_labels.domain.onp_review import (
    OnpReview, parse_onp_review,
)

INDEX_COLUMNS = [
    "frame_id", "video_id", "split", "category", "location_id", "camera_id", "source_frame",
    "t_s", "rel_path", "width", "height", "sharpness", "luma_mean", "saturated_pct",
    "diff_prev", "status", "discard_reason", "flags",
]
MANIFEST_COLUMNS = ["video_id", "category", "source_category", "rel_path", "status"]


def index_row(video_id: str, source_frame: int, split: str = "train",
              category: str = "arma_de_fuego", width: int = 640, height: int = 480,
              status: str = "kept") -> dict:
    """Return one frames_index row named like s01_extract does."""
    frame_id = f"{video_id}_f{source_frame:05d}"
    return {"frame_id": frame_id, "video_id": video_id, "split": split, "category": category,
            "location_id": "P1", "camera_id": "C1", "source_frame": str(source_frame),
            "t_s": f"{source_frame / 25:.3f}", "rel_path": f"{video_id}/{frame_id}.jpg",
            "width": str(width), "height": str(height), "sharpness": "10.0",
            "luma_mean": "100.0", "saturated_pct": "0.0", "diff_prev": "", "status": status,
            "discard_reason": "", "flags": ""}


def manifest_row(video_id: str, folder: str = "Handgun", category: str = "arma_de_fuego") -> dict:
    """Return one manifest row for ``<folder>/<video_id>/video.mp4``."""
    return {"video_id": video_id, "category": category, "source_category": folder,
            "rel_path": f"{folder}/{video_id}/video.mp4", "status": "accepted"}


def coco(images: dict[int, tuple[int, int]], boxes: list[tuple[int, list[float]]],
         name: str = "Handgun") -> dict:
    """Return a COCO dict: ``images`` id → (width, height), ``boxes`` (image_id, bbox)."""
    return {
        "categories": [{"id": 1, "name": name}],
        "images": [{"id": i, "width": w, "height": h, "file_name": "video.mp4"}
                   for i, (w, h) in images.items()],
        "annotations": [{"id": n, "image_id": image_id, "category_id": 1, "bbox": bbox,
                         "iscrowd": 0} for n, (image_id, bbox) in enumerate(boxes, start=1)],
    }


def document(images: dict[int, tuple[int, int]], boxes: list[tuple[int, list[float]]],
             name: str = "Handgun") -> LabelDocument:
    """Return the parsed LabelDocument equivalent of ``coco(images, boxes, name)``."""
    parsed = {i: LabelImage(image_id=i, width=w, height=h, boxes=[])
              for i, (w, h) in images.items()}
    for n, (image_id, (x, y, w, h)) in enumerate(boxes, start=1):
        parsed[image_id].boxes.append(LabelBox(annotation_id=str(n), class_name=name,
                                               x=x, y=y, width=w, height=h))
    return LabelDocument(images=parsed)


class FakeReader:
    """LabelReader fake: a document per label path, None when absent; records calls."""

    def __init__(self, documents: dict[str, LabelDocument]):
        self.documents = documents
        self.calls: list[Path] = []

    def __call__(self, path: Path) -> LabelDocument | None:
        self.calls.append(path)
        return self.documents.get(path.parent.name)


def profile(**labels) -> DatasetProfile:
    """Return the uclm profile with its ``labels`` block fields overridden."""
    data = load_profile("uclm").to_dict()
    data["labels"].update(labels)
    return DatasetProfile.from_dict(data)


def excluding_profile(name: str = "uclm") -> DatasetProfile:
    """Return the ``name`` profile with ``Long_Gun`` and ``Short_rifle`` excluded."""
    data = load_profile(name).to_dict()
    excluded = {"Long_Gun": "long_firearm", "Short_rifle": "long_firearm"}
    data["category_map"] = {k: v for k, v in data["category_map"].items() if k not in excluded}
    data["excluded_labels"] = excluded
    return DatasetProfile.from_dict(data)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def voc_xml(size: tuple[int, int], objects: list[tuple[str, tuple[float, float, float, float]]]
            ) -> str:
    """Return a VOC annotation: image ``size`` (w, h), ``objects`` (name, (xmin, ymin, xmax, ymax))."""
    body = "".join(
        f"<object><name>{name}</name><pose>Unspecified</pose><truncated>0</truncated>"
        f"<difficult>0</difficult><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin>"
        f"<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>"
        for name, (x0, y0, x1, y1) in objects)
    return (f'<annotation verified="yes"><folder>Annotation</folder><size>'
            f"<width>{size[0]}</width><height>{size[1]}</height><depth>3</depth></size>"
            f"<segmented>0</segmented>{body}</annotation>")


REVIEW_STATUS_COLUMNS = ["frame_id", "video_id", "split", "batch_id", "reviewed", "n_boxes"]
REVIEWED_BOX_COLUMNS = ["frame_id", "video_id", "split", "batch_id", "class_name", "object",
                        "x_min", "y_min", "width", "height", "img_width", "img_height"]


def review_rows(rows: list[dict], boxes: dict[str, list[tuple]] | None = None,
                pending: tuple[str, ...] = ()) -> tuple[list[dict], list[dict]]:
    """Return s05r_review ``review_status.csv`` and ``reviewed_boxes.csv`` rows.

    ``rows`` are index rows; ``boxes`` maps a frame id to ``(object, [x, y, w, h],
    (img_width, img_height))`` tuples; frames in ``pending`` are not reviewed.
    """
    boxes = boxes or {}
    status, box_rows = [], []
    for row in rows:
        fid = row["frame_id"]
        reviewed = fid not in pending
        found = boxes.get(fid, [])
        status.append({"frame_id": fid, "video_id": row["video_id"], "split": row["split"],
                       "batch_id": "batch_001", "reviewed": "true" if reviewed else "false",
                       "n_boxes": str(len(found)) if reviewed else ""})
        for obj, (x, y, w, h), (iw, ih) in found:
            box_rows.append({"frame_id": fid, "video_id": row["video_id"], "split": row["split"],
                             "batch_id": "batch_001", "class_name": "objeto_no_peligroso",
                             "object": obj, "x_min": f"{x:.2f}", "y_min": f"{y:.2f}",
                             "width": f"{w:.2f}", "height": f"{h:.2f}", "img_width": str(iw),
                             "img_height": str(ih)})
    return status, box_rows


def onp_review(rows: list[dict], boxes: dict[str, list[tuple]] | None = None,
               pending: tuple[str, ...] = ()) -> OnpReview:
    """Return the parsed ONP review of ``review_rows(rows, boxes, pending)``."""
    status, box_rows = review_rows(rows, boxes, pending)
    return parse_onp_review(status, box_rows, "onp/v1")


def write_review(folder: Path, rows: list[dict], boxes: dict[str, list[tuple]] | None = None,
                 pending: tuple[str, ...] = ()) -> Path:
    """Write an s05r_review import version for ``rows`` into ``folder``; return it."""
    status, box_rows = review_rows(rows, boxes, pending)
    write_csv(folder / "review_status.csv", REVIEW_STATUS_COLUMNS, status)
    write_csv(folder / "reviewed_boxes.csv", REVIEWED_BOX_COLUMNS, box_rows)
    return folder
