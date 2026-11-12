"""Shared fixtures for the ONP inventory tests: label rows and a labels version on disk."""

from __future__ import annotations

import csv
import json
from pathlib import Path

FRAME_COLUMNS = ["frame_id", "video_id", "split", "category", "label_state", "box_count",
                 "source"]
BOX_COLUMNS = ["box_id", "frame_id", "video_id", "split", "class_name", "x_min", "y_min",
               "width", "height", "img_width", "img_height", "source_annotation_id", "clipped",
               "box_source", "original_class"]


def frame_row(frame_id: str, video_id: str = "v1", split: str = "train",
              label_state: str = "positive", box_count: int = 1,
              category: str = "objeto_no_peligroso") -> dict:
    """Return one ``frames.csv`` row."""
    return {"frame_id": frame_id, "video_id": video_id, "split": split, "category": category,
            "label_state": label_state, "box_count": str(box_count), "source": "onp_review"}


def box_row(frame_id: str, original_class: str, video_id: str = "v1", split: str = "train",
            box_source: str = "onp_review", class_name: str = "objeto_no_peligroso",
            box_id: str | None = None) -> dict:
    """Return one ``boxes.csv`` row; native boxes pass ``box_source="native"``."""
    return {"box_id": box_id or f"{frame_id}_{original_class}", "frame_id": frame_id,
            "video_id": video_id, "split": split, "class_name": class_name, "x_min": "1",
            "y_min": "1", "width": "10", "height": "10", "img_width": "640",
            "img_height": "480", "source_annotation_id": "", "clipped": "false",
            "box_source": box_source, "original_class": original_class}


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Write ``rows`` with ``columns`` as header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    """Return header and rows of a CSV."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def write_labels(root: Path, frames: list[dict], boxes: list[dict],
                 meta: dict | None = None, box_columns: list[str] | None = None) -> Path:
    """Write a labels version folder (``frames.csv``, ``boxes.csv``, ``meta.json``)."""
    write_csv(root / "frames.csv", FRAME_COLUMNS, frames)
    write_csv(root / "boxes.csv", box_columns or BOX_COLUMNS, boxes)
    (root / "meta.json").write_text(json.dumps(meta if meta is not None else {"version": "v1"}),
                                    encoding="utf-8")
    return root
