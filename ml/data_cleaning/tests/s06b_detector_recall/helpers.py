"""Shared fixtures for the detector recall tests: s05a and s05r rows and version folders."""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROPOSAL_COLUMNS = ["proposal_id", "frame_id", "video_id", "split", "class_name", "object",
                    "detector", "query", "confidence", "x_min", "y_min", "width", "height",
                    "img_width", "img_height"]
FRAME_COLUMNS = ["frame_id", "video_id", "split", "rel_path", "width", "height",
                 "proposal_count", "status"]
BOX_COLUMNS = ["frame_id", "video_id", "split", "batch_id", "class_name", "object", "x_min",
               "y_min", "width", "height", "img_width", "img_height"]
STATUS_COLUMNS = ["frame_id", "video_id", "split", "batch_id", "reviewed", "n_boxes"]

QUERIES = {"escoba": "broom", "tripode": "tripod", "llaves": "keys", "celular": "cell phone"}


def proposal(frame_id: str, obj: str, box: tuple, detector: str = "yoloe",
             size: tuple = (640, 480), proposal_id: str | None = None) -> dict:
    """Return one s05a ``proposals.csv`` row with an ``(x, y, w, h)`` pixel box."""
    x, y, w, h = box
    return {"proposal_id": proposal_id or f"{frame_id}_{obj}_{x}_{y}_{detector}",
            "frame_id": frame_id, "video_id": "v1", "split": "train",
            "class_name": "objeto_no_peligroso", "object": obj, "detector": detector,
            "query": QUERIES.get(obj, obj), "confidence": "0.9", "x_min": str(x),
            "y_min": str(y), "width": str(w), "height": str(h), "img_width": str(size[0]),
            "img_height": str(size[1])}


def frame(frame_id: str, status: str = "ok", size: tuple = (640, 480)) -> dict:
    """Return one s05a ``frames.csv`` row."""
    return {"frame_id": frame_id, "video_id": "v1", "split": "train",
            "rel_path": f"v1/{frame_id}.jpg", "width": str(size[0]), "height": str(size[1]),
            "proposal_count": "0", "status": status}


def reviewed_box(frame_id: str, obj: str, box: tuple, size: tuple = (640, 480)) -> dict:
    """Return one s05r ``reviewed_boxes.csv`` row with an ``(x, y, w, h)`` pixel box."""
    x, y, w, h = box
    return {"frame_id": frame_id, "video_id": "v1", "split": "train", "batch_id": "batch_001",
            "class_name": "objeto_no_peligroso", "object": obj, "x_min": str(x),
            "y_min": str(y), "width": str(w), "height": str(h), "img_width": str(size[0]),
            "img_height": str(size[1])}


def status(frame_id: str, reviewed: bool = True, n_boxes: int = 1) -> dict:
    """Return one s05r ``review_status.csv`` row."""
    return {"frame_id": frame_id, "video_id": "v1", "split": "train", "batch_id": "batch_001",
            "reviewed": "true" if reviewed else "false",
            "n_boxes": str(n_boxes) if reviewed else ""}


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


def write_proposals(root: Path, proposals: list[dict], frames: list[dict],
                    proposal_columns: list[str] | None = None) -> Path:
    """Write an s05a version folder (``proposals.csv``, ``frames.csv``, ``meta.json``)."""
    write_csv(root / "proposals.csv", proposal_columns or PROPOSAL_COLUMNS, proposals)
    write_csv(root / "frames.csv", FRAME_COLUMNS, frames)
    (root / "meta.json").write_text(json.dumps({"version": root.name}), encoding="utf-8")
    return root


def write_reviewed(root: Path, boxes: list[dict], statuses: list[dict]) -> Path:
    """Write an s05r import version folder (``reviewed_boxes.csv``, ``review_status.csv``)."""
    write_csv(root / "reviewed_boxes.csv", BOX_COLUMNS, boxes)
    write_csv(root / "review_status.csv", STATUS_COLUMNS, statuses)
    (root / "meta.json").write_text(json.dumps({"version": root.name}), encoding="utf-8")
    return root
