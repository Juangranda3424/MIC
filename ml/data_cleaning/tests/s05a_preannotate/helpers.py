"""Shared fixtures for the pre-annotation tests: index rows and a fake detector."""

from __future__ import annotations

import csv
from pathlib import Path

from ml.data_cleaning.s05a_preannotate.domain.proposals import Detection

INDEX_COLUMNS = ["frame_id", "video_id", "split", "category", "source_frame", "rel_path",
                 "width", "height", "status"]


def index_row(video_id: str, source_frame: int, status: str = "kept", split: str = "train",
              width: int = 640, height: int = 480) -> dict:
    frame_id = f"{video_id}_f{source_frame:05d}"
    return {"frame_id": frame_id, "video_id": video_id, "split": split, "category": "sin_objeto",
            "source_frame": str(source_frame), "rel_path": f"{video_id}/{frame_id}.jpg",
            "width": str(width), "height": str(height), "status": status}


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


class FakeDetector:
    """Returns canned detections per image file name; a missing file raises OSError."""

    def __init__(self, name: str, detections: dict[str, list[Detection]] | None = None):
        self.name = name
        self.detections = detections or {}
        self.calls: list[str] = []
        self.info = {"detector": name, "weights": f"{name}.pt", "weights_sha256": None,
                     "queries": []}

    def detect(self, image: Path) -> list[Detection]:
        self.calls.append(image.name)
        if not image.is_file():
            raise OSError(f"cannot read {image}")
        return list(self.detections.get(image.name, []))


def touch_frames(frames_dir: Path, rows: list[dict]) -> None:
    for row in rows:
        path = frames_dir / row["rel_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"jpg")
