"""Shared fixtures for the quality stage tests (records, CSV rows, a small dataset on disk)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.data_cleaning.s07_quality.domain.records import BoxRecord, FrameRecord

INDEX_COLUMNS = [
    "frame_id", "video_id", "split", "category", "location_id", "camera_id", "source_frame",
    "t_s", "rel_path", "width", "height", "sharpness", "luma_mean", "saturated_pct",
    "diff_prev", "status", "discard_reason", "flags",
]
MANIFEST_COLUMNS = ["video_id", "category", "camera_id", "location_id", "subject_id",
                    "environment", "status"]
ASSIGNMENT_COLUMNS = ["video_id", "split"]
LABEL_FRAME_COLUMNS = ["frame_id", "video_id", "split", "category", "label_state",
                       "box_count", "source", "exclusion_reason"]
BOX_COLUMNS = ["box_id", "frame_id", "video_id", "split", "class_name", "x_min", "y_min",
               "width", "height", "img_width", "img_height", "source_annotation_id", "clipped"]
REDUNDANCY_COLUMNS = ["frame_id", "video_id", "split", "redundant", "selected"]


def frame(frame_id: str = "v1_f00000", video_id: str = "v1", split: str = "train",
          category: str = "arma_de_fuego", camera_id: str = "C1", location_id: str = "P1",
          subject_id: str = "V1", environment: str = "", label_state: str = "positive",
          box_count: int = 1, luma_mean: float | None = 100.0, selected: bool = True,
          width: int = 640, height: int = 480) -> FrameRecord:
    """Return one joined frame record."""
    return FrameRecord(frame_id=frame_id, video_id=video_id, split=split, category=category,
                       camera_id=camera_id, location_id=location_id, subject_id=subject_id,
                       environment=environment, label_state=label_state, box_count=box_count,
                       luma_mean=luma_mean, selected=selected, width=width, height=height)


def box(frame_id: str = "v1_f00000", split: str = "train", class_name: str = "arma_de_fuego",
        x: float = 10.0, y: float = 10.0, width: float = 64.0, height: float = 48.0,
        img_width: int = 640, img_height: int = 480, original_class: str = "") -> BoxRecord:
    """Return one box record."""
    return BoxRecord(frame_id=frame_id, split=split, class_name=class_name, x=x, y=y,
                     width=width, height=height, img_width=img_width, img_height=img_height,
                     original_class=original_class)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class Dataset:
    """A tiny dataset on disk: 2 videos per split (one gun, one negative), 2 frames each."""

    def __init__(self, base: Path):
        self.base = base
        self.frames_dir = base / "frames"
        self.manifest = base / "manifest.csv"
        self.assignment = base / "split_assignment.csv"
        self.index = base / "frames_index.csv"
        self.labels_dir = base / "labels" / "v1"
        self.redundancy = base / "redundancy_index.csv"
        self.extract_config = base / "extract_config.json"
        index, manifest, assignment, label_frames, boxes, redundancy = [], [], [], [], [], []
        for split, loc in (("train", "P1"), ("val", "P4"), ("test", "P2")):
            for kind, category in (("G", "arma_de_fuego"), ("N", "sin_objeto")):
                video = f"{kind}_{split}"
                manifest.append({"video_id": video, "category": category, "camera_id": "C1",
                                 "location_id": loc, "subject_id": "V1", "environment": "",
                                 "status": "accepted"})
                assignment.append({"video_id": video, "split": split})
                for n in range(2):
                    frame_id = f"{video}_f{n:05d}"
                    rel = f"{video}/{frame_id}.jpg"
                    self._image(self.frames_dir / rel, 40 + 20 * n)
                    index.append({"frame_id": frame_id, "video_id": video, "split": split,
                                  "category": category, "location_id": loc, "camera_id": "C1",
                                  "source_frame": str(n), "t_s": "0.0", "rel_path": rel,
                                  "width": "64", "height": "48", "sharpness": "10",
                                  "luma_mean": str(40 + 20 * n), "saturated_pct": "0",
                                  "diff_prev": "", "status": "kept", "discard_reason": "",
                                  "flags": ""})
                    gun = kind == "G"
                    label_frames.append({"frame_id": frame_id, "video_id": video, "split": split,
                                         "category": category,
                                         "label_state": "positive" if gun else "negative",
                                         "box_count": "1" if gun else "0", "source": ""})
                    redundancy.append({"frame_id": frame_id, "video_id": video, "split": split,
                                       "redundant": "true" if n else "false",
                                       "selected": "true"})
                    if gun:
                        boxes.append({"box_id": f"{frame_id}_b00", "frame_id": frame_id,
                                      "video_id": video, "split": split,
                                      "class_name": category, "x_min": "8.00", "y_min": "8.00",
                                      "width": "32.00", "height": "24.00", "img_width": "64",
                                      "img_height": "48", "source_annotation_id": "1",
                                      "clipped": "false"})
        self.index_rows, self.box_rows = index, boxes
        self.label_frame_rows = label_frames
        write_csv(self.index, INDEX_COLUMNS, index)
        write_csv(self.manifest, MANIFEST_COLUMNS, manifest)
        write_csv(self.assignment, ASSIGNMENT_COLUMNS, assignment)
        write_csv(self.redundancy, REDUNDANCY_COLUMNS, redundancy)
        self.write_labels(label_frames, boxes)
        self.extract_config.write_text(json.dumps(
            {"flags": {"min_sharpness": None, "min_luma": None, "max_saturated_pct": None}}))

    def write_labels(self, label_frames: list[dict], boxes: list[dict]) -> None:
        write_csv(self.labels_dir / "frames.csv", LABEL_FRAME_COLUMNS, label_frames)
        write_csv(self.labels_dir / "boxes.csv", BOX_COLUMNS, boxes)
        (self.labels_dir / "meta.json").write_text(json.dumps({"version": "v1"}))

    @staticmethod
    def _image(path: Path, value: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.full((48, 64), value, dtype=np.uint8)
        pixels[:, 32:] = 255  # one vertical edge
        Image.fromarray(pixels, "L").save(path)
