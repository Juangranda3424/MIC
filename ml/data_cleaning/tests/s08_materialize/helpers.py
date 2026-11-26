"""Shared fixtures for the materialize stage tests (CSV rows and a small dataset on disk)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

INDEX_COLUMNS = ["frame_id", "video_id", "split", "category", "location_id", "camera_id",
                 "source_frame", "rel_path", "width", "height", "status", "discard_reason"]
MANIFEST_COLUMNS = ["video_id", "category", "camera_id", "location_id", "subject_id"]
ASSIGNMENT_COLUMNS = ["video_id", "location_id", "subject_id", "camera_id", "split"]
LABEL_FRAME_COLUMNS = ["frame_id", "video_id", "split", "category", "label_state",
                       "box_count", "source", "exclusion_reason"]
BOX_COLUMNS = ["box_id", "frame_id", "video_id", "split", "class_name", "x_min", "y_min",
               "width", "height", "img_width", "img_height", "source_annotation_id", "clipped"]
REDUNDANCY_COLUMNS = ["frame_id", "video_id", "split", "redundant", "selected"]

SPLIT_LOCATIONS = (("train", "P1"), ("val", "P4"), ("test", "P2"))


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def noise_image(path: Path, seed: int, size: tuple[int, int] = (64, 48)) -> None:
    """Save a seeded random-noise JPEG (distinct pHash per seed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(size[1], size[0]), dtype=np.uint8)
    pixels = np.kron(pixels[::8, ::8], np.ones((8, 8), dtype=np.uint8))[:size[1], :size[0]]
    Image.fromarray(pixels, "L").convert("RGB").save(path, quality=95)


class Dataset:
    """Per split: one gun video (2 positive frames) and one negative video (2 frames).

    Every split uses its own location; camera C1 and subject V1 are shared
    (the UCLM situation: warn, not block).
    """

    def __init__(self, base: Path):
        self.base = base
        self.frames_dir = base / "frames"
        self.manifest = base / "manifest.csv"
        self.assignment = base / "split_assignment.csv"
        self.index = base / "frames_index.csv"
        self.labels_dir = base / "labels" / "v1"
        self.redundancy = base / "redundancy_index.csv"
        self.index_rows: list[dict] = []
        self.manifest_rows: list[dict] = []
        self.assignment_rows: list[dict] = []
        self.label_rows: list[dict] = []
        self.box_rows: list[dict] = []
        self.redundancy_rows: list[dict] = []
        seed = 0
        for split, loc in SPLIT_LOCATIONS:
            for kind, category in (("G", "arma_de_fuego"), ("N", "sin_objeto")):
                video = f"{kind}_{split}"
                self.manifest_rows.append({"video_id": video, "category": category,
                                           "camera_id": "C1", "location_id": loc,
                                           "subject_id": "V1"})
                self.assignment_rows.append({"video_id": video, "location_id": loc,
                                             "subject_id": "V1", "camera_id": "C1",
                                             "split": split})
                for n in range(2):
                    seed += 1
                    frame_id = f"{video}_f{n:05d}"
                    rel = f"{video}/{frame_id}.jpg"
                    noise_image(self.frames_dir / rel, seed)
                    self.index_rows.append({
                        "frame_id": frame_id, "video_id": video, "split": split,
                        "category": category, "location_id": loc, "camera_id": "C1",
                        "source_frame": str(n), "rel_path": rel, "width": "64",
                        "height": "48", "status": "kept", "discard_reason": ""})
                    gun = kind == "G"
                    self.label_rows.append({
                        "frame_id": frame_id, "video_id": video, "split": split,
                        "category": category, "label_state": "positive" if gun else "negative",
                        "box_count": "1" if gun else "0", "source": ""})
                    self.redundancy_rows.append({"frame_id": frame_id, "video_id": video,
                                                 "split": split, "redundant": "false",
                                                 "selected": "true"})
                    if gun:
                        self.box_rows.append(box_row(frame_id, video, split))
        self.write()

    def write(self) -> None:
        write_csv(self.index, INDEX_COLUMNS, self.index_rows)
        write_csv(self.manifest, MANIFEST_COLUMNS, self.manifest_rows)
        write_csv(self.assignment, ASSIGNMENT_COLUMNS, self.assignment_rows)
        write_csv(self.redundancy, REDUNDANCY_COLUMNS, self.redundancy_rows)
        write_csv(self.labels_dir / "frames.csv", LABEL_FRAME_COLUMNS, self.label_rows)
        write_csv(self.labels_dir / "boxes.csv", BOX_COLUMNS, self.box_rows)
        (self.labels_dir / "meta.json").write_text(json.dumps({"version": "v1"}))

    def argv(self, output: Path, *extra: str, redundancy: bool = True) -> list[str]:
        argv = ["--manifest", str(self.manifest), "--assignment", str(self.assignment),
                "--index", str(self.index), "--frames-dir", str(self.frames_dir),
                "--labels-dir", str(self.labels_dir), "--output", str(output), *extra]
        if redundancy:
            argv += ["--redundancy", str(self.redundancy)]
        return argv


def box_row(frame_id: str, video_id: str, split: str, class_name: str = "arma_de_fuego",
            x: str = "8.00", y: str = "12.00", width: str = "32.00",
            height: str = "24.00") -> dict:
    """Return one ``boxes.csv`` row in a 64x48 frame."""
    return {"box_id": f"{frame_id}_b00", "frame_id": frame_id, "video_id": video_id,
            "split": split, "class_name": class_name, "x_min": x, "y_min": y,
            "width": width, "height": height, "img_width": "64", "img_height": "48",
            "source_annotation_id": "1", "clipped": "false"}
