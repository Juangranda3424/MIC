"""Shared fixtures for the review exchange tests: a tiny s05a proposal set and CVAT exports."""

from __future__ import annotations

import csv
import json
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from PIL import Image

from ml.data_cleaning.common.onp_objects import ONP_OBJECTS
from ml.data_cleaning.s05r_review.cli import main

FRAME_COLUMNS = ["frame_id", "video_id", "split", "rel_path", "width", "height",
                 "proposal_count", "status"]
WIDTH, HEIGHT = 64, 48
CATEGORY_IDS = {obj.key: i for i, obj in enumerate(ONP_OBJECTS, start=1)}


def frame_id(video_id: str, number: int) -> str:
    return f"{video_id}_f{number * 12:05d}"


def make_proposals(base: Path, videos: dict[str, int],
                   boxes: dict[str, list[tuple[str, list[float]]]] | None = None,
                   split: str = "train") -> tuple[Path, Path]:
    """Write frames and an s05a-like version (``frames.csv``, ``proposals_coco.json``, ``meta.json``).

    ``videos`` maps video id → frame count, written in the given (possibly
    unsorted) order; ``boxes`` maps frame id → ``[(object, [x, y, w, h]), ...]``.
    Returns ``(frames_dir, proposals_dir)``.
    """
    boxes = boxes or {}
    frames_dir, proposals = base / "frames", base / "preannotations" / "v1"
    proposals.mkdir(parents=True)
    images, annotations, rows = [], [], []
    for video_id, count in videos.items():
        for number in range(count):
            fid = frame_id(video_id, number)
            rel_path = f"{video_id}/{fid}.jpg"
            (frames_dir / video_id).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (WIDTH, HEIGHT), (number * 10 % 255, 0, 0)).save(frames_dir / rel_path)
            image_id = len(images) + 1
            images.append({"id": image_id, "file_name": rel_path, "width": WIDTH,
                           "height": HEIGHT, "frame_id": fid})
            for obj, bbox in boxes.get(fid, []):
                annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                    "category_id": CATEGORY_IDS[obj], "bbox": bbox,
                                    "area": bbox[2] * bbox[3], "iscrowd": 0, "score": 0.5,
                                    "detector": "coco"})
            rows.append({"frame_id": fid, "video_id": video_id, "split": split,
                         "rel_path": rel_path, "width": str(WIDTH), "height": str(HEIGHT),
                         "proposal_count": str(len(boxes.get(fid, []))), "status": "ok"})
    categories = [{"id": i, "name": obj.key, "supercategory": "objeto_no_peligroso"}
                  for i, obj in enumerate(ONP_OBJECTS, start=1)]
    write_json(proposals / "proposals_coco.json",
               {"images": images, "annotations": annotations, "categories": categories})
    write_json(proposals / "meta.json", {"version": "v1"})
    write_csv(proposals / "frames.csv", FRAME_COLUMNS, rows)
    return frames_dir, proposals


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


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


def run(*argv: str) -> tuple[int, str, str]:
    """Run the CLI and return ``(exit code, stdout, stderr)``."""
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def cvat_zip(path: Path, document: dict, member: str = "annotations/instances_default.json") -> Path:
    """Write a CVAT-like COCO 1.0 export zip holding ``document`` at ``member``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(member, json.dumps(document))
    return path
