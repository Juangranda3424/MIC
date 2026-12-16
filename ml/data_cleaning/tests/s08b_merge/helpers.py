"""Shared fixtures for the merge stage tests: small s08_materialize outputs written on disk."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ml.data_cleaning.common.categories import DETECTION_CLASSES
from ml.data_cleaning.s08_materialize.adapters.fingerprint import fingerprint
from ml.data_cleaning.s08_materialize.adapters.output_tree import MARKER
from ml.data_cleaning.s10_export.domain.data_yaml import render_data_yaml

from ..s08_materialize.helpers import noise_image

INDEX_COLUMNS = (["frame_id", "video_id", "split", "label_state", "box_count"]
                 + [f"n_{name}" for name in DETECTION_CLASSES]
                 + ["image_rel_path", "label_rel_path", "sha256", "phash"])
SPLITS = ("train", "val", "test")
POSITIVE_LABEL = "0 0.500000 0.500000 0.250000 0.250000\n"


def make_source(root: Path, prefix: str, seed: int, status: str = "pass",
                classes: tuple[str, ...] = DETECTION_CLASSES,
                splits: tuple[str, ...] = SPLITS) -> Path:
    """Write an s08 output under ``root/prefix``: per split, one positive and one empty frame.

    Frame ids are ``<prefix>_<split>_f0000{0,1}`` in video ``<prefix>_<split>``;
    every image is seeded noise (``seed`` onwards), so pHashes differ. ``splits``
    limits the splits written (e.g. ``("train",)`` for a train-only dataset).
    """
    out = root / prefix
    rows = []
    for split in splits:
        video = f"{prefix}_{split}"
        for n, positive in enumerate((True, False)):
            frame_id = f"{video}_f{n:05d}"
            image_rel = f"images/{split}/{frame_id}.jpg"
            label_rel = f"labels/{split}/{frame_id}.txt"
            noise_image(out / image_rel, seed)
            seed += 1
            (out / label_rel).parent.mkdir(parents=True, exist_ok=True)
            (out / label_rel).write_text(POSITIVE_LABEL if positive else "", encoding="utf-8")
            digest, value = fingerprint(out / image_rel)
            row = {"frame_id": frame_id, "video_id": video, "split": split,
                   "label_state": "positive" if positive else "empty",
                   "box_count": int(positive), "image_rel_path": image_rel,
                   "label_rel_path": label_rel, "sha256": digest, "phash": f"{value:016x}"}
            row.update({f"n_{name}": 0 for name in DETECTION_CLASSES})
            row["n_arma_de_fuego"] = int(positive)
            rows.append(row)
    write_index(out, rows)
    (out / MARKER).write_text("created by python -m ml.data_cleaning.s08_materialize\n",
                              encoding="utf-8")
    report = {"schema_version": 1, "mode": "materialize", "status": status,
              "classes": list(classes),
              "checks": [{"id": "group:video_id", "status": status, "message": "fixture",
                          "details": {}}]}
    (out / "leakage_report.json").write_text(json.dumps(report), encoding="utf-8")
    (out / "data.yaml").write_text(render_data_yaml(classes), encoding="utf-8")
    return out


def read_index(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_index(dataset: Path, rows: list[dict]) -> None:
    with (dataset / "materialized_index.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def snapshot(folder: Path) -> dict[str, bytes]:
    """Every file under ``folder`` (hidden ones included) with its bytes."""
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in sorted(folder.rglob("*")) if p.is_file()}
