"""Shared fixtures for the export stage tests: a small materialized dataset on disk."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

from PIL import Image

from ml.data_cleaning.s08_materialize.adapters.output_tree import MARKER

INDEX_COLUMNS = ["frame_id", "video_id", "split", "label_state", "box_count",
                 "n_arma_de_fuego", "n_cuchillo", "n_objeto_no_peligroso", "image_rel_path",
                 "label_rel_path", "sha256", "phash"]

CARD = {
    "title": "Test dataset",
    "version": "v1",
    "sources": [{"name": "Source A", "url_or_reference": "https://example.org/a",
                 "license": "CC BY-NC 3.0", "notes": "public"}],
    "consent": None,
    "intended_use": "Research on weapon detection.",
    "out_of_scope_use": "Surveillance of real people.",
    "authors": "TODO",
    "contact": "TODO",
    "anonymized": False,
    "known_limitations": ["Single subject."],
}

# split -> (frame_id, video_id, label_state, label text)
FRAMES = {
    "train": [("G1_f0", "G1", "positive", "0 0.500000 0.500000 0.250000 0.250000\n"),
              ("N1_f0", "N1", "negative", "")],
    "val": [("G2_f0", "G2", "positive", "0 0.400000 0.400000 0.100000 0.200000\n"),
            ("E2_f0", "G2", "empty", "")],
    "test": [("G3_f0", "G3", "positive", "0 0.600000 0.600000 0.100000 0.100000\n"),
             ("N3_f0", "N3", "negative", "")],
}

LEAKAGE = {"schema_version": 1, "status": "warn",
           "config": {"blocking_group_keys": ["video_id", "location_id"],
                      "warning_group_keys": ["subject_id", "camera_id"],
                      "near_duplicate_max_hamming": 4},
           "inputs": {"redundancy": None},
           "checks": [{"id": "group:video_id", "status": "pass", "message": "ok"},
                      {"id": "group:subject_id", "status": "warn", "message": "V1 in all"}]}

MANIFEST_COLUMNS = ["video_id", "camera_id", "location_id", "subject_id", "fps", "width",
                    "height"]


def write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class Materialized:
    """A dataset folder as ``s08_materialize`` writes it (marker, report, index, tree)."""

    def __init__(self, base: Path):
        self.base = base
        self.dir = base / "processed" / "ds"
        self.card = write_json(base / "card.json", copy.deepcopy(CARD))
        rows = []
        for split, frames in FRAMES.items():
            for frame_id, video_id, state, text in frames:
                image = self.dir / "images" / split / f"{frame_id}.jpg"
                image.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 24), (40, 80, 120)).save(image)
                label = self.dir / "labels" / split / f"{frame_id}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text(text, encoding="utf-8")
                gun = "1" if state == "positive" else "0"
                rows.append({"frame_id": frame_id, "video_id": video_id, "split": split,
                             "label_state": state, "box_count": gun, "n_arma_de_fuego": gun,
                             "n_cuchillo": "0", "n_objeto_no_peligroso": "0",
                             "image_rel_path": f"images/{split}/{frame_id}.jpg",
                             "label_rel_path": f"labels/{split}/{frame_id}.txt",
                             "sha256": "0" * 64, "phash": "0" * 16})
        with (self.dir / "materialized_index.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        (self.dir / MARKER).write_text("created by test\n", encoding="utf-8")
        write_json(self.dir / "leakage_report.json", copy.deepcopy(LEAKAGE))
        self.manifest = base / "manifest.csv"
        with self.manifest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            for video, camera in (("G1", "C1"), ("N1", "C1"), ("G2", "C2"), ("G3", "C1"),
                                  ("N3", "C1"), ("UNUSED", "C9")):
                writer.writerow({"video_id": video, "camera_id": camera, "location_id": "P1",
                                 "subject_id": "V1", "fps": "25.0", "width": "640",
                                 "height": "480"})

    def files(self) -> dict[str, bytes]:
        """Every file under the dataset dir (relative path -> bytes)."""
        return {str(p.relative_to(self.dir)): p.read_bytes()
                for p in sorted(self.dir.rglob("*")) if p.is_file()}


# Merged fixture: frame -> source dataset name (the s08b_merge `dataset` column).
MERGED_SOURCE = {"G1_f0": "a", "N1_f0": "a", "G3_f0": "a", "G2_f0": "b", "E2_f0": "b",
                 "N3_f0": "b"}


def _source_checks(status: str) -> list[dict]:
    return [{"id": "group:video_id", "status": "pass", "message": "ok"},
            {"id": "group:camera_id", "status": status, "message": f"camera {status}"}]


class Merged(Materialized):
    """A dataset folder as ``s08b_merge`` writes it, plus its two source folders.

    Source ``a`` records its profile in the labels ``meta.json`` its leakage
    report points to; source ``b`` only in its ``export_meta.json``.
    """

    def __init__(self, base: Path):
        super().__init__(base)
        index = self.dir / "materialized_index.csv"
        with index.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        with index.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["dataset", *INDEX_COLUMNS])
            writer.writeheader()
            writer.writerows({"dataset": MERGED_SOURCE[r["frame_id"]], **r} for r in rows)
        self.sources = {"a": base / "sources" / "a_v1", "b": base / "sources" / "b_v1"}
        labels_a = write_json(base / "labels_a" / "meta.json", {"version": "v1", "profile": "pa"})
        write_json(self.sources["a"] / "leakage_report.json",
                   {"status": "warn", "inputs": {"labels_dir": str(labels_a.parent)}})
        write_json(self.sources["b"] / "leakage_report.json", {"status": "pass", "inputs": {}})
        write_json(self.sources["b"] / "export_meta.json", {"profile": "pb"})
        for folder in self.sources.values():
            (folder / "DATASET_CARD.md").write_text("# source card\n", encoding="utf-8")
        self.config = write_json(base / "materialize_config.json", {"seed": 42})
        write_json(self.dir / "leakage_report.json", {
            "schema_version": 1, "mode": "merge", "status": "warn",
            "inputs": {"sources": {name: str(path) for name, path in self.sources.items()},
                       "config": str(self.config)},
            "config": {"blocking_group_keys": ["video_id"], "warning_group_keys": [],
                       "near_duplicate_max_hamming": 4},
            "checks": [{"id": "group:video_id", "status": "pass", "message": "combined ok"}],
            "datasets": {
                "a": {"path": str(self.sources["a"]), "status": "warn", "frames": 3,
                      "checks": _source_checks("warn")},
                "b": {"path": str(self.sources["b"]), "status": "pass", "frames": 3,
                      "checks": _source_checks("pass")}},
            "link": {"requested": "hardlink", "hardlink": 6, "copy": 0},
            "output": str(self.dir)})
        (self.dir / MARKER).write_text("created by python -m ml.data_cleaning.s08b_merge\n",
                                       encoding="utf-8")


def metrics(warnings: int, detail: str) -> dict:
    """A minimal s07_quality ``metrics.json``."""
    return {"gate_summary": {"total": 1, "passed": 1 - warnings, "warnings": warnings,
                             "blocking_failed": 0},
            "gates": [{"id": "tiny_boxes", "severity": "warning",
                       "status": "warn" if warnings else "pass", "detail": detail}],
            "inputs": {}, "process": {}}
