"""Use-case and CLI tests: VOC labels beside each image (``mock_attack`` profile)."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.common.profile import load_profile
from ml.data_cleaning.s05_import_labels.adapters.voc_reader import find_voc_files, read_voc
from ml.data_cleaning.s05_import_labels.application.import_labels import build_meta, import_labels
from ml.data_cleaning.s05_import_labels.cli import main

from .helpers import (
    INDEX_COLUMNS, MANIFEST_COLUMNS, excluding_profile, index_row, onp_review, read_csv, voc_xml,
    write_csv,
)

SEG_A = "Cam1-From09-23-00To10-03-25_Segment_0_x264"
SEG_B = "Cam5-From10-00-00To10-10-00_Segment_1_x264"
FULL_HD = (1920, 1080)


def frames_manifest_row(video_id: str, rel_path: str = ".") -> dict:
    return {"video_id": video_id, "category": "arma_de_fuego", "rel_path": rel_path,
            "status": "accepted", "source_category": ""}


def hd_row(video_id: str, n: int, split: str = "train") -> dict:
    return index_row(video_id, n, split=split, width=FULL_HD[0], height=FULL_HD[1])


class VocImportTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.raw = Path(self._tmp.name) / "raw"
        self.raw.mkdir()
        self.write(SEG_A, 1, [("Knife", (10, 20, 40, 60)), ("Handgun", (100, 100, 130, 150))])
        self.write(SEG_A, 2, [])
        self.write(SEG_B, 1, [("Short_rifle", (1900, 1000, 1930, 1090))])  # past the frame edge
        self.manifest = [frames_manifest_row(SEG_A), frames_manifest_row(SEG_B)]

    def write(self, segment: str, n: int, objects, folder: Path | None = None) -> None:
        path = (folder or self.raw) / f"{segment}_frame_{n}.xml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(voc_xml(FULL_HD, objects))

    def run_import(self, index, manifest=None):
        return import_labels(index, manifest or self.manifest, self.raw,
                             load_profile("mock_attack"), read_voc, find_voc_files,
                             onp=onp_review(index))

    def test_states_classes_and_boxes(self):
        result = self.run_import([hd_row(SEG_A, 1), hd_row(SEG_A, 2), hd_row(SEG_B, 1, "val")])
        self.assertEqual(result.errors, [])
        self.assertEqual([(r["frame_id"], r["label_state"], r["box_count"], r["source"])
                          for r in result.frames],
                         [(f"{SEG_A}_f00001", "positive", "2", "voc:beside_image"),
                          (f"{SEG_A}_f00002", "empty", "0", "voc:beside_image"),
                          (f"{SEG_B}_f00001", "positive", "1", "voc:beside_image")])
        self.assertEqual([(b["frame_id"], b["class_name"], b["x_min"], b["y_min"], b["width"],
                           b["height"], b["source_annotation_id"], b["clipped"])
                          for b in result.boxes],
                         [(f"{SEG_A}_f00001", "cuchillo", "10.00", "20.00", "30.00", "40.00",
                           "0", "false"),
                          (f"{SEG_A}_f00001", "arma_de_fuego", "100.00", "100.00", "30.00",
                           "50.00", "1", "false"),
                          (f"{SEG_B}_f00001", "arma_de_fuego", "1900.00", "1000.00", "20.00",
                           "80.00", "0", "true")])
        self.assertEqual((result.label_files, result.scaled_frames, result.clipped), (3, 0, 1))

    def test_missing_xml_is_an_error(self):
        result = self.run_import([hd_row(SEG_A, 3)])
        self.assertEqual(result.frames[0]["label_state"], "missing_in_labels")
        self.assertEqual(len(result.errors), 1)
        self.assertIn(f"{SEG_A}_f00003", result.errors[0])
        self.assertIn("no xml", result.errors[0])
        self.assertEqual(result.boxes, [])

    def test_xml_looked_up_in_the_segment_folder(self):
        nested = self.raw / "part2"
        self.write(SEG_A, 1, [], folder=nested)  # same name, other folder, no boxes
        result = self.run_import([hd_row(SEG_A, 1)], [frames_manifest_row(SEG_A, "part2")])
        self.assertEqual(result.frames[0]["label_state"], "empty")

    def test_meta_labels_block(self):
        result = self.run_import([hd_row(SEG_A, 1)])
        meta = build_meta(result, load_profile("mock_attack"), "mock_v1", "2026-10-23T00:00:00Z")
        self.assertEqual(meta["labels"], {"format": "voc", "file_name": None,
                                          "frame_id_offset": 0,
                                          "coordinate_space": "declared_image_size"})
        self.assertEqual(meta["classes"], {"arma_de_fuego": 1, "cuchillo": 1})


class VocCliTest(unittest.TestCase):
    def test_cli_picks_the_voc_reader_from_the_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / "raw"
            raw.mkdir()
            (raw / f"{SEG_A}_frame_1.xml").write_text(voc_xml(FULL_HD, [("Knife", (1, 2, 3, 4))]))
            before = sorted(p.name for p in raw.iterdir())
            manifest, index, out = base / "manifest.csv", base / "index.csv", base / "labels"
            write_csv(manifest, MANIFEST_COLUMNS, [frames_manifest_row(SEG_A)])
            write_csv(index, INDEX_COLUMNS, [hd_row(SEG_A, 1)])
            stdout = StringIO()
            with redirect_stdout(stdout), redirect_stderr(StringIO()):
                code = main(["--input", str(raw), "--profile", "mock_attack", "--manifest",
                             str(manifest), "--index", str(index), "--output-dir", str(out),
                             "--version", "mock_v1"])
            self.assertEqual(code, 0)
            _, boxes = read_csv(out / "mock_v1" / "boxes.csv")
            self.assertEqual([b["class_name"] for b in boxes], ["cuchillo"])
            meta = json.loads((out / "mock_v1" / "meta.json").read_text())
            self.assertEqual(meta["profile"], "mock_attack")
            self.assertIn("cuchillo 1", stdout.getvalue())
            self.assertEqual(sorted(p.name for p in raw.iterdir()), before)


class VocExclusionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, frame: int, objects) -> None:
        path = self.root / f"{SEG_A}_frame_{frame}.xml"
        path.write_text(voc_xml((1920, 1080), objects), encoding="utf-8")

    def test_only_frames_with_a_short_rifle_are_excluded(self):
        box = (10, 10, 60, 60)
        self.write(1, [("Handgun", box), ("Short_rifle", box)])
        self.write(2, [("Short_rifle", box)])
        self.write(3, [("Handgun", box)])
        self.write(4, [])
        index = [index_row(SEG_A, n, width=1920, height=1080) for n in range(1, 5)]
        result = import_labels(index, [frames_manifest_row(SEG_A)], self.root,
                               excluding_profile("mock_attack"), read_voc, find_voc_files,
                               onp_review(index))
        self.assertEqual([r["label_state"] for r in result.frames],
                         ["excluded", "excluded", "positive", "empty"])
        self.assertEqual([b["original_class"] for b in result.boxes], ["Handgun"])
        self.assertEqual(result.errors, [])


if __name__ == "__main__":
    unittest.main()
