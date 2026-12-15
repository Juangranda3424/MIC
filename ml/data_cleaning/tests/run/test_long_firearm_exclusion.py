"""Acceptance: with the shipped profiles no long firearm data reaches the dataset.

Runs the real stage CLIs (image sequences, so no ffmpeg is needed) from the
raw images to the materialized tree.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.common.csv_io import read_table
from ml.data_cleaning.s00_register.application.build_manifest import build_manifest
from ml.data_cleaning.s00_register.cli import main as register
from ml.data_cleaning.s00_split.cli import main as split
from ml.data_cleaning.s01_extract.cli import main as extract
from ml.data_cleaning.s05_import_labels.cli import main as import_labels
from ml.data_cleaning.s07_quality.cli import main as quality
from ml.data_cleaning.s08_materialize.cli import main as materialize

from ..s00_register.helpers import fake_probe, make_video
from ..s05_import_labels.helpers import voc_xml, write_review
from ..s08_materialize.helpers import noise_image

SIZE = (640, 480)
BOX = (100, 100, 200, 200)
# segment per split (the camera view is the group key)
SEGMENTS = {
    "train": "Cam5-From09-00-00To09-10-00_Segment_0_x264",
    "val": "Cam1-From09-00-00To09-10-00_Segment_0_x264",
    "test": "Cam7-From09-00-00To09-10-00_Segment_0_x264",
}
# frame number -> box labels: handgun, handgun + long gun, long gun, no box
FRAMES = {1: ["Handgun"], 2: ["Handgun", "Short_rifle"], 3: ["Short_rifle"], 4: []}


class MockAttackExclusionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.raw = self.base / "raw"
        seed = 0
        for segment in SEGMENTS.values():
            for number, names in FRAMES.items():
                seed += 1
                stem = f"{segment}_frame_{number}"
                noise_image(self.raw / f"{stem}.jpg", seed, SIZE)
                (self.raw / f"{stem}.xml").write_text(
                    voc_xml(SIZE, [(name, BOX) for name in names]), encoding="utf-8")

    def run_stage(self, main, *argv) -> str:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([str(a) for a in argv])
        self.assertEqual(code, 0, err.getvalue() + out.getvalue())
        return out.getvalue()

    def test_only_frames_without_long_firearm_boxes_are_materialized(self):
        base, raw = self.base, self.raw
        manifest, assignment = base / "manifest.csv", base / "assignment.csv"
        frames_dir, index = base / "frames", base / "frames_index.csv"
        groups = base / "groups.json"
        groups.write_text(json.dumps({"group_key": "location_id", "groups": {
            "train": ["Cam5"], "val": ["Cam1"], "test": ["Cam7"]}}), encoding="utf-8")
        profile = ("--profile", "mock_attack")
        self.run_stage(register, "--input", raw, "--output", manifest, *profile)
        self.run_stage(split, "--manifest", manifest, "--config", groups,
                       "--output", assignment)
        self.run_stage(extract, "--input", raw, "--manifest", manifest, "--assignment",
                       assignment, "--frames-dir", frames_dir, "--index", index, *profile)
        rows = read_table(index)[1]
        review = write_review(base / "review", rows)
        out = self.run_stage(import_labels, "--input", raw, "--manifest", manifest,
                             "--index", index, "--reviewed-onp", review,
                             "--output-dir", base / "labels", *profile)
        self.assertIn("excluded: 6 frames in 3 videos (long_firearm 6; labels Short_rifle 6)",
                      out)
        common = ("--index", index, "--frames-dir", frames_dir, "--labels-dir",
                  base / "labels" / "v1", "--manifest", manifest, "--assignment", assignment)
        self.assertIn("excluded frames: 6",
                      self.run_stage(quality, *common, "--output-dir", base / "reports"))
        dataset = base / "processed"
        self.assertIn("excluded: 6 frames (long_firearm 6)",
                      self.run_stage(materialize, *common, "--output", dataset))
        images = sorted(p.stem for p in (dataset / "images").rglob("*.jpg"))
        expected = sorted(f"{segment}_f{n:05d}" for segment in SEGMENTS.values()
                          for n in (1, 4))
        self.assertEqual(len(images), 6)
        self.assertEqual([i.rsplit("_f", 1)[0] for i in images],
                         [e.rsplit("_f", 1)[0] for e in expected])
        self.assertEqual({int(i.rsplit("_f", 1)[1]) for i in images}, {1, 4})
        self.assertEqual(sorted(p.stem for p in (dataset / "labels").rglob("*.txt")), images)


class LongFirearmVideoTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        for number, folder in enumerate(("Handgun", "Machine_Gun", "Short_rifle", "No_Gun")):
            make_video(self.root, folder, f"X{number}_C1_P1_V1_HB_1", folder.encode(), "x")

    def statuses(self, **options) -> dict:
        rows, _ = build_manifest(self.root, "public", r"^X\d_(?P<camera>C\d)_(?P<location>P\d)_"
                                 r"(?P<subject>V\d)_.+$", probe=fake_probe, **options)
        return {r["source_category"]: (r["status"], r["exclusion_reason"]) for r in rows}

    def test_long_firearm_folders_are_excluded_by_default_and_by_the_uclm_profile(self):
        from ml.data_cleaning.common.profile import load_profile

        for options in ({}, {"profile": load_profile("uclm")}):
            statuses = self.statuses(**options)
            for folder in ("Machine_Gun", "Short_rifle"):
                self.assertEqual(statuses[folder], ("excluded", "long_firearm"), folder)
            for folder in ("Handgun", "No_Gun"):
                self.assertEqual(statuses[folder], ("accepted", ""), folder)


if __name__ == "__main__":
    unittest.main()
