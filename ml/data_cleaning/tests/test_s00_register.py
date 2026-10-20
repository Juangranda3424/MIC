"""Tests for stage 0 (s00_register). No real dataset or ffprobe needed."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning import s00_register as s00

DEFAULT_RE = s00.DEFAULT_NAME_REGEX


def fake_probe(path: Path, timeout: int = 30) -> dict:
    return {"fps": 30.0, "width": 640, "height": 480, "duration_s": 2.5, "codec": "h264"}


def failing_probe(path: Path, timeout: int = 30) -> dict | None:
    return None


def make_video(root: Path, category: str, vid: str, data: bytes, license_name=None) -> None:
    folder = root / category / vid
    folder.mkdir(parents=True)
    (folder / "video.mp4").write_bytes(data)
    if license_name is not None:
        import json

        (folder / "label.json").write_text(
            json.dumps({"licenses": [{"name": license_name}], "images": [{"width": 1, "height": 1}]})
        )


class ParseNameTest(unittest.TestCase):
    def test_match(self):
        r = s00.parse_name("PAH1_C1_P1_V1_HB_3", DEFAULT_RE)
        self.assertEqual(r["prefix"], "PAH1")
        self.assertEqual(r["camera_id"], "C1")
        self.assertEqual(r["location_id"], "P1")
        self.assertEqual(r["subject_id"], "V1")
        self.assertEqual(r["take"], "HB_3")

    def test_own_recording_convention(self):
        r = s00.parse_name("HG_C01_P003_V02_T004", DEFAULT_RE)
        self.assertEqual(r["prefix"], "HG")
        self.assertEqual(r["camera_id"], "C01")
        self.assertEqual(r["location_id"], "P003")
        self.assertEqual(r["subject_id"], "V02")
        self.assertEqual(r["take"], "T004")

    def test_no_match_returns_none(self):
        self.assertIsNone(s00.parse_name("random_video", DEFAULT_RE))


class ParseFpsTest(unittest.TestCase):
    def test_fraction(self):
        self.assertAlmostEqual(s00.parse_fps("30000/1001"), 29.97, places=2)

    def test_plain_and_invalid(self):
        self.assertEqual(s00.parse_fps("25"), 25.0)
        self.assertIsNone(s00.parse_fps("0/0"))
        self.assertIsNone(s00.parse_fps("abc"))
        self.assertIsNone(s00.parse_fps(None))


class BuildManifestTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "in"
        self.root.mkdir()
        self.addCleanup(self._tmp.cleanup)

    def build(self, probe=fake_probe):
        return s00.build_manifest(self.root, "public", DEFAULT_RE, probe=probe)

    def test_label_json_present_vs_absent(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a", "CC BY NC 3.0")
        make_video(self.root, "No_Gun", "PAH1_C1_P2_V1_NG_1", b"b")
        rows, stats = self.build()
        by_id = {r["video_id"]: r for r in rows}
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["license"], "CC BY NC 3.0")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["has_label_json"], "true")
        self.assertEqual(by_id["PAH1_C1_P2_V1_NG_1"]["license"], "")
        self.assertEqual(by_id["PAH1_C1_P2_V1_NG_1"]["has_label_json"], "false")
        self.assertEqual(stats["missing_license"], 1)
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["rel_path"], "Handgun/PAH1_C1_P1_V1_HB_1/video.mp4")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["category"], "Handgun")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["source"], "public")

    def test_duplicates_by_hash(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"same")
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_2", b"same")
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_3", b"other")
        rows, stats = self.build()
        by_id = {r["video_id"]: r for r in rows}
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["duplicate_of"], "")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_2"]["duplicate_of"], "PAH1_C1_P1_V1_HB_1")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_3"]["duplicate_of"], "")
        self.assertEqual(stats["duplicates"], 1)

    def test_deterministic_order(self):
        for vid in ("PAH1_C1_P3_V1_X_1", "PAH1_C1_P1_V1_X_1", "PAH1_C1_P2_V1_X_1"):
            make_video(self.root, "Handgun", vid, vid.encode())
        rows, _ = self.build()
        ids = [r["video_id"] for r in rows]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(rows, self.build()[0])

    def test_unparsed_name_blank_fields(self):
        make_video(self.root, "No_Gun", "weird_name", b"x")
        rows, stats = self.build()
        self.assertEqual(rows[0]["camera_id"], "")
        self.assertEqual(rows[0]["location_id"], "")
        self.assertEqual(rows[0]["subject_id"], "")
        self.assertEqual(stats["unparsed"], 1)

    def test_probe_failure_keeps_row(self):
        make_video(self.root, "No_Gun", "PAH1_C1_P1_V1_NG_1", b"x")
        rows, stats = self.build(probe=failing_probe)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["fps"], "")
        self.assertEqual(stats["probe_failures"], 1)

    def test_columns_fixed(self):
        make_video(self.root, "No_Gun", "PAH1_C1_P1_V1_NG_1", b"x")
        rows, _ = self.build()
        self.assertEqual(list(rows[0].keys()), s00.COLUMNS)


class MainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.root = self.base / "in"
        self.root.mkdir()
        self.addCleanup(self._tmp.cleanup)
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a", "CC BY NC 3.0")

    def test_refuses_output_inside_input(self):
        out = self.root / "manifest.csv"
        rc = s00.main(["--input", str(self.root), "--output", str(out)], probe=fake_probe)
        self.assertNotEqual(rc, 0)
        self.assertFalse(out.exists())

    def test_writes_csv(self):
        out = self.base / "out" / "manifest.csv"
        rc = s00.main(["--input", str(self.root), "--output", str(out)], probe=fake_probe)
        self.assertEqual(rc, 0)
        with out.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        self.assertEqual(list(rows[0].keys()), s00.COLUMNS)

    def test_strict_fails_without_consent(self):
        # license present but consent blank -> not (lacks license AND consent)
        out = self.base / "m.csv"
        self.assertEqual(
            s00.main(["--input", str(self.root), "--output", str(out), "--strict"], probe=fake_probe), 0
        )
        make_video(self.root, "No_Gun", "PAH1_C1_P1_V1_NG_1", b"b")  # no license, no consent
        self.assertNotEqual(
            s00.main(["--input", str(self.root), "--output", str(out), "--strict"], probe=fake_probe), 0
        )

    def test_strict_fails_on_probe_failure_and_duplicate(self):
        out = self.base / "m.csv"
        self.assertNotEqual(
            s00.main(["--input", str(self.root), "--output", str(out), "--strict"], probe=failing_probe), 0
        )
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_2", b"a", "CC BY NC 3.0")
        self.assertNotEqual(
            s00.main(["--input", str(self.root), "--output", str(out), "--strict"], probe=fake_probe), 0
        )


if __name__ == "__main__":
    unittest.main()
