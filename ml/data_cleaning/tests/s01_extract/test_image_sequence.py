"""Extract tests for image-sequence input (profile ``input_kind: frames``): no ffmpeg."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from PIL import Image

from ml.data_cleaning.common.profile import FramesSpec, load_profile
from ml.data_cleaning.s01_extract.adapters.ffmpeg_extractor import FfmpegExtractor
from ml.data_cleaning.s01_extract.adapters.image_sequence import ImageSequenceExtractor
from ml.data_cleaning.s01_extract.application.extract_frames import INDEX_COLUMNS
from ml.data_cleaning.s01_extract.cli import main, make_extractor, parse_args
from ml.data_cleaning.s01_extract.ports import ExtractionFailed

FRAME_REGEX = r"^(?P<segment>.+)_frame_(?P<frame>\d+)$"
SPEC = FramesSpec(file_regex=FRAME_REGEX, image_extensions=(".jpg",), fps=2)


def write_image(path: Path, value: int, width: int = 16, height: int = 12) -> Path:
    """Write a small gray JPEG; equal ``value`` gives byte-identical files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = np.indices((height, width))
    gray = ((rows * 11 + cols * 5 + value * 41) % 200 + 30).astype(np.uint8)
    Image.fromarray(gray).save(path, quality=95)
    return path


def snapshot(root: Path) -> dict:
    """Return ``{relative path: bytes}`` of every file under ``root``."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file()}


class _RawCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.raw = self.base / "raw images"
        # Segment A: frames 1, 2 (identical to 1), 4 (gap at 3); segment B: frame 3 only.
        write_image(self.raw / "segA_frame_1.jpg", 1)
        write_image(self.raw / "segA_frame_2.jpg", 1)
        write_image(self.raw / "segA_frame_4.jpg", 4)
        write_image(self.raw / "segB_frame_3.jpg", 9)
        write_image(self.raw / "segA_frame_x.jpg", 5)  # not a frame name: ignored
        for path in list(self.raw.glob("*.jpg")):
            path.with_suffix(".xml").write_text("<annotation/>")
        self.before = snapshot(self.raw)


class ImageSequenceExtractorTest(_RawCase):
    def test_copies_segment_images_named_by_frame_number(self):
        out = self.base / "frames" / "segA"
        frames = ImageSequenceExtractor(SPEC)(self.raw, out, "segA", 1, 2)
        self.assertEqual([f.source_frame for f in frames], [1, 2, 4])
        self.assertEqual([f.path.name for f in frames],
                         ["segA_f00001.jpg", "segA_f00002.jpg", "segA_f00004.jpg"])
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["segA_f00001.jpg", "segA_f00002.jpg", "segA_f00004.jpg"])
        self.assertEqual(frames[2].path.read_bytes(), (self.raw / "segA_frame_4.jpg").read_bytes())
        self.assertEqual(snapshot(self.raw), self.before)
        # A copy, not a link: writing the frame never reaches the raw image.
        frames[0].path.write_bytes(b"changed")
        self.assertEqual(snapshot(self.raw), self.before)

    def test_step_keeps_every_step_th_available_image(self):
        frames = ImageSequenceExtractor(SPEC)(self.raw, self.base / "f" / "segA", "segA", 2, 2)
        self.assertEqual([f.source_frame for f in frames], [1, 4])

    def test_frame_numbers_sort_numerically(self):
        write_image(self.raw / "segA_frame_10.jpg", 10)
        frames = ImageSequenceExtractor(SPEC)(self.raw, self.base / "f" / "segA", "segA", 1, 2)
        self.assertEqual([f.source_frame for f in frames], [1, 2, 4, 10])

    def test_unknown_segment_or_missing_folder_fails(self):
        extractor = ImageSequenceExtractor(SPEC)
        with self.assertRaises(ExtractionFailed):
            extractor(self.raw, self.base / "f" / "segZ", "segZ", 1, 2)
        with self.assertRaises(ExtractionFailed):
            extractor(self.base / "missing", self.base / "f" / "segA", "segA", 1, 2)

    def test_reads_directories(self):
        self.assertTrue(ImageSequenceExtractor(SPEC).source_is_dir)
        self.assertFalse(getattr(FfmpegExtractor(), "source_is_dir", False))


class ProfileOptionTest(unittest.TestCase):
    def test_default_profile_is_uclm_with_ffmpeg(self):
        args = parse_args(["--input", "x"])
        self.assertEqual(args.profile, "uclm")
        self.assertIsInstance(make_extractor(load_profile("uclm")), FfmpegExtractor)

    def test_help_mentions_profile(self):
        out = StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit):
            parse_args(["--help"])
        self.assertIn("--profile", out.getvalue())
        self.assertIn("input_kind", out.getvalue())


class FramesCliTest(_RawCase):
    def setUp(self):
        super().setUp()
        self.manifest = self.base / "manifest.csv"
        self.assignment = self.base / "split_assignment.csv"
        self.config = self.base / "extract_config.json"
        self.config.write_text(json.dumps({"fps": 2.0}))
        self.frames_dir = self.base / "frames"
        self.index = self.base / "out" / "frames_index.csv"
        self.profile = self.base / "frames_demo.json"
        data = load_profile("uclm").to_dict()
        data.update(name="frames_demo", labels=None, input_kind="frames",
                    frames={"file_regex": FRAME_REGEX, "image_extensions": [".jpg"], "fps": 2})
        self.profile.write_text(json.dumps(data))
        self.write_csv(self.manifest, ["video_id", "rel_path", "fps", "status"],
                       [{"video_id": v, "rel_path": ".", "fps": "2.0", "status": "accepted"}
                        for v in ("segA", "segB")])
        self.write_csv(self.assignment,
                       ["video_id", "category", "location_id", "camera_id", "split"],
                       [{"video_id": v, "category": "sin_objeto", "location_id": "",
                         "camera_id": "Cam1", "split": "train"} for v in ("segA", "segB")])

    @staticmethod
    def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def run_main(self, *extra) -> int:
        argv = ["--input", str(self.raw), "--manifest", str(self.manifest),
                "--assignment", str(self.assignment), "--config", str(self.config),
                "--frames-dir", str(self.frames_dir), "--index", str(self.index), *extra]
        self.stdout, self.stderr = StringIO(), StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return main(argv)

    def test_extracts_segments_from_images(self):
        self.assertEqual(self.run_main("--profile", str(self.profile)), 0, self.stderr.getvalue())
        with self.index.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(list(rows[0].keys()), INDEX_COLUMNS)
        got = [(r["frame_id"], r["video_id"], r["source_frame"], r["t_s"], r["rel_path"])
               for r in rows]
        self.assertEqual(got, [
            ("segA_f00001", "segA", "1", "0.500", "segA/segA_f00001.jpg"),
            ("segA_f00002", "segA", "2", "1.000", "segA/segA_f00002.jpg"),
            ("segA_f00004", "segA", "4", "2.000", "segA/segA_f00004.jpg"),
            ("segB_f00003", "segB", "3", "1.500", "segB/segB_f00003.jpg"),
        ])
        self.assertEqual([(r["width"], r["height"]) for r in rows], [("16", "12")] * 4)
        # diff_prev compares with the previous available frame of the same segment.
        self.assertEqual([r["diff_prev"] for r in rows][0], "")
        self.assertEqual(rows[1]["diff_prev"], "0.000")
        self.assertEqual((rows[1]["status"], rows[1]["discard_reason"]), ("discarded", "frozen"))
        self.assertNotEqual(rows[2]["diff_prev"], "")
        self.assertEqual(rows[2]["status"], "kept")
        self.assertEqual(rows[3]["diff_prev"], "")
        for row in rows:
            self.assertTrue((self.frames_dir / row["rel_path"]).is_file())
            self.assertNotEqual(row["sharpness"], "")
        self.assertIn("frames: 4 (kept 3, discarded 1)", self.stdout.getvalue())
        self.assertEqual(snapshot(self.raw), self.before)

    def test_invalid_profile_exits_two(self):
        self.assertEqual(self.run_main("--profile", str(self.base / "missing.json")), 2)
        self.assertIn("ERROR:", self.stderr.getvalue())
        self.assertFalse(self.index.exists())

    def test_video_profile_on_an_image_folder_reports_missing_video(self):
        self.assertEqual(self.run_main("--profile", "uclm"), 1)
        self.assertIn("segA: video file not found: .", self.stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
