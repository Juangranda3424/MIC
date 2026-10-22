"""Adapter tests: ffmpeg extractor (integration), image loader, CSV and JSON I/O."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ml.data_cleaning.s01_extract.adapters.csv_io import read_rows, write_index
from ml.data_cleaning.s01_extract.adapters.ffmpeg_extractor import FfmpegExtractor
from ml.data_cleaning.s01_extract.adapters.image_loader import load_gray
from ml.data_cleaning.s01_extract.adapters.json_config import load_config
from ml.data_cleaning.s01_extract.domain.errors import ExtractError
from ml.data_cleaning.s01_extract.ports import ExtractionFailed


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class FfmpegExtractorTest(TempDirTest):
    def make_video(self) -> Path:
        """Write a 1 s, 10 fps, 64x48 synthetic video (10 frames)."""
        video = self.base / "in" / "video.mp4"
        video.parent.mkdir()
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
                        "-i", "testsrc=size=64x48:rate=10", "-t", "1", "-pix_fmt", "yuv420p",
                        str(video)], check=True)
        return video

    def test_extracts_every_step_th_frame_named_by_source_frame(self):
        out_dir = self.base / "frames" / "vid"
        records = FfmpegExtractor()(self.make_video(), out_dir, "vid", 3, 2)
        self.assertEqual([r.source_frame for r in records], [0, 3, 6, 9])
        self.assertEqual([r.path.name for r in records],
                         ["vid_f00000.jpg", "vid_f00003.jpg", "vid_f00006.jpg", "vid_f00009.jpg"])
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()),
                         [r.path.name for r in records])
        self.assertEqual(load_gray(records[0].path).shape, (48, 64))

    def test_undecodable_video_raises_and_leaves_no_temp_files(self):
        video = self.base / "broken.mp4"
        video.write_bytes(b"not a video")
        out_dir = self.base / "frames" / "broken"
        with self.assertRaises(ExtractionFailed):
            FfmpegExtractor()(video, out_dir, "broken", 1, 2)
        self.assertEqual(list(out_dir.iterdir()), [])

    def test_missing_binary_raises_extraction_failed(self):
        with self.assertRaises(ExtractionFailed):
            FfmpegExtractor(binary="ffmpeg-does-not-exist")(
                self.base / "x.mp4", self.base / "out", "x", 1, 2)


class ImageLoaderTest(TempDirTest):
    def test_loads_color_image_as_gray_uint8(self):
        path = self.base / "img.jpg"
        Image.new("RGB", (5, 4), (255, 255, 255)).save(path)
        gray = load_gray(path)
        self.assertEqual((gray.shape, gray.dtype), ((4, 5), np.uint8))
        self.assertGreater(int(gray.min()), 250)

    def test_unreadable_file_raises_oserror(self):
        path = self.base / "bad.jpg"
        path.write_bytes(b"garbage")
        with self.assertRaises(OSError):
            load_gray(path)

    def test_truncated_jpeg_raises_oserror(self):
        path = self.base / "cut.jpg"
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)).save(
            path, quality=95)
        path.write_bytes(path.read_bytes()[:400])
        with self.assertRaises(OSError):
            load_gray(path)


class CsvJsonTest(TempDirTest):
    def test_read_rows_requires_columns(self):
        path = self.base / "m.csv"
        path.write_text("video_id,split\nA,train\n")
        self.assertEqual(read_rows(path, ["video_id"], "assignment"),
                         [{"video_id": "A", "split": "train"}])
        with self.assertRaisesRegex(ValueError, "assignment is missing columns: fps"):
            read_rows(path, ["video_id", "fps"], "assignment")

    def test_write_index_uses_given_columns_and_lf(self):
        path = self.base / "deep" / "index.csv"
        write_index([{"a": 1, "b": ""}], path, ["a", "b"])
        self.assertEqual(path.read_text(newline=""), "a,b\n1,\n")

    def test_load_config_validates(self):
        path = self.base / "c.json"
        path.write_text(json.dumps({"fps": 5}))
        self.assertEqual(load_config(path).fps, 5.0)
        path.write_text(json.dumps({"fps": 0}))
        with self.assertRaises(ExtractError):
            load_config(path)


if __name__ == "__main__":
    unittest.main()
