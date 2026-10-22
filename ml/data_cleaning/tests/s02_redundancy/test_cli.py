"""CLI and adapter tests: real image files, event windows CSV, output CSV and exit codes."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from PIL import Image

from ml.data_cleaning.s02_redundancy.adapters.event_windows import read_event_windows
from ml.data_cleaning.s02_redundancy.adapters.image_features import load_features
from ml.data_cleaning.s02_redundancy.application.find_redundancy import OUTPUT_COLUMNS
from ml.data_cleaning.s02_redundancy.cli import main

from .helpers import INDEX_COLUMNS, index_row, read_csv, scene, write_csv


def save_image(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).resize((64, 48)).save(path, "JPEG", quality=95)


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)

    def test_load_features_shapes(self):
        path = self.base / "a.jpg"
        save_image(path, scene(1))
        hash_input, thumb = load_features(path, 16)
        self.assertEqual(hash_input.shape, (32, 32))
        self.assertEqual(thumb.shape, (16, 16))
        self.assertEqual(thumb.dtype, np.float32)

    def test_load_features_unreadable_raises_oserror(self):
        bad = self.base / "bad.jpg"
        bad.write_bytes(b"not an image")
        for path in (bad, self.base / "missing.jpg"):
            with self.subTest(path=path.name), self.assertRaises(OSError):
                load_features(path, 16)

    def test_read_event_windows(self):
        path = self.base / "event_windows.csv"
        path.write_text("video_id,start_s,end_s\nv1,1.5,2\nv1, 0 ,0.5\nv2,3,3\n")
        self.assertEqual(read_event_windows(path),
                         {"v1": [(0.0, 0.5), (1.5, 2.0)], "v2": [(3.0, 3.0)]})

    def test_read_event_windows_rejects_bad_rows(self):
        cases = ["video_id,start\nv1,1\n", "video_id,start_s,end_s\nv1,2,1\n",
                 "video_id,start_s,end_s\nv1,a,1\n", "video_id,start_s,end_s\n,0,1\n",
                 "video_id,start_s,end_s\nv1,-1,1\n"]
        for text in cases:
            path = self.base / "w.csv"
            path.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_event_windows(path)


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.frames = self.base / "frames"
        self.index = self.base / "frames_index.csv"
        self.output = self.base / "out" / "redundancy_index.csv"
        self.config = self.base / "redundancy_config.json"
        self.config.write_text(json.dumps({"max_hamming": 4, "max_mse": 25.0,
                                           "thumb_size": 32, "apply": False}))
        rows = [index_row(f"v1_f{i}", "v1", i, sharpness=float(i)) for i in range(3)]
        rows.append(index_row("v1_f3", "v1", 3))
        write_csv(self.index, INDEX_COLUMNS, rows)
        for i, seed in enumerate((1, 1, 1, 7)):
            save_image(self.frames / "v1" / f"v1_f{i}.jpg", scene(seed, 64))

    def run_main(self, *extra) -> int:
        argv = ["--index", str(self.index), "--frames-dir", str(self.frames),
                "--config", str(self.config), "--output", str(self.output), *extra]
        self.stdout, self.stderr = StringIO(), StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return main(argv)

    def test_writes_index_and_summary(self):
        self.assertEqual(self.run_main(), 0)
        rows = read_csv(self.output)
        self.assertEqual(list(rows[0]), OUTPUT_COLUMNS)
        self.assertEqual([r["group_id"] for r in rows],
                         ["v1_g0000", "v1_g0000", "v1_g0000", "v1_g0001"])
        self.assertEqual([r["redundant"] for r in rows], ["true", "true", "false", "false"])
        self.assertIn("2 redundant (50.0%)", self.stdout.getvalue())
        self.assertIn("event windows: none provided", self.stdout.getvalue())

    def test_event_windows_option(self):
        windows = self.base / "event_windows.csv"
        windows.write_text("video_id,start_s,end_s\nv1,0,0.01\n")
        self.assertEqual(self.run_main("--event-windows", str(windows)), 0)
        rows = read_csv(self.output)
        self.assertEqual([r["in_event_window"] for r in rows], ["true", "false", "false", "false"])
        self.assertEqual([r["redundant"] for r in rows], ["false", "true", "false", "false"])

    def test_unreadable_frame_exits_one_with_output(self):
        (self.frames / "v1" / "v1_f1.jpg").write_bytes(b"broken")
        self.assertEqual(self.run_main(), 1)
        self.assertEqual(len(read_csv(self.output)), 4)
        self.assertIn("v1_f1", self.stderr.getvalue())

    def test_invalid_config_exits_one(self):
        self.config.write_text(json.dumps({"max_hamming": 99}))
        self.assertEqual(self.run_main(), 1)
        self.assertFalse(self.output.exists())

    def test_invalid_inputs_exit_two(self):
        cases = {
            "missing index": lambda: self.index.unlink(),
            "missing column": lambda: write_csv(self.index, ["frame_id", "video_id"], []),
            "bad json": lambda: self.config.write_text("{"),
        }
        for name, breaker in cases.items():
            with self.subTest(name):
                self.setUp()  # fresh fixture per case
                breaker()
                self.assertEqual(self.run_main(), 2)
                self.assertFalse(self.output.exists())

    def test_bad_or_missing_event_windows_exit_two(self):
        bad = self.base / "bad.csv"
        bad.write_text("video_id,start_s,end_s\nv1,2,1\n")
        for path in (bad, self.base / "missing.csv"):
            with self.subTest(path=path.name):
                self.assertEqual(self.run_main("--event-windows", str(path)), 2)
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
