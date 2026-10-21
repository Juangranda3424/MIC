"""CLI tests: file I/O, output guards and exit codes (fake extractor and loader)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s01_extract.application.extract_frames import INDEX_COLUMNS
from ml.data_cleaning.s01_extract.cli import main
from ml.data_cleaning.s01_extract.ports import ExtractionFailed

from .helpers import (
    ASSIGNMENT_COLUMNS, MANIFEST_COLUMNS, FakeVideos, assignment_row, checkerboard, flat,
    manifest_row,
)

BRIGHT = checkerboard(40, 200)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class MainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.input_root = self.base / "raw videos"
        self.manifest = self.base / "manifest.csv"
        self.assignment = self.base / "split_assignment.csv"
        self.config = self.base / "extract_config.json"
        self.frames_dir = self.base / "frames"
        self.index = self.base / "out" / "frames_index.csv"
        self.config.write_text(json.dumps({"fps": 2.0}))
        self.videos("A", "B")
        self.fakes = FakeVideos({"A": [BRIGHT, BRIGHT], "B": [BRIGHT, flat(0)]})
        self.stdout = StringIO()
        self.stderr = StringIO()

    def videos(self, *video_ids):
        for video_id in video_ids:
            video = self.input_root / video_id / "video.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"video")
        write_csv(self.manifest, MANIFEST_COLUMNS, [manifest_row(v) for v in video_ids])
        write_csv(self.assignment, ASSIGNMENT_COLUMNS,
                  [assignment_row(v, "test" if v == "B" else "train") for v in video_ids])

    def run_main(self, *extra, frames_dir=None) -> int:
        argv = ["--input", str(self.input_root), "--manifest", str(self.manifest),
                "--assignment", str(self.assignment), "--config", str(self.config),
                "--frames-dir", str(frames_dir or self.frames_dir), "--index", str(self.index),
                *extra]
        self.stdout, self.stderr = StringIO(), StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return main(argv, extractor=self.fakes.extract, loader=self.fakes.load)

    def read_index(self) -> list[dict]:
        with self.index.open(newline="") as fh:
            return list(csv.DictReader(fh))

    def test_writes_index_with_all_frames_and_summary(self):
        self.assertEqual(self.run_main(), 0)
        rows = self.read_index()
        self.assertEqual(list(rows[0].keys()), INDEX_COLUMNS)
        self.assertEqual([r["frame_id"] for r in rows],
                         ["A_f00000", "A_f00005", "B_f00000", "B_f00005"])
        self.assertEqual([r["discard_reason"] for r in rows], ["", "frozen", "", "black"])
        self.assertEqual(rows[0]["diff_prev"], "")
        self.assertEqual(rows[2]["split"], "test")
        for row in rows:  # flag, don't delete: discarded files stay on disk
            self.assertTrue((self.frames_dir / row["rel_path"]).is_file())
        out = self.stdout.getvalue()
        self.assertIn("frames: 4 (kept 2, discarded 2)", out)
        self.assertIn("test: 2 frames (1 kept)", out)
        self.assertNotIn("\r\n", self.index.read_text(newline=""))

    def test_failing_video_exits_one_but_writes_the_rest(self):
        self.fakes.frames["A"] = ExtractionFailed("decoder error")
        self.assertEqual(self.run_main(), 1)
        self.assertEqual({r["video_id"] for r in self.read_index()}, {"B"})
        self.assertIn("decoder error", self.stderr.getvalue())

    def test_limit_processes_first_videos_only(self):
        self.assertEqual(self.run_main("--limit", "1"), 0)
        self.assertEqual({r["video_id"] for r in self.read_index()}, {"A"})

    def test_existing_frames_dir_needs_overwrite(self):
        self.assertEqual(self.run_main(), 0)
        stale = self.frames_dir / "A" / "stale.jpg"
        stale.write_bytes(b"old")
        self.assertEqual(self.run_main(), 2)
        self.assertTrue(stale.exists())
        self.assertEqual(self.run_main("--overwrite"), 0)
        self.assertFalse(stale.exists())
        self.assertEqual(len(self.read_index()), 4)

    def test_overwrite_refuses_a_dir_not_created_by_this_cli(self):
        foreign = self.base / "foreign"
        foreign.mkdir()
        keep = foreign / "precious.txt"
        keep.write_text("do not delete")
        self.assertEqual(self.run_main("--overwrite", frames_dir=foreign), 2)
        self.assertTrue(keep.exists())

    def test_empty_existing_frames_dir_is_fine(self):
        self.frames_dir.mkdir()
        self.assertEqual(self.run_main(), 0)

    def test_frames_dir_inside_input_or_containing_it_is_refused(self):
        inside = self.input_root / "frames"
        self.assertEqual(self.run_main(frames_dir=inside), 2)
        self.assertFalse(inside.exists())
        self.assertEqual(self.run_main("--overwrite", frames_dir=self.base), 2)
        self.assertTrue(self.input_root.exists())
        self.assertEqual(self.fakes.calls, [])

    def test_unreadable_inputs_exit_two(self):
        self.assertEqual(self.run_main("--limit", "0"), 2)
        missing_input = ["--input", str(self.base / "nope")]
        self.stdout, self.stderr = StringIO(), StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            self.assertEqual(main([*missing_input, "--manifest", str(self.manifest),
                                   "--assignment", str(self.assignment)],
                                  extractor=self.fakes.extract, loader=self.fakes.load), 2)
        write_csv(self.assignment, ["video_id"], [{"video_id": "A"}])
        self.assertEqual(self.run_main(), 2)
        self.assignment.unlink()
        self.assertEqual(self.run_main(), 2)
        self.videos("A", "B")
        self.config.write_text("{not json")
        self.assertEqual(self.run_main(), 2)
        self.assertEqual(self.fakes.calls, [])

    def test_config_rule_failure_exits_one(self):
        self.config.write_text(json.dumps({"fps": -1}))
        self.assertEqual(self.run_main(), 1)
        self.assertEqual(self.fakes.calls, [])


if __name__ == "__main__":
    unittest.main()
