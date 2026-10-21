"""Application tests: planning video jobs and the extract-frames use case (fakes only)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.s01_extract.application.extract_frames import (
    INDEX_COLUMNS, extract_frames, plan_jobs, summary_lines,
)
from ml.data_cleaning.s01_extract.domain.config import ExtractConfig
from ml.data_cleaning.s01_extract.ports import ExtractionFailed

from .helpers import FakeVideos, assignment_row, checkerboard, flat, manifest_row

BRIGHT = checkerboard(40, 200)
OTHER = checkerboard(200, 40)


class PlanJobsTest(unittest.TestCase):
    def test_joins_assignment_with_manifest_sorted_by_video_id(self):
        manifest = [manifest_row("B"), manifest_row("A", fps="25.0")]
        assignment = [assignment_row("B", "val"), assignment_row("A", "test")]
        jobs, skipped, failures = plan_jobs(manifest, assignment)
        self.assertEqual([j.video_id for j in jobs], ["A", "B"])
        self.assertEqual((jobs[0].split, jobs[0].fps, jobs[0].rel_path),
                         ("test", 25.0, "A/video.mp4"))
        self.assertEqual((skipped, failures), ([], []))

    def test_unassigned_manifest_videos_are_ignored(self):
        jobs, _, _ = plan_jobs([manifest_row("A"), manifest_row("Z")], [assignment_row("A")])
        self.assertEqual([j.video_id for j in jobs], ["A"])

    def test_not_accepted_video_is_skipped_with_reason(self):
        jobs, skipped, failures = plan_jobs([manifest_row("A", status="pending_label")],
                                            [assignment_row("A")])
        self.assertEqual(jobs, [])
        self.assertEqual(len(skipped), 1)
        self.assertIn("pending_label", skipped[0])
        self.assertEqual(failures, [])

    def test_missing_manifest_row_or_bad_fps_is_a_failure(self):
        manifest = [manifest_row("A", fps=""), manifest_row("B", fps="0")]
        assignment = [assignment_row(v) for v in ("A", "B", "C")]
        jobs, _, failures = plan_jobs(manifest, assignment)
        self.assertEqual(jobs, [])
        self.assertEqual([f.split(":")[0] for f in failures], ["A", "B", "C"])


class ExtractFramesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.input_root = base / "raw"
        self.frames_dir = base / "frames"
        self.config = ExtractConfig(fps=2.0)

    def jobs(self, *video_ids, fps="10.0"):
        for video_id in video_ids:
            video = self.input_root / video_id / "video.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"video")
        manifest = [manifest_row(v, fps=fps) for v in video_ids]
        jobs, _, _ = plan_jobs(manifest, [assignment_row(v) for v in video_ids])
        return jobs

    def run_use_case(self, jobs, fakes):
        return extract_frames(jobs, self.input_root, self.frames_dir, self.config,
                              fakes.extract, fakes.load)

    def test_rows_carry_traceability_metrics_and_empty_first_diff(self):
        fakes = FakeVideos({"A": [BRIGHT, OTHER]})
        result = self.run_use_case(self.jobs("A"), fakes)
        self.assertEqual(result.videos_ok, 1)
        first, second = result.rows
        self.assertEqual(set(first), set(INDEX_COLUMNS))
        self.assertEqual(first["frame_id"], "A_f00000")
        self.assertEqual(second["frame_id"], "A_f00005")
        self.assertEqual(second["source_frame"], 5)
        self.assertEqual(second["t_s"], "0.500")
        self.assertEqual(second["rel_path"], "A/A_f00005.jpg")
        self.assertEqual((first["split"], first["category"]), ("train", "con_arma"))
        self.assertEqual((first["width"], first["height"]), (8, 8))
        self.assertEqual(first["diff_prev"], "")
        self.assertNotEqual(second["diff_prev"], "")
        self.assertEqual((first["status"], first["discard_reason"], first["flags"]),
                         ("kept", "", ""))
        # step = round(10 / 2) = 5, into <frames_dir>/<video_id>/
        self.assertEqual(fakes.calls[0][1:4], (self.frames_dir / "A", "A", 5))

    def test_black_and_frozen_frames_are_discarded_but_kept_on_disk(self):
        fakes = FakeVideos({"A": [BRIGHT, BRIGHT, flat(0)]})
        result = self.run_use_case(self.jobs("A"), fakes)
        reasons = [r["discard_reason"] for r in result.rows]
        self.assertEqual(reasons, ["", "frozen", "black"])
        self.assertEqual([r["status"] for r in result.rows], ["kept", "discarded", "discarded"])
        for row in result.rows:
            self.assertTrue((self.frames_dir / row["rel_path"]).is_file())

    def test_flags_are_joined_with_semicolons(self):
        self.config = ExtractConfig(fps=2.0, min_sharpness=1e9, min_luma=250.0)
        result = self.run_use_case(self.jobs("A"), FakeVideos({"A": [BRIGHT]}))
        self.assertEqual(result.rows[0]["flags"], "blurry;dark")
        self.assertEqual(result.rows[0]["status"], "kept")

    def test_undecodable_frame_is_corrupt_and_resets_previous(self):
        fakes = FakeVideos({"A": [BRIGHT, None, BRIGHT]})
        result = self.run_use_case(self.jobs("A"), fakes)
        corrupt = result.rows[1]
        self.assertEqual((corrupt["status"], corrupt["discard_reason"]), ("discarded", "corrupt"))
        self.assertEqual((corrupt["sharpness"], corrupt["width"]), ("", ""))
        self.assertEqual(result.rows[2]["diff_prev"], "")
        self.assertEqual(result.rows[2]["status"], "kept")

    def test_failing_video_is_recorded_and_others_continue(self):
        fakes = FakeVideos({"A": ExtractionFailed("ffmpeg exploded"), "B": [BRIGHT]})
        result = self.run_use_case(self.jobs("A", "B"), fakes)
        self.assertEqual(result.videos_ok, 1)
        self.assertEqual(len(result.failures), 1)
        self.assertIn("ffmpeg exploded", result.failures[0])
        self.assertEqual([r["video_id"] for r in result.rows], ["B"])

    def test_missing_file_or_no_frames_is_a_failure(self):
        jobs = self.jobs("A", "B")
        (self.input_root / "A" / "video.mp4").unlink()
        fakes = FakeVideos({"A": [BRIGHT], "B": []})
        result = self.run_use_case(jobs, fakes)
        self.assertEqual([f.split(":")[0] for f in result.failures], ["A", "B"])
        self.assertEqual(result.videos_ok, 0)

    def test_progress_callback_sees_every_video(self):
        seen = []
        fakes = FakeVideos({"A": [BRIGHT], "B": ExtractionFailed("x")})
        extract_frames(self.jobs("A", "B"), self.input_root, self.frames_dir, self.config,
                       fakes.extract, fakes.load,
                       on_video=lambda i, n, job, frames, error: seen.append((i, n, frames,
                                                                             error is None)))
        self.assertEqual(seen, [(1, 2, 1, True), (2, 2, 0, False)])

    def test_summary_counts_reasons_flags_and_splits(self):
        fakes = FakeVideos({"A": [BRIGHT, BRIGHT, flat(0)]})
        result = self.run_use_case(self.jobs("A"), fakes)
        text = "\n".join(summary_lines(result))
        self.assertIn("videos: processed 1, failed 0, skipped 0", text)
        self.assertIn("frames: 3 (kept 1, discarded 2)", text)
        self.assertIn("discarded by reason: {'black': 1, 'frozen': 1}", text)
        self.assertIn("train: 3 frames (1 kept)", text)


if __name__ == "__main__":
    unittest.main()
