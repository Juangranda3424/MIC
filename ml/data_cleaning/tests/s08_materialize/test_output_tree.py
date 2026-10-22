"""Tests for the output tree adapter: marker-guarded overwrite and hardlink/copy placement."""

from __future__ import annotations

import errno
import os
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.s08_materialize.adapters.output_tree import (
    MARKER, check_output, place_image, prepare_output,
)


class CheckOutputTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.frames = self.base / "frames"
        self.frames.mkdir()
        self.out = self.base / "processed" / "ds"

    def test_missing_or_empty_output_is_fine(self):
        self.assertIsNone(check_output(self.out, self.frames, overwrite=False))
        self.out.mkdir(parents=True)
        self.assertIsNone(check_output(self.out, self.frames, overwrite=False))

    def test_non_empty_needs_overwrite_and_marker(self):
        self.out.mkdir(parents=True)
        (self.out / "x.txt").write_text("x")
        self.assertIn("--overwrite", check_output(self.out, self.frames, overwrite=False))
        self.assertIn(MARKER, check_output(self.out, self.frames, overwrite=True))
        (self.out / MARKER).write_text("")
        self.assertIsNone(check_output(self.out, self.frames, overwrite=True))

    def test_never_inside_or_around_the_frames_dir(self):
        self.assertIn("frames", check_output(self.frames / "ds", self.frames, False))
        self.assertIn("frames", check_output(self.base, self.frames, True))

    def test_output_that_is_a_file_is_refused(self):
        self.out.parent.mkdir(parents=True)
        self.out.write_text("x")
        self.assertIsNotNone(check_output(self.out, self.frames, overwrite=True))

    def test_prepare_replaces_content_and_writes_marker(self):
        self.out.mkdir(parents=True)
        (self.out / "old.txt").write_text("x")
        prepare_output(self.out, overwrite=True)
        self.assertEqual([p.name for p in self.out.iterdir()], [MARKER])


class PlaceImageTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.src = Path(self._tmp.name) / "src.jpg"
        self.src.write_bytes(b"jpeg bytes")
        self.dst = Path(self._tmp.name) / "out" / "images" / "train" / "a.jpg"

    def test_hardlink_by_default(self):
        self.assertEqual(place_image(self.src, self.dst, "hardlink"), "hardlink")
        self.assertTrue(os.path.samefile(self.src, self.dst))

    def test_copy_forced(self):
        self.assertEqual(place_image(self.src, self.dst, "copy"), "copy")
        self.assertFalse(os.path.samefile(self.src, self.dst))
        self.assertEqual(self.dst.read_bytes(), b"jpeg bytes")

    def test_cross_filesystem_falls_back_to_copy(self):
        def cross_device(src, dst):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        self.assertEqual(place_image(self.src, self.dst, "hardlink", link_fn=cross_device),
                         "copy")
        self.assertEqual(self.dst.read_bytes(), b"jpeg bytes")

    def test_other_link_errors_propagate(self):
        def denied(src, dst):
            raise OSError(errno.EACCES, "Permission denied")
        with self.assertRaises(OSError):
            place_image(self.src, self.dst, "hardlink", link_fn=denied)


if __name__ == "__main__":
    unittest.main()
