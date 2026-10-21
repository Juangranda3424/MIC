"""checksums.sha256: sorted, relative paths, ``sha256sum -c`` line format."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s10_export.domain.checksums import render_checksums

A = "a" * 64
B = "b" * 64


class ChecksumsTest(unittest.TestCase):
    def test_sorted_lines_in_sha256sum_format(self):
        text = render_checksums({"labels/val/x.txt": B, "images/train/x.jpg": A})
        self.assertEqual(text, f"{A}  images/train/x.jpg\n{B}  labels/val/x.txt\n")

    def test_empty_mapping_gives_empty_text(self):
        self.assertEqual(render_checksums({}), "")

    def test_rejects_bad_digest(self):
        for bad in ("A" * 64, "a" * 63, "g" * 64):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_checksums({"images/train/x.jpg": bad})

    def test_rejects_paths_sha256sum_would_escape_or_misread(self):
        for bad in ("/abs/x.jpg", "a\\b.jpg", "a\nb.jpg", "../x.jpg", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_checksums({bad: A})


if __name__ == "__main__":
    unittest.main()
