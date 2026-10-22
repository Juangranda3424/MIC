"""Adapter tests: ffprobe frame-rate parsing."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s00_register.adapters.ffprobe_probe import parse_fps


class ParseFpsTest(unittest.TestCase):
    def test_fraction(self):
        self.assertAlmostEqual(parse_fps("30000/1001"), 29.97, places=2)

    def test_plain_and_invalid(self):
        self.assertEqual(parse_fps("25"), 25.0)
        self.assertIsNone(parse_fps("0/0"))
        self.assertIsNone(parse_fps("abc"))
        self.assertIsNone(parse_fps(None))


if __name__ == "__main__":
    unittest.main()
