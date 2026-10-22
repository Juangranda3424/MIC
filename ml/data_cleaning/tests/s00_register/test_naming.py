"""Domain tests: video-name metadata parsing."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s00_register.domain.naming import DEFAULT_NAME_REGEX, parse_name


class ParseNameTest(unittest.TestCase):
    def test_match(self):
        r = parse_name("PAH1_C1_P1_V1_HB_3", DEFAULT_NAME_REGEX)
        self.assertNotIn("prefix", r)
        self.assertEqual(r["camera_id"], "C1")
        self.assertEqual(r["location_id"], "P1")
        self.assertEqual(r["subject_id"], "V1")
        self.assertNotIn("take", r)

    def test_own_recording_convention(self):
        r = parse_name("AF_C01_P003_V02_T004", DEFAULT_NAME_REGEX)
        self.assertEqual(r["camera_id"], "C01")
        self.assertEqual(r["location_id"], "P003")
        self.assertEqual(r["subject_id"], "V02")

    def test_no_match_returns_none(self):
        self.assertIsNone(parse_name("random_video", DEFAULT_NAME_REGEX))


if __name__ == "__main__":
    unittest.main()
