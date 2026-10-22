"""Domain tests: the frame sampling step."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s01_extract.domain.errors import ExtractError
from ml.data_cleaning.s01_extract.domain.sampling import sampling_step


class SamplingStepTest(unittest.TestCase):
    def test_rounds_source_over_target_fps(self):
        self.assertEqual(sampling_step(25.0, 2.0), 12)
        self.assertEqual(sampling_step(30.0, 2.0), 15)
        self.assertEqual(sampling_step(29.97, 2.0), 15)

    def test_never_below_one(self):
        self.assertEqual(sampling_step(1.0, 2.0), 1)
        self.assertEqual(sampling_step(10.0, 10.0), 1)

    def test_rejects_non_positive_source_fps(self):
        for fps in (0.0, -5.0):
            with self.assertRaises(ExtractError):
                sampling_step(fps, 2.0)


if __name__ == "__main__":
    unittest.main()
