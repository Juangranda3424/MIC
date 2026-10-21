"""Domain tests: per-frame technical metrics on synthetic grayscale frames."""

from __future__ import annotations

import unittest

import numpy as np

from ml.data_cleaning.s01_extract.domain.metrics import (
    FrameMetrics, compute_metrics, laplacian_variance, mean_abs_diff, mean_luma, saturated_pct,
)

from .helpers import checkerboard, flat, gradient


class LaplacianVarianceTest(unittest.TestCase):
    def test_flat_and_linear_frames_have_zero_sharpness(self):
        self.assertEqual(laplacian_variance(flat(128)), 0.0)
        self.assertAlmostEqual(laplacian_variance(gradient()), 0.0)

    def test_checkerboard_is_sharper_than_flat(self):
        # Interior Laplacian alternates +-1020, so the variance is 1020^2.
        self.assertAlmostEqual(laplacian_variance(checkerboard()), 1020.0 ** 2)

    def test_border_pixels_are_not_evaluated(self):
        # A 3x3 frame has one interior pixel: a single Laplacian value has zero
        # variance however noisy the border is.
        frame = np.array([[0, 255, 7], [90, 30, 200], [255, 0, 13]], dtype=np.uint8)
        self.assertEqual(laplacian_variance(frame), 0.0)

    def test_tiny_frames_return_zero(self):
        self.assertEqual(laplacian_variance(np.zeros((2, 5), dtype=np.uint8)), 0.0)
        self.assertEqual(laplacian_variance(np.zeros((0, 0), dtype=np.uint8)), 0.0)

    def test_no_uint8_overflow(self):
        # A single bright pixel: 4*255 must not wrap around in uint8.
        frame = flat(0, 5, 5)
        frame[2, 2] = 255
        self.assertGreater(laplacian_variance(frame), 0.0)
        self.assertIsInstance(laplacian_variance(frame), float)


class LumaAndSaturationTest(unittest.TestCase):
    def test_mean_luma(self):
        self.assertEqual(mean_luma(flat(40)), 40.0)
        self.assertAlmostEqual(mean_luma(checkerboard(0, 200)), 100.0)

    def test_mean_luma_of_bright_frame_does_not_overflow(self):
        self.assertEqual(mean_luma(flat(255, 64, 64)), 255.0)

    def test_saturated_pct(self):
        self.assertEqual(saturated_pct(flat(255), 250), 100.0)
        self.assertEqual(saturated_pct(flat(249), 250), 0.0)
        self.assertAlmostEqual(saturated_pct(checkerboard(0, 255), 250), 50.0)

    def test_saturated_pct_threshold_is_inclusive(self):
        self.assertEqual(saturated_pct(flat(250), 250), 100.0)


class MeanAbsDiffTest(unittest.TestCase):
    def test_none_without_previous_or_on_shape_change(self):
        self.assertIsNone(mean_abs_diff(flat(10), None))
        self.assertIsNone(mean_abs_diff(flat(10), flat(10, 4, 4)))

    def test_identical_frames_have_zero_diff(self):
        self.assertEqual(mean_abs_diff(checkerboard(), checkerboard()), 0.0)

    def test_diff_is_absolute_without_wraparound(self):
        # 10 - 200 in uint8 would wrap to 66; the absolute diff must be 190.
        self.assertEqual(mean_abs_diff(flat(10), flat(200)), 190.0)
        self.assertEqual(mean_abs_diff(flat(200), flat(10)), 190.0)


class ComputeMetricsTest(unittest.TestCase):
    def test_bundles_all_metrics(self):
        result = compute_metrics(flat(255), flat(250), saturation_value=250)
        self.assertEqual(result, FrameMetrics(0.0, 255.0, 100.0, 5.0))

    def test_first_frame_has_no_diff(self):
        self.assertIsNone(compute_metrics(flat(30), None, 250).diff_prev)

    def test_metrics_are_immutable(self):
        result = compute_metrics(flat(30), None, 250)
        with self.assertRaises(AttributeError):
            result.sharpness = 1.0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
