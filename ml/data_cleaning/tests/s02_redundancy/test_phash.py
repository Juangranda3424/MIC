"""Domain tests: 64-bit pHash, Hamming distance and thumbnail MSE."""

from __future__ import annotations

import unittest

import numpy as np

from ml.data_cleaning.s02_redundancy.domain.errors import RedundancyError
from ml.data_cleaning.s02_redundancy.domain.phash import dct_matrix, hamming, phash, thumb_mse

from .helpers import scene


def downscale(image: np.ndarray) -> np.ndarray:
    """Average 4x4 blocks of a 128x128 image down to the 32x32 pHash input."""
    return image.reshape(32, 4, 32, 4).mean(axis=(1, 3))


class DctTest(unittest.TestCase):
    def test_matrix_is_orthogonal(self):
        dct = dct_matrix(32)
        np.testing.assert_allclose(dct @ dct.T, np.eye(32), atol=1e-9)


class PhashTest(unittest.TestCase):
    def test_identical_images_have_distance_zero(self):
        image = scene(1)
        self.assertEqual(hamming(phash(image), phash(image.copy())), 0)

    def test_hash_fits_64_bits_and_is_deterministic(self):
        value = phash(scene(2))
        self.assertIsInstance(value, int)
        self.assertTrue(0 <= value < 2 ** 64)
        self.assertEqual(value, phash(scene(2)))

    def test_noisy_or_shifted_copies_stay_close(self):
        big = scene(3, 132)
        image = downscale(big[:128, :128])
        shifted = downscale(big[:128, 1:129])  # camera shake: 1 px before downscaling
        noisy = np.clip(image + np.random.default_rng(0).normal(0, 4, image.shape), 0, 255)
        self.assertLessEqual(hamming(phash(image), phash(noisy)), 4)
        self.assertLessEqual(hamming(phash(image), phash(shifted)), 4)

    def test_different_scenes_are_far_apart(self):
        distances = [hamming(phash(scene(10)), phash(scene(seed))) for seed in range(11, 16)]
        self.assertGreater(min(distances), 12)

    def test_rejects_non_square_or_tiny_arrays(self):
        for bad in (np.zeros((32, 16)), np.zeros((4, 4)), np.zeros(32)):
            with self.subTest(shape=bad.shape), self.assertRaises(RedundancyError):
                phash(bad)


class DistanceTest(unittest.TestCase):
    def test_hamming_counts_differing_bits(self):
        self.assertEqual(hamming(0, 0), 0)
        self.assertEqual(hamming(0b1011, 0b0001), 2)
        self.assertEqual(hamming(0, 2 ** 64 - 1), 64)

    def test_thumb_mse(self):
        a = np.full((4, 4), 10, dtype=np.uint8)
        b = np.full((4, 4), 13, dtype=np.uint8)
        self.assertEqual(thumb_mse(a, a), 0.0)
        self.assertAlmostEqual(thumb_mse(a, b), 9.0)  # no uint8 wrap-around
        self.assertAlmostEqual(thumb_mse(b, a), 9.0)

    def test_thumb_mse_rejects_shape_mismatch(self):
        with self.assertRaises(RedundancyError):
            thumb_mse(np.zeros((4, 4)), np.zeros((8, 8)))


if __name__ == "__main__":
    unittest.main()
