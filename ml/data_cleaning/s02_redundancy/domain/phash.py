"""Domain: 64-bit perceptual hash (DCT), Hamming distance and thumbnail MSE (numpy only).

Two tests in a chain, because neither is enough alone (same approach as
``legacy/audit_duplicates.py``):

1. pHash: DCT of the gray image downscaled to 32x32, keep the 8x8 lowest
   frequencies, one bit per coefficient above their median. Cheap, but it
   measures low-frequency structure only, so on fixed CCTV cameras different
   moments of a scene can collide.
2. MSE between gray thumbnails (0..255 scale): confirms the pixels really match.

MSE guide on 128x128 gray thumbnails (from the legacy audit): < 5 practically
the same frame; 5..25 same pixels with compression noise or minimal motion;
> 25 similar in structure only.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .errors import RedundancyError

HASH_SIDE = 8  # 8x8 low frequencies = 64 bits
HASH_INPUT_SIZE = 32  # standard pHash input: the image downscaled to 32x32


@lru_cache(maxsize=8)
def dct_matrix(size: int) -> np.ndarray:
    """Return the orthonormal DCT-II matrix of ``size`` (like scipy ``dct(norm='ortho')``)."""
    n = np.arange(size)
    scale = np.full(size, np.sqrt(2.0 / size))
    scale[0] = np.sqrt(1.0 / size)
    matrix = scale[:, None] * np.cos(np.pi * (2 * n[None, :] + 1) * n[:, None] / (2 * size))
    matrix.setflags(write=False)
    return matrix


def phash(gray: np.ndarray) -> int:
    """Return the 64-bit pHash of a square gray array (normally 32x32, values 0..255).

    The caller downscales the image (an adapter concern); the hash is the 8x8
    top-left block of the 2-D DCT, one bit per coefficient above the block
    median, packed row by row with the first coefficient as the highest bit.

    Raises:
        RedundancyError: ``gray`` is not a square 2-D array of side >= 8.
    """
    if gray.ndim != 2 or gray.shape[0] != gray.shape[1] or gray.shape[0] < HASH_SIDE:
        raise RedundancyError(f"phash needs a square 2-D array of side >= {HASH_SIDE}, "
                              f"got shape {gray.shape}")
    dct = dct_matrix(gray.shape[0])
    block = (dct @ gray.astype(np.float64) @ dct.T)[:HASH_SIDE, :HASH_SIDE]
    bits = (block > np.median(block)).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    """Return the number of differing bits between two hashes."""
    return (a ^ b).bit_count()


def thumb_mse(a: np.ndarray, b: np.ndarray) -> float:
    """Return the mean squared difference of two same-shape gray thumbnails (as float).

    Raises:
        RedundancyError: The shapes differ.
    """
    if a.shape != b.shape:
        raise RedundancyError(f"thumbnail shapes differ: {a.shape} vs {b.shape}")
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))
