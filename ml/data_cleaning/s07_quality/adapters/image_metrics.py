"""Adapter: edge density of a frame image (Pillow + numpy)."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from ..ports import EdgeMeter


def edge_density(path: Path, gradient_threshold: float, max_side: int) -> float:
    """Fraction of pixels whose gradient magnitude exceeds ``gradient_threshold``.

    The frame is read as gray and downscaled so its longest side is at most
    ``max_side`` (JPEG draft mode keeps big frames cheap), which also makes the
    value comparable between cameras of different resolution. The gradient is
    the central difference in x and y (0..255 gray scale).

    Raises:
        OSError: The file is missing or not a decodable image.
    """
    with Image.open(path) as image:
        image.draft("L", (max_side, max_side))
        gray = image.convert("L")
        gray.thumbnail((max_side, max_side))
        pixels = np.asarray(gray, dtype=np.float32)
    if pixels.shape[0] < 3 or pixels.shape[1] < 3:
        return 0.0
    gx = (pixels[1:-1, 2:] - pixels[1:-1, :-2]) / 2.0
    gy = (pixels[2:, 1:-1] - pixels[:-2, 1:-1]) / 2.0
    magnitude = np.hypot(gx, gy)
    return round(float((magnitude > gradient_threshold).mean()), 6)


def make_edge_meter(gradient_threshold: float, max_side: int) -> EdgeMeter:
    """Return an ``EdgeMeter`` bound to the config values."""
    return partial(edge_density, gradient_threshold=gradient_threshold, max_side=max_side)
