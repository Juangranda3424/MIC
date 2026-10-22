"""Adapter: load a frame file as a grayscale numpy array with Pillow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_gray(path: Path) -> np.ndarray:
    """Return ``path`` as a ``uint8`` gray array of shape (H, W).

    Raises:
        OSError: Missing, unreadable, unknown-format or truncated image
            (Pillow's UnidentifiedImageError is an OSError).
    """
    with Image.open(path) as image:
        image.load()  # decode now so truncated files fail here, not later
        return np.asarray(image.convert("L"), dtype=np.uint8)
