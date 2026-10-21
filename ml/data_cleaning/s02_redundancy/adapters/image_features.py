"""Adapter: load a frame with Pillow as the pHash input and the MSE thumbnail."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..domain.phash import HASH_INPUT_SIZE


def load_features(path: Path, thumb_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(32x32, thumb_size x thumb_size)`` gray float32 arrays (LANCZOS resize).

    Raises:
        OSError: Missing, unreadable, unknown-format or truncated image
            (Pillow's UnidentifiedImageError is an OSError).
    """
    with Image.open(path) as image:
        image.load()  # decode now so truncated files fail here, not later
        gray = image.convert("L")
    small = gray.resize((HASH_INPUT_SIZE, HASH_INPUT_SIZE), Image.LANCZOS)
    thumb = gray.resize((thumb_size, thumb_size), Image.LANCZOS)
    return np.asarray(small, dtype=np.float32), np.asarray(thumb, dtype=np.float32)
