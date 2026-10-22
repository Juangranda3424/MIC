"""Ports of the redundancy stage: how frame images reach the use case."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np


class FeatureLoader(Protocol):
    """Load one frame as ``(hash_input, thumb)`` gray float arrays.

    ``hash_input`` is the frame downscaled to 32x32 (pHash input) and ``thumb``
    the frame downscaled to ``thumb_size`` x ``thumb_size`` (MSE input), both on
    the 0..255 scale.

    Raises:
        OSError: The image is missing or cannot be decoded.
    """

    def __call__(self, path: Path, thumb_size: int) -> tuple[np.ndarray, np.ndarray]: ...
