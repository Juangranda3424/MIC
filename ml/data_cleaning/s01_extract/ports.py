"""Ports: contracts the application layer depends on, implemented by adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


class ExtractionFailed(RuntimeError):
    """A video could not be decoded or its frames could not be written."""


@dataclass(frozen=True)
class ExtractedFrame:
    """One sampled frame on disk and its 0-indexed frame number in the source video."""

    source_frame: int
    path: Path


class FrameExtractor(Protocol):
    """Callable that samples one video into a directory (plain functions satisfy it).

    An extractor whose source is a folder of images instead of a video file
    sets the attribute ``source_is_dir = True``; without it, the source must
    be a file.
    """

    def __call__(self, video: Path, out_dir: Path, video_id: str, step: int,
                 jpeg_quality: int) -> list[ExtractedFrame]:
        """Write every ``step``-th frame of ``video`` into ``out_dir``.

        Returns:
            The extracted frames ordered by source frame.

        Raises:
            ExtractionFailed: The video cannot be decoded or written.
        """
        ...


class FrameLoader(Protocol):
    """Callable that loads a frame file as a grayscale image."""

    def __call__(self, path: Path) -> np.ndarray:
        """Return ``path`` as a ``uint8`` array of shape (H, W).

        Raises:
            OSError: The file is missing, unreadable or not a decodable image.
        """
        ...
