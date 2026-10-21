"""Ports of the import-labels stage: how a label file reaches the use case."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .domain.labels import LabelDocument


class LabelReader(Protocol):
    """Read one label file.

    Returns:
        The parsed document, or None when the file does not exist (the video
        has no labels).

    Raises:
        ValueError: The file exists but is not a valid label file (the
            message names the file).
        OSError: The file exists but cannot be read.
    """

    def __call__(self, path: Path) -> LabelDocument | None: ...
