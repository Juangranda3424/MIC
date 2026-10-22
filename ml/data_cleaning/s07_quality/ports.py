"""Ports of the quality stage."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class EdgeMeter(Protocol):
    """Background complexity of one frame image.

    Returns the edge density (0..1, fraction of pixels whose gradient magnitude
    is above the configured threshold). Raises ``OSError`` or ``ValueError``
    when the image cannot be read; the use case counts it as an unreadable frame.
    """

    def __call__(self, path: Path) -> float: ...
