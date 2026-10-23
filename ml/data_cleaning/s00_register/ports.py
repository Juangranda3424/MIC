"""Ports: contracts the application layer depends on, implemented by adapters."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, TypedDict


class ProbeResult(TypedDict, total=False):
    """Video stream properties reported by a probe; any value may be None."""

    fps: float | None
    width: int | None
    height: int | None
    duration_s: float | None
    codec: str | None


class VideoProbe(Protocol):
    """Callable that inspects a video file (plain functions satisfy it)."""

    def __call__(self, path: Path) -> ProbeResult | None:
        """Probe ``path`` and return its properties, or None if unreadable."""
        ...


class FrameSetProbe(Protocol):
    """Callable that inspects the images of one segment (image-sequence input)."""

    def __call__(self, paths: Sequence[Path], fps: float) -> ProbeResult | None:
        """Probe the images (frame order) at the declared ``fps``, or None if unreadable."""
        ...
