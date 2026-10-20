"""Ports: contracts the application layer depends on, implemented by adapters."""

from __future__ import annotations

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
