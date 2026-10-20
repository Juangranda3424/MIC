"""Domain: how many source frames to skip between two sampled frames."""

from __future__ import annotations

from .errors import ExtractError


def sampling_step(source_fps: float, target_fps: float) -> int:
    """Return the source-frame step that approximates ``target_fps``.

    ``step = max(1, round(source_fps / target_fps))``, so a 25 fps video sampled
    at 2 fps keeps every 12th frame (frames 0, 12, 24, ...).

    Raises:
        ExtractError: ``source_fps`` is not positive.
    """
    if source_fps <= 0:
        raise ExtractError(f"source fps must be > 0, got {source_fps!r}")
    return max(1, round(source_fps / target_fps))
