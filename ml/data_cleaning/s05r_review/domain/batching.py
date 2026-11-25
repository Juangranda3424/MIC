"""Domain: split frames into review batches, keeping each video in one batch when it fits.

Frames are sorted by ``(video_id, frame_id)``. Whole videos are packed in that
order (next fit): a video that does not fit in the open batch starts a new one.
A video larger than the batch size fills consecutive full batches; its
remainder stays open, so the next videos may join it. The result depends only
on the set of frames, never on the input order.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import groupby


def plan_batches(frames: Iterable[tuple[str, str]], batch_size: int) -> list[list[str]]:
    """Return the batches as lists of frame ids.

    Args:
        frames: ``(video_id, frame_id)`` pairs, any order, each frame once.
        batch_size: Maximum frames per batch.

    Raises:
        ValueError: ``batch_size`` is below 1.
    """
    if batch_size < 1:
        raise ValueError(f"batch size must be >= 1, got {batch_size}")
    batches: list[list[str]] = []
    current: list[str] = []
    for _, group in groupby(sorted(frames), key=lambda pair: pair[0]):
        video = [frame_id for _, frame_id in group]
        if len(video) > batch_size:
            if current:
                batches.append(current)
            full = len(video) - len(video) % batch_size
            batches.extend(video[i:i + batch_size] for i in range(0, full, batch_size))
            current = video[full:]
            continue
        if len(current) + len(video) > batch_size:
            batches.append(current)
            current = []
        current.extend(video)
    if current:
        batches.append(current)
    return batches
