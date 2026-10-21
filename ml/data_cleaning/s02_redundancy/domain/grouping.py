"""Domain: near-duplicate groups within one video, in frame order.

Rule: walk the frames in order. A frame joins the current group when its
Hamming distance to the group representative is <= ``max_hamming`` AND their
thumbnail MSE is <= ``max_mse``; otherwise it starts a new group. Only the
current group is compared, so a scene that returns later starts a new group.

The representative is the sharpest member (ties: the earliest). It is kept up
to date while the group grows, so each join is tested against the sharpest
member so far; reported distances are to the final representative.

A non-representative member is ``redundant`` unless it lies inside an event
window: there everything is kept (the weapon is small, the gesture brief).
No I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .phash import hamming, thumb_mse


@dataclass(frozen=True)
class FrameFeatures:
    """What grouping needs from one frame: id, sharpness, hash, thumbnail, window flag."""

    frame_id: str
    sharpness: float
    phash: int
    thumb: np.ndarray
    in_event_window: bool = False


@dataclass(frozen=True)
class GroupDecision:
    """Group membership of one frame; ``group`` is the 0-based group index in its video."""

    frame_id: str
    group: int
    representative_frame_id: str
    is_representative: bool
    hamming_to_rep: int
    mse_to_rep: float
    in_event_window: bool
    redundant: bool


def in_windows(t_s: float, windows: Sequence[tuple[float, float]]) -> bool:
    """Return True when ``t_s`` lies in any ``(start_s, end_s)`` window (bounds inclusive)."""
    return any(start <= t_s <= end for start, end in windows)


def group_frames(frames: Sequence[FrameFeatures], max_hamming: int,
                 max_mse: float) -> list[GroupDecision]:
    """Group the frames of one video (given in frame order) and decide redundancy.

    Returns:
        One decision per frame, in input order.
    """
    groups: list[list[FrameFeatures]] = []
    representative: FrameFeatures | None = None
    for frame in frames:
        if representative is not None and _joins(frame, representative, max_hamming, max_mse):
            groups[-1].append(frame)
            if frame.sharpness > representative.sharpness:  # strict: ties keep the earliest
                representative = frame
        else:
            groups.append([frame])
            representative = frame
    decisions = []
    for index, members in enumerate(groups):
        rep = max(members, key=lambda f: f.sharpness)  # max keeps the first of equals
        for frame in members:
            is_rep = frame is rep
            decisions.append(GroupDecision(
                frame_id=frame.frame_id, group=index, representative_frame_id=rep.frame_id,
                is_representative=is_rep, hamming_to_rep=hamming(frame.phash, rep.phash),
                mse_to_rep=thumb_mse(frame.thumb, rep.thumb),
                in_event_window=frame.in_event_window,
                redundant=not is_rep and not frame.in_event_window,
            ))
    return decisions


def _joins(frame: FrameFeatures, rep: FrameFeatures, max_hamming: int, max_mse: float) -> bool:
    """Return True when ``frame`` is a near-duplicate of the representative."""
    return (hamming(frame.phash, rep.phash) <= max_hamming
            and thumb_mse(frame.thumb, rep.thumb) <= max_mse)
