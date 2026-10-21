"""Domain: technical metrics of one grayscale frame.

Every function takes a ``uint8`` array of shape (H, W) and computes in
float64, so sums and differences never wrap around.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameMetrics:
    """Metrics of one frame.

    ``sharpness`` is the Laplacian variance, ``luma_mean`` the mean gray level
    (0-255), ``saturated_pct`` the share of near-white pixels (0-100) and
    ``diff_prev`` the mean absolute difference to the previous frame, or None
    when there is no comparable previous frame.
    """

    sharpness: float
    luma_mean: float
    saturated_pct: float
    diff_prev: float | None


def laplacian_variance(gray: np.ndarray) -> float:
    """Return the variance of the 4-neighbour Laplacian, skipping the 1-px border.

    Higher means sharper. Frames smaller than 3x3 have no interior and return 0.0.
    """
    if gray.ndim != 2 or gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    values = gray.astype(np.float64)
    lap = (
        4.0 * values[1:-1, 1:-1]
        - values[:-2, 1:-1]
        - values[2:, 1:-1]
        - values[1:-1, :-2]
        - values[1:-1, 2:]
    )
    return float(lap.var())


def mean_luma(gray: np.ndarray) -> float:
    """Return the mean gray level (0-255); 0.0 for an empty frame."""
    if gray.size == 0:
        return 0.0
    return float(gray.mean(dtype=np.float64))


def saturated_pct(gray: np.ndarray, saturation_value: int) -> float:
    """Return the percentage (0-100) of pixels at or above ``saturation_value``."""
    if gray.size == 0:
        return 0.0
    return float(np.count_nonzero(gray >= saturation_value) * 100.0 / gray.size)


def mean_abs_diff(gray: np.ndarray, previous: np.ndarray | None) -> float | None:
    """Return the mean absolute pixel difference to ``previous``.

    None when there is no previous frame or the shapes differ (the stream
    changed resolution), since the frames are not comparable.
    """
    if previous is None or previous.shape != gray.shape:
        return None
    return float(np.abs(gray.astype(np.float64) - previous.astype(np.float64)).mean())


def compute_metrics(
    gray: np.ndarray, previous: np.ndarray | None, saturation_value: int
) -> FrameMetrics:
    """Compute all metrics of ``gray`` against the previous sampled frame."""
    return FrameMetrics(
        sharpness=laplacian_variance(gray),
        luma_mean=mean_luma(gray),
        saturated_pct=saturated_pct(gray, saturation_value),
        diff_prev=mean_abs_diff(gray, previous),
    )
