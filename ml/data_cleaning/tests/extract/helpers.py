"""Shared fixtures for the extract-stage tests (synthetic grayscale frames and metrics)."""

from __future__ import annotations

import numpy as np

from ml.data_cleaning.extract.domain.metrics import FrameMetrics


def flat(value: int, height: int = 8, width: int = 8) -> np.ndarray:
    """Return a uniform uint8 frame (zero sharpness)."""
    return np.full((height, width), value, dtype=np.uint8)


def checkerboard(low: int = 0, high: int = 255, height: int = 8, width: int = 8) -> np.ndarray:
    """Return a 1-px checkerboard alternating ``low`` and ``high`` (maximal sharpness)."""
    rows, cols = np.indices((height, width))
    return np.where((rows + cols) % 2 == 0, low, high).astype(np.uint8)


def gradient(height: int = 8, width: int = 8) -> np.ndarray:
    """Return a horizontal linear ramp (constant slope, so zero Laplacian)."""
    row = np.arange(width, dtype=np.uint8) * 10
    return np.tile(row, (height, 1))


def metrics(sharpness=100.0, luma_mean=120.0, saturated_pct=0.0, diff_prev=None) -> FrameMetrics:
    """Return FrameMetrics of a healthy frame, with overrides."""
    return FrameMetrics(sharpness, luma_mean, saturated_pct, diff_prev)
