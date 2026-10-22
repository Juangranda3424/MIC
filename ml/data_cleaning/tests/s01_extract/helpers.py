"""Shared fixtures for the extract-stage tests (synthetic frames, metrics, CSV rows, fakes)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ml.data_cleaning.s01_extract.domain.metrics import FrameMetrics
from ml.data_cleaning.s01_extract.ports import ExtractedFrame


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


# --- Fakes for the application and CLI tests -------------------------------

MANIFEST_COLUMNS = [
    "video_id", "category", "rel_path", "camera_id", "location_id", "fps", "width", "height",
    "duration_s", "status",
]
ASSIGNMENT_COLUMNS = ["video_id", "sha256", "category", "location_id", "subject_id", "camera_id",
                      "split"]


def manifest_row(video_id: str, fps: str = "10.0", status: str = "accepted",
                 category: str = "con_arma") -> dict:
    """Return one manifest row whose video lives at ``<video_id>/video.mp4``."""
    return {"video_id": video_id, "category": category, "rel_path": f"{video_id}/video.mp4",
            "camera_id": "C1", "location_id": "P1", "fps": fps, "width": "8", "height": "8",
            "duration_s": "1.0", "status": status}


def assignment_row(video_id: str, split: str = "train", category: str = "con_arma") -> dict:
    """Return one split_assignment row."""
    return {"video_id": video_id, "sha256": f"h-{video_id}", "category": category,
            "location_id": "P1", "subject_id": "V1", "camera_id": "C1", "split": split}


class FakeVideos:
    """Fake FrameExtractor + FrameLoader backed by in-memory gray frames.

    ``frames`` maps a video_id to its sampled frames (None marks an undecodable
    frame) or to an exception the extractor raises. Extracted files are written
    as placeholder bytes so tests can check what stays on disk.
    """

    def __init__(self, frames: dict):
        self.frames = frames
        self.arrays: dict[Path, np.ndarray | None] = {}
        self.calls: list[tuple] = []

    def extract(self, video: Path, out_dir: Path, video_id: str, step: int,
                jpeg_quality: int) -> list[ExtractedFrame]:
        self.calls.append((video, out_dir, video_id, step, jpeg_quality))
        spec = self.frames[video_id]
        if isinstance(spec, Exception):
            raise spec
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
        for index, array in enumerate(spec):
            path = out_dir / f"{video_id}_f{index * step:05d}.jpg"
            path.write_bytes(b"fake")
            self.arrays[path] = array
            records.append(ExtractedFrame(index * step, path))
        return records

    def load(self, path: Path) -> np.ndarray:
        array = self.arrays[path]
        if array is None:
            raise OSError(f"cannot decode {path.name}")
        return array
