"""Shared fixtures for the redundancy-stage tests (synthetic images, index rows, fakes)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ml.data_cleaning.s02_redundancy.domain.grouping import FrameFeatures

INDEX_COLUMNS = [
    "frame_id", "video_id", "split", "category", "location_id", "camera_id", "source_frame",
    "t_s", "rel_path", "width", "height", "sharpness", "luma_mean", "saturated_pct",
    "diff_prev", "status", "discard_reason", "flags",
]


def scene(seed: int, size: int = 32) -> np.ndarray:
    """Return a smooth random gray scene (sum of low-frequency waves), values 0..255."""
    rng = np.random.default_rng(seed)
    rows, cols = np.indices((size, size)) / size
    image = np.zeros((size, size))
    for _ in range(6):
        fy, fx = rng.uniform(0.5, 3.0, size=2)
        phase = rng.uniform(0, 2 * np.pi)
        image += np.sin(2 * np.pi * (fy * rows + fx * cols) + phase)
    image -= image.min()
    return image / image.max() * 255.0


def features(frame_id: str, phash: int = 0, thumb_value: float = 100.0,
             sharpness: float = 10.0, in_event_window: bool = False) -> FrameFeatures:
    """Return FrameFeatures with a flat 4x4 thumbnail of ``thumb_value``."""
    return FrameFeatures(frame_id=frame_id, sharpness=sharpness, phash=phash,
                         thumb=np.full((4, 4), thumb_value, dtype=np.float32),
                         in_event_window=in_event_window)


def index_row(frame_id: str, video_id: str = "v1", source_frame: int = 0, split: str = "train",
              sharpness: float = 10.0, status: str = "kept", t_s: float | None = None) -> dict:
    """Return one frames_index row whose image lives at ``<video_id>/<frame_id>.jpg``."""
    return {"frame_id": frame_id, "video_id": video_id, "split": split, "category": "con_arma",
            "location_id": "P1", "camera_id": "C1", "source_frame": str(source_frame),
            "t_s": f"{source_frame / 25 if t_s is None else t_s:.3f}",
            "rel_path": f"{video_id}/{frame_id}.jpg", "width": "32", "height": "32",
            "sharpness": f"{sharpness:.3f}", "luma_mean": "100.0", "saturated_pct": "0.0",
            "diff_prev": "", "status": status, "discard_reason": "", "flags": ""}


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Write ``rows`` (extra keys ignored) with a header to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """Return the rows of the CSV at ``path``."""
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


class FakeLoader:
    """Fake FeatureLoader: ``images`` maps a file name to a gray array, or None (unreadable)."""

    def __init__(self, images: dict[str, np.ndarray | None]):
        self.images = images
        self.calls: list[tuple[Path, int]] = []

    def __call__(self, path: Path, thumb_size: int) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append((path, thumb_size))
        array = self.images[path.name]
        if array is None:
            raise OSError(f"cannot decode {path.name}")
        return array, array
