"""Application: the "extract frames" use case (plan jobs, sample, measure, classify).

Flag, don't delete: every extracted file stays on disk and gets one index
row; the ``status`` column decides what later stages use.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..domain.config import ExtractConfig
from ..domain.errors import ExtractError
from ..domain.metrics import compute_metrics
from ..domain.rules import KEPT, FrameDecision, classify, corrupt_decision
from ..domain.sampling import sampling_step
from ..ports import ExtractedFrame, ExtractionFailed, FrameExtractor, FrameLoader

INDEX_COLUMNS = [
    "frame_id", "video_id", "split", "category", "location_id", "camera_id", "source_frame",
    "t_s", "rel_path", "width", "height", "sharpness", "luma_mean", "saturated_pct",
    "diff_prev", "status", "discard_reason", "flags",
]
MANIFEST_COLUMNS = ["video_id", "rel_path", "fps", "status"]
ASSIGNMENT_COLUMNS = ["video_id", "category", "location_id", "camera_id", "split"]

_SPLIT_ORDER = ("train", "val", "test")
_ACCEPTED = "accepted"


@dataclass(frozen=True)
class VideoJob:
    """One video to extract: where it lives and the labels copied to every frame row."""

    video_id: str
    split: str
    category: str
    location_id: str
    camera_id: str
    rel_path: str
    fps: float


@dataclass
class ExtractResult:
    """Outcome of an extract run: index rows plus per-video failures and skips."""

    rows: list[dict] = field(default_factory=list)
    videos_ok: int = 0
    failures: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


ProgressCallback = Callable[[int, int, VideoJob, int, "str | None"], None]


def plan_jobs(manifest_rows: Iterable[Mapping], assignment_rows: Iterable[Mapping]
              ) -> tuple[list[VideoJob], list[str], list[str]]:
    """Join split_assignment with the manifest into jobs sorted by video_id.

    Only assigned videos are planned. A video not ``accepted`` in the manifest
    is skipped; one missing from the manifest or with an invalid fps is a
    failure, so it is reported instead of silently dropped.

    Returns:
        ``(jobs, skipped, failures)``; messages start with ``<video_id>:``.
    """
    manifest = {row["video_id"]: row for row in manifest_rows}
    jobs, skipped, failures = [], [], []
    for row in sorted(assignment_rows, key=lambda r: r["video_id"]):
        video_id = row["video_id"]
        entry = manifest.get(video_id)
        if entry is None:
            failures.append(f"{video_id}: not found in the manifest")
            continue
        if entry["status"] != _ACCEPTED:
            skipped.append(f"{video_id}: manifest status is {entry['status']!r}")
            continue
        fps = _positive_float(entry["fps"])
        if fps is None:
            failures.append(f"{video_id}: invalid fps {entry['fps']!r} in the manifest")
            continue
        jobs.append(VideoJob(video_id, row["split"], row["category"], row["location_id"],
                             row["camera_id"], entry["rel_path"], fps))
    return jobs, skipped, failures


def extract_frames(jobs: Iterable[VideoJob], input_root: Path, frames_dir: Path,
                   config: ExtractConfig, extractor: FrameExtractor, loader: FrameLoader,
                   on_video: ProgressCallback | None = None) -> ExtractResult:
    """Extract, measure and classify the frames of every job.

    Each video is sampled into ``<frames_dir>/<video_id>/``. A video that
    cannot be extracted is recorded as a failure and the run goes on.

    Args:
        jobs: Planned videos.
        input_root: Raw videos root that ``rel_path`` is relative to (read only).
        frames_dir: Output root for the frame files.
        config: Validated extract config.
        extractor: Samples one video to files.
        loader: Loads one frame file as gray.
        on_video: Optional progress hook ``(i, n, job, frames, error)``.
    """
    jobs = list(jobs)
    result = ExtractResult()
    for number, job in enumerate(jobs, start=1):
        error = None
        try:
            frames = _extract_video(job, input_root, frames_dir, config, extractor)
        except (ExtractionFailed, ExtractError, OSError) as exc:
            error = f"{job.video_id}: {exc}"
            result.failures.append(error)
            frames = []
        else:
            result.rows.extend(_frame_rows(job, frames, frames_dir, config, loader))
            result.videos_ok += 1
        if on_video is not None:
            on_video(number, len(jobs), job, len(frames), error)
    return result


def summary_lines(result: ExtractResult) -> list[str]:
    """Return the human-readable run summary, one line per item."""
    rows = result.rows
    kept = sum(1 for r in rows if r["status"] == KEPT)
    reasons = Counter(r["discard_reason"] for r in rows if r["discard_reason"])
    flags = Counter(flag for r in rows if r["flags"] for flag in r["flags"].split(";"))
    lines = [
        f"videos: processed {result.videos_ok}, failed {len(result.failures)}, "
        f"skipped {len(result.skipped)}",
        f"frames: {len(rows)} (kept {kept}, discarded {len(rows) - kept})",
        f"discarded by reason: {dict(sorted(reasons.items()))}",
        f"flags: {dict(sorted(flags.items()))}",
    ]
    splits = {r["split"] for r in rows}
    for split in [s for s in _SPLIT_ORDER if s in splits] + sorted(splits - set(_SPLIT_ORDER)):
        in_split = [r for r in rows if r["split"] == split]
        split_kept = sum(1 for r in in_split if r["status"] == KEPT)
        lines.append(f"{split}: {len(in_split)} frames ({split_kept} kept)")
    return lines


def _extract_video(job: VideoJob, input_root: Path, frames_dir: Path, config: ExtractConfig,
                   extractor: FrameExtractor) -> list[ExtractedFrame]:
    """Sample one video; a missing file (or image folder) or zero frames is a failure."""
    video = input_root / job.rel_path
    if getattr(extractor, "source_is_dir", False):
        if not video.is_dir():
            raise ExtractionFailed(f"image folder not found: {job.rel_path}")
    elif not video.is_file():
        raise ExtractionFailed(f"video file not found: {job.rel_path}")
    step = sampling_step(job.fps, config.fps)
    frames = extractor(video, frames_dir / job.video_id, job.video_id, step,
                       config.jpeg_quality)
    if not frames:
        raise ExtractionFailed("no frames extracted")
    return frames


def _frame_rows(job: VideoJob, frames: list[ExtractedFrame], frames_dir: Path,
                config: ExtractConfig, loader: FrameLoader) -> list[dict]:
    """Measure and classify the frames of one video, in source order."""
    rows = []
    previous: np.ndarray | None = None
    for frame in frames:
        try:
            gray = loader(frame.path)
        except OSError:
            # Undecodable: discard it and do not compare the next frame across the gap.
            rows.append(_row(job, frame, frames_dir, None, None, corrupt_decision()))
            previous = None
            continue
        metrics = compute_metrics(gray, previous, config.saturation_value)
        rows.append(_row(job, frame, frames_dir, gray, metrics, classify(metrics, config)))
        previous = gray
    return rows


def _row(job: VideoJob, frame: ExtractedFrame, frames_dir: Path, gray: np.ndarray | None,
         metrics, decision: FrameDecision) -> dict:
    """Build one index row; metric columns stay empty for a corrupt frame."""
    height, width = gray.shape if gray is not None else ("", "")
    return {
        "frame_id": frame.path.stem,
        "video_id": job.video_id,
        "split": job.split,
        "category": job.category,
        "location_id": job.location_id,
        "camera_id": job.camera_id,
        "source_frame": frame.source_frame,
        "t_s": f"{frame.source_frame / job.fps:.3f}",
        "rel_path": frame.path.relative_to(frames_dir).as_posix(),
        "width": width,
        "height": height,
        "sharpness": _fmt(metrics.sharpness if metrics else None),
        "luma_mean": _fmt(metrics.luma_mean if metrics else None),
        "saturated_pct": _fmt(metrics.saturated_pct if metrics else None),
        "diff_prev": _fmt(metrics.diff_prev if metrics else None),
        "status": decision.status,
        "discard_reason": decision.discard_reason or "",
        "flags": ";".join(decision.flags),
    }


def _fmt(value: float | None) -> str:
    """Format a metric with 3 decimals; None becomes an empty cell."""
    return "" if value is None else f"{value:.3f}"


def _positive_float(text: str) -> float | None:
    """Parse a positive float, or return None for empty, invalid or non-positive text."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None
