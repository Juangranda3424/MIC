"""CLI: sample frames from every split video and write frames_index.csv.

Joins split_assignment.csv with manifest.csv (only accepted, assigned videos),
samples each video with ffmpeg at the configured fps into
``<frames-dir>/<video_id>/``, computes technical metrics per frame and
classifies it. With an image-sequence profile (``--profile`` whose
``input_kind`` is ``frames``) there is no ffmpeg: the images of each segment
are copied from the folder named by the manifest ``rel_path``, ``source_frame``
is the frame number in the image name and ``t_s = source_frame / fps``. Flag, don't delete: every extracted file stays on disk; the
index ``status`` column marks black, frozen or corrupt frames as discarded.

The raw videos root is never written to: a frames dir or index inside
``--input`` is refused. A frames dir with content is refused unless
``--overwrite``, which deletes only a frames dir this CLI created (it holds
a marker file). ``--limit N`` processes the first N videos (smoke runs).

Exit codes: 0 ok, 1 a video failed or a config rule broke, 2 unreadable or
invalid inputs or unsafe output paths.

Usage:
    python -m ml.data_cleaning.s01_extract --input "<raw videos root>" \\
        [--manifest ml/datasets/interim/manifest.csv] \\
        [--assignment ml/datasets/interim/split_assignment.csv] \\
        [--config ml/data_cleaning/s01_extract/config/extract_config.json] \\
        [--frames-dir ml/datasets/interim/frames] \\
        [--index ml/datasets/interim/frames_index.csv] [--profile uclm] \\
        [--overwrite] [--limit N]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from ..common.profile import DatasetProfile, load_profile
from .adapters.csv_io import read_rows, write_index
from .adapters.ffmpeg_extractor import FfmpegExtractor
from .adapters.image_sequence import ImageSequenceExtractor
from .adapters.image_loader import load_gray
from .adapters.json_config import load_config
from .application.extract_frames import (
    ASSIGNMENT_COLUMNS, INDEX_COLUMNS, MANIFEST_COLUMNS, VideoJob, extract_frames, plan_jobs,
    summary_lines,
)
from .domain.errors import ExtractError
from .ports import FrameExtractor, FrameLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = PROJECT_ROOT / "ml/datasets/interim/manifest.csv"
DEFAULT_ASSIGNMENT = PROJECT_ROOT / "ml/datasets/interim/split_assignment.csv"
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "ml/datasets/interim/frames"
DEFAULT_INDEX = PROJECT_ROOT / "ml/datasets/interim/frames_index.csv"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/extract_config.json"
DEFAULT_PROFILE = "uclm"

# Marks a frames dir as created by this CLI, so --overwrite never deletes a foreign dir.
MARKER = ".extract_frames"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True,
                        help="Raw videos root that manifest rel_path is relative to.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--assignment", type=Path, default=DEFAULT_ASSIGNMENT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--profile", default=DEFAULT_PROFILE,
                        help="Dataset profile: name in ml/data_cleaning/profiles/ or path to a "
                             ".json file. Its input_kind picks the extractor: video (ffmpeg) "
                             "or frames (copy the images of each segment). Default: uclm.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete the existing frames dir (created by this CLI) first.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N videos (smoke runs).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, extractor: FrameExtractor | None = None,
         loader: FrameLoader = load_gray) -> int:
    """Run the extract stage end to end.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.
        extractor: Frame extractor; None picks it from the profile (ffmpeg for
            video). Inject a fake in tests.
        loader: Gray frame loader; inject a fake in tests.

    Returns:
        Exit code: 0 ok, 1 a video failed or a config rule broke, 2 unreadable
        or invalid inputs or unsafe output paths.
    """
    args = parse_args(argv)
    problem = _check_paths(args)
    if problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 2
    try:
        profile = load_profile(args.profile)
        config = load_config(args.config)
        manifest = read_rows(args.manifest, MANIFEST_COLUMNS, "manifest")
        assignment = read_rows(args.assignment, ASSIGNMENT_COLUMNS, "assignment")
    except ExtractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:  # JSONDecodeError is a ValueError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    jobs, skipped, failures = plan_jobs(manifest, assignment)
    if args.limit is not None:
        jobs = jobs[:args.limit]
    _prepare_frames_dir(args.frames_dir, args.overwrite)
    result = extract_frames(jobs, args.input, args.frames_dir, config,
                            extractor or make_extractor(profile), loader, on_video=_progress)
    result.skipped.extend(skipped)
    result.failures[:0] = failures
    write_index(result.rows, args.index, INDEX_COLUMNS)
    for message in result.skipped:
        print(f"WARNING: skipped {message}", file=sys.stderr)
    for message in result.failures:
        print(f"ERROR: failed {message}", file=sys.stderr)
    for line in summary_lines(result):
        print(line)
    print(f"frames written to {args.frames_dir.resolve()}")
    print(f"frames index written to {args.index.resolve()}")
    return 1 if result.failures else 0


def make_extractor(profile: DatasetProfile) -> FrameExtractor:
    """Return the extractor for the profile's input kind (ffmpeg for video)."""
    if profile.input_kind == "frames":
        return ImageSequenceExtractor(profile.frames)
    return FfmpegExtractor()


def _check_paths(args: argparse.Namespace) -> str | None:
    """Return why the paths are unsafe or invalid, or None when they are fine."""
    if args.limit is not None and args.limit < 1:
        return f"--limit must be >= 1, got {args.limit}"
    if not args.input.is_dir():
        return f"input root is not a directory: {args.input}"
    root = args.input.resolve()
    frames = args.frames_dir.resolve()
    if frames.is_relative_to(root) or args.index.resolve().is_relative_to(root):
        return f"outputs must not be inside the raw videos root {root}"
    if root.is_relative_to(frames):
        return f"frames dir {frames} contains the raw videos root"
    if frames.exists() and not frames.is_dir():
        return f"frames dir is not a directory: {frames}"
    if frames.is_dir() and any(frames.iterdir()):
        if not args.overwrite:
            return f"frames dir {frames} is not empty; pass --overwrite to replace it"
        if not (frames / MARKER).is_file():
            return f"frames dir {frames} was not created by this CLI (no {MARKER}); refusing"
    return None


def _prepare_frames_dir(frames_dir: Path, overwrite: bool) -> None:
    """Empty the frames dir when overwriting (already checked safe) and mark it as ours."""
    if overwrite and frames_dir.is_dir():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    (frames_dir / MARKER).write_text("created by python -m ml.data_cleaning.s01_extract\n",
                                     encoding="utf-8")


def _progress(number: int, total: int, job: VideoJob, frames: int, error: str | None) -> None:
    """Print one progress line per video to stderr."""
    status = f"FAILED ({error})" if error else f"{frames} frames"
    print(f"[{number}/{total}] {job.video_id}: {status}", file=sys.stderr, flush=True)
