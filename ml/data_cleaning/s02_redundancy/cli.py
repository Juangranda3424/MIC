"""CLI: flag near-duplicate frames per video and write redundancy_index.csv.

Reads frames_index.csv (only ``kept`` frames take part), hashes every frame
(64-bit pHash) and compares gray thumbnails (MSE). Within each video, in
frame order, near-identical frames form a group; the sharpest one is the
representative and the rest are marked ``redundant``, except inside event
windows, where every frame is kept. Flag, don't delete: no file is removed.

Event windows come from ``--event-windows`` (CSV ``video_id,start_s,end_s``),
or from ``ml/datasets/interim/event_windows.csv`` when that file exists;
without them no frame is protected and the summary says so.

With ``apply: false`` in the config (default) the run is report-only: every
row stays ``selected=true``. Measure first (``python -m
ml.data_cleaning.s02_redundancy.review``), then switch ``apply`` on.

Exit codes: 0 ok, 1 a frame could not be read (the index is still written) or
a config rule broke, 2 unreadable or invalid inputs.

Usage:
    python -m ml.data_cleaning.s02_redundancy \\
        [--index ml/datasets/interim/frames_index.csv] \\
        [--frames-dir ml/datasets/interim/frames] \\
        [--config ml/data_cleaning/s02_redundancy/config/redundancy_config.json] \\
        [--event-windows ml/datasets/interim/event_windows.csv] \\
        [--output ml/datasets/interim/redundancy_index.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..common.csv_io import read_rows, write_rows_atomic
from .adapters.event_windows import read_event_windows
from .adapters.image_features import load_features
from .adapters.json_config import load_config
from .application.find_redundancy import (
    INDEX_COLUMNS, OUTPUT_COLUMNS, find_redundancy, summary_lines,
)
from .domain.errors import RedundancyError
from .ports import FeatureLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INTERIM = PROJECT_ROOT / "ml/datasets/interim"
DEFAULT_INDEX = INTERIM / "frames_index.csv"
DEFAULT_FRAMES_DIR = INTERIM / "frames"
DEFAULT_EVENT_WINDOWS = INTERIM / "event_windows.csv"
DEFAULT_OUTPUT = INTERIM / "redundancy_index.csv"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/redundancy_config.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--event-windows", type=Path, default=None,
                        help="CSV video_id,start_s,end_s (default: "
                             "ml/datasets/interim/event_windows.csv when it exists).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, loader: FeatureLoader = load_features) -> int:
    """Run the redundancy stage end to end; return the exit code (see module docstring)."""
    args = parse_args(argv)
    try:
        config = load_config(args.config)
        index = read_rows(args.index, INDEX_COLUMNS, "frames index")
        windows_path = args.event_windows
        if windows_path is None and DEFAULT_EVENT_WINDOWS.is_file():
            windows_path = DEFAULT_EVENT_WINDOWS
        windows = read_event_windows(windows_path) if windows_path else None
        result = find_redundancy(index, args.frames_dir, config, loader, windows,
                                 on_video=_progress)
    except RedundancyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:  # JSONDecodeError is a ValueError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    write_rows_atomic(result.rows, args.output, OUTPUT_COLUMNS)
    for message in result.failures:
        print(f"ERROR: unreadable frame {message}", file=sys.stderr)
    for line in summary_lines(result, config):
        print(line)
    if windows_path:
        print(f"event windows read from {windows_path.resolve()}")
    print(f"redundancy index written to {args.output.resolve()}")
    return 1 if result.failures else 0


def _progress(number: int, total: int, video_id: str, frames: int) -> None:
    """Print one progress line every 25 videos (and the last) to stderr."""
    if number % 25 == 0 or number == total:
        print(f"[{number}/{total}] {video_id}: {frames} kept frames", file=sys.stderr,
              flush=True)
