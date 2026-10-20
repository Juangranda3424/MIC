"""CLI: calibrate the extract flag thresholds from frames judged by hand.

Workflow:
  1. ``sample``: draw N kept frames (default 100, seed 42) from
     frames_index.csv, stratified by camera. Writes calibration_sample.csv
     (empty ``judgment`` column) and calibration_sample.html (images labelled
     with frame_id only, metrics hidden). A sample with any judgment filled is
     never overwritten unless ``--overwrite``.
  2. Judge every frame in the CSV: ``good``, or ``blurry``, ``dark``,
     ``saturated`` joined with ``;``.
  3. ``fit``: propose one threshold per flag and print the scores. ``--write``
     stores them in the ``flags`` block of extract_config.json.

Exit codes: 0 ok, 1 a calibration rule broke (invalid judgments, sample size
out of range), 2 unreadable or invalid inputs or a refused overwrite.

Usage:
    python -m ml.data_cleaning.extract.calibrate sample [--size 100] [--seed 42] \\
        [--index ml/datasets/interim/frames_index.csv] \\
        [--frames-dir ml/datasets/interim/frames] \\
        [--out-dir ml/datasets/interim/calibration] [--overwrite]
    python -m ml.data_cleaning.extract.calibrate fit \\
        [--sample ml/datasets/interim/calibration/calibration_sample.csv] \\
        [--config ml/data_cleaning/extract/config/extract_config.json] [--write]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from ..adapters.calibration_io import has_judgments, save_flags, write_sample, write_sample_html
from ..adapters.csv_io import read_rows
from ..application.calibrate import (
    SAMPLE_COLUMNS, build_sample, fit_flags, fit_lines, flag_thresholds,
)
from ..cli import DEFAULT_CONFIG, DEFAULT_FRAMES_DIR, DEFAULT_INDEX, PROJECT_ROOT
from ..domain.errors import ExtractError

DEFAULT_OUT_DIR = PROJECT_ROOT / "ml/datasets/interim/calibration"
SAMPLE_CSV = "calibration_sample.csv"
SAMPLE_HTML = "calibration_sample.html"
INDEX_REQUIRED = SAMPLE_COLUMNS[:-1] + ["status"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample", help="Draw the frames to judge.")
    sample.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    sample.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    sample.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sample.add_argument("--size", type=int, default=100)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--overwrite", action="store_true",
                        help="Replace a sample that already holds judgments.")
    fit = sub.add_parser("fit", help="Propose thresholds from the judged sample.")
    fit.add_argument("--sample", type=Path, default=DEFAULT_OUT_DIR / SAMPLE_CSV)
    fit.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    fit.add_argument("--write", action="store_true",
                     help="Store the proposed thresholds in the config flags block.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run ``sample`` or ``fit``; return the exit code (see module docstring)."""
    args = parse_args(argv)
    try:
        return _sample(args) if args.command == "sample" else _fit(args)
    except ExtractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:  # JSONDecodeError is a ValueError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def _sample(args: argparse.Namespace) -> int:
    """Write the sample CSV and HTML; refuse to replace judged work."""
    csv_path = args.out_dir / SAMPLE_CSV
    if has_judgments(csv_path) and not args.overwrite:
        print(f"ERROR: {csv_path} already holds judgments; pass --overwrite to replace it",
              file=sys.stderr)
        return 2
    rows = read_rows(args.index, INDEX_REQUIRED, "frames index")
    sample = build_sample(rows, args.size, args.seed)
    write_sample(sample, csv_path, SAMPLE_COLUMNS)
    write_sample_html(sample, args.out_dir / SAMPLE_HTML, args.frames_dir)
    counts = Counter(row["camera_id"] for row in sample)
    print(f"sampled {len(sample)} kept frames (seed {args.seed}): "
          + ", ".join(f"{camera}: {n}" for camera, n in sorted(counts.items())))
    print(f"sample written to {csv_path.resolve()}")
    print(f"gallery written to {(args.out_dir / SAMPLE_HTML).resolve()}")
    return 0


def _fit(args: argparse.Namespace) -> int:
    """Print the proposed thresholds and store them with ``--write``."""
    rows = read_rows(args.sample, SAMPLE_COLUMNS, "calibration sample")
    report = fit_flags(rows)
    for line in fit_lines(report):
        print(line)
    flags = flag_thresholds(report)
    if args.write:
        save_flags(args.config, flags)
        print(f"flags written to {args.config.resolve()}: {flags}")
    else:
        print(f"dry run: proposed flags {flags}; pass --write to store them")
    return 0
