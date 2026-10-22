"""CLI: calibrate the extract flag thresholds from frames judged by hand.

Workflow:
  1. ``sample``: draw N kept frames (default 100, seed 42) from
     frames_index.csv, only from ``--splits`` (default train,val: the test
     set never tunes anything), stratified by camera. Writes
     calibration_sample.csv with an empty ``judgment`` column. A sample with
     any judgment filled is never overwritten unless ``--overwrite``.
  2. ``review``: judge every frame in the browser. A local server
     (127.0.0.1 only) shows one frame at a time, metrics hidden, and saves
     each judgment to the CSV: ``good``, or ``blurry``, ``dark``,
     ``saturated`` joined with ``;``. Ctrl+C stops it.
  3. ``fit``: propose one threshold per flag and print the scores. ``--write``
     stores them in the ``flags`` block of extract_config.json.

Exit codes: 0 ok, 1 a calibration rule broke (invalid judgments, sample size
out of range), 2 unreadable or invalid inputs (unknown split, port in use) or a
refused overwrite.

Usage:
    python -m ml.data_cleaning.s01_extract.calibrate sample [--size 100] [--seed 42] \\
        [--index ml/datasets/interim/frames_index.csv] \\
        [--out-dir ml/datasets/interim/calibration] [--splits train,val] [--overwrite]
    python -m ml.data_cleaning.s01_extract.calibrate review \\
        [--sample ml/datasets/interim/calibration/calibration_sample.csv] \\
        [--frames-dir ml/datasets/interim/frames] [--port 8765] [--no-browser]
    python -m ml.data_cleaning.s01_extract.calibrate fit \\
        [--sample ml/datasets/interim/calibration/calibration_sample.csv] \\
        [--config ml/data_cleaning/s01_extract/config/extract_config.json] [--write]
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from collections import Counter
from pathlib import Path

from ..adapters.calibration_io import has_judgments, read_sample, save_flags, save_sample
from ..adapters.review_server import ReviewStore, make_server
from ..adapters.csv_io import read_rows
from ..application.calibrate import (
    SAMPLE_COLUMNS, build_sample, fit_flags, fit_lines, flag_thresholds,
)
from ..cli import DEFAULT_CONFIG, DEFAULT_FRAMES_DIR, DEFAULT_INDEX, PROJECT_ROOT
from ..domain.calibration import DEFAULT_SPLITS, parse_splits
from ..domain.errors import ExtractError

DEFAULT_OUT_DIR = PROJECT_ROOT / "ml/datasets/interim/calibration"
SAMPLE_CSV = "calibration_sample.csv"
STALE_HTML = "calibration_sample.html"  # static grid written by earlier versions
INDEX_REQUIRED = SAMPLE_COLUMNS[:-1] + ["status"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample", help="Draw the frames to judge.")
    sample.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    sample.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sample.add_argument("--size", type=int, default=100)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--splits", default=",".join(DEFAULT_SPLITS),
                        help="Comma list of splits to sample from (default: train,val).")
    sample.add_argument("--overwrite", action="store_true",
                        help="Replace a sample that already holds judgments.")
    review = sub.add_parser("review", help="Judge the sample in the browser (localhost only).")
    review.add_argument("--sample", type=Path, default=DEFAULT_OUT_DIR / SAMPLE_CSV)
    review.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    review.add_argument("--port", type=int, default=8765, help="0 picks a free port.")
    review.add_argument("--no-browser", action="store_true",
                        help="Only print the URL; do not open a browser.")
    fit = sub.add_parser("fit", help="Propose thresholds from the judged sample.")
    fit.add_argument("--sample", type=Path, default=DEFAULT_OUT_DIR / SAMPLE_CSV)
    fit.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    fit.add_argument("--write", action="store_true",
                     help="Store the proposed thresholds in the config flags block.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run ``sample``, ``review`` or ``fit``; return the exit code (see module docstring)."""
    args = parse_args(argv)
    commands = {"sample": _sample, "review": _review, "fit": _fit}
    try:
        return commands[args.command](args)
    except ExtractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:  # JSONDecodeError is a ValueError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def _sample(args: argparse.Namespace) -> int:
    """Write the sample CSV from the chosen splits; refuse to replace judged work."""
    try:
        splits = parse_splits(args.splits)
    except ExtractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    csv_path = args.out_dir / SAMPLE_CSV
    if has_judgments(csv_path) and not args.overwrite:
        print(f"ERROR: {csv_path} already holds judgments; pass --overwrite to replace it",
              file=sys.stderr)
        return 2
    rows = read_rows(args.index, INDEX_REQUIRED, "frames index")
    sample = build_sample(rows, args.size, args.seed, splits)
    replacing = csv_path.exists()
    save_sample(sample, csv_path, SAMPLE_COLUMNS)
    if replacing:  # the old static grid no longer matches the new sample
        (args.out_dir / STALE_HTML).unlink(missing_ok=True)
    cameras = Counter(row["camera_id"] for row in sample)
    per_split = Counter(row["split"] for row in sample)
    print(f"sampled {len(sample)} kept frames from splits {','.join(splits)} "
          f"(seed {args.seed}): " + ", ".join(f"{c}: {n}" for c, n in sorted(cameras.items()))
          + "; " + ", ".join(f"{s}: {n}" for s, n in sorted(per_split.items())))
    print(f"sample written to {csv_path.resolve()}")
    print("judge it with: python -m ml.data_cleaning.s01_extract.calibrate review")
    return 0


def _review(args: argparse.Namespace) -> int:
    """Serve the review page on localhost until Ctrl+C."""
    read_sample(args.sample)  # fail fast (exit 2) on a missing or malformed sample
    server = make_server(ReviewStore(args.sample, args.frames_dir), port=args.port)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(f"reviewing {args.sample.resolve()} at {url} (localhost only); Ctrl+C to stop",
          flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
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
