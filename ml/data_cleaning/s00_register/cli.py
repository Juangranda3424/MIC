"""CLI: register a folder of videos into manifest.csv.

Walks the input root for video files, hashes them (streaming sha256), probes
them with ffprobe and writes one CSV row per video. Metadata encoded in the
file name (camera, location, subject) is parsed with a configurable regex.
The raw class (top-level folder, else the name prefix such as ``AF``) is kept
in ``source_category`` and mapped to a unified ``category``
(arma_de_fuego, cuchillo, objeto_no_peligroso, sin_objeto).
A ``label.json`` next to the video only sets ``has_label_json``; datasets
without it work too. Each row also carries the ffprobe fields and a
video-level ``status`` (accepted / pending_label / excluded) with an
``exclusion_reason`` code (see ``evaluate_row``). ``--environment``
(e.g. interior) and ``--license`` (dataset license or consent reference) are
applied to every row of the run; they stay blank when omitted, and a blank
license excludes the row with ``missing_license``.

The input root is strictly read-only; the output must live outside of it.

Usage:
    python -m ml.data_cleaning.s00_register \\
        --input /path/to/videos \\
        --output ml/datasets/interim/manifest.csv \\
        --source public \\
        --license "CC BY-NC 3.0"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .adapters.csv_manifest import write_manifest
from .adapters.ffprobe_probe import probe_video
from .application.build_manifest import build_manifest, summary_lines
from .domain.naming import DEFAULT_NAME_REGEX
from .ports import VideoProbe

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/interim/manifest.csv"


def print_summary(rows: list[dict], stats: dict) -> None:
    """Print the run summary to stdout."""
    for line in summary_lines(rows, stats):
        print(line)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Root folder with videos.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", default="public")
    parser.add_argument("--environment", default="",
                        help="Recording environment applied to every row (e.g. interior).")
    parser.add_argument("--license", default="",
                        help="License or consent reference applied to every row (e.g. 'CC BY-NC 3.0').")
    parser.add_argument("--name-regex", default=DEFAULT_NAME_REGEX,
                        help="Regex with groups camera, location, subject.")
    parser.add_argument("--strict", action="store_true",
                        help="Exit non-zero on ffprobe failures or duplicates.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, probe: VideoProbe = probe_video) -> int:
    """Run the register stage end to end.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.
        probe: Video probe; inject a fake in tests.

    Returns:
        Exit code: 0 ok, 1 strict failure (probe failures or duplicates),
        2 invalid input/output paths.
    """
    args = parse_args(argv)
    root = args.input.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        print(f"ERROR: input is not a directory: {root}", file=sys.stderr)
        return 2
    if output == root or root in output.parents:
        print("ERROR: output must not be inside the input root.", file=sys.stderr)
        return 2
    rows, stats = build_manifest(
        root, args.source, args.name_regex, probe=probe, environment=args.environment,
        license_or_consent=args.license,
    )
    write_manifest(rows, output)
    print_summary(rows, stats)
    print(f"manifest written to {output}")
    if args.strict and (stats["probe_failures"] or stats["duplicates"]):
        print("STRICT: failing (ffprobe failures or duplicates).", file=sys.stderr)
        return 1
    return 0
