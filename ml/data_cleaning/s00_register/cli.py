"""CLI: register a folder of videos into manifest.csv.

Everything dataset-specific comes from a dataset profile (``--profile``, a
name under ``ml/data_cleaning/profiles/`` or a path to a .json file; default
``uclm``): video extensions, video id rule, the name regex for camera,
location, subject and take, the raw-label to unified ``category`` map
(arma_de_fuego, cuchillo, objeto_no_peligroso, sin_objeto) and where the raw
label is read from (top-level folder and/or name prefix such as ``AF``), the
label file beside each video and the acceptance minimums. License/consent
is not tracked per video: it is stated only in the final dataset card.

Walks the input root for video files, hashes them (streaming sha256), probes
them with ffprobe and writes one CSV row per video. The raw label is kept in
``source_category``. The label file only sets ``has_label_json``; datasets
without labels work too. Each row also carries the ffprobe fields and a
video-level ``status`` (accepted / pending_label / excluded) with an
``exclusion_reason`` code (see ``evaluate_row``). ``--environment``
(e.g. interior) is applied to every row of the run; ``--source`` and
``--name-regex`` override the profile.

Image sequences: with a profile whose ``input_kind`` is ``frames`` the input
is a folder of images (``<segment>_frame_<N>.jpg``) and no ffprobe runs; each
segment is one row (fps declared by the profile, size from the images,
sha256 over the sorted per-image sha256s). With a VOC ``labels`` block a
segment has ``has_label_json=true`` only when every image has its xml beside
it. See the profiles README.

The input root is strictly read-only; the output must live outside of it.

Usage:
    python -m ml.data_cleaning.s00_register \\
        --input /path/to/videos \\
        --output ml/datasets/interim/manifest.csv \\
        --profile uclm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..common.profile import load_profile
from .adapters.csv_manifest import write_manifest
from .adapters.ffprobe_probe import probe_video
from .application.build_manifest import build_manifest, summary_lines
from .ports import VideoProbe

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/interim/manifest.csv"
DEFAULT_PROFILE = "uclm"


def print_summary(rows: list[dict], stats: dict) -> None:
    """Print the run summary to stdout."""
    for line in summary_lines(rows, stats):
        print(line)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Root folder with videos (images for an input_kind frames profile).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--profile", default=DEFAULT_PROFILE,
                        help="Dataset profile: name in ml/data_cleaning/profiles/ or path to a .json file.")
    parser.add_argument("--source", default=None, help="Overrides the profile's source (public/own).")
    parser.add_argument("--environment", default="",
                        help="Recording environment applied to every row (e.g. interior).")
    parser.add_argument("--name-regex", default=None,
                        help="Regex with groups camera, location, subject (optional take); overrides the profile.")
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
        2 invalid profile or input/output paths.
    """
    args = parse_args(argv)
    try:
        profile = load_profile(args.profile)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    root = args.input.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        print(f"ERROR: input is not a directory: {root}", file=sys.stderr)
        return 2
    if output == root or root in output.parents:
        print("ERROR: output must not be inside the input root.", file=sys.stderr)
        return 2
    rows, stats = build_manifest(
        root, args.source or profile.source, args.name_regex or profile.name_regex, probe=probe,
        environment=args.environment, profile=profile,
    )
    print(f"profile: {profile.name}")
    write_manifest(rows, output)
    print_summary(rows, stats)
    print(f"manifest written to {output}")
    if args.strict and (stats["probe_failures"] or stats["duplicates"]):
        print("STRICT: failing (ffprobe failures or duplicates).", file=sys.stderr)
        return 1
    return 0
