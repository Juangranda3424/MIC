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

Own ``ONP`` takes: ``--take-objects`` reads a take table with ``take_id`` and
``object_used`` (the filled ``recording_plan/shot_list.csv``) and adds the
column ``onp_object`` (the declared object key, blank for other categories).
An unknown object key, a take listed twice, an object on a non-ONP take or an
ONP take without an object exits 2 with every error and writes nothing.
Without the option the manifest has no ``onp_object`` column.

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
from collections import Counter
from pathlib import Path

from ..common.csv_io import read_rows
from ..common.profile import load_profile
from .adapters.csv_manifest import write_manifest
from .adapters.ffprobe_probe import probe_video
from .application.build_manifest import build_manifest, summary_lines
from .domain.take_objects import (
    ONP_OBJECT_COLUMN, TAKE_OBJECT_COLUMNS, assign_onp_objects, parse_take_objects,
)
from .domain.video_record import COLUMNS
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
    parser.add_argument("--take-objects", type=Path, default=None,
                        help="Take table (take_id, object_used), e.g. the filled "
                             "recording_plan/shot_list.csv: adds the onp_object column.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, probe: VideoProbe = probe_video) -> int:
    """Run the register stage end to end.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.
        probe: Video probe; inject a fake in tests.

    Returns:
        Exit code: 0 ok, 1 strict failure (probe failures or duplicates),
        2 invalid profile, input/output paths or take objects.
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
    take_objects = None
    if args.take_objects is not None:
        try:
            table = read_rows(args.take_objects, TAKE_OBJECT_COLUMNS, "take objects")
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        take_objects, errors = parse_take_objects(table, str(args.take_objects))
        if errors:
            return _report(errors)
    rows, stats = build_manifest(
        root, args.source or profile.source, args.name_regex or profile.name_regex, probe=probe,
        environment=args.environment, profile=profile,
    )
    columns = COLUMNS
    if take_objects is not None:
        errors = assign_onp_objects(rows, take_objects, str(args.take_objects))
        if errors:
            return _report(errors)
        columns = COLUMNS + [ONP_OBJECT_COLUMN]
    print(f"profile: {profile.name}")
    write_manifest(rows, output, columns)
    print_summary(rows, stats)
    if take_objects is not None:
        counts = dict(sorted(Counter(r[ONP_OBJECT_COLUMN] for r in rows
                                     if r[ONP_OBJECT_COLUMN]).items()))
        print(f"by onp_object: {counts}")
    print(f"manifest written to {output}")
    if args.strict and (stats["probe_failures"] or stats["duplicates"]):
        print("STRICT: failing (ffprobe failures or duplicates).", file=sys.stderr)
        return 1
    return 0


def _report(errors: list[str]) -> int:
    """Print every take-object error to stderr; return exit code 2."""
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return 2
