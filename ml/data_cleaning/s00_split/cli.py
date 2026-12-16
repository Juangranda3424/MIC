"""CLI: assign manifest videos to train/val/test by group and guard the frozen test.

Reads manifest.csv and a JSON config that assigns every group (by default
``location_id``) to exactly one split, then writes split_assignment.csv with
one row per accepted or pending_label video. Excluded videos are skipped and
counted. The run fails (exit 1) on an unassigned group, a group in two
splits, a category missing from a split (skipped when the config sets
``"require_category_coverage": false``, e.g. a train-only dataset), a sha256 in
two splits, or a test set that differs from the frozen one. Shared subjects and
cameras missing from a split are printed as warnings only.

``--freeze`` records the current test set in the config; ``--unfreeze``
clears it. Both rewrite the config file, which is committed to git.

Usage:
    python -m ml.data_cleaning.s00_split \\
        --manifest ml/datasets/interim/manifest.csv \\
        --config ml/data_cleaning/s00_split/config/split_groups.json \\
        --output ml/datasets/interim/split_assignment.csv [--freeze | --unfreeze]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapters.csv_io import read_manifest, write_assignment
from .adapters.json_config import load_config, save_config
from .application.assign_splits import assign_splits, freeze_test, summary_lines, unfreeze_test
from .domain.assignment import OUTPUT_COLUMNS
from .domain.errors import SplitError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = PROJECT_ROOT / "ml/datasets/interim/manifest.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/interim/split_assignment.csv"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/split_groups.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    freeze = parser.add_mutually_exclusive_group()
    freeze.add_argument("--freeze", action="store_true",
                        help="Record the current test set in the config.")
    freeze.add_argument("--unfreeze", action="store_true",
                        help="Clear the frozen test set in the config (explicit).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the split stage end to end.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.

    Returns:
        Exit code: 0 ok, 1 a split or config rule failed, 2 unreadable or invalid
        manifest/config files.
    """
    args = parse_args(argv)
    try:
        config = load_config(args.config)
        required = [c for c in OUTPUT_COLUMNS if c != "split"] + ["status", config.group_key]
        rows = read_manifest(args.manifest, list(dict.fromkeys(required)))
    except SplitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:  # JSONDecodeError is a ValueError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.unfreeze:
        config = unfreeze_test(config)
        save_config(config, args.config)
        print(f"test freeze cleared in {args.config}")
    try:
        result = assign_splits(rows, config)
    except SplitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for warning in result.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    write_assignment(result.rows, args.output)
    if args.freeze:
        config = freeze_test(config, result)
        save_config(config, args.config)
        print(f"test frozen: {len(config.frozen_test)} videos recorded in {args.config}")
    for line in summary_lines(result):
        print(line)
    print(f"split assignment written to {args.output.resolve()}")
    return 0
