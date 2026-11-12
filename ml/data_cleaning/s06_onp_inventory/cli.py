"""CLI: inventory of reviewed non-dangerous objects and the gaps to record (stage 6).

Reads one or more label versions written by ``s05_import_labels`` after the
CVAT review (``frames.csv``, ``boxes.csv``, ``meta.json``) and counts the
reviewed ``objeto_no_peligroso`` boxes per object of the list, split and
dataset. Every object appears, zeros included. A cell (object, split) whose
instances summed over the datasets are below the split minimum is a gap: the
own recordings plan (``recording_plan/``) fills it.

Outputs ``inventory.csv`` (object x split x dataset: instances, distinct
frames, distinct videos), ``gaps.csv`` (object x split below the minimum,
with the count per dataset) and ``meta.json`` in ``--output-dir`` (default
``ml/datasets/reports/onp_inventory``).

Exit codes: 0 inventory written (gaps are information, not a failure);
2 unreadable or invalid inputs (missing file or column, unknown object key,
split or box source, duplicated dataset name, negative minimum, malformed
``--labels``). Nothing is written on exit 2.

Usage:
    python -m ml.data_cleaning.s06_onp_inventory \\
        --labels uclm=ml/datasets/labels/v2 --labels mock_attack=ml/datasets/mock_attack/labels/v2 \\
        [--min-train 30] [--min-val 10] [--min-test 10] [--output-dir ...]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .adapters.io import write_outputs
from .application.build_report import build_meta, parse_labels_arg, read_dataset, summary_lines
from .domain.inventory import DEFAULT_MINIMUMS, build_inventory

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/reports/onp_inventory"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", action="append", required=True, metavar="NAME=DIR",
                        help="Labels version folder of one dataset (frames.csv, boxes.csv, "
                             "meta.json); repeat per dataset. Without NAME= the folder name "
                             "is the dataset name.")
    parser.add_argument("--min-train", type=int, default=DEFAULT_MINIMUMS["train"],
                        help="Reviewed instances per object below which train is a gap "
                             "(default %(default)s).")
    parser.add_argument("--min-val", type=int, default=DEFAULT_MINIMUMS["val"],
                        help="Same for val (default %(default)s).")
    parser.add_argument("--min-test", type=int, default=DEFAULT_MINIMUMS["test"],
                        help="Same for test (default %(default)s).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Where inventory.csv, gaps.csv and meta.json are written "
                             "(default ml/datasets/reports/onp_inventory).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the inventory stage end to end; return the exit code (see module docstring)."""
    args = parse_args(argv)
    started = time.monotonic()
    minimums = {"train": args.min_train, "val": args.min_val, "test": args.min_test}
    try:
        datasets, inputs = [], {}
        for value in args.labels:
            name, labels_dir = parse_labels_arg(value)
            dataset, entry = read_dataset(name, labels_dir)
            datasets.append(dataset)
            inputs[name] = entry
        result = build_inventory(datasets, minimums)
    except (OSError, ValueError) as exc:  # InventoryError is a ValueError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    runtime = round(time.monotonic() - started, 1)
    meta = build_meta(result, inputs, minimums, runtime)
    inventory_path, gaps_path, meta_path = write_outputs(args.output_dir, result.rows,
                                                         result.gaps, meta)
    for line in summary_lines(result):
        print(line)
    print(f"inventory written to {inventory_path}")
    print(f"gaps written to {gaps_path}")
    print(f"meta written to {meta_path} ({runtime} s)")
    return 0
