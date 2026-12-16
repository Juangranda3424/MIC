"""CLI: materialize train / val / test in the Ultralytics layout, with leakage checks (stage 8).

Selects the kept frames of ``frames_index.csv`` (and, with ``--redundancy``,
only rows with ``selected == true``), joins them with a labels version
(``frames.csv``, ``boxes.csv``) and the frozen split assignment, and refuses
any frame that is not ready to train on (``unlabeled``, ``missing_in_labels``,
absent from the labels, split different from the assignment, ...): those are
listed and nothing is written. Frames labelled ``excluded`` (profile
``excluded_labels``) get no image and no label file and are counted by reason.
A labels version without the ``exclusion_reason`` column is rejected (exit 2):
import it again with the current s05_import_labels.

Then it fingerprints every frame (sha256 + the stage-2 pHash) and checks
leakage between splits (``config/materialize_config.json``): group keys,
identical files, cross-split near-duplicates, every class in every split. It
only reports: frames are never moved; fix a failure by reassigning whole
groups in ``s00_split``.

Output (``--output``, default ``ml/datasets/processed/<--name>``)::

    images/{train,val,test}/<frame_id>.jpg   hardlinks to the frames (copies with
                                             --link copy or across filesystems)
    labels/{train,val,test}/<frame_id>.txt   YOLO "class cx cy w h", empty = no object
    materialized_index.csv, leakage_report.json, .materialize_dataset (marker)

Hardlinked images share the frame's inode: never edit them in place.
``--check-only`` runs selection and checks without writing the tree
(``--report`` saves the JSON report anywhere, in both modes).

Exit codes: 0 no blocking failure (warnings allowed); 1 a frame not ready or
a blocking leakage check failed (nothing written); 2 unreadable inputs,
invalid config or unsafe output path.

Usage:
    python -m ml.data_cleaning.s08_materialize [--index ...] [--frames-dir ...] \\
        [--labels-dir ml/datasets/labels/v1] [--redundancy ...] [--manifest ...] \\
        [--assignment ...] [--config ...] [--output ...] [--name dataset] \\
        [--link hardlink|copy] [--overwrite] [--check-only] [--report PATH]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ..common.csv_io import read_rows
from .adapters.fingerprint import fingerprint
from .adapters.json_io import load_config, write_json_atomic
from .adapters.output_tree import LINK_MODES, check_output, place_image, prepare_output
from .application.materialize import (
    ASSIGNMENT_COLUMNS, BOX_COLUMNS, INDEX_COLUMNS, LABEL_FRAME_COLUMNS, MANIFEST_COLUMNS,
    REDUNDANCY_COLUMNS, MaterializeInputs, build_report, error_lines, plan_dataset,
    summary_lines, write_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INTERIM = PROJECT_ROOT / "ml/datasets/interim"
DEFAULT_LABELS = PROJECT_ROOT / "ml/datasets/labels/v1"
DEFAULT_PROCESSED = PROJECT_ROOT / "ml/datasets/processed"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/materialize_config.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, default=INTERIM / "frames_index.csv")
    parser.add_argument("--frames-dir", type=Path, default=INTERIM / "frames")
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS,
                        help="Labels version folder (frames.csv, boxes.csv).")
    parser.add_argument("--redundancy", type=Path, default=None,
                        help="Optional redundancy_index.csv: keep only selected == true.")
    parser.add_argument("--manifest", type=Path, default=INTERIM / "manifest.csv")
    parser.add_argument("--assignment", type=Path, default=INTERIM / "split_assignment.csv")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: ml/datasets/processed/<--name>.")
    parser.add_argument("--name", default="dataset")
    parser.add_argument("--link", choices=LINK_MODES, default="hardlink")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an output created by this stage (marker required).")
    parser.add_argument("--check-only", action="store_true",
                        help="Run selection and leakage checks; write no tree.")
    parser.add_argument("--report", type=Path, default=None,
                        help="Also write the JSON leakage report to this path.")
    return parser.parse_args(argv)


def _read_inputs(args: argparse.Namespace) -> MaterializeInputs:
    """Read every input; raises OSError / ValueError when one is unreadable or invalid."""
    if not args.frames_dir.is_dir():
        raise OSError(f"frames dir is not a directory: {args.frames_dir}")
    labels = args.labels_dir
    redundancy = (read_rows(args.redundancy, REDUNDANCY_COLUMNS, "redundancy index")
                  if args.redundancy is not None else None)
    return MaterializeInputs(
        index_rows=read_rows(args.index, INDEX_COLUMNS, "frames index"),
        label_rows=read_rows(labels / "frames.csv", LABEL_FRAME_COLUMNS, "labels frames"),
        box_rows=read_rows(labels / "boxes.csv", BOX_COLUMNS, "labels boxes"),
        assignment_rows=read_rows(args.assignment, ASSIGNMENT_COLUMNS, "split assignment"),
        manifest_rows=read_rows(args.manifest, MANIFEST_COLUMNS, "manifest"),
        redundancy_rows=redundancy,
        frames_dir=args.frames_dir,
        sources={"index": str(args.index), "frames_dir": str(args.frames_dir),
                 "labels_dir": str(labels), "manifest": str(args.manifest),
                 "assignment": str(args.assignment),
                 "redundancy": str(args.redundancy) if args.redundancy else None,
                 "config": str(args.config)})


def _progress(number: int, total: int) -> None:
    if number % 1000 == 0 or number == total:
        print(f"fingerprinted {number}/{total} frames", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run the materialize stage end to end; return the exit code (see module docstring)."""
    args = parse_args(argv)
    started = time.monotonic()
    output = args.output or DEFAULT_PROCESSED / args.name
    mode = "check-only" if args.check_only else "materialize"
    try:
        config = load_config(args.config)
        if not args.check_only:
            unsafe = check_output(output, args.frames_dir, args.overwrite)
            if unsafe:
                raise ValueError(unsafe)
        inputs = _read_inputs(args)
        plan = plan_dataset(inputs, config, fingerprint, _progress)
    except (OSError, ValueError) as exc:  # MaterializeError and JSON errors are ValueErrors
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    report = build_report(plan, config, mode, inputs.sources)
    if plan.selection.errors:
        for line in error_lines(plan):
            print(line, file=sys.stderr)
    else:
        for line in summary_lines(plan):
            print(line)
    if plan.blocked:
        failed = [c.id for c in plan.checks if c.status == "fail"] or ["selection"]
        print(f"ERROR: blocking: {', '.join(failed)}; nothing materialized", file=sys.stderr)
    elif not args.check_only:
        prepare_output(output, args.overwrite)
        _, methods = write_dataset(plan, args.frames_dir, output, args.link, place_image)
        report["link"] = {"requested": args.link, "hardlink": methods["hardlink"],
                          "copy": methods["copy"]}
        report["output"] = str(output)
    report["runtime_s"] = round(time.monotonic() - started, 1)
    if args.report is not None:
        write_json_atomic(args.report, report)
        print(f"report written to {args.report}")
    if not plan.blocked and not args.check_only:
        write_json_atomic(output / "leakage_report.json", report)
        link = report["link"]
        print(f"materialized {len(plan.selection.frames)} frames in {output} "
              f"(hardlink {link['hardlink']}, copy {link['copy']}; {report['runtime_s']} s)")
    return 1 if plan.blocked else 0
