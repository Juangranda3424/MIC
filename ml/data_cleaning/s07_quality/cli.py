"""CLI: dataset quality report and gates before training (stage 7).

Joins the kept frames of ``frames_index.csv`` with the manifest, the split
assignment, a labels version (``frames.csv``, ``boxes.csv``, ``meta.json``)
and, when given, the redundancy index; computes coverage, class sufficiency,
background share, box geometry, lighting, optional background complexity
(``--image-metrics`` reads every frame), integrity, process status and
``objeto_no_peligroso`` / weapon box overlaps (IoU threshold in the config), and
evaluates the team's gates (``config/quality_gates.json``).

Frames labelled ``excluded`` (profile ``excluded_labels``) are only counted
by reason (``counts.excluded``) and take part in no metric or check; a labels
version without the ``exclusion_reason`` column is rejected (exit 2).

Outputs ``metrics.json`` and ``quality_report.html`` (self-contained) in
``--output-dir`` (default ``ml/datasets/reports/<labels version>``); both are
written even when a gate fails.

Exit codes: 0 no blocking gate failed (warnings allowed); 1 a blocking gate
failed; 2 unreadable or invalid inputs (missing file or column, bad JSON or
config, frames dir not a directory).

Usage:
    python -m ml.data_cleaning.s07_quality [--manifest ...] [--assignment ...] \\
        [--index ...] [--frames-dir ...] [--labels-dir ml/datasets/labels/v1] \\
        [--redundancy ml/datasets/interim/redundancy_index.csv] \\
        [--extract-config ...] [--config ...] [--output-dir ...] [--image-metrics]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ..common.csv_io import read_rows
from .adapters.html_report import render_report
from .adapters.image_metrics import make_edge_meter
from .adapters.json_io import load_config, load_extract_flags, load_meta, write_outputs
from .application.build_quality import (
    ASSIGNMENT_COLUMNS, BOX_COLUMNS, INDEX_COLUMNS, LABEL_FRAME_COLUMNS, MANIFEST_COLUMNS,
    REDUNDANCY_COLUMNS, QualityInputs, build_quality, summary_lines,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INTERIM = PROJECT_ROOT / "ml/datasets/interim"
DEFAULT_LABELS = PROJECT_ROOT / "ml/datasets/labels/v1"
DEFAULT_REPORTS = PROJECT_ROOT / "ml/datasets/reports"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/quality_gates.json"
DEFAULT_EXTRACT_CONFIG = (Path(__file__).resolve().parents[1]
                          / "s01_extract/config/extract_config.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=INTERIM / "manifest.csv")
    parser.add_argument("--assignment", type=Path, default=INTERIM / "split_assignment.csv")
    parser.add_argument("--index", type=Path, default=INTERIM / "frames_index.csv")
    parser.add_argument("--frames-dir", type=Path, default=INTERIM / "frames")
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS,
                        help="Labels version folder (frames.csv, boxes.csv, meta.json).")
    parser.add_argument("--redundancy", type=Path, default=None,
                        help="Optional redundancy_index.csv (its 'selected' column).")
    parser.add_argument("--extract-config", type=Path, default=DEFAULT_EXTRACT_CONFIG,
                        help="Extract config read for flag calibration (absent: unknown).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: ml/datasets/reports/<labels version>.")
    parser.add_argument("--image-metrics", action="store_true",
                        help="Read every frame to measure background complexity (slow).")
    return parser.parse_args(argv)


def default_output_dir(reports_root: Path, labels_dir: Path, meta: dict | None) -> Path:
    """``<reports_root>/<labels version>``: meta ``version``, else the labels folder name."""
    version = (meta or {}).get("version") or labels_dir.name
    return reports_root / str(version)


def _read_inputs(args: argparse.Namespace) -> QualityInputs:
    """Read every input; raises OSError / ValueError when one is unreadable or invalid."""
    if not args.frames_dir.is_dir():
        raise OSError(f"frames dir is not a directory: {args.frames_dir}")
    labels = args.labels_dir
    redundancy = (read_rows(args.redundancy, REDUNDANCY_COLUMNS, "redundancy index")
                  if args.redundancy is not None else None)
    return QualityInputs(
        index_rows=read_rows(args.index, INDEX_COLUMNS, "frames index"),
        manifest_rows=read_rows(args.manifest, MANIFEST_COLUMNS, "manifest"),
        assignment_rows=read_rows(args.assignment, ASSIGNMENT_COLUMNS, "split assignment"),
        label_frame_rows=read_rows(labels / "frames.csv", LABEL_FRAME_COLUMNS, "labels frames"),
        box_rows=read_rows(labels / "boxes.csv", BOX_COLUMNS, "labels boxes"),
        label_meta=load_meta(labels / "meta.json"),
        redundancy_rows=redundancy,
        extract_flags=load_extract_flags(args.extract_config),
        frames_dir=args.frames_dir,
        sources={"manifest": str(args.manifest), "assignment": str(args.assignment),
                 "index": str(args.index), "frames_dir": str(args.frames_dir),
                 "labels_dir": str(labels),
                 "redundancy": str(args.redundancy) if args.redundancy else None,
                 "extract_config": str(args.extract_config), "config": str(args.config),
                 "image_metrics": args.image_metrics})


def main(argv: list[str] | None = None) -> int:
    """Run the quality stage end to end; return the exit code (see module docstring)."""
    args = parse_args(argv)
    started = time.monotonic()
    try:
        config = load_config(args.config)
        inputs = _read_inputs(args)
        meter = (make_edge_meter(config.edge_gradient_threshold, config.edge_max_side)
                 if args.image_metrics else None)
        result = build_quality(inputs, config, meter)
    except (OSError, ValueError) as exc:  # QualityError and JSON errors are ValueErrors
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    output_dir = args.output_dir or default_output_dir(DEFAULT_REPORTS, args.labels_dir,
                                                       inputs.label_meta)
    elapsed = round(time.monotonic() - started, 1)
    result.metrics["runtime_s"] = elapsed
    metrics_path, report_path = write_outputs(output_dir, result.metrics,
                                              render_report(result.metrics))
    for line in summary_lines(result):
        print(line)
    print(f"metrics written to {metrics_path}")
    print(f"report written to {report_path} ({elapsed} s)")
    failed = [g.id for g in result.gates if g.status == "fail"]
    if failed:
        print(f"ERROR: blocking gates failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0
