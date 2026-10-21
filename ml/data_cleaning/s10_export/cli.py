"""CLI: export a materialized dataset as a versioned, documented YOLO dataset (stage 10).

Takes a ``s08_materialize`` output folder (marker ``.materialize_dataset`` and
a ``leakage_report.json`` without blocking failures, else exit 1), validates
its structure (every image has a label and vice versa, label lines
``class cx cy w h`` with a class id in range and values in [0, 1], no empty
split, a class with boxes in one split has boxes in all, image headers
readable, ``materialized_index.csv`` matches the tree) and writes, next to
the tree, only the files this stage owns::

    data.yaml           Ultralytics config (train/val/test, names 0..2); no
                        `path` key, so it resolves against its own folder
    DATASET_CARD.md     dataset card: card config (license, consent, uses,
                        limitations) + counts, capture, processing, gates
    checksums.sha256    sha256 of every image and label (`sha256sum -c`)
    export_meta.json    version, UTC time, git commit, profile, config
                        hashes, counts, quality gate summary

Re-running replaces those four files and nothing else. ``--check-only``
validates (tree and card config) without writing anything.

Every ``TODO`` placeholder in the card config prints a warning; so does a
card config with ``anonymized: false`` (images contain faces: experiments
only, not for delivery).

Exit codes: 0 exported (or valid with --check-only); 1 precondition or
validation failed (nothing written); 2 unreadable inputs or invalid card config.

Usage:
    python -m ml.data_cleaning.s10_export --dataset ml/datasets/processed/<name> \\
        [--card-config ml/data_cleaning/s10_export/config/uclm_card.json] \\
        [--quality-dir ml/datasets/reports] [--labels-dir ml/datasets/labels/v1] \\
        [--manifest ml/datasets/interim/manifest.csv] [--version v1] [--check-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ..common.categories import DETECTION_CLASSES
from ..common.csv_io import read_rows
from ..s08_materialize.adapters.output_tree import MARKER
from .adapters.files import digest_files, load_json, sha256_file, write_text_atomic
from .adapters.git_info import git_commit
from .adapters.tree_scan import scan_tree
from .application.export import (
    INDEX_COLUMNS, META, ConfigFile, ExportContext, precondition_errors, render_outputs,
)
from .domain.card import NOT_ANONYMIZED
from .domain.card_config import CardConfig
from .domain.summary import MANIFEST_COLUMNS
from .domain.validation import validate_dataset

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE.parents[1]
DEFAULT_CARD = Path(__file__).resolve().parent / "config/uclm_card.json"
MAX_LISTED_ERRORS = 50
# Stage configs in pipeline order; reports override these defaults when they record a path.
DEFAULT_CONFIGS = {
    "s00_split": PACKAGE / "s00_split/config/split_groups.json",
    "s01_extract": PACKAGE / "s01_extract/config/extract_config.json",
    "s02_redundancy": PACKAGE / "s02_redundancy/config/redundancy_config.json",
    "s05_import_labels": None,
    "s07_quality": PACKAGE / "s07_quality/config/quality_gates.json",
    "s08_materialize": PACKAGE / "s08_materialize/config/materialize_config.json",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="s08_materialize output folder.")
    parser.add_argument("--card-config", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--quality-dir", type=Path, default=None,
                        help="Folder with the s07_quality metrics.json.")
    parser.add_argument("--labels-dir", type=Path, default=None,
                        help="Labels version folder with meta.json (gives the profile).")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Stage-0 manifest.csv for the capture conditions.")
    parser.add_argument("--version", default=None,
                        help="Dataset version (default: the card config's version).")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate without writing anything.")
    return parser.parse_args(argv)


def _display(path: Path | str) -> str:
    """A path relative to the project root when inside it, else absolute."""
    resolved = Path(path).resolve()
    return (resolved.relative_to(PROJECT_ROOT).as_posix()
            if resolved.is_relative_to(PROJECT_ROOT) else str(resolved))


def _config_file(stage: str, path: Path | str | None) -> ConfigFile:
    if path is None or not Path(path).is_file():
        return ConfigFile(stage, None if path is None else _display(path), None)
    return ConfigFile(stage, _display(path), sha256_file(Path(path)))


def _configs(args, leakage: dict, quality: dict | None) -> list[ConfigFile]:
    """Stage config files with their hashes, preferring the paths the reports recorded."""
    recorded = {
        "s01_extract": ((quality or {}).get("inputs") or {}).get("extract_config"),
        "s07_quality": ((quality or {}).get("inputs") or {}).get("config"),
        "s08_materialize": (leakage.get("inputs") or {}).get("config"),
        "s05_import_labels": args.labels_dir / "meta.json" if args.labels_dir else None,
    }
    configs = [_config_file(stage, recorded.get(stage) or default)
               for stage, default in DEFAULT_CONFIGS.items()]
    return configs + [_config_file("s10_export_card", args.card_config)]


def _read_optional_json(path: Path | None) -> dict | None:
    return None if path is None else load_json(path)


def _read_context(args, leakage: dict) -> ExportContext:
    """Read every input; raises OSError / ValueError when one is unreadable or invalid."""
    card = CardConfig.from_dict(load_json(args.card_config))
    quality = _read_optional_json(args.quality_dir / "metrics.json" if args.quality_dir else None)
    labels_meta = _read_optional_json(args.labels_dir / "meta.json" if args.labels_dir else None)
    manifest = (read_rows(args.manifest, MANIFEST_COLUMNS, "manifest")
                if args.manifest is not None else None)
    return ExportContext(
        dataset_name=args.dataset.resolve().name,
        dataset_display=_display(args.dataset),
        card_display=_display(args.card_config),
        card=card,
        version=args.version or card.version,
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=git_commit(PACKAGE),
        classes=DETECTION_CLASSES,
        index_rows=read_rows(args.dataset / "materialized_index.csv", INDEX_COLUMNS,
                             "materialized index"),
        leakage=leakage, quality=quality, labels_meta=labels_meta, manifest_rows=manifest,
        configs=_configs(args, leakage, quality))


def _print_errors(title: str, errors) -> None:
    print(f"ERROR: {title} ({len(errors)}):", file=sys.stderr)
    for line in list(errors)[:MAX_LISTED_ERRORS]:
        print(f"  - {line}", file=sys.stderr)
    if len(errors) > MAX_LISTED_ERRORS:
        print(f"  ... and {len(errors) - MAX_LISTED_ERRORS} more", file=sys.stderr)


def _warnings(ctx: ExportContext) -> None:
    for field in ctx.card.todo_fields():
        print(f"WARNING: card field {field!r} is a TODO placeholder", file=sys.stderr)
    if not ctx.card.anonymized:
        print(NOT_ANONYMIZED.removeprefix("> ").replace("**", ""), file=sys.stderr)


def _progress(number: int, total: int) -> None:
    if number % 2000 == 0 or number == total:
        print(f"hashed {number}/{total} files", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run the export stage; return the exit code (see module docstring)."""
    args = parse_args(argv)
    dataset = args.dataset
    if not dataset.is_dir():
        print(f"ERROR: dataset dir not found: {dataset}", file=sys.stderr)
        return 2
    try:
        report = dataset / "leakage_report.json"
        leakage = load_json(report) if report.is_file() else None
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot read {report}: {exc}", file=sys.stderr)
        return 2
    failed = precondition_errors((dataset / MARKER).is_file(), MARKER, leakage)
    if failed:
        _print_errors("not an exportable s08_materialize output", failed)
        return 1
    try:
        ctx = _read_context(args, leakage)
    except (OSError, ValueError) as exc:  # JSONDecodeError is a ValueError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _warnings(ctx)
    index_images = {row["image_rel_path"] for row in ctx.index_rows}
    listings = scan_tree(dataset)
    result = validate_dataset(listings, ctx.classes, index_images)
    if not result.ok:
        _print_errors("validation failed; nothing written", result.errors)
        return 1
    totals = ", ".join(f"{s} {c['images']}" for s, c in result.counts.items())
    print(f"validation passed: {totals} images")
    if args.check_only:
        print("check-only: nothing written")
        return 0
    rels = {rel for listing in listings.values()
            for rel in [*listing.images.values(), *(r for r, _ in listing.labels.values())]}
    files, meta = render_outputs(ctx, digest_files(dataset, rels, _progress))
    for name, text in files.items():
        write_text_atomic(dataset / name, text)
    write_text_atomic(dataset / META, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"exported {ctx.version} to {dataset}: {', '.join([*files, META])}")
    return 0
