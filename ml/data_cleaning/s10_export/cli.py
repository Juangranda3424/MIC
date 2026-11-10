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

A ``s08b_merge`` output (its ``leakage_report.json`` has ``"mode": "merge"``)
is documented per source: profiles (from each source's labels ``meta.json``
via its leakage report, else its ``export_meta.json``), counts per dataset x
split, each source's leakage checks, an ``s08b_merge`` processing row and the
commands that rebuild it. ``--quality-dir`` then also takes ``NAME=DIR`` once per
source (NAME as in the merge); a single plain ``DIR`` keeps one gate table.

ONP review provenance (single datasets, with ``--labels-dir``): when the labels
``meta.json`` records ``inputs.onp_review`` (the ``s05r_review import`` folder),
the export follows it to that import's ``meta.json``, then its
``inputs.batches_meta`` (``s05r_review export``) and that one's ``source.meta``
(``s05a_preannotate``), and adds ``s05a_preannotate`` (models, weights sha256,
prompts, class filter, confidence, imgsz) and ``s05r_review`` (batches,
reviewed / pending frames, boxes) processing rows and reproduce commands. A
relative recorded path is taken from the project root, else from the current
directory. A broken link (a meta missing or unreadable) exits 2. Labels with
``onp_review`` null or absent (no ONP review, D2) get a card and stderr warning.

Every ``TODO`` placeholder in the card config prints a warning; so does a
card config with ``anonymized: false`` (images contain faces: experiments
only, not for delivery).

Exit codes: 0 exported (or valid with --check-only); 1 precondition or
validation failed (nothing written); 2 unreadable inputs, invalid card config
or broken ONP provenance chain (nothing written).

Usage:
    python -m ml.data_cleaning.s10_export --dataset ml/datasets/processed/<name> \\
        [--card-config ml/data_cleaning/s10_export/config/uclm_card.json] \\
        [--quality-dir ml/datasets/reports] [--labels-dir ml/datasets/labels/v1] \\
        [--manifest ml/datasets/interim/manifest.csv] [--version v1] [--check-only]
    python -m ml.data_cleaning.s10_export --dataset ml/datasets/processed/merged_v1 \\
        --card-config ml/data_cleaning/s10_export/config/merged_card.json \\
        --quality-dir uclm=ml/datasets/reports/v1 \\
        --quality-dir mock_attack=ml/datasets/mock_attack/reports/v1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from ..common.categories import DETECTION_CLASSES
from ..common.csv_io import read_rows
from ..s08_materialize.adapters.output_tree import MARKER
from .adapters.files import digest_files, load_json, sha256_file, write_text_atomic
from .adapters.git_info import git_commit
from .adapters.onp_chain import read_onp_chain
from .adapters.tree_scan import scan_tree
from .application.export import (
    INDEX_COLUMNS, MERGE_STAGE, META, ConfigFile, ExportContext, OnpProvenance, is_merged,
    missing_onp_review, precondition_errors, producer_stage, render_outputs,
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
NAMED_DIR = re.compile(r"^([A-Za-z0-9_.-]+)=(.+)$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv`` when ``argv`` is None)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="s08_materialize output folder.")
    parser.add_argument("--card-config", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--quality-dir", action="append", default=None, metavar="[NAME=]DIR",
                        help="Folder with the s07_quality metrics.json; for a merged dataset "
                             "NAME=DIR once per source.")
    parser.add_argument("--labels-dir", type=Path, default=None,
                        help="Labels version folder with meta.json (gives the profile and "
                             "the ONP review provenance).")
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


def _configs(args, leakage: dict, quality: dict | None,
             onp: dict[str, Path] | None = None) -> list[ConfigFile]:
    """Stage config files with their hashes, preferring the paths the reports recorded.

    ``onp`` (``{stage: meta.json}`` of s05a and s05r) goes before ``s05_import_labels``.
    """
    recorded = {
        "s01_extract": ((quality or {}).get("inputs") or {}).get("extract_config"),
        "s07_quality": ((quality or {}).get("inputs") or {}).get("config"),
        "s08_materialize": (leakage.get("inputs") or {}).get("config"),
        "s05_import_labels": args.labels_dir / "meta.json" if args.labels_dir else None,
    }
    configs = []
    for stage, default in DEFAULT_CONFIGS.items():
        if stage == "s05_import_labels":
            configs += [_config_file(name, path) for name, path in (onp or {}).items()]
        configs.append(_config_file(stage, recorded.get(stage) or default))
    return configs + [_config_file("s10_export_card", args.card_config)]


def _read_optional_json(path: Path | None) -> dict | None:
    return None if path is None else load_json(path)


def _quality_dirs(values: list[str] | None) -> tuple[Path | None, dict[str, Path] | None]:
    """Split ``--quality-dir`` values into one plain DIR or ``{NAME: DIR}``; ValueError if mixed."""
    if not values:
        return None, None
    named = [NAMED_DIR.match(value) for value in values]
    if not any(named):
        if len(values) > 1:
            raise ValueError("--quality-dir: give one DIR, or NAME=DIR once per merged source")
        return Path(values[0]), None
    if not all(named):
        raise ValueError("--quality-dir: do not mix DIR and NAME=DIR")
    dirs: dict[str, Path] = {}
    for match in named:
        if match.group(1) in dirs:
            raise ValueError(f"--quality-dir: {match.group(1)!r} given twice")
        dirs[match.group(1)] = Path(match.group(2))
    return None, dirs


def _project_path(path: str) -> Path:
    """A recorded path: repository-relative ones are taken from the project root."""
    return Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path


def _recorded_path(path: str) -> Path:
    """A recorded path that may be relative to the project root or to the current dir."""
    project = _project_path(path)
    return project if Path(path).is_absolute() or project.exists() else Path(path)


def _onp_provenance(labels_meta: dict | None,
                    leakage: dict) -> tuple[OnpProvenance | None, dict[str, Path] | None]:
    """The labels' ONP review chain and its ``{stage: meta.json}`` configs (None, None
    without one); ValueError when a link is broken."""
    onp_review = ((labels_meta or {}).get("inputs") or {}).get("onp_review")
    if not onp_review or is_merged(leakage):
        return None, None
    metas = read_onp_chain(onp_review, _recorded_path)
    onp = OnpProvenance(
        preannotate=metas.preannotate, preannotate_dir=_display(metas.preannotate_path.parent),
        export=metas.export, export_dir=_display(metas.export_path.parent),
        review=metas.review, review_dir=_display(metas.review_path.parent))
    return onp, {"s05a_preannotate": metas.preannotate_path, "s05r_review": metas.review_path}


def _try_json(path: Path) -> dict:
    try:
        return load_json(path) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def _source_profile(folder: Path) -> str | None:
    """A source's profile: its labels meta.json (via its leakage report), else its export_meta."""
    labels_dir = (_try_json(folder / "leakage_report.json").get("inputs") or {}).get("labels_dir")
    if labels_dir:
        profile = _try_json(_project_path(labels_dir) / "meta.json").get("profile")
        if profile:
            return profile
    return _try_json(folder / META).get("profile")


def _merge_sources(leakage: dict) -> list[dict]:
    """Name, displayed path, profile and card of each merged source."""
    sources = []
    for name, path in ((leakage.get("inputs") or {}).get("sources") or {}).items():
        folder = _project_path(path)
        card = folder / "DATASET_CARD.md"
        sources.append({"name": name, "path": _display(folder),
                        "profile": _source_profile(folder),
                        "card": _display(card) if card.is_file() else None})
    return sources


def _merge_configs(args, leakage: dict) -> list[ConfigFile]:
    config = (leakage.get("inputs") or {}).get("config") or DEFAULT_CONFIGS["s08_materialize"]
    return [_config_file(MERGE_STAGE, config), _config_file("s10_export_card", args.card_config)]


def _named_quality(named: dict[str, Path] | None, leakage: dict) -> dict[str, dict] | None:
    if named is None:
        return None
    if not is_merged(leakage):
        raise ValueError("--quality-dir NAME=DIR needs a merged (s08b_merge) dataset")
    known = (leakage.get("inputs") or {}).get("sources") or {}
    unknown = sorted(set(named) - set(known))
    if unknown:
        raise ValueError(f"--quality-dir names not in the merge: {', '.join(unknown)} "
                         f"(sources: {', '.join(known)})")
    return {name: load_json(folder / "metrics.json") for name, folder in named.items()}


def _read_context(args, leakage: dict) -> ExportContext:
    """Read every input; raises OSError / ValueError when one is unreadable or invalid."""
    card = CardConfig.from_dict(load_json(args.card_config))
    merged = is_merged(leakage)
    quality_dir, named = _quality_dirs(args.quality_dir)
    quality = _read_optional_json(quality_dir / "metrics.json" if quality_dir else None)
    quality_by_source = _named_quality(named, leakage)
    labels_meta = _read_optional_json(args.labels_dir / "meta.json" if args.labels_dir else None)
    onp, onp_configs = _onp_provenance(labels_meta, leakage)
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
        index_rows=read_rows(args.dataset / "materialized_index.csv",
                             ["dataset", *INDEX_COLUMNS] if merged else INDEX_COLUMNS,
                             "materialized index"),
        leakage=leakage, quality=quality, labels_meta=labels_meta, manifest_rows=manifest,
        configs=(_merge_configs(args, leakage) if merged
                 else _configs(args, leakage, quality, onp_configs)),
        sources=_merge_sources(leakage) if merged else None,
        quality_by_source=quality_by_source,
        quality_dirs=None if named is None else {n: _display(d) for n, d in named.items()},
        onp=onp)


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
    if missing_onp_review(ctx):
        print(f"WARNING: NO ONP REVIEW: labels {(ctx.labels_meta or {}).get('version')} have "
              "no reviewed ONP labels (labels meta inputs.onp_review is null, D2)",
              file=sys.stderr)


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
    marker = dataset / MARKER
    try:
        marker_text = marker.read_text(encoding="utf-8") if marker.is_file() else ""
    except (OSError, UnicodeDecodeError):
        marker_text = ""
    stage = producer_stage(leakage, marker_text)
    failed = precondition_errors(marker.is_file(), MARKER, leakage, stage)
    if failed:
        _print_errors(f"not an exportable {stage} output", failed)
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
