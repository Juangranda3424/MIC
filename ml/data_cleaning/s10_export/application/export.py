"""Export use case: preconditions, processing record, metadata and the rendered files.

Pure orchestration over already-read inputs: the CLI reads files and
computes digests, this module decides what to write.

A merged dataset (``leakage_report.json`` with ``"mode": "merge"``, written by
``s08b_merge``) is documented per source: processing is the ``s08b_merge`` row,
reproduce runs each source pipeline then the merge, and ``export_meta.json``
gains a ``datasets`` block. Without that mode nothing changes.

A single dataset whose labels went through the ONP review (labels meta
``inputs.onp_review``) gets ``s05a_preannotate`` and ``s05r_review`` processing
rows (models, weights sha256, prompts, class filter, confidence; review
counts) and their reproduce commands; labels without it get a card warning.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..domain.card import CardInputs, render_card
from ..domain.card_config import CardConfig
from ..domain.checksums import render_checksums
from ..domain.data_yaml import render_data_yaml
from ..domain.summary import capture_summary, count_index

DATA_YAML = "data.yaml"
CARD = "DATASET_CARD.md"
CHECKSUMS = "checksums.sha256"
META = "export_meta.json"
OWNED_FILES = (DATA_YAML, CARD, CHECKSUMS, META)
INDEX_COLUMNS = ["frame_id", "video_id", "split", "label_state", "image_rel_path",
                 "label_rel_path"]
SINGLE_STAGE = "s08_materialize"
MERGE_STAGE = "s08b_merge"


@dataclass(frozen=True)
class ConfigFile:
    """A stage config used for this dataset: display path and sha256 (None when not found).

    For ``s05_import_labels`` (no config file) it is the labels ``meta.json``.
    """

    stage: str
    path: str | None
    sha256: str | None


@dataclass(frozen=True)
class OnpProvenance:
    """The ONP review chain of the labels: s05a, s05r export and s05r import metas.

    The ``*_dir`` fields are the displayed version folders of each meta.
    """

    preannotate: dict
    preannotate_dir: str
    export: dict
    export_dir: str
    review: dict
    review_dir: str


@dataclass(frozen=True)
class ExportContext:
    """Everything read from disk that the export documents."""

    dataset_name: str
    dataset_display: str
    card_display: str
    card: CardConfig
    version: str
    created_at: str
    git_commit: str | None
    classes: Sequence[str]
    index_rows: list[dict]
    leakage: dict
    quality: dict | None
    labels_meta: dict | None
    manifest_rows: list[dict] | None
    configs: list[ConfigFile]
    # Merged datasets only: one dict per source (name, path, profile, card; paths as displayed).
    sources: list[dict] | None = None
    # Per-source ``--quality-dir NAME=DIR``: {name: metrics.json} and {name: displayed DIR}.
    quality_by_source: dict[str, dict] | None = None
    quality_dirs: dict[str, str] | None = None
    # Single datasets whose labels meta records ``inputs.onp_review``: its provenance chain.
    onp: OnpProvenance | None = None


def is_merged(leakage: dict | None) -> bool:
    """True when the leakage report was written by ``s08b_merge``."""
    return (leakage or {}).get("mode") == "merge"


def producer_stage(leakage: dict | None, marker_text: str = "") -> str:
    """The stage that writes this kind of folder: ``s08b_merge`` or ``s08_materialize``."""
    return MERGE_STAGE if is_merged(leakage) or MERGE_STAGE in marker_text else SINGLE_STAGE


def precondition_errors(marker_present: bool, marker: str, leakage: dict | None,
                        stage: str = SINGLE_STAGE) -> list[str]:
    """Return why the folder is not a finished ``stage`` output (empty when it is)."""
    errors = []
    if not marker_present:
        errors.append(f"no {marker}: the dataset dir was not written by {stage}")
    if leakage is None:
        errors.append(f"no leakage_report.json: run {stage} first")
    else:
        failed = [c.get("id", "?") for c in leakage.get("checks", []) if c.get("status") == "fail"]
        if failed or leakage.get("status") == "fail":
            errors.append(f"leakage_report.json has blocking failures: "
                          f"{', '.join(failed) or 'status fail'}")
    return errors


def _profile(ctx: ExportContext) -> str | None:
    return (ctx.labels_meta or {}).get("profile")


def missing_onp_review(ctx: ExportContext) -> bool:
    """True when a single dataset's labels meta was given and records no ONP review (D2)."""
    return (ctx.labels_meta is not None and not is_merged(ctx.leakage)
            and not (ctx.labels_meta.get("inputs") or {}).get("onp_review"))


def _items(values) -> str:
    return "none" if values is None else "[" + ", ".join(str(v) for v in values) + "]"


def _detector_text(info: dict) -> str:
    sha = (info.get("weights_sha256") or "unknown")[:12]
    return (f"{info.get('detector')}: weights {info.get('weights')} sha256 {sha}, "
            f"ultralytics {info.get('ultralytics')}, prompts {_items(info.get('queries'))}, "
            f"class filter {_items(info.get('classes'))}")


def _onp_parameters(onp: OnpProvenance) -> dict[str, str]:
    """Key parameters of the s05a and s05r rows (S10)."""
    config = onp.preannotate.get("config") or {}
    detectors = "; ".join(_detector_text(d) for d in onp.preannotate.get("detectors") or [])
    export_counts = onp.export.get("counts") or {}
    counts = onp.review.get("counts") or {}
    return {
        "s05a_preannotate": (f"version {onp.preannotate.get('version')}, confidence "
                             f"{config.get('confidence')}, imgsz {config.get('imgsz')}"
                             + (f"; {detectors}" if detectors else "")),
        "s05r_review": (f"export {onp.export.get('version')}: batch size "
                        f"{onp.export.get('batch_size')}, batches {export_counts.get('batches')}; "
                        f"import {onp.review.get('version')}: imported batches "
                        f"{len(counts.get('batches') or {})}, reviewed frames "
                        f"{counts.get('reviewed_frames')}, pending frames "
                        f"{counts.get('pending_frames')}, boxes {counts.get('boxes')}"),
    }


def _labels_parameters(labels: dict) -> str:
    spec = labels.get("labels") or {}
    text = (f"version {labels.get('version')}, profile {labels.get('profile')}, format "
            f"{spec.get('format')}, frame_id_offset {spec.get('frame_id_offset')}")
    inputs = labels.get("inputs") or {}
    if inputs.get("onp_review"):
        text += f", onp reviewed frames {inputs.get('onp_reviewed_frames')}"
    excluded = (labels.get("excluded") or {}).get("by_reason")
    if excluded:
        text += f", excluded frames {', '.join(f'{k} {v}' for k, v in excluded.items())}"
    by_source = (labels.get("boxes") or {}).get("by_source")
    if by_source:
        text += f", boxes by source {', '.join(f'{k} {v}' for k, v in by_source.items())}"
    return text


def _parameters(ctx: ExportContext) -> dict[str, str]:
    """Key parameters per stage, from whatever reports were given."""
    quality = ctx.quality or {}
    process = quality.get("process") or {}
    flags = process.get("flags")
    redundancy = process.get("redundancy")
    labels = ctx.labels_meta or {}
    tiny = (quality.get("boxes") or {}).get("tiny_rule")
    config = ctx.leakage.get("config") or {}
    link = ctx.leakage.get("link") or {}
    params = {"s00_split": "", "s05_import_labels": "", "s07_quality": "",
              "s01_extract": "", "s02_redundancy": ""}
    if flags is not None:
        params["s01_extract"] = (f"flags calibrated {str(flags.get('calibrated')).lower()}, "
                                 f"thresholds {json.dumps(flags.get('thresholds'))}")
    if redundancy is not None:
        params["s02_redundancy"] = (f"given {str(redundancy.get('given')).lower()}, "
                                    f"applied {str(redundancy.get('applied')).lower()}, "
                                    f"redundant {redundancy.get('redundant')}")
    if labels:
        params["s05_import_labels"] = _labels_parameters(labels)
    if ctx.onp is not None:
        params.update(_onp_parameters(ctx.onp))
    if tiny:
        params["s07_quality"] = (f"tiny box: side < {tiny.get('min_side_px')} px "
                                 f"at imgsz {tiny.get('imgsz')}")
    params["s08_materialize"] = (
        f"blocking keys {config.get('blocking_group_keys')}, warning keys "
        f"{config.get('warning_group_keys')}, near-duplicate Hamming <= "
        f"{config.get('near_duplicate_max_hamming')}, link hardlink {link.get('hardlink', '?')} "
        f"/ copy {link.get('copy', '?')}")
    params["s10_export_card"] = f"version {ctx.version}, anonymized {str(ctx.card.anonymized).lower()}"
    return params


def _merge_parameters(ctx: ExportContext) -> dict[str, str]:
    """Key parameters of a merged dataset: the merge itself and the card."""
    sources = (ctx.leakage.get("inputs") or {}).get("sources") or {}
    link = ctx.leakage.get("link") or {}
    return {
        MERGE_STAGE: (f"sources {_pairs_eq(sources)}; requested {link.get('requested', '?')}, "
                      f"link hardlink {link.get('hardlink', '?')} / copy {link.get('copy', '?')}, "
                      f"status {ctx.leakage.get('status', 'unknown')}"),
        "s10_export_card": f"version {ctx.version}, anonymized {str(ctx.card.anonymized).lower()}",
    }


def _pairs_eq(mapping: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in mapping.items())


def processing_steps(ctx: ExportContext) -> list[dict]:
    """One row per stage config (in pipeline order) with its key parameters."""
    params = _merge_parameters(ctx) if is_merged(ctx.leakage) else _parameters(ctx)
    return [{"stage": c.stage, "config": c.path, "sha256": c.sha256,
             "parameters": params.get(c.stage, "")} for c in ctx.configs]


def _config_path(ctx: ExportContext, stage: str) -> str | None:
    return next((c.path for c in ctx.configs if c.stage == stage), None)


def _merge_reproduce(ctx: ExportContext) -> list[str]:
    """Each source pipeline, then the merge, then this export."""
    sources = (ctx.leakage.get("inputs") or {}).get("sources") or {}
    config = _config_path(ctx, MERGE_STAGE)
    merge = ("python -m ml.data_cleaning.s08b_merge "
             + " ".join(f"--source {name}={path}" for name, path in sources.items())
             + (f" --config {config}" if config else "")
             + f" --output {ctx.dataset_display}")
    quality = "".join(f" --quality-dir {name}={path}"
                      for name, path in (ctx.quality_dirs or {}).items())
    return [
        "# each source: its pipeline file (pipelines/<name>.json); add --raw-input DIR when "
        "the raw data is not at the pipeline's raw_input",
        *(f"python -m ml.data_cleaning.run --pipeline {name}" for name in sources),
        merge,
        f"python -m ml.data_cleaning.s10_export --dataset {ctx.dataset_display} "
        f"--card-config {ctx.card_display} --version {ctx.version}{quality}",
    ]


def _onp_reproduce(onp: OnpProvenance) -> list[str]:
    """s05a and s05r export as recorded; s05r import needs the reviewed CVAT zips."""
    inputs = onp.preannotate.get("inputs") or {}
    options = "".join(f" --{flag} {inputs[key]}" for flag, key in
                      (("index", "index"), ("frames-dir", "frames_dir"),
                       ("redundancy", "redundancy"), ("limit", "limit"))
                      if inputs.get(key) is not None)
    frames = (f" --frames-dir {onp.export['frames_dir']}" if onp.export.get("frames_dir")
              else "")
    return [
        f"python -m ml.data_cleaning.s05a_preannotate{options} --output-dir "
        f"{_parent(onp.preannotate_dir)} --version {onp.preannotate.get('version')}",
        f"python -m ml.data_cleaning.s05r_review export --proposals {onp.preannotate_dir}"
        f"{frames} --output-dir {_parent(onp.export_dir)} --batch-size "
        f"{onp.export.get('batch_size')} --version {onp.export.get('version')}",
        f"python -m ml.data_cleaning.s05r_review import --batches {onp.export_dir} "
        f"--cvat-export <CVAT export zip of each reviewed batch> --output-dir "
        f"{_parent(onp.review_dir)} --version {onp.review.get('version')}",
    ]


def _parent(folder: str) -> str:
    """The output dir of a displayed version folder."""
    return PurePosixPath(folder).parent.as_posix()


def reproduce_commands(ctx: ExportContext) -> list[str]:
    """Commands that rebuild this dataset (inputs as recorded by the stage reports)."""
    if is_merged(ctx.leakage):
        return _merge_reproduce(ctx)
    inputs = ctx.leakage.get("inputs") or {}
    profile = _profile(ctx) or "<profile>"
    labels_version = (ctx.labels_meta or {}).get("version", ctx.version)
    redundancy = f" --redundancy {inputs['redundancy']}" if inputs.get("redundancy") else ""
    labels_dir = inputs.get("labels_dir", f"ml/datasets/labels/{labels_version}")
    onp = ctx.onp
    reviewed = f" --reviewed-onp {onp.review_dir}" if onp is not None else ""
    return [
        f"python -m ml.data_cleaning.s00_register --input <raw videos root> "
        f"--output ml/datasets/interim/manifest.csv --profile {profile}",
        "python -m ml.data_cleaning.s00_split",
        "python -m ml.data_cleaning.s01_extract --input <raw videos root>",
        "python -m ml.data_cleaning.s02_redundancy",
        *(_onp_reproduce(onp) if onp is not None else []),
        f"python -m ml.data_cleaning.s05_import_labels --input <raw videos root> "
        f"--profile {profile} --version {labels_version}{reviewed}",
        f"python -m ml.data_cleaning.s07_quality --labels-dir {labels_dir}{redundancy}",
        f"python -m ml.data_cleaning.s08_materialize --labels-dir {labels_dir}{redundancy} "
        f"--output {ctx.dataset_display}",
        f"python -m ml.data_cleaning.s10_export --dataset {ctx.dataset_display} "
        f"--card-config {ctx.card_display} --version {ctx.version}",
    ]


def _quality_summary(quality: dict | None) -> dict | None:
    if quality is None:
        return None
    return {"gate_summary": quality.get("gate_summary"),
            "gates": [{key: g.get(key) for key in ("id", "severity", "status", "detail")}
                      for g in quality.get("gates", [])]}


def source_entries(ctx: ExportContext) -> list[dict] | None:
    """Per-source facts of a merged dataset (None when it is not merged).

    Counts come from this dataset's own index grouped by its ``dataset``
    column; status, checks and frames from the merged leakage report.
    """
    if ctx.sources is None:
        return None
    datasets = ctx.leakage.get("datasets") or {}
    entries = []
    for source in ctx.sources:
        name = source["name"]
        recorded = datasets.get(name) or {}
        rows = [row for row in ctx.index_rows if row.get("dataset") == name]
        quality = (ctx.quality_by_source or {}).get(name)
        entries.append({**source, "images": len(rows), "frames": recorded.get("frames"),
                        "status": recorded.get("status"), "checks": recorded.get("checks", []),
                        "counts": count_index(rows, ctx.classes),
                        "quality": _quality_summary(quality)})
    return entries


def _meta_datasets(entries: list[dict]) -> dict:
    return {e["name"]: {key: e.get(key) for key in ("path", "profile", "card", "frames",
                                                  "images", "status", "counts", "quality")}
            for e in entries}


def build_meta(ctx: ExportContext, counts: dict, entries: list[dict] | None = None) -> dict:
    """The ``export_meta.json`` content (plus ``datasets`` for a merged dataset)."""
    meta = {
        "schema_version": 1,
        "name": ctx.dataset_name,
        "version": ctx.version,
        "created_at": ctx.created_at,
        "git_commit": ctx.git_commit,
        "profile": _profile(ctx),
        "labels_version": (ctx.labels_meta or {}).get("version"),
        "classes": list(ctx.classes),
        "anonymized": ctx.card.anonymized,
        "counts": counts,
        "configs": {c.stage: {"path": c.path, "sha256": c.sha256} for c in ctx.configs},
        "quality": _quality_summary(ctx.quality),
        "leakage_status": ctx.leakage.get("status"),
        "files": {"checksums": CHECKSUMS, "card": CARD, "data_yaml": DATA_YAML},
    }
    if entries is not None:
        meta["datasets"] = _meta_datasets(entries)
    return meta


def render_outputs(ctx: ExportContext, digests: dict[str, str] | None) -> tuple[dict[str, str], dict]:
    """Return ``({file name: text}, meta)``; the checksum file only when ``digests`` is given."""
    counts = count_index(ctx.index_rows, ctx.classes)
    capture = None
    if ctx.manifest_rows is not None:
        capture = capture_summary(ctx.manifest_rows, {r["video_id"] for r in ctx.index_rows})
    entries = source_entries(ctx)
    card = render_card(CardInputs(
        config=ctx.card, version=ctx.version, created_at=ctx.created_at,
        git_commit=ctx.git_commit, profile=_profile(ctx), classes=ctx.classes, counts=counts,
        capture=capture, processing=processing_steps(ctx), quality=_quality_summary(ctx.quality),
        leakage=ctx.leakage, reproduce=reproduce_commands(ctx), sources=entries,
        quality_per_source=ctx.quality_by_source is not None,
        no_onp_review=(str((ctx.labels_meta or {}).get("version")) if missing_onp_review(ctx)
                       else None)))
    files = {DATA_YAML: render_data_yaml(ctx.classes), CARD: card}
    if digests is not None:
        files[CHECKSUMS] = render_checksums(digests)
    return files, build_meta(ctx, counts, entries)
