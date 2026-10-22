"""Export use case: preconditions, processing record, metadata and the rendered files.

Pure orchestration over already-read inputs: the CLI reads files and
computes digests, this module decides what to write.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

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


@dataclass(frozen=True)
class ConfigFile:
    """A stage config used for this dataset: display path and sha256 (None when not found).

    For ``s05_import_labels`` (no config file) it is the labels ``meta.json``.
    """

    stage: str
    path: str | None
    sha256: str | None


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


def precondition_errors(marker_present: bool, marker: str, leakage: dict | None) -> list[str]:
    """Return why the folder is not a finished ``s08_materialize`` output (empty when it is)."""
    errors = []
    if not marker_present:
        errors.append(f"no {marker}: the dataset dir was not written by s08_materialize")
    if leakage is None:
        errors.append("no leakage_report.json: run s08_materialize first")
    else:
        failed = [c.get("id", "?") for c in leakage.get("checks", []) if c.get("status") == "fail"]
        if failed or leakage.get("status") == "fail":
            errors.append(f"leakage_report.json has blocking failures: "
                          f"{', '.join(failed) or 'status fail'}")
    return errors


def _profile(ctx: ExportContext) -> str | None:
    return (ctx.labels_meta or {}).get("profile")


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
        spec = labels.get("labels") or {}
        params["s05_import_labels"] = (f"version {labels.get('version')}, profile "
                                       f"{labels.get('profile')}, format {spec.get('format')}, "
                                       f"frame_id_offset {spec.get('frame_id_offset')}")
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


def processing_steps(ctx: ExportContext) -> list[dict]:
    """One row per stage config (in pipeline order) with its key parameters."""
    params = _parameters(ctx)
    return [{"stage": c.stage, "config": c.path, "sha256": c.sha256,
             "parameters": params.get(c.stage, "")} for c in ctx.configs]


def reproduce_commands(ctx: ExportContext) -> list[str]:
    """Commands that rebuild this dataset (inputs as recorded by the stage reports)."""
    inputs = ctx.leakage.get("inputs") or {}
    profile = _profile(ctx) or "<profile>"
    labels_version = (ctx.labels_meta or {}).get("version", ctx.version)
    redundancy = f" --redundancy {inputs['redundancy']}" if inputs.get("redundancy") else ""
    labels_dir = inputs.get("labels_dir", f"ml/datasets/labels/{labels_version}")
    return [
        f"python -m ml.data_cleaning.s00_register --input <raw videos root> "
        f"--output ml/datasets/interim/manifest.csv --profile {profile}",
        "python -m ml.data_cleaning.s00_split",
        "python -m ml.data_cleaning.s01_extract --input <raw videos root>",
        "python -m ml.data_cleaning.s02_redundancy",
        f"python -m ml.data_cleaning.s05_import_labels --input <raw videos root> "
        f"--profile {profile} --version {labels_version}",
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


def build_meta(ctx: ExportContext, counts: dict) -> dict:
    """The ``export_meta.json`` content."""
    return {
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


def render_outputs(ctx: ExportContext, digests: dict[str, str] | None) -> tuple[dict[str, str], dict]:
    """Return ``({file name: text}, meta)``; the checksum file only when ``digests`` is given."""
    counts = count_index(ctx.index_rows, ctx.classes)
    capture = None
    if ctx.manifest_rows is not None:
        capture = capture_summary(ctx.manifest_rows, {r["video_id"] for r in ctx.index_rows})
    card = render_card(CardInputs(
        config=ctx.card, version=ctx.version, created_at=ctx.created_at,
        git_commit=ctx.git_commit, profile=_profile(ctx), classes=ctx.classes, counts=counts,
        capture=capture, processing=processing_steps(ctx), quality=_quality_summary(ctx.quality),
        leakage=ctx.leakage, reproduce=reproduce_commands(ctx)))
    files = {DATA_YAML: render_data_yaml(ctx.classes), CARD: card}
    if digests is not None:
        files[CHECKSUMS] = render_checksums(digests)
    return files, build_meta(ctx, counts)
