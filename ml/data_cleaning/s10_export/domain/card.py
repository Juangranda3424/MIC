"""Render ``DATASET_CARD.md`` from the card config and the dataset's own numbers.

User-owned text (sources, license, consent, uses, limitations) comes from the
card config; everything measurable (classes, counts, capture conditions,
processing configs, quality gates, leakage checks) comes from the stage
outputs, so the card cannot drift from the data it documents.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .card_config import CardConfig
from .data_yaml import SPLITS
from .summary import LABEL_STATES

NOT_ANONYMIZED = (
    "> **WARNING: NOT ANONYMIZED.** The images contain faces of real people. "
    "This dataset is for internal experiments only, not for delivery or publication, "
    "until faces are anonymized (stage 3) and the card says `anonymized: true`."
)


@dataclass(frozen=True)
class CardInputs:
    """Everything the card shows; optional parts are None when not given."""

    config: CardConfig
    version: str
    created_at: str
    git_commit: str | None
    profile: str | None
    classes: Sequence[str]
    counts: dict
    capture: dict | None
    processing: list[dict]
    quality: dict | None
    leakage: dict
    reproduce: list[str]


def _cell(value) -> str:
    """Table cell text: pipes escaped, newlines flattened."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _row(*cells) -> str:
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def _pairs(mapping: dict) -> str:
    return ", ".join(f"{key}: {value}" for key, value in mapping.items()) or "none"


def _summary(data: CardInputs) -> list[str]:
    config = data.config
    total = sum(data.counts[s]["images"] for s in SPLITS)
    per_split = ", ".join(f"{s} {data.counts[s]['images']}" for s in SPLITS)
    lines = [f"# {config.title} ({data.version})", ""]
    if not config.anonymized:
        lines += [NOT_ANONYMIZED, ""]
    todos = config.todo_fields()
    if todos:
        lines += ["> TODO fields still open: " + ", ".join(f"`{t}`" for t in todos), ""]
    lines += [
        "## Summary", "",
        f"- Version: {data.version}, created {data.created_at}",
        f"- Images: {total} ({per_split})",
        f"- Format: YOLO detection (`images/`, `labels/`, `data.yaml`), "
        f"{len(data.classes)} classes",
        f"- Profile: {data.profile or 'unknown'}",
        f"- Code commit: {data.git_commit or 'unknown'}",
        f"- Anonymized: {'yes' if config.anonymized else 'NO (images contain faces)'}",
        f"- Authors: {config.authors}",
        f"- Contact: {config.contact}", "",
    ]
    return lines


def _sources(data: CardInputs) -> list[str]:
    lines = ["## Sources and license", "",
             _row("Source", "URL or reference", "License", "Notes"), "|---|---|---|---|"]
    lines += [_row(s.name, s.url_or_reference, s.license, s.notes) for s in data.config.sources]
    lines += ["", "License and consent are stated only in this card; they are not tracked "
              "per video in the data.", "", "## Consent", "",
              data.config.consent or "Not stated in this card (null in the card config).", ""]
    return lines


def _classes_and_counts(data: CardInputs) -> list[str]:
    lines = ["## Classes", "", _row("Id", "Class"), "|---|---|"]
    lines += [_row(i, f"`{name}`") for i, name in enumerate(data.classes)]
    lines += ["", "`sin_objeto` (no object) has no id: its frames have an empty label file.",
              "", "## Counts", "",
              "Images per split and label state (`empty`: labelled with no object; "
              "`negative`: from a no-object video), and boxes per class.", "",
              _row("Split", "Images", *LABEL_STATES, *data.classes),
              "|" + "---|" * (2 + len(LABEL_STATES) + len(data.classes))]
    for split in SPLITS:
        c = data.counts[split]
        lines.append(_row(split, c["images"], *(c["label_states"].get(s, 0) for s in LABEL_STATES),
                          *(c["boxes"].get(n, 0) for n in data.classes)))
    return lines + [""]


def _capture(data: CardInputs) -> list[str]:
    lines = ["## Capture conditions", ""]
    capture = data.capture
    if capture is None:
        return lines + ["No manifest given (`--manifest`): capture conditions not summarized.", ""]
    lines += [f"- Videos: {capture['videos']}"
              + (f" ({capture['missing_in_manifest']} not in the manifest)"
                 if capture["missing_in_manifest"] else ""),
              f"- Cameras (videos): {_pairs(capture['cameras'])}",
              f"- Locations (videos): {_pairs(capture['locations'])}",
              f"- Subjects (videos): {_pairs(capture['subjects'])}",
              f"- Resolutions (videos): {_pairs(capture['resolutions'])}",
              f"- Frame rates (videos): {_pairs(capture['fps'])}", ""]
    return lines


def _processing(data: CardInputs) -> list[str]:
    lines = ["## Processing", "", _row("Stage", "Config", "sha256 (12)", "Key parameters"),
             "|---|---|---|---|"]
    for step in data.processing:
        digest = (step.get("sha256") or "not found")[:12]
        lines.append(_row(step["stage"], step.get("config") or "-", digest,
                          step.get("parameters") or "-"))
    return lines + ["", "Full hashes: `export_meta.json`.", ""]


def _quality_and_leakage(data: CardInputs) -> list[str]:
    lines = ["## Quality gates", ""]
    if data.quality is None:
        lines += ["No metrics.json given (`--quality-dir`): quality gates not summarized.", ""]
    else:
        summary = data.quality.get("gate_summary") or {}
        lines += [f"{summary.get('passed', 0)} passed, {summary.get('warnings', 0)} warnings, "
                  f"{summary.get('blocking_failed', 0)} blocking failures "
                  f"(of {summary.get('total', 0)}).", "",
                  _row("Gate", "Severity", "Status", "Detail"), "|---|---|---|---|"]
        lines += [_row(g.get("id"), g.get("severity"), g.get("status"), g.get("detail"))
                  for g in data.quality.get("gates", [])]
        lines.append("")
    lines += ["## Leakage checks", "",
              f"Status: {data.leakage.get('status', 'unknown')} (from `leakage_report.json`).", "",
              _row("Check", "Status", "Message"), "|---|---|---|"]
    lines += [_row(c.get("id"), c.get("status"), c.get("message"))
              for c in data.leakage.get("checks", [])]
    return lines + [""]


def _closing(data: CardInputs) -> list[str]:
    config = data.config
    lines = ["## Known limitations", ""]
    lines += [f"- {item}" for item in config.known_limitations] or ["- None recorded."]
    lines += ["", "## Intended use", "", config.intended_use, "",
              "## Out-of-scope use", "", config.out_of_scope_use, "",
              "## How to reproduce", "",
              f"From the repository root, at code commit {data.git_commit or 'unknown'}:", "",
              "```sh", *data.reproduce, "```", "",
              "Verify the files: `sha256sum -c checksums.sha256` from the dataset folder.", "",
              "## Version history", "",
              f"- {data.version} ({data.created_at[:10]}): exported by "
              "`ml.data_cleaning.s10_export`.", ""]
    return lines


def render_card(data: CardInputs) -> str:
    """Return the Markdown dataset card."""
    parts = (_summary, _sources, _classes_and_counts, _capture, _processing,
             _quality_and_leakage, _closing)
    return "\n".join(line for part in parts for line in part(data))
