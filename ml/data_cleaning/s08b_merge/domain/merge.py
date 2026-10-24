"""Domain: preconditions, collisions and merged frames of several s08 datasets (pure).

An input is mergeable when it is a finished ``s08_materialize`` output: the
marker, a ``leakage_report.json`` without blocking failures (warnings are
allowed and carried into the merged status), a ``materialized_index.csv``
whose files exist, and ``data.yaml`` names (when present) equal to the
report's classes. Every input must declare the same classes in the same
order, and no ``frame_id`` or output file name may appear in two inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ...common.categories import DETECTION_CLASSES
from ...s08_materialize.domain.selection import Box, SelectedFrame
from .errors import MergeError

SOURCE_NAME = re.compile(r"[A-Za-z0-9_-]+")
_YAML_NAME = re.compile(r"\s+(\d+):\s*(\S+)\s*")
_LISTED = 10  # colliding values listed per kind


@dataclass
class SourceData:
    """What was read from one input dataset (``report`` / ``rows`` None when absent)."""

    name: str
    path: str
    marker: bool
    report: dict | None
    rows: list[dict] | None
    yaml_names: list[str] | None = None
    missing_files: list[str] = field(default_factory=list)


def parse_source_spec(spec: str) -> tuple[str, str]:
    """Split ``NAME=PATH``.

    Raises:
        MergeError: No ``=``, an empty path, or a name outside ``[A-Za-z0-9_-]+``.
    """
    name, sep, path = spec.partition("=")
    if not sep or not path:
        raise MergeError(f"--source must be NAME=PATH, got {spec!r}")
    if not SOURCE_NAME.fullmatch(name):
        raise MergeError(f"--source name must match [A-Za-z0-9_-]+, got {name!r}")
    return name, path


def data_yaml_names(text: str) -> list[str]:
    """Class names by id from the ``names:`` block of an s10 ``data.yaml``."""
    names: dict[int, str] = {}
    inside = False
    for line in text.splitlines():
        if line.strip() == "names:":
            inside = True
            continue
        match = _YAML_NAME.fullmatch(line) if inside else None
        if match:
            names[int(match.group(1))] = match.group(2)
        elif inside and line.strip():
            break
    return [names[i] for i in sorted(names)]


def source_errors(source: SourceData, marker: str) -> list[str]:
    """Why one input cannot be merged (empty when it can)."""
    where = f"{source.name} ({source.path})"
    errors = []
    if not source.marker:
        errors.append(f"{where}: no {marker}: not written by s08_materialize")
    if source.report is None:
        errors.append(f"{where}: no leakage_report.json")
    else:
        failed = [c.get("id", "?") for c in source.report.get("checks", [])
                  if c.get("status") == "fail"]
        if failed or source.report.get("status") == "fail":
            errors.append(f"{where}: leakage_report.json has blocking failures: "
                          f"{', '.join(failed) or 'status fail'}")
        classes = source.report.get("classes")
        if source.yaml_names is not None and source.yaml_names != classes:
            errors.append(f"{where}: data.yaml names {source.yaml_names} differ from the "
                          f"leakage_report.json classes {classes}")
    if source.rows is None:
        errors.append(f"{where}: no materialized_index.csv")
    if source.missing_files:
        more = (f" (+{len(source.missing_files) - _LISTED} more)"
                if len(source.missing_files) > _LISTED else "")
        errors.append(f"{where}: {len(source.missing_files)} indexed file(s) missing: "
                      f"{', '.join(source.missing_files[:_LISTED])}{more}")
    return errors


def class_errors(sources: list[SourceData]) -> list[str]:
    """Every input must list ``DETECTION_CLASSES`` (same names, same ids)."""
    expected = list(DETECTION_CLASSES)
    return [f"{s.name}: classes {s.report.get('classes')} differ from {expected}"
            for s in sources if s.report is not None and s.report.get("classes") != expected]


def collision_errors(sources: list[SourceData]) -> list[str]:
    """A ``frame_id`` or output file name present in more than one input."""
    errors = []
    for column in ("frame_id", "image_rel_path", "label_rel_path"):
        owners: dict[str, list[str]] = {}
        for source in sources:
            for row in source.rows or []:
                owners.setdefault(row[column], []).append(source.name)
        clashes = sorted(value for value, names in owners.items() if len(names) > 1)
        if clashes:
            listed = ", ".join(f"{v} ({'/'.join(owners[v])})" for v in clashes[:_LISTED])
            more = f" (+{len(clashes) - _LISTED} more)" if len(clashes) > _LISTED else ""
            errors.append(f"{len(clashes)} {column} value(s) in several inputs: {listed}{more}")
    return errors


def merged_frames(sources: list[SourceData]) -> tuple[list[dict], list[SelectedFrame],
                                                     list[str], list[int]]:
    """Return the merged index rows (``dataset`` column first) and, aligned with them,
    frames for the s08 leakage checks, sha256s and pHashes.

    Box geometry is not needed by the checks: each frame gets one zero-size
    box per counted ``n_<class>``. The only group key is ``video_id`` (the
    index holds no other group column).

    Raises:
        MergeError: A count or pHash in an index cannot be parsed.
    """
    rows, frames, sha256s, phashes = [], [], [], []
    for source in sources:
        for row in source.rows or []:
            try:
                boxes = tuple(Box(name, 0.0, 0.0, 0.0, 0.0)
                              for name in DETECTION_CLASSES
                              for _ in range(int(row[f"n_{name}"])))
                phash = int(row["phash"], 16)
            except ValueError as exc:
                raise MergeError(f"{source.name}: frame {row['frame_id']}: {exc}") from None
            rows.append({"dataset": source.name, **row})
            frames.append(SelectedFrame(
                frame_id=row["frame_id"], video_id=row["video_id"], split=row["split"],
                rel_path=row["image_rel_path"], width=0, height=0,
                label_state=row["label_state"], boxes=boxes,
                groups={"video_id": row["video_id"]}))
            sha256s.append(row["sha256"])
            phashes.append(phash)
    return rows, frames, sha256s, phashes
