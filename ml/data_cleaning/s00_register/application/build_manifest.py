"""Application: the "register videos" use case (scan, probe, dedup, status)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from ..adapters.ffprobe_probe import probe_video
from ..adapters.filesystem import find_videos, has_label_json, sha256_file, video_id_for
from ..domain.categories import resolve_category
from ..domain.criteria import evaluate_row
from ..domain.naming import blank_metadata, parse_name
from ..domain.video_record import VideoRecord
from ..ports import VideoProbe


def _folder_for(rel: Path, video_id: str) -> str:
    """Return the top-level folder (raw class label), or blank for flat layouts."""
    return rel.parts[0] if len(rel.parts) > 1 and rel.parts[0] != video_id else ""


def _mark_duplicates(records: list[VideoRecord]) -> int:
    """Point each repeated sha256 at its first video id; return the duplicate count."""
    seen: dict[str, str] = {}
    duplicates = 0
    for record in records:
        if record.sha256 in seen:
            record.duplicate_of = seen[record.sha256]
            duplicates += 1
        else:
            seen[record.sha256] = record.video_id
    return duplicates


def build_manifest(
    root: Path, source: str, name_regex: str, probe: VideoProbe = probe_video,
    environment: str = "", license_or_consent: str = "",
) -> tuple[list[dict], dict]:
    """Register every video under ``root``.

    Steps: scan and hash files, resolve the unified category (folder label,
    else name prefix), parse name metadata, probe each video, mark sha256
    duplicates (after sorting), then evaluate status per row.

    Args:
        root: Read-only input folder.
        source: Value for the ``source`` column.
        name_regex: Regex passed to ``parse_name``.
        probe: Video probe; inject a fake in tests.
        environment: Value for the ``environment`` column (may be blank).
        license_or_consent: Value for the ``license_or_consent`` column; blank
            rows are excluded with ``missing_license``.

    Returns:
        ``(rows, stats)``: rows as dicts in ``COLUMNS`` order sorted by
        (video_id, rel_path); stats with ``probe_failures``, ``unparsed``,
        ``duplicates`` counts.
    """
    records: list[VideoRecord] = []
    stats = {"probe_failures": 0, "unparsed": 0, "duplicates": 0}
    for path in find_videos(root):
        rel = path.relative_to(root)
        video_id = video_id_for(path)
        parts = parse_name(video_id, name_regex)
        if parts is None:
            print(f"WARNING: name does not match regex: {video_id}", file=sys.stderr)
            stats["unparsed"] += 1
            parts = blank_metadata()
        probed = probe(path)
        if probed is None:
            stats["probe_failures"] += 1
        source_category, category = resolve_category(_folder_for(rel, video_id), video_id)
        record = VideoRecord(
            video_id=video_id,
            category=category,
            source_category=source_category,
            rel_path=rel.as_posix(),
            sha256=sha256_file(path),
            **parts,
            source=source,
            license_or_consent=license_or_consent,
            environment=environment,
            has_label_json="true" if has_label_json(path) else "false",
        )
        record.apply_probe(probed)
        records.append(record)
    records.sort(key=lambda r: (r.video_id, r.rel_path))
    stats["duplicates"] = _mark_duplicates(records)
    for record in records:
        record.status, record.exclusion_reason = evaluate_row(record.to_row())
    return [r.to_row() for r in records], stats


def summary_lines(rows: list[dict], stats: dict) -> list[str]:
    """Return the human-readable run summary, one line per item.

    Args:
        rows: Manifest rows from ``build_manifest``.
        stats: Stats dict from ``build_manifest``.

    Returns:
        Lines with totals by unified category (``(blank)`` when unknown),
        location, status and exclusion reason.
    """
    def counts(values) -> dict:
        return dict(sorted(Counter(values).items()))

    return [
        f"videos: {len(rows)}",
        f"by category: {counts(r['category'] or '(blank)' for r in rows)}",
        f"by location: {counts(r['location_id'] or '(blank)' for r in rows)}",
        f"duplicates: {stats['duplicates']}",
        f"ffprobe failures: {stats['probe_failures']}",
        f"unparsed names: {stats['unparsed']}",
        f"by status: {counts(r['status'] for r in rows)}",
        f"by exclusion_reason: {counts(r['exclusion_reason'] for r in rows if r['exclusion_reason'])}",
    ]
