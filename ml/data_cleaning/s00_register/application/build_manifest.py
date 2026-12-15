"""Application: the "register videos" use case (scan, probe, dedup, status).

With an image-sequence profile (``input_kind: frames``) every segment of
images is registered as one video: no ffprobe, one row per segment.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from ...common.profile import DatasetProfile
from ..adapters.ffprobe_probe import probe_video
from ..adapters.filesystem import (
    GENERIC_FILE_STEM, LABEL_FILE_NAME, VIDEO_EXTENSIONS, find_frame_sets, find_videos,
    has_label_json, sha256_file, sha256_set, video_id_for,
)
from ..adapters.image_probe import probe_images
from ..domain.categories import (
    DEFAULT_RESOLUTION, SOURCE_CATEGORY_MAP, SOURCE_EXCLUDED_LABELS, resolve_category,
)
from ..domain.criteria import MIN_FPS, MIN_HEIGHT, MIN_WIDTH, evaluate_row
from ..domain.naming import DEFAULT_NAME_REGEX, blank_metadata, parse_name
from ..domain.video_record import VideoRecord
from ..ports import FrameSetProbe, VideoProbe

# Used when no profile is given: the built-in rules from before profiles
# existed (UCLM class folders plus own-recording name codes in one map).
BUILT_IN_PROFILE = DatasetProfile.from_dict({
    "name": "built_in",
    "description": "Built-in defaults used when build_manifest gets no profile.",
    "source": "public",
    "video_extensions": list(VIDEO_EXTENSIONS),
    "video_id_rule": {"generic_file_stem": GENERIC_FILE_STEM},
    "name_regex": DEFAULT_NAME_REGEX,
    "category_map": dict(SOURCE_CATEGORY_MAP),
    "excluded_labels": dict(SOURCE_EXCLUDED_LABELS),
    "category_resolution": list(DEFAULT_RESOLUTION),
    "labels": {"format": "coco", "file_name": LABEL_FILE_NAME, "location": "beside_video"},
    "acceptance": {"min_width": MIN_WIDTH, "min_height": MIN_HEIGHT, "min_fps": MIN_FPS},
})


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
    environment: str = "", profile: DatasetProfile | None = None,
    image_probe: FrameSetProbe = probe_images,
) -> tuple[list[dict], dict]:
    """Register every video under ``root``.

    Steps: scan and hash files, resolve the unified category (folder label,
    else name prefix), parse name metadata, probe each video, mark sha256
    duplicates (after sorting), then evaluate status per row.

    ``source`` and ``name_regex`` are taken as given:
    the caller (the CLI) resolves them from the profile and its overrides.
    Everything else dataset-specific (extensions, video id rule, category
    map, excluded labels, resolution order and default category, label file,
    acceptance minimums) comes from ``profile``. A video whose raw label is
    excluded gets status ``excluded`` with the profile's reason, so no later
    stage assigns or extracts it.

    Args:
        root: Read-only input folder.
        source: Value for the ``source`` column.
        name_regex: Regex passed to ``parse_name``.
        probe: Video probe; inject a fake in tests.
        environment: Value for the ``environment`` column (may be blank).
        profile: Dataset profile; None uses ``BUILT_IN_PROFILE``. A profile
            without ``labels`` marks every row ``has_label_json=false``.
            With ``input_kind: frames`` each segment of images is one video
            (see ``_frame_set_records``) and ``probe`` is not used.
        image_probe: Frame-set probe for image input; inject a fake in tests.

    Returns:
        ``(rows, stats)``: rows as dicts in ``COLUMNS`` order sorted by
        (video_id, rel_path); stats with ``probe_failures``, ``unparsed``,
        ``duplicates`` counts.
    """
    profile = profile or BUILT_IN_PROFILE
    acceptance = profile.acceptance
    stats = {"probe_failures": 0, "unparsed": 0, "duplicates": 0}
    if profile.input_kind == "frames":
        records = _frame_set_records(root, source, name_regex, environment, profile,
                                     image_probe, stats)
    else:
        records = _video_records(root, source, name_regex, environment, profile, probe, stats)
    records.sort(key=lambda r: (r.video_id, r.rel_path))
    stats["duplicates"] = _mark_duplicates(records)
    for record in records:
        record.status, record.exclusion_reason = evaluate_row(
            record.to_row(), acceptance.min_width, acceptance.min_height, acceptance.min_fps,
            excluded_reason=profile.exclusion_reason(record.source_category),
        )
    return [r.to_row() for r in records], stats


def _video_records(root: Path, source: str, name_regex: str, environment: str,
                   profile: DatasetProfile, probe: VideoProbe, stats: dict) -> list[VideoRecord]:
    """Build one record per video file (scan, hash, parse name, probe, category)."""
    records: list[VideoRecord] = []
    for path in find_videos(root, profile.video_extensions):
        rel = path.relative_to(root)
        video_id = video_id_for(path, profile.generic_file_stem)
        parts = parse_name(video_id, name_regex)
        if parts is None:
            print(f"WARNING: name does not match regex: {video_id}", file=sys.stderr)
            stats["unparsed"] += 1
            parts = blank_metadata()
        probed = probe(path)
        if probed is None:
            stats["probe_failures"] += 1
        source_category, category = resolve_category(
            _folder_for(rel, video_id), video_id, profile.category_map,
            profile.category_resolution, profile.category_case_sensitive,
            profile.default_category, profile.excluded_labels,
        )
        labelled = profile.labels is not None and has_label_json(path, profile.labels.file_name)
        record = VideoRecord(
            video_id=video_id,
            category=category,
            source_category=source_category,
            rel_path=rel.as_posix(),
            sha256=sha256_file(path),
            **parts,
            source=source,
            environment=environment,
            has_label_json="true" if labelled else "false",
        )
        record.apply_probe(probed)
        records.append(record)
    return records


def _frame_set_records(root: Path, source: str, name_regex: str, environment: str,
                       profile: DatasetProfile, image_probe: FrameSetProbe,
                       stats: dict) -> list[VideoRecord]:
    """Build one record per segment of images (image-sequence input).

    ``video_id`` is the segment id and ``rel_path`` the folder that holds
    its images, relative to ``root`` (``.`` for a flat folder). ``sha256``
    hashes the set (``sha256_set``), ``fps`` is the declared fps,
    ``duration_s`` the image count divided by it and ``codec`` the image
    format. ``has_label_json`` is ``true`` only when the profile has labels and
    every image of the segment has its ``<image stem>.xml`` beside it (VOC,
    ``beside_image``). Category, name metadata and acceptance follow the video rules;
    images whose name does not match ``frames.file_regex`` are reported on
    stderr and ignored. An unreadable image makes the whole set a probe
    failure.
    """
    spec = profile.frames
    sets, unmatched = find_frame_sets(root, spec.file_regex, spec.image_extensions)
    for path in unmatched:
        print(f"WARNING: image name does not match frames.file_regex: "
              f"{path.relative_to(root).as_posix()}", file=sys.stderr)
    records = []
    for (rel_dir, video_id), frames in sorted(sets.items()):
        paths = [path for _, path in frames]
        parts = parse_name(video_id, name_regex)
        if parts is None:
            print(f"WARNING: name does not match regex: {video_id}", file=sys.stderr)
            stats["unparsed"] += 1
            parts = blank_metadata()
        probed = image_probe(paths, spec.fps)
        labelled = profile.labels is not None and all(
            path.with_suffix(".xml").is_file() for path in paths)
        if probed is None:
            stats["probe_failures"] += 1
        source_category, category = resolve_category(
            _folder_for(paths[0].relative_to(root), video_id), video_id, profile.category_map,
            profile.category_resolution, profile.category_case_sensitive,
            profile.default_category, profile.excluded_labels,
        )
        record = VideoRecord(
            video_id=video_id,
            category=category,
            source_category=source_category,
            rel_path=rel_dir,
            sha256=sha256_set(paths),
            **parts,
            source=source,
            environment=environment,
            has_label_json="true" if labelled else "false",
        )
        record.apply_probe(probed)
        records.append(record)
    return records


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
