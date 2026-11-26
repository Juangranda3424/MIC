"""Domain: assign manifest rows to splits and check them for leakage (pure functions)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from ...s00_register.domain.categories import UNIFIED_CATEGORIES
from .config import SPLITS, FrozenVideo, SplitConfig
from .errors import SplitError

ASSIGNABLE_STATUSES = frozenset({"accepted", "pending_label"})
OUTPUT_COLUMNS = [
    "video_id", "sha256", "category", "location_id", "subject_id", "camera_id", "split",
]
BLANK = "(blank)"


def assign_rows(rows: Iterable[Mapping], config: SplitConfig) -> tuple[list[dict], dict]:
    """Assign every assignable manifest row to the split of its group.

    Only rows with status ``accepted`` or ``pending_label`` are assigned; the
    rest are skipped and counted by status.

    Args:
        rows: Manifest rows (extra columns such as ``fps`` are
            ignored and not required).
        config: Group-to-split assignment.

    Returns:
        ``(assigned, skipped)``: output rows keyed by ``OUTPUT_COLUMNS``,
        sorted by split order then ``video_id``; and skipped counts by status.

    Raises:
        SplitError: A group present in the manifest is not in the config
            (new groups must be assigned explicitly).
    """
    lookup = config.split_of_group()
    assigned: list[dict] = []
    skipped: Counter = Counter()
    unassigned: set[str] = set()
    for row in rows:
        if row.get("status") not in ASSIGNABLE_STATUSES:
            skipped[row.get("status") or BLANK] += 1
            continue
        group = row.get(config.group_key) or ""
        split = lookup.get(group)
        if split is None:
            unassigned.add(group or BLANK)
            continue
        out = {col: row.get(col, "") for col in OUTPUT_COLUMNS[:-1]}
        out["split"] = split
        assigned.append(out)
    if unassigned:
        raise SplitError(
            f"unassigned group ({config.group_key}): {', '.join(sorted(unassigned))}; "
            "add each one to exactly one split in the config"
        )
    assigned.sort(key=lambda r: (SPLITS.index(r["split"]), r["video_id"]))
    return assigned, dict(sorted(skipped.items()))


def _values_by_split(assigned: Iterable[Mapping], key: str) -> dict[str, set[str]]:
    """Return, for each value of ``key``, the set of splits it appears in."""
    found: dict[str, set[str]] = defaultdict(set)
    for row in assigned:
        found[row[key]].add(row["split"])
    return found


def check_category_coverage(assigned: list[Mapping]) -> None:
    """Require every unified category present in the data to appear in every split.

    Raises:
        SplitError: Listing each missing (category, split) pair.
    """
    present = _values_by_split(assigned, "category")
    missing = [
        f"{category} not in {', '.join(s for s in SPLITS if s not in splits)}"
        for category, splits in sorted(present.items())
        if category in UNIFIED_CATEGORIES and set(SPLITS) - splits
    ]
    if missing:
        raise SplitError(f"category missing from split: {'; '.join(missing)}")


def check_hash_leakage(assigned: list[Mapping]) -> None:
    """Require every sha256 to appear in a single split.

    Raises:
        SplitError: Listing each hash found in more than one split.
    """
    leaked = {h: s for h, s in _values_by_split(assigned, "sha256").items() if len(s) > 1}
    if leaked:
        detail = "; ".join(f"{h} in {', '.join(sorted(s))}" for h, s in sorted(leaked.items()))
        raise SplitError(f"sha256 in more than one split: {detail}")


def snapshot_test_set(assigned: Iterable[Mapping]) -> tuple[FrozenVideo, ...]:
    """Return the current test set as sorted ``FrozenVideo`` entries."""
    return tuple(sorted(
        FrozenVideo(r["video_id"], r["sha256"]) for r in assigned if r["split"] == "test"
    ))


def excluded_videos(rows: Iterable[Mapping]) -> dict[str, str]:
    """Return ``{video_id: exclusion_reason}`` of the excluded manifest rows."""
    return {row["video_id"]: row.get("exclusion_reason") or BLANK
            for row in rows if row.get("status") == "excluded"}


def check_frozen_test(assigned: list[Mapping], config: SplitConfig,
                      excluded: Mapping[str, str] | None = None) -> None:
    """Require the computed test set to equal the frozen one, when frozen.

    ``excluded`` (``excluded_videos``) only explains a failure: a frozen video
    that is now excluded still fails the check, the freeze is never relaxed.

    Raises:
        SplitError: The test set differs (added, removed or re-hashed videos);
            the message points to ``--unfreeze``.
    """
    if config.frozen_test is None:
        return
    current = set(snapshot_test_set(assigned))
    frozen = set(config.frozen_test)
    if current == frozen:
        return
    added = sorted(v.video_id for v in current - frozen)
    removed = sorted(v.video_id for v in frozen - current)
    by_reason: dict[str, list[str]] = defaultdict(list)
    for video_id in removed:
        if video_id in (excluded or {}):
            by_reason[excluded[video_id]].append(video_id)
    detail = "".join(f" Frozen videos excluded in the manifest: {reason} {ids}."
                     for reason, ids in sorted(by_reason.items()))
    raise SplitError(
        f"test set differs from the frozen test (new or changed: {added or 'none'}; "
        f"missing or changed: {removed or 'none'}).{detail} Fix the data, or run with "
        "--unfreeze to clear the freeze explicitly and --freeze again."
    )


def leakage_warnings(assigned: list[Mapping]) -> list[str]:
    """Return non-fatal warnings: subjects shared across splits, cameras missing from a split."""
    warnings = [
        f"subject {subject} appears in splits {', '.join(sorted(splits))}"
        for subject, splits in sorted(_values_by_split(assigned, "subject_id").items())
        if len(splits) > 1
    ]
    warnings += [
        f"camera {camera} missing from splits {', '.join(sorted(set(SPLITS) - splits))}"
        for camera, splits in sorted(_values_by_split(assigned, "camera_id").items())
        if set(SPLITS) - splits
    ]
    return warnings
