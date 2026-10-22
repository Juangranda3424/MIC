"""Domain: parse camera/location/subject/take metadata encoded in a video name."""

from __future__ import annotations

import re

DEFAULT_NAME_REGEX = (
    r"^[A-Za-z0-9]+_(?P<camera>C\d+)_(?P<location>P\d+)"
    r"_(?P<subject>V\d+)_.+$"
)
METADATA_FIELDS = ("camera_id", "location_id", "subject_id", "take_id")
REQUIRED_METADATA = ("camera_id", "location_id", "subject_id")


def parse_name(video_id: str, pattern: str) -> dict | None:
    """Extract name metadata from a video id.

    Args:
        video_id: Video identifier (folder name or file stem).
        pattern: Regex with optional named groups ``camera``, ``location``,
            ``subject`` and ``take``.

    Returns:
        Dict with ``camera_id``, ``location_id``, ``subject_id``, ``take_id``
        (blank when a group is missing), or None when the name does not match.
    """
    match = re.match(pattern, video_id)
    if not match:
        return None
    groups = match.groupdict()
    return {
        "camera_id": groups.get("camera") or "",
        "location_id": groups.get("location") or "",
        "subject_id": groups.get("subject") or "",
        "take_id": groups.get("take") or "",
    }


def blank_metadata() -> dict:
    """Return the metadata dict used when a name cannot be parsed (all blank)."""
    return {key: "" for key in METADATA_FIELDS}
