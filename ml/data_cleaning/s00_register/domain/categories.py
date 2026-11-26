"""Domain: map raw dataset labels to the unified model categories (pure rules).

The unified categories themselves live in ``ml.data_cleaning.common.categories``
and are re-exported here. Which raw labels map to them, and where the raw label
is read from (top-level folder or name prefix), comes from the dataset profile;
the defaults below are the built-in map and excluded labels used when no
profile is given (UCLM class folders plus own-recording name codes).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...common.categories import (
    ARMA_DE_FUEGO,
    CUCHILLO,
    LABELED_CATEGORIES,
    OBJETO_NO_PELIGROSO,
    SIN_OBJETO,
    UNIFIED_CATEGORIES,
    excluded_reason,
)

__all__ = [
    "ARMA_DE_FUEGO", "CUCHILLO", "DEFAULT_RESOLUTION", "LABELED_CATEGORIES",
    "OBJETO_NO_PELIGROSO", "SIN_OBJETO", "SOURCE_CATEGORY_MAP", "SOURCE_EXCLUDED_LABELS",
    "UNIFIED_CATEGORIES", "name_prefix", "resolve_category", "unify_category",
]

SOURCE_CATEGORY_MAP: dict[str, str] = {
    # Public dataset class labels (UCLM, Mock Attack).
    "Handgun": ARMA_DE_FUEGO,
    "Knife": CUCHILLO,
    "No_Gun": SIN_OBJETO,
    # Own-recording name codes (``<code>_C01_P003_V02_T004``).
    "AF": ARMA_DE_FUEGO,
    "CU": CUCHILLO,
    "ONP": OBJETO_NO_PELIGROSO,
    "SO": SIN_OBJETO,
}
SOURCE_EXCLUDED_LABELS: dict[str, str] = {
    # Long firearms: the model detects only handguns and knives.
    "Machine_Gun": "long_firearm",
    "Short_rifle": "long_firearm",
}
DEFAULT_RESOLUTION = ("folder", "name_prefix")


def unify_category(
    raw: str | None, category_map: Mapping[str, str] = SOURCE_CATEGORY_MAP,
    case_sensitive: bool = True,
) -> str:
    """Map a raw class label or name code to its unified category.

    Args:
        raw: Dataset class label (e.g. ``"Handgun"``) or own-recording code
            (e.g. ``"AF"``).
        category_map: Raw label → unified category (from the profile).
        case_sensitive: When False, labels are compared case-insensitively.

    Returns:
        One of ``UNIFIED_CATEGORIES``, or ``""`` when the label is unknown.
    """
    raw = raw or ""
    if case_sensitive:
        return category_map.get(raw, "")
    folded = raw.casefold()
    return next((v for k, v in category_map.items() if k.casefold() == folded), "")


def name_prefix(video_id: str) -> str:
    """Return the part of a video id before the first ``_`` (blank if none)."""
    prefix, sep, _ = video_id.partition("_")
    return prefix if sep else ""


def resolve_category(
    folder: str, video_id: str, category_map: Mapping[str, str] = SOURCE_CATEGORY_MAP,
    resolution: Sequence[str] = DEFAULT_RESOLUTION, case_sensitive: bool = True,
    default_category: str | None = None, excluded_labels: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve the raw and unified category of one video.

    The candidates are tried in ``resolution`` order: ``"folder"`` is the
    top-level folder under the input root and ``"name_prefix"`` the video id
    part before the first ``_`` (own recordings such as ``AF_C01_P003_V02_T004``).

    Args:
        folder: Top-level folder under the input root (blank for flat layouts).
        video_id: Video identifier (folder name or file stem).
        category_map: Raw label → unified category (from the profile).
        resolution: Ordered candidates, a subset of ``("folder", "name_prefix")``.
        case_sensitive: When False, labels are compared case-insensitively.
        default_category: Unified category used when no candidate maps
            (from the profile; None keeps the category blank).
        excluded_labels: Raw label → exclusion reason (from the profile). Any
            excluded candidate wins over mapped ones and the default.

    Returns:
        ``(source_category, category)``. When nothing maps, ``category`` is
        ``default_category`` (``""`` when None) and ``source_category`` keeps
        the first non-blank candidate for traceability. An excluded video
        gives ``(excluded raw label, "")``.
    """
    values = {"folder": folder, "name_prefix": name_prefix(video_id)}
    candidates = [values[step] for step in resolution]
    for raw in candidates:
        if excluded_reason(raw, excluded_labels or {}, case_sensitive):
            return raw, ""
    for raw in candidates:
        unified = unify_category(raw, category_map, case_sensitive)
        if unified:
            return raw, unified
    return next((raw for raw in candidates if raw), ""), default_category or ""
