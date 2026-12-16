"""Shared fixtures for the split-stage tests (in-memory manifest rows and configs)."""

from __future__ import annotations

from ml.data_cleaning.s00_split.domain.config import SplitConfig

GROUPS = {"train": ["P1", "P3"], "val": ["P4"], "test": ["P2"]}


def row(video_id: str, location: str, category: str = "arma_de_fuego", **overrides) -> dict:
    """Return one manifest row with sensible defaults (accepted, camera C1, subject V1)."""
    data = {
        "video_id": video_id, "sha256": f"h-{video_id}", "category": category,
        "location_id": location, "subject_id": "V1", "camera_id": "C1", "status": "accepted",
    }
    data.update(overrides)
    return data


def balanced_rows() -> list[dict]:
    """Return rows where every split holds both categories (one group per split)."""
    rows = []
    for loc in ("P1", "P2", "P3", "P4"):
        rows.append(row(f"{loc}_gun", loc, "arma_de_fuego"))
        rows.append(row(f"{loc}_neg", loc, "sin_objeto"))
    return rows


def config(frozen=None, groups=None, **extra) -> SplitConfig:
    """Return a SplitConfig keyed by location_id."""
    data = {"group_key": "location_id", "groups": groups or GROUPS, **extra}
    if frozen is not None:
        data["frozen_test"] = {"videos": frozen}
    return SplitConfig.from_dict(data)
