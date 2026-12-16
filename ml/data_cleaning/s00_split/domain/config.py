"""Domain: the split config model (group assignment and frozen test set)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .errors import SplitError

SPLITS = ("train", "val", "test")


@dataclass(frozen=True, order=True)
class FrozenVideo:
    """One video of the frozen test set, identified by id and content hash."""

    video_id: str
    sha256: str


@dataclass(frozen=True)
class SplitConfig:
    """Which groups go to which split, plus the frozen test set if any.

    ``groups`` maps every split in ``SPLITS`` to its group values (e.g.
    location ids). ``frozen_test`` is None when the test set is not frozen.
    ``require_category_coverage`` (default true) makes every present category
    appear in train, val and test; false lets a dataset go to a subset of the
    splits (e.g. train only), the other checks still run.
    """

    group_key: str
    groups: dict[str, tuple[str, ...]]
    frozen_test: tuple[FrozenVideo, ...] | None = None
    require_category_coverage: bool = True

    @classmethod
    def from_dict(cls, data: Mapping) -> SplitConfig:
        """Build and validate a config from its JSON-like mapping.

        Args:
            data: Mapping with ``group_key``, ``groups`` (split -> list of
                group values) and optional ``frozen_test`` (``{"videos":
                [{"video_id", "sha256"}, ...]}`` or null) and
                ``require_category_coverage`` (bool, default true).

        Returns:
            The validated config.

        Raises:
            SplitError: Missing ``group_key``, splits other than ``SPLITS``,
                a group listed in more than one split, or a non-bool
                ``require_category_coverage``.
        """
        group_key = data.get("group_key")
        if not group_key or not isinstance(group_key, str):
            raise SplitError("config: 'group_key' must be a non-empty string")
        raw_groups = data.get("groups") or {}
        if set(raw_groups) != set(SPLITS):
            raise SplitError(
                f"config: 'groups' must define exactly the splits {list(SPLITS)}, "
                f"got {sorted(raw_groups)}"
            )
        groups = {split: tuple(dict.fromkeys(str(g) for g in raw_groups[split])) for split in SPLITS}
        _check_disjoint(groups)
        coverage = data.get("require_category_coverage", True)
        if not isinstance(coverage, bool):
            raise SplitError("config: 'require_category_coverage' must be true or false, "
                             f"got {coverage!r}")
        return cls(group_key, groups, _parse_frozen(data.get("frozen_test")), coverage)

    def to_dict(self) -> dict:
        """Return the JSON-ready mapping (inverse of ``from_dict``)."""
        frozen = None
        if self.frozen_test is not None:
            frozen = {"videos": [
                {"video_id": v.video_id, "sha256": v.sha256} for v in self.frozen_test
            ]}
        data = {
            "group_key": self.group_key,
            "groups": {split: list(self.groups[split]) for split in SPLITS},
            "frozen_test": frozen,
        }
        if not self.require_category_coverage:  # default stays out: existing configs unchanged
            data["require_category_coverage"] = False
        return data

    def split_of_group(self) -> dict[str, str]:
        """Return a lookup from group value to its split."""
        return {group: split for split in SPLITS for group in self.groups[split]}


def _check_disjoint(groups: dict[str, tuple[str, ...]]) -> None:
    """Raise SplitError when a group value is listed in two or more splits."""
    owners: dict[str, list[str]] = {}
    for split in SPLITS:
        for group in groups[split]:
            owners.setdefault(group, []).append(split)
    shared = {g: s for g, s in owners.items() if len(s) > 1}
    if shared:
        detail = "; ".join(f"{g} in {', '.join(s)}" for g, s in sorted(shared.items()))
        raise SplitError(f"config: group listed in more than one split: {detail}")


def _parse_frozen(raw) -> tuple[FrozenVideo, ...] | None:
    """Parse the ``frozen_test`` entry; None or missing means not frozen."""
    if raw is None:
        return None
    try:
        videos = [FrozenVideo(str(v["video_id"]), str(v["sha256"])) for v in raw["videos"]]
    except (KeyError, TypeError) as exc:
        raise SplitError(
            "config: 'frozen_test' must be null or {\"videos\": [{\"video_id\", \"sha256\"}]}"
        ) from exc
    return tuple(sorted(videos))
