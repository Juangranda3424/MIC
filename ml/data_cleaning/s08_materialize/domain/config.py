"""Domain: the materialize config model (leakage group keys and near-duplicate settings)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .errors import MaterializeError

_KEYS = ("blocking_group_keys", "warning_group_keys", "near_duplicate_max_hamming",
         "near_duplicate_sample", "seed",
         "require_class_coverage")


@dataclass(frozen=True)
class MaterializeConfig:
    """Settings of the leakage checks.

    A value of a ``blocking_group_keys`` column found in more than one split
    stops the stage; a ``warning_group_keys`` value only warns. UCLM has the
    single subject ``V1`` in every split and camera ``C1`` in all three, so
    subject and camera warn by default. ``video_id`` must always block.

    Cross-split pairs with a pHash Hamming distance ``<=
    near_duplicate_max_hamming`` are reported (warning); ``near_duplicate_sample``
    of them, drawn with ``seed``, are listed for a look by hand.

    ``require_class_coverage`` (default true) fails a class with boxes that is
    missing from a split; false is for a dataset deliberately assigned to a
    subset of the splits (e.g. train only, merged later with ``s08b_merge``,
    which always requires coverage on the union).
    """

    blocking_group_keys: tuple[str, ...] = ("video_id", "location_id")
    warning_group_keys: tuple[str, ...] = ("subject_id", "camera_id")
    near_duplicate_max_hamming: int = 4
    near_duplicate_sample: int = 50
    seed: int = 42
    require_class_coverage: bool = True

    def __post_init__(self) -> None:
        if "video_id" not in self.blocking_group_keys:
            raise MaterializeError("config: 'blocking_group_keys' must include 'video_id'")
        overlap = sorted(set(self.blocking_group_keys) & set(self.warning_group_keys))
        if overlap:
            raise MaterializeError(f"config: keys both blocking and warning: {overlap}")
        if not 0 <= self.near_duplicate_max_hamming <= 64:
            raise MaterializeError("config: 'near_duplicate_max_hamming' must be in 0..64, "
                                   f"got {self.near_duplicate_max_hamming!r}")
        if self.near_duplicate_sample < 0:
            raise MaterializeError("config: 'near_duplicate_sample' must be >= 0, "
                                   f"got {self.near_duplicate_sample!r}")

    @property
    def group_keys(self) -> tuple[str, ...]:
        """Every group key, blocking first."""
        return self.blocking_group_keys + self.warning_group_keys

    @classmethod
    def from_dict(cls, data: Mapping) -> MaterializeConfig:
        """Build and validate a config from its JSON-like mapping (missing keys: defaults).

        Raises:
            MaterializeError: Not an object, unknown keys, wrong types or values
                out of range.
        """
        if not isinstance(data, Mapping):
            raise MaterializeError(f"config must be a JSON object, got {data!r}")
        unknown = sorted(set(data) - set(_KEYS))
        if unknown:
            raise MaterializeError(f"config: unknown keys {unknown}, allowed {list(_KEYS)}")
        values: dict = {}
        for name in ("blocking_group_keys", "warning_group_keys"):
            if name in data:
                values[name] = _keys(data[name], name)
        for name in ("near_duplicate_max_hamming", "near_duplicate_sample", "seed"):
            if name in data:
                values[name] = _integer(data[name], name)
        if "require_class_coverage" in data:
            values["require_class_coverage"] = _boolean(data["require_class_coverage"],
                                                        "require_class_coverage")
        return cls(**values)

    def to_dict(self) -> dict:
        """Return the JSON-ready mapping (inverse of ``from_dict``)."""
        data = {name: getattr(self, name) for name in _KEYS if name != "require_class_coverage"}
        for name in ("blocking_group_keys", "warning_group_keys"):
            data[name] = list(data[name])
        if not self.require_class_coverage:  # default stays out: existing reports unchanged
            data["require_class_coverage"] = False
        return data


def _keys(value, name: str) -> tuple[str, ...]:
    """Return a list of non-blank, distinct column names as a tuple."""
    if (not isinstance(value, list)
            or not all(isinstance(v, str) and v.strip() for v in value)
            or len(set(value)) != len(value)):
        raise MaterializeError(f"config: '{name}' must be a list of distinct column names, "
                               f"got {value!r}")
    return tuple(value)


def _integer(value, name: str) -> int:
    """Return ``value`` as int; booleans, floats and non-numbers are rejected."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise MaterializeError(f"config: '{name}' must be an integer, got {value!r}")
    return value


def _boolean(value, name: str) -> bool:
    """Return ``value`` when it is a real bool; other types are rejected."""
    if not isinstance(value, bool):
        raise MaterializeError(f"config: '{name}' must be true or false, got {value!r}")
    return value
