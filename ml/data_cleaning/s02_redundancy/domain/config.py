"""Domain: the redundancy config model (grouping thresholds, thumbnail size, apply switch)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .errors import RedundancyError

_KEYS = ("max_hamming", "max_mse", "thumb_size", "apply")


@dataclass(frozen=True)
class RedundancyConfig:
    """Settings of the redundancy stage.

    ``max_hamming`` (0..64 bits) and ``max_mse`` (gray 0..255 scale, on
    ``thumb_size`` x ``thumb_size`` thumbnails) are the near-duplicate
    thresholds; the defaults 4 and 25.0 come from ``legacy/audit_duplicates.py``
    (MSE 5..25 = same pixels with compression noise or minimal motion).

    ``apply`` False (default) is report-only: decisions are written, but every
    frame stays ``selected`` and downstream stages use them all. The flow says
    measure before deciding: switch it on only after the hand review shows an
    acceptable over-pruning rate.
    """

    max_hamming: int = 4
    max_mse: float = 25.0
    thumb_size: int = 128
    apply: bool = False

    def __post_init__(self) -> None:
        _require(0 <= self.max_hamming <= 64, "max_hamming", "must be in 0..64",
                 self.max_hamming)
        _require(self.max_mse >= 0, "max_mse", "must be >= 0", self.max_mse)
        _require(8 <= self.thumb_size <= 1024, "thumb_size", "must be in 8..1024",
                 self.thumb_size)

    @classmethod
    def from_dict(cls, data: Mapping) -> RedundancyConfig:
        """Build and validate a config from its JSON-like mapping.

        Missing keys take the defaults.

        Raises:
            RedundancyError: Not an object, unknown keys, wrong types (booleans
                are not numbers, ``apply`` must be a boolean) or values out of range.
        """
        if not isinstance(data, Mapping):
            raise RedundancyError(f"config must be a JSON object, got {data!r}")
        unknown = sorted(set(data) - set(_KEYS))
        if unknown:
            raise RedundancyError(f"config: unknown keys {unknown}, allowed {list(_KEYS)}")
        values: dict = {}
        for name in ("max_hamming", "thumb_size"):
            if name in data:
                values[name] = _integer(data[name], name)
        if "max_mse" in data:
            values["max_mse"] = _number(data["max_mse"], "max_mse")
        if "apply" in data:
            if not isinstance(data["apply"], bool):
                raise RedundancyError(f"config: 'apply' must be true or false, "
                                      f"got {data['apply']!r}")
            values["apply"] = data["apply"]
        return cls(**values)

    def to_dict(self) -> dict:
        """Return the JSON-ready mapping (inverse of ``from_dict``)."""
        return {name: getattr(self, name) for name in _KEYS}


def _require(ok: bool, name: str, rule: str, value) -> None:
    """Raise RedundancyError naming the field when a range rule fails."""
    if not ok:
        raise RedundancyError(f"config: '{name}' {rule}, got {value!r}")


def _number(value, name: str) -> float:
    """Return ``value`` as float; booleans and non-numbers are rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RedundancyError(f"config: '{name}' must be a number, got {value!r}")
    return float(value)


def _integer(value, name: str) -> int:
    """Return ``value`` as int; booleans, floats and non-numbers are rejected."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RedundancyError(f"config: '{name}' must be an integer, got {value!r}")
    return value
