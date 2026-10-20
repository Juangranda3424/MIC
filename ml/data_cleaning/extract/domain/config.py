"""Domain: the extract config model (sampling, discard and flag thresholds)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .errors import ExtractError

_TOP_KEYS = ("fps", "jpeg_quality", "saturation_value", "discard", "flags")
_DISCARD_KEYS = ("black_max_luma", "frozen_max_diff")
_FLAG_KEYS = ("min_sharpness", "min_luma", "max_saturated_pct")


@dataclass(frozen=True)
class ExtractConfig:
    """Settings of the extract stage.

    Sampling: ``fps`` frames per second and ffmpeg ``jpeg_quality`` (``-q:v``,
    2 best .. 31 worst). ``saturation_value`` is the gray level counted as
    saturated. Discard thresholds remove unusable frames: black when
    ``luma_mean <= black_max_luma``, frozen when ``diff_prev <=
    frozen_max_diff`` (default 0.0: only bit-identical frames, because static
    CCTV scenes legitimately show near-zero motion). Flag thresholds stay
    None (flag disabled) until the manual calibration.
    """

    fps: float = 2.0
    jpeg_quality: int = 2
    saturation_value: int = 250
    black_max_luma: float = 8.0
    frozen_max_diff: float = 0.0
    min_sharpness: float | None = None
    min_luma: float | None = None
    max_saturated_pct: float | None = None

    def __post_init__(self) -> None:
        _require(self.fps > 0, "fps", "must be > 0", self.fps)
        _require(2 <= self.jpeg_quality <= 31, "jpeg_quality", "must be in 2..31", self.jpeg_quality)
        _require(1 <= self.saturation_value <= 255, "saturation_value", "must be in 1..255",
                 self.saturation_value)
        for name in _DISCARD_KEYS:
            _require(getattr(self, name) >= 0, name, "must be >= 0", getattr(self, name))
        for name in _FLAG_KEYS:
            value = getattr(self, name)
            _require(value is None or value >= 0, name, "must be null or >= 0", value)
        pct = self.max_saturated_pct
        _require(pct is None or pct <= 100, "max_saturated_pct", "must be <= 100", pct)

    @classmethod
    def from_dict(cls, data: Mapping) -> ExtractConfig:
        """Build and validate a config from its JSON-like mapping.

        Args:
            data: Mapping with optional ``fps``, ``jpeg_quality``,
                ``saturation_value``, ``discard`` ({``black_max_luma``,
                ``frozen_max_diff``}) and ``flags`` ({``min_sharpness``,
                ``min_luma``, ``max_saturated_pct``}). Missing keys take the
                defaults.

        Returns:
            The validated config.

        Raises:
            ExtractError: Unknown keys, wrong types (booleans are not numbers)
                or values out of range.
        """
        _check_keys(data, _TOP_KEYS, "config")
        discard = _section(data, "discard", _DISCARD_KEYS)
        flags = _section(data, "flags", _FLAG_KEYS)
        values: dict = {}
        if "fps" in data:
            values["fps"] = _number(data["fps"], "fps")
        for name in ("jpeg_quality", "saturation_value"):
            if name in data:
                values[name] = _integer(data[name], name)
        for name in _DISCARD_KEYS:
            if name in discard:
                values[name] = _number(discard[name], name)
        for name in _FLAG_KEYS:
            if name in flags:
                values[name] = None if flags[name] is None else _number(flags[name], name)
        return cls(**values)

    def to_dict(self) -> dict:
        """Return the JSON-ready mapping (inverse of ``from_dict``)."""
        return {
            "fps": self.fps,
            "jpeg_quality": self.jpeg_quality,
            "saturation_value": self.saturation_value,
            "discard": {name: getattr(self, name) for name in _DISCARD_KEYS},
            "flags": {name: getattr(self, name) for name in _FLAG_KEYS},
        }


def _require(ok: bool, name: str, rule: str, value) -> None:
    """Raise ExtractError naming the field when a range rule fails."""
    if not ok:
        raise ExtractError(f"config: '{name}' {rule}, got {value!r}")


def _check_keys(data, allowed: tuple[str, ...], where: str) -> None:
    """Raise ExtractError when ``data`` holds keys outside ``allowed``."""
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ExtractError(f"{where}: unknown keys {unknown}, allowed {list(allowed)}")


def _section(data: Mapping, name: str, allowed: tuple[str, ...]) -> Mapping:
    """Return the nested ``name`` mapping (empty when missing), checking its keys."""
    section = data.get(name, {})
    if not isinstance(section, Mapping):
        raise ExtractError(f"config: '{name}' must be an object, got {section!r}")
    _check_keys(section, allowed, f"config.{name}")
    return section


def _number(value, name: str) -> float:
    """Return ``value`` as float; booleans and non-numbers are rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExtractError(f"config: '{name}' must be a number, got {value!r}")
    return float(value)


def _integer(value, name: str) -> int:
    """Return ``value`` as int; booleans, floats and non-numbers are rejected."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExtractError(f"config: '{name}' must be an integer, got {value!r}")
    return value
