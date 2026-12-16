"""Dataset profiles: everything dataset-specific, kept out of the stage code.

A profile is a JSON file under ``ml/data_cleaning/profiles/`` (see the README
there). ``DatasetProfile.from_dict`` validates strictly: unknown keys, missing
keys, wrong types (a bool is never accepted as a number) and unsupported
values raise ``ValueError`` naming the offending field.

License and consent are deliberately not part of a profile: they are stated
only in the final dataset document (dataset card), not tracked per video.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .categories import UNIFIED_CATEGORIES, excluded_reason
from .onp_objects import ONP_OBJECTS

ONP_KEYS = frozenset(obj.key for obj in ONP_OBJECTS)
PROFILES_DIR = Path(__file__).resolve().parents[1] / "profiles"

SOURCES = ("public", "own")
RESOLUTION_STEPS = ("folder", "name_prefix")
LABEL_FORMATS = ("coco", "voc")
LABEL_LOCATIONS = ("beside_video", "beside_image")
# Each format is read from one place: COCO, one file per video; VOC, one xml per image.
LABEL_FORMAT_LOCATION = {"coco": "beside_video", "voc": "beside_image"}
# Where labels live for each input kind.
INPUT_LABEL_LOCATION = {"video": "beside_video", "frames": "beside_image"}
COORDINATE_SPACES = ("declared_image_size", "native")
REQUIRED_NAME_GROUPS = ("camera", "location", "subject")
OPTIONAL_NAME_GROUPS = ("take",)
INPUT_KINDS = ("video", "frames")
FRAME_NAME_GROUPS = ("segment", "frame")

_TOP_REQUIRED = (
    "name", "source", "video_extensions", "video_id_rule", "name_regex",
    "category_map", "category_resolution", "acceptance",
)
_TOP_OPTIONAL = (
    "description", "labels", "category_case_sensitive", "input_kind", "frames",
    "default_category", "excluded_labels", "onp_native_labels",
)


def _check_keys(data, where: str, required: tuple, optional: tuple = ()) -> None:
    """Fail unless ``data`` is a JSON object with all required and no unknown keys."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{where}: expected an object, got {type(data).__name__}")
    unknown = sorted(set(data) - set(required) - set(optional))
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{where}: missing key(s) {missing}")


def _string(value, field: str, allow_empty: bool = False) -> str:
    """Return ``value`` when it is a string (non-empty unless allowed)."""
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ValueError(f"{field}: expected a non-empty string, got {value!r}")
    return value


def _number(value, field: str, integer: bool) -> int | float:
    """Return ``value`` when it is a non-negative int (or number); bools are rejected."""
    kinds = (int,) if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or value < 0:
        kind = "integer" if integer else "number"
        raise ValueError(f"{field}: expected a non-negative {kind}, got {value!r}")
    return value


def _choice(value, field: str, choices: tuple) -> str:
    """Return ``value`` when it is one of ``choices``."""
    if value not in choices:
        raise ValueError(f"{field}: expected one of {list(choices)}, got {value!r}")
    return value


@dataclass(frozen=True)
class LabelsSpec:
    """Where existing labels live and how their boxes map onto extracted frames.

    ``beside_video`` (format ``coco``, video input): one ``file_name`` next to
    the video; the label image id of a frame is ``source_frame +
    frame_id_offset`` (``source_frame`` is 0-based). ``beside_image`` (format
    ``voc``, image-sequence input): one ``<image stem>.xml`` next to each image;
    there is no ``file_name`` and ``frame_id_offset`` must stay 0 (the xml is
    found by segment and frame number). ``coordinate_space``: ``declared_image_size``
    means box pixels refer to the image size declared in the label file and are
    scaled to the extracted frame size; ``native`` means they already are frame
    pixels and are used as they are.
    """

    format: str
    file_name: str | None
    location: str
    frame_id_offset: int = 0
    coordinate_space: str = "declared_image_size"

    @classmethod
    def from_dict(cls, data) -> "LabelsSpec":
        """Validate and build from the profile's ``labels`` object."""
        _check_keys(data, "labels", ("format", "location"),
                    ("file_name", "frame_id_offset", "coordinate_space"))
        location = _choice(data["location"], "labels.location", LABEL_LOCATIONS)
        label_format = _choice(data["format"], "labels.format", LABEL_FORMATS)
        if LABEL_FORMAT_LOCATION[label_format] != location:
            raise ValueError(f"labels.format: {label_format!r} is read "
                             f"{LABEL_FORMAT_LOCATION[label_format]!r}, not {location!r}")
        offset = _number(data.get("frame_id_offset", 0), "labels.frame_id_offset", integer=True)
        if location == "beside_video":
            if "file_name" not in data:
                raise ValueError("labels.file_name: required with location 'beside_video'")
            file_name = _string(data["file_name"], "labels.file_name")
        else:
            if "file_name" in data:
                raise ValueError("labels.file_name: not used with location 'beside_image' "
                                 "(the xml is named like each image)")
            if offset:
                raise ValueError("labels.frame_id_offset: must be 0 with location "
                                 "'beside_image' (the xml is found by frame number)")
            file_name = None
        return cls(
            format=label_format,
            file_name=file_name,
            location=location,
            frame_id_offset=offset,
            coordinate_space=_choice(data.get("coordinate_space", "declared_image_size"),
                                     "labels.coordinate_space", COORDINATE_SPACES),
        )

    def to_dict(self) -> dict:
        """Return the JSON form (no ``file_name`` for ``beside_image``)."""
        data = {"format": self.format, "file_name": self.file_name, "location": self.location,
                "frame_id_offset": self.frame_id_offset,
                "coordinate_space": self.coordinate_space}
        if self.file_name is None:
            del data["file_name"]
        return data


@dataclass(frozen=True)
class Acceptance:
    """Video-level acceptance minimums (resolution in pixels, frame rate in fps)."""

    min_width: int
    min_height: int
    min_fps: int | float

    @classmethod
    def from_dict(cls, data) -> "Acceptance":
        """Validate and build from the profile's ``acceptance`` object."""
        _check_keys(data, "acceptance", ("min_width", "min_height", "min_fps"))
        return cls(
            min_width=_number(data["min_width"], "acceptance.min_width", integer=True),
            min_height=_number(data["min_height"], "acceptance.min_height", integer=True),
            min_fps=_number(data["min_fps"], "acceptance.min_fps", integer=False),
        )

    def to_dict(self) -> dict:
        """Return the JSON form."""
        return {"min_width": self.min_width, "min_height": self.min_height, "min_fps": self.min_fps}


def _extensions(value, field: str = "video_extensions") -> tuple[str, ...]:
    """Validate a list of extensions: non-empty, lowercase ``.ext`` strings."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field}: expected a non-empty list, got {value!r}")
    for ext in value:
        if not isinstance(ext, str) or not re.fullmatch(r"\.[a-z0-9]+", ext):
            raise ValueError(f"{field}: {ext!r} must be lowercase and start with '.'")
    return tuple(value)


def _frame_regex(value) -> str:
    """Validate ``frames.file_regex``: compiles, has exactly the groups segment and frame."""
    field = "frames.file_regex"
    pattern = _string(value, field)
    try:
        groups = set(re.compile(pattern).groupindex)
    except re.error as exc:
        raise ValueError(f"{field}: invalid regex ({exc})") from exc
    missing = [g for g in FRAME_NAME_GROUPS if g not in groups]
    if missing:
        raise ValueError(f"{field}: missing named group(s) {missing}")
    extra = sorted(groups - set(FRAME_NAME_GROUPS))
    if extra:
        raise ValueError(f"{field}: unsupported named group(s) {extra}")
    return pattern


@dataclass(frozen=True)
class FramesSpec:
    """How an image-sequence dataset (``input_kind: frames``) is read.

    ``file_regex`` is matched against the whole file stem; its ``segment``
    group is the video id and its ``frame`` group (digits) the frame number
    ``N``. Only files with one of ``image_extensions`` (matched ignoring case)
    are read. ``fps`` is the declared frame rate of the sequence (> 0): it
    becomes the manifest fps and ``t_s = N / fps``.
    """

    file_regex: str
    image_extensions: tuple[str, ...]
    fps: int | float

    @classmethod
    def from_dict(cls, data) -> "FramesSpec":
        """Validate and build from the profile's ``frames`` object."""
        _check_keys(data, "frames", ("file_regex", "image_extensions", "fps"))
        fps = data["fps"]
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
            raise ValueError(f"frames.fps: expected a number > 0, got {fps!r}")
        return cls(
            file_regex=_frame_regex(data["file_regex"]),
            image_extensions=_extensions(data["image_extensions"], "frames.image_extensions"),
            fps=fps,
        )

    def to_dict(self) -> dict:
        """Return the JSON form."""
        return {"file_regex": self.file_regex, "image_extensions": list(self.image_extensions),
                "fps": self.fps}


def _input(data) -> tuple[str, FramesSpec | None]:
    """Validate ``input_kind`` (default ``video``) and the ``frames`` object it requires."""
    kind = _choice(data.get("input_kind", "video"), "input_kind", INPUT_KINDS)
    if kind == "video":
        if "frames" in data:
            raise ValueError("frames: only allowed with input_kind 'frames'")
        return kind, None
    if data.get("frames") is None:
        raise ValueError("frames: required with input_kind 'frames'")
    return kind, FramesSpec.from_dict(data["frames"])


def _name_regex(value) -> str:
    """Validate ``name_regex``: compiles, has camera/location/subject, optional take only."""
    pattern = _string(value, "name_regex")
    try:
        groups = set(re.compile(pattern).groupindex)
    except re.error as exc:
        raise ValueError(f"name_regex: invalid regex ({exc})") from exc
    missing = [g for g in REQUIRED_NAME_GROUPS if g not in groups]
    if missing:
        raise ValueError(f"name_regex: missing named group(s) {missing}")
    extra = sorted(groups - set(REQUIRED_NAME_GROUPS) - set(OPTIONAL_NAME_GROUPS))
    if extra:
        raise ValueError(f"name_regex: unsupported named group(s) {extra}")
    return pattern


def _category_map(value, case_sensitive: bool) -> dict[str, str]:
    """Validate ``category_map``: source label → unified category, unique keys."""
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"category_map: expected a non-empty object, got {value!r}")
    folded: dict[str, str] = {}
    for raw, unified in value.items():
        _string(raw, "category_map key")
        if unified not in UNIFIED_CATEGORIES:
            raise ValueError(
                f"category_map[{raw!r}]: {unified!r} is not a unified category "
                f"{sorted(UNIFIED_CATEGORIES)}"
            )
        key = raw if case_sensitive else raw.casefold()
        if key in folded and folded[key] != unified:
            raise ValueError(f"category_map: {raw!r} collides with another key when case-insensitive")
        folded[key] = unified
    return dict(value)


def _excluded_labels(value, category_map: dict[str, str], case_sensitive: bool) -> dict[str, str]:
    """Validate ``excluded_labels``: source label → reason, disjoint from ``category_map``."""
    if not isinstance(value, Mapping):
        raise ValueError(f"excluded_labels: expected an object, got {value!r}")
    fold = str if case_sensitive else str.casefold
    mapped = {fold(raw) for raw in category_map}
    reasons: dict[str, str] = {}
    for raw, reason in value.items():
        _string(raw, "excluded_labels key")
        _string(reason, f"excluded_labels[{raw!r}]")
        if fold(raw) in mapped:
            raise ValueError(f"excluded_labels[{raw!r}]: the label is also in category_map "
                             "(a label is either mapped or excluded)")
        if reasons.setdefault(fold(raw), reason) != reason:
            raise ValueError(f"excluded_labels: {raw!r} collides with another key when "
                             "case-insensitive")
    return dict(value)


def _onp_native_labels(value, category_map: dict[str, str], excluded: dict[str, str],
                       case_sensitive: bool, has_labels: bool) -> dict[str, str]:
    """Validate ``onp_native_labels``: raw label → ONP object key, disjoint from the other maps."""
    if not isinstance(value, Mapping):
        raise ValueError(f"onp_native_labels: expected an object, got {value!r}")
    if value and not has_labels:
        raise ValueError("onp_native_labels: needs a labels block (the labels hold these boxes)")
    fold = str if case_sensitive else str.casefold
    mapped = {fold(raw) for raw in category_map}
    dropped = {fold(raw) for raw in excluded}
    objects: dict[str, str] = {}
    for raw, key in value.items():
        _string(raw, "onp_native_labels key")
        _string(key, f"onp_native_labels[{raw!r}]")
        if key not in ONP_KEYS:
            raise ValueError(f"onp_native_labels[{raw!r}]: {key!r} is not an object of the "
                             f"closed list {sorted(ONP_KEYS)}")
        if fold(raw) in mapped:
            raise ValueError(f"onp_native_labels[{raw!r}]: the label is also in category_map")
        if fold(raw) in dropped:
            raise ValueError(f"onp_native_labels[{raw!r}]: the label is also in excluded_labels")
        if objects.setdefault(fold(raw), key) != key:
            raise ValueError(f"onp_native_labels: {raw!r} collides with another key when "
                             "case-insensitive")
    return dict(value)


def _default_category(value) -> str | None:
    """Validate ``default_category``: null (default) or one unified category."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in UNIFIED_CATEGORIES:
        raise ValueError(
            f"default_category: expected null or a unified category "
            f"{sorted(UNIFIED_CATEGORIES)}, got {value!r}"
        )
    return value


def _resolution(value) -> tuple[str, ...]:
    """Validate ``category_resolution``: non-empty, ordered, no repeats."""
    if not isinstance(value, list) or not value or len(set(value)) != len(value):
        raise ValueError(f"category_resolution: expected a non-empty list without repeats, got {value!r}")
    for step in value:
        _choice(step, "category_resolution", RESOLUTION_STEPS)
    return tuple(value)


@dataclass(frozen=True)
class DatasetProfile:
    """Validated dataset profile (see ``profiles/README.md`` for each field)."""

    name: str
    description: str
    source: str
    video_extensions: tuple[str, ...]
    generic_file_stem: str
    name_regex: str
    category_map: dict[str, str]
    category_resolution: tuple[str, ...]
    category_case_sensitive: bool
    labels: LabelsSpec | None
    acceptance: Acceptance
    input_kind: str = "video"
    frames: FramesSpec | None = None
    default_category: str | None = None
    excluded_labels: dict[str, str] = field(default_factory=dict)
    onp_native_labels: dict[str, str] = field(default_factory=dict)

    def onp_native_object(self, label: str | None) -> str | None:
        """ONP object key of a native box class that is pre-annotated, else None."""
        label = label or ""
        if self.category_case_sensitive:
            return self.onp_native_labels.get(label)
        folded = label.casefold()
        return next((v for k, v in self.onp_native_labels.items() if k.casefold() == folded),
                    None)

    def exclusion_reason(self, label: str | None) -> str:
        """Why data with this raw label is excluded; ``""`` when it is not."""
        return excluded_reason(label, self.excluded_labels, self.category_case_sensitive)

    @classmethod
    def from_dict(cls, data) -> "DatasetProfile":
        """Validate a parsed profile JSON object.

        Raises:
            ValueError: unknown or missing keys, wrong types or unsupported values.
        """
        _check_keys(data, "top level", _TOP_REQUIRED, _TOP_OPTIONAL)
        _check_keys(data["video_id_rule"], "video_id_rule", ("generic_file_stem",))
        case_sensitive = data.get("category_case_sensitive", True)
        if not isinstance(case_sensitive, bool):
            raise ValueError(f"category_case_sensitive: expected true/false, got {case_sensitive!r}")
        labels = data.get("labels")
        input_kind, frames = _input(data)
        labels = None if labels is None else LabelsSpec.from_dict(labels)
        if labels is not None and labels.location != INPUT_LABEL_LOCATION[input_kind]:
            raise ValueError(f"labels.location: {labels.location!r} does not fit input_kind "
                             f"{input_kind!r} (use {INPUT_LABEL_LOCATION[input_kind]!r})")
        category_map = _category_map(data["category_map"], case_sensitive)
        excluded = _excluded_labels(data.get("excluded_labels", {}), category_map,
                                    case_sensitive)
        return cls(
            name=_string(data["name"], "name"),
            description=_string(data.get("description", ""), "description", allow_empty=True),
            source=_choice(data["source"], "source", SOURCES),
            video_extensions=_extensions(data["video_extensions"]),
            generic_file_stem=_string(data["video_id_rule"]["generic_file_stem"],
                                      "video_id_rule.generic_file_stem"),
            name_regex=_name_regex(data["name_regex"]),
            category_map=category_map,
            category_resolution=_resolution(data["category_resolution"]),
            category_case_sensitive=case_sensitive,
            labels=labels,
            acceptance=Acceptance.from_dict(data["acceptance"]),
            input_kind=input_kind,
            frames=frames,
            default_category=_default_category(data.get("default_category")),
            excluded_labels=excluded,
            onp_native_labels=_onp_native_labels(data.get("onp_native_labels", {}), category_map,
                                                 excluded, case_sensitive, labels is not None),
        )

    def to_dict(self) -> dict:
        """Return the JSON form (``from_dict(p.to_dict()) == p``).

        ``input_kind`` and ``frames`` appear only for image-sequence profiles,
        so the JSON form of a video profile is the same as before they existed;
        ``default_category``, ``excluded_labels`` and ``onp_native_labels`` likewise appear only
        when set.
        """
        data = {
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "video_extensions": list(self.video_extensions),
            "video_id_rule": {"generic_file_stem": self.generic_file_stem},
            "name_regex": self.name_regex,
            "category_map": dict(self.category_map),
            "category_resolution": list(self.category_resolution),
            "category_case_sensitive": self.category_case_sensitive,
            "labels": None if self.labels is None else self.labels.to_dict(),
            "acceptance": self.acceptance.to_dict(),
        }
        if self.input_kind != "video":
            data["input_kind"] = self.input_kind
            data["frames"] = self.frames.to_dict()
        if self.default_category is not None:
            data["default_category"] = self.default_category
        if self.excluded_labels:
            data["excluded_labels"] = dict(self.excluded_labels)
        if self.onp_native_labels:
            data["onp_native_labels"] = dict(self.onp_native_labels)
        return data


def _profile_path(name_or_path: str | Path) -> Path:
    """Map a bare profile name to ``PROFILES_DIR/<name>.json``; keep paths as given."""
    text = str(name_or_path)
    if isinstance(name_or_path, Path) or text.endswith(".json") or "/" in text or "\\" in text:
        return Path(name_or_path)
    path = PROFILES_DIR / f"{text}.json"
    if not path.is_file():
        available = sorted(p.stem for p in PROFILES_DIR.glob("*.json"))
        raise ValueError(f"unknown profile {text!r}; available: {available}")
    return path


def load_profile(name_or_path: str | Path) -> DatasetProfile:
    """Load and validate a profile by bare name (``"uclm"``) or path to a ``.json`` file.

    Raises:
        ValueError: unknown name, unreadable file, invalid JSON or invalid profile.
    """
    path = _profile_path(name_or_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read profile {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"profile {path} is not valid JSON: {exc}") from exc
    try:
        return DatasetProfile.from_dict(data)
    except ValueError as exc:
        raise ValueError(f"invalid profile {path}: {exc}") from exc
