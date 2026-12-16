"""Pipeline config, stage order, derived paths and argv per stage (pure rules, no stage I/O).

A pipeline file (``ml/data_cleaning/pipelines/<name>.json``) names one dataset
run: its profile, raw videos, data root, labels version, dataset name and card
config. Every stage path is derived from ``data_root`` with the same layout the
stages use by default, so ``data_root = ml/datasets`` reproduces today's tree.

The optional key ``onp_review`` names the ``s05r_review import`` version folder
of the human-reviewed ONP labels: with it ``s05a_preannotate`` and
``s05r_review`` are skipped and ``s05_import_labels`` gets ``--reviewed-onp``;
without it the run pauses for the review before ``s05_import_labels``.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from ..common.profile import load_profile

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_DIR.parents[1]
PIPELINES_DIR = PACKAGE_DIR / "pipelines"
CARD_CONFIG_DIR = PACKAGE_DIR / "s10_export/config"
DEFAULT_DATA_ROOT = "ml/datasets"
PLACEHOLDER = "EDIT_ME"

# Built stages, in run order.
STAGES = (
    "s00_register",
    "s00_split",
    "s01_extract",
    "s02_redundancy",
    "s05a_preannotate",
    "s05r_review",
    "s05_import_labels",
    "s07_quality",
    "s08_materialize",
    "s10_export",
)

# Stages of the curation flow that are not built, with the reason (listed in the plan).
NOT_BUILT = (
    ("s03_anonymize", "no offline face detector yet; exports contain faces"),
    ("s04_guide", "annotation guide is a manual team document"),
    ("s05b_pseudo_labels", "needs a trained model and a tracker"),
    ("s06_label_audit", "out-of-fold label audit needs a trained model"),
    ("s09_augment", "done by Ultralytics at train time"),
    ("s11_error_mining", "needs a trained model"),
)

# Position of each not-built stage in the flow: it is listed after this built stage.
NOT_BUILT_AFTER = {
    "s03_anonymize": "s02_redundancy",
    "s04_guide": "s02_redundancy",
    "s05b_pseudo_labels": "s05_import_labels",
    "s06_label_audit": "s05_import_labels",
    "s09_augment": "s08_materialize",
    "s11_error_mining": "s10_export",
}

# Stages whose CLI accepts --overwrite (the others replace their outputs on every run).
OVERWRITE_STAGES = frozenset({"s01_extract", "s05a_preannotate", "s05r_review",
                              "s05_import_labels", "s08_materialize"})

# ONP proposal stages: skipped when the pipeline gives ``onp_review``.
ONP_STAGES = ("s05a_preannotate", "s05r_review")
# First stage that needs the reviewed ONP labels; the run pauses before it without them.
REVIEW_CONSUMER = "s05_import_labels"

_REQUIRED = ("name", "profile", "raw_input", "labels_version", "dataset_name", "card_config")
_OPTIONAL = ("description", "data_root", "extra_args", "onp_review")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def _resolve(text: str) -> Path:
    """Absolute paths stay; relative ones are taken from the repository root."""
    path = Path(text).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _is_path(text: str) -> bool:
    return text.endswith(".json") or "/" in text or "\\" in text


def _text(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key!r} must be a non-empty string")
    return value


def _safe_name(data: dict, key: str) -> str:
    value = _text(data, key)
    if not _SAFE_NAME.match(value) or value in (".", ".."):
        raise ValueError(f"{key!r} must use letters, digits, '.', '_' or '-' only: {value!r}")
    return value


def _card_path(text: str) -> Path:
    if _is_path(text):
        return _resolve(text)
    path = CARD_CONFIG_DIR / f"{text}_card.json"
    if not path.is_file():
        available = sorted(p.stem.removesuffix("_card") for p in CARD_CONFIG_DIR.glob("*_card.json"))
        raise ValueError(f"unknown card config {text!r}; available: {available}")
    return path


def _extra_args(value) -> dict[str, tuple[str, ...]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("'extra_args' must be an object of stage -> list of strings")
    result = {}
    for stage, args in value.items():
        if stage not in STAGES:
            raise ValueError(f"extra_args: unknown or not built stage {stage!r}")
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError(f"extra_args[{stage!r}] must be a list of strings")
        result[stage] = tuple(args)
    return result


@dataclass(frozen=True)
class PipelineConfig:
    """One validated pipeline file; paths are absolute."""

    name: str
    profile: str
    raw_input: Path
    data_root: Path
    labels_version: str
    dataset_name: str
    card_config: Path
    extra_args: dict[str, tuple[str, ...]] = field(default_factory=dict)
    description: str = ""
    source: Path | None = None
    onp_review: Path | None = None

    @classmethod
    def from_dict(cls, data, source: Path | None = None) -> PipelineConfig:
        """Validate strictly; raises ValueError naming the problem (and the file when known)."""
        where = f" in {source}" if source else ""
        if not isinstance(data, dict):
            raise ValueError(f"pipeline{where} must be a JSON object")
        unknown = sorted(set(data) - set(_REQUIRED) - set(_OPTIONAL))
        if unknown:
            raise ValueError(f"unknown key(s){where}: {unknown}")
        missing = [key for key in _REQUIRED if key not in data]
        if missing:
            raise ValueError(f"missing key(s){where}: {missing}")
        raw_input = _text(data, "raw_input")
        if PLACEHOLDER in raw_input:
            raise ValueError(f"raw_input is a placeholder ({raw_input!r}){where}: "
                             "edit it to the folder that holds the raw videos")
        profile = _text(data, "profile")
        load_profile(_resolve(profile) if _is_path(profile) else profile)
        description = data.get("description", "")
        if not isinstance(description, str):
            raise ValueError("'description' must be a string")
        data_root = data.get("data_root", DEFAULT_DATA_ROOT)
        if not isinstance(data_root, str) or not data_root.strip():
            raise ValueError("'data_root' must be a non-empty string")
        onp_review = _text(data, "onp_review") if "onp_review" in data else None
        return cls(
            name=_safe_name(data, "name"),
            profile=str(_resolve(profile)) if _is_path(profile) else profile,
            raw_input=_resolve(raw_input),
            data_root=_resolve(data_root),
            labels_version=_safe_name(data, "labels_version"),
            dataset_name=_safe_name(data, "dataset_name"),
            card_config=_card_path(_text(data, "card_config")),
            extra_args=_extra_args(data.get("extra_args")),
            description=description,
            source=source,
            onp_review=_resolve(onp_review) if onp_review else None,
        )


def pipeline_path(name_or_path: str) -> Path:
    """Map a bare name to ``pipelines/<name>.json``; keep paths as given."""
    if _is_path(name_or_path):
        return Path(name_or_path).expanduser()
    path = PIPELINES_DIR / f"{name_or_path}.json"
    if not path.is_file():
        available = sorted(p.stem for p in PIPELINES_DIR.glob("*.json"))
        raise ValueError(f"unknown pipeline {name_or_path!r}; available: {available}")
    return path


def load_pipeline(name_or_path: str, raw_input: str | None = None) -> PipelineConfig:
    """Load and validate a pipeline by bare name (``"uclm"``) or path to a .json file.

    ``raw_input``, when given, replaces the file's value before validation.
    """
    path = pipeline_path(name_or_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read pipeline {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"pipeline {path} is not valid JSON: {exc}") from exc
    if raw_input is not None and isinstance(data, dict):
        data["raw_input"] = raw_input
    return PipelineConfig.from_dict(data, source=path.resolve())


@dataclass(frozen=True)
class PipelinePaths:
    """Every stage input/output, derived from the data root (stage default layout)."""

    manifest: Path
    assignment: Path
    frames_dir: Path
    index: Path
    redundancy: Path
    event_windows: Path
    labels_root: Path
    labels_dir: Path
    reports_dir: Path
    processed: Path
    runs_dir: Path
    preannotations_root: Path
    proposals_dir: Path
    review_cvat_root: Path
    review_cvat_dir: Path
    review_onp_root: Path
    review_onp_dir: Path


def derive_paths(data_root: Path, labels_version: str, dataset_name: str) -> PipelinePaths:
    """Same layout as the stage defaults under ``ml/datasets``."""
    interim = data_root / "interim"
    return PipelinePaths(
        manifest=interim / "manifest.csv",
        assignment=interim / "split_assignment.csv",
        frames_dir=interim / "frames",
        index=interim / "frames_index.csv",
        redundancy=interim / "redundancy_index.csv",
        event_windows=interim / "event_windows.csv",
        labels_root=data_root / "labels",
        labels_dir=data_root / "labels" / labels_version,
        reports_dir=data_root / "reports" / labels_version,
        processed=data_root / "processed" / dataset_name,
        runs_dir=data_root / "runs",
        preannotations_root=data_root / "preannotations",
        proposals_dir=data_root / "preannotations" / labels_version,
        review_cvat_root=data_root / "review" / "cvat",
        review_cvat_dir=data_root / "review" / "cvat" / labels_version,
        review_onp_root=data_root / "review" / "onp",
        review_onp_dir=data_root / "review" / "onp" / labels_version,
    )


def paths_for(config: PipelineConfig) -> PipelinePaths:
    return derive_paths(config.data_root, config.labels_version, config.dataset_name)


def select_stages(start: str | None = None, end: str | None = None) -> list[str]:
    """Built stages from ``start`` to ``end`` inclusive; ValueError on a bad name or order."""
    not_built = {name for name, _ in NOT_BUILT}
    for name in (start, end):
        if name is None:
            continue
        if name in not_built:
            raise ValueError(f"stage {name!r} is not built; choose one of {list(STAGES)}")
        if name not in STAGES:
            raise ValueError(f"unknown stage {name!r}; choose one of {list(STAGES)}")
    first = STAGES.index(start) if start else 0
    last = STAGES.index(end) if end else len(STAGES) - 1
    if first > last:
        raise ValueError(f"--from {start} comes after --to {end}")
    return list(STAGES[first:last + 1])


def build_argv(stage: str, config: PipelineConfig, paths: PipelinePaths,
               overwrite: bool = False) -> list[str]:
    """Arguments for ``stage``'s ``main(argv)``: derived paths, --overwrite, then extra_args."""
    raw, p = str(config.raw_input), paths
    base = {
        "s00_register": ["--input", raw, "--output", p.manifest, "--profile", config.profile],
        "s00_split": ["--manifest", p.manifest, "--output", p.assignment],
        "s01_extract": ["--input", raw, "--manifest", p.manifest, "--assignment", p.assignment,
                        "--frames-dir", p.frames_dir, "--index", p.index,
                        "--profile", config.profile],
        "s02_redundancy": ["--index", p.index, "--frames-dir", p.frames_dir,
                           "--output", p.redundancy],
        "s05a_preannotate": ["--index", p.index, "--frames-dir", p.frames_dir,
                             "--output-dir", p.preannotations_root,
                             "--version", config.labels_version],
        "s05r_review": ["export", "--proposals", p.proposals_dir, "--frames-dir", p.frames_dir,
                        "--output-dir", p.review_cvat_root, "--version", config.labels_version],
        "s05_import_labels": ["--input", raw, "--profile", config.profile,
                              "--manifest", p.manifest, "--index", p.index,
                              "--output-dir", p.labels_root, "--version", config.labels_version],
        "s07_quality": ["--manifest", p.manifest, "--assignment", p.assignment,
                        "--index", p.index, "--frames-dir", p.frames_dir,
                        "--labels-dir", p.labels_dir, "--redundancy", p.redundancy,
                        "--output-dir", p.reports_dir],
        "s08_materialize": ["--index", p.index, "--frames-dir", p.frames_dir,
                            "--labels-dir", p.labels_dir, "--redundancy", p.redundancy,
                            "--manifest", p.manifest, "--assignment", p.assignment,
                            "--output", p.processed],
        "s10_export": ["--dataset", p.processed, "--card-config", config.card_config,
                       "--quality-dir", p.reports_dir, "--labels-dir", p.labels_dir,
                       "--manifest", p.manifest],
    }[stage]
    # s02 reads <interim>/event_windows.csv only when it exists (same rule as its default).
    if stage == "s02_redundancy" and p.event_windows.is_file():
        base += ["--event-windows", p.event_windows]
    # s05a keeps only selected frames when the redundancy index exists.
    if stage == "s05a_preannotate" and p.redundancy.is_file():
        base[4:4] = ["--redundancy", p.redundancy]
    # Native ONP boxes of the dataset labels are preloaded as proposals (profile key).
    if stage == "s05a_preannotate" and _has_native_onp(config.profile):
        base += ["--profile", config.profile, "--input", raw, "--manifest", p.manifest]
    if stage == "s05_import_labels" and config.onp_review is not None:
        base += ["--reviewed-onp", config.onp_review]
    if overwrite and stage in OVERWRITE_STAGES:
        base.append("--overwrite")
    return [str(arg) for arg in base] + list(config.extra_args.get(stage, ()))


def _has_native_onp(profile: str) -> bool:
    """True when the profile loads and has ``onp_native_labels`` (a bad profile fails at s00)."""
    try:
        return bool(load_profile(profile).onp_native_labels)
    except ValueError:
        return False


def option_value(argv: list[str] | tuple[str, ...], option: str) -> str | None:
    """Last value given for ``option`` (``--opt value`` or ``--opt=value``), None when absent."""
    value = None
    for i, arg in enumerate(argv):
        if arg == option and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith(option + "="):
            value = arg.split("=", 1)[1]
    return value


def command_line(stage: str, argv: list[str]) -> str:
    """Equivalent shell command for one stage call."""
    return shlex.join(["python", "-m", f"ml.data_cleaning.{stage}", *argv])
