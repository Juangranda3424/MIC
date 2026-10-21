"""Adapter: JSON inputs (quality config, extract flags, labels meta) and atomic outputs."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ..domain.config import QualityConfig
from ..domain.errors import QualityError

FLAG_KEYS = ("min_sharpness", "min_luma", "max_saturated_pct")


def load_config(path: Path) -> QualityConfig:
    """Load and validate the quality config.

    Raises:
        OSError: The file cannot be read.
        json.JSONDecodeError: Not valid JSON.
        QualityError: The content breaks a config rule.
    """
    return QualityConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def load_extract_flags(path: Path) -> dict | None:
    """Return the ``flags`` block of the extract config, or None when the file is absent.

    Raises:
        json.JSONDecodeError: Not valid JSON.
        QualityError: The file has no ``flags`` object.
    """
    if not path.is_file():
        return None
    flags = json.loads(path.read_text(encoding="utf-8")).get("flags")
    if not isinstance(flags, dict):
        raise QualityError(f"{path}: extract config has no 'flags' object")
    return {key: flags.get(key) for key in FLAG_KEYS}


def load_meta(path: Path) -> dict | None:
    """Return the labels ``meta.json`` mapping, or None when absent.

    Raises:
        json.JSONDecodeError: Not valid JSON.
        QualityError: Not a JSON object.
    """
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise QualityError(f"{path}: meta must be a JSON object")
    return meta


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` atomically (temp file in the same dir, then ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_outputs(output_dir: Path, metrics: dict, html: str) -> tuple[Path, Path]:
    """Write ``metrics.json`` and ``quality_report.html``; return their paths."""
    metrics_path = output_dir / "metrics.json"
    report_path = output_dir / "quality_report.html"
    write_text_atomic(metrics_path, json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    write_text_atomic(report_path, html)
    return metrics_path, report_path
