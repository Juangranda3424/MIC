"""File adapters: labels ``meta.json`` input and atomic CSV / JSON outputs."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ...common.csv_io import write_rows_atomic
from ..domain.errors import InventoryError
from ..domain.inventory import GAP_COLUMNS, INVENTORY_COLUMNS
from ..domain.take_check import TAKE_CHECK_COLUMNS


def load_meta(path: Path) -> dict:
    """Return the labels ``meta.json`` mapping, or ``{}`` when the file is absent.

    Raises:
        InventoryError: Not valid JSON or not a JSON object.
    """
    if not path.is_file():
        return {}
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InventoryError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(meta, dict):
        raise InventoryError(f"{path}: meta must be a JSON object")
    return meta


def write_outputs(output_dir: Path, rows: list[dict], gaps: list[dict],
                  meta: dict) -> tuple[Path, Path, Path]:
    """Write ``inventory.csv``, ``gaps.csv`` and ``meta.json`` atomically; return their paths."""
    inventory_path = output_dir / "inventory.csv"
    gaps_path = output_dir / "gaps.csv"
    meta_path = output_dir / "meta.json"
    write_rows_atomic(rows, inventory_path, INVENTORY_COLUMNS)
    write_rows_atomic(gaps, gaps_path, GAP_COLUMNS)
    _write_json_atomic(meta, meta_path)
    return inventory_path, gaps_path, meta_path


def write_take_check(output_dir: Path, rows: list[dict]) -> Path:
    """Write ``take_check.csv`` atomically; return its path."""
    path = output_dir / "take_check.csv"
    write_rows_atomic(rows, path, TAKE_CHECK_COLUMNS)
    return path


def _write_json_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
