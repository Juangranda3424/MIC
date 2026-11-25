"""Guarda en disco los fotogramas que dispararon cada alerta.

Cada alerta tiene su carpeta ``<ALERT_FRAMES_DIR>/<id>/`` con ``1.jpg``,
``2.jpg``, ... en el orden en que se analizaron.

Variables de entorno (opcionales):
    ALERT_FRAMES_DIR  carpeta base (media/alerts dentro del backend)
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "media" / "alerts"


def frames_dir(base: Path | None = None) -> Path:
    """Carpeta base de los fotogramas (``base`` gana sobre el entorno)."""
    if base is not None:
        return Path(base)
    return Path(os.environ.get("ALERT_FRAMES_DIR") or DEFAULT_DIR)


def save_frames(alert_id: int, frames, base: Path | None = None) -> None:
    """Escribe los JPEG de una alerta numerados desde 1."""
    folder = frames_dir(base) / str(int(alert_id))
    folder.mkdir(parents=True, exist_ok=True)
    for index, jpeg in enumerate(frames, start=1):
        (folder / f"{index}.jpg").write_bytes(jpeg)


def count_frames(alert_id: int, base: Path | None = None) -> int:
    """Cantidad de fotogramas guardados de una alerta (0 si no tiene)."""
    folder = frames_dir(base) / str(int(alert_id))
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.glob("*.jpg") if path.stem.isdigit())


def list_alert_ids(base: Path | None = None) -> list[int]:
    """Ids de las alertas que tienen carpeta de fotogramas, de menor a mayor."""
    folder = frames_dir(base)
    if not folder.is_dir():
        return []
    return sorted(int(path.name) for path in folder.iterdir() if path.is_dir() and _is_alert_folder(path.name))


def _is_alert_folder(name: str) -> bool:
    """Solo nombres que save_frames pudo crear ("12"; no "0012", "²" ni dígitos no ASCII)."""
    return name.isascii() and name.isdigit() and str(int(name)) == name


def delete_frames(alert_id: int, base: Path | None = None) -> None:
    """Borra la carpeta de fotogramas de una alerta (no falla si no existe)."""
    folder = frames_dir(base) / str(int(alert_id))
    if folder.is_dir():
        shutil.rmtree(folder)


def read_frame(alert_id: int, index: int, base: Path | None = None) -> bytes | None:
    """Bytes del fotograma ``index`` (desde 1) o None si no existe."""
    path = frames_dir(base) / str(int(alert_id)) / f"{int(index)}.jpg"
    return path.read_bytes() if path.is_file() else None
