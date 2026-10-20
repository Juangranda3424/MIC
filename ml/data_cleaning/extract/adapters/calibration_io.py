"""Adapter: calibration sample CSV/HTML and the flags block of extract_config.json."""

from __future__ import annotations

import csv
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

from ..domain.config import ExtractConfig
from .csv_io import write_index


def has_judgments(path: Path) -> bool:
    """Return True when the sample CSV at ``path`` exists and any ``judgment`` is filled."""
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as fh:
        return any((row.get("judgment") or "").strip() for row in csv.DictReader(fh))


def write_sample(rows: list[dict], path: Path, columns: list[str]) -> None:
    """Write the sample CSV (parents created)."""
    write_index(rows, path, columns)


def write_sample_html(rows: list[dict], path: Path, frames_dir: Path) -> None:
    """Write a self-contained image grid labelled only with ``frame_id``.

    Metrics are left out on purpose so judging is not biased. Image sources
    are relative to the HTML file, so the page opens straight from disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for row in rows:
        src = _image_src(frames_dir / row["rel_path"], path.parent)
        label = html.escape(row["frame_id"])
        cards.append(f'<figure><a href="{src}" target="_blank"><img src="{src}" loading="lazy" '
                     f'alt="{label}"></a><figcaption>{label}</figcaption></figure>')
    page = (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>Calibration sample</title><style>"
        "body{font-family:sans-serif;margin:16px;background:#fafafa}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}"
        "figure{margin:0;background:#fff;border:1px solid #ddd;padding:6px}"
        "img{width:100%;height:auto;display:block}"
        "figcaption{font-family:monospace;font-size:13px;padding-top:4px;user-select:all}"
        "</style></head><body>\n"
        f"<h1>Calibration sample ({len(rows)} frames)</h1>\n"
        "<p>Write one judgment per frame_id in the <code>judgment</code> column of "
        "calibration_sample.csv: <code>good</code>, or <code>blurry</code>, <code>dark</code>, "
        "<code>saturated</code> joined with <code>;</code>. Click an image to open it full "
        "size.</p>\n<div class=\"grid\">\n" + "\n".join(cards) + "\n</div>\n</body></html>\n"
    )
    path.write_text(page, encoding="utf-8")


def save_flags(config_path: Path, flags: dict) -> ExtractConfig:
    """Replace only the ``flags`` block of the JSON config, keeping every other value.

    The merged content is validated with ExtractConfig before writing.

    Raises:
        OSError, json.JSONDecodeError: The config cannot be read.
        ExtractError: The merged config breaks a rule (nothing is written).
    """
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data["flags"] = dict(flags)
    config = ExtractConfig.from_dict(data)
    config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return config


def _image_src(image: Path, html_dir: Path) -> str:
    """Return a URL for ``image`` relative to ``html_dir`` (file:// URI across drives)."""
    try:
        rel = os.path.relpath(image.resolve(), html_dir.resolve())
    except ValueError:  # different drives on Windows
        return image.resolve().as_uri()
    return quote(Path(rel).as_posix())
