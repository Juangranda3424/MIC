"""Stage 0: register a folder of videos into a manifest.csv.

Walks the input root for video files, hashes them (streaming sha256), probes
them with ffprobe and writes one CSV row per video. Metadata encoded in the
file name (camera, location, subject) is parsed with a configurable regex.
An optional COCO-style ``label.json`` next to the video provides the license.
Datasets without ``label.json`` work too: everything then comes from ffprobe
and the license stays blank. Human-filled columns (consent, session_date,
lighting, event_windows) are written blank.

The input root is strictly read-only; the output must live outside of it.

Usage:
    python -m ml.data_cleaning.s00_register \
        --input /path/to/videos \
        --output ml/datasets/interim/manifest.csv \
        --source public
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/interim/manifest.csv"
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
DEFAULT_NAME_REGEX = (
    r"^(?P<prefix>[A-Za-z0-9]+)_(?P<camera>C\d+)_(?P<location>P\d+)"
    r"_(?P<subject>V\d+)_(?P<take>.+)$"
)
COLUMNS = [
    "video_id", "category", "rel_path", "sha256", "fps", "width", "height",
    "duration_s", "codec", "prefix", "camera_id", "location_id", "subject_id",
    "take", "source", "license", "consent", "session_date", "lighting",
    "event_windows", "has_label_json", "duplicate_of",
]
HASH_CHUNK = 1024 * 1024
FFPROBE_TIMEOUT = 30

ProbeFn = Callable[..., "dict | None"]


def parse_name(video_id: str, pattern: str) -> dict | None:
    """Return prefix/camera_id/location_id/subject_id/take, or None if no match."""
    match = re.match(pattern, video_id)
    if not match:
        return None
    groups = match.groupdict()
    return {
        "prefix": groups.get("prefix") or "",
        "camera_id": groups.get("camera") or "",
        "location_id": groups.get("location") or "",
        "subject_id": groups.get("subject") or "",
        "take": groups.get("take") or "",
    }


def parse_fps(value: str | None) -> float | None:
    """Parse an ffprobe rate such as '30000/1001' or '25'; None if unusable."""
    if not value:
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            if float(den) == 0:
                return None
            return float(num) / float(den)
        return float(value)
    except ValueError:
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path, timeout: int = FFPROBE_TIMEOUT) -> dict | None:
    """Run ffprobe and return fps/width/height/duration_s/codec, or None on failure."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
        "-show_format", "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout)
        stream = (data.get("streams") or [None])[0]
        if not stream:
            return None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None
    duration = stream.get("duration") or (data.get("format") or {}).get("duration")
    try:
        duration_s = float(duration) if duration is not None else None
    except ValueError:
        duration_s = None
    return {
        "fps": parse_fps(stream.get("r_frame_rate")),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "duration_s": duration_s,
        "codec": stream.get("codec_name"),
    }


def read_license(label_path: Path) -> str:
    """Return licenses[0].name from a COCO label.json, or '' if unavailable."""
    try:
        data = json.loads(label_path.read_text(encoding="utf-8"))
        return str((data.get("licenses") or [{}])[0].get("name") or "")
    except (OSError, ValueError, AttributeError, IndexError):
        return ""


def fmt(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def find_videos(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def video_id_for(path: Path) -> str:
    """Folder name for '<id>/video.ext' layouts, otherwise the file stem."""
    return path.parent.name if path.stem.lower() == "video" else path.stem


def build_manifest(
    root: Path, source: str, name_regex: str, probe: ProbeFn = probe_video
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    stats = {"probe_failures": 0, "unparsed": 0, "duplicates": 0, "missing_license": 0,
             "no_license_no_consent": 0}
    for path in find_videos(root):
        rel = path.relative_to(root)
        video_id = video_id_for(path)
        parts = parse_name(video_id, name_regex)
        if parts is None:
            print(f"WARNING: name does not match regex: {video_id}", file=sys.stderr)
            stats["unparsed"] += 1
            parts = {k: "" for k in ("prefix", "camera_id", "location_id", "subject_id", "take")}
        probed = probe(path)
        if probed is None:
            stats["probe_failures"] += 1
            probed = {}
        label = path.parent / "label.json"
        has_label = label.is_file()
        license_name = read_license(label) if has_label else ""
        row = {
            "video_id": video_id,
            "category": rel.parts[0] if len(rel.parts) > 1 and rel.parts[0] != video_id else "",
            "rel_path": rel.as_posix(),
            "sha256": sha256_file(path),
            "fps": fmt(probed.get("fps")),
            "width": fmt(probed.get("width")),
            "height": fmt(probed.get("height")),
            "duration_s": fmt(probed.get("duration_s")),
            "codec": fmt(probed.get("codec")),
            **parts,
            "source": source,
            "license": license_name,
            "consent": "",
            "session_date": "",
            "lighting": "",
            "event_windows": "",
            "has_label_json": "true" if has_label else "false",
            "duplicate_of": "",
        }
        rows.append(row)
    rows.sort(key=lambda r: (r["video_id"], r["rel_path"]))
    seen: dict[str, str] = {}
    for row in rows:
        if row["sha256"] in seen:
            row["duplicate_of"] = seen[row["sha256"]]
            stats["duplicates"] += 1
        else:
            seen[row["sha256"]] = row["video_id"]
        if not row["license"]:
            stats["missing_license"] += 1
            if not row["consent"]:
                stats["no_license_no_consent"] += 1
    return rows, stats


def write_manifest(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict], stats: dict) -> None:
    print(f"videos: {len(rows)}")
    print("by category:", dict(sorted(Counter(r["category"] for r in rows).items())))
    print("by location:", dict(sorted(Counter(r["location_id"] or "(blank)" for r in rows).items())))
    print(f"missing license: {stats['missing_license']}")
    print(f"duplicates: {stats['duplicates']}")
    print(f"ffprobe failures: {stats['probe_failures']}")
    print(f"unparsed names: {stats['unparsed']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Root folder with videos.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", default="public")
    parser.add_argument("--name-regex", default=DEFAULT_NAME_REGEX,
                        help="Regex with groups prefix, camera, location, subject, take.")
    parser.add_argument("--strict", action="store_true",
                        help="Exit non-zero on missing license+consent, ffprobe failures or duplicates.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, probe: ProbeFn = probe_video) -> int:
    args = parse_args(argv)
    root = args.input.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        print(f"ERROR: input is not a directory: {root}", file=sys.stderr)
        return 2
    if output == root or root in output.parents:
        print("ERROR: output must not be inside the input root.", file=sys.stderr)
        return 2
    rows, stats = build_manifest(root, args.source, args.name_regex, probe=probe)
    write_manifest(rows, output)
    print_summary(rows, stats)
    print(f"manifest written to {output}")
    if args.strict and (stats["no_license_no_consent"] or stats["probe_failures"] or stats["duplicates"]):
        print("STRICT: failing (missing license+consent, ffprobe failures or duplicates).",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
