"""Extract frames from the Gun Action Recognition dataset videos at low fps.

Each subfolder contains a video.mp4 and a label.json (COCO format).
Frames are extracted at a configurable fps (default 2) to maximize diversity
and avoid near-duplicate frames from the same video.

Output files use sequential naming ({prefix}_00001.jpg, {prefix}_00002.jpg, ...).
The mapping from output file index to original frame number and COCO image_id
is computed mathematically and saved in extraction_metadata.json so the later
COCO -> YOLO conversion can match annotations to the correct frames.

Usage:
    python ml/scripts/extract_frames.py \
        --source "/path/to/Gun_Action_Recognition_Dataset" \
        --output ml/datasets/raw/frames \
        --fps 2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


DATASET_ROOT = Path(
    "/home/carlosdev/Descargas/"
    "Action recognition and object detection dataset for firearm-related actions/"
    "Gun_Action_Recognition_Dataset"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "ml/datasets/raw/frames"
CATEGORIES = ("Handgun", "Machine_Gun", "No_Gun")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fps", type=float, default=2.0,
                        help="Frames per second to extract (default: 2)")
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES),
                        help="Categories to process (default: all)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Remove existing output directory before extracting.")
    return parser.parse_args()


def get_video_info(video_path: Path) -> tuple[float, int]:
    """Return (framerate, total_frames) using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-select_streams", "v:0",
            "-print_format", "json",
            "-show_streams", str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    rate_str = stream["r_frame_rate"]
    num, den = rate_str.split("/")
    fps = float(num) / float(den)
    nb_frames = int(stream.get("nb_frames", 0))
    return fps, nb_frames


def compute_selected_frames(source_fps: float, target_fps: float, total_frames: int) -> list[int]:
    """Return 0-indexed frame numbers selected for extraction.

    Selects every N-th frame where N = round(source_fps / target_fps).
    """
    step = max(1, round(source_fps / target_fps))
    return list(range(0, total_frames, step))


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    step: int,
    prefix: str,
) -> int:
    """Extract frames from a single video using ffmpeg select filter.

    Files are named {prefix}_00001.jpg, {prefix}_00002.jpg, ... (sequential).
    The mapping to original frame numbers is computed by the caller.

    Returns the number of frames extracted.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"select='not(mod(n\\,{step}))'",
        "-vsync", "vfr",
        "-q:v", "2",
        str(output_dir / f"{prefix}_%05d.jpg"),
        "-y",
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR extracting {video_path}: {result.stderr[:300]}", file=sys.stderr)
        return 0

    extracted = sorted(output_dir.glob(f"{prefix}_*.jpg"))
    return len(extracted)


def load_label_json(subfolder: Path) -> dict | None:
    """Load label.json from a video subfolder, return None if missing/invalid."""
    label_path = subfolder / "label.json"
    if not label_path.exists():
        return None
    try:
        return json.loads(label_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"  WARNING: could not read {label_path}: {exc}", file=sys.stderr)
        return None


def build_frame_mapping(
    prefix: str,
    selected_frames: list[int],
    num_extracted: int,
    label_data: dict | None,
) -> list[dict]:
    """Build per-frame mapping: output_file -> original_frame -> coco_image_id.

    COCO image_id = original_frame_number + 1 (1-indexed).
    If label.json is available, verify image_ids exist in the images array.
    """
    valid_image_ids: set[int] | None = None
    if label_data is not None:
        valid_image_ids = {img["id"] for img in label_data.get("images", [])}

    mapping: list[dict] = []
    for i in range(min(num_extracted, len(selected_frames))):
        original_frame = selected_frames[i]
        coco_image_id = original_frame + 1

        entry = {
            "output_file": f"{prefix}_{i + 1:05d}.jpg",
            "original_frame_0indexed": original_frame,
            "coco_image_id": coco_image_id,
        }

        if valid_image_ids is not None:
            entry["has_annotation"] = coco_image_id in valid_image_ids
        else:
            entry["has_annotation"] = False

        mapping.append(entry)

    return mapping


def process_category(
    source: Path, output: Path, category: str, target_fps: float,
) -> tuple[dict[str, int], dict[str, list[dict]]]:
    """Process all videos in a category folder.

    Returns (frame_counts, frame_mappings).
    """
    category_dir = source / category
    if not category_dir.exists():
        print(f"  Skipping {category}: directory not found")
        return {}, {}

    subfolders = sorted(
        d for d in category_dir.iterdir() if d.is_dir() and (d / "video.mp4").exists()
    )
    if not subfolders:
        print(f"  Skipping {category}: no video subfolders found")
        return {}, {}

    print(f"\n{category}: {len(subfolders)} videos")

    category_output = output / category
    frame_counts: dict[str, int] = {}
    frame_mappings: dict[str, list[dict]] = {}

    for i, subfolder in enumerate(subfolders, 1):
        video_path = subfolder / "video.mp4"
        prefix = subfolder.name

        try:
            source_fps, total_frames = get_video_info(video_path)
        except (subprocess.CalledProcessError, KeyError, ValueError, json.JSONDecodeError) as exc:
            print(f"  [{i}/{len(subfolders)}] ERROR reading info from {prefix}: {exc}", file=sys.stderr)
            continue

        selected_frames = compute_selected_frames(source_fps, target_fps, total_frames)
        step = max(1, round(source_fps / target_fps))

        count = extract_video_frames(video_path, category_output, step, prefix)
        frame_counts[prefix] = count

        label_data = load_label_json(subfolder)
        mapping = build_frame_mapping(prefix, selected_frames, count, label_data)
        frame_mappings[prefix] = mapping

        has_labels = label_data is not None
        if i % 20 == 0 or i == len(subfolders):
            print(f"  [{i}/{len(subfolders)}] {prefix}: {count} frames, labels={'yes' if has_labels else 'no'}")

    return frame_counts, frame_mappings


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()

    if not source.exists():
        raise FileNotFoundError(f"Source dataset not found: {source}")

    if args.overwrite and output.exists():
        import shutil
        shutil.rmtree(output)

    print(f"Source: {source}")
    print(f"Output: {output}")
    print(f"Target fps: {args.fps}")
    print(f"Categories: {', '.join(args.categories)}")
    print(f"Overwrite: {args.overwrite}")

    output.mkdir(parents=True, exist_ok=True)

    all_counts: dict[str, dict[str, int]] = {}
    all_mappings: dict[str, dict[str, list[dict]]] = {}
    total_frames = 0

    for category in args.categories:
        counts, mappings = process_category(source, output, category, args.fps)
        all_counts[category] = counts
        all_mappings[category] = mappings
        category_total = sum(counts.values())
        total_frames += category_total
        print(f"  {category} total: {category_total} frames")

    # Save extraction metadata with frame mappings for COCO -> YOLO conversion
    metadata_path = output / "extraction_metadata.json"
    metadata = {
        "source": str(source),
        "target_fps": args.fps,
        "categories": {
            cat: {
                "videos": len(counts),
                "frames": sum(counts.values()),
                "per_video_counts": counts,
                "frame_mappings": mappings,
            }
            for cat, (counts, mappings) in zip(
                all_counts.keys(),
                [(all_counts[c], all_mappings[c]) for c in all_counts.keys()],
            )
        },
        "total_frames": total_frames,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nDone. {total_frames} frames extracted to {output}")
    print(f"Metadata saved to {metadata_path}")
    print(f"\nNext step: run the COCO -> YOLO conversion script using the metadata.")


if __name__ == "__main__":
    main()