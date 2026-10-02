"""Convert COCO annotations from the Gun Action Recognition dataset to YOLO format.

Reads the extraction_metadata.json produced by extract_frames.py to know which
frames were extracted and their corresponding COCO image_ids. Then reads each
video's label.json (COCO format) and generates YOLO .txt label files alongside
the extracted .jpg images.

Single class mapping: all weapons (Handgun, Machine_Gun) -> class 0 (weapon).
No_Gun videos produce empty .txt files (negatives).

Usage:
    python ml/scripts/coco_to_yolo.py \
        --frames-dir ml/datasets/raw/frames \
        --metadata ml/datasets/raw/frames/extraction_metadata.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "ml/datasets/raw/frames"
DEFAULT_METADATA = DEFAULT_FRAMES_DIR / "extraction_metadata.json"

# Single class: all weapons map to 0
WEAPON_CLASS_ID = 0
WEAPON_CLASS_NAME = "weapon"

# Categories that contain weapons (have label.json with annotations)
WEAPON_CATEGORIES = ("Handgun", "Machine_Gun")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR,
                        help="Directory with extracted frames")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA,
                        help="Path to extraction_metadata.json")
    return parser.parse_args()


def load_metadata(metadata_path: Path) -> dict:
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}. "
            "Run extract_frames.py first."
        )
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def load_label_json(subfolder: Path) -> dict | None:
    """Load label.json from a video subfolder."""
    label_path = subfolder / "label.json"
    if not label_path.exists():
        return None
    try:
        return json.loads(label_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"  WARNING: could not read {label_path}: {exc}", file=sys.stderr)
        return None


def build_annotation_index(label_data: dict) -> dict[int, list[dict]]:
    """Index annotations by image_id for fast lookup.

    Returns {image_id: [annotation, ...]}.
    """
    index: dict[int, list[dict]] = {}
    for ann in label_data.get("annotations", []):
        image_id = ann["image_id"]
        index.setdefault(image_id, []).append(ann)
    return index


def build_image_dimensions(label_data: dict) -> dict[int, tuple[int, int]]:
    """Map image_id -> (width, height) from the COCO images array."""
    dims: dict[int, tuple[int, int]] = {}
    for img in label_data.get("images", []):
        dims[img["id"]] = (img["width"], img["height"])
    return dims


def coco_bbox_to_yolo(bbox: list[float], img_width: int, img_height: int) -> str:
    """Convert COCO bbox [x, y, w, h] to YOLO format: class x_center y_center w h.

    All values normalized to [0, 1].
    """
    x, y, w, h = bbox

    # Clamp to image bounds to avoid out-of-range values
    x = max(0, min(x, img_width))
    y = max(0, min(y, img_height))
    w = max(0, min(w, img_width - x))
    h = max(0, min(h, img_height - y))

    if w <= 0 or h <= 0:
        return ""

    x_center = (x + w / 2) / img_width
    y_center = (y + h / 2) / img_height
    norm_w = w / img_width
    norm_h = h / img_height

    return f"{WEAPON_CLASS_ID} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"


def process_video(
    prefix: str,
    frame_mappings: list[dict],
    frames_dir: Path,
    source_dataset: Path,
    category: str,
    is_weapon: bool,
) -> dict:
    """Process a single video: generate YOLO .txt files for its extracted frames.

    Returns stats dict with counts.
    """
    subfolder = source_dataset / category / prefix
    category_frames_dir = frames_dir / category

    stats = {
        "frames": len(frame_mappings),
        "with_annotations": 0,
        "negatives": 0,
        "errors": 0,
    }

    # Load COCO annotations for this video (if it has them)
    label_data = None
    ann_index: dict[int, list[dict]] = {}
    image_dims: dict[int, tuple[int, int]] = {}

    if is_weapon:
        label_data = load_label_json(subfolder)
        if label_data is not None:
            ann_index = build_annotation_index(label_data)
            image_dims = build_image_dimensions(label_data)

    for entry in frame_mappings:
        output_file = entry["output_file"]
        coco_image_id = entry["coco_image_id"]

        # Determine image dimensions (all frames are 640x480 in this dataset,
        # but prefer COCO dimensions when available for correctness)
        if coco_image_id in image_dims:
            img_w, img_h = image_dims[coco_image_id]
        else:
            img_w, img_h = 640, 480  # fallback for this dataset

        # Build YOLO lines
        lines: list[str] = []
        if is_weapon and coco_image_id in ann_index:
            for ann in ann_index[coco_image_id]:
                bbox = ann.get("bbox")
                if bbox is None or len(bbox) != 4:
                    continue
                yolo_line = coco_bbox_to_yolo(bbox, img_w, img_h)
                if yolo_line:
                    lines.append(yolo_line)

        # Write .txt file (empty file for negatives = no weapon)
        image_path = category_frames_dir / output_file
        label_path = image_path.with_suffix(".txt")

        try:
            label_path.write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            if lines:
                stats["with_annotations"] += 1
            else:
                stats["negatives"] += 1
        except OSError as exc:
            print(f"  ERROR writing {label_path}: {exc}", file=sys.stderr)
            stats["errors"] += 1

    return stats


def main() -> None:
    args = parse_args()
    frames_dir = args.frames_dir.resolve()
    metadata_path = args.metadata.resolve()

    metadata = load_metadata(metadata_path)
    source_dataset = Path(metadata["source"])

    print(f"Frames dir: {frames_dir}")
    print(f"Source dataset: {source_dataset}")
    print(f"Class mapping: all weapons -> {WEAPON_CLASS_ID} ({WEAPON_CLASS_NAME})")

    total_stats = {
        "frames": 0,
        "with_annotations": 0,
        "negatives": 0,
        "errors": 0,
    }

    categories = metadata.get("categories", {})

    for category, cat_data in categories.items():
        is_weapon = category in WEAPON_CATEGORIES
        frame_mappings_by_video = cat_data.get("frame_mappings", {})

        if not frame_mappings_by_video:
            print(f"\n{category}: no frames to process")
            continue

        print(f"\n{category}: {len(frame_mappings_by_video)} videos")

        cat_stats = {
            "frames": 0,
            "with_annotations": 0,
            "negatives": 0,
            "errors": 0,
        }

        for i, (prefix, mappings) in enumerate(frame_mappings_by_video.items(), 1):
            stats = process_video(
                prefix=prefix,
                frame_mappings=mappings,
                frames_dir=frames_dir,
                source_dataset=source_dataset,
                category=category,
                is_weapon=is_weapon,
            )

            for key in cat_stats:
                cat_stats[key] += stats[key]

            if i % 20 == 0 or i == len(frame_mappings_by_video):
                print(
                    f"  [{i}/{len(frame_mappings_by_video)}] "
                    f"{prefix}: {stats['frames']} frames, "
                    f"{stats['with_annotations']} annotated, "
                    f"{stats['negatives']} negatives"
                )

        print(
            f"  {category} total: {cat_stats['frames']} frames, "
            f"{cat_stats['with_annotations']} annotated, "
            f"{cat_stats['negatives']} negatives, "
            f"{cat_stats['errors']} errors"
        )

        for key in total_stats:
            total_stats[key] += cat_stats[key]

    print(f"\n{'='*50}")
    print(f"Total: {total_stats['frames']} frames")
    print(f"  With annotations: {total_stats['with_annotations']}")
    print(f"  Negatives (no weapon): {total_stats['negatives']}")
    print(f"  Errors: {total_stats['errors']}")
    print(f"\nYOLO .txt files generated alongside images in {frames_dir}")
    print(f"Class: 0 = {WEAPON_CLASS_NAME}")


if __name__ == "__main__":
    main()