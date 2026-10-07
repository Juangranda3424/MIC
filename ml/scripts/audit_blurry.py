"""Audita calidad de imagen (nitidez y exposición) de un dataset YOLO.

Calcula dos métricas por imagen:
- nitidez: variancia del Laplaciano (baja = borrosa)
- brillo: media del gris (baja = oscura, alta = quemada)

Genera un CSV con todas las puntuaciones, un CSV solo con las marcadas y
contact sheets con las peores. NO borra nada: la decisión es humana.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "ml/datasets/processed/weapons_yolo"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/processed/reports/blurry"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")

THUMB_SIZE = 320
TEXT_HEIGHT = 42
PAD = 8
COLUMNS = 4
ROWS = 4
PER_SHEET = COLUMNS * ROWS
FLAG_COLOR = (255, 64, 64)


@dataclass(frozen=True)
class ImageQuality:
    split: str
    stem: str
    sharpness: float
    brightness: float
    objects: int
    flags: tuple[str, ...]

    @property
    def flagged(self) -> bool:
        return bool(self.flags)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-sharpness",
        type=float,
        default=60.0,
        help="Variancia del Laplacian por debajo de la cual se marca como borrosa",
    )
    parser.add_argument(
        "--min-brightness",
        type=float,
        default=40.0,
        help="Brillo medio por debajo del cual se marca como oscura",
    )
    parser.add_argument(
        "--max-brightness",
        type=float,
        default=245.0,
        help="Brillo medio por encima del cual se marca como quemada",
    )
    parser.add_argument(
        "--skip-sheets",
        action="store_true",
        help="Solo CSV, no genera contact sheets",
    )
    parser.add_argument(
        "--only-with-objects",
        action="store_true",
        help="Solo genera hojas de las imágenes que tienen objetos anotados",
    )
    return parser.parse_args()


def laplacian_variance(gray: np.ndarray) -> float:
    """Variancia del Laplaciano 4-vecinos, ignorando el borde de 1 px."""
    values = gray.astype(np.float32)
    lap = np.zeros_like(values)
    lap[1:-1, 1:-1] = (
        4.0 * values[1:-1, 1:-1]
        - values[:-2, 1:-1]
        - values[2:, 1:-1]
        - values[1:-1, :-2]
        - values[1:-1, 2:]
    )
    return float(lap[1:-1, 1:-1].var())


def count_objects(dataset: Path, split: str, stem: str) -> int:
    label_path = dataset / "labels" / split / f"{stem}.txt"
    if not label_path.is_file():
        return -1
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


def evaluate(
    dataset: Path, image_path: Path, split: str, args: argparse.Namespace
) -> ImageQuality:
    with Image.open(image_path) as handle:
        gray = handle.convert("L")
        brightness = float(np.asarray(gray, dtype=np.float32).mean())
        sharpness = laplacian_variance(np.asarray(gray))

    flags: list[str] = []
    if sharpness < args.max_sharpness:
        flags.append("borrosa")
    if brightness < args.min_brightness:
        flags.append("oscura")
    if brightness > args.max_brightness:
        flags.append("quemada")

    return ImageQuality(
        split=split,
        stem=image_path.stem,
        sharpness=sharpness,
        brightness=brightness,
        objects=count_objects(dataset, split, image_path.stem),
        flags=tuple(flags),
    )


def find_images(dataset: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for split in SPLITS:
        image_dir = dataset / "images" / split
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Falta {image_dir}")
        for path in sorted(image_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                found.append((split, path))
    return found


def draw_boxes(image: Image.Image, dataset: Path, split: str, stem: str) -> Image.Image:
    label_path = dataset / "labels" / split / f"{stem}.txt"
    if not label_path.is_file():
        return image
    draw = ImageDraw.Draw(image)
    stroke = max(2, round(min(image.size) / 160))
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, width, height = (float(value) for value in parts)
        left = (cx - width / 2) * image.width
        top = (cy - height / 2) * image.height
        right = (cx + width / 2) * image.width
        bottom = (cy + height / 2) * image.height
        draw.rectangle([left, top, right, bottom], outline=FLAG_COLOR, width=stroke)
    return image


def render_sheets(
    dataset: Path, output: Path, flagged: list[ImageQuality], font: ImageFont.ImageFont
) -> list[Path]:
    cell_width = THUMB_SIZE
    cell_height = THUMB_SIZE + TEXT_HEIGHT
    grid_width = COLUMNS * cell_width + (COLUMNS - 1) * PAD
    grid_height = ROWS * cell_height + (ROWS - 1) * PAD

    sheets: list[Path] = []
    for page_start in range(0, len(flagged), PER_SHEET):
        page = flagged[page_start : page_start + PER_SHEET]
        sheet = Image.new("RGB", (grid_width, grid_height), "white")
        for index, item in enumerate(page):
            image_dir = dataset / "images" / item.split
            image_path = next(
                (image_dir / f"{item.stem}{ext}").resolve()
                for ext in sorted(IMAGE_EXTENSIONS)
                if (image_dir / f"{item.stem}{ext}").is_file()
            )
            with Image.open(image_path) as handle:
                thumb = handle.convert("RGB")
            thumb.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
            thumb = draw_boxes(thumb, dataset, item.split, item.stem)

            row, column = divmod(index, COLUMNS)
            x = column * (cell_width + PAD)
            y = row * (cell_height + PAD)
            sheet.paste(thumb, (x, y))

            caption = (
                f"{item.split}/{item.stem}\n"
                f"nitidez={item.sharpness:.1f} brillo={item.brightness:.1f} "
                f"objs={item.objects} [{', '.join(item.flags)}]"
            )
            draw = ImageDraw.Draw(sheet)
            draw.multiline_text(
                (x + 4, y + THUMB_SIZE + 4),
                caption,
                fill="black",
                font=font,
                spacing=2,
            )

        page_number = page_start // PER_SHEET + 1
        sheet_path = output / f"flagged_{page_number:02d}.png"
        sheet.save(sheet_path)
        sheets.append(sheet_path)
    return sheets


def write_csv(path: Path, rows: list[ImageQuality]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "stem", "sharpness", "brightness", "objects", "flags"])
        for row in rows:
            writer.writerow(
                [
                    row.split,
                    row.stem,
                    f"{row.sharpness:.3f}",
                    f"{row.brightness:.3f}",
                    row.objects,
                    "|".join(row.flags),
                ]
            )


def describe(values: list[float]) -> str:
    array = np.asarray(values, dtype=np.float32)
    return (
        f"min={array.min():.1f} p10={np.percentile(array, 10):.1f} "
        f"mediana={np.median(array):.1f} p90={np.percentile(array, 90):.1f} "
        f"max={array.max():.1f}"
    )


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    images = find_images(dataset)
    results: list[ImageQuality] = []
    for index, (split, path) in enumerate(images, 1):
        results.append(evaluate(dataset, path, split, args))
        if index % 1000 == 0 or index == len(images):
            print(f"  progreso: {index}/{len(images)}", flush=True)
    flagged = sorted(
        (item for item in results if item.flagged),
        key=lambda item: (item.sharpness, item.brightness),
    )

    write_csv(output / "quality_all.csv", results)
    write_csv(output / "flagged.csv", flagged)

    sharpness = [item.sharpness for item in results]
    brightness = [item.brightness for item in results]
    print(f"Imágenes evaluadas: {len(results)}")
    print(f"Nitidez (var. Laplacian): {describe(sharpness)}")
    print(f"Brillo medio: {describe(brightness)}")

    breakdown: dict[str, int] = {}
    for item in flagged:
        for flag in item.flags:
            breakdown[flag] = breakdown.get(flag, 0) + 1
    by_split: dict[str, int] = {}
    for item in flagged:
        by_split[item.split] = by_split.get(item.split, 0) + 1
    print(
        f"Marcadas: {len(flagged)} ({100 * len(flagged) / max(len(results), 1):.1f}%) "
        f"por tipo={breakdown} por split={by_split}"
    )
    print(f"CSV completo: {output / 'quality_all.csv'}")
    print(f"CSV marcadas: {output / 'flagged.csv'}")

    if args.only_with_objects:
        sheet_targets = [item for item in flagged if item.objects > 0]
        print(f"Hojas limitadas a imágenes con objetos: {len(sheet_targets)}")
    else:
        sheet_targets = flagged

    if args.skip_sheets or not sheet_targets:
        return
    for stale in output.glob("flagged_*.png"):
        stale.unlink()
    font = ImageFont.load_default()
    for sheet in render_sheets(dataset, output, sheet_targets, font):
        print(f"Contact sheet: {sheet}")


if __name__ == "__main__":
    main()
