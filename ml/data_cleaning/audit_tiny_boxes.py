"""Genera contact sheets de las cajas YOLO más pequeñas para auditoría visual.

Encuentra cajas cuya área (normalizada) es menor que un umbral y arma grillas
con la imagen completa (caja resaltada) + un zoom de la región, para que un
humano decida si la anotación es correcta o hay que borrarla.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "ml/datasets/processed/weapons_yolo"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/processed/reports/tiny_boxes"
SPLITS = ("train", "val", "test")

THUMB_SIZE = 320
ZOOM_SIZE = 256
TEXT_HEIGHT = 34
PAD = 8
COLUMNS = 3
ROWS = 3
PER_SHEET = COLUMNS * ROWS
LABEL_COLOR = (255, 64, 64)


@dataclass(frozen=True)
class TinyBox:
    split: str
    stem: str
    line_number: int
    class_id: int
    cx: float
    cy: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def image_stem(self) -> str:
        return f"{self.split}/{self.stem}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.001,
        help="Área mínima (fracción de la imagen) por debajo de la cual se audita",
    )
    return parser.parse_args()


def find_tiny_boxes(dataset: Path, threshold: float) -> list[TinyBox]:
    boxes: list[TinyBox] = []
    for split in SPLITS:
        label_dir = dataset / "labels" / split
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Falta {label_dir}")
        for label_path in sorted(label_dir.glob("*.txt")):
            for line_number, raw_line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(), 1
            ):
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"{label_path}:{line_number}: se esperaban 5 valores")
                class_id = int(parts[0])
                cx, cy, width, height = (float(value) for value in parts[1:])
                box = TinyBox(split, label_path.stem, line_number, class_id, cx, cy, width, height)
                if box.area < threshold:
                    boxes.append(box)
    return boxes


def find_image(dataset: Path, split: str, stem: str) -> Path:
    image_dir = dataset / "images" / split
    for extension in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        candidate = image_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No se encontró la imagen para {split}/{stem}")


def draw_full_view(image: Image.Image, box: TinyBox) -> Image.Image:
    view = image.copy()
    view.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
    scale_x = view.width / image.width
    scale_y = view.height / image.height
    left = int((box.cx - box.width / 2) * image.width * scale_x)
    top = int((box.cy - box.height / 2) * image.height * scale_y)
    right = int((box.cx + box.width / 2) * image.width * scale_x)
    bottom = int((box.cy + box.height / 2) * image.height * scale_y)
    draw = ImageDraw.Draw(view)
    stroke = max(2, round(min(view.size) / 160))
    draw.rectangle([left, top, right, bottom], outline=LABEL_COLOR, width=stroke)
    if right - left < 4 or bottom - top < 4:
        center_x, center_y = (left + right) // 2, (top + bottom) // 2
        marker = 6
        draw.line(
            [center_x - marker, center_y, center_x + marker, center_y],
            fill=LABEL_COLOR,
            width=2,
        )
        draw.line(
            [center_x, center_y - marker, center_x, center_y + marker],
            fill=LABEL_COLOR,
            width=2,
        )
    return view


def draw_zoom(image: Image.Image, box: TinyBox) -> Image.Image:
    box_left = (box.cx - box.width / 2) * image.width
    box_top = (box.cy - box.height / 2) * image.height
    box_right = (box.cx + box.width / 2) * image.width
    box_bottom = (box.cy + box.height / 2) * image.height
    pad_x = max(box_right - box_left, image.width * 0.05) * 1.5
    pad_y = max(box_bottom - box_top, image.height * 0.05) * 1.5
    left = max(0, int(box_left - pad_x))
    top = max(0, int(box_top - pad_y))
    right = min(image.width, int(box_right + pad_x))
    bottom = min(image.height, int(box_bottom + pad_y))
    crop = image.crop((left, top, right, bottom))
    zoom = crop.resize((ZOOM_SIZE, ZOOM_SIZE), Image.LANCZOS)
    draw = ImageDraw.Draw(zoom)
    draw.rectangle([0, 0, zoom.width - 1, zoom.height - 1], outline=(120, 120, 120), width=1)
    return zoom


def render_cell(image: Image.Image, box: TinyBox, font: ImageFont.ImageFont) -> Image.Image:
    full = draw_full_view(image, box)
    zoom = draw_zoom(image, box)
    caption = (
        f"{box.image_stem}  line {box.line_number}  "
        f"area={box.area:.5f}  w={box.width:.4f} h={box.height:.4f}"
    )
    view_height = max(full.height, zoom.height)
    width = THUMB_SIZE + PAD + ZOOM_SIZE
    height = TEXT_HEIGHT + view_height + PAD
    cell = Image.new("RGB", (width, height), "white")
    cell.paste(full, (0, TEXT_HEIGHT))
    cell.paste(zoom, (THUMB_SIZE + PAD, TEXT_HEIGHT))
    ImageDraw.Draw(cell).text((4, 8), caption, fill="black", font=font)
    return cell


def render_sheets(
    dataset: Path, output: Path, boxes: list[TinyBox], font: ImageFont.ImageFont
) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    cell_width = THUMB_SIZE + PAD + ZOOM_SIZE
    sheets: list[Path] = []
    for page_start in range(0, len(boxes), PER_SHEET):
        page_boxes = boxes[page_start : page_start + PER_SHEET]
        cells = [render_cell(Image.open(find_image(dataset, b.split, b.stem)).convert("RGB"), b, font) for b in page_boxes]
        cell_height = max(cell.height for cell in cells)
        grid_width = COLUMNS * cell_width + (COLUMNS - 1) * PAD
        grid_height = ROWS * cell_height + (ROWS - 1) * PAD
        sheet = Image.new("RGB", (grid_width, grid_height), "white")
        for index, cell in enumerate(cells):
            row, column = divmod(index, COLUMNS)
            x = column * (cell_width + PAD)
            y = row * (cell_height + PAD)
            sheet.paste(cell, (x, y))
        page_number = page_start // PER_SHEET + 1
        sheet_path = output / f"tiny_boxes_{page_number:02d}.png"
        sheet.save(sheet_path)
        sheets.append(sheet_path)
    return sheets


def write_manifest(output: Path, boxes: list[TinyBox]) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "tiny_boxes.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "stem", "line", "class_id", "cx", "cy", "w", "h", "area"])
        for box in boxes:
            writer.writerow(
                [
                    box.split,
                    box.stem,
                    box.line_number,
                    box.class_id,
                    f"{box.cx:.6f}",
                    f"{box.cy:.6f}",
                    f"{box.width:.6f}",
                    f"{box.height:.6f}",
                    f"{box.area:.6f}",
                ]
            )
    return manifest


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    boxes = sorted(find_tiny_boxes(dataset, args.threshold), key=lambda box: box.area)
    if not boxes:
        print(f"Ninguna caja con área < {args.threshold}")
        return

    by_split: dict[str, int] = {}
    for box in boxes:
        by_split[box.split] = by_split.get(box.split, 0) + 1
    print(f"Cajas diminutas (< {args.threshold}): {len(boxes)} por split={by_split}")

    font = ImageFont.load_default()
    sheets = render_sheets(dataset, output, boxes, font)
    manifest = write_manifest(output, boxes)
    for sheet in sheets:
        print(f"Contact sheet: {sheet}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
