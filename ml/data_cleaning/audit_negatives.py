"""Triage de imágenes negativas de un dataset YOLO (labels vacíos).

Un negativo es peligroso solo si contiene un arma sin anotar: el modelo
aprendería a ignorar armas. Revisar los 4174 negativos uno por uno es
inútil, así que este script los ordena por sospecha usando el propio
orden temporal de los clips (sin necesitar ningún modelo):

- rodeado   negativo con frames con arma ANTES y DESPUÉS en el mismo clip:
            el arma estaba presente y desaparece justo en ese frame.
            Máxima sospecha, conjunto pequeño.
- adyacente negativo a <=2 frames de uno con arma.
- lejano    negativo en un clip que sí tiene armas, pero lejos de ellas.
- vacio     clip sin ninguna arma: escena vacía, riesgo bajo.

Genera los CSV del triage y contact sheets para la revisión humana.
NO borra nada: la decisión es humana.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "ml/datasets/processed/weapons_yolo"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/processed/reports/negatives"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")

TIER_ORDER = ("rodeado", "adyacente", "lejano", "vacio")
NEAR_FRAMES = 2

THUMB = 300
TEXT_HEIGHT = 34
COLUMNS = 4
ROWS = 4
PER_SHEET = COLUMNS * ROWS


@dataclass(frozen=True)
class Negative:
    tier: str
    video: str
    frame: int
    split: str
    stem: str
    distance: int | None

    @property
    def key(self) -> tuple[str, str]:
        return (self.split, self.stem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--tier",
        choices=TIER_ORDER,
        default="rodeado",
        help="Trio a generar en las hojas de contacto",
    )
    parser.add_argument(
        "--max-sheets",
        type=int,
        default=0,
        help="Limita las hojas generadas (0 = todas)",
    )
    parser.add_argument(
        "--skip-sheets",
        action="store_true",
        help="Solo CSV, no genera hojas de contacto",
    )
    return parser.parse_args()


def video_id(stem: str) -> str:
    """Identificador de clip: el stem sin el sufijo de frame _NNNNN."""
    head, _, tail = stem.rpartition("_")
    return head if len(tail) == 5 and tail.isdigit() else stem


def frame_number(stem: str) -> int:
    tail = stem.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else -1


def object_count(dataset: Path, split: str, stem: str) -> int:
    label_path = dataset / "labels" / split / f"{stem}.txt"
    if not label_path.is_file():
        return -1
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


def collect(dataset: Path) -> list[tuple[str, int, str, str, bool]]:
    """Devuelve (video, frame, split, stem, tiene_arma) de todas las imágenes."""
    rows: list[tuple[str, int, str, str, bool]] = []
    for split in SPLITS:
        image_dir = dataset / "images" / split
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Falta {image_dir}")
        for path in sorted(image_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rows.append(
                (
                    video_id(path.stem),
                    frame_number(path.stem),
                    split,
                    path.stem,
                    object_count(dataset, split, path.stem) > 0,
                )
            )
    return rows


def classify(rows: list[tuple[str, int, str, str, bool]]) -> list[Negative]:
    by_video: dict[str, dict[int, tuple[str, str, bool]]] = {}
    for video, frame, split, stem, armed in rows:
        by_video.setdefault(video, {})[frame] = (split, stem, armed)

    negatives: list[Negative] = []
    for video, frames in by_video.items():
        positive_frames = [index for index, (_, _, armed) in frames.items() if armed]
        for index, (split, stem, armed) in frames.items():
            if armed:
                continue
            if not positive_frames:
                negatives.append(Negative("vacio", video, index, split, stem, None))
                continue
            distance = min(abs(index - positive) for positive in positive_frames)
            before = any(positive < index for positive in positive_frames)
            after = any(positive > index for positive in positive_frames)
            tier = "adyacente" if distance <= NEAR_FRAMES else "lejano"
            if before and after:
                tier = "rodeado"
            negatives.append(Negative(tier, video, index, split, stem, distance))
    return negatives


def write_tier_csvs(output: Path, negatives: list[Negative]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for tier in TIER_ORDER:
        rows = [item for item in negatives if item.tier == tier]
        with (output / f"tier_{tier}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["video", "frame", "split", "stem", "distancia_al_arma"])
            for item in sorted(rows, key=lambda row: (row.video, row.frame)):
                writer.writerow(
                    [item.video, item.frame, item.split, item.stem, item.distance]
                )


def resolve_image(dataset: Path, split: str, stem: str) -> Path:
    image_dir = dataset / "images" / split
    for ext in sorted(IMAGE_EXTENSIONS):
        candidate = image_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Sin imagen para {split}/{stem}")


def render_sheets(
    dataset: Path, output: Path, tier: str, items: list[Negative], max_sheets: int
) -> list[Path]:
    cell_width = THUMB
    cell_height = THUMB + TEXT_HEIGHT
    width = COLUMNS * cell_width
    height = ROWS * cell_height
    font = ImageFont.load_default()
    prefix = {"rodeado": "tier_rodeado", "adyacente": "tier_adyacente"}.get(tier, f"tier_{tier}")

    sheets: list[Path] = []
    for page_start in range(0, len(items), PER_SHEET):
        if max_sheets and len(sheets) >= max_sheets:
            break
        page = items[page_start : page_start + PER_SHEET]
        sheet = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(sheet)
        for index, item in enumerate(page):
            with Image.open(resolve_image(dataset, item.split, item.stem)) as handle:
                thumb = handle.convert("RGB")
            thumb.thumbnail((THUMB, THUMB), Image.LANCZOS)
            row, column = divmod(index, COLUMNS)
            x = column * cell_width
            y = row * cell_height
            sheet.paste(thumb, (x, y))
            caption = (
                f"{item.split}/{item.stem}\n"
                f"clip {item.video} dist={item.distance}"
            )
            draw.multiline_text(
                (x + 4, y + THUMB + 4), caption, fill="black", font=font, spacing=2
            )
        page_number = page_start // PER_SHEET + 1
        path = output / f"{prefix}_{page_number:02d}.png"
        sheet.save(path)
        sheets.append(path)
    return sheets


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    rows = collect(dataset)
    negatives = classify(rows)
    write_tier_csvs(output, negatives)

    total = len(rows)
    print(f"Imágenes: {total} ({sum(1 for r in rows if r[4])} con arma, "
          f"{len(negatives)} negativas)")
    for tier in TIER_ORDER:
        count = sum(1 for item in negatives if item.tier == tier)
        print(f"  {tier:>10}: {count}")

    selected = sorted(
        (item for item in negatives if item.tier == args.tier),
        key=lambda item: (item.video, item.frame),
    )
    print(f"Trio elegido: {args.tier} -> {len(selected)} imágenes")
    print(f"CSV: {output / f'tier_{args.tier}.csv'}")

    if args.skip_sheets or not selected:
        return
    for stale in output.glob(f"tier_{args.tier}_*.png"):
        stale.unlink()
    for sheet in render_sheets(dataset, output, args.tier, selected, args.max_sheets):
        print(f"Contact sheet: {sheet}")


if __name__ == "__main__":
    main()
