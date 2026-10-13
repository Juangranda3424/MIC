"""Audita similitud de imágenes en un dataset YOLO (duplicados y escenas compartidas).

Usa dos pruebas en cadena, porque ninguna sola basta:

1. pHash (64 bits sobre la DCT de la imagen reducida a 32x32): barato, descarta
   rápido la mayoría de pares. Mide estructura de baja frecuencia, así que en
   cámaras fijas tipo CCTV escenas distintas pueden colisionar.
2. MSE entre píxeles (redimensionado a 128x128 en gris): confirma que las dos
   imágenes son realmente parecidas. Un par solo se reporta si pasa las DOS.

Cada par reportado clasifica su relación, porque no significa lo mismo todo:

- misma_escena       distinto video pero misma cámara y posición (C2_P3):
                     el fondo es físicamente el mismo, aunque cambie la variante V
- misma_sesión       dos segmentos de la misma sesión (PAW8_..._7 vs _8)
- mismo_video        frames del mismo video (típicamente consecutivos)
- distinta_escena    otra cámara u otra posición: posible duplicado real

IMPORTANTE: en un dataset de cámaras fijas, que train y test compartan la
misma escena infla la evaluación aunque no haya ningún frame duplicado. Ese
es el hallazgo que este reporte busca, no solo la duplicación literal.

Produce dos CSV (pares y grupos) y contact sheets agrupados. NO borra nada:
la decisión es humana.

Interpretación del MSE (escala de gris 0-255 sobre 128x128):
- <5    prácticamente el mismo fotograma
- 5..25 mismos píxeles con ruido de compresión o movimiento mínimo
- >25   parecidas solo en estructura (no se reportan por defecto)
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
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/processed/reports/duplicates"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")

THUMB_DIM = 128         # resolución usada para el MSE entre píxeles
HASH_SIZE = 8           # 8x8 = 64 bits
RESIZE_TO = 32          # pHash estándar: DCT sobre 32x32
CELL = 260             # lado de la miniatura en las hojas
TEXT_HEIGHT = 30
CAPTION_HEIGHT = 22
COLUMNS = 5            # imágenes por fila de grupo
GROUPS_PER_SHEET = 8
ACCENT = (255, 64, 64)


@dataclass(frozen=True)
class Pair:
    split_a: str
    stem_a: str
    split_b: str
    stem_b: str
    distance: int
    mse: float
    relation: str

    @property
    def cross_split(self) -> bool:
        return self.split_a != self.split_b

    @property
    def key_a(self) -> tuple[str, str]:
        return (self.split_a, self.stem_a)

    @property
    def key_b(self) -> tuple[str, str]:
        return (self.split_b, self.stem_b)


@dataclass(frozen=True)
class Member:
    split: str
    stem: str
    objects: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-distance",
        type=int,
        default=4,
        help="Distancia de Hamming máxima para considerar dos imágenes duplicadas",
    )
    parser.add_argument(
        "--include-similar",
        action="store_true",
        help="También reporta pares con distancia 5-6 (posibles frames consecutivos)",
    )
    parser.add_argument(
        "--max-mse",
        type=float,
        default=25.0,
        help="MSE máximo (escala 0-255) para confirmar que dos imágenes son el mismo contenido",
    )
    parser.add_argument(
        "--skip-sheets",
        action="store_true",
        help="Solo CSV, no genera contact sheets",
    )
    return parser.parse_args()


def dct_matrix(size: int) -> np.ndarray:
    """Matriz ortogonal de la DCT-II (equivalente a scipy.fftpack.dct norm='ortho')."""
    n = np.arange(size)
    k = np.arange(size)
    coefficients = np.sqrt(1.0 / size) * np.ones(size)
    coefficients[1:] = np.sqrt(2.0 / size)
    return coefficients[:, None] * np.cos(np.pi * (2 * n[None, :] + 1) * k[:, None] / (2 * size))


DCT = dct_matrix(RESIZE_TO)


def phash(handle: Image.Image) -> int:
    """Hash perceptual de 64 bits: DCT de la imagen 32x32, bits sobre la mediana."""
    small = handle.convert("L").resize((RESIZE_TO, RESIZE_TO), Image.LANCZOS)
    values = np.asarray(small, dtype=np.float32)
    coefficients = DCT @ values @ DCT.T
    block = coefficients[:HASH_SIZE, :HASH_SIZE]
    bits = block > np.median(block)
    packed = 0
    for bit in bits.flatten():
        packed = (packed << 1) | int(bit)
    return packed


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


def count_objects(dataset: Path, split: str, stem: str) -> int:
    label_path = dataset / "labels" / split / f"{stem}.txt"
    if not label_path.is_file():
        return -1
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


def compute_hashes(images: list[tuple[str, Path]]) -> tuple[list[tuple[str, str]], np.ndarray]:
    keys: list[tuple[str, str]] = []
    values: list[int] = []
    for index, (split, path) in enumerate(images, 1):
        with Image.open(path) as handle:
            values.append(phash(handle))
        keys.append((split, path.stem))
        if index % 1000 == 0 or index == len(images):
            print(f"  hashing: {index}/{len(images)}", flush=True)
    return keys, np.asarray(values, dtype=np.uint64)


def compute_thumbs(images: list[tuple[str, Path]]) -> np.ndarray:
    """Miniaturas 64x64 en gris (float32, 0-255) para comparar píxeles reales."""
    thumbs = np.empty((len(images), THUMB_DIM * THUMB_DIM), dtype=np.float32)
    for index, (_, path) in enumerate(images):
        with Image.open(path) as handle:
            small = handle.convert("L").resize((THUMB_DIM, THUMB_DIM), Image.LANCZOS)
            thumbs[index] = np.asarray(small, dtype=np.float32).reshape(-1)
        if (index + 1) % 2000 == 0 or index + 1 == len(images):
            print(f"  miniaturas: {index + 1}/{len(images)}", flush=True)
    return thumbs


def mse_matrix(thumbs: np.ndarray) -> np.ndarray:
    """MSE entre todos los pares, vía producto interno: ||a-b||² = ||a||²+||b||²-2ab.

    Se calcula sobre un único búfer reutilizado para no duplicar la memoria.
    """
    norms = np.einsum("ij,ij->i", thumbs, thumbs)
    squared = thumbs @ thumbs.T
    squared *= -2.0
    squared += norms[:, None]
    squared += norms[None, :]
    np.maximum(squared, 0.0, out=squared)
    squared /= thumbs.shape[1]
    return squared


def pairwise_distances(
    hashes: np.ndarray, threshold: int, chunk: int = 256
) -> list[tuple[int, int, int]]:
    """Distancias de Hamming por pares (i < j), conservando solo las <= threshold."""
    table = np.asarray([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    total = len(hashes)
    pairs: list[tuple[int, int, int]] = []
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        xored = hashes[start:stop, None] ^ hashes[None, :]
        as_bytes = xored.view(np.uint8).reshape(stop - start, total, 8)
        distances = table[as_bytes].sum(axis=2)
        for row in range(stop - start):
            i = start + row
            for j in range(i + 1, total):
                distance = int(distances[row, j])
                if distance <= threshold:
                    pairs.append((i, j, distance))
        print(f"  comparando: {stop}/{total}", flush=True)
    return pairs


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def video_id(stem: str) -> str:
    """Identificador de video: el stem sin el sufijo de frame _NNNNN."""
    head, _, tail = stem.rpartition("_")
    return head if len(tail) == 5 and tail.isdigit() else stem


def session_id(stem: str) -> str:
    """Sesión de origen: el primer token del stem (PAW8, N12, PCW1...)."""
    return video_id(stem).split("_")[0]


def scene_id(stem: str) -> str:
    """Escena física: cámara + posición (C2_P3). La variante V no cambia el lugar."""
    tokens = video_id(stem).split("_")
    for index in range(len(tokens) - 1):
        if (
            tokens[index].startswith("C") and tokens[index][1:].isdigit()
            and tokens[index + 1].startswith("P") and tokens[index + 1][1:].isdigit()
        ):
            return f"{tokens[index]}_{tokens[index + 1]}"
    return ""


def classify_relation(stem_a: str, stem_b: str) -> str:
    if video_id(stem_a) == video_id(stem_b):
        return "mismo_video"
    if session_id(stem_a) == session_id(stem_b):
        return "misma_sesion"
    scene_a, scene_b = scene_id(stem_a), scene_id(stem_b)
    if scene_a and scene_a == scene_b:
        return "misma_escena"
    return "distinta_escena"


def group_pairs(
    raw_pairs: list[tuple[int, int, int]],
    keys: list[tuple[str, str]],
    mses: np.ndarray,
    max_mse: float,
) -> tuple[list[Pair], list[list[int]]]:
    """Filtra por MSE real los candidatos del pHash y arma los grupos."""
    selected = [(i, j, d) for i, j, d in raw_pairs if mses[i, j] <= max_mse]
    union = UnionFind(len(keys))
    for i, j, _ in selected:
        union.union(i, j)

    clusters: dict[int, list[int]] = {}
    for i, j, _ in selected:
        root = union.find(i)
        clusters.setdefault(root, []).extend((i, j))

    groups = [sorted(set(members)) for members in clusters.values()]
    groups.sort(key=lambda members: (-len(members), members[0]))

    pairs = [
        Pair(
            split_a=keys[i][0],
            stem_a=keys[i][1],
            split_b=keys[j][0],
            stem_b=keys[j][1],
            distance=d,
            mse=float(mses[i, j]),
            relation=classify_relation(keys[i][1], keys[j][1]),
        )
        for i, j, d in selected
    ]
    pairs.sort(key=lambda pair: (pair.mse, pair.split_a, pair.stem_a))
    return pairs, groups


def write_pairs_csv(path: Path, pairs: list[Pair], dataset: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["split_a", "stem_a", "objects_a", "split_b", "stem_b", "objects_b",
             "distance", "mse", "relation", "cross_split"]
        )
        for pair in pairs:
            writer.writerow(
                [
                    pair.split_a,
                    pair.stem_a,
                    count_objects(dataset, pair.split_a, pair.stem_a),
                    pair.split_b,
                    pair.stem_b,
                    count_objects(dataset, pair.split_b, pair.stem_b),
                    pair.distance,
                    f"{pair.mse:.2f}",
                    pair.relation,
                    int(pair.cross_split),
                ]
            )


def write_groups_csv(
    path: Path, groups: list[list[int]], keys: list[tuple[str, str]], dataset: Path
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "size", "cross_split", "members"])
        for number, members in enumerate(groups, 1):
            splits = {keys[index][0] for index in members}
            labels = [f"{keys[index][0]}/{keys[index][1]}" for index in members]
            writer.writerow([number, len(members), int(len(splits) > 1), ";".join(labels)])


def resolve_image(dataset: Path, split: str, stem: str) -> Path:
    image_dir = dataset / "images" / split
    for ext in sorted(IMAGE_EXTENSIONS):
        candidate = image_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Sin imagen para {split}/{stem}")


def render_sheets(
    dataset: Path, output: Path, groups: list[list[int]], keys: list[tuple[str, str]]
) -> list[Path]:
    row_height = CELL + TEXT_HEIGHT + CAPTION_HEIGHT
    grid_width = COLUMNS * CELL
    grid_height = GROUPS_PER_SHEET * row_height
    font = ImageFont.load_default()

    sheets: list[Path] = []
    for page_start in range(0, len(groups), GROUPS_PER_SHEET):
        page = groups[page_start : page_start + GROUPS_PER_SHEET]
        sheet = Image.new("RGB", (grid_width, grid_height), "white")
        draw = ImageDraw.Draw(sheet)

        for row_index, members in enumerate(page):
            group_number = page_start + row_index + 1
            splits = {keys[index][0] for index in members}
            top = row_index * row_height
            caption = f"grupo {group_number} - {len(members)} imgs" + (
                " - CRUZA SPLITS" if len(splits) > 1 else ""
            )
            draw.text(
                (4, top + 4),
                caption,
                fill=ACCENT if len(splits) > 1 else "black",
                font=font,
            )

            for column, member_index in enumerate(members[:COLUMNS]):
                split, stem = keys[member_index]
                with Image.open(resolve_image(dataset, split, stem)) as handle:
                    thumb = handle.convert("RGB")
                thumb.thumbnail((CELL, CELL), Image.LANCZOS)
                x = column * CELL
                y = top + CAPTION_HEIGHT
                sheet.paste(thumb, (x, y))
                draw.text(
                    (x + 4, y + CELL + 4),
                    f"{split}/{stem}",
                    fill="black",
                    font=font,
                )

        page_number = page_start // GROUPS_PER_SHEET + 1
        sheet_path = output / f"groups_{page_number:02d}.png"
        sheet.save(sheet_path)
        sheets.append(sheet_path)
    return sheets


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    images = find_images(dataset)
    videos = {video_id(path.stem) for _, path in images}
    print(f"Imágenes: {len(images)} de {len(videos)} videos")

    threshold = args.max_distance + (2 if args.include_similar else 0)
    keys, hashes = compute_hashes(images)
    candidates = pairwise_distances(hashes, threshold)
    print(f"Candidatos pHash (distancia <= {threshold}): {len(candidates)}")

    thumbs = compute_thumbs(images)
    mses = mse_matrix(thumbs)
    del thumbs

    pairs, groups = group_pairs(candidates, keys, mses, args.max_mse)
    del mses

    write_pairs_csv(output / "duplicate_pairs.csv", pairs, dataset)
    write_groups_csv(output / "duplicate_groups.csv", groups, keys, dataset)

    by_relation: dict[str, int] = {}
    cross: dict[str, int] = {}
    for pair in pairs:
        by_relation[pair.relation] = by_relation.get(pair.relation, 0) + 1
        if pair.cross_split:
            cross[pair.relation] = cross.get(pair.relation, 0) + 1

    print(f"Candidatos confirmados por MSE <= {args.max_mse}: {len(pairs)}")
    print(f"Por relación: {dict(sorted(by_relation.items(), key=lambda kv: -kv[1]))}")
    if pairs:
        print(
            f"MSE confirmados: min={min(pair.mse for pair in pairs):.2f} "
            f"max={max(pair.mse for pair in pairs):.2f}"
        )
    print(f"Grupos: {len(groups)} (tamaños {sorted((len(g) for g in groups), reverse=True)})")
    print(f"Que CRUZAN splits, por relación: {dict(sorted(cross.items(), key=lambda kv: -kv[1]))}")

    objects_cache: dict[tuple[str, str], int] = {}

    def objects_of(key: tuple[str, str]) -> int:
        if key not in objects_cache:
            objects_cache[key] = count_objects(dataset, key[0], key[1])
        return objects_cache[key]

    armed_cross = [
        pair
        for pair in pairs
        if pair.cross_split and objects_of(pair.key_a) > 0 and objects_of(pair.key_b) > 0
    ]
    print(
        f"Cross-split con arma en LAS DOS imágenes: {len(armed_cross)}"
        + ("  <-- el riesgo real de fuga" if armed_cross else "")
    )
    print(f"CSV pares: {output / 'duplicate_pairs.csv'}")
    print(f"CSV grupos: {output / 'duplicate_groups.csv'}")

    if args.skip_sheets or not groups:
        return
    for stale in output.glob("groups_*.png"):
        stale.unlink()
    for sheet in render_sheets(dataset, output, groups, keys):
        print(f"Contact sheet: {sheet}")


if __name__ == "__main__":
    main()
