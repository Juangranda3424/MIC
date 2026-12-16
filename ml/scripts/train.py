"""Fine-tune YOLO26 on the curated weapon detection dataset.

Two variants, trained on the same images (PROC-01, "Definición de clases y etiquetado"):

- ``main``: the three classes arma_de_fuego (0), cuchillo (1), objeto_no_peligroso (2).
- ``no_onp``: comparison model; objeto_no_peligroso boxes are dropped while training
  (Ultralytics ``classes=[0, 1]``), so those objects become background.

After training, the best weights are evaluated on the test split. The ``no_onp``
variant is evaluated on classes 0 and 1 only, and so is ``main`` in a second pass,
so both models are compared on the same classes and images.

Run from the repository root:
    ml/.venv/bin/python -m ml.scripts.train --variant main
    ml/.venv/bin/python -m ml.scripts.train --variant no_onp
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_DATA = Path("ml/datasets/processed/merged_v1/data.yaml")
DEFAULT_MODEL = "yolo26s.pt"
PROJECT_DIR = Path("ml/experiments")
WEAPON_CLASSES = [0, 1]
VARIANTS = ("main", "no_onp")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=VARIANTS, default="main")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="COCO-pretrained weights (downloaded on first use)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=float, default=-1,
                        help="-1 picks the batch size from GPU memory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", help="run folder under ml/experiments "
                        "(default: <model stem>_<variant>)")
    return parser.parse_args(argv)


def run_name(args: argparse.Namespace) -> str:
    return args.name or f"{Path(args.model).stem}_{args.variant}"


def train_kwargs(args: argparse.Namespace) -> dict:
    """Keyword arguments for ``YOLO.train``."""
    batch = int(args.batch) if float(args.batch).is_integer() else args.batch
    kwargs = {
        "data": str(args.data), "epochs": args.epochs, "patience": args.patience,
        "imgsz": args.imgsz, "batch": batch, "workers": args.workers,
        "device": args.device, "seed": args.seed, "deterministic": True,
        "project": str(PROJECT_DIR.resolve()), "name": run_name(args),
        "exist_ok": False, "save": True, "plots": True,
    }
    if args.variant == "no_onp":
        kwargs["classes"] = WEAPON_CLASSES
    return kwargs


def test_passes(args: argparse.Namespace) -> list[tuple[str, dict]]:
    """``(label, YOLO.val kwargs)`` for each test-split evaluation."""
    base = {"data": str(args.data), "split": "test", "imgsz": args.imgsz,
            "device": args.device, "project": str(PROJECT_DIR.resolve()), "plots": True}
    weapons = {**base, "classes": WEAPON_CLASSES, "name": f"{run_name(args)}_test_weapons"}
    if args.variant == "no_onp":
        return [("test, classes 0-1", weapons)]
    return [("test, all classes", {**base, "name": f"{run_name(args)}_test"}),
            ("test, classes 0-1", weapons)]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.data.is_file():
        print(f"data.yaml not found: {args.data} (run s08b_merge and s10_export first)")
        return 2
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(**train_kwargs(args))
    best = YOLO(str(Path(model.trainer.save_dir) / "weights" / "best.pt"))
    for label, kwargs in test_passes(args):
        metrics = best.val(**kwargs)
        print(f"{label}: mAP50 {metrics.box.map50:.3f}, mAP50-95 {metrics.box.map:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
