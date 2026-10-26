"""Prueba visual del pipeline armas + pose sobre un video.

Por cada frame detecta armas; solo si hay alguna corre el modelo de pose y
evalúa si está empuñada (ml/inference/weapon_pose.py). Guarda un video anotado
e imprime un resumen con cuántas detecciones quedaron en cada nivel de riesgo.

Colores en el video:
    rojo     riesgo alto
    amarillo riesgo medio
    gris     riesgo bajo
    círculos verdes: muñecas visibles; el radio es la tolerancia de esa persona.

Uso:
    python ml/scripts/test_weapon_pose.py tests/videos/video.mp4
    python ml/scripts/test_weapon_pose.py tests/videos/video.mp4 --max-frames 50
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

# Permite importar el paquete ml/ al correr el script desde la raíz del repo.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.inference.drawing import draw_assessment, draw_people  # noqa: E402
from ml.inference.weapon_pose import Risk, assess, extract_people, extract_weapons  # noqa: E402

DEFAULT_WEAPONS_MODEL = "ml/experiments/exp_yolo26n_v2-3/weights/best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the weapon + pose pipeline on a video.")
    parser.add_argument("video", type=Path, help="Path to the input video.")
    parser.add_argument("--weapons", default=DEFAULT_WEAPONS_MODEL, help="Weapon detector weights.")
    parser.add_argument("--pose", default="yolov8n-pose.pt", help="Pose weights (downloaded on first use).")
    parser.add_argument("--conf", type=float, default=0.35, help="Minimum weapon detection confidence.")
    parser.add_argument(
        "--classes", type=int, nargs="+", default=[0, 1],
        help="Weapon class ids to evaluate (default: 0 arma_de_fuego, 1 cuchillo).",
    )
    parser.add_argument("--kpt-conf", type=float, default=0.5, help="Minimum keypoint confidence to count as visible.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many frames.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/weapon_pose"), help="Folder for the annotated video.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"error: video not found: {args.video}", file=sys.stderr)
        return 2
    if not Path(args.weapons).is_file():
        print(f"error: weapons model not found: {args.weapons}", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"error: cannot open video: {args.video}", file=sys.stderr)
        return 2

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.video.stem}_weapon_pose.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    weapons_model = YOLO(args.weapons)
    pose_model = YOLO(args.pose)
    names = weapons_model.names

    frames = 0
    frames_with_weapons = 0
    frames_with_high = 0
    risk_counts = Counter()
    held_count = 0
    started = time.perf_counter()

    while args.max_frames is None or frames < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1

        result = weapons_model(frame, conf=args.conf, verbose=False)[0]
        weapons = [w for w in extract_weapons(result) if w.cls in args.classes]

        # La pose es lo más caro: solo se corre si hay algún arma en el frame.
        if weapons:
            frames_with_weapons += 1
            pose_result = pose_model(frame, verbose=False)[0]
            people = extract_people(pose_result, min_conf=args.kpt_conf)
            draw_people(frame, people)

            assessments = [assess(w, people) for w in weapons]
            for a in assessments:
                risk_counts[a.risk] += 1
                held_count += a.held
                draw_assessment(frame, a, names)
            if any(a.risk is Risk.HIGH for a in assessments):
                frames_with_high += 1

        writer.write(frame)

    elapsed = time.perf_counter() - started
    cap.release()
    writer.release()

    detections = sum(risk_counts.values())
    print(f"video:               {args.video}")
    print(f"weapons model:       {args.weapons}")
    print(f"pose model:          {args.pose}")
    print(f"frames processed:    {frames}")
    print(f"frames with weapons: {frames_with_weapons}")
    print(f"frames with HIGH:    {frames_with_high}")
    print(f"processing speed:    {frames / elapsed:.1f} FPS" if elapsed > 0 else "processing speed:    n/a")
    if detections:
        print(f"weapon detections:   {detections} (held: {held_count}, not held: {detections - held_count})")
        for risk in Risk:
            count = risk_counts[risk]
            print(f"  {risk.name:<7} {count:4d}  ({100 * count / detections:5.1f}%)")
    else:
        print("no weapons detected")
    print(f"annotated video:     {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
