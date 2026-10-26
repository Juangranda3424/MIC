"""Prueba visual rápida del modelo de pose preentrenado sobre un video.

Dibuja el esqueleto de cada persona detectada, guarda un video anotado e
imprime con qué frecuencia fueron visibles los puntos del brazo (hombros,
codos, muñecas).

Uso:
    python ml/scripts/test_pose.py tests/videos/video.mp4
    python ml/scripts/test_pose.py tests/videos/video.mp4 --model yolov8s-pose.pt
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# Índices de keypoints COCO usados para analizar los brazos.
ARM_KEYPOINTS = {
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a YOLO pose model on a video.")
    parser.add_argument("video", type=Path, help="Path to the input video.")
    parser.add_argument("--model", default="yolov8n-pose.pt", help="Pose weights (downloaded on first use).")
    parser.add_argument("--conf", type=float, default=0.5, help="Minimum person confidence.")
    parser.add_argument("--kpt-conf", type=float, default=0.5, help="Minimum keypoint confidence to count as visible.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/pose"), help="Folder for the annotated video.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"error: video not found: {args.video}", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"error: cannot open video: {args.video}", file=sys.stderr)
        return 2

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.video.stem}_pose.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    model = YOLO(args.model)

    frames = 0
    frames_with_people = 0
    people_total = 0
    visible_counts = {name: 0 for name in ARM_KEYPOINTS}
    started = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1

        result = model(frame, conf=args.conf, verbose=False)[0]
        writer.write(result.plot())

        if result.keypoints is None or len(result.boxes) == 0:
            continue

        frames_with_people += 1
        kpt_conf = result.keypoints.conf
        if kpt_conf is None:
            continue
        kpt_conf = kpt_conf.cpu().numpy()
        people_total += len(kpt_conf)
        for person in kpt_conf:
            for name, idx in ARM_KEYPOINTS.items():
                if person[idx] >= args.kpt_conf:
                    visible_counts[name] += 1

    elapsed = time.perf_counter() - started
    cap.release()
    writer.release()

    print(f"video:              {args.video}")
    print(f"model:              {args.model}")
    print(f"frames processed:   {frames}")
    print(f"frames with people: {frames_with_people}")
    print(f"processing speed:   {frames / elapsed:.1f} FPS" if elapsed > 0 else "processing speed:   n/a")
    if people_total:
        print(f"avg people/frame:   {people_total / max(frames_with_people, 1):.2f}")
        print(f"arm keypoints visible (conf >= {args.kpt_conf}):")
        for name, count in visible_counts.items():
            print(f"  {name:<15} {100 * count / people_total:5.1f}%")
    else:
        print("no people detected")
    print(f"annotated video:    {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
