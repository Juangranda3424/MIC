from ultralytics import YOLO

model = YOLO("yolov8n-obb.pt")

model.train(
    data="data/dataset_yolo/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    project="ml/experiments",
    name="exp_001_baseline",
    device="0"
)