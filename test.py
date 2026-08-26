from ultralytics import YOLO

model = YOLO(
    "ml/experiments/exp_001_baseline/weights/best.pt"
)

# results = model.predict(
#     source="tests/images/prueba3.jpg",
#     conf=0.5,
#     save=True
# )


results = model.predict(
    source="tests/videos/prueba.mp4",
    conf=0.5,
    save=True
)