from ultralytics import YOLO

if __name__ == "__main__":
    # 1. Cargar el modelo base preentrenado de YOLO26 OBB
    model = YOLO("yolo26n.pt")  # Puedes usar yolo26s-obb.pt para mayor precisión

    # 2. Iniciar el entrenamiento
    results = model.train(
        data="../datasets/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        project="ml/experiments",
        name="exp_001_yolo26n",
        device="cpu",           # Número entero para GPU en PyTorch (o "cpu" si no hay GPU)
        patience=10,        # Detención temprana si no mejora
        save=True,          # Guardar pesos (best.pt y last.pt)
        plots=True          # Generar gráficas de métricas (mAP50, loss)
    )