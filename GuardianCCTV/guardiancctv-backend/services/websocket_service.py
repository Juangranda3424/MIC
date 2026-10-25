import asyncio
import threading
import os
import cv2
import torch
from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession
from ultralytics import YOLO
from repositories import camera_repository

# Verefico la GPU
print("--- ESTADO DE LA GPU ---")
print(f"¿CUDA disponible?: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Dispositivo: {torch.cuda.get_device_name(0)}")
print("------------------------")

# 2. Cargar el modelo globalmente y forzar el uso de GPU
# Cambia "yolov8n.pt" por tu modelo de armas (ej. "best.pt")
model = YOLO("yolov8n.pt")
model.to("cuda")

class LatestFrameReaderWithAI:
    """Lee la cámara en un hilo, aplica YOLO en GPU y guarda el último frame."""
    def __init__(self, url: str):
        self.cap = cv2.VideoCapture(url)
        self.frame = None
        self.lock = threading.Lock()
        self.running = self.cap.isOpened()
        self.thread = threading.Thread(target=self._reader, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.running = False
                break

            # Redimensionar para acelerar el procesamiento de red e inferencia
            frame_resized = cv2.resize(frame, (640, 360))

            # Inferencia con YOLO en GPU (CUDA)
            results = model(frame_resized, conf=0.5, verbose=False)
            
            # Dibujar cajas delimitadoras (bbox)
            annotated_frame = results[0].plot()

            # Guardar el frame procesado descartando los viejos
            with self.lock:
                self.frame = annotated_frame

    def get_frame(self):
        with self.lock:
            frame, self.frame = self.frame, None
        return frame

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        self.cap.release()

def _encode(frame):
    """Comprime el frame a JPEG en CPU (ejecutado en un hilo paralelo)."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return buf.tobytes() if ok else None

async def stream_camera(websocket: WebSocket, camera_id: int, db: AsyncSession):
    """Bucle principal asíncrono para enviar video por WebSocket."""
    await websocket.accept()

    camera = await camera_repository.get_camera_by_id(db, camera_id)
    if not camera:
        await websocket.send_text("Cámara no encontrada")
        await websocket.close()
        return

    reader = LatestFrameReaderWithAI(camera.stream_url)
    if not reader.running:
        await websocket.send_json({"error": "No se pudo conectar a la cámara"})
        await websocket.close()
        return
    
    reader.start()

    try:
        while reader.running:
            frame = reader.get_frame()
            if frame is None:
                await asyncio.sleep(0.01)  # Espera activa de 10ms
                continue

            # Offload de la compresión JPEG a un hilo para no bloquear FastAPI
            data = await asyncio.to_thread(_encode, frame)
            if data:
                await websocket.send_bytes(data)

    except WebSocketDisconnect:
        print(f"Cliente desconectado del stream de la cámara {camera_id}")
    except Exception as e:
        print(f"Error en stream de cámara {camera_id}: {e}")
    finally:
        reader.stop()