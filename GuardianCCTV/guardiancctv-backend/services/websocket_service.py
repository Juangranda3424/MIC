import asyncio
import queue
import threading
from datetime import datetime, timezone
import cv2
from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession
from repositories import camera_repository
from services import alert_service, alert_trigger, detection_service
from services.alert_service import AlertEvent
from ml.inference.weapon_pose import Risk

class LatestFrameReaderWithAI:
    """Lee la cámara en un hilo, aplica armas + pose y guarda el último frame."""
    def __init__(self, url: str, detector: detection_service.WeaponPoseDetector,
                 camera_id: int, trigger: alert_trigger.AlertTrigger):
        self.detector = detector
        self.camera_id = camera_id
        self.trigger = trigger
        # Alertas generadas en este hilo; el bucle asíncrono las guarda y las envía
        self.alerts = queue.Queue()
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

            # Detección de armas + pose; dibuja cajas por nivel de riesgo
            annotated_frame, assessments = self.detector.analyze(frame_resized)
            self._check_alert(assessments)

            # Guardar el frame procesado descartando los viejos
            with self.lock:
                self.frame = annotated_frame

    def _check_alert(self, assessments):
        """Encola una alerta si el riesgo alto se sostuvo lo suficiente."""
        high = [a for a in assessments if a.risk is Risk.HIGH]
        if not self.trigger.update(bool(high)):
            return
        top = max(high, key=lambda a: a.confidence)
        names = self.detector.weapons_model.names
        self.alerts.put(AlertEvent(
            camera_id=self.camera_id,
            weapon=str(names.get(top.weapon.cls, top.weapon.cls)),
            confidence=top.confidence,
            detected_at=datetime.now(timezone.utc),
        ))

    def pop_alerts(self):
        """Devuelve y vacía las alertas pendientes (seguro desde otro hilo)."""
        events = []
        while True:
            try:
                events.append(self.alerts.get_nowait())
            except queue.Empty:
                return events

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

    # Cada stream carga sus propios modelos (YOLO no es seguro entre hilos)
    try:
        detector = await asyncio.to_thread(detection_service.create_detector)
    except FileNotFoundError as e:
        await websocket.send_json({"error": str(e)})
        await websocket.close()
        return

    trigger = alert_trigger.get_trigger(camera_id)
    reader = LatestFrameReaderWithAI(camera.stream_url, detector, camera_id, trigger)
    if not reader.running:
        await websocket.send_json({"error": "No se pudo conectar a la cámara"})
        await websocket.close()
        return
    
    reader.start()

    try:
        while reader.running:
            for event in reader.pop_alerts():
                await alert_service.raise_alert(db, camera, event)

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
        # Alertas que el hilo encoló justo antes de cortarse el stream
        for event in reader.pop_alerts():
            await alert_service.raise_alert(db, camera, event)