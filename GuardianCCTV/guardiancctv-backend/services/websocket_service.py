import asyncio
import os
import queue
import threading
from collections import deque
from datetime import datetime, timezone

# Debe ir ANTES de crear cualquier VideoCapture: RTSP por TCP y sin buffer
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)

import cv2
from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession
from repositories import camera_repository
from services import alert_service, alert_trigger, detection_service
from services.alert_service import AlertEvent
from ml.inference.weapon_pose import Risk

JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 60]
STREAM_SIZE = (640, 360)  # tamaño del JPEG que ve el cliente y se guarda en la alerta


class LatestFrameReaderWithAI:
    """Hilo 1: lee la cámara sin parar y solo guarda el último frame.
    Hilo 2: toma ese frame, corre la IA, comprime a JPEG y avisa al bucle async."""

    def __init__(self, url, detector, camera_id, trigger, loop):
        self.detector = detector
        self.camera_id = camera_id
        self.trigger = trigger
        self.loop = loop
        self.alerts = queue.Queue()
        # JPEG de la racha de riesgo alto en curso; se adjuntan a la alerta
        self._streak_frames = deque(maxlen=trigger.min_consecutive)

        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.running = self.cap.isOpened()

        self._raw = None
        self._raw_lock = threading.Lock()
        self._raw_ready = threading.Event()

        self._jpeg = None
        self._jpeg_lock = threading.Lock()
        self.new_frame = asyncio.Event()  # se activa desde el hilo de IA

        self._grab_thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._infer_thread = threading.Thread(target=self._infer_loop, daemon=True)

    def start(self):
        self._grab_thread.start()
        self._infer_thread.start()
        return self

    def _wake_async(self):
        try:
            self.loop.call_soon_threadsafe(self.new_frame.set)
        except RuntimeError:
            pass  # el loop ya se cerró

    def _grab_loop(self):
        """Solo lee. Nunca espera a la IA, así no se acumula buffer."""
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.running = False
                break
            with self._raw_lock:
                self._raw = frame  # sobrescribe: el frame viejo se descarta
            self._raw_ready.set()
        self._raw_ready.set()  # despierta al hilo de IA para que termine
        self._wake_async()

    def _infer_loop(self):
        # Al cortarse el stream todavía puede quedar un frame sin analizar
        while self.running or self._raw is not None:
            if not self._raw_ready.wait(timeout=0.5):
                continue
            with self._raw_lock:
                frame, self._raw = self._raw, None
                self._raw_ready.clear()
            if frame is None:
                continue

            # Se detecta sobre la imagen original: reducirla antes borra las armas pequeñas
            annotated, assessments = self.detector.analyze(frame)

            small = cv2.resize(annotated, STREAM_SIZE, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, JPEG_PARAMS)
            jpeg = buf.tobytes() if ok else None
            self._check_alert(assessments, jpeg)
            if jpeg is not None:
                with self._jpeg_lock:
                    self._jpeg = jpeg
                self._wake_async()

    def _check_alert(self, assessments, jpeg=None):
        """Encola una alerta si el riesgo alto se sostuvo lo suficiente."""
        high = [a for a in assessments if a.risk is Risk.HIGH]
        if not high:
            self._streak_frames.clear()
        elif jpeg is not None:
            self._streak_frames.append(jpeg)
        if not self.trigger.update(bool(high)):
            return
        frames = tuple(self._streak_frames)
        self._streak_frames.clear()
        top = max(high, key=lambda a: a.confidence)
        names = self.detector.weapons_model.names
        self.alerts.put(AlertEvent(
            camera_id=self.camera_id,
            weapon=str(names.get(top.weapon.cls, top.weapon.cls)),
            confidence=top.confidence,
            detected_at=datetime.now(timezone.utc),
            frames=frames,
        ))

    def pop_alerts(self):
        """Devuelve y vacía las alertas pendientes (seguro desde otro hilo)."""
        events = []
        while True:
            try:
                events.append(self.alerts.get_nowait())
            except queue.Empty:
                return events

    def get_jpeg(self):
        with self._jpeg_lock:
            data, self._jpeg = self._jpeg, None
        return data

    def stop(self):
        self.running = False
        self._raw_ready.set()
        for t in (self._grab_thread, self._infer_thread):
            if t.is_alive():
                t.join(timeout=2)
        self.cap.release()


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
    except (FileNotFoundError, RuntimeError) as e:
        await websocket.send_json({"error": str(e)})
        await websocket.close()
        return

    trigger = alert_trigger.get_trigger(camera_id)
    loop = asyncio.get_running_loop()
    reader = LatestFrameReaderWithAI(camera.stream_url, detector, camera_id, trigger, loop)
    if not reader.running:
        await websocket.send_json({"error": "No se pudo conectar a la cámara"})
        await websocket.close()
        return

    reader.start()

    try:
        while reader.running:
            try:
                await asyncio.wait_for(reader.new_frame.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            reader.new_frame.clear()

            data = reader.get_jpeg()
            if data:
                await websocket.send_bytes(data)

            # Las alertas (BD) van después de enviar el frame para no retrasar el video
            for event in reader.pop_alerts():
                await alert_service.raise_alert(db, camera, event)

    except WebSocketDisconnect:
        print(f"Cliente desconectado del stream de la cámara {camera_id}")
    except Exception as e:
        print(f"Error en stream de cámara {camera_id}: {e}")
    finally:
        await asyncio.to_thread(reader.stop)
        # Alertas que el hilo encoló justo antes de cortarse el stream
        for event in reader.pop_alerts():
            await alert_service.raise_alert(db, camera, event)