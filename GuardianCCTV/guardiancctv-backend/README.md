# Instalar las dependencias de desarrollo

pip install -r requirements.txt

# Detección de armas + pose

Cada stream de cámara pasa por `services/detection_service.py`: detecta armas y, si hay alguna, usa el modelo de pose para saber si está empuñada. Las cajas se dibujan en rojo (riesgo alto), amarillo (medio) o gris (bajo).

- Modelos por defecto: `ml/experiments/exp_yolo26n_v2-3/weights/best.pt` y `yolov8n-pose.pt` en la raíz del repositorio. Se pueden cambiar con `WEAPON_MODEL_PATH` y `POSE_MODEL_PATH` (ver `.env-example`).
- `DETECTION_DEVICE=auto` usa la GPU si hay CUDA y si no, la CPU.
- Si falta un modelo, el WebSocket responde `{"error": "weapon model not found: ..."}` y se cierra.

## Alertas

Cuando un stream ve riesgo alto en `ALERT_MIN_FRAMES` frames analizados seguidos (3 por defecto), el backend guarda una alerta en la tabla `alerts` (`critical_level="High"`) y la envía a todos los clientes conectados a `ws://localhost:8000/ws/alertas?token=<access token>`. Después espera `ALERT_COOLDOWN_SECONDS` (10 por defecto) antes de registrar otra alerta de la misma cámara.

Mensaje que recibe el frontend:

```json
{"id": 42, "camera_id": 7, "camera_name": "Entrada", "location": "Piso 1",
 "timestamp": "2026-10-26T12:00:00+00:00", "critical_level": "High",
 "alert_status": "pending", "weapon": "arma_de_fuego", "confidence": 0.78}
```

Historial: `GET /api/alerts?limit=100` (cookie `access_token`, `limit` entre 1 y 500) devuelve las alertas guardadas de la más nueva a la más vieja, con `id`, `camera_id`, `camera_name`, `location`, `timestamp`, `critical_level` y `alert_status`. Token inválido → `401`.

Si la base de datos falla, la alerta se envía igual con `"id": null`. Un token inválido o ausente cierra el socket con el código `1008`.

Limitación: la detección corre solo mientras alguien mira la cámara por `/ws/camera/{id}`.

Tests (correr los archivos por nombre: `tests/test.py` abre una cámara real al importarse):

```bash
venv/bin/python -m unittest tests.test_detection_service tests.test_alerts tests.test_alerts_history -v
```

# Para ejecutar el servidor de desarrollo, usa el siguiente comando:

uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Para craer el usuario administrador inicial, ejecuta el siguiente comando en el gestor de base de datos (por ejemplo, pgAdmin o psql):

```bash

INSERT INTO public.users (role_id,name,last_name,email,hashed_password,is_active,created_at) VALUES
	 (1,'Administrador','Administrador','administradpr@guardiancctv.com','$2b$12$41CaGt4GiW8EHL54VGfZrOr6xkxHqk3XWO6CWhkx3XBdvvJNPtHYm',true,'2026-10-16 19:21:51.999922-05');
```

Es el equivalente en Json: 

```bash
{
  "name": "Administrador",
  "last_name": "Administrador",
  "email": "administradpr@guardiancctv.com",
  "password": "Vikingofarifor123.",
  "role_id": 1,
  "is_active": true
}
```