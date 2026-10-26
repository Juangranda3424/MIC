# Instalar las dependencias de desarrollo

pip install -r requirements.txt

# Detección de armas + pose

Cada stream de cámara pasa por `services/detection_service.py`: detecta armas y, si hay alguna, usa el modelo de pose para saber si está empuñada. Las cajas se dibujan en rojo (riesgo alto), amarillo (medio) o gris (bajo).

- Modelos por defecto: `ml/experiments/exp_yolo26n_v2-3/weights/best.pt` y `yolov8n-pose.pt` en la raíz del repositorio. Se pueden cambiar con `WEAPON_MODEL_PATH` y `POSE_MODEL_PATH` (ver `.env-example`).
- `DETECTION_DEVICE=auto` usa la GPU si hay CUDA y si no, la CPU.
- Si falta un modelo, el WebSocket responde `{"error": "weapon model not found: ..."}` y se cierra.

Tests del servicio:

```bash
venv/bin/python -m unittest tests.test_detection_service -v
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