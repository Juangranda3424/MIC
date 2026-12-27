# GuardianCCTV

Prototipo de videovigilancia que detecta armas de fuego cortas y cuchillos en video de cámaras CCTV y genera alertas en tiempo real. Desarrollado como trabajo de titulación.

- **Detección:** modelo YOLO26s entrenado con imágenes de videovigilancia, con tres clases: arma de fuego, cuchillo y objeto no peligroso.
- **Pose:** YOLOv8n-Pose estima si el arma está empuñada, para ajustar el nivel de riesgo de la alerta.
- **Prototipo:** backend en FastAPI con alertas por WebSocket y frontend en React con Vite y TypeScript.

## Estructura

| Carpeta | Contenido |
|---|---|
| [`ml/`](ml/README.md) | Entrenamiento, evaluación y prueba del modelo |
| [`ml/data_cleaning/`](ml/data_cleaning/README.md) | Pipeline de limpieza y preparación de los datasets |
| [`GuardianCCTV/guardiancctv-backend/`](GuardianCCTV/guardiancctv-backend/README.md) | Backend del prototipo |
| [`GuardianCCTV/guardiancctv-frontend/`](GuardianCCTV/guardiancctv-frontend/README.md) | Frontend del prototipo |
| [`docs/`](docs/README.md) | Documentación: procesos, investigación, teoría y arquitectura |
| `odd/tasks/` | Registro de trabajo de cada funcionalidad |

## Documentación

El índice de toda la documentación está en [`docs/README.md`](docs/README.md).

## Datos y modelos

El repositorio no incluye imágenes, videos ni pesos de los modelos. Los datasets tienen licencias no comerciales y contienen personas identificables, por lo que se mantienen fuera del repositorio. Para usar el prototipo, copia los pesos en las rutas que indica [`ml/README.md`](ml/README.md).
