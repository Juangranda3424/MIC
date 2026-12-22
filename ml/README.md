# Módulo de entrenamiento

Este directorio contiene la preparación de los datos, el entrenamiento y la
evaluación del detector de armas, y la lógica de inferencia que usa el backend.

| Carpeta | Contenido |
|---|---|
| `data_cleaning/` | Limpieza de datos por etapas, del video original al dataset YOLO ([README](data_cleaning/README.md)) |
| `scripts/` | Entrenamiento (`train.py`) y pruebas sobre video |
| `inference/` | Lógica de armas + pose compartida con el backend |
| `datasets/`, `experiments/` | Datos, pesos y resultados. Git ignora los datos procesados y los experimentos |

Todos los comandos se ejecutan **desde la raíz del repositorio**.

## 1. Instalar dependencias

```bash
python -m venv ml/.venv
source ml/.venv/bin/activate
python -m pip install -r ml/requirements.txt
```

Los comandos siguientes suponen ese entorno activado.

## 2. Preparar el dataset

El dataset de entrenamiento es `ml/datasets/processed/merged_v1`, que une tres
fuentes: UCLM, Mock Attack y Sohas (esta última solo en train). Sus clases son:

| Id | Clase |
|---|---|
| 0 | `arma_de_fuego` |
| 1 | `cuchillo` |
| 2 | `objeto_no_peligroso` |

Primero se procesa cada fuente. `--dry-run` muestra las etapas sin ejecutarlas:

```bash
python -m ml.data_cleaning.run --pipeline uclm --dry-run
python -m ml.data_cleaning.run --pipeline uclm
python -m ml.data_cleaning.run --pipeline mock_attack
python -m ml.data_cleaning.run --pipeline sohas --to s08_materialize
```

Si un pipeline no tiene la clave `onp_review`, se detiene para revisar las
etiquetas en CVAT e indica cómo continuar.

Después se unen las fuentes y se exporta el resultado:

```bash
python -m ml.data_cleaning.s08b_merge \
  --source uclm=ml/datasets/processed/uclm_v1 \
  --source mock_attack=ml/datasets/mock_attack/processed/mock_attack_v1 \
  --source sohas=ml/datasets/sohas/processed/sohas_v1 \
  --output ml/datasets/processed/merged_v1

python -m ml.data_cleaning.s10_export \
  --dataset ml/datasets/processed/merged_v1 \
  --card-config ml/data_cleaning/s10_export/config/merged_card.json \
  --version v1 \
  --quality-dir uclm=ml/datasets/reports/v1 \
  --quality-dir mock_attack=ml/datasets/mock_attack/reports/v1 \
  --quality-dir sohas=ml/datasets/sohas/reports/v1
```

> El dataset contiene rostros sin anonimizar: no debe publicarse ni entregarse así.

## 3. Validar el dataset

`--check-only` revisa imágenes, etiquetas y clases sin escribir nada:

```bash
python -m ml.data_cleaning.s10_export \
  --dataset ml/datasets/processed/merged_v1 \
  --card-config ml/data_cleaning/s10_export/config/merged_card.json \
  --check-only
```

## 4. Entrenar

Este comando entrena el modelo que usa el backend:

```bash
python -m ml.scripts.train --variant main --imgsz 1280 --name yolo26s_main_1280
```

Hay dos variantes, entrenadas con las mismas imágenes:

- `main`: las tres clases.
- `no_onp`: modelo de comparación, sin las cajas de `objeto_no_peligroso`.

Los valores por defecto son `yolo26s.pt`, 640 px, 100 épocas, `patience` 20 y
semilla 42. `python -m ml.scripts.train --help` lista todas las opciones.

Para afinar desde un peso existente se usa `--model`:

```bash
python -m ml.scripts.train --model ruta/al/modelo.pt --name nombre_nuevo
```

Cada ejecución se guarda en `ml/experiments/<nombre>/`, con los pesos en
`weights/best.pt` y `weights/last.pt`. Conviene usar un nombre nuevo para cada
ejecución relevante de la tesis.

## 5. Evaluar sobre test

`train.py` evalúa `best.pt` sobre test al terminar. Para repetir la evaluación:

```bash
yolo detect val \
  model=ml/experiments/yolo26s_main_1280/weights/best.pt \
  data=ml/datasets/processed/merged_v1/data.yaml \
  split=test imgsz=1280
```

`imgsz` debe ser la resolución con la que se entrenó el modelo. El umbral de
confianza se elige con val, nunca con test.

## 6. Probar sobre un video

Ejecuta el detector de armas y el modelo de pose, y guarda el video anotado en
`runs/weapon_pose/`:

```bash
python -m ml.scripts.test_weapon_pose tests/videos/prueba.mp4 \
  --weapons ml/experiments/yolo26s_main_1280/weights/best.pt
```

## 7. Usar el modelo en el backend

El backend carga los `.pt` directamente, sin exportarlos. Git ignora los pesos,
así que hay que copiarlos a mano en estas rutas:

- `ml/experiments/yolo26s_main_1280/weights/best.pt`
- `yolov8n-pose.pt`, en la raíz del repositorio

Para usar otros pesos se definen `WEAPON_MODEL_PATH` y `POSE_MODEL_PATH` (ver el
[README del backend](../GuardianCCTV/guardiancctv-backend/README.md)).

## Tests

```bash
python -m unittest discover -s ml/scripts/tests -t .
python -m unittest discover -s ml/inference/tests -t .
python -m unittest discover -s ml/data_cleaning/tests -t .
```
