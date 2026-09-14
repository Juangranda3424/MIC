# Módulo de entrenamiento

Este directorio contiene exclusivamente el flujo de preparación, entrenamiento y
evaluación del detector de armas. El dataset original de `dataset_yolo/split-500`
se conserva sin modificaciones.

## 1. Instalar dependencias

```bash
python -m pip install -r ml/requirements.txt
```

## 2. Convertir y dividir el dataset

```bash
python ml/scripts/convert_voc_to_yolo.py
```

La conversión crea `ml/datasets/processed/weapons_yolo` con una división
reproducible 70/15/15 y semilla 42. Para reconstruir una salida existente:

```bash
python ml/scripts/convert_voc_to_yolo.py --overwrite
```

## 3. Validar el dataset

```bash
python ml/scripts/validate_dataset.py
```

## 4. Entrenar

```bash
python ml/scripts/train.py
```

La configuración predeterminada está en `ml/configs/train.yaml`. Los argumentos
principales también se pueden sobrescribir desde la terminal:

```bash
python ml/scripts/train.py --epochs 100 --device 0 --name weapons_detect_v2
```

Para iniciar una nueva afinación desde un peso existente, se usa `--model` sin
`resume=True`:

```bash
python ml/scripts/train.py --model ruta/al/modelo.pt --name weapons_finetune_v1
```

## 5. Evaluar sobre test

```bash
python ml/scripts/evaluate.py \
  --model ml/experiments/weapons_detect_v1/weights/best.pt
```

## 6. Exportar para despliegue

```bash
python ml/scripts/export_model.py \
  --model ml/experiments/weapons_detect_v1/weights/best.pt \
  --format onnx
```

Los experimentos anteriores no se eliminan ni sobrescriben. Utiliza un nombre
nuevo para cada ejecución relevante de la tesis.
