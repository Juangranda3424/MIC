# Procesos de proyecto: Limpieza de datos

## Objetivos

Antes de entrenar el modelo es importante realizar un proceso de limpieza de datos para asegurar que los datos sean consistentes, precisos y estén en un formato adecuado para el análisis. La limpieza de datos ayuda a mejorar la calidad del modelo y a reducir errores durante el entrenamiento.

Este procedimiento deja por escrito qué se revisó, con qué criterio y qué se decidió, para poder repetirlo con los mismos estándares cuando entre material nuevo.

## Insumos

- Dataset YOLO: `ml/datasets/processed/weapons_yolo` (imágenes + labels, clase única `weapon`).
- Fuente original de los datos: Ruiz-Santaquiteria, Jesús; Muñoz, Juan Daniel; Maigler, Francisco José; Déniz, Óscar; Bueno, Gloria (2023), "Action recognition and object detection dataset for firearm-related actions", Mendeley Data, V2, doi: 10.17632/bbzpxhd22j.2
- Scripts de auditoría: `ml/data_cleaning/` (`validate_dataset.py`, `audit_tiny_boxes.py`, `audit_blurry.py`, `build_review_gallery.py`, `audit_negatives.py`, `audit_duplicates.py`, `split_yolo_dataset.py`).

## Pasos realizados

### 1. Unificación de clases

El `data.yaml` es la única fuente de verdad para los nombres de clase. Se ajustó `validate_dataset.py` para leerlo (formato mapa o lista) en lugar de tener una lista de clases fijada en el código. Así, si algún día se agregan clases, la validación las sigue sin tocar el script.

### 2. Auditoría de cajas diminutas (tiny boxes)

Se auditaron las 18 cajas con área menor al 0.1% de la imagen: ¿es un arma real a distancia o un error de anotación? Con hoja de contacto, se decidió caso por caso: **15 se conservaron** (arma en la mano de la persona) y **3 se borraron** con aprobación (2 apuntaban a una foto impresa en la pared, 1 a la pared vacía al lado de una cabeza).

### 3. Auditoría de imágenes borrosas o oscuras

Se puntuó cada imagen con varianza de Laplacian (nitidez) y brillo. No había ninguna imagen oscura ni sobreexpuesta; la única señal era nitidez baja. Se generó una galería HTML para revisar las 187 imágenes con objetos y nitidez < 60, con atajos de teclado para conservar/borrar. Resultado de la revisión humana: **173 conservadas / 14 borradas**. Antes de borrar, se copiaron imagen y label a `reports/blurry/deleted/` como respaldo (el dataset está ignorado por git, así que esa copia es la única).

### 4. Triaje de negativas (imágenes sin anotaciones)

De las 4174 negativas, se usó la línea de tiempo de cada clip para ordenarlas por sospecha, sin depender de un modelo: una negativa que tiene un frame con arma anotado antes y después es sospechosa de estar escondiendo un arma. Eso redujo 4174 a un set de **51 para revisar por ojo** (`reports/negatives/`). Las hojas de contacto sirven para priorizar, no para decidir: a esa escala no se puede confirmar si se sostiene un arma.

### 5. División del dataset por video (evitar fuga train/test)

Se rehízo la división agrupando por video de origen antes de repartir entre train/val/test. Un mismo video nunca queda cortado entre conjuntos, así el modelo no puede "memorizar" el mismo momento y evaluarlo después. Verificado después con la auditoría de duplicados: 0 videos cruzando splits.

### 6. Detección de duplicados

Auditoría en dos etapas: hash perceptual (pHash) para filtrar barato, y diferencia de píxeles real para confirmar. Resultado: **nada que borrar** — 0 archivos idénticos, 0 duplicados entre escenas distintas. Dato importante que surgió: el dataset tiene solo **5 escenas físicas** (las mismas cámaras fijas) y todas aparecen en train, val y test. Se decidió conservar la división por video con esta superposición, porque el despliegue es sobre esas mismas cámaras: la evaluación mide "misma escena, momento nuevo", no generalización a escenas nuevas. **No se puede afirmar generalización a escenas vistas por primera vez.**

## Estado final del dataset (2026-10-08)

- 7284 imágenes (train 5090 / val 1095 / test 1099), 3110 objetos, 4174 negativas, clase única `weapon`.
- 15 cajas pequeñas conservadas (todas sobre un arma real en la mano).
- 0 fuga a nivel de video.

## ¿Hay que repetir esto con cada video nuevo?

- **Siempre y en segundos:** validación estructural y chequeo de división antes de cada entrenamiento.
- **Cuando entra material nuevo:** repetir las auditorías sobre los frames nuevos; los scripts ya existen, el costo es bajo.
- **Nunca se repite:** las decisiones y criterios ya tomados. Si quedan escritos acá, se aplican los mismos estándares sin revisar nada dos veces.
