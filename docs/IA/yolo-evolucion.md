# YOLO - Evolución

VOC y COCO son datasets y reglas de evaluación de modelos de detección de objetos.
Aportan los datos brutos de cientos de miles de imágenes con sus respectivas anotaciones.

Ninguno de los datasets dice al modelo cómo entrenarse, más bien formaron la base para demostrar que YOLO, un modelo de una sola etapa, puede superar a los modelos de dos etapas como R-CNN y Fast R-CNN.

## Arquitectura de YOLO

La arquitectura moderna de YOLO suele separarse en tres componentes:

- **Backbone**: Extrae características de la imagen.
- **Neck**: Combina características de diferentes escalas.
- **Head**: Realiza la predicción final de las cajas delimitadoras y las clases de objetos.

## YOLOv1 - Primer modelo

Fue presentado por Joseph Redmon en 2015. Su innovación consistió en realizar la detección completa mediante una sola ejecución de la red neuronal, en lugar de usar un enfoque de dos etapas como R-CNN.

## Versiones recientes

La última versión de YOLO es YOLOv26 hasta la fecha (septiembre 2026), que cuenta con diferentes tamaños del mismo modelo, desde el más pequeño hasta el más grande, para poder adaptarse a diferentes necesidades de rendimiento y precisión.