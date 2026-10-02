# Deep Learning

El Deep Learning (Aprendizaje profundo) utiliza una arquitectura más compleja entre capas (redes neuronales artificiales), permitiendo que los modelos aprendan a través de la exposición a grandes cantidades de datos, reconociendo cada dato desde lo más general hasta lo más detallado.
Adquiriendo así habilidades para reconocer patrones, tomar decisiones y realizar tareas complejas sin la necesidad de ser programados explícitamente.

Entre estas arquitecturas, podemos encontrar dos familias que destacan en diferentes aspectos: los detectores de dos etapas conformados por modelos como R-CNN y los detectores de una etapa, conformados por modelos como [YOLO - Evolución](./yolo-evolucion.md) y SSD.

## Detectores de dos etapas

R-CNN, Fast R-CNN y Faster R-CNN. Estos detectores realizan el proceso en dos etapas:

- Generan regiones de la imagen en las que posiblemente existe un objeto.
- Clasifican y refinan esas regiones.

Ofrecen buenas capacidades de localización, pero su proceso es más complejo.

## Detectores de una etapa

Elimina la necesidad de generar regiones previamente. El modelo recibe una imagen y produce directamente la clase del objeto, la confianza y las coordenadas del cuadro delimitador.

Este proceso es más relevante en sistemas que necesitan procesar video en tiempo real.