# Entrenamiento de YOLO

Se divide en 3 carpetas principales:

## Train

Contiene las imágenes de entrenamiento y sus anotaciones.

> **Importante**: Cada imagen dentro de `images/` debe tener su correspondiente archivo `.txt` con el mismo nombre dentro de `labels/`. En el caso que una imagen no tenga un objeto de interés, el archivo `.txt` debe estar vacío (esto demuestra ausencia de objetos de interés en la imagen).

Cada archivo `.txt` contiene una línea por cada objeto detectado en la imagen:

```
<class_id> <x_center> <y_center> <width> <height>
```

- **class_id**: Número entero indexado desde 0 que identifica una clase del objeto.
- **x_center**: Coordenada X del centro de la caja delimitadora, normalizada entre 0.0 y 1.0.
- **y_center**: Coordenada Y del centro de la caja delimitadora, normalizada entre 0.0 y 1.0.
- **width**: Ancho de la caja delimitadora, normalizado entre 0.0 y 1.0.
- **height**: Alto de la caja delimitadora, normalizado entre 0.0 y 1.0.

### Conversión desde píxeles absolutos

Si tenés las coordenadas en píxeles absolutos `[x_min, y_min, x_max, y_max]` de una imagen de ancho `W` y alto `H`:

```
x_center = (x_min + x_max) / (2 * W)
y_center = (y_min + y_max) / (2 * H)
width    = (x_max - x_min) / W
height   = (y_max - y_min) / H
```

## Val

Contiene las imágenes de validación y sus anotaciones.

## Test

Contiene las imágenes de prueba y sus anotaciones.

## Archivo .yaml

Es importante estructurar bien el archivo `.yaml`, este se encuentra en la raíz del dataset e indica al motor de entrenamiento dónde encontrar las imágenes y cómo interpretar los IDs de clase.

```yaml
# Ruta base (absoluta o relativa donde se ejecuta el comando)
path: /ruta/absoluta/a/dataset

# Ruta relativa a 'path'
train: train/images
val: val/images
test: test/images

# Número de clases totales
nc: 3

names:
  0: persona
  1: autos
  2: armas
```