# Métricas de evaluación

## Precisión

Para poder medir la precisión en la detección de objetos, se aplica la siguiente fórmula, midiendo la cantidad de alarmas dentro de esta evaluación.

```
Precision = TP / (TP + FP)
```

Donde:

- **TP**: Verdaderos positivos.
- **FP**: Falsos positivos.

Un falso positivo ocurriría cuando el modelo señala una pistola, pero el objeto realmente es un teléfono, una herramienta u otro elemento.

Una precisión alta significa que las alertas generadas por el modelo tienden a ser correctas.

## Recall

De todas las armas que realmente se aprecian, ¿cuántas consiguió detectar el modelo?

```
Recall = TP / (TP + FN)
```

Donde **FN** representa los falsos negativos.
Esto sucede cuando existe un arma en el fotograma pero el modelo no lo detecta.

## Relación entre precisión y recall

Esto depende del umbral de confianza que se tenga dentro del modelo; hay que elegir el que mejor convenga según los resultados.
En el caso de la detección con armas es importante priorizar el recall, ya que es mejor tener resultados de falsos positivos (objetos clasificados como armas pero que en realidad no lo son) que tener un modelo que no consiga detectar un arma.
La seguridad es primordial, por lo que es imprescindible que no pase desapercibida cualquier tipo de arma.

## Intersection over Union (IoU)

La intersección sobre la unión o IoU mide cuánto se superpone el cuadro predicho con el cuadro real:

```
IoU = Área de intersección / Área de unión
```

## Average Precision (AP)

Es una de las métricas más usadas para evaluar detectores.
La AP considera:

- Precision
- Recall
- Diferentes umbrales de confianza
- Rendimiento por clase

### F1-score

### Mean Average Precision (mAP)

#### mAP@0.5

#### mAP@0.5:0.95

### Curva Precision–Recall

### Métricas por clase

### Matriz de confusión

### Métricas de rendimiento operativo

#### Latencia

#### Fotogramas por segundo (FPS)

#### Uso de recursos

### Protocolo de evaluación

#### Conjunto de datos

#### División de entrenamiento, validación y prueba

#### Umbral de confianza

#### Supresión no máxima (NMS)

### Resultados de la evaluación

### Referencias bibliográficas