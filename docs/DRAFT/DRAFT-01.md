# PDF 21

Lo que el articulo nos trata de decir es que entrenar modelos de Deep Learning desde cero suele requerir muchos datos etiquetados, tiempo y capacidad de procesamiento. Deep Transfer Learning (DTL) intenta reducir esos requisitos reutilizando el conocimiento adquirido previamente por otro modelo.


**Entrenamiento desde cero:**

pesos aleatorios → dataset de armas → aprender absolutamente todo


**Transfer Learning:**

modelo ya preentrenado → conocimiento visual previo → dataset de armas → adaptación

El artículo señala algo muy importante: incluso inicializar una red con pesos procedentes de una red entrenada con un dataset diferente puede producir mejor rendimiento de entrenamiento que comenzar con pesos aleatorios.

El artículo identifica cuatro grandes enfoques utilizados en DTL: fine-tuning, congelamiento de capas CNN, aprendizaje progresivo y métodos adversariales. En la revisión realizada por los autores, los métodos basados en el modelo son los predominantes.


| Método                           | ¿Qué hace?                                                                                 | Pros                                                                                                      | Contras                                                                                                                          | Para tu tesis                                    |
| -------------------------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| **Fine-tuning**                  | Parte de un modelo preentrenado y reajusta sus pesos con el nuevo dataset.                 | Fácil de implementar; reduce costo y tiempo; necesita menos datos; muy utilizado.                         | Puede sufrir *catastrophic forgetting*; depende de qué tan relacionados estén origen y destino.                                  | **Muy recomendable**                       |
| **Congelar capas + fine-tuning** | Mantiene fijas ciertas capas que extraen características y adapta otras al nuevo problema. | Conserva conocimiento previo; reduce entrenamiento; disminuye el olvido de características aprendidas.    | Las capas congeladas no pueden aprender características nuevas del dataset objetivo; puede introducir sesgo del modelo original. | Muy interesante como experimento            |
| **Progressive Learning / PNN**   | Congela el modelo anterior y agrega nuevas capas para aprender la nueva tarea.             | Reduce el *catastrophic forgetting* y conserva el conocimiento anterior.                                  | Más complejo; las capas congeladas limitan la adaptación a dominios muy diferentes.                                              | No lo elegiría como método principal          |
| **Entrenamiento desde cero**     | Inicializa pesos aleatoriamente y aprende únicamente del dataset objetivo.                 | Máxima libertad para aprender características específicas del dataset.                                    | Necesita más datos, cómputo y tiempo; converge más lentamente.                                                                   | Útil como comparación, no como primera opción |

En la Figura 1 de la página 3, los autores presentan una taxonomía muy útil para explicar que Transfer Learning puede clasificarse desde diferentes perspectivas: transductivo, inductivo y no supervisado según las etiquetas; y basado en instancias, características, parámetros/modelos o relaciones/adversarial según el mecanismo de transferencia.

# PDF 22



El problema central es bastante sencillo: los modelos modernos pueden alcanzar una precisión muy alta, pero eso no significa que sean adecuados para una aplicación real.

Un modelo puede detectar muy bien y, al mismo tiempo, ser:

- demasiado lento;
- demasiado pesado;
- consumir demasiada memoria;
- necesitar hardware potente;
- tener demasiada latencia para funcionar en tiempo real.

| Estrategia                 | ¿Qué busca?                                               | Ventaja                                    | Desventaja                                        | Utilidad para tu tesis |
| -------------------------- | --------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------- | ---------------------- |
| **Backbone ligero**        | Extraer características usando menos cómputo              | Menor latencia y consumo                   | Puede perder capacidad respecto a modelos grandes |                    |
| **Redes dinámicas**        | Usar diferente cantidad de cómputo según la imagen        | Evita procesamiento innecesario            | Mayor complejidad                                 |                      |
| **Detector eficiente**     | Diseñar específicamente la detección para ser rápida      | Ideal para tiempo real                     | Puede existir compromiso precisión/velocidad      |                   |
| **Pruning**                | Eliminar partes poco importantes del modelo               | Reduce tamaño y operaciones                | Puede disminuir precisión                         |                     |
| **Quantization**           | Reducir precisión numérica de los pesos/operaciones       | Reduce memoria y puede acelerar inferencia | Puede perder algo de precisión                    |  para despliegue   |
| **Knowledge Distillation** | Transferir conocimiento de un modelo grande a uno pequeño | Modelo pequeño con buen rendimiento        | Entrenamiento más complejo                        | |
| **Optimización hardware**  | Adaptar modelo y ejecución al dispositivo                 | Mejora velocidad real                      | Depende del hardware utilizado                    |              |

## Two-stage: Faster R-CNN

El funcionamiento conceptual es:

Imagen → buscar regiones candidatas → analizar regiones → clasificar/localizar → detección

R-CNN inició este paradigma y posteriormente aparecieron Fast R-CNN y Faster R-CNN. El PDF explica que Faster R-CNN incorpora una Region Proposal Network para generar las propuestas de objetos de forma más eficiente.

### Pros y contras

Faster R-CNN / Two-stage

- Muy buena capacidad de detección
- Refinamiento de regiones antes de producir la detección
- FPN puede mejorar detección de objetos de diferentes tamaños
- Mayor complejidad
- Más procesamiento
- Generalmente menor velocidad
- Menos adecuado cuando el requisito principal es tiempo real

## One-stage: YOLO, SSD, RetinaNet

buscar → analizar → detectar

Imagen → detección

El artículo explica que los detectores one-stage producen directamente los resultados de detección en un único paso, consiguiendo una inferencia considerablemente más rápida manteniendo una precisión razonable.

### YOLO

El artículo explica que YOLO divide la imagen en regiones y predice simultáneamente los bounding boxes y las clases. También señala que las versiones posteriores han buscado mejorar localización y clasificación sin perjudicar la velocidad práctica.

### SSD

SSD también es one-stage, pero mejora la detección realizando predicciones a diferentes escalas en diferentes capas.

### RetinaNet

Introduce Focal Loss, destinada a que el modelo preste mayor atención a ejemplos difíciles o incorrectamente clasificados.


| Característica                      | Faster R-CNN                 | SSD               | YOLO                             |
| ----------------------------------- | ---------------------------- | ----------------- | -------------------------------- |
| Tipo                                | Two-stage                    | One-stage         | One-stage                        |
| Flujo                               | Propuestas + detección       | Detección directa | Detección directa                |
| Velocidad                           | Menor                        | Alta              | **Alta**                         |
| Complejidad                         | Alta                         | Media             | **Menor/práctica**               |
| Tiempo real                         |  Más difícil               |  Sí              |  **Especialmente apropiado**    |
| Objetos a distintas escalas         | Buena, especialmente con FPN | Buena             | Depende de versión/configuración |
| Implementación para prototipo       | Más compleja                 | Media             | **Muy conveniente**              |
| Videovigilancia                     | Posible                      | Buena opción      | **Muy buena candidata**          |


# PDF 25

Los autores presentan un panorama de avances recientes en visión por computadora. Señalan que el crecimiento de la capacidad computacional y de los algoritmos de aprendizaje ha impulsado áreas como detección y seguimiento de objetos, reconocimiento de objetos, análisis de imágenes y ciudades inteligentes.

Los avances, los modelos siguen teniendo dificultades en entornos complejos y dinámicos, particularmente ante:

Oclusiones + variaciones de iluminación + situaciones ambiguas + problemas de robustez/generalización.

Los autores consideran que uno de los principales desafíos actuales de la visión por computadora es conseguir que los modelos sean robustos y generalicen correctamente en ambientes complejos y dinámicos.


ENTRENAMIENTO

Persona cerca
+ arma claramente visible
+ buena iluminación
+ cámara frontal
            ↓
          YOLO


VIDEOVIGILANCIA REAL

Persona lejos
Arma pequeña
Poca iluminación
Arma parcialmente tapada
Ángulo diferente
            ↓
          ¿?????


# Oclusión
otra de las causas son la oclusión como uno de los problemas que siguen afectando a los modelos actuales.

En tu caso sería, por ejemplo:

Arma totalmente visible

relativamente fácil.

Frente a:

Arma parcialmente visible

Eso puede dificultar que el modelo extraiga suficientes características para identificarla correctamente.

Por tanto, este artículo es una fuente apropiada para justificar por qué la oclusión debe considerarse una condición desafiante en tu evaluación.

# Iluminación

También menciona específicamente las variaciones en las condiciones de iluminación como dificultad para los modelos de visión por computadora.

contraste → reducción de ruido → histogramas → mejora de imagen


# Algo MUY interesante para tus experimentos

Yo plantearía posteriormente un conjunto de pruebas:

| Escenario                                | Qué comprobar                 |
| ---------------------------------------- | ----------------------------- |
| **Buena iluminación**                    | Rendimiento base              |
| **Baja iluminación**                     | Robustez frente a iluminación |
| **Arma visible**                         | Rendimiento base              |
| **Arma parcialmente ocluida**            | Robustez ante oclusión        |
| **Distancia corta**                      | Arma grande en imagen         |
| **Distancia elevada**                    | Arma pequeña en imagen        |
| **Diferentes ángulos**                   | Capacidad de generalización   |
| **Escenario diferente al entrenamiento** | Generalización                |
| **Video**                                | FPS/latencia                  |


# ¿Dónde usaría P25 en tu tesis?

Para argumentar que, pese al avance de la visión por computadora, siguen existiendo dificultades de robustez y generalización en condiciones reales.

Fundamentos teóricos

Dentro de:

Visión por computadora → desafíos actuales

Puedes hablar de:

oclusión;
iluminación;
generalización;
robustez.
Justificación

También es útil.

# PDF 27

El artículo es una revisión de cómo se han utilizado Machine Learning (ML) y Deep Learning (DL) en diferentes áreas, qué algoritmos se emplean y qué métricas se utilizan para evaluarlos.

La Figura 1 de la página 2 lo representa muy bien:

Inteligencia Artificial


└── Machine Learning


　　└── Deep Learning


El artículo clasifica las técnicas de ML en cuatro grandes grupos.

La podemos usar para la tesis por el Aprendizaje supervisado

Porque necesitas enseñarle explícitamente al detector:

“Esto es un arma y está aquí.”


### ¿Y dónde entra Transfer Learning?

Transfer Learning no es una quinta categoría equivalente a supervisado/no supervisado.

P27 explica que técnicas modernas se han combinado con arquitecturas de Deep Learning, incluyendo Transfer Learning y adversarial learning.


Entonces perfectamente puedes tener:

Aprendizaje supervisado + Transfer Learning

Por ejemplo:

Modelo preentrenado

yolov8n.pt

↓

ya posee conocimiento previo

↓

Tu dataset etiquetado de armas

↓

Fine-tuning

↓

best.pt

↓

Detector especializado en armas

# PDF 32


El dataset que nos puede ayudar de este pdf es el que se encuentra en descrito en el mismo.

La herramienta de codigo abierto para aumentar el dataset es la herramienta de código abierto LabelImg.

Las limitaciones que nos pueden afectar son parecidas a estas ya que solo vamos a colocar dos tipos de armas que son pistolas y armas blancas, por lo que el dataset no es tan grande y puede afectar a la hora de entrenar el modelo.

El pdf nos habla tambien del la oclusion y la iluminacion, que son factores que pueden afectar a la hora de entrenar el modelo y a la hora de probarlo en un escenario real.

- P32 señala explícitamente que en las imágenes de CCTV las armas pueden encontrarse lejos de la cámara, ser poco visibles y presentar pocas características aprovechables debido a su reducido tamaño.
- Además, al analizar el dataset Mock Attack, encontraron armas parcial o completamente ocultas en muchos fotogramas debido a la distancia respecto a la cámara y al pequeño tamaño del objeto.


Eso se relaciona directamente con lo que has venido escribiendo sobre:

distancia + oclusión + tamaño reducido + condiciones reales de CCTV.


## Algo importantísimo: One-stage vs Two-stage

P32 también te sirve para explicar los dos grandes enfoques de detección.

# One-stage

Los autores señalan que los detectores de una etapa priorizan la velocidad frente a la precisión y predicen simultáneamente:


Bounding box + clase.

Entre los ejemplos mencionan:

- SSD
- YOLO y sus variantes.

Imagen
   ↓

Detector
   ↓

Clase + Bounding Box


# Two-stage

Los detectores basados en regiones primero generan regiones donde podría existir un objeto y posteriormente realizan la clasificación y refinamiento de su posición.

P32 menciona:

R-CNN
Fast R-CNN
Faster R-CNN.


Imagen
   ↓

Buscar regiones candidatas
   ↓

Clasificar regiones
   ↓

Bounding Box + Clase

**Para mi el muy viable usar un modelo ya entrenado en la deteccion de objetos como lo es yolov8-deteccion de objetos**


# Arquitecturas probadas realmente

Los modelos procedían del TensorFlow Model Zoo

| Arquitectura                         | Tipo aproximado |
| ------------------------------------ | --------------- |
| **SSD MobileNet V2**                 | One-stage       |
| **EfficientDet D0**                  | One-stage       |
| **Faster R-CNN Inception ResNet V2** | Two-stage       |

Además utilizaron modelos preentrenados y mencionan explícitamente el enfoque de Transfer Learning con ImageNet y COCO.


## PDF muestra tambien como grabaron el dataset de armas


Nos sirve para crear nuestro propio dataset de armas, ya que nos muestra como grabaron el dataset de armas y como lo etiquetaron.


Ellos usaron las cámaras CCTV Hikvision que capturaban video Full HD:

1920 × 1080 a 30 FPS.

Las cámaras fueron instaladas aproximadamente a 2,8 metros de altura y con una inclinación hacia abajo de unos 30–35°.

Además diseñaron diferentes trayectorias:

- izquierda → derecha;
- arriba → abajo;
- diagonal
- movimiento en espiral.

La finalidad era generar diferentes ángulos de visualización del arma respecto de las cámaras.

Esto da una idea metodológica muy buena para la tesis que no solo se limite a grabar armas desde un solo ángulo, sino que se generen diferentes trayectorias y ángulos de visualización para enriquecer el dataset y mejorar la capacidad de generalización del modelo entrenado.

Como tambien el ambiente de grabacion, ya que ellos grabaron en exteriores, interiores, con diferentes condiciones de iluminación y con diferentes fondos. Esto es muy importante para que el modelo pueda generalizar correctamente y no se vea afectado por el fondo o la iluminación del escenario.


## IMAGE TILING

Los autores detectaron que al reducir una imagen CCTV completa para introducirla al modelo, el arma podía quedar demasiado pequeña y perderse entre el resto de la imagen. Por ello, optaron por dividir la imagen en mosaicos (tiling) y procesar cada uno de ellos por separado.



### ¿Por qué ayuda el tiling?

Es decir, la proporción relativa del arma respecto a la imagen aumentó cuatro veces.

Esto podría convertirse incluso en un experimento adicional.

esto podría convertirse incluso en un experimento adicional y medir mAP + Precision + Recall + FPS/latencia pero como dice los autores esto puede afectar a la velocidad de inferencia y a la latencia, por lo que habría que medirlo también ya que nosotros queremos un detector que funcione en tiempo real y no solo que sea preciso, por lo que necesitamos tener equilibrio entre precisión y velocidad.

# PDF 33


Los autores explican que, aunque arquitecturas como Faster R-CNN y YOLO han avanzado considerablemente, existen limitaciones para detectar armas en videovigilancia.


Particularmente mencionan:

objetos pequeños + oclusión + condiciones de iluminación variables.

También señalan que Faster R-CNN puede ofrecer alta precisión pero con mayor tiempo de inferencia, mientras que arquitecturas YOLO son más rápidas pero pueden presentar dificultades con objetos pequeños y oclusiones.


Explica cómo evolucionaron los detectores de una etapa.

YOLO original

Predice simultáneamente:

Bounding boxes + probabilidades de clase.

El artículo señala que el YOLO original alcanzaba hasta 45 FPS, pero tenía problemas con objetos pequeños y eso con las demas versiones de YOLO.

P33 sí habla específicamente de YOLOv8

Esto te interesa muchísimo porque tú actualmente estás experimentando con YOLOv8.

El artículo señala que YOLOv8 adopta una arquitectura anchorless, eliminando las anchor boxes predefinidas para adaptarse mejor a objetos de distintos tamaños y proporciones, buscando mejorar precisión y eficiencia.
 

**Pero Su comparación moderna utiliza YOLOv10**

Tambien uso algo que es llamdo BiFPN NO fue claramente mejor en todo 

En detección de objetos pequeños obtuvieron:

| Modelo                 |  AP50:95 |     AP50 | AP pequeños |
| ---------------------- | -------: | -------: | ----------: |
| RT-DETR R18A           |     28.5 |     58.6 |        21.3 |
| RT-DETR R18B           |     82.2 |     98.8 |        79.5 |
| **RT-DETR V2 R18**     | **94.8** | **98.6** |        97.0 |
| RT-DETR V2 R18 + BiFPN |     94.6 |     98.5 |    **97.7** |


Mira esto:

BiFPN mejoró:

AP pequeños: 97.0 → 97.7

Pero el AP50:95:

94.8 → 94.6

bajó ligeramente.

Los propios autores reconocen posteriormente que BiFPN no superó al RT-DETRv2 estándar en Average Precision general.


# PDF 34

El probelma que plantea es que los sistemas de detección de armas han sido ampliamente estudiados, pero existe menor atención sobre la detección en escenarios nocturnos o con poca iluminación.


Para resolverlo proponen:

YOLOv7-DarkVision

que básicamente combina:

YOLOv7 + algoritmo de mejora de imágenes oscuras.

Además, construyeron un dataset de 15.367 imágenes, utilizaron cinco videos oscuros para evaluar el sistema y reportaron una precisión de 95,50 % y F1-Score de 93,41 %.


## ¿Qué arquitectura utilizaron?

Utilizaron:

YOLOv7

El artículo señala algunas características de YOLOv7, incluyendo:

Model Scaling;
- E-ELAN;
- Trainable Bag of Freebies;
- reparameterized convolution;
- FPN;
- pérdidas para bounding box, objectness y clasificación.

El dataset que usaron esta pero con previa peticon a los autores para poder usarlo, ya que no es publico, pero nos puede servir de referencia para crear nuestro propio dataset de armas en condiciones de poca iluminación.

## Comparación de métodos

| Método                     | Ventaja                                        | Desventaja                                                            |
| -------------------------- | ---------------------------------------------- | --------------------------------------------------------------------- |
| Haar Cascades              | Simple                                         | TPR bajo                                                              |
| AAM + Harris               | Buena clasificación                            | Requiere punta visible; problemas con rotación                        |
| HIPD + FREAK               | Mejora segmentación                            | Falla con armas parciales/borrosas                                    |
| Faster R-CNN               | Buena precisión y objetos pequeños             | Costoso y lento                                                       |
| Faster R-CNN + autoencoder | Reduce falsos positivos                        | Mayor costo computacional                                             |
| EfficientDet               | Buen rendimiento                               | En el trabajo citado se limita a armas portadas                       |
| YOLOv4                     | Buena velocidad                                | Puede producir falsos negativos                                       |
| YOLOv5                     | Más rendimiento que SSD/RCNN en estudio citado | mAP relativamente bajo en ese experimento                             |
| **YOLOv7-DarkVision**      | Especializado en poca iluminación              | Añade preprocesamiento y fue evaluado específicamente en este dominio |

# PDF 35


El problema es aplicar detectores de objetos basados en CNN directamente a videovigilancia todavía produce un número elevado de falsos negativos en la detección de armas.


Los autores observan algo lógico:

si una persona lleva un arma, normalmente la sostiene con la mano.

WeDePE

Weapon Detection over Pose Estimation

### ¿Cómo funciona exactamente WeDePE?

Tiene cuatro pasos principales.

Paso 1 — Pose estimation

El frame entra a un modelo de estimación de pose humana.

Obtiene puntos del cuerpo como:

Cabeza
Hombro
Codo
Muñeca
Cadera
Rodilla


Paso 2 — Encontrar las manos

Utilizan principalmente:

codo + muñeca

para estimar dónde se encuentra la mano.

Después crean una región alrededor de ella.

Pero aquí aparece una innovación interesante:

Adaptive Pose Factor

No utilizan siempre un bounding box del mismo tamaño.

El tamaño de la región cambia dependiendo de la distancia aparente de la persona respecto de la cámara.

**El PDF proporciona un enlace al dataset.**


Los autores encontraron que, en promedio, el método Top-down reducía el frame rate aproximadamente 14.8 % respecto del detector individual, aunque obtenía una mejora general de rendimiento del 19.4 %.


# Lo más valioso del artículo son tres ideas.

Primero:

El tamaño reducido de las armas cuando una persona está lejos de la cámara puede incrementar los falsos negativos.

Segundo:

Reducir el área de búsqueda y aumentar visualmente las regiones relevantes puede mejorar la detección.

Tercero:

La evaluación de un detector de armas para videovigilancia no debería depender únicamente de mAP; los falsos negativos y, por tanto, Recall son especialmente importantes.


# PDF 36

Los autores identifican dificultades como:

arma pequeña + objetos similares + oclusión + baja resolución + poca iluminación + diferentes ángulos + necesidad de procesar en tiempo real.

Para detectar correctamente armas en escenarios CCTV reales, los datos de entrenamiento deben parecerse a las condiciones que aparecerán durante la utilización real del sistema.


Los autores sostienen precisamente que entrenar únicamente con imágenes de alta calidad no permite obtener adecuadamente los resultados buscados en condiciones reales, y por ello construyeron un dataset orientado específicamente al escenario CCTV.

Ellos experimenta con clasificación y después pasa a detección de objetos.

Clasificación

Utilizaron:

VGG16
InceptionV3
Inception-ResNetV2
Detección de objetos

Utilizaron:

SSD-MobileNetV1
YOLOv3
Faster R-CNN-Inception-ResNetV2
YOLOv4

El motivo de cambiar de clasificación a detección fue fundamentalmente que los modelos de clasificación presentaban pocos FPS para una aplicación en tiempo real. Entonces buscaron mejorar simultáneamente precisión, localización y velocidad mediante detectores de objetos.

## Clasificación ≠ detección

También explica una diferencia que tienes que tener clarísima.


Una clasificación podría hacer:

IMAGEN
   ↓
CNN
   ↓
"Pistola: 98%"


Pero no necesariamente indica dónde está.


La detección hace:

IMAGEN
   ↓
Detector
   ↓

┌────────────────────────────┐
│                            │
│       Persona              │
│          \                 │
│           \ [PISTOLA 98%]  │
│             ┌─────┐        │
│             │ 🔫  │        │
│             └─────┘        │
└────────────────────────────┘


Es decir, obtienes:

clase + probabilidad + bounding box/localización.

los detectores de objetos reducen este problema. El artículo explica además que YOLO divide conceptualmente la imagen en una cuadrícula y predice simultáneamente probabilidades y bounding boxes y explica por qué los autores terminaron inclinándose hacia YOLO

## Dataset 1

1.732 imágenes.

Fue el dataset inicial.

El problema fue muy interesante: muchas imágenes tenían fondos blancos o similares, provocando que el modelo empezara a aprender características del fondo en vez de generalizar correctamente.

Cuando lo llevaban al escenario real, donde el fondo cambia, aparecían problemas.

Esto es una advertencia importantísima para TU dataset:

No basta con tener muchas fotografías de pistolas. Necesitas diversidad de escenarios y fondos.


## Dataset 2


Después construyeron otro dataset de:

5.254 imágenes

con:

3.000 de pistola;
2.254 de no-pistola.

Los modelos de clasificación obtuvieron resultados razonables, pero seguía existiendo un problema:

FPS

Eran demasiado lentos para construir un detector de armas realmente orientado a tiempo real.

Así que tuvieron que cambiar nuevamente la estrategia.

## Dataset 3

Finalmente construyeron un dataset de:

8.327 imágenes

orientado específicamente a escenarios de detección en tiempo real.

Incluyeron:

imágenes extraídas de videos de robos;
imágenes propias con personas sosteniendo armas;
diferentes escenarios;
fondos oscuros;
baja resolución;
imágenes procesadas con filtros;
data augmentation.

Esto es MUY parecido a lo que yo consideraría para tu futuro dataset:

DATASET DE TU TESIS

Imágenes de armas
       +
Frames CCTV
       +
Diferentes distancias
       +
Diferentes ángulos
       +
Diferentes iluminaciones
       +
Oclusión
       +
Fondos complejos
       +
Objetos pequeños
       ↓
ENTRENAMIENTO

## OCUPAR EL DATASET 3 

# Algo que tener en cuenta es una categoria "Not-Pistol" para disminuir False Positives (FP) y False Negatives (FN).




## COSAS QUE PODRIAMOS APORTAR A LA TESIS

En todos los pdfs que hemos revisado, los autores han utilizado modelos preentrenados y han hecho fine-tuning con sus datasets de armas. Esto es algo que podemos replicar en nuestra tesis, pero tambien en todos tienen el problema de que las armas son demasiado pequeñas y no se ven bien en la imagen, por lo que nosotros podemos aportar a la tesis el uso del nuevo modelo de yolo26 pero no basta con solo decir hago con yolo26, sino que podemos aportar a la tesis comparando con los modelos yolo8 y yolo11 para saber si el nuevo modelo de yolo26 realmente mejora la detección de armas en CCTV o si por el contrario no hay diferencia significativa entre los modelos yolo8, yolo11 y yolo26.


