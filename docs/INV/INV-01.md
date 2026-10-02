# INVESTIGACIÓN

Esta investigación se centro en elegir un modelo para el reconocimiento de imágenes basado en Machine learning para la Detección de Armas en Tiempo Real en Entornos de Videovigilancia por lo cual se realizó un estudio de los modelos más utilizados en una lectura de articulos y papers de investigación, así como también se realizó un estudio de los modelos más utilizados en la actualidad para la detección de objetos en tiempo real.


--- 

Tras la lectura de nuestro estudio de investigación, en el PDF 21 nos dice que entrenar modelos de Deep Learning desde cero suele requerir muchos datos etiquetados, tiempo y capacidad de procesamiento y que el Deep Transfer Learning (DTL) intenta reducir esos requisitos reutilizando el conocimiento adquirido previamente por otro modelo pero puede sufrir *catastrophic forgetting*; depende de qué tan relacionados estén origen y destino por lo que se recomienda usar modelos preentrenados en lugar de entrenar desde cero.

Durante la lectura del PDF 22, se encontró que también un problema que se preseta es que los modelos modernos pueden alcanzar una precisión muy alta, pero eso no significa que sean adecuados para una aplicación real.

Ya que un modelo puede detectar muy bien y, al mismo tiempo, ser:

- demasiado lento;
- demasiado pesado;
- consumir demasiada memoria;
- necesitar hardware potente;
- tener demasiada latencia para funcionar en tiempo real.

Por lo que nos da diferentes estrategias que nos permiten elegir el modelo más adecuado para nuestra aplicación, considerando la precisión, velocidad, tamaño y consumo de recursos.

| Estrategia                 | ¿Qué busca?                                               | Ventaja                                    | Desventaja                                        
| -------------------------- | --------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------- |
| **Backbone ligero**        | Extraer características usando menos cómputo              | Menor latencia y consumo                   | Puede perder capacidad respecto a modelos grandes |                    |
| **Redes dinámicas**        | Usar diferente cantidad de cómputo según la imagen        | Evita procesamiento innecesario            | Mayor complejidad                                 |                      |
| **Detector eficiente**     | Diseñar específicamente la detección para ser rápida      | Ideal para tiempo real                     | Puede existir compromiso precisión/velocidad      |                   |
| **Pruning**                | Eliminar partes poco importantes del modelo               | Reduce tamaño y operaciones                | Puede disminuir precisión                         |                     |
| **Quantization**           | Reducir precisión numérica de los pesos/operaciones       | Reduce memoria y puede acelerar inferencia | Puede perder algo de precisión                    |
| **Knowledge Distillation** | Transferir conocimiento de un modelo grande a uno pequeño | Modelo pequeño con buen rendimiento        | Entrenamiento más complejo                        | |
| **Optimización hardware**  | Adaptar modelo y ejecución al dispositivo                 | Mejora velocidad real                      | Depende del hardware utilizado                    |              |

---

Algo que nos habla tambien es nuestra lectura en el PDF 22 y 32, es que existe el Two-stage y el One-stage, que son dos tipos de modelos de detección de objetos. Los modelos Two-stage primero generan propuestas de regiones y luego clasifican esas regiones, mientras que los modelos One-stage realizan la detección y clasificación en un solo paso.

Esto es importante ya que los modelos Two-stage suelen ser más precisos pero más lentos, mientras que los modelos One-stage son más rápidos pero pueden sacrificar algo de precisión. Por lo tanto, para aplicaciones en tiempo real, los modelos One-stage suelen ser preferidos debido a su velocidad pero se debe tener en cuenta la precisión que se necesita para la aplicación específica.


Por lo tanto que se puede concluir lo siguiente:

## Two-stage: Faster R-CNN

El funcionamiento conceptual es:

Imagen → buscar regiones candidatas → analizar regiones → clasificar/localizar → detección

R-CNN inició este paradigma y posteriormente aparecieron Fast R-CNN y Faster R-CNN. El PDF 22 explica que Faster R-CNN incorpora una Region Proposal Network para generar las propuestas de objetos de forma más eficiente.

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


Por lo tanto, el flujo de trabajo conceptual es:

Imagen → detección

El artículo explica que los detectores one-stage producen directamente los resultados de detección en un único paso, consiguiendo una inferencia considerablemente más rápida manteniendo una precisión razonable.

### YOLO

El artículo explica que YOLO divide la imagen en regiones y predice simultáneamente los bounding boxes y las clases. También señala que las versiones posteriores han buscado mejorar localización y clasificación sin perjudicar la velocidad práctica, por lo que se comparara los modelos actuales y anteriores de YOLO para ver cuál es el más adecuado para la aplicación de detección de armas en tiempo real.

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
| Videovigilancia                     | Posible                      | Buena opción      | **Muy buena candidata**    





Pero nuestro problema no es solo la detección de armas en camaras de vigilancia en tiempo real, sino que también en el PDF 25, 32 y 36 se describe el problema de la detección de las mismas con Oclusiones + variaciones de iluminación + situaciones ambiguas + problemas de robustez/generalización. Por lo que se debe tener en cuenta que el modelo elegido debe ser robusto y generalizable a diferentes condiciones de iluminación, oclusiones y situaciones ambiguas. Por lo cual nuestro modelo debe ser rápido, preciso y robusto para la detección de armas en tiempo real y buscar nuevos modelos preentrenados que puedan ser más robustos y generalizables a diferentes condiciones de iluminación, oclusiones y situaciones ambiguas.


Tambien los autores nos hablan de dos escenarios que deben ser considerados para la detección de armas en tiempo real:


**ENTRENAMIENTO**

Persona cerca + arma claramente visible + buena iluminación + cámara frontal === IDENTIFICA LA ARMA CON YOLO



**VIDEOVIGILANCIA REAL**

Persona lejos + Arma pequeña + Poca iluminación + Arma parcialmente tapada + Ángulo diferente === ?? NO LOGRA IDENTIFICAR LA ARMACON YOLO


# Oclusión

La oclusión como uno de los problemas que siguen afectando a los modelos actuales.

En nuestra caso sería, por ejemplo:

Arma totalmente visible

relativamente fácil.

## Frente a:

Arma parcialmente visible

Eso puede dificultar que el modelo extraiga suficientes características para identificarla correctamente.

Por tanto, el PDF 25 es una fuente apropiada para justificar por qué la oclusión debe considerarse una condición desafiante en tu evaluación.

# Iluminación

También menciona específicamente las variaciones en las condiciones de iluminación como dificultad para los modelos de visión por computadora.

contraste → reducción de ruido → histogramas → mejora de imagen


# Experimentos con Nuestro Módelo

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


Para crear nuestro dataset de entrenamiento, se pueden usar imágenes de armas en diferentes condiciones de iluminación, oclusión y ángulos. Además, en el PDF 32 nos indica podemos usar una herramienta de codigo abierto para aumentar el dataset es la herramienta de código abierto LabelImg. 



En el PDF 32 nos indica como crearon un dataset de entrenamiento para la detección de armas en tiempo real, ya que nos sirve para crear nuestro propio dataset de armas, por lo que nos muestra como grabaron el dataset de armas y como lo etiquetaron. 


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

Durante la lectura en el PDF 34 nos indica que los sistemas de detección de armas han sido ampliamente estudiados, pero existe menor atención sobre la detección en escenarios nocturnos o con poca iluminación, durante estos años se han desarrollado diferentes técnicas de detección de armas, pero la mayoría de ellas se centran en escenarios diurnos o con buena iluminación. Por lo que es importante considerar la detección de armas en escenarios nocturnos o con poca iluminación, ya que esto puede ser un desafío adicional para los modelos de detección de armas.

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

El dataset que usaron esta pero con previa peticion a los autores para poder usarlo, ya que no es publico, pero nos puede servir de referencia para crear nuestro propio dataset de armas en condiciones de poca iluminación.

Por lo que se realizo una comparacion de los métodos como lo son: 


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

Pero continuando nuestra lectura en el PDF 35 nos encontramos con otro problema que debemos considerar, la cual es el número de falsos negativos y falsos positivos en la detección de armas.


Los autores observan algo lógico que es si una persona lleva un arma, normalmente la sostiene con la mano.

**WeDePE** - Weapon Detection over Pose Estimation

### ¿Cómo funciona exactamente WeDePE?

Tiene cuatro pasos principales.

## Paso 1 — Pose estimation

El frame entra a un modelo de estimación de pose humana.

Obtiene puntos del cuerpo como:

- Cabeza
- Hombro
- Codo
- Muñeca
- Cadera
- Rodilla



## Paso 2 — Encontrar las manos

Utilizan principalmente:

codo + muñeca para estimar dónde se encuentra la mano.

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

---

# Conclusiones 

Durante la investigación se encontró que los modelos de detección de objetos One-stage y preentrenados son más adecuados para aplicaciones en tiempo real debido a su velocidad, mientras que los modelos Two-stage pueden ofrecer mayor precisión pero a costa de la velocidad. Además, se identificaron desafíos adicionales como la oclusión, variaciones de iluminación y situaciones ambiguas que deben ser considerados al elegir un modelo para la detección de armas en entornos de videovigilancia. Se concluye que el modelo elegido debe ser rápido, preciso y robusto, y se recomienda explorar modelos preentrenados que puedan generalizarse a diferentes condiciones.

Los problemas de falsos positivos y falsos negativos también son críticos, especialmente en aplicaciones de seguridad, donde la precisión y la confiabilidad son esenciales. Se sugiere que la evaluación de los modelos no solo se base en métricas tradicionales como mAP, sino también en el análisis de falsos negativos y recall para garantizar una detección efectiva de armas en tiempo real.

Los escenarios de entrenamiento y videovigilancia real presentan diferentes desafíos, y se recomienda crear datasets de entrenamiento que incluyan variaciones en iluminación, oclusión y ángulos de visualización para mejorar la capacidad de generalización del modelo. Además, se destaca la importancia de considerar la detección de armas en condiciones de poca iluminación y la posibilidad de utilizar técnicas como YOLOv7-DarkVision para abordar este desafío.


