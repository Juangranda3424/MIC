# Procesos de proyecto: Limpieza de datos

LInk de datasts objetenidos

## Objetivos

Antes de entrenar el modelo es importante realizar un proceso de limpieza para asegurar que los datos sean consistentes, precisos y estén en un formato adecuado para el análisis. La limpieza de datos ayuda a mejorar la calidad del modelo y a reducir errores durante el entrenamiento.

En primer lugar es importante identificar con que datos se va a trabajar, en este estudio se tomo como apoyo a personas con su consentimiento ayudaron a poder tomar mas tomas que complementes los datos que se recolectó de internet.

En base al estudio realizado de los trabajos revisados se toman como referencia entre 3250 imágenes (Lamas et al., 2022,P34) y 15 367 imágenes (Yadav et al., 2024, P34)., con una media cercana a los 7000 y según la guía de ultralytics para una meta de producción, la lista de preparación del conjunto de datos sugiere como referencia 1.500 imágenes y 10.000 instancias etiquetadas por clase; no es un requisito obligatorio pero se puede tomar como punto de partida.Otro aspecto a tomar en cuenta y tiene mas peso para que el entrenamiento sea mas preciso es justamente la varianza de imágenes,la variedad de entornos y bajo diferentes condiciones ayudan al modelo a poder adaptarse a mas casos dentro del entorno de prueba.

## Paso 1: Inventario

## Clasificación de videos por entorno

Antes de limpiar cada fotograma se debe hacer un inventario de todos los videos.Para cada video es importante registrar las condiciones en la que se tomaron tales como el lugar, iluminación, cámara, tipo de escena, persona y toma. Se reúnen todos estos datos en un documento único, para que así se tenga referencia de cada fotograma y etiqueta, sobre todo poder para poder repartir los datos por grupos.
En la detección submarina Folkman et al. (2025) señalan que dividir al azar los fotogramas de una misma grabación entre el entrenamiento y las prueba puede sobrestimar la precisión, ya que las condiciones de captura cambian con el tiempo y el lugar.Por eso proponen dividir por dominios, es decir por grupos de imágenes que compartan condiciones de capturas.El dataset UCLM sigue el mismo criterio, pues recomienda ubicaciones distintas para entrenar y para probar, con la finalidad de detectar el sobreajuste a lugares específico(Ruiz-Santaquiteria et al., 2024).
<<
El perfilado, por su parte, mide el entorno de adquisición, una de las cuatro dimensiones de calidad de un dataset que proponen Zhu et al. (2026) para detección industrial, junto con la calidad de imagen, la escala y la anotación. Por ejemplo, el brillo medio de cada video permite contrastar la etiqueta de iluminación con una medición, de forma análoga a su índice de estabilidad de iluminación (Zhu et al., 2026, p. 7)
>>

Como punto de partida para la limpieza de datos se opto por clasificar los videos según  diferentes condiciones de captura. Se sigue el mismo esquema de datasets de UCLM, que identifica cada video por cámara,ubicación y sujeto(Ruiz-Santaquiteria et al., 2024)

Se tomaron 4 lugares diferentes del campus universitario: una entrada o pasillo, un patio, un área verde y un parqueadero; lugares que simulen en su mayoría los entornos donde estarán instaladas las cámaras. En un conjunto garbado con las cámaras CCTV e una universidad durante un ataque simulado , Salazar González et al. (2023) reportan 14,6 AP frente a 68,3 AP en el dataset de Olmos et al. Asocian esa caída a dificultades ausentes en otros datasets, como distancias mayores a 7 m, poses del arma, oclusiones y cambios de luz.

Respecto a las condiciones exteriores, las grabaciones propias se realizan solo de día; las escenas nocturnas quedan fuera y se declaran como limitación. Los datasets de armas existentes varían poco en estas condiciones, UCLM solo distingue dos niveles de brillo y declara que no se contemplaron otras condiciones experimentales (Ruiz-Santaquiteria et al., 2024).ACF se grabó de día, con clima soleado y nublado, y sus autores advierten que la detección puede fallar en otros entornos (Hnoohom et al., 2022) y como parte de otras investigaciones se firma que la detección de armas en escenas nocturnas u oscuras ha recibido poca atención (Yadav et al., 2024).

Como complemento de los datasets públicos, las grabaciones propias incorporan nuevos lugares, cuchillos y objetos no peligrosos.

Para la toma de datos se usan dos teléfonos celulares, uno por persona, montados como cámara fija para simular una cámara de videovigilancia: entre 2,5 y 3 m de altura, con inclinación descendente de 30–35°, encuadre fijo durante todo el lugar, resolución de 1920×1080 a 30 fps y compresión H.264. Las características que siguen corresponden a las cámaras del sistema en funcionamiento.
Dentro de las caractiristicas dels sitema se buscó cámaras de videovigilancia de uso doméstico con resolución de 2 MP (1920×1080), lente de 4 mm, entre 15 y 30 fps, compresión H.264 y visión nocturna infrarroja. El video se obtiene en tiempo real mediante RTSP en la red local. Las cámaras se instalan entre 2,5 y 3 m de altura con inclinación descendente de 30–35°. Quedan fuera del alcance las cámaras que solo transmiten por la nube del fabricante, las cámaras térmicas y las PTZ en movimiento.


Tipos de escena y participantes. Se definieron cuatro tipos de escena según lo que porta la persona: pistola, cuchillo, objeto no peligroso y sin objeto. Los objetos no peligrosos buscan reducir los falsos positivos con objetos que se parecen a un arma. Bhatti et al. (2021) incluyeron teléfonos celulares, billeteras, detectores de metales y palos selfi como objetos de confusión en la clase “no pistola”. Participan dos personas y cada una graba sola dos lugares, de día. En cada toma la persona camina desde lejos (10–12 m) hasta cerca (3–4 m) con el objeto visible al menos 5 s. Todo esto da lugar a 112 videos, uno por toma (24 de pistola, 36 de cuchillo, 48 de objeto no peligroso y 4 sin objeto), a lo largo de [N] días.

La cantidad de tomas se definió según lo que falta en los datasets públicos. Se extraen 2 fotogramas por segundo y el objeto es visible al menos 5 s, por lo que cada toma aporta como mínimo unas 10 instancias. Después de excluir las armas largas, Mock Attack conserva 12 cajas de cuchillo en validación y 24 en prueba, y UCLM no tiene cuchillos; por eso se graban 12 tomas de cuchillo para cada uno de esos conjuntos, que suman unas 120 instancias por conjunto. Para los objetos no peligrosos se fijó un mínimo por objeto de 30 instancias en entrenamiento y 10 en validación y en prueba. Estos valores son un criterio del equipo y no un umbral publicado.

| Conjunto | Lugares | Persona | Pistola | Cuchillo | Objeto no peligroso | Sin objeto | Total |
|---|---|---|---|---|---|---|---|
| Entrenamiento | P001, P002 | V01 | 12 | 12 | 30 | 2 | 56 |
| Validación | P003 | V02 | 6 | 12 | 9 | 1 | 28 |
| Prueba | P004 | V02 | 6 | 12 | 9 | 1 | 28 |

Escenarios

Con lo anterior, los escenarios de grabación son los cuatro lugares del campus universitario (entrada o pasillo, patio, área verde y parqueadero), todos con iluminación diurna.

Para los casos que las grabaciones propias no cubren, se incorpora el dataset Firearm-related action recognition and object detection dataset for video surveillance systems (UCLM) (Ruiz-Santaquiteria et al., 2024), disponible en Mendeley Data (Ruiz-Santaquiteria et al., 2023). El objetivo es ampliar la variedad de entornos. Según sus autores, el conjunto de datos cuenta con las siguientes condiciones:

398 videos de una sola persona, de unos 9 s (≈250 fotogramas) cada uno: 141 con pistola (Handgun), 139 con arma larga (Machine_Gun) y 118 sin arma (No_Gun). Los 139 videos con arma larga se excluyen, porque el alcance se limita a armas cortas y cuchillos, por lo que quedan 259 videos, de los cuales 258 están en el registro (manifest) y se reparten como muestra la tabla de partición.
4 sujetos (V1–V4), 2 niveles de brillo (HB y LB), 2 cámaras (C1, IP PTZ HiWatch de 640×480 a 25 FPS; C2, teléfonos de 1920×1080 a 30 FPS) y 5 ubicaciones de cámara (P1–P5) en la Universidad de Castilla-La Mancha, España.
Cuadros delimitadores anotados manualmente por un experto en formato COCO-JSON (la categoría No_Gun no tiene anotaciones). Los rostros están anonimizados con un filtro gaussiano, lo que afecta los puntos de la cabeza pero casi no altera hombros, codos ni muñecas.
Ninguna otra condición experimental además del brillo. Los autores reconocen un posible sesgo, porque el conjunto se centra en acciones con armas de fuego en escuelas.

Las grabaciones propias y UCLM se combinan para el entrenamiento. UCLM aporta ubicaciones, cámaras y sujetos adicionales, y las grabaciones propias añaden cuchillos y objetos no peligrosos, que UCLM no tiene etiquetados. La partición entre entrenamiento y prueba se hará por lugar y por persona: una persona graba los lugares de entrenamiento y la otra los de validación y prueba, siguiendo la recomendación de UCLM de probar en ubicaciones no vistas (Ruiz-Santaquiteria et al., 2024) y el criterio de dividir por dominios (Folkman et al., 2025).



## Clases del modelo

Todos los datasets se unifican en las mismas cuatro categorías, que corresponden a los tipos de escena definidos para las grabaciones propias. La clase de arma de fuego comprende solo armas cortas; las armas largas quedan fuera del alcance y se excluyen de los datasets públicos.

| Categoría | Qué incluye | Cómo se representa en YOLO |
|---|---|---|
| `arma_de_fuego` | Arma de fuego corta: pistola y revólver | Clase 0, con caja delimitadora |
| `cuchillo` | Cuchillos y armas blancas | Clase 1, con caja delimitadora |
| `objeto_no_peligroso` | Objetos que pueden confundirse con un arma (lista cerrada en "Definición de clases y etiquetado") | Clase 2, con caja delimitadora |
| `sin_objeto` | Persona o escena sin ningún objeto de interés | Sin clase: imagen sin etiquetas (negativo) |

`sin_objeto` no es una clase del detector, porque no hay ningún objeto que encerrar en una caja. Estas imágenes se incluyen con un archivo de etiquetas vacío y enseñan al modelo a no generar detecciones cuando no hay un arma.

### Correspondencia con las clases de cada dataset

| Dataset | Clase original | Categoría unificada |
|---|---|---|
| UCLM | `Handgun` | `arma_de_fuego` |
| UCLM | `Machine_Gun` | Excluida (arma larga): se descarta el video completo |
| UCLM | `No_Gun` | `sin_objeto` |
| Mock Attack | `Handgun` | `arma_de_fuego` |
| Mock Attack | `Short_rifle` | Excluida (arma larga): se descarta toda imagen que la contenga |
| Mock Attack | `Knife` | `cuchillo` |
| Mock Attack | Imagen sin objetos | `sin_objeto` |

## Definición de clases y etiquetado

Se definieron tres clases: arma de fuego, cuchillo y objeto no peligroso. La clase arma de fuego agrupa pistolas y revólveres; el subtipo original se conservó como metadato para evaluar el desempeño por tipo de arma. La clase objeto no peligroso no comprende cualquier objeto distinto de un arma, sino una lista cerrada de objetos que, por su forma o por la manera en que se sostienen, pueden confundirse con un arma (ver tabla siguiente). Este criterio sigue el enfoque de objetos de confusión de Bhatti et al. (2021) y el de objetos pequeños que se manipulan de forma similar de Pérez-Hernández et al. (2020). Los objetos que no pertenecen a ninguna de las tres clases no se etiquetaron, por lo que el modelo los trata como fondo.

| Objeto | Se confunde con | Preanotación (YOLO COCO / YOLOE; SAM 3 si YOLOE no alcanza el umbral) | Instancias |
|---|---|---|---|
| Celular | Arma corta | YOLO (COCO) | |
| Billetera | Arma corta | YOLOE | |
| Llaves | Arma corta | YOLOE | |
| Botella | Arma corta | YOLO (COCO) | |
| Control remoto | Arma corta | YOLO (COCO) | |
| Linterna | Arma corta | YOLOE | |
| Tarjeta | Arma corta | YOLOE | |
| Secador | Arma corta | YOLO (COCO) | |
| Taladro | Arma corta | YOLOE | |
| Billete | Arma corta | YOLOE | |

De acuerdo con Ultralytics (s. f.-a), "todas las instancias de todas las clases en todas las imágenes deben estar etiquetadas", por lo que cada imagen se anotó de forma completa: se etiquetó toda instancia de un objeto de la lista presente en la imagen, esté o no en manos de una persona. Además, se incorporó un ___ % de imágenes de fondo, dentro del rango de 0 a 10 % recomendado por la misma guía. Estas imágenes son escenas reales sin ninguna instancia de las tres clases, se incluyen sin etiquetas y su función es reducir los falsos positivos.

> **Pendiente:** completar el porcentaje de imágenes de fondo cuando el dataset esté completo. Verificar que quede dentro del rango de 0 a 10 %; con el split actual, `sin_objeto` representa cerca del 32 % de los videos de entrenamiento.

Para reducir el trabajo manual, las instancias de objeto no peligroso se preanotaron de forma automática. Los objetos presentes en COCO se detectaron con un modelo YOLO preentrenado en ese conjunto y se reasignaron a la clase objeto no peligroso. Los objetos ausentes de COCO se detectaron con YOLOE, un modelo de vocabulario abierto guiado por texto (Wang et al., 2025), usando como indicación el nombre de cada objeto de la lista. Para cada objeto se revisó manualmente una muestra de 50 imágenes; cuando YOLOE detectó menos del 50 % de las instancias presentes, ese objeto se preanotó con SAM 3 (Carion et al., 2025), con la misma indicación de texto, y sus máscaras se convirtieron en cajas delimitadoras. Todas las preanotaciones se revisaron manualmente antes del entrenamiento. Las instancias de arma de fuego y cuchillo provienen de los conjuntos públicos ya anotados y de las grabaciones propias, anotadas y revisadas manualmente.

Con las etiquetas unificadas, el modelo se entrenó mediante ajuste fino a partir de pesos de YOLO26 preentrenados en COCO (Ultralytics, s. f.-b). Para medir el aporte de la clase objeto no peligroso, se entrenó además un modelo de comparación con las mismas imágenes, en el que esos objetos se dejaron sin etiquetar, y ambos se evaluaron con el mismo conjunto de prueba.

> **Pendiente:** esta sección está redactada en pasado para la versión final. Antes de entregar, confirmar que cada paso descrito se realizó: preanotación con YOLOE y SAM 3, revisión manual, entrenamiento del modelo principal y del modelo de comparación sin la clase objeto no peligroso. Si un paso no se realizó, eliminar o corregir la frase.

## Nomenclatura de videos

Para las grabaciones propias se usa un nombre corto con identificadores estables: `<clase>_C<cámara>_P<lugar>_V<persona>_T<toma>.mp4`. Ejemplo: `AF_C01_P003_V02_T004.mp4`.

| Parte | Significado | Formato | Ejemplo |
|---|---|---|---|
| `clase` | Qué contiene el video | 2 o 3 letras | `AF` (arma de fuego), `CU` (cuchillo), `ONP` (objeto no peligroso), `SO` (sin objeto) |
| `C` | Cámara (dispositivo) | `C` + 2 dígitos | `C01` |
| `P` | Lugar (escena física) | `P` + 3 dígitos | `P003` |
| `V` | Persona que aparece | `V` + 2 dígitos | `V02` |
| `T` | Toma dentro de esa combinación | `T` + 3 dígitos | `T004` |

- Solo letras, números y guion bajo, sin espacios ni acentos.
- Un número nunca se reutiliza ni se reasigna.
- La iluminación no va en el nombre: se registra en el manifest (`environment`).
- El consentimiento no se registra por video: se declara de forma general para todas las grabaciones propias.
- Lugar y persona permiten dividir train y test por escena y evitar fuga de datos.

## Datos que se registran de cada video

Antes de extraer frames se registra una fila por video en el `manifest.csv` (etapa `s00_register`). Todo se calcula sobre el video, no sobre los frames.

| Dato | Significado | Objetivo |
|---|---|---|
| `video_id` | Identificador único del video | Referenciar el video en todas las etapas y reportes |
| `category` | Categoría unificada del video (`arma_de_fuego`, `cuchillo`, `objeto_no_peligroso`, `sin_objeto`) | Verificar que cada clase esté presente en train, val y test |
| `source_category` | Clase original del dataset o código del nombre (por ejemplo `Handgun` o `AF`) | Mantener la trazabilidad del mapeo a la categoría unificada |
| `rel_path` | Ruta relativa del archivo dentro del dataset | Localizar el video sin depender de rutas absolutas |
| `sha256` | Huella digital del contenido del archivo | Detectar videos duplicados y evitar que el mismo contenido caiga en dos splits |
| `camera_id` | Cámara usada (C1 PTZ IP, C2 celular) | Medir el sesgo por dispositivo y balancear tipos de cámara |
| `location_id` | Lugar o escena física (P1..P5) | Clave del split: una misma escena no puede estar en train y en test (evita fuga de datos) |
| `subject_id` | Persona que aparece (V1..V4) | Revisar el desbalance entre personas (V1 tiene 262 videos, V3 y V4 solo 25) |
| `source` | Origen del video (dataset público o grabación propia) | Mantener la trazabilidad de la procedencia |
| `license_or_consent` | Licencia del dataset público (por ejemplo `CC BY-NC 3.0`) o referencia al consentimiento de la grabación propia | Usar solo videos con permiso documentado; se asigna por ejecución con `--license` |
| `environment` | Condición de captura (iluminación) | Verificar variedad de condiciones, clave para que el modelo generalice |
| `has_label_json` | Indica si el video trae etiquetas COCO (`label.json`) | Separar videos ya etiquetados de los que solo traen video |
| `duplicate_of` | `video_id` del video idéntico, si existe | Excluir duplicados sin borrar el original |
| `fps` | Fotogramas por segundo (ffprobe) | Verificar el criterio `low_fps` |
| `width`, `height` | Resolución en píxeles (ffprobe) | Verificar el criterio `low_resolution` |
| `duration_s` | Duración en segundos (ffprobe) | Estimar cuántos fotogramas aporta cada video |
| `codec` | Códec del video (ffprobe) | Detectar formatos que puedan fallar al extraer fotogramas |
| `status` | Resultado de los criterios: `accepted`, `excluded` o `pending_label` | Decidir qué videos entran al entrenamiento |
| `exclusion_reason` | Código del primer criterio que falla, si el video se excluye | Saber por qué se excluyó cada video |

El primer paso es clasificar cada video segun los aparatados de interes, eso no va a ayudar a poder tomar decisiones a futuro con el entrenamiento del modelo.

## Criterios de aceptación y exclusión

Una vez registrado el manifest, cada video se evalúa contra los siguientes criterios. Estos criterios se aplican al video completo; la revisión de fotogramas individuales (desenfoque, duplicados cercanos) es una etapa posterior. Un video excluido no se borra: se marca en el manifest con `status = excluded` y el código de la regla en `exclusion_reason`, para mantener la trazabilidad.

Un video se acepta cuando cumple todos los criterios. Si incumple uno, se excluye con el código de la primera regla que falla.

| Código | Criterio | Se verifica con | Justificación |
|---|---|---|---|
| `unreadable` | El archivo debe abrirse con ffprobe y tener un flujo de video válido | Resultado de ffprobe en `s00_register` | Un video corrupto no permite extraer fotogramas |
| `duplicate` | El video no debe ser una copia exacta de otro | `duplicate_of` vacío | Un mismo contenido en dos splits produce fuga de datos |
| `unknown_category` | La clase debe corresponder a una de las cuatro categorías unificadas (ver "Clases del modelo") | `category` | Un video sin clase no se puede etiquetar ni balancear |
| `missing_metadata` | Cámara, lugar y persona deben estar identificados | `camera_id`, `location_id` y `subject_id` no vacíos | Sin lugar ni persona no se puede asignar el video a un split sin fuga |
| `low_resolution` | La resolución debe ser de al menos 640×480 | Ancho y alto de ffprobe | Es la resolución mínima del dataset UCLM (cámara C1); por debajo, el arma ocupa muy pocos píxeles |
| `low_fps` | La tasa de captura debe ser de al menos 15 fps | fps de ffprobe | Coincide con el mínimo definido para las cámaras del sistema |
| `missing_license` | El video debe tener una licencia o un consentimiento registrado | `license_or_consent` no vacío | Sin permiso documentado el video no puede usarse para entrenar ni publicarse; es la última regla para no alterar las prioridades anteriores |

Casos que no excluyen el video:

- Un video de `arma_de_fuego`, `cuchillo` u `objeto_no_peligroso` sin `label.json` no se excluye: se marca como `pending_label` y no entra al entrenamiento hasta tener sus anotaciones.
- Un video `sin_objeto` no necesita anotaciones de armas, porque es la clase negativa. Si en sus fotogramas aparece un objeto de la lista de objetos no peligrosos, ese objeto se etiqueta como `objeto_no_peligroso` (ver "Definición de clases y etiquetado").
- El desbalance entre personas o lugares no excluye videos; se corrige en la partición y el balanceo, no en esta etapa.

La etapa `s00_register` aplica estos criterios automáticamente en cada ejecución, incluidas las que registren videos nuevos, y escribe el resultado en las columnas `status` y `exclusion_reason` del manifest.

## Paso 2: Partición y congelamiento del test

La partición en entrenamiento, validación y prueba se decide antes de etiquetar. Si se hiciera después, las decisiones de etiquetado y de limpieza podrían usar información del conjunto de prueba y la métrica final quedaría inflada. Se divide por grupos y no por fotogramas, porque los fotogramas de una misma grabación comparten condiciones de captura y repartirlos entre conjuntos sobrestima la precisión (Folkman et al., 2025). El grupo es el lugar (`location_id`), siguiendo la recomendación de UCLM de probar en ubicaciones no vistas (Ruiz-Santaquiteria et al., 2024).

La etapa `split` asigna cada video aceptado al conjunto de su lugar y escribe `split_assignment.csv`. La asignación se guarda en `ml/data_cleaning/split/config/split_groups.json`, que se versiona en git.

| Conjunto | Lugares | Videos | Porcentaje | arma_de_fuego | sin_objeto |
|---|---|---|---|---|---|
| Entrenamiento | P1, P3, P5 | 190 | 73,6 % | 101 | 89 |
| Validación | P4 | 33 | 12,8 % | 19 | 14 |
| Prueba | P2 | 35 | 13,6 % | 20 | 15 |

Reglas:

- Un lugar pertenece a un solo conjunto. Los lugares nuevos de las grabaciones propias se asignan completos y de forma explícita en la configuración; si aparece un lugar sin asignar, la etapa se detiene.
- Cada clase presente en el manifest debe aparecer en los tres conjuntos.
- Un mismo archivo (mismo `sha256`) no puede estar en dos conjuntos.
- El conjunto de prueba queda congelado: la configuración guarda el identificador y el hash de sus 35 videos. Cualquier ejecución que produzca un test distinto se detiene. Para cambiarlo hay que descongelarlo de forma explícita, justificar el cambio y volver a congelarlo.

Limitaciones:

- La persona V1 aparece en los cinco lugares, por lo que con UCLM no es posible separar los conjuntos por persona además de por lugar.
- El conjunto de prueba solo contiene videos de la cámara C1; la cámara C2 solo está en entrenamiento.
- En las grabaciones propias solo participan dos personas, y persona, celular y conjunto quedan ligados (V01 y C01 en entrenamiento; V02 y C02 en validación y prueba).
- Las grabaciones propias se realizan solo de día, por lo que el desempeño en escenas nocturnas no se evalúa con datos propios.
- Los campos `session_date` y `event_windows` (momentos en que el arma es visible) quedan pendientes hasta incorporar las grabaciones propias.

## Fuentes:

