# Procesos de proyecto: Limpieza de datos

## Objetivos

Antes de entrenar el modelo es importante realizar un proceso de limpieza de datos para asegurar que los datos sean consistentes, precisos y estén en un formato adecuado para el análisis. La limpieza de datos ayuda a mejorar la calidad del modelo y a reducir errores durante el entrenamiento.

En primer lugar es importante identificar con que datos se va a trabajar, en este estudio se tomo como apoyo a personal militar para poder entrenar el modelo.
En base al estudio realizado, los trabajos revisados toman como referencia entre 3250 imágenes (Lamas et al., 2022,P34) y 15 367 imágenes (Yadav et al., 2024, P34)., con una media cercana a los 7000 y según la guía de ultralytics para una meta de producción, la lista de preparación del conjunto de datos sugiere como referencia 1.500 imágenes y 10.000 instancias etiquetadas por clase; no es un requisito obligatorio pero se puede tomar como punto de partida.Otro aspecto a tomar en cuenta y tiene mas peso para que el entrenamiento sea mas preciso es justamente varianza de imágenes,la variedad de entornos y bajo diferentes condiciones, ayudan al modelo a poder adaptarse a mas casos de aparición del objeto que se desea identificar.

## Paso 1: Inventario y perfilado del dataset crudo.

## Clasificación de videos por entorno.

Antes de limpiar cada fotograma se debe hacer un inventario de todos los videos crudos.Para cada video es importante registrar las condiciones en la que se tomaron tales como el lugar, iluminación y clima, cámara, ángulo, tipo de escena, persona y toma. Se reunce todos estos datos en un documento único, para que así se tenga referencia de cada fotograma y etiqueta, sobre todo poder poder repartir los datos por grupos.
En la detección submarina Folkman et al. (2025) señalan que dividir al azar los fotogramas de una misma grabación entre el entrenamiento y las prueba puede sobrestimar la precisión, ya que las condiciones de captura cambian con el tiempo y el lugar.Por eso proponen dividir por dominios, es decir por grupos de imágenes que compartan condiciones de capturas.El dataset UCLM sigue el mismo criterio, pues recomienda ubicaciones distintas para entrenar y para probar, con la finalidad de detectar el sobreajuste a lugares específico(Ruiz-Santaquiteria et al., 2024).
<<
El perfilado, por su parte, mide el entorno de adquisición, una de las cuatro dimensiones de calidad de un dataset que proponen Zhu et al. (2026) para detección industrial, junto con la calidad de imagen, la escala y la anotación. Por ejemplo, el brillo medio de cada video permite contrastar la etiqueta día/noche con una medición, de forma análoga a su índice de estabilidad de iluminación (Zhu et al., 2026, p. 7)
>>
Como punto de partida para la limpieza de datos se opto por clasificar los videos según  diferentes condiciones de captura. Se sigue el mismo esquema de datasets de UCLM, que identifica cada video por cámara,ubicación,sujeto,ynivel de brillo (Ruiz-Santaquiteria et al., 2024)

Se tomó 5 lugares diferentes en entornos que varíen entre campus universitarios,parqueaderos, aulas de clase, pasillos y cuartos; lugares que simulen en su mayoría los entornos donde estarán instaladas las cámaras. En un conjunto garbado con las cámaras CCTV e uns universidad durante un ataque simulado , Salazar González et al. (2023) reportan 14,6 AP frente a 68,3 AP en el dataset de Olmos et al. Asocian esa caída a dificultades ausentes en otros datasets, como distancias mayores a 7 m, poses del arma, oclusiones y cambios de luz.

Respecto a las condiciones exteriores se consideran día, noche y lluvia. Los datasets se armas existentes poco estas variaciones, UCLM solo distingue dos niveles de brillo y declara que no se contemplaron otras condiciones experimentales (Ruiz-Santaquiteria et al., 2024).ACF se grabó de día, con clima soleado y nublado, y sus autores advierten que la detección puede fallar en otros entornos (Hnoohom et al., 2022) y como parte de otras investigaciones se firma que la detección de armas en escenas nocturnas u oscuras ha recibido poca atención (Yadav et al., 2024).

Como complemento los datasets que cubras estos ambiente (dia, noche y lluvia) serán incorporados por grabaciones propias.

Para la toma de datos y pruebas se va a usar dos tipos de cámaras  cámaras de tipo --- que son las mas usadas en Ecuador a demás cuentas con funcionalidades que nos ayudan a ver el rendimiento al modelo como conexion a internet para trasmisión de video.
Respecto al angulo que se va a probar son

4 escenarios que cuentan con pistolas, cuchillos, objetos no peligrosos y sin objetos.

4 personas diferentes para hacer su participación a 2 por escena.

Todo esto da lugar a N videos, repartidos en n topas por N dias.

Con todo esto se va a construir los siguientes escenarios
## Escenarios

Dia Campus Universitario, Parqueadero
Noche Campus Universitario,Parqueadero

Dia Lluvia Campus Universitario, Parqueadero
Noche Lluvia Campus Universitario, Parqueadero

Para los demas casos es importante mencionar que se van a uanir con  de la investigación de Firearm-related action recognition and object detection dataset for video surveillance systems

Eston con la finalidad de que exista mayor variedad de entornos 

Este conjunto de datos cuentas con las siguientes condiiones segun la ivestigación,


Conjunto con todo esto se vana usar este dataset para el entrenamiento.

## Nomenclatura de videos

Para las grabaciones propias se usa un nombre corto con identificadores estables: `<clase>_C<cámara>_P<lugar>_V<persona>_T<toma>.mp4`. Ejemplo: `HG_C01_P003_V02_T004.mp4`.

| Parte | Significado | Formato | Ejemplo |
|---|---|---|---|
| `clase` | Qué contiene el video | 2 o 3 letras | `HG` (handgun), `MG` (machine gun), `NEG` (sin arma) |
| `C` | Cámara (dispositivo) | `C` + 2 dígitos | `C01` |
| `P` | Lugar (escena física) | `P` + 3 dígitos | `P003` |
| `V` | Persona que aparece | `V` + 2 dígitos | `V02` |
| `T` | Toma dentro de esa combinación | `T` + 3 dígitos | `T004` |

- Solo letras, números y guion bajo, sin espacios ni acentos.
- Un número nunca se reutiliza ni se reasigna.
- La fecha, la iluminación y el consentimiento no van en el nombre: se registran en el manifest (`session_date`, `lighting`, `consent`).
- Lugar y persona permiten dividir train y test por escena y evitar fuga de datos.

## Datos que se registran de cada video

Antes de extraer frames se registra una fila por video en el `manifest.csv` (etapa `s00_register`). Todo se calcula sobre el video, no sobre los frames.

| Dato | Significado | Objetivo |
|---|---|---|
| `video_id` | Identificador único del video | Referenciar el video en todas las etapas y reportes |
| `category` | Clase del video (Handgun, Machine_Gun, No_Gun) | Verificar que cada clase esté presente en train, val y test |
| `rel_path` | Ruta relativa del archivo dentro del dataset | Localizar el video sin depender de rutas absolutas |
| `sha256` | Huella digital del contenido del archivo | Detectar videos duplicados y evitar que el mismo contenido caiga en dos splits |
| `fps` | Cuadros por segundo del video | Definir cada cuánto extraer un frame |
| `width`, `height` | Resolución en píxeles | Detectar videos de baja calidad y planificar el redimensionado para YOLO |
| `duration_s` | Duración en segundos | Estimar cuántos frames se obtendrán y detectar videos vacíos o cortados |
| `codec` | Formato de compresión del video | Detectar videos que no se puedan leer o procesar bien |
| `prefix` | Prefijo del nombre (p. ej. `PAH1`) | Identificar el origen o la serie de grabación |
| `camera_id` | Cámara usada (C1 PTZ IP, C2 celular) | Medir el sesgo por dispositivo y balancear tipos de cámara |
| `location_id` | Lugar o escena física (P1..P5) | Clave del split: una misma escena no puede estar en train y en test (evita fuga de datos) |
| `subject_id` | Persona que aparece (V1..V4) | Revisar el desbalance entre personas (V1 tiene 262 videos, V3 y V4 solo 25) |
| `take` | Número de toma dentro de la misma combinación | Distinguir tomas de la misma escena y persona |
| `source` | Origen del video (dataset público o grabación propia) | Mantener la trazabilidad de la procedencia |
| `license` | Licencia de uso (p. ej. CC BY-NC 3.0, tomada de `label.json`) | Verificar que se pueda usar legalmente; 119 videos aún no la tienen |
| `consent` | Consentimiento de las personas que aparecen | Cumplir con la protección de datos en grabaciones propias; se llena a mano |
| `session_date` | Fecha de la grabación | Auditar sesgos por época o por sesión |
| `lighting` | Condición de iluminación | Verificar variedad de condiciones, clave para que el modelo generalice |
| `event_windows` | Intervalos de tiempo donde aparece el arma | Extraer más frames donde ocurre el evento y menos en el resto |
| `has_label_json` | Indica si el video trae etiquetas COCO (`label.json`) | Separar videos ya etiquetados de los que solo traen video |
| `duplicate_of` | `video_id` del video idéntico, si existe | Excluir duplicados sin borrar el original |

El primer paso es clasificar cada video segun los aparatados de interes, eso no va a ayudar a poder tomar decisiones a futuro con el entrenamiento del modelo.

## Criterios de aceptación y exclusión (pendiente de detallar)

## Fuentes:

