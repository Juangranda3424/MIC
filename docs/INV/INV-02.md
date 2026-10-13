# Nuestro Plus 

En nuestro plus, incluiremos un modelo de YOLO (Ligero/Optimizado) que detecte la presencia de un objeto tipo arma sospechosa y agregar otro filtro (contextual / pose analysis) donde el sistema debera verificar si la persona está realizando una pose de empuñamiento (usando puntos clave de extremidades superiores: relación hombro-codo-muñeca-mano). Si la mano no coincide espacialmente con la bounding box o si la pose del cuerpo no guarda relación con sostener un objeto, el sistema penaliza la confianza de la alerta para evitar falsas alarmas que fatiguen al operador y mejorar la imagen con IA.

Con esto nuestro proyecto para de ser una simple "detección de un objeto estático" a un sistema inteligente de análisis de comportamiento/postura en tiempo real.


Para el entrenamiento del modelo yo propongo usar un dataset con tres categorias que seria pistola, cuchillo y objetos no peligrosos (como celulares, llaves, etc) para que el modelo pueda diferenciar entre un arma y un objeto cotidiano.


Para la generacion de las alarmas serian de los tipos como:

- Riesgo Medio (Confianza 40-65%): El sistema graba un clip corto de 3 segundos (GIF / MP4) y lo envía a la interfaz del operador en una barra lateral ("Comprobar posible amenaza").


- Riesgo Alto (Confianza >65% + Pose sospechosa): Salta una alarma prioritaria en pantalla completa con la ubicación y cámara en vivo.
