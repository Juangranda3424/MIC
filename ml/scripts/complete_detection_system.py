import cv2
import numpy as np
import time
import os
import threading
from collections import deque
import imageio
from ultralytics import YOLO

# ==============================================================================
# 1. CONFIGURACIÓN INICIAL Y PARÁMETROS
# ==============================================================================

# RUTA A TU VIDEO DE ENTRADA
RUTA_VIDEO_ENTRADA = "tests/videos/video.mp4"

# Rutas de modelos
RUTA_MODELO_ARMAS = "ml/datasets/runs/detect/ml/experiments/exp_001_yolo26n-7/weights/best.pt"
MODELO_POSE_PREDETERMINADO = "yolov8n-pose.pt"

# Directorio de alertas guardadas
CARPETA_ALERTAS = "alertas_clips"
os.makedirs(CARPETA_ALERTAS, exist_ok=True)

# Parámetros de Cooldown
TIEMPO_COOLDOWN_ALERTAS = 5  # Segundos de espera entre guardados de alertas
ultimo_tiempo_alerta = 0

# ==============================================================================
# 2. FUNCIONES DE EXPORTACIÓN DE CLIPS EN SEGUNDO PLANO (HILOS)
# ==============================================================================

def guardar_clip_gif(frames_list, ruta_salida, fps_salida=15):
    """
    Convierte y guarda la lista de frames BGR en un GIF animado ligero.
    """
    if not frames_list:
        return
    try:
        frames_rgb_reducidos = []
        for idx, f in enumerate(frames_list):
            if idx % 2 == 0:  # Muestrear 1 de cada 2 frames
                rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                alt, anch = rgb.shape[:2]
                rgb_small = cv2.resize(rgb, (anch // 2, alt // 2))
                frames_rgb_reducidos.append(rgb_small)
                
        imageio.mimsave(ruta_salida, frames_rgb_reducidos, fps=fps_salida)
        print(f"\n[SISTEMA] ✅ Clip GIF guardado con éxito en: {ruta_salida}")
    except Exception as e:
        print(f"\n[SISTEMA] ❌ Error al guardar el GIF: {e}")

def guardar_clip_mp4(frames_list, ruta_salida, fps_salida=30):
    """
    Guarda la lista de frames en un archivo de video MP4 estándar.
    """
    if not frames_list:
        return
    try:
        alt, anch = frames_list[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(ruta_salida, fourcc, fps_salida, (anch, alt))
        for f in frames_list:
            out.write(f)
        out.release()
        print(f"\n[SISTEMA] ✅ Clip MP4 guardado con éxito en: {ruta_salida}")
    except Exception as e:
        print(f"\n[SISTEMA] ❌ Error al guardar el MP4: {e}")

# ==============================================================================
# 3. LÓGICA DE GEOMETRÍA Y ANÁLISIS DE POSE
# ==============================================================================

def calcular_angulo(a, b, c):
    """Calcula el ángulo interno en grados del codo (A=Hombro, B=Codo, C=Muñeca)"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def analizar_postura_empunamiento(frame, bbox_arma, model_pose):
    """
    Ejecuta el modelo de postura sobre el frame y verifica si las extremidades superiores
    guardan relación con la ubicación del arma.
    """
    results_pose = model_pose(frame, verbose=False)[0]
    if results_pose.keypoints is None:
        return False

    x1, y1, x2, y2 = bbox_arma
    keypoints_data = results_pose.keypoints.data.cpu().numpy()

    for person_kpts in keypoints_data:
        hombro_izq, hombro_der = person_kpts[5][:2], person_kpts[6][:2]
        codo_izq, codo_der     = person_kpts[7][:2], person_kpts[8][:2]
        muneca_izq, muneca_der = person_kpts[9][:2], person_kpts[10][:2]

        tolerancia = 25
        mano_izq_cerca = (x1 - tolerancia <= muneca_izq[0] <= x2 + tolerancia) and \
                         (y1 - tolerancia <= muneca_izq[1] <= y2 + tolerancia)
        
        mano_der_cerca = (x1 - tolerancia <= muneca_der[0] <= x2 + tolerancia) and \
                         (y1 - tolerancia <= muneca_der[1] <= y2 + tolerancia)

        if mano_izq_cerca or mano_der_cerca:
            if mano_der_cerca:
                angulo_brazo = calcular_angulo(hombro_der, codo_der, muneca_der)
            else:
                angulo_brazo = calcular_angulo(hombro_izq, codo_izq, muneca_izq)

            if 85 <= angulo_brazo <= 175:
                return True

    return False

# ==============================================================================
# 4. BUCLE PRINCIPAL DE INFERENCIA
# ==============================================================================

def main():
    global ultimo_tiempo_alerta

    # Verificar que el archivo de video existe antes de continuar
    if not os.path.exists(RUTA_VIDEO_ENTRADA):
        print(f"[SISTEMA] ❌ Error: El archivo de video no existe en la ruta: '{RUTA_VIDEO_ENTRADA}'")
        return

    print("[SISTEMA] Cargando modelos de Inteligencia Artificial...")
    try:
        model_weapons = YOLO(RUTA_MODELO_ARMAS)
        model_pose = YOLO(MODELO_POSE_PREDETERMINADO)
        print("[SISTEMA] Modelos cargados correctamente.")
    except Exception as e:
        print(f"[SISTEMA] Error al cargar los modelos: {e}")
        return

    # Iniciar la captura pasándole la ruta del video
    cap = cv2.VideoCapture(RUTA_VIDEO_ENTRADA)

    # Extraer los FPS originales del video
    fps_video_original = cap.get(cv2.CAP_PROP_FPS)
    if fps_video_original <= 0 or np.isnan(fps_video_original):
        fps_video_original = 30.0

    # Configuración del buffer circular de 3 segundos
    segundos_buffer = 3
    tamano_buffer = int(fps_video_original * segundos_buffer)
    buffer_frames = deque(maxlen=tamano_buffer)

    # Tiempo de retardo para reproducción fluida en pantalla
    delay_display = max(1, int(1000 / fps_video_original))

    print(f"[SISTEMA] Procesando video: '{RUTA_VIDEO_ENTRADA}' ({fps_video_original:.1f} FPS)")
    print("[SISTEMA] Presiona la tecla 'q' en la ventana emergente para salir.")

    # --- BUCLE DE LECTURA DE FRAMES ---
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[SISTEMA] Fin del video alcanzado.")
            break

        # 1. Almacenar el frame actual en el buffer circular
        buffer_frames.append(frame.copy())

        # 2. Inferencia primaria: Detección de armas
        results_weapons = model_weapons(frame, verbose=False)[0]

        for box in results_weapons.boxes:
            conf_base = float(box.conf[0])
            cls_id = int(box.cls[0])

            # Evaluar detección si supera el umbral del 35%
            if cls_id in [0, 1] and conf_base >= 0.35:
                bbox = list(map(int, box.xyxy[0]))

                # 3. Inferencia secundaria: Análisis de Pose
                pose_confirmada = analizar_postura_empunamiento(frame, bbox, model_pose)

                # 4. Ajustar confianza según postura
                if pose_confirmada:
                    confianza_final = min(1.0, conf_base * 1.30)
                else:
                    confianza_final = conf_base * 0.40

                tiempo_actual = time.time()

                # --- RIESGO ALTO (> 65% + Pose) ---
                if confianza_final > 0.65 and pose_confirmada:
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 255), 3)
                    cv2.putText(frame, f"🚨 RIESGO ALTO ({confianza_final * 100:.1f}%)", 
                                (bbox[0], max(20, bbox[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    print(f"[ALERTA ALTA] ¡AMENAZA CONFIRMADA! Confianza final: {confianza_final*100:.1f}%.")

                # --- RIESGO MEDIO (40% - 65%) ---
                elif 0.40 <= confianza_final <= 0.65:
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 255), 2)
                    cv2.putText(frame, f"⚠️ RIESGO MEDIO ({confianza_final * 100:.1f}%)", 
                                (bbox[0], max(20, bbox[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    # Exportar clip de 3s en segundo plano respetando el cooldown
                    if (tiempo_actual - ultimo_tiempo_alerta) > TIEMPO_COOLDOWN_ALERTAS:
                        ultimo_tiempo_alerta = tiempo_actual
                        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
                        
                        copia_buffer = list(buffer_frames)

                        ruta_gif = os.path.join(CARPETA_ALERTAS, f"alerta_{timestamp_str}.gif")
                        hilo_gif = threading.Thread(
                            target=guardar_clip_gif, 
                            args=(copia_buffer, ruta_gif, int(fps_video_original / 2))
                        )
                        hilo_gif.start()

        # Mostrar ventana interactiva con el procesamiento
        cv2.imshow("Sistema de Monitoreo e Inspección de Pose", frame)

        # Salir si el usuario presiona la tecla 'q'
        if cv2.waitKey(delay_display) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[SISTEMA] Procesamiento de video finalizado.")

if __name__ == "__main__":
    main()