import cv2

# URL del stream de la cámara (en este caso, un stream HTTP tipo IP Webcam)
rtsp_url = "http://192.168.100.140:8080/video"

cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print("Error al conectar con la cámara")
    exit()

print("Conectado exitosamente. Presiona 'q' en la ventana de video para salir.")

while cap.isOpened():
    success, frame = cap.read()
    
    if not success:
        print("No se pudo recibir el fotograma (fin del stream o desconexión).")
        break

    # Mostrar el fotograma actual en una ventana llamada "Videovigilancia"
    cv2.imshow("Videovigilancia", frame)

    # Esperar 1 milisegundo por la tecla 'q' para cerrar la ventana manualmente
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberar los recursos de la cámara y cerrar todas las ventanas de OpenCV
cap.release()
cv2.destroyAllWindows()