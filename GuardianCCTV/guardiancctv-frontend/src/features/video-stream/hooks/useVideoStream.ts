import { useEffect, useState } from "react";
import { useFreshToken } from "../../../hooks/useFreshToken";

export const useVideoStream = (cameraId: number | null) => {
    const [frame, setFrame] = useState<string | null>(null);
    const [isConnecting, setIsConnecting] = useState(false);
    const getFreshToken = useFreshToken();

    useEffect(() => {
        if (!cameraId) return;

        let cancelled = false;
        let ws: WebSocket | null = null;
        setIsConnecting(true);

        const connect = async () => {
            let token: string;
            try {
                token = await getFreshToken();
            } catch {
                // El refresh token también venció: hay que volver a iniciar sesión
                setIsConnecting(false);
                return;
            }
            // El componente se desmontó mientras esperábamos el token
            if (cancelled) return;

            const wsUrl = `ws://localhost:8000/ws/camera/${cameraId}?token=${token}`;
            ws = new WebSocket(wsUrl);

            // MUY IMPORTANTE: Le decimos a JS que queremos recibir datos binarios (ArrayBuffer/Blob)
            ws.binaryType = "blob";

            ws.onopen = () => {
                console.log(`Conectado a la cámara ${cameraId}`);
                setIsConnecting(false);
            };

            ws.onmessage = (event) => {
                // Si el backend envía bytes (Blob), creamos una URL temporal en memoria
                if (event.data instanceof Blob) {
                    const imageUrl = URL.createObjectURL(event.data);
                    setFrame((prevFrame) => {
                        // Limpiamos la URL anterior para evitar fugas de memoria en el navegador
                        if (prevFrame) URL.revokeObjectURL(prevFrame);
                        return imageUrl;
                    });
                } else {
                    // Por si acaso también soporta texto Base64
                    setFrame(`data:image/jpeg;base64,${event.data}`);
                }
            };

            ws.onerror = (error) => {
                console.error("Error en WebSocket:", error);
                setIsConnecting(false);
            };
        };

        connect();

        return () => {
            cancelled = true;
            if (ws) {
                ws.close();
                console.log(`Desconectado de la cámara ${cameraId}`);
            }
        };
    }, [cameraId, getFreshToken]);

    return { frame, isConnecting };
};