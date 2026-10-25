import { useEffect, useRef, useState } from "react";

export const useVideoStream = (cameraId: number | null, token: string | null) => {
    const [frame, setFrame] = useState<string | null>(null);
    const [isConnecting, setIsConnecting] = useState(false);
    const wsRef = useRef<WebSocket | null>(null);

    useEffect(() => {
        if (!cameraId || !token) return;

        setIsConnecting(true);

        const wsUrl = `ws://localhost:8000/ws/camera/${cameraId}?token=${token}`;
        wsRef.current = new WebSocket(wsUrl);
        
        // MUY IMPORTANTE: Le decimos a JS que queremos recibir datos binarios (ArrayBuffer/Blob)
        wsRef.current.binaryType = "blob";

        wsRef.current.onopen = () => {
            console.log(`Conectado a la cámara ${cameraId}`);
            setIsConnecting(false);
        };

        wsRef.current.onmessage = (event) => {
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

        wsRef.current.onerror = (error) => {
            console.error("Error en WebSocket:", error);
            setIsConnecting(false);
        };

        return () => {
            if (wsRef.current) {
                wsRef.current.close();
                console.log(`Desconectado de la cámara ${cameraId}`);
            }
        };
    }, [cameraId, token]);

    return { frame, isConnecting };
};