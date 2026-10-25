import { useState } from "react";
import { 
    getAllCameraService, 
    insertCameraService, 
    updateCameraService 
} from "../services/cameraService"; // Asegúrate de importar los 3 servicios

export const useCamera = () => {
    const [cameras, setCameras] = useState([]);
    
    // Estado para la carga inicial de la tabla
    const [loading, setLoading] = useState(false); 
    
    // Estado para cuando se está guardando o actualizando una cámara
    const [actionLoading, setActionLoading] = useState(false); 

    // Obtener todas las cámaras
    const getAllCamera = async () => {
        setLoading(true);
        try {
            const data = await getAllCameraService();
            setCameras(data);
        } catch (err) {
            console.error("Error al obtener las cámaras:", err);
        } finally {
            setLoading(false);
        }
    };

    // Insertar una nueva cámara
    const insertCamera = async (cameraData: any) => {
        setActionLoading(true);
        try {
            await insertCameraService(cameraData);
            await getAllCamera(); // 🔄 Recarga la lista automáticamente tras guardar
            return true; // Retornamos true para saber en el componente que todo salió bien
        } catch (err) {
            console.error("Error al crear la cámara:", err);
            return false;
        } finally {
            setActionLoading(false);
        }
    };

    // Actualizar una cámara
    const updateCamera = async (cameraId: any, cameraData: any) => {
        setActionLoading(true);
        try {
            await updateCameraService(cameraId, cameraData);
            await getAllCamera(); // 🔄 Recarga la lista automáticamente tras actualizar
            return true;
        } catch (err) {
            console.error("Error al actualizar la cámara:", err);
            return false;
        } finally {
            setActionLoading(false);
        }
    };

    // Retornamos todas las variables y funciones
    return {
        cameras,
        loading,
        actionLoading, // Lo usarás para deshabilitar el botón de Guardar
        getAllCamera,
        insertCamera,
        updateCamera
    };
};