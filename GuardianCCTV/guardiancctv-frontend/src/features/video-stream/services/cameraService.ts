import { axiosPrivate } from "../../../services/axios";

// Obtener todas las cámaras
export const getAllCameraService = async () => {
    const response = await axiosPrivate.get("/api/cameras");
    return response.data;
};

// Crear una nueva cámara
export const insertCameraService = async (cameraData: any) => {
    // cameraData debe ser un objeto que coincida con tu CameraDTO:
    // { camera_name, location, stream_url, status, user_id }
    const response = await axiosPrivate.post("/api/cameras", cameraData);
    return response.data;
};

// Actualizar una cámara existente
export const updateCameraService = async (cameraId: any, cameraData: any) => {
    // cameraData debe tener los campos a actualizar:
    // { camera_name, location, stream_url, status }
    const response = await axiosPrivate.put(`/api/cameras/${cameraId}`, cameraData);
    return response.data;
};