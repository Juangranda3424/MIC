import { axiosPrivate } from "../../../../services/axios";

// Obtener todos los usuarios con paginación
export const getAllUsersService = async (page = 1, limit = 10) => {
    const response = await axiosPrivate.get(`/api/users?page=${page}&limit=${limit}`);
    return response.data;
};

// Obtener un usuario por ID
export const getUserByIdService = async (userId) => {
    const response = await axiosPrivate.get(`/api/users/${userId}`);
    return response.data;
};

// Registrar un nuevo usuario
export const registerUserService = async (userData) => {
    // userData debe coincidir con RegisterDTO: { name, last_name, email, password, role_id }
    const response = await axiosPrivate.post("/api/users", userData);
    return response.data;
};

// Actualizar un usuario existente
export const updateUserService = async (userId, userData) => {
    // userData debe contener la información a actualizar: { email, password, ... }
    const response = await axiosPrivate.put(`/api/users/${userId}`, userData);
    return response.data;
};