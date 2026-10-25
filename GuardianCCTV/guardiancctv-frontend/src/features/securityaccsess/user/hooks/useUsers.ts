import { useState, useCallback } from "react";
import { 
    getAllUsersService, 
    getUserByIdService, 
    registerUserService, 
    updateUserService 
} from "../services/userService";

export const useUsers = () => {
    const [users, setUsers] = useState([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);

    const fetchUsers = useCallback(async (page = 1, limit = 10) => {
        setLoading(true);
        try {
            const data = await getAllUsersService(page, limit);
            console.log(data)
            setUsers(data.data); // Ajusta esto si tu API devuelve un objeto con { items, total }
            setError(null);
        } catch (err) {
            setError(err.response?.data?.detail || "Error al obtener los usuarios");
        } finally {
            setLoading(false);
        }
    }, []);

    const fetchUserById = async (userId) => {
        try {
            return await getUserByIdService(userId);
        } catch (err) {
            setError(err.response?.data?.detail || "Error al obtener el usuario");
            throw err;
        }
    };

    const createUser = async (userData) => {
        setLoading(true);
        try {
            await registerUserService(userData);
            await fetchUsers(); 
            setError(null);
        } catch (err) {
            setError(err.response?.data?.detail || "Error al registrar el usuario");
            throw err;
        } finally {
            setLoading(false);
        }
    };

    const updateUser = async (userId, userData) => {
        setLoading(true);
        try {
            await updateUserService(userId, userData);
            await fetchUsers(); 
            setError(null);
        } catch (err) {
            setError(err.response?.data?.detail || "Error al actualizar el usuario");
            throw err;
        } finally {
            setLoading(false);
        }
    };

    return {
        users,
        loading,
        error,
        fetchUsers,
        fetchUserById,
        createUser,
        updateUser
    };
};