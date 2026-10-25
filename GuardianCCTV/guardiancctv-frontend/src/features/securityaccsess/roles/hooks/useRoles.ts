import { useState, useCallback } from "react";
import { 
    getAllRolesService, 
    updateRoleService 
} from "../services/roleService";

export const useRoles = () => {
    const [roles, setRoles] = useState([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);

    const fetchRoles = useCallback(async () => {
        setLoading(true);
        try {
            const data = await getAllRolesService();
            setRoles(data);
            setError(null);
        } catch (err) {
            setError(err.response?.data?.detail || "Error al obtener los roles");
        } finally {
            setLoading(false);
        }
    }, []);


    const updateRole = async (roleId, roleData) => {
        setLoading(true);
        try {
            await updateRoleService(roleId, roleData);
            await fetchRoles(); // Refrescar la lista
            setError(null);
        } catch (err) {
            setError(err.response?.data?.detail || "Error al actualizar el rol");
            throw err;
        } finally {
            setLoading(false);
        }
    };

    return {
        roles,
        loading,
        error,
        fetchRoles,
        updateRole
    };
};