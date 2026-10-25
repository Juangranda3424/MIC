import { axiosPrivate } from "../../../../services/axios";

// Obtener todos los roles
export const getAllRolesService = async () => {
    const response = await axiosPrivate.get("/api/roles");
    return response.data;
};

// Actualizar un rol existente
export const updateRoleService = async (roleId, roleData) => {
    // roleData debe contener los campos a actualizar:
    // { name, description }
    const response = await axiosPrivate.put(`/api/roles/${roleId}`, roleData);
    return response.data;
};