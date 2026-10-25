import { useEffect, useState } from "react";
import { HeaderLayout } from "../../../components/ui/HeaderLayout";
// Hooks
import { useUsers } from "../user/hooks/useUsers";
import { useRoles } from "../roles/hooks/useRoles";
import { useToastMsg } from "../../../utils/useToastMsg";

// Componentes Presentacionales
import { UserTable } from "../user/components/tables/UserTable";
import { UserDialog } from "../user/components/dialogs/UserDialog";
import { RoleTable } from "../roles/components/tables/RoleTable";
import { RoleDialog } from "../roles/components/dialogs/RoleDialog";
// Importar el Sidebar de Roles (Ajusta la ruta si es necesario)
import { RoleStepsSidebar } from "../roles/components/sidebar/RoleStepsSidebar"; 
import { Toast } from "primereact/toast";

export const SecurityAccessContainer = () => {

    const { toast, showSuccess, showError, showWarn } = useToastMsg();

    // LÓGICA DE USUARIOS
    const { users, loading: loadingUsers, error: errorUsers, fetchUsers, createUser, updateUser } = useUsers();
    const [userDialog, setUserDialog] = useState(false);
    const [newUser, setNewUser] = useState({ name: "", last_name: "", email: "", password: "", role_id: 1 });

    const openNewUser = () => {
        setNewUser({ name: "", last_name: "", email: "", password: "", role_id: 1 });
        setUserDialog(true);
    };

    const onEditUser = (user) => {
        setNewUser(user);
        setUserDialog(true);
    }

    const saveUser = async () => {
        const isEditing = Boolean(newUser.id);

        if (!newUser.name || !newUser.last_name || !newUser.email || !newUser.role_id
            || (!isEditing && !newUser.password)) {
            showWarn('Advertencia', 'Llena todos los campos');
            return;
        }

        try {
            if (isEditing) {
                const { id, password, ...rest } = newUser;
                const original = users.find((u) => u.id === id);
                const passwordChanged = password && password !== original?.password;

                await updateUser(id, passwordChanged ? { ...rest, password } : rest);
                showSuccess('Éxito', 'Usuario actualizado correctamente');
            } else {
                await createUser(newUser);
                showSuccess('Éxito', 'Usuario creado correctamente');
            }
            setUserDialog(false);
        } catch (e) {}
    };

    // LÓGICA DE ROLES
    const { roles, loading: loadingRoles, error: errorRoles, fetchRoles, updateRole } = useRoles();
    const [roleDialog, setRoleDialog] = useState(false);
    const [newRole, setNewRole] = useState({ id: null, name: "", description: "" });
    
    // NUEVO: Estado para abrir/cerrar la guía interactiva de Roles
    const [roleSidebarVisible, setRoleSidebarVisible] = useState(false);

    // Se dispara cuando damos clic en el lápiz de la tabla
    const onEditRole = (role) => {
        setNewRole(role);
        setRoleDialog(true);
    };

    const saveRole = async () => {
        if (!newRole.name || !newRole.description) {
            showWarn('Advertencia', 'Llena todos los campos');
            return;
        }
        try {
            await updateRole(newRole.id, { name: newRole.name, description: newRole.description });
            showSuccess('Éxito', 'Rol actualizado correctamente');
            setRoleDialog(false);
        } catch (e) {}
    };

    // Carga inicial y manejo de errores
    useEffect(() => {
        fetchUsers(1, 50);
        fetchRoles();
    }, [fetchUsers, fetchRoles]);

    useEffect(() => {
        if (errorUsers) showError('Error de Usuarios', errorUsers);
        if (errorRoles) showError('Error de Roles', errorRoles);
    }, [errorUsers, errorRoles]);

    return (
        <div>
            <HeaderLayout title="Seguridad y Acceso"/>
            <Toast ref={toast} />
            <div>
                <UserTable 
                    users={users} 
                    loading={loadingUsers} 
                    onOpenNew={openNewUser} 
                    onEdit={onEditUser}
                    roles={roles}
                />

                <RoleTable 
                    roles={roles} 
                    loading={loadingRoles} 
                    onEdit={onEditRole}
                    // NUEVO: Pasamos la función para abrir el Sidebar
                    onInfoClick={() => setRoleSidebarVisible(true)}
                />
            </div>
            
            <UserDialog 
                visible={userDialog} 
                onHide={() => setUserDialog(false)} 
                onSave={saveUser} 
                loading={loadingUsers} 
                user={newUser} 
                setUser={setNewUser} 
                roles={roles}
                rolesLoading={loadingRoles}
            />
            
            <RoleDialog 
                visible={roleDialog} 
                onHide={() => setRoleDialog(false)} 
                onSave={saveRole} 
                loading={loadingRoles} 
                role={newRole} 
                setRole={setNewRole} 
            />

            {/* NUEVO: Renderizamos el Sidebar interactivo de Roles */}
            <RoleStepsSidebar 
                visible={roleSidebarVisible} 
                onHide={() => setRoleSidebarVisible(false)} 
            />
        </div>
    )
};