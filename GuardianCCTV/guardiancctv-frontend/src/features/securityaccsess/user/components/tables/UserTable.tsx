import { DataTable } from "primereact/datatable";
import { Column } from "primereact/column";
import { Button } from "primereact/button";
import { useState } from "react";
import { Tag } from "primereact/tag";
import { UserStepsSidebar } from "../sidebar/UserStepsSidebar";

const styles = {
    container: {
        margin: "0.5rem"
    },
    primary: {
        color: "var(--primary-color)"
    },
    actions: {
        display: "flex",
        justifyContent: "flex-end",
        gap: "0.5rem",
        marginBottom: "1rem"
    },
    header: {
        backgroundColor: "var(--background-color)",
        padding: "1rem",
        borderRadius: "var(--border-radius)",
        boxShadow: "0 2px 4px rgba(0,0,0,0.1)"
    },
    tableWrapper: {
        backgroundColor: "#ffffff",
        borderRadius: "12px",       
        overflow: "hidden",         
        border: "1px solid #e5e7eb" 
    }
};

export const UserTable = ({ users, roles, loading, onOpenNew, onEdit }) => {
    const [sidebarVisible, setSidebarVisible] = useState(false);

    const header = (
        <div style={{ marginBottom: '1rem' }}>
            <h1 className="font-extrabold text-2xl">
                Control de <span style={styles.primary}>USUARIOS</span>
            </h1>
            <p className="text-gray-600">Gestiona las cuentas del sistema, asigna roles y administra los permisos de acceso.</p>
        </div>
    );

    const actionBodyTemplate = (rowData) => {
        return (
            <Button icon="pi pi-pencil" rounded outlined severity="success" onClick={() => onEdit(rowData)} />
        );
    };

    const activeBodyTemplate = (rowData) => {
        return rowData.is_active ? (
            <Tag severity="success">Activo</Tag>
        ) : (
            <Tag severity="danger">Inactivo</Tag>
        );
    }

    const getRoleName = (roleId) => {
        const role = roles.find(r => r.id === roleId);
        return role ? role.name : "Sin Rol";
    }

    return (
        <div style={styles.container}>
            <div style={styles.header}>
                {header}

                <div style={styles.actions}>
                    <Button
                        label="Info"
                        icon="pi pi-info-circle"
                        severity="secondary"
                        onClick={() => setSidebarVisible(true)}
                    />
                    <Button label="Nuevo Usuario" icon="pi pi-plus" onClick={onOpenNew} />
                </div>
                
                <div style={styles.tableWrapper}>
                    <DataTable
                        value={users || []}
                        loading={loading}
                        paginator
                        rows={3}
                        emptyMessage="No se encontraron usuarios."
                    >
                        <Column field="name" header="Nombre" />
                        <Column field="last_name" header="Apellido" />
                        <Column field="email" header="Correo" />
                        <Column field="is_active" header="Estado" body={activeBodyTemplate} />
                        <Column field="role_id" header="Rol" body={(rowData) => getRoleName(rowData.role_id)} />
                        <Column header="Acciones" body={actionBodyTemplate} />

                    </DataTable>
                </div>
            </div>

            <UserStepsSidebar
                visible={sidebarVisible}
                onHide={() => setSidebarVisible(false)}
            />
        </div>
    );
};