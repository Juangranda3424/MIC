import { DataTable } from "primereact/datatable";
import { Column } from "primereact/column";
import { Button } from "primereact/button";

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

export const RoleTable = ({ roles, loading, onEdit, onInfoClick }) => {
    
    const headerText = (
        <div style={{ marginBottom: '1rem' }}>
            <h1 className="font-extrabold text-2xl">
                Control de <span style={styles.primary}>ROLES</span>
            </h1>
            <p className="text-gray-600">Visualiza y gestiona los roles disponibles para asignar permisos en el sistema.</p>
        </div>
    );

    const actionBodyTemplate = (rowData) => {
        return (
            <Button icon="pi pi-pencil" rounded outlined severity="success" onClick={() => onEdit(rowData)} />
        );
    };

    return (
        <div style={styles.container}>
            <div style={styles.header}>
                {headerText}

                <div style={styles.actions}>
                    {onInfoClick && (
                        <Button
                            label="Info"
                            icon="pi pi-info-circle"
                            severity="secondary"
                            onClick={onInfoClick}
                        />
                    )}
                </div>
                
                <div style={styles.tableWrapper}>
                    <DataTable
                        value={roles || []}
                        loading={loading}
                        paginator
                        rows={3}
                        emptyMessage="No se encontraron roles."
                    >
                        <Column field="name" header="Nombre" style={{ minWidth: '12rem', fontWeight: 600 }} />
                        <Column field="description" header="Descripción" style={{ minWidth: '20rem' }} />
                        <Column header="Acciones" body={actionBodyTemplate} style={{ minWidth: '8rem' }} />
                    </DataTable>
                </div>
            </div>
        </div>
    );
};