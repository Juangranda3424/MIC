import { useEffect, useState } from "react";
import { DataTable } from "primereact/datatable";
import { Column } from "primereact/column";
import { Button } from "primereact/button";
import { Tag } from "primereact/tag";
import { HeaderLayout } from "../../../components/ui/HeaderLayout";
import { useAlerts } from "../hooks/useAlerts";
import { AlertDetailDialog } from "./AlertDetailDialog";
import { levelLabel, statusLabel, statusSeverity } from "./alertLabels";
import type { Alert } from "../types";

const styles = {
    container: {
        margin: "0.5rem"
    },
    actions: {
        display: "flex",
        justifyContent: "flex-end",
        gap: "0.5rem",
        marginBottom: "1rem"
    },
    tableWrapper: {
        backgroundColor: "#ffffff",
        borderRadius: "12px",
        overflow: "hidden",
        border: "1px solid #e5e7eb"
    }
};

const formatDate = (value: string) => {
    if (!value) return "Sin fecha";
    const date = new Date(value);
    return `${date.toLocaleDateString()} ${date.toLocaleTimeString()}`;
};

export const AlertsTable = () => {
    const { alerts, loading, getAlerts, replaceAlert, removeAlert } = useAlerts();
    const [selected, setSelected] = useState<Alert | null>(null);

    useEffect(() => {
        getAlerts();
    }, [getAlerts]);

    const dateBodyTemplate = (rowData: Alert) => formatDate(rowData.timestamp);

    const levelBodyTemplate = (rowData: Alert) => (
        <Tag
            value={levelLabel(rowData.critical_level)}
            severity={rowData.critical_level === "High" ? "danger" : "warning"}
        />
    );

    const statusBodyTemplate = (rowData: Alert) => (
        <Tag
            value={statusLabel(rowData.alert_status)}
            severity={statusSeverity(rowData.alert_status)}
        />
    );

    return (
        <div style={styles.container}>
            <HeaderLayout title="Alertas" />

            <div style={styles.actions}>
                <Button
                    label="Actualizar"
                    icon="pi pi-refresh"
                    severity="secondary"
                    onClick={getAlerts}
                    loading={loading}
                />
            </div>

            <div style={styles.tableWrapper}>
                <DataTable
                    value={alerts}
                    loading={loading}
                    dataKey="id"
                    paginator
                    rows={10}
                    emptyMessage="No hay alertas registradas"
                    selectionMode="single"
                    selection={selected}
                    onSelectionChange={(e) => setSelected(e.value as Alert | null)}
                >
                    <Column header="Fecha / Hora" body={dateBodyTemplate} style={{ minWidth: '12rem' }} />
                    <Column field="camera_name" header="Cámara" style={{ minWidth: '10rem', fontWeight: 600 }} />
                    <Column field="location" header="Ubicación" style={{ minWidth: '10rem' }} />
                    <Column header="Nivel" body={levelBodyTemplate} style={{ minWidth: '8rem' }} />
                    <Column header="Estado" body={statusBodyTemplate} style={{ minWidth: '8rem' }} />
                </DataTable>
            </div>

            {/* Se monta solo con una alerta elegida: cada apertura carga sus fotogramas desde cero */}
            {selected && (
                <AlertDetailDialog
                    key={selected.id}
                    alert={selected}
                    onHide={() => setSelected(null)}
                    onReviewed={replaceAlert}
                    onDeleted={removeAlert}
                />
            )}
        </div>
    );
};
