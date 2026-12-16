import { useEffect, useState } from "react";
import { Dialog } from "primereact/dialog";
import { Button } from "primereact/button";
import { Tag } from "primereact/tag";
import { useAuth } from "../../auth/context/AuthProvider";
import { ROLES } from "../../../config/constants";
import { deleteAlertService, getAlertFrameService, reviewAlertService } from "../services/alertService";
import { levelLabel, statusLabel, statusSeverity } from "./alertLabels";
import type { Alert, AlertReviewStatus } from "../types";

const styles = {
    info: {
        display: "flex",
        flexWrap: "wrap" as const,
        alignItems: "center",
        gap: "0.75rem",
        marginBottom: "1rem",
        color: "#4b5563"
    },
    frames: {
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(14rem, 1fr))",
        gap: "0.75rem"
    },
    frame: {
        width: "100%",
        borderRadius: "8px",
        border: "1px solid #e5e7eb",
        display: "block"
    },
    caption: {
        fontSize: "0.85rem",
        color: "#6b7280",
        marginTop: "0.25rem",
        textAlign: "center" as const
    },
    empty: {
        padding: "2rem",
        textAlign: "center" as const,
        color: "#6b7280",
        backgroundColor: "#f9fafb",
        borderRadius: "8px"
    },
    error: {
        color: "#dc2626",
        marginTop: "0.75rem"
    },
    footer: { display: "flex", justifyContent: "flex-end", alignItems: "center", gap: "0.75rem" },
    confirmText: { marginRight: "auto", color: "#dc2626", textAlign: "left" as const }
};

interface AlertDetailDialogProps {
    alert: Alert | null;
    onHide: () => void;
    onReviewed: (alert: Alert) => void;
    onDeleted: (id: number) => void;
}

// Solo administrador y supervisor pueden ver los fotogramas
const FRAME_VIEWER_ROLES: number[] = [ROLES.ADMIN, ROLES.SUPERVISOR];

// Carga los fotogramas de la alerta como URLs locales (y las libera al cerrar)
const useAlertFrames = (alert: Alert | null, canView: boolean) => {
    const [loaded, setLoaded] = useState<{ alertId: number; urls: string[] } | null>(null);
    const alertId = canView ? alert?.id ?? null : null;
    const frameCount = alert?.frame_count ?? 0;

    useEffect(() => {
        if (alertId === null || frameCount === 0) return;

        let cancelled = false;
        let created: string[] = [];
        const indexes = Array.from({ length: frameCount }, (_, i) => i + 1);
        Promise.all(indexes.map((index) => getAlertFrameService(alertId, index)))
            .then((blobs) => {
                created = blobs.map((blob) => URL.createObjectURL(blob));
                if (cancelled) {
                    created.forEach((url) => URL.revokeObjectURL(url));
                } else {
                    setLoaded({ alertId, urls: created });
                }
            })
            .catch((err) => {
                console.error("Error al obtener los fotogramas:", err);
                if (!cancelled) setLoaded({ alertId, urls: [] });
            });

        return () => {
            cancelled = true;
            created.forEach((url) => URL.revokeObjectURL(url));
        };
    }, [alertId, frameCount]);

    const isCurrent = loaded !== null && loaded.alertId === alertId;
    return {
        urls: isCurrent ? loaded.urls : [],
        loading: alertId !== null && frameCount > 0 && !isCurrent,
    };
};

export const AlertDetailDialog = ({ alert, onHide, onReviewed, onDeleted }: AlertDetailDialogProps) => {
    const { auth } = useAuth();
    const roleId = auth?.user?.role_id;
    const canViewFrames = roleId !== undefined && FRAME_VIEWER_ROLES.includes(roleId);
    const { urls, loading } = useAlertFrames(alert, canViewFrames);
    const [saving, setSaving] = useState<AlertReviewStatus | "delete" | null>(null);
    const [confirmingDelete, setConfirmingDelete] = useState(false);
    const [error, setError] = useState<string | null>(null);

    // Solo el administrador borra, y solo alertas ya revisadas
    const canDelete = auth?.user?.role_id === ROLES.ADMIN && alert !== null && alert.alert_status !== "pending";

    const close = () => {
        setError(null);
        setConfirmingDelete(false);
        onHide();
    };

    const remove = async () => {
        if (!alert) return;
        setSaving("delete");
        setError(null);
        try {
            await deleteAlertService(alert.id);
            onDeleted(alert.id);
            close();
        } catch (err) {
            console.error("Error al borrar la alerta:", err);
            setError("No se pudo borrar la alerta. Intenta de nuevo.");
            setConfirmingDelete(false);
        } finally {
            setSaving(null);
        }
    };

    const review = async (status: AlertReviewStatus) => {
        if (!alert) return;
        setSaving(status);
        setError(null);
        try {
            onReviewed(await reviewAlertService(alert.id, status));
            close();
        } catch (err) {
            console.error("Error al revisar la alerta:", err);
            setError("No se pudo guardar el estado de la alerta. Intenta de nuevo.");
        } finally {
            setSaving(null);
        }
    };

    const footer = confirmingDelete ? (
        <div style={styles.footer}>
            <span style={styles.confirmText}>
                ¿Borrar esta alerta y sus fotogramas? Esta acción no se puede deshacer.
            </span>
            <Button
                label="Cancelar"
                icon="pi pi-times"
                severity="secondary"
                outlined
                onClick={() => setConfirmingDelete(false)}
                disabled={saving !== null}
            />
            <Button
                label="Sí, borrar"
                icon="pi pi-trash"
                severity="danger"
                onClick={remove}
                loading={saving === "delete"}
                disabled={saving !== null}
            />
        </div>
    ) : (
        <div style={styles.footer}>
            {canDelete && (
                <Button
                    label="Eliminar"
                    icon="pi pi-trash"
                    severity="danger"
                    text
                    style={{ marginRight: "auto" }}
                    onClick={() => setConfirmingDelete(true)}
                    disabled={saving !== null}
                />
            )}
            <Button
                label="Falsa alarma"
                icon="pi pi-times-circle"
                severity="success"
                outlined
                onClick={() => review("false_alarm")}
                loading={saving === "false_alarm"}
                disabled={saving !== null || alert?.alert_status === "false_alarm"}
            />
            <Button
                label="Confirmar alerta"
                icon="pi pi-exclamation-triangle"
                severity="danger"
                onClick={() => review("confirmed")}
                loading={saving === "confirmed"}
                disabled={saving !== null || alert?.alert_status === "confirmed"}
            />
        </div>
    );

    const renderFrames = () => {
        if (!alert) return null;
        if (alert.frame_count === 0) {
            return (
                <div style={styles.empty}>
                    No hay fotogramas disponibles. Los fotogramas se eliminan automáticamente según la política de retención de datos.
                </div>
            );
        }
        if (!canViewFrames) {
            return <div style={styles.empty}>Tu rol no tiene permiso para ver los fotogramas.</div>;
        }
        if (loading) {
            return <div style={styles.empty}><i className="pi pi-spin pi-spinner" /> Cargando fotogramas...</div>;
        }
        if (urls.length === 0) {
            return <div style={styles.empty}>No se pudieron cargar los fotogramas.</div>;
        }
        return (
            <div style={styles.frames}>
                {urls.map((url, i) => (
                    <figure key={url} style={{ margin: 0 }}>
                        <img src={url} alt={`Fotograma ${i + 1} de la alerta`} style={styles.frame} />
                        <figcaption style={styles.caption}>Fotograma {i + 1}</figcaption>
                    </figure>
                ))}
            </div>
        );
    };

    return (
        <Dialog
            visible={alert !== null}
            onHide={close}
            header="Detalle de la alerta"
            footer={footer}
            style={{ width: "min(64rem, 95vw)" }}
            modal
            draggable={false}
        >
            {alert && (
                <>
                    <div style={styles.info}>
                        <strong>{alert.camera_name}</strong>
                        <span>{alert.location}</span>
                        <span>{new Date(alert.timestamp).toLocaleString()}</span>
                        <Tag value={levelLabel(alert.critical_level)} severity="danger" />
                        <Tag value={statusLabel(alert.alert_status)} severity={statusSeverity(alert.alert_status)} />
                    </div>
                    {renderFrames()}
                    {error && <div style={styles.error}>{error}</div>}
                </>
            )}
        </Dialog>
    );
};
