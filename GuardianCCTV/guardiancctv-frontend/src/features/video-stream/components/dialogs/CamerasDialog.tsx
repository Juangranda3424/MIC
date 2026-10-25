import { Dialog } from "primereact/dialog";
import { Button } from "primereact/button";
import { InputText } from "primereact/inputtext";
import { Dropdown } from "primereact/dropdown";
import { useEffect, useRef } from "react";

const DANGER = "var(--red-500, #ef4444)";

const styles = {
    dialog: { width: "36rem", maxWidth: "95vw", borderRadius: "16px", overflow: "hidden" },
    dialogHeader: { padding: "1.5rem 1.75rem", borderBottom: "1px solid var(--surface-border)", background: "linear-gradient(135deg, var(--primary-50, var(--surface-b)) 0%, var(--surface-card) 100%)" },
    dialogContent: { padding: "1.5rem 1.75rem" },
    dialogFooter: { padding: "1rem 1.75rem", borderTop: "1px solid var(--surface-border)", backgroundColor: "var(--surface-b)" },
    header: { display: "flex", alignItems: "center", gap: "1rem" },
    headerIcon: { display: "flex", alignItems: "center", justifyContent: "center", width: "3.25rem", height: "3.25rem", borderRadius: "14px", backgroundColor: "var(--primary-color)", color: "#fff", fontSize: "1.4rem", boxShadow: "0 6px 14px rgba(0, 0, 0, 0.18)" },
    headerTitle: { margin: 0, fontSize: "1.3rem", fontWeight: 800 },
    headerSubtitle: { margin: "0.2rem 0 0 0", fontSize: "0.85rem", color: "var(--text-color-secondary)" },
    form: { display: "flex", flexDirection: "column", gap: "1.5rem" },
    section: { display: "flex", flexDirection: "column", gap: "1rem" },
    sectionTitle: { display: "flex", alignItems: "center", gap: "0.5rem", margin: 0, paddingBottom: "0.5rem", borderBottom: "1px solid var(--surface-border)", fontSize: "0.8rem", fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--primary-color)" },
    field: { display: "flex", flexDirection: "column", gap: "0.4rem" },
    label: { fontWeight: 600, fontSize: "0.88rem" },
    required: { color: DANGER },
    inputWrapper: { position: "relative", display: "block" },
    inputIcon: { position: "absolute", top: "50%", left: "0.85rem", transform: "translateY(-50%)", color: "var(--text-color-secondary)", zIndex: 1 },
    input: { width: "100%", paddingLeft: "2.5rem" },
    error: { display: "flex", alignItems: "center", gap: "0.3rem", color: DANGER, fontSize: "0.8rem" },
    footer: { display: "flex", justifyContent: "flex-end", gap: "0.75rem" }
};

const emptyCamera = { camera_name: "", location: "", stream_url: "", status: "active" };

const Field = ({ label, htmlFor, required, error, children }: any) => (
    <div style={styles.field}>
        <label htmlFor={htmlFor} style={styles.label}>
            {label} {required && <span style={styles.required}>*</span>}
        </label>
        {children}
        {error && (
            <small style={styles.error}>
                <i className="pi pi-exclamation-circle" /> {error}
            </small>
        )}
    </div>
);

const SectionTitle = ({ icon, children }: any) => (
    <h3 style={styles.sectionTitle}>
        <i className={icon} /> {children}
    </h3>
);

interface CamerasDialogProps {
    visible: boolean;
    isEdit: boolean;
    camera: any;
    setCamera: (val: any) => void;
    onHide: () => void;
    onSave: () => void;
    actionLoading: boolean;
}

export const CamerasDialog = ({ visible, isEdit, camera, setCamera, onHide, onSave, actionLoading }: CamerasDialogProps) => {
    const statusOptions = [
        { label: 'Activo', value: 'active' },
        { label: 'Inactivo', value: 'inactive' }
    ];

    const current = camera || emptyCamera;
    const initialRef = useRef<any>(null);
    
    useEffect(() => {
        if (visible) initialRef.current = { ...current };
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [visible]);

    const initial = initialRef.current;

    const errors: any = {
        camera_name: !current.camera_name?.trim() ? "El nombre de la cámara es obligatorio." : "",
        location: !current.location?.trim() ? "La ubicación es obligatoria." : "",
        stream_url: !current.stream_url?.trim() ? "La URL del stream es obligatoria." : ""
    };

    const hasErrors = Object.values(errors).some(Boolean);

    // Solo se puede guardar si hay cambios respecto al valor original
    const isDirty = ["camera_name", "location", "stream_url", "status"].some(
        (field) => (current[field] ?? "") !== (initial?.[field] ?? "")
    );

    const canSave = !hasErrors && isDirty;

    const update = (field: string, value: any) => setCamera({ ...current, [field]: value });

    const handleSave = () => {
        if (canSave) onSave();
    };

    const err = (field: string) => {
        const valueChanged = (current[field] ?? "") !== (initial?.[field] ?? "");
        return (current[field] || valueChanged) ? errors[field] : "";
    };

    const dialogHeader = (
        <div style={styles.header}>
            <div style={styles.headerIcon}>
                <i className="pi pi-camera" />
            </div>
            <div>
                <h2 style={styles.headerTitle}>{isEdit ? "Editar Cámara" : "Nueva Cámara"}</h2>
                <p style={styles.headerSubtitle}>
                    {isEdit ? "Modifica los detalles de esta cámara." : "Ingresa los detalles para la nueva cámara."}
                </p>
            </div>
        </div>
    );

    const dialogFooter = (
        <div style={styles.footer}>
            <Button 
                label="Cancelar" 
                icon="pi pi-times" 
                outlined 
                severity="secondary" 
                onClick={onHide} 
                disabled={actionLoading}
            />
            <Button
                label={isEdit ? "Actualizar" : "Guardar"}
                icon="pi pi-check"
                severity="warning"
                loading={actionLoading}
                disabled={!canSave || actionLoading}
                onClick={handleSave}
            />
        </div>
    );

    return (
        <Dialog
            visible={visible}
            onHide={onHide}
            header={dialogHeader}
            footer={dialogFooter}
            style={styles.dialog}
            headerStyle={styles.dialogHeader}
            contentStyle={styles.dialogContent}
            footerStyle={styles.dialogFooter}
            modal
            draggable={false}
            dismissableMask
        >
            <div style={styles.form}>
                <div style={styles.section}>
                    <SectionTitle icon="pi pi-video">Detalles del Dispositivo</SectionTitle>
                    
                    <Field label="Nombre de la Cámara" htmlFor="camera_name" required error={err("camera_name")}>
                        <span style={styles.inputWrapper}>
                            <i className="pi pi-tag" style={styles.inputIcon} />
                            <InputText 
                                id="camera_name"
                                value={current.camera_name ?? ""}
                                onChange={(e) => update("camera_name", e.target.value)}
                                placeholder="Ej: Cámara Principal, Pasillo 1..."
                                className={err("camera_name") ? "p-invalid" : ""}
                                style={styles.input}
                                autoFocus
                                disabled={actionLoading}
                            />
                        </span>
                    </Field>

                    <Field label="Ubicación" htmlFor="location" required error={err("location")}>
                        <span style={styles.inputWrapper}>
                            <i className="pi pi-map-marker" style={styles.inputIcon} />
                            <InputText 
                                id="location"
                                value={current.location ?? ""}
                                onChange={(e) => update("location", e.target.value)}
                                placeholder="Ej: Entrada Principal, Planta Baja..."
                                className={err("location") ? "p-invalid" : ""}
                                style={styles.input}
                                disabled={actionLoading}
                            />
                        </span>
                    </Field>
                </div>

                <div style={styles.section}>
                    <SectionTitle icon="pi pi-link">Conexión</SectionTitle>

                    <Field label="URL del Stream (RTSP)" htmlFor="stream_url" required error={err("stream_url")}>
                        <span style={styles.inputWrapper}>
                            <i className="pi pi-globe" style={styles.inputIcon} />
                            <InputText 
                                id="stream_url"
                                value={current.stream_url ?? ""}
                                onChange={(e) => update("stream_url", e.target.value)}
                                placeholder="rtsp://usuario:password@ip:puerto/stream"
                                className={err("stream_url") ? "p-invalid" : ""}
                                style={styles.input}
                                disabled={actionLoading}
                            />
                        </span>
                    </Field>

                    <Field label="Estado" htmlFor="status" required>
                        <Dropdown 
                            id="status"
                            value={current.status ?? "active"}
                            options={statusOptions}
                            onChange={(e) => update("status", e.value)}
                            style={{ width: "100%" }}
                            disabled={actionLoading}
                        />
                    </Field>
                </div>
            </div>
        </Dialog>
    );
};