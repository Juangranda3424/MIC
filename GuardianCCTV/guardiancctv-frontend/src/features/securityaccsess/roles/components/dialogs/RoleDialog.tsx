import { Dialog } from "primereact/dialog";
import { Button } from "primereact/button";
import { InputText } from "primereact/inputtext";
import { InputTextarea } from "primereact/inputtextarea";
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
    inputIcon: { position: "absolute", top: "1.2rem", left: "0.85rem", transform: "translateY(-50%)", color: "var(--text-color-secondary)", zIndex: 1 },
    input: { width: "100%", paddingLeft: "2.5rem" },
    textareaIcon: { position: "absolute", top: "1.2rem", left: "0.85rem", color: "var(--text-color-secondary)", zIndex: 1 },
    error: { display: "flex", alignItems: "center", gap: "0.3rem", color: DANGER, fontSize: "0.8rem" },
    footer: { display: "flex", justifyContent: "flex-end", gap: "0.75rem" }
};

const emptyRole = { id: null, name: "", description: "" };

const Field = ({ label, htmlFor, required, error, children }) => (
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

const SectionTitle = ({ icon, children }) => (
    <h3 style={styles.sectionTitle}>
        <i className={icon} /> {children}
    </h3>
);

export const RoleDialog = ({ visible, onHide, onSave, loading, role, setRole }) => {
    const current = role || emptyRole;
    const initialRef = useRef(null);
    
    useEffect(() => {
        if (visible) initialRef.current = { ...current };
    }, [visible, role]);

    const initial = initialRef.current;

    const errors = {
        name: !current.name?.trim() ? "El nombre del rol es obligatorio." : "",
        description: !current.description?.trim() ? "La descripción es obligatoria." : ""
    };

    const hasErrors = Object.values(errors).some(Boolean);

    // Solo se puede guardar si hay cambios respecto al valor original
    const isDirty = ["name", "description"].some(
        (field) => (current[field] ?? "") !== (initial?.[field] ?? "")
    );

    const canSave = !hasErrors && isDirty;

    const update = (field, value) => setRole({ ...current, [field]: value });

    const handleSave = () => {
        if (canSave) onSave();
    };

    const err = (field) => {
        const valueChanged = (current[field] ?? "") !== (initial?.[field] ?? "");
        return (current[field] || valueChanged) ? errors[field] : "";
    };

    const dialogHeader = (
        <div style={styles.header}>
            <div style={styles.headerIcon}>
                <i className="pi pi-shield" />
            </div>
            <div>
                <h2 style={styles.headerTitle}>Editar Rol</h2>
                <p style={styles.headerSubtitle}>
                    Modifica los detalles de este rol.
                </p>
            </div>
        </div>
    );

    const dialogFooter = (
        <div style={styles.footer}>
            <Button label="Cancelar" icon="pi pi-times" outlined severity="secondary" onClick={onHide} />
            <Button
                label="Actualizar"
                icon="pi pi-check"
                severity="warning"
                loading={loading}
                disabled={!canSave}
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
                    <SectionTitle icon="pi pi-id-card">Información del Rol</SectionTitle>
                    
                    <Field label="Nombre del Rol" htmlFor="name" required error={err("name")}>
                        <span style={styles.inputWrapper}>
                            <i className="pi pi-tag" style={styles.inputIcon} />
                            <InputText 
                                id="name"
                                value={current.name ?? ""}
                                onChange={(e) => update("name", e.target.value)}
                                placeholder="Ej: Administrador, Vendedor..."
                                className={err("name") ? "p-invalid" : ""}
                                style={styles.input}
                                autoFocus
                            />
                        </span>
                    </Field>

                    <Field label="Descripción" htmlFor="description" required error={err("description")}>
                        <span style={styles.inputWrapper}>
                            <i className="pi pi-align-left" style={styles.textareaIcon} />
                            <InputTextarea 
                                id="description"
                                rows={3}
                                value={current.description ?? ""}
                                onChange={(e) => update("description", e.target.value)}
                                placeholder="Breve descripción de los permisos de este rol..."
                                className={err("description") ? "p-invalid" : ""}
                                style={{ ...styles.input, paddingTop: "1rem", resize: "none" }}
                            />
                        </span>
                    </Field>
                </div>
            </div>
        </Dialog>
    );
};