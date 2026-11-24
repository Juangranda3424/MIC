type TagSeverity = "success" | "info" | "warning" | "danger";

export const LEVEL_LABELS: Record<string, string> = {
    High: "Alto",
    Medium: "Medio",
    Low: "Bajo"
};

export const STATUS_LABELS: Record<string, string> = {
    pending: "Pendiente",
    confirmed: "Confirmada",
    false_alarm: "Falsa alarma"
};

const STATUS_SEVERITY: Record<string, TagSeverity> = {
    pending: "warning",
    confirmed: "danger",
    false_alarm: "success"
};

export const levelLabel = (level: string) => LEVEL_LABELS[level] ?? level;
export const statusLabel = (status: string) => STATUS_LABELS[status] ?? status;
export const statusSeverity = (status: string): TagSeverity => STATUS_SEVERITY[status] ?? "info";
