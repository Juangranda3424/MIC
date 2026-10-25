import { Card } from "primereact/card";
import { Tag } from "primereact/tag";
import { ProgressSpinner } from "primereact/progressspinner";
import { useVideoStream } from "../../hooks/useVideoStream";

export const CameraStreamCard = ({ camera, token }: { camera: any; token: string | null }) => {
    const { frame, isConnecting } = useVideoStream(camera?.id, token);
    const isLive = !!frame;

    const header = (
        <div
            style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "0.75rem",
                padding: "0.75rem 1rem",
            }}
        >
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", minWidth: 0 }}>
                <i className="pi pi-video" style={{ color: "var(--text-color-secondary)" }} />
                <strong
                    title={camera.camera_name}
                    style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                >
                    {camera.camera_name}
                </strong>
            </div>

            <Tag
                value={isLive ? "EN VIVO" : "OFFLINE"}
                icon={isLive ? "pi pi-circle-fill" : "pi pi-power-off"}
                severity={isLive ? "danger" : "secondary"}
                rounded
            />
        </div>
    );

    return (
        <Card
            header={header}
            pt={{
                body: { style: { padding: 0 } },
                content: { style: { padding: 0 } },
            }}
            style={{ overflow: "hidden" }}
        >
            {/* Contenedor de video: aspectRatio le da la altura */}
            <div
                style={{
                    position: "relative",
                    width: "100%",
                    aspectRatio: "16 / 9",
                    background: "#000",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                }}
            >
                {isConnecting && (
                    <div
                        style={{
                            position: "absolute",
                            inset: 0,
                            zIndex: 1,
                            display: "flex",
                            flexDirection: "column",
                            alignItems: "center",
                            justifyContent: "center",
                            gap: "0.5rem",
                            background: "rgba(0,0,0,0.55)",
                            color: "#e5e7eb",
                        }}
                    >
                        <ProgressSpinner style={{ width: "2.5rem", height: "2.5rem" }} strokeWidth="4" />
                        <span style={{ fontSize: "0.8rem" }}>Conectando...</span>
                    </div>
                )}

                {frame ? (
                    <img
                        src={frame}
                        alt={`Stream ${camera.camera_name}`}
                        style={{ display: "block", width: "100%", height: "100%", objectFit: "contain" }}
                    />
                ) : (
                    !isConnecting && (
                        <div
                            style={{
                                display: "flex",
                                flexDirection: "column",
                                alignItems: "center",
                                gap: "0.5rem",
                                color: "#6b7280",
                            }}
                        >
                            <i className="pi pi-eye-slash" style={{ fontSize: "1.75rem" }} />
                            <span style={{ fontSize: "0.85rem" }}>Sin señal</span>
                        </div>
                    )
                )}
            </div>
        </Card>
    );
};