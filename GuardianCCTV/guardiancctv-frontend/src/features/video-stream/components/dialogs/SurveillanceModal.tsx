import { Dialog } from "primereact/dialog";
import { useAuth } from "../../../auth/context/AuthProvider";
import { CameraStreamCard } from "../card/CameraStreamCard";

export const SurveillanceModal = ({ visible, onHide, cameras }: any) => {
    const { auth } = useAuth();
    const token = auth?.accessToken || null;


        // Header
    const header = (
        <div className="flex items-center">
            <h3 className="font-extrabold">
                Guardian
                <span style={{ color: 'var(--primary-color)' }}>CCTV</span>
            </h3>
        </div>
    );
    
    const activeCameras = cameras?.filter((c: any) => c.status === "active") || [];

    return (
        <Dialog
            visible={visible}
            onHide={onHide}
            maximized
            modal
            header={header}
        >
            {activeCameras.length === 0 ? (
                <div className="surv-modal-empty">
                    <p>No hay cámaras seleccionadas para mostrar.</p>
                </div>
            ) : (
                <div className={`surv-modal-grid ${activeCameras.length === 1 ? 'surv-grid-single' : 'surv-grid-multi'}`}>
                    {activeCameras.map((camera: any) => (
                        <CameraStreamCard key={camera.id} camera={camera} token={token} />
                    ))}
                </div>
            )}
        </Dialog>
    );
};