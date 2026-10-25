import { useEffect, useState } from "react";
import { useCamera } from "../../hooks/useCamera";
import { HeaderLayout } from "../../../../components/ui/HeaderLayout";
import { CamerasTable } from "../../components/tables/CamerasTable";
import { CamerasDialog } from "../dialogs/CamerasDialog";
import { SurveillanceModal } from "../dialogs/SurveillanceModal";

const emptyCamera = {
    camera_name: '',
    location: '',
    stream_url: '',
    status: 'active',
    user_id: 1
};

export const CamerasContainer = () => {
    const { cameras, loading, actionLoading, getAllCamera, insertCamera, updateCamera } = useCamera();

    const [cameraDialog, setCameraDialog] = useState(false);
    const [camera, setCamera] = useState(emptyCamera);
    const [isEdit, setIsEdit] = useState(false);
    const [selectedId, setSelectedId] = useState(null);

    const [surveillanceVisible, setSurveillanceVisible] = useState(false);
    const [selectedCameras, setSelectedCameras] = useState<any[]>([]);

    useEffect(() => {
        getAllCamera();
    }, []);

    const openNew = () => {
        setCamera(emptyCamera);
        setIsEdit(false);
        setCameraDialog(true);
    };

    const editCamera = (rowData: any) => {
        setCamera({ ...rowData });
        setSelectedId(rowData.id);
        setIsEdit(true);
        setCameraDialog(true);
    };

    const hideDialog = () => {
        setCameraDialog(false);
    };

    const handleSave = async () => {
        let success = false;
        if (isEdit) {
            success = await updateCamera(selectedId, camera);
        } else {
            success = await insertCamera(camera);
        }
        if (success) {
            hideDialog();
        }
    };

    return (
        <div className="cam-container">
            <div className="cam-content">
                
                <HeaderLayout title="Cámaras" />

                <CamerasTable 
                    cameras={cameras}
                    loading={loading}
                    onOpenNew={openNew}
                    onEdit={editCamera}
                    onOpenSurveillance={() => setSurveillanceVisible(true)}
                    selectedCameras={selectedCameras}
                    setSelectedCameras={setSelectedCameras}
                />
            </div>

            <CamerasDialog 
                visible={cameraDialog}
                isEdit={isEdit}
                camera={camera}
                setCamera={setCamera}
                onHide={hideDialog}
                onSave={handleSave}
                actionLoading={actionLoading}
            />

            <SurveillanceModal 
                visible={surveillanceVisible} 
                onHide={() => setSurveillanceVisible(false)} 
                cameras={selectedCameras} 
            />
        </div>
    );
};