import { Button } from "primereact/button";
import { Card } from "primereact/card";
import { Tag } from "primereact/tag";
import { ProgressSpinner } from "primereact/progressspinner";
import { Checkbox } from "primereact/checkbox";

interface CamerasTableProps {
    cameras: any[];
    loading: boolean;
    onOpenNew: () => void;
    onEdit: (camera: any) => void;
    onOpenSurveillance: () => void;
    selectedCameras: any[];
    setSelectedCameras: (cameras: any[]) => void;
}

export const CamerasTable = ({ cameras, loading, onOpenNew, onEdit, onOpenSurveillance, selectedCameras, setSelectedCameras }: CamerasTableProps) => {
    
    const formatDate = (value: string) => {
        if (!value) return "Sin fecha";
        const date = new Date(value);
        return `${date.toLocaleDateString()} ${date.toLocaleTimeString()}`;
    };

    const onCameraSelect = (e: any, camera: any) => {
        let _selectedCameras = [...selectedCameras];
        if (e.checked) {
            if (_selectedCameras.length < 2) {
                _selectedCameras.push(camera);
            }
        } else {
            _selectedCameras = _selectedCameras.filter(c => c.id !== camera.id);
        }
        setSelectedCameras(_selectedCameras);
    };

    const renderCard = (camera: any) => {
        const isActive = camera.status === "active";
        const isSelected = selectedCameras.some(c => c.id === camera.id);
        const disabledSelection = (!isSelected && selectedCameras.length >= 2) || !isActive;

        return (
            <Card 
                key={camera.id ?? camera.camera_name} 
                className={`cam-card ${isSelected ? 'cam-card-selected' : 'cam-card-default'}`}
            >
                <div className="cam-card-content">
                    <div className="cam-card-header">
                        <div className="cam-card-title-wrapper">
                            <div className={`cam-icon-wrapper ${isSelected ? 'cam-icon-selected' : 'cam-icon-default'}`}>
                                <i className="pi pi-video" />
                            </div>
                            <div className="cam-title-info">
                                <strong className="cam-title-text">
                                    {camera.camera_name}
                                </strong>
                                <Tag
                                    className="cam-tag"
                                    value={camera.status.toUpperCase()}
                                    severity={isActive ? "success" : "danger"}
                                />
                            </div>
                        </div>
                        
                        <Checkbox 
                            checked={isSelected} 
                            onChange={(e) => onCameraSelect(e, camera)} 
                            disabled={disabledSelection} 
                            tooltip={!isActive ? "Cámara inactiva" : disabledSelection ? "Máximo 2 cámaras" : "Seleccionar para ver"}
                            tooltipOptions={{ position: 'top' }}
                        />
                    </div>

                    <div className="cam-info-section">
                        <span className="cam-info-item">
                            <i className="pi pi-map-marker cam-info-icon" />
                            {camera.location}
                        </span>
                        <span className="cam-info-item">
                            <i className="pi pi-calendar cam-info-icon" />
                            {formatDate(camera.registered_at)}
                        </span>
                    </div>

                    <div className="cam-card-actions">
                        <Button
                            icon="pi pi-pencil"
                            label="Editar"
                            size="small"
                            outlined
                            severity="secondary"
                            onClick={() => onEdit(camera)}
                        />
                    </div>
                </div>
            </Card>
        );
    };

    return (
        <div className="cam-content">
            <div className="cam-header-actions m-05">
                <div className="cam-header-group">
                    <span className="cam-header-title">Seleccionadas:</span>
                    <Tag value={`${selectedCameras.length} / 2`} severity={selectedCameras.length === 2 ? "warning" : "info"} rounded />
                </div>
                <div className="cam-header-group">
                    <Button 
                        label="Ver Videovigilancia" 
                        icon="pi pi-video" 
                        onClick={onOpenSurveillance} 
                        severity="danger" 
                        disabled={selectedCameras.length === 0}
                        tooltip={selectedCameras.length === 0 ? "Selecciona al menos 1 cámara" : ""}
                    />
                    <Button label="Nueva Cámara" icon="pi pi-plus" onClick={onOpenNew} />
                </div>
            </div>

            {loading ? (
                <div className="cam-loading">
                    <ProgressSpinner />
                </div>
            ) : cameras.length === 0 ? (
                <div className="cam-empty-state">
                    <i className="pi pi-video cam-empty-icon"></i>
                    <p className="cam-empty-text">No se encontraron cámaras registradas.</p>
                </div>
            ) : (
                <div className="cam-grid">
                    {cameras.map(renderCard)}
                </div>
            )}
        </div>
    );
};