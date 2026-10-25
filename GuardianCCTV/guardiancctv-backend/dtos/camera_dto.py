from pydantic import BaseModel, field_validator


class CameraDTO(BaseModel):
    camera_name: str
    location: str
    stream_url: str
    status: str
    user_id: int

    @field_validator("camera_name")
    @classmethod
    def camera_name_must_not_be_empty(cls, value: str) -> str:
        """Valida que el nombre de la cámara no esté vacío."""
        if not value.strip():
            raise ValueError("El nombre de la cámara no puede estar vacío.")
        return value

    @field_validator("location")
    @classmethod
    def location_must_not_be_empty(cls, value: str) -> str:
        """Valida que la ubicación de la cámara no esté vacía."""
        if not value.strip():
            raise ValueError("La ubicación de la cámara no puede estar vacía.")
        return value

    @field_validator("stream_url")
    @classmethod
    def stream_url_must_not_be_empty(cls, value: str) -> str:
        """Valida que la URL del stream de la cámara no esté vacía."""
        if not value.strip():
            raise ValueError("La URL del stream de la cámara no puede estar vacía.")
        return value

    @field_validator("status")
    @classmethod
    def status_must_not_be_empty(cls, value: str) -> str:
        """Valida que el estado de la cámara no esté vacío."""
        if not value.strip():
            raise ValueError("El estado de la cámara no puede estar vacío.")
        return value

    @field_validator("user_id")
    @classmethod
    def user_id_must_be_positive(cls, value: int) -> int:
        """Valida que el ID del usuario sea un número positivo."""
        if value <= 0:
            raise ValueError("El ID del usuario debe ser un número positivo.")
        return value