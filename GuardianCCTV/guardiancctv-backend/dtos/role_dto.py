from pydantic import BaseModel, field_validator


class RoleDTO(BaseModel):
    name: str
    description: str

    @field_validator("name")
    @classmethod
    def name_must_not_be_empty(cls, value: str) -> str:
        """Valida que el nombre del rol no esté vacío."""
        if not value.strip():
            raise ValueError("El nombre del rol no puede estar vacío.")
        return value

    @field_validator("description")
    @classmethod
    def description_must_not_be_empty(cls, value: str) -> str:
        """Valida que la descripción del rol no esté vacía."""
        if not value.strip():
            raise ValueError("La descripción del rol no puede estar vacía.")
        return value