import re
from typing import Optional
from pydantic import BaseModel, field_validator

PASSWORD_MIN_LENGTH = 12


def validate_password_strength(value: str) -> str:
    """Shift-Left: rechaza contraseñas débiles en el borde de la API."""
    if len(value) < PASSWORD_MIN_LENGTH:
        raise ValueError(f"La contraseña debe tener al menos {PASSWORD_MIN_LENGTH} caracteres.")
    if not re.search(r"[A-Z]", value):
        raise ValueError("La contraseña debe incluir al menos una letra mayúscula.")
    if not re.search(r"[a-z]", value):
        raise ValueError("La contraseña debe incluir al menos una letra minúscula.")
    if not re.search(r"\d", value):
        raise ValueError("La contraseña debe incluir al menos un número.")
    if not re.search(r"[^A-Za-z0-9\s]", value):
        raise ValueError("La contraseña debe incluir al menos un carácter especial.")
    return value


class RegisterDTO(BaseModel):
    name: str
    last_name: str
    email: str
    password: str
    role_id: int
    is_active: bool = True

    @field_validator("password")
    @classmethod
    def password_must_be_strong(cls, value: str) -> str:
        return validate_password_strength(value)


class UpdateUserDTO(BaseModel):
    name: str
    last_name: str
    email: str
    password: Optional[str] = None   # opcional al editar
    role_id: int
    is_active: bool = True

    @field_validator("password")
    @classmethod
    def password_must_be_strong(cls, value: Optional[str]) -> Optional[str]:
        if value is None or value == "":
            return None              # no se cambia la contraseña
        return validate_password_strength(value)


class LoginDTO(BaseModel):
    email: str
    password: str