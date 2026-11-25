from typing import Literal
from pydantic import BaseModel


class AlertReviewDTO(BaseModel):
    """Resultado de revisar una alerta pendiente."""

    alert_status: Literal["confirmed", "false_alarm"]
