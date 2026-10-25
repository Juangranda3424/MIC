from sqlalchemy import Column, Integer, String, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from core.database import Base

class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    camera_name = Column(String, nullable=False)
    location = Column(String, nullable=True)
    stream_url = Column(String, nullable=False)
    status = Column(String, default="active")
    registered_at = Column(DateTime(timezone=True), server_default=func.now())
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    # Relationships
    registered_by_user = relationship("User", back_populates="cameras")
    alerts = relationship("Alert", back_populates="camera")