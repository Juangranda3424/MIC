from sqlalchemy import Column, Integer, String, DateTime, ForeignKey    
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from core.database import Base


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    critical_level = Column(String, nullable=False)  # e.g., Low, Medium, High
    alert_status = Column(String, default="pending")
    reviewer_user_id = Column(Integer, ForeignKey("users.id"), nullable=True)

    # Relationships
    camera = relationship("Camera", back_populates="alerts")
    reviewer_user = relationship("User", back_populates="reviewed_alerts")