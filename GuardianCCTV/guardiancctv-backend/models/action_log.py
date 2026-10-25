from sqlalchemy import Column, Integer, DateTime, ForeignKey, Text    
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from core.database import Base


class ActionLog(Base):
    __tablename__ = "action_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    action = Column(Text, nullable=False)
    registered_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    user = relationship("User", back_populates="action_logs")