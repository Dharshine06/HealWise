from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, Float, Boolean, DateTime, ForeignKey, Enum as SAEnum
from sqlalchemy.orm import relationship
import enum
from app.database import Base


class HealthType(str, enum.Enum):
    mental = "mental"
    physical = "physical"


class InputType(str, enum.Enum):
    text = "text"
    voice = "voice"
    image = "image"


class Severity(str, enum.Enum):
    mild = "mild"
    moderate = "moderate"
    severe = "severe"


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    preferred_language = Column(String(10), default="en")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    sessions = relationship("HealthSession", back_populates="user", cascade="all, delete-orphan")
    reports = relationship("HealthReport", back_populates="user", cascade="all, delete-orphan")


class HealthSession(Base):
    __tablename__ = "health_sessions"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    health_type = Column(SAEnum(HealthType), nullable=False)
    language = Column(String(10), default="en")
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="sessions")
    analyses = relationship("HealthAnalysis", back_populates="session", cascade="all, delete-orphan")
    emergency_searches = relationship("EmergencySearch", back_populates="session", cascade="all, delete-orphan")
    reports = relationship("HealthReport", back_populates="session", cascade="all, delete-orphan")


class HealthAnalysis(Base):
    __tablename__ = "health_analyses"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("health_sessions.id"), nullable=False)
    input_type = Column(SAEnum(InputType), nullable=False)
    raw_input = Column(Text)
    image_path = Column(String(512))
    condition = Column(String(255))
    confidence = Column(Float)
    severity = Column(SAEnum(Severity))
    description = Column(Text)
    symptoms_json = Column(Text)
    recommendations_json = Column(Text)
    home_remedies_json = Column(Text)
    diet_suggestions_json = Column(Text)
    feature_importance_json = Column(Text)
    warning = Column(Text)
    gad7_score = Column(Integer)
    phq_score = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("HealthSession", back_populates="analyses")


class EmergencySearch(Base):
    __tablename__ = "emergency_searches"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("health_sessions.id"), nullable=False)
    service_type = Column(String(50))
    location_query = Column(String(255))
    results_json = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("HealthSession", back_populates="emergency_searches")


class HealthReport(Base):
    __tablename__ = "health_reports"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    session_id = Column(Integer, ForeignKey("health_sessions.id"), nullable=False)
    file_path = Column(String(512))
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="reports")
    session = relationship("HealthSession", back_populates="reports")
