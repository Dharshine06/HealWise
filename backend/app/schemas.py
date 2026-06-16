from datetime import datetime
from typing import Optional, List, Dict
from pydantic import BaseModel, EmailStr, Field


class UserRegister(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6)
    preferred_language: str = "en"


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: int
    name: str
    email: str
    preferred_language: str
    created_at: datetime

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class SessionCreate(BaseModel):
    health_type: str
    language: str = "en"


class SessionOut(BaseModel):
    id: int
    health_type: str
    language: str
    created_at: datetime

    class Config:
        from_attributes = True


class AnalysisRequest(BaseModel):
    session_id: int
    input_type: str
    content: str
    health_type: str
    language: str = "en"


class AnalysisOut(BaseModel):
    id: int
    session_id: int
    input_type: str
    condition: Optional[str]
    confidence: Optional[float]
    severity: Optional[str]
    description: Optional[str]
    symptoms: List[str]
    recommendations: List[str]
    home_remedies: List[str]
    diet_suggestions: List[str]
    feature_importance: Dict[str, float]
    warning: Optional[str]
    gad7_score: Optional[int]
    phq_score: Optional[int]
    created_at: datetime

    class Config:
        from_attributes = True


class EmergencySearchRequest(BaseModel):
    session_id: int
    service_type: str
    location: Optional[str] = None
    health_type: str = "physical"


class ReportRequest(BaseModel):
    session_id: int
    analysis_id: int


class ReportOut(BaseModel):
    id: int
    file_path: str
    download_url: str
    created_at: datetime

    class Config:
        from_attributes = True


class HistoryItem(BaseModel):
    session_id: int
    health_type: str
    language: str
    condition: Optional[str]
    severity: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True
