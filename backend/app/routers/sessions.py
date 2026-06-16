from typing import List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from app import models, schemas
from app.utils.auth import get_current_user

router = APIRouter(prefix="/api/sessions", tags=["Sessions"])


@router.post("", response_model=schemas.SessionOut, status_code=201)
def create_session(payload: schemas.SessionCreate, db: Session = Depends(get_db),
                   current_user: models.User = Depends(get_current_user)):
    session = models.HealthSession(user_id=current_user.id,
                                    health_type=payload.health_type, language=payload.language)
    db.add(session); db.commit(); db.refresh(session)
    return session


@router.get("", response_model=List[schemas.HistoryItem])
def list_sessions(db: Session = Depends(get_db),
                  current_user: models.User = Depends(get_current_user),
                  limit: int = 20, offset: int = 0):
    sessions = (db.query(models.HealthSession)
                .filter(models.HealthSession.user_id == current_user.id)
                .order_by(models.HealthSession.created_at.desc())
                .offset(offset).limit(limit).all())
    history = []
    for s in sessions:
        latest = (db.query(models.HealthAnalysis)
                  .filter(models.HealthAnalysis.session_id == s.id)
                  .order_by(models.HealthAnalysis.created_at.desc()).first())
        history.append(schemas.HistoryItem(
            session_id=s.id, health_type=s.health_type, language=s.language,
            condition=latest.condition if latest else None,
            severity=latest.severity if latest else None,
            created_at=s.created_at))
    return history


@router.get("/{session_id}")
def get_session(session_id: int, db: Session = Depends(get_db),
                current_user: models.User = Depends(get_current_user)):
    session = db.query(models.HealthSession).filter(
        models.HealthSession.id == session_id,
        models.HealthSession.user_id == current_user.id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    analyses = db.query(models.HealthAnalysis).filter(
        models.HealthAnalysis.session_id == session_id).all()
    return {"session": session, "analyses": analyses}
