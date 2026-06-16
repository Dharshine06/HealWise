import json
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from app.database import get_db
from app import models, schemas
from app.utils.auth import get_current_user
from app.services.emergency_service import get_services, get_hotlines

router = APIRouter(prefix="/api/emergency", tags=["Emergency"])


@router.get("/services")
def list_services(type: str = Query("hospitals"), q: str = Query("")):
    return {"services": get_services(type, q), "count": len(get_services(type, q))}


@router.get("/hotlines")
def list_hotlines():
    return {"hotlines": get_hotlines()}


@router.post("/log", status_code=201)
def log_search(payload: schemas.EmergencySearchRequest, db: Session = Depends(get_db),
               current_user: models.User = Depends(get_current_user)):
    services = get_services(payload.service_type, payload.location or "")
    record = models.EmergencySearch(
        session_id=payload.session_id, service_type=payload.service_type,
        location_query=payload.location or "", results_json=json.dumps(services))
    db.add(record); db.commit(); db.refresh(record)
    return {"message": "Logged", "id": record.id}
