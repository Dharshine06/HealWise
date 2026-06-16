import json, uuid, base64
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from app.database import get_db
from app import models, schemas
from app.utils.auth import get_current_user
from app.services.gemini_service import analyze_health

UPLOAD_DIR = Path("uploads/images")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

router = APIRouter(prefix="/api/analysis", tags=["Analysis"])


@router.post("", response_model=schemas.AnalysisOut, status_code=201)
async def run_analysis(payload: schemas.AnalysisRequest, db: Session = Depends(get_db),
                       current_user: models.User = Depends(get_current_user)):
    session = db.query(models.HealthSession).filter(
        models.HealthSession.id == payload.session_id,
        models.HealthSession.user_id == current_user.id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    result = await analyze_health(payload.health_type, payload.input_type,
                                   payload.content, payload.language)
    analysis = _save(db, payload.session_id, payload.input_type, payload.content, result)
    return _to_schema(analysis)


@router.post("/image", response_model=schemas.AnalysisOut, status_code=201)
async def run_image_analysis(
        session_id: int = Form(...), health_type: str = Form(...),
        language: str = Form("en"), description: Optional[str] = Form(""),
        file: UploadFile = File(...), db: Session = Depends(get_db),
        current_user: models.User = Depends(get_current_user)):
    session = db.query(models.HealthSession).filter(
        models.HealthSession.id == session_id,
        models.HealthSession.user_id == current_user.id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    ext = Path(file.filename).suffix.lower() if file.filename else ".jpg"
    safe_name = f"{uuid.uuid4().hex}{ext}"
    image_path = UPLOAD_DIR / safe_name
    contents = await file.read()
    with open(image_path, "wb") as f:
        f.write(contents)
    image_b64 = base64.b64encode(contents).decode()
    content = description or f"Image: {file.filename}"

    result = await analyze_health(health_type, "image", content, language, image_b64)
    analysis = _save(db, session_id, "image", content, result, str(image_path))
    return _to_schema(analysis)


@router.get("/{analysis_id}", response_model=schemas.AnalysisOut)
def get_analysis(analysis_id: int, db: Session = Depends(get_db),
                 current_user: models.User = Depends(get_current_user)):
    analysis = db.query(models.HealthAnalysis).filter(
        models.HealthAnalysis.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")
    session = db.query(models.HealthSession).filter(
        models.HealthSession.id == analysis.session_id,
        models.HealthSession.user_id == current_user.id).first()
    if not session:
        raise HTTPException(status_code=403, detail="Access denied")
    return _to_schema(analysis)


def _save(db, session_id, input_type, raw_input, result, image_path=None):
    analysis = models.HealthAnalysis(
        session_id=session_id, input_type=input_type, raw_input=raw_input,
        image_path=image_path,
        condition=result.get("condition"), confidence=result.get("confidence"),
        severity=result.get("severity"), description=result.get("description"),
        symptoms_json=json.dumps(result.get("symptoms", [])),
        recommendations_json=json.dumps(result.get("recommendations", [])),
        home_remedies_json=json.dumps(result.get("home_remedies", [])),
        diet_suggestions_json=json.dumps(result.get("diet_suggestions", [])),
        feature_importance_json=json.dumps(result.get("feature_importance", {})),
        warning=result.get("warning"),
        gad7_score=result.get("gad7_score"), phq_score=result.get("phq_score"))
    db.add(analysis); db.commit(); db.refresh(analysis)
    return analysis


def _load(field):
    if not field: return []
    try: return json.loads(field)
    except: return []


def _load_dict(field):
    if not field: return {}
    try: return json.loads(field)
    except: return {}


def _to_schema(a: models.HealthAnalysis) -> schemas.AnalysisOut:
    return schemas.AnalysisOut(
        id=a.id, session_id=a.session_id, input_type=a.input_type,
        condition=a.condition, confidence=a.confidence, severity=a.severity,
        description=a.description, symptoms=_load(a.symptoms_json),
        recommendations=_load(a.recommendations_json),
        home_remedies=_load(a.home_remedies_json),
        diet_suggestions=_load(a.diet_suggestions_json),
        feature_importance=_load_dict(a.feature_importance_json),
        warning=a.warning, gad7_score=a.gad7_score, phq_score=a.phq_score,
        created_at=a.created_at)
