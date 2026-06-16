import json
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from app.database import get_db
from app import models, schemas
from app.utils.auth import get_current_user
from app.services.report_service import generate_health_report

router = APIRouter(prefix="/api/reports", tags=["Reports"])


@router.post("", response_model=schemas.ReportOut, status_code=201)
def create_report(payload: schemas.ReportRequest, db: Session = Depends(get_db),
                  current_user: models.User = Depends(get_current_user)):
    session = db.query(models.HealthSession).filter(
        models.HealthSession.id == payload.session_id,
        models.HealthSession.user_id == current_user.id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    analysis = db.query(models.HealthAnalysis).filter(
        models.HealthAnalysis.id == payload.analysis_id,
        models.HealthAnalysis.session_id == payload.session_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    def load(f):
        try: return json.loads(f) if f else []
        except: return []

    analysis_data = {
        "condition": analysis.condition, "confidence": analysis.confidence,
        "severity": analysis.severity, "description": analysis.description,
        "symptoms": load(analysis.symptoms_json),
        "recommendations": load(analysis.recommendations_json),
        "home_remedies": load(analysis.home_remedies_json),
        "diet_suggestions": load(analysis.diet_suggestions_json),
        "feature_importance": load(analysis.feature_importance_json),
        "warning": analysis.warning,
        "gad7_score": analysis.gad7_score, "phq_score": analysis.phq_score,
    }
    file_path = generate_health_report(current_user.name, current_user.email,
                                        session.health_type, analysis_data, session.id)
    report = models.HealthReport(user_id=current_user.id, session_id=session.id, file_path=file_path)
    db.add(report); db.commit(); db.refresh(report)
    return schemas.ReportOut(id=report.id, file_path=report.file_path,
                              download_url=f"/api/reports/{report.id}/download",
                              created_at=report.created_at)


@router.get("/{report_id}/download")
def download_report(report_id: int, db: Session = Depends(get_db),
                    current_user: models.User = Depends(get_current_user)):
    report = db.query(models.HealthReport).filter(
        models.HealthReport.id == report_id,
        models.HealthReport.user_id == current_user.id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    path = Path(report.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="File missing")
    return FileResponse(str(path), media_type="application/pdf", filename=path.name)


@router.get("")
def list_reports(db: Session = Depends(get_db), current_user: models.User = Depends(get_current_user)):
    reports = db.query(models.HealthReport).filter(
        models.HealthReport.user_id == current_user.id).all()
    return [{"id": r.id, "session_id": r.session_id,
              "download_url": f"/api/reports/{r.id}/download",
              "created_at": r.created_at.isoformat()} for r in reports]
