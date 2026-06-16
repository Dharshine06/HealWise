# HealWise Backend

FastAPI + SQLite backend for HealWise.

## Run

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Edit and add GEMINI_API_KEY
uvicorn main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | /api/auth/register | Register |
| POST | /api/auth/login | Login |
| GET | /api/auth/me | Profile |
| POST | /api/sessions | Create session |
| GET | /api/sessions | List sessions |
| POST | /api/analysis | Text/voice analysis |
| POST | /api/analysis/image | Image analysis |
| GET | /api/emergency/services | Nearby services |
| GET | /api/emergency/hotlines | Hotline numbers |
| POST | /api/reports | Generate PDF |
| GET | /api/reports/{id}/download | Download PDF |
