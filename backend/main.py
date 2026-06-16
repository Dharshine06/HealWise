from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from app.config import settings
from app.database import create_tables
from app.routers import auth, sessions, analysis, emergency, reports

app = FastAPI(
    title="HealWise API",
    description="AI-powered mental & physical health companion for semi-rural India.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create necessary folders
for folder in ("uploads/images", "reports"):
    Path(folder).mkdir(parents=True, exist_ok=True)

# ── API Routers (register FIRST before static mounts) ─────────────────────────
app.include_router(auth.router)
app.include_router(sessions.router)
app.include_router(analysis.router)
app.include_router(emergency.router)
app.include_router(reports.router)


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


@app.on_event("startup")
def on_startup():
    create_tables()
    print("✅ HealWise DB tables ready.")
    if Path("static/index.html").exists():
        print("✅ React frontend found — serving on http://localhost:8000")
    else:
        print("⚠️  React build not found. Run: cd frontend && npm run build")


# ── Serve uploaded files & reports ────────────────────────────────────────────
app.mount("/static/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/static/reports", StaticFiles(directory="reports"), name="reports")


# ── Serve React frontend (built) on ALL other routes ──────────────────────────
STATIC_DIR = Path("static")

if STATIC_DIR.exists():
    # Serve JS/CSS/assets from the React build
    app.mount("/assets", StaticFiles(directory="static/assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_react(full_path: str):
        """Return index.html for every non-API route so React Router works."""
        index = STATIC_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return {"error": "Frontend not built. Run: cd frontend && npm run build"}
else:
    @app.get("/", tags=["Health"])
    def root():
        return {
            "service": "HealWise API",
            "version": "1.0.0",
            "docs": "/docs",
            "note": "Frontend not built yet. cd frontend && npm run build"
        }
