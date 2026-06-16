# HealWise – AI-Powered Health Companion

AI-powered mental & physical health companion for semi-rural India.

## Project Structure

```
healwise/
├── frontend/        # React + Vite + Tailwind CSS  (builds into backend/static)
├── backend/         # Python FastAPI + SQLite       (serves everything on :8000)
└── README.md
```

---

## ✅ Run Everything on Port 8000

### Step 1 — Setup & run Backend
```bash
cd backend
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac / Linux:
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Open .env and add your GEMINI_API_KEY
```

### Step 2 — Build Frontend (one time)
```bash
cd ../frontend
npm install
npm run build
```
This builds React and copies it into `backend/static/` automatically.

### Step 3 — Start the server
```bash
cd ../backend
uvicorn main:app --reload --port 8000
```

### ✅ Open http://localhost:8000

Everything runs on **one port** — FastAPI serves both the API and the React app.

---

## 🔑 Get Gemini API Key (free)
1. Go to https://aistudio.google.com/app/apikey
2. Click **Create API Key**
3. Paste it in `backend/.env` as `GEMINI_API_KEY=your_key_here`

---

## 🛠 Development Mode (optional — live reload)

If you want live frontend reload during development, run both separately:

```bash
# Terminal 1
cd backend &&  venv\Scripts\activate &&
uvicorn main:app --reload --port 8000 

# Terminal 2
cd frontend && npm run dev   # opens http://localhost:5173
```

Then use **http://localhost:5173** during dev, **http://localhost:8000** in production.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Vite, Tailwind CSS, TypeScript |
| Backend | Python FastAPI, SQLAlchemy, SQLite |
| AI | Google Gemini 1.5 Flash |
| Auth | JWT (python-jose + passlib bcrypt) |
| Reports | ReportLab PDF generation |
