# HealWise Frontend

React + Vite + TypeScript + Tailwind CSS frontend.

## Run

```bash
cd frontend
npm install
npm run dev
```

Opens at http://localhost:5173

Vite proxies `/api` → `http://localhost:8000` so backend must be running too.

## Pages

| Route | Page |
|-------|------|
| /login | Login / Register |
| / | Language selector |
| /health-type | Mental vs Physical |
| /input | Text / Voice / Image input |
| /analysis | AI results + tabs |
| /emergency | Hospitals, hotlines |
| /history | Past sessions |
