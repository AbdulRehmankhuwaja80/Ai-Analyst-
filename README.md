# Agentic AI Data Analyst

Multi-agent AI system for natural language data analysis. No Docker required.

---

## Quick Start (Windows)

### Step 1 — Install Ollama and pull the model
Download from https://ollama.ai and install, then run:
```
ollama pull llama3
```

### Step 2 — Install Python dependencies
Open a terminal in the `agentic_analyst` folder and run:
```
pip install -r requirements.txt
```

### Step 3 — Start the backend
Double-click `start_backend.bat`
OR run manually:
```
cd agentic_analyst
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Wait until you see: `Application startup complete`

### Step 4 — Start the frontend (new terminal)
Double-click `start_frontend.bat`
OR run manually:
```
cd agentic_analyst
streamlit run frontend/app.py
```

Open http://localhost:8501 in your browser.

---

## Database
Uses **SQLite by default** — no MySQL, no Docker, no setup needed.
A file called `analyst.db` is created automatically in the `agentic_analyst` folder.

To switch to MySQL later, set the environment variable:
```
DATABASE_URL=mysql+pymysql://user:password@localhost:3306/analyst_db
```

---

## Project Structure
```
agentic_analyst/
├── backend/
│   ├── main.py                    ← FastAPI entry point
│   ├── agents/                    ← 7 AI agents
│   ├── api/routes/                ← API endpoints
│   ├── database/                  ← SQLite/SQLAlchemy
│   ├── models/                    ← ORM models
│   ├── schemas/                   ← Pydantic schemas
│   └── services/                  ← LLM + dataset services
├── frontend/
│   ├── app.py                     ← Home page (run this)
│   └── pages/                     ← Explorer, Chat, Dashboard, Reports
├── uploads/                       ← Uploaded datasets
├── reports/                       ← Generated PDFs
└── requirements.txt
```

---

## Deploy to Streamlit Cloud
1. Push this repo to GitHub
2. Go to share.streamlit.io → New app
3. Set **Main file path** to: `agentic_analyst/frontend/app.py`
4. Add secret in Streamlit Cloud settings:
   ```
   API_BASE = "https://your-backend-url.com"
   ```
5. Deploy your FastAPI backend separately (Railway, Render, fly.io)
