@echo off
echo ==========================================
echo   Agentic AI Data Analyst — Backend
echo ==========================================
echo.

cd /d "%~dp0agentic_analyst"

echo Installing/checking dependencies...
pip install -r requirements.txt --quiet

echo.
echo Starting FastAPI backend on http://localhost:8000
echo API docs available at http://localhost:8000/docs
echo.
echo Press Ctrl+C to stop.
echo.

uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
pause
