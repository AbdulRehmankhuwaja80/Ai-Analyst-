@echo off
echo ==========================================
echo   Agentic AI Data Analyst — Frontend
echo ==========================================
echo.

cd /d "%~dp0agentic_analyst"

echo Starting Streamlit frontend on http://localhost:8501
echo.
echo Make sure the backend is already running!
echo Press Ctrl+C to stop.
echo.

streamlit run frontend/app.py
pause
