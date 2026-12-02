@echo off
title STELLAR + AstroExplain AI Dashboard
set "PYTHONPATH=%~dp0"
cd /d "%~dp0steller22\stellar-dashboard"

echo ============================================================
echo   STELLAR XAI + Scientific Research RAG + Qwen2.5 LLM
echo   Opening http://127.0.0.1:8000 ...
echo ============================================================

start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
