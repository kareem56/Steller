@echo off
cd /d %~dp0

echo ===================================================
echo           Starting STELLAR Dashboard
echo ===================================================

if not exist .venv\Scripts\python.exe (
  echo Setting up virtual environment...
  python -m venv --system-site-packages .venv 2>nul || py -m venv --system-site-packages .venv 2>nul || (echo Python is required. Install Python first. & pause & exit /b)
)

call .venv\Scripts\activate

echo Checking dependencies...
python -m pip install -r requirements.txt --quiet --no-warn-script-location

echo Freeing port 8000 if occupied...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING') do taskkill /f /pid %%a >nul 2>&1

echo Opening browser...
start "" http://127.0.0.1:8000

echo Starting server...
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
pause
