@echo off
REM TokenForge Launcher — Windows
cd /d "%~dp0"

if not exist "venv" (
    echo Run setup.bat first!
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
echo Starting TokenForge on http://localhost:5070
echo Press Ctrl+C to stop
python web_app.py
