@echo off
cd /d "%~dp0"
if exist "HandwritingAutomator.exe" (
    start "" "HandwritingAutomator.exe"
    exit /b 0
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "app.py"
    exit /b 0
)
python app.py
