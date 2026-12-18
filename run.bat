@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [Dubsync] Erstelle virtuelle Python-Umgebung...
    python -m venv .venv
    if errorlevel 1 (
        echo [FEHLER] Python wurde nicht gefunden. Bitte Python 3.11+ installieren.
        pause
        exit /b 1
    )
    echo [Dubsync] Installiere Abhaengigkeiten...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [FEHLER] Installation fehlgeschlagen.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" main.py --gui
if errorlevel 1 (
    echo.
    echo [FEHLER] Dubsync wurde mit einem Fehler beendet.
    pause
)
