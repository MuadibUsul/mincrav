@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================================
echo   MC-AutoStudio - Local 3D Minecraft Animation Studio
echo ========================================================

set "PY_EXE=%~dp0runtime\python\python.exe"
if not exist "%PY_EXE%" (
    echo [INFO] Embedded Python not found at .\runtime\python\python.exe
    echo [INFO] Falling back to local development Python...
    set "PY_EXE=python"
)

"%PY_EXE%" runtime\check_runtime.py
echo.
echo [INFO] Starting FastAPI Workbench at http://127.0.0.1:8765 ...
start "" "http://127.0.0.1:8765"
"%PY_EXE%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8765
endlocal
