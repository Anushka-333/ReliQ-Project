@echo off
title ReliQ - Backend API Server (FastAPI)
echo =======================================================
echo       ReliQ: Reliable Small Language Model Platform
echo                 FastAPI Backend Server
echo =======================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found in .venv!
    echo Please ensure the Python virtual environment is set up.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
echo [INFO] Initializing FastAPI server on http://127.0.0.1:8001 ...
"%~dp0.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001 --reload
pause
