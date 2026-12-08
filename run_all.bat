@echo off
title ReliQ Platform Launcher
echo =======================================================
echo       ReliQ: Reliable Small Language Model Platform
echo              One-Click Full Stack Launcher
echo =======================================================
echo.
echo [1/3] Launching FastAPI Backend Server in new window...
start "ReliQ Backend" cmd /k "%~dp0run_backend.bat"

echo [2/3] Launching React Frontend Server in new window...
start "ReliQ Frontend" cmd /k "%~dp0run_frontend.bat"

echo [3/3] Waiting 4 seconds for services to initialize...
timeout /t 4 /nobreak >nul

echo Opening ReliQ Platform in your browser...
start http://localhost:5173

echo.
echo =======================================================
echo ReliQ is running!
echo - Web UI:       http://localhost:5173
echo - Backend API:  http://127.0.0.1:8001
echo - Swagger Docs: http://127.0.0.1:8001/docs
echo =======================================================
echo Keep the backend and frontend command windows open while using ReliQ.
pause
