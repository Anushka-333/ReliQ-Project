@echo off
title ReliQ - Interactive UI (React + Vite)
echo =======================================================
echo       ReliQ: Reliable Small Language Model Platform
echo                 React Frontend Client
echo =======================================================
cd /d "%~dp0frontend"

if not exist "node_modules" (
    echo [INFO] First-time setup: Installing frontend dependencies...
    call npm install
)

echo [INFO] Starting Vite development server on http://localhost:5173 ...
call npm run dev
pause
