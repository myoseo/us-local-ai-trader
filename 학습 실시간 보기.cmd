@echo off
chcp 65001 >nul
title DoRA Training Live
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment .venv is missing.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u -X utf8 -m training.watch
if errorlevel 1 pause
