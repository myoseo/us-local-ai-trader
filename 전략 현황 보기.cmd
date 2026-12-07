@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -m us_trader dashboard --mode live
if errorlevel 1 pause
