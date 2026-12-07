@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 "tools\review_reports.py" open %*
if errorlevel 1 pause
