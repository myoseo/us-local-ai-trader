@echo off
chcp 65001 >nul
title DoRA Resume
cd /d "%~dp0"
if not exist ".venv-dora\Scripts\python.exe" (
  echo Python environment .venv-dora is missing.
  pause
  exit /b 1
)
".venv-dora\Scripts\python.exe" -u -X utf8 -m training.pipeline resume
pause
