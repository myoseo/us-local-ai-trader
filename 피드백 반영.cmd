@echo off
chcp 65001 >nul
cd /d "%~dp0"
if "%~1"=="" (
  echo 평가 JSON 파일을 이 파일 위로 끌어다 놓으세요.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m us_trader feedback "%~1"
pause
