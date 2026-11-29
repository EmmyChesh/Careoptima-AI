@echo off
setlocal
cd /d "%~dp0"
title CareOptima AI - Streamlit
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python 3.12 virtual environment...
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Python 3.12 was not found. Install 64-bit Python 3.12, then try again.
    pause
    exit /b 1
  )
)
if not exist ".venv\careoptima_ready.txt" (
  echo Installing CareOptima AI dependencies. This may take a few minutes.
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
  if errorlevel 1 (
    echo Installation failed. Check the internet connection and retry.
    pause
    exit /b 1
  )
  echo ready > ".venv\careoptima_ready.txt"
)
echo Starting CareOptima AI. Open http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app.py
pause
