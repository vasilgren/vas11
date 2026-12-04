@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run 01_install_and_test.bat first.
  pause
  exit /b 1
)
if not defined DASHBOARD_PASSWORD (
  echo Set DASHBOARD_PASSWORD in your local Windows environment first.
  echo Use your own unique password of at least 12 characters.
  pause
  exit /b 1
)
echo Review Coinbase and Binance public market-data terms before proceeding.
choice /C YN /M "Do you agree to permitted non-commercial research use"
if errorlevel 2 exit /b 1
set "ACCEPT_RESEARCH_TERMS=yes"
set "LAB_DATA_DIR=%~dp0local_state"
echo Dashboard: http://127.0.0.1:8080 -- username viewer
".venv\Scripts\python.exe" lab.py --local --port 8080
pause
