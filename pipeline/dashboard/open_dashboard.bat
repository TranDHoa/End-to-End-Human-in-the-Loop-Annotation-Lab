@echo off
rem Opens the pipeline dashboard in its own maximised window (Edge app mode).
rem   open_dashboard.bat                         this repository, port 8501
rem   open_dashboard.bat <pipeline folder> <port>   e.g. .work\pipeline_trial 8502
rem The server runs in a minimised window "Pipeline dashboard server"; close it to stop.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%~1"
if "%ROOT%"=="" set "ROOT=%CD%"
set "PORT=%~2"
if "%PORT%"=="" set "PORT=8501"
set "URL=http://127.0.0.1:%PORT%"

curl -sf -o nul "%URL%/_stcore/health" && goto open
start "Pipeline dashboard server (%PORT%)" /min ".venv\Scripts\streamlit.exe" run pipeline\dashboard\app.py --server.headless true --server.port %PORT% -- --root "%ROOT%"
for /l %%i in (1,1,60) do (
  timeout /t 1 /nobreak >nul
  curl -sf -o nul "%URL%/_stcore/health" && goto open
)
echo The dashboard did not start within 60 seconds; read the "Pipeline dashboard server" window.
pause
exit /b 1

:open
start "" msedge --app=%URL% --start-maximized
