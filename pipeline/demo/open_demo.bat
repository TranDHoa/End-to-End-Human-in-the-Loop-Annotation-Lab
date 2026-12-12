@echo off
rem Opens the demo for the examiners in its own maximised window (Edge app mode).
rem   open_demo.bat                            ..\run-2k if it exists, else this repository; port 8502
rem   open_demo.bat <pipeline folder> <port>   e.g. .work\pipeline_trial 8503
rem The server runs in a minimised window "Demo server"; close it to stop. It listens on 127.0.0.1 only.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%~1"
if "%ROOT%"=="" if exist "..\run-2k\pipeline\config.yaml" set "ROOT=%CD%\..\run-2k"
if "%ROOT%"=="" set "ROOT=%CD%"
set "PORT=%~2"
if "%PORT%"=="" set "PORT=8502"
set "URL=http://127.0.0.1:%PORT%"

curl -sf -o nul "%URL%/api/models" && goto open
start "Demo server (%PORT%)" /min ".venv\Scripts\python.exe" pipeline\demo\server.py --root "%ROOT%" --port %PORT%
for /l %%i in (1,1,60) do (
  timeout /t 1 /nobreak >nul
  curl -sf -o nul "%URL%/api/models" && goto open
)
echo The demo did not start within 60 seconds; read the "Demo server" window.
pause
exit /b 1

:open
start "" msedge --app=%URL% --start-maximized
