@echo off
cd /d "%~dp0"

set "CONFIG=llmserver-abliterated.json"
set "PORT=18080"
set "PY=%~dp0terminal\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "PATH=%~dp0bin;%PATH%"

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo port %PORT% is held by pid %%P, stopping it
    taskkill /F /T /PID %%P >nul 2>&1
)

title strata-server %CONFIG% :%PORT%
"%PY%" "%~dp0terminal\serve\server.py" --engine strata --config "%~dp0%CONFIG%" --port %PORT%
if not defined STRATA_NO_PAUSE pause
