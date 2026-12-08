@echo off
cd /d "%~dp0"

rem Config with the model paths. Edit the six paths in it, nothing else.
set "CONFIG=llmserver-qwen4.json"
set "PORT=18080"
set "PY=%~dp0python\python.exe"

if not exist "%PY%" (
  echo Missing python\python.exe. Extract the whole archive, not only this file.
  pause
  exit /b 1
)
if not exist "%CONFIG%" (
  echo Missing %CONFIG%.
  pause
  exit /b 1
)

rem The port comes first: whoever holds it goes down before we bind.
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo port %PORT% is held by pid %%P, stopping it
    taskkill /F /T /PID %%P >nul 2>&1
)
rem A stray engine on another port still holds VRAM, so the name sweep is the second pass.
taskkill /F /IM strata.exe >nul 2>&1
ping -n 2 127.0.0.1 >nul

title strata-server %CONFIG% :%PORT%
"%PY%" "%~dp0serve\server.py" --engine strata --config "%CONFIG%" --port %PORT%
if not defined STRATA_NO_PAUSE pause
