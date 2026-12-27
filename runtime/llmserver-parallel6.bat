@echo off
rem Launcher lives in src/runtime; ROOT is the src folder one level up.
set "ROOT=%~dp0.."
cd /d "%ROOT%"

set "CONFIG=llmserver-parallel6.json"
set "PORT=18080"
set "PY=%ROOT%\terminal\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "PATH=%ROOT%\bin;%PATH%"

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo port %PORT% is held by pid %%P, stopping it
    taskkill /F /T /PID %%P >nul 2>&1
)
if "%STRATA_KILL_STRAY%"=="1" (
    taskkill /F /IM strata.exe >nul 2>&1
    taskkill /F /IM strata-poly.exe >nul 2>&1
    taskkill /F /IM strata-poly-p11.exe >nul 2>&1
    ping -n 3 127.0.0.1 >nul
)

title strata-server llmserver-parallel6.json :%PORT%
"%PY%" "%ROOT%\terminal\serve\server.py" --engine strata --config "%ROOT%\runtime\%CONFIG%" --port %PORT%
set "EXITCODE=%ERRORLEVEL%"
echo.
echo [strata] server exited with code %EXITCODE% - press any key to close this window...
pause >nul
