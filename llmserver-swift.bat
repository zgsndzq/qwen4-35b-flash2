@echo off
cd /d "%~dp0"

set "CONFIG=llmserver-swift.json"
set "PORT=18082"
rem PY: the project venv if terminal/setup.py made one, else python from PATH
set "PY=%~dp0terminal\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem bin: strata.exe and the CUDA/MSVC DLLs it loads live there
set "PATH=%~dp0bin;%PATH%"

rem Only THIS entry's own instance goes down: whoever holds this port, with its children.
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo port %PORT% is held by pid %%P, stopping it
    taskkill /F /T /PID %%P >nul 2>&1
)
rem A stray engine left by a crashed run still holds VRAM. It is swept only when asked
rem (STRATA_KILL_STRAY=1), so starting one entry never takes another entry's engine down.
if "%STRATA_KILL_STRAY%"=="1" (
    taskkill /F /IM strata.exe >nul 2>&1
    taskkill /F /IM strata-poly.exe >nul 2>&1
    taskkill /F /IM strata-poly-p11.exe >nul 2>&1
    rem ping rather than timeout: timeout refuses a redirected stdin and exits at once
    ping -n 3 127.0.0.1 >nul
)

title strata-server %CONFIG% :%PORT%
"%PY%" "%~dp0terminal\serve\server.py" --engine strata --config "%~dp0%CONFIG%" --port %PORT%
if not defined STRATA_NO_PAUSE pause
