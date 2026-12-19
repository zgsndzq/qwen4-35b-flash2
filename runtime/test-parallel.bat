@echo off
cd /d "%~dp0"
rem The SAME script as test.bat -- n=1 is the single test, n>1 fans out (each answer gets its own file + tab).
set "PY=..\terminal\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" render_html.py --n 4 %*
if not defined STRATA_NO_PAUSE pause
