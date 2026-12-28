@echo off
cd /d "%~dp0"
rem The SAME script as test.bat -- n=6 fans out 6 concurrent streams (each answer gets its own file + tab).
set "PY=..\terminal\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" render_html.py --n 6 %*
if not defined STRATA_NO_PAUSE pause
