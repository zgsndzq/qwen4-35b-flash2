@echo off
cd /d "%~dp0"
rem the project venv, the same python llmserver runs; else python from PATH
set "PY=..\terminal\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" render_html.py %*
if not defined STRATA_NO_PAUSE pause
