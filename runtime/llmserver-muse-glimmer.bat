@echo off
rem Launcher for Muse-Glimmer-1.5-30B-UD-IQ2_XXS via llama.cpp (femto-llama build, supports muse-glimmer arch).
rem Strata's strata.exe only supports qwen4exp / qwen35moe, so this model uses llama-server instead.
set "PORT=18080"
set "LLAMA_DIR=F:\qwen27b\femto-llama"
set "MODEL=E:\models\Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
set "LOGDIR=%~dp0..\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo port %PORT% is held by pid %%P, stopping it
    taskkill /F /T /PID %%P >nul 2>&1
)

title llama-server muse-glimmer-1.5-30b :%PORT%
cd /d "%LLAMA_DIR%"
build\bin\llama-server.exe ^
  -m "%MODEL%" --alias muse-glimmer-1.5-30b ^
  --host 127.0.0.1 --port %PORT% -np 1 --jinja ^
  -c 16384 -ngl 99 -fa on ^
  -ctk q4_0 -ctv q4_0 -ctks q4_0 -ctvs q4_0 ^
  -ub 512 -b 2048 ^
  --reasoning-effort low ^
  --temp 1.0 --top-p 0.95 --top-k 64 ^
if not defined NO_PAUSE pause
