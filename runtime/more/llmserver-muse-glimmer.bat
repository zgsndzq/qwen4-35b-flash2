@echo off
rem Launcher for Muse-Glimmer-1.5-30B GSQ-RCO on standard llama.cpp (b13598, per model card).
set "PORT=18080"
set "LLAMA_DIR=E:\soft\llama-b13598"
set "MODEL=E:\models\muse-glimmer-new\Muse-Glimmer-1.5-30B-GSQ-RCO-7950M-IQ2_XXS_S.gguf"

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo port %PORT% is held by pid %%P, stopping it
    taskkill /F /T /PID %%P >nul 2>&1
)

title llama-server muse-glimmer-1.5-30b :%PORT%
cd /d "%LLAMA_DIR%"
llama-server.exe -m "%MODEL%" --alias "muse-glimmer-1.5-30b,qwen4-35b-a3b-ud-iq2_xxs" --host 127.0.0.1 --port %PORT% --jinja -ngl 20 -c 2048 -np 1 -fa on --reasoning-effort low
if not defined NO_PAUSE pause
