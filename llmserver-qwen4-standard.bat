@echo off
setlocal
set "PORT=18080"
set "LLAMA_BIN=F:\qwen27b\src\build\src\bin"
set "CUDA_BIN=F:\qwen27b\src\build\cuda\bin"
set "MODEL=E:\qwen4\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
set "PATH=%CUDA_BIN%;%LLAMA_BIN%;%PATH%"

rem Stop only the process holding this port; do not touch other llama servers.
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo port %PORT% is held by pid %%P, stopping it
    taskkill /F /T /PID %%P >nul 2>&1
)
ping -n 2 127.0.0.1 >nul

title llama-server Qwen4 IQ3_XXS standard :%PORT%
"%LLAMA_BIN%\llama-server.exe" ^
  -m "%MODEL%" ^
  -c 131072 --parallel 1 ^
  -ngl 99 --cpu-moe ^
  -lzm auto -fa on ^
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.7 ^
  --spec-draft-window 16384 ^
  --host 127.0.0.1 --port %PORT%

if not defined LLAMA_NO_PAUSE pause
