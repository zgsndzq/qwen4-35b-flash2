@echo off
cd /d "%~dp0"

rem Config file to load. One line switches the model:
rem   llmserver-qwen4-iq2.json        UD-IQ2_XXS, self-built engine (the only one with IQ2 kernels)
rem   llmserver-qwen4-iq4.json        UD-IQ4_XS, self-built engine
rem   llmserver-qwen4-iq4-0174.json   UD-IQ4_XS, official engine 0.1.74, no Loop (A/B baseline)
rem   llmserver-qwen4-iq4-loop.json   UD-IQ4_XS, official engine 0.1.74 + Loop 2 passes
rem   llmserver-qwen4-poly-iq2.json   UD-IQ2_XXS, PolyStrata 0.1.66 package, 4K
rem   llmserver-qwen4-poly-iq2-fast.json  UD-IQ2_XXS, PolyStrata 0.1.66 package, 128K (fastest, no Loop)
rem   llmserver-qwen4-poly-iq2-loop.json  UD-IQ2_XXS + Loop T=3, our source build (CUDA13), per-pass KV
set "CONFIG=llmserver-qwen4-poly-iq4-loop.json"
set "PORT=18080"
rem PY: full path if 'python' is not on PATH
set "PY=F:\qwen27b\strata-poly\terminal\.venv\Scripts\python.exe"
set "PATH=F:\super\tools\cuda\bin;%PATH%"

rem The port comes first: whoever holds it goes down before we bind.
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
    echo port %PORT% is held by pid %%P, stopping it
    taskkill /F /T /PID %%P >nul 2>&1
)
rem A stray engine on another port still holds VRAM, so the name sweep is the second pass.
taskkill /F /IM strata.exe >nul 2>&1
taskkill /F /IM strata-poly.exe >nul 2>&1
rem ping rather than timeout: timeout refuses a redirected stdin and exits at once
ping -n 3 127.0.0.1 >nul

title strata-server %CONFIG% :%PORT%
"%PY%" "%~dp0terminal\serve\server.py" --engine strata --config "%~dp0%CONFIG%" --port %PORT%
if not defined STRATA_NO_PAUSE pause
