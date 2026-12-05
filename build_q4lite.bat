@echo off
rem Build the q4_lite (Qwen4-35B-A3B) engine from the qwen4-35b-a3b branch.
setlocal
cd /d "%~dp0"
call "F:\super\tools\vcvars.bat"
if errorlevel 1 ( echo VCVARS_FAILED & exit /b 1 )
set "LOGDIR=%~dp0logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "LOG=%LOGDIR%\build_q4lite.log"

echo CFG_START %DATE% %TIME% > "%LOG%"
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite >> "%LOG%" 2>&1
echo CFG_EXIT=%ERRORLEVEL% >> "%LOG%"
if not exist "build-q4lite\build.ninja" ( echo NO_NINJA >> "%LOG%" & echo DONE >> "%LOG%" & exit /b 2 )

echo BUILD_START %DATE% %TIME% >> "%LOG%"
cmake --build build-q4lite --target strata -j 12 >> "%LOG%" 2>&1
echo BUILD_EXIT=%ERRORLEVEL% %DATE% %TIME% >> "%LOG%"
if exist "build-q4lite\strata.exe" (echo ENGINE_OK >> "%LOG%") else (echo ENGINE_MISSING >> "%LOG%")
echo DONE >> "%LOG%"
endlocal
