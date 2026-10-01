@echo off
cd /d "%~dp0"
if not exist ".venv-cuda\Scripts\python.exe" (
    echo Missing .venv-cuda environment. See CUDA_USAGE.md.
    pause
    exit /b 1
)
".venv-cuda\Scripts\python.exe" "psmnet.py" --camera --device cuda --precision amp --scale 1 --vis-max-disp 128 %*
if errorlevel 1 pause
