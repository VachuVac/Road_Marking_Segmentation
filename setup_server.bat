@echo off
rem One-time setup on the Windows GPU server: env + checks (docs/SERVER_SETUP.md section 1-2).
rem Run from any prompt (Anaconda Prompt is fine, base stays untouched): F:\AI_FINAL\setup_server.bat
cd /d "%~dp0"

where uv >nul 2>nul || (
  echo [1/7] installing uv (standalone, not into conda base^)
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" || goto :fail
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

rem uv's cache is on C:, the project may be on another disk: copy instead of hardlink, no warning
set UV_LINK_MODE=copy

echo [2/7] creating .venv with Python 3.12
rem --managed-python: never build on Anaconda's Python, whose old MSVC runtime DLLs break torch (WinError 1114 on c10.dll)
if not exist .venv\Scripts\python.exe (uv venv .venv --python 3.12 --managed-python || goto :fail)

echo [3/7] installing the exact package versions from the laptop
uv pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match || goto :fail

echo [4/7] GPU check (expect: 2.11.0+cu128 True 4)
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())" || goto :fail

echo [5/7] self-checks (expect 4x ok)
.venv\Scripts\python src\test_metrics.py || goto :fail

echo [6/7] building masks (working copy, data\masks)
.venv\Scripts\python src\masks.py --workers 16 || goto :fail

echo [7/7] smoke training run on GPU 1 (GPU 0 drives the desktop)
set CUDA_VISIBLE_DEVICES=1
pushd src
..\.venv\Scripts\python train.py --config ..\configs\unet_r34.yaml --smoke || (popd & goto :fail)
popd

echo.
echo SETUP OK - the server is ready.
exit /b 0

:fail
echo.
echo SETUP FAILED at the step above. Copy the error output to Claude.
exit /b 1
