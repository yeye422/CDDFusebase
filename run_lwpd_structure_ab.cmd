@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "LWPD_AB_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%LWPD_AB_PYTHON%" (
    echo CUDA Python not found: %LWPD_AB_PYTHON%
    exit /b 1
)
if not "%~1"=="" if /i not "%~1"=="--plan" (
    echo Usage: run_lwpd_structure_ab.cmd [--plan]
    exit /b 2
)
for /f "delims=" %%I in ('%LWPD_AB_PYTHON% -c "from datetime import datetime; print(datetime.now().isoformat(timespec='microseconds').replace(':','').replace('.',''))"') do set "LWPD_AB_RUN=pilot1024_seed42_%%I"
if not defined LWPD_AB_RUN exit /b 1
set "LWPD_AB_MODELS=models\lwpd_structure_ab_v1\%LWPD_AB_RUN%"
set "LWPD_AB_OUT=test_result\lwpd_structure_ab_v1\%LWPD_AB_RUN%_val64"
if /i "%~1"=="--plan" (
    echo A0: archived E2. A1/A2/A3: Base-guided optical/SAR/both.
    echo B: reuses A3, adds Direction-only and Base+Direction, matched pilot1024 seed42, one epoch.
    echo Then fixed val64 RGB-to-Y PaperEvaluator with 14 metrics and paired contrasts.
    echo Output: %LWPD_AB_OUT%
    exit /b 0
)
for %%A in (bg-a1 bg-a2 bg-a3 bg-dir bg-joint) do (
    "%LWPD_AB_PYTHON%" -B -u run_lwpd_e3a.py train --device cuda --arm %%A --train-set pilot1024 --epochs 1 --seed 42 --output-dir "%LWPD_AB_MODELS%\%%A_%LWPD_AB_RUN%"
    if errorlevel 1 exit /b 1
)
"%LWPD_AB_PYTHON%" -B -u run_lwpd_e3a.py eval --device cuda --metric-profile paper --seed 42 ^
    --checkpoint "%LWPD_AB_MODELS%\bg-a1_%LWPD_AB_RUN%\epoch_001.pth" ^
    --checkpoint "%LWPD_AB_MODELS%\bg-a2_%LWPD_AB_RUN%\epoch_001.pth" ^
    --checkpoint "%LWPD_AB_MODELS%\bg-a3_%LWPD_AB_RUN%\epoch_001.pth" ^
    --checkpoint "%LWPD_AB_MODELS%\bg-dir_%LWPD_AB_RUN%\epoch_001.pth" ^
    --checkpoint "%LWPD_AB_MODELS%\bg-joint_%LWPD_AB_RUN%\epoch_001.pth" ^
    --output-dir "%LWPD_AB_OUT%"
exit /b %errorlevel%
