@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "LWPD_A3_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
set "LWPD_A3_TAG=full8000_e016_seed42_v1"
set "LWPD_A3_DIR=models\lwpd_structure_ab_full_v1\%LWPD_A3_TAG%\bg-a3_%LWPD_A3_TAG%"
set "LWPD_A3_CKPT=%LWPD_A3_DIR%\epoch_016.pth"
if not exist "%LWPD_A3_PYTHON%" (
    echo CUDA Python not found: %LWPD_A3_PYTHON%
    exit /b 1
)
"%LWPD_A3_PYTHON%" -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA:',ok,torch.cuda.get_device_name(0) if ok else 'unavailable'); sys.exit(0 if ok else 2)" || exit /b %errorlevel%
if not exist "%LWPD_A3_CKPT%" (
    "%LWPD_A3_PYTHON%" -B -u run_lwpd_e3a.py train --device cuda --arm bg-a3 --train-set full8000 --epochs 16 --seed 42 --output-dir "%LWPD_A3_DIR%" || exit /b %errorlevel%
)
"%LWPD_A3_PYTHON%" -B -u run_lwpd_structure_a3_val1000.py --device cuda --metric-profile paper --checkpoint "%LWPD_A3_CKPT%"
exit /b %errorlevel%
