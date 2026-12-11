@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "LWPD_ATTR_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%LWPD_ATTR_PYTHON%" (
    echo CUDA Python not found: %LWPD_ATTR_PYTHON%
    exit /b 1
)
"%LWPD_ATTR_PYTHON%" -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA:',ok,torch.cuda.get_device_name(0) if ok else 'unavailable'); sys.exit(0 if ok else 2)" || exit /b %errorlevel%
"%LWPD_ATTR_PYTHON%" -B -u diagnose_lwpd_structure_corrections.py --device cuda --arms bg-a1 bg-a2 %*
exit /b %errorlevel%
