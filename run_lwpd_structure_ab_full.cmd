@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "LWPD_AB_FULL_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%LWPD_AB_FULL_PYTHON%" (
    echo CUDA Python not found: %LWPD_AB_FULL_PYTHON%
    exit /b 1
)
"%LWPD_AB_FULL_PYTHON%" -B -u run_lwpd_structure_ab_full.py %*
exit /b %errorlevel%
