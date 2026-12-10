@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "LWPD_NIGHT_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%LWPD_NIGHT_PYTHON%" (
    echo CUDA Python not found: %LWPD_NIGHT_PYTHON%
    exit /b 1
)
"%LWPD_NIGHT_PYTHON%" -B -u run_lwpd_e3a_overnight.py %*
exit /b %errorlevel%
