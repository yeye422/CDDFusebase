@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%PY%" exit /b 1
if "%~1"=="" (
    echo Usage: run_cddfuse_ratio_p4d2_resume.cmd all^|preflight^|train^|evaluate [--until 6^|7] [--workers 4]
    exit /b 2
)
"%PY%" -B -u run_cddfuse_ratio_p4d2_resume.py %* --device cuda --metric-profile paper
exit /b %ERRORLEVEL%
