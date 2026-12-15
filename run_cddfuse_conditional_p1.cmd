@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%PY%" exit /b 1
if "%~1"=="" (
    echo Usage: run_cddfuse_conditional_p1.cmd all^|plan^|evaluate^|register^|smoke [--workers 4]
    exit /b 2
)
"%PY%" -B -u run_cddfuse_conditional_p1.py %* --device cuda --metric-profile paper
exit /b %ERRORLEVEL%
