@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%PY%" exit /b 1
if "%~1"=="" (
    echo Usage: run_cddfuse_state_p4c.cmd all^|preflight^|plan^|dev^|confirm^|smoke [--workers 4]
    exit /b 2
)
"%PY%" -B -u run_cddfuse_state_p4c.py %* --device cuda --metric-profile paper
exit /b %ERRORLEVEL%
