@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%PY%" exit /b 1
if "%~1"=="" (
    echo Usage: audit_cddfuse_sources.cmd all^|preflight^|dev^|confirm^|smoke [--workers 4]
    exit /b 2
)
"%PY%" -B -u audit_cddfuse_sources.py %* --device cuda --metric-profile paper
exit /b %ERRORLEVEL%
