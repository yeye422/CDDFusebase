@echo off
setlocal
cd /d "%~dp0" || exit /b 1
"D:\anaconda\envs\lightglue_env\python.exe" -B -u validate_r1.py %* --device cuda --metric-profile paper
exit /b %ERRORLEVEL%
