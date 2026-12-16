@echo off
setlocal
cd /d "%~dp0" || exit /b 1
"D:\anaconda\envs\lightglue_env\python.exe" -B -u run_cddfuse_r5_e16.py %* --device cuda
exit /b %ERRORLEVEL%
