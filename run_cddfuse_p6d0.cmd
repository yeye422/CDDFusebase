@echo off
setlocal
cd /d "%~dp0" || exit /b 1
"D:\anaconda\envs\lightglue_env\python.exe" -B -u -X utf8 run_cddfuse_p6d0.py %* --device cuda
exit /b %errorlevel%
