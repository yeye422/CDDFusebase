@echo off
setlocal
cd /d "%~dp0"
"D:\anaconda\envs\lightglue_env\python.exe" -B -X utf8 run_c0_d3_full.py %* --device cuda
exit /b %errorlevel%
