@echo off
setlocal
cd /d "%~dp0"
"D:\anaconda\envs\lightglue_env\python.exe" -B -X utf8 run_c0_d3_test1000.py %* --device cuda --metric-profile paper
exit /b %errorlevel%
