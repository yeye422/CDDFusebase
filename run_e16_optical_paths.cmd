@echo off
setlocal
cd /d "%~dp0"
"D:\anaconda\envs\lightglue_env\python.exe" -B -X utf8 run_e16_optical_paths.py %* --device cuda --metric-profile paper
exit /b %errorlevel%
