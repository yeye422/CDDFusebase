@echo off
setlocal
cd /d "%~dp0"
"D:\anaconda\envs\lightglue_env\python.exe" -B -X utf8 run_cddfuse_paths_p5a.py %* --device cuda --metric-profile paper
exit /b %errorlevel%
