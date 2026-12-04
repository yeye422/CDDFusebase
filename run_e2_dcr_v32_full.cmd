@echo off
setlocal EnableExtensions
if not "%~1"=="" if /i not "%~1"=="p1" (
    echo Usage: %~nx0 [p1]
    exit /b 2
)
pushd "%~dp0" || exit /b 1

if not defined DCR_PYTHON set "DCR_PYTHON=D:\anaconda\envs\lightglue_env\python.exe"
if not exist "%DCR_PYTHON%" (
    echo CUDA Python not found: "%DCR_PYTHON%"
    goto :failed
)

set "RESULTS=test_result\e2_dcr_v32_full_state_v2"
set "CALIBRATION=models\e2_dcr_v32_full_state_v2\calibration.json"

"%DCR_PYTHON%" -m unittest discover -s tests -p "test_e2_dcr_v32*.py" || goto :failed
if not exist "%CALIBRATION%" (
    call :run smoke || goto :failed
    call :run calibrate || goto :failed
)
call :run smoke || goto :failed

if exist "%RESULTS%\baselines\val200\default\run_metadata.json" (
    call :run baseline --register-only || goto :failed
) else (
    call :run baseline || goto :failed
)
if not exist "%RESULTS%\p0_analytic_val200\run_metadata.json" (
    call :run analytic || goto :failed
)

call :run p1 || goto :failed
for %%E in (1 2 3) do (
    call :validate %%E || goto :failed
)
if /i "%~1"=="p1" (
    if not exist "%RESULTS%\trend\val200_analytic_001-002-003\fixed_scene_ids.json" (
        call :run trend --epochs 1 2 3 --with-analytic || goto :failed
    )
    goto :complete
)

call :run p2 || goto :failed
for %%E in (6 9 12 15) do (
    call :validate %%E || goto :failed
)
if not exist "%RESULTS%\trend\val200_analytic_001-002-003-006-009-012-015\fixed_scene_ids.json" (
    call :run trend --epochs 1 2 3 6 9 12 15 --with-analytic || goto :failed
)

:complete
echo DCR-V3.2 workflow complete.
popd
exit /b 0

:validate
set "EPOCH=00%~1"
if exist "%RESULTS%\epoch_%EPOCH:~-3%\val200_analytic\run_metadata.json" (
    call :run validate --epoch %~1 --with-analytic --register-only
) else (
    call :run validate --epoch %~1 --with-analytic
)
exit /b %errorlevel%

:run
echo Running DCR-V3.2 %*
"%DCR_PYTHON%" -u run_e2_dcr_v32_full.py %* --device cuda
exit /b %errorlevel%

:failed
echo DCR-V3.2 workflow stopped. See the failing stage above.
popd
exit /b 1
