@echo off
title Step 4 - Run Pipeline
color 0B
echo.
echo  ============================================================
echo   STEP 4: Run the Odoo AI Pipeline
echo  ============================================================
echo.

:: ── Load settings from Step 3 ──
if exist pipeline_settings.txt (
    echo  Loading settings from Step 3...
    for /f "tokens=1,* delims==" %%a in (pipeline_settings.txt) do (
        if /i "%%a"=="REPO_PATH" set REPO_PATH=%%b
        if /i "%%a"=="BRANCHES" set BRANCHES=%%b
        if /i "%%a"=="MAX_ENTRIES" set MAX_ENTRIES=%%b
        if /i "%%a"=="OUTPUT_DIR" set OUTPUT_DIR=%%b
    )
) else (
    echo  [WARNING] No settings found. Run Step_3_Configure_Pipeline.bat first.
    echo  Using defaults...
    set REPO_PATH=local_odoo_repo
    set BRANCHES=18.0
    set MAX_ENTRIES=
    set OUTPUT_DIR=output
)

echo.
echo  Pipeline Configuration:
echo    Repository:  %REPO_PATH%
echo    Branches:    %BRANCHES%
echo    Output:      %OUTPUT_DIR%
if defined MAX_ENTRIES if not "%MAX_ENTRIES%"=="" echo    Max entries: %MAX_ENTRIES%
echo.

:: ── Verify repo ──
if not exist "%REPO_PATH%" (
    color 0C
    echo  [ERROR] Repository not found: %REPO_PATH%
    echo  Run Step_3_Configure_Pipeline.bat to set the correct path.
    pause
    exit /b 1
)

:: ── Create output dir ──
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

:: ── Confirm ──
set /p CONFIRM="  Start pipeline? (y/n): "
if /i not "%CONFIRM%"=="y" (
    echo  Cancelled.
    pause
    exit /b 0
)

echo.
echo  ============================================================
echo   Pipeline started at %date% %time%
echo  ============================================================
echo.

:: ── Build command ──
set CMD=python -m odoo_pipeline --repo "%REPO_PATH%" --branches %BRANCHES% --output "%OUTPUT_DIR%" --config odoo_pipeline\config\default.yaml
if defined MAX_ENTRIES if not "%MAX_ENTRIES%"=="" set CMD=%CMD% --max-entries %MAX_ENTRIES%

echo  Command: %CMD%
echo.

%CMD%

echo.
echo  ============================================================
if errorlevel 1 (
    color 0C
    echo   [ERROR] Pipeline encountered errors. Check logs above.
) else (
    color 0A
    echo   Pipeline completed successfully!
    echo.
    echo   Output files are in: %OUTPUT_DIR%\
    echo.
    dir /b "%OUTPUT_DIR%\*.jsonl" 2>nul
)
echo.
echo   Next: Run "Step_5_Run_Tests.bat" to validate output
echo  ============================================================
pause
