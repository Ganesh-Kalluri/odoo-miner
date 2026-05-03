@echo off
title Step 3 - Configure Pipeline
color 0B
echo.
echo  ============================================================
echo   STEP 3: Configure Pipeline Settings
echo  ============================================================
echo.
echo  Before running the pipeline, you need to set your Odoo
echo  repository path in the config file.
echo.
echo  Current config file: odoo_pipeline\config\default.yaml
echo.

:: ── Show current repo path ──
echo  --------------------------------------------------
echo  Current settings (from default.yaml):
echo  --------------------------------------------------
findstr /i "path:" odoo_pipeline\config\default.yaml 2>nul
findstr /i "branches:" odoo_pipeline\config\default.yaml 2>nul
echo  --------------------------------------------------
echo.

:: ── Ask for repo path ──
echo  Enter the full path to your Odoo git repository:
echo  (Example: C:\Users\YourName\odoo or D:\repos\odoo)
echo.
set /p REPO_PATH="  Odoo repo path: "

if "%REPO_PATH%"=="" (
    echo.
    echo  [INFO] No path entered. You can edit the config manually:
    echo         odoo_pipeline\config\default.yaml
    echo.
    echo  Opening config file in notepad...
    notepad odoo_pipeline\config\default.yaml
    pause
    exit /b 0
)

:: ── Verify the repo exists ──
if not exist "%REPO_PATH%" (
    color 0C
    echo.
    echo  [WARNING] Path not found: %REPO_PATH%
    echo  Make sure the repository is cloned at that location.
    echo.
    echo  To clone Odoo:
    echo    git clone https://github.com/odoo/odoo.git "%REPO_PATH%"
    echo.
    pause
    exit /b 1
)

if not exist "%REPO_PATH%\.git" (
    color 0C
    echo.
    echo  [WARNING] Not a git repository: %REPO_PATH%
    echo  The path must point to a cloned git repo with a .git folder.
    pause
    exit /b 1
)

echo.
echo  [OK] Repository found at: %REPO_PATH%
echo.

:: ── Ask for branches ──
echo  Which Odoo versions do you want to mine?
echo  (Space-separated, e.g.: 17.0 18.0 19.0)
echo  Press Enter for default (18.0):
echo.
set /p BRANCHES="  Branches: "
if "%BRANCHES%"=="" set BRANCHES=18.0

:: ── Ask for max entries ──
echo.
echo  Maximum entries to extract per version?
echo  (Leave empty for unlimited, or enter a number like 1000 for testing)
echo.
set /p MAX_ENTRIES="  Max entries: "

:: ── Save settings to a run config ──
echo.
echo  Saving your settings...

(
echo # Auto-generated run configuration
echo # Created: %date% %time%
echo REPO_PATH=%REPO_PATH%
echo BRANCHES=%BRANCHES%
echo MAX_ENTRIES=%MAX_ENTRIES%
echo OUTPUT_DIR=output
) > pipeline_settings.txt

echo.
color 0A
echo  ============================================================
echo   STEP 3 COMPLETE
echo.
echo   Your settings:
echo     Repository: %REPO_PATH%
echo     Branches:   %BRANCHES%
if defined MAX_ENTRIES if not "%MAX_ENTRIES%"=="" echo     Max entries: %MAX_ENTRIES%
echo     Output:     output\
echo.
echo   Settings saved to: pipeline_settings.txt
echo.
echo   Next: Run "Step_4_Run_Pipeline.bat"
echo  ============================================================
pause
