@echo off
setlocal enabledelayedexpansion
title Odoo AI Pipeline - Complete Setup ^& Run
color 0A
echo.
echo  ################################################################
echo  #                                                              #
echo  #       ODOO DATA-CENTRIC AI PIPELINE v2.0                     #
echo  #       Complete One-Click Setup ^& Run                         #
echo  #                                                              #
echo  ################################################################
echo.
echo  This will run the entire pipeline end-to-end:
echo.
echo    Step 1: Check Python ^& install core dependencies
echo    Step 2: Install full production dependencies (optional)
echo    Step 3: Configure repository path ^& branches
echo    Step 4: Run the mining pipeline
echo    Step 5: Validate output ^& run tests
echo.
echo  Estimated time: 15-30 minutes (depending on repo size)
echo.
set /p START="  Ready to begin? (y/n): "
if /i not "%START%"=="y" (
    echo  Cancelled.
    pause
    exit /b 0
)

:: ================================================================
:: STEP 1: SETUP CORE
:: ================================================================
echo.
echo  ============================================================
echo   STEP 1 / 5 : Setup Core Dependencies
echo  ============================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    color 0C
    echo  [ERROR] Python is not installed or not in PATH.
    echo  Install Python 3.10+ from https://python.org and re-run.
    pause
    exit /b 1
)

echo  [1.1] Python found:
python --version
echo.

echo  [1.2] Installing core dependencies...
pip install pydantic pyyaml numpy tqdm --quiet 2>nul
echo        Done.
echo.

echo  [1.3] Installing pipeline package...
pip install -e . --no-deps --quiet 2>nul
echo        Done.
echo.

echo  [1.4] Verifying with smoke tests...
echo  --------------------------------------------------
python odoo_pipeline/tests/run_smoke_test.py
set SMOKE_RESULT=%errorlevel%
echo  --------------------------------------------------

if %SMOKE_RESULT% neq 0 (
    color 0C
    echo.
    echo  [ERROR] Core tests failed. Fix issues above before continuing.
    pause
    exit /b 1
)

color 0A
echo.
echo  Step 1 PASSED
echo.

:: ================================================================
:: STEP 2: FULL DEPENDENCIES (OPTIONAL)
:: ================================================================
echo  ============================================================
echo   STEP 2 / 5 : Install Full Dependencies (Optional)
echo  ============================================================
echo.
echo  Install production stack? (Dagster, Presidio, MLflow, etc.)
echo  This adds ~2GB but unlocks full performance.
echo  Pipeline works without these using built-in fallbacks.
echo.
set /p FULL_DEPS="  Install full dependencies? (y/n): "
if /i "%FULL_DEPS%"=="y" (
    echo.
    echo  [2.1] Dagster...
    pip install dagster dagster-webserver --quiet 2>nul
    echo  [2.2] pygit2...
    pip install pygit2 --quiet 2>nul
    echo  [2.3] MLflow...
    pip install mlflow --quiet 2>nul
    echo  [2.4] Presidio...
    pip install presidio-analyzer presidio-anonymizer --quiet 2>nul
    echo  [2.5] Embeddings + ML...
    pip install sentence-transformers datasketch scikit-learn --quiet 2>nul
    echo  [2.6] Great Expectations...
    pip install great_expectations --quiet 2>nul
    echo  [2.7] spaCy model...
    python -m spacy download en_core_web_sm >nul 2>nul
    echo.
    echo  Full dependencies installed.
) else (
    echo  Skipped. Using built-in fallbacks.
)
echo.

:: ================================================================
:: STEP 3: CONFIGURE
:: ================================================================
echo  ============================================================
echo   STEP 3 / 5 : Configure Pipeline
echo  ============================================================
echo.
echo  Enter the full path to your Odoo git repository:
echo  (e.g., C:\Users\YourName\odoo or D:\repos\odoo)
echo.
set /p REPO_PATH="  Odoo repo path: "

if "%REPO_PATH%"=="" (
    echo  [WARNING] No path entered. Using default: local_odoo_repo
    set REPO_PATH=local_odoo_repo
)

if not exist "%REPO_PATH%" (
    color 0E
    echo.
    echo  [WARNING] Path not found: %REPO_PATH%
    echo  You can clone Odoo first:
    echo    git clone https://github.com/odoo/odoo.git "%REPO_PATH%"
    echo.
    set /p CONTINUE_ANYWAY="  Continue anyway? (y/n): "
    if /i not "!CONTINUE_ANYWAY!"=="y" (
        echo  Stopped. Re-run after cloning the repo.
        pause
        exit /b 1
    )
)

echo.
echo  Which Odoo versions to mine? (space-separated)
echo  Press Enter for default (18.0):
set /p BRANCHES="  Branches [18.0]: "
if "%BRANCHES%"=="" set BRANCHES=18.0

echo.
echo  Max entries per version? (Enter a number, or press Enter for unlimited)
echo  Tip: Use 100-500 for a quick test run.
set /p MAX_ENTRIES="  Max entries [unlimited]: "

echo.
echo  Configuration:
echo    Repository: %REPO_PATH%
echo    Branches:   %BRANCHES%
if defined MAX_ENTRIES if not "%MAX_ENTRIES%"=="" (
    echo    Max entries: %MAX_ENTRIES%
)
echo    Output:     output\
echo.

:: Save settings for future re-runs via Step_4
(
echo REPO_PATH=%REPO_PATH%
echo BRANCHES=%BRANCHES%
echo MAX_ENTRIES=%MAX_ENTRIES%
echo OUTPUT_DIR=output
) > pipeline_settings.txt

:: ================================================================
:: STEP 4: RUN PIPELINE
:: ================================================================
echo  ============================================================
echo   STEP 4 / 5 : Running Pipeline
echo  ============================================================
echo.

if not exist "output" mkdir "output"

set CMD=python -m odoo_pipeline --repo "%REPO_PATH%" --branches %BRANCHES% --output "output" --config odoo_pipeline\config\default.yaml
if defined MAX_ENTRIES if not "%MAX_ENTRIES%"=="" set CMD=%CMD% --max-entries %MAX_ENTRIES%

echo  Command: %CMD%
echo.
echo  Pipeline starting at %date% %time%
echo  --------------------------------------------------

%CMD%
set PIPE_RESULT=%errorlevel%

echo  --------------------------------------------------
echo  Pipeline finished at %date% %time%
echo.

if %PIPE_RESULT% neq 0 (
    color 0E
    echo  [WARNING] Pipeline finished with errors. Check output above.
) else (
    color 0A
    echo  Pipeline completed successfully!
)
echo.

:: ================================================================
:: STEP 5: VALIDATE
:: ================================================================
echo  ============================================================
echo   STEP 5 / 5 : Validating Output
echo  ============================================================
echo.

echo  [5.1] Output files:
if exist output (
    for %%f in (output\*.jsonl) do (
        for %%s in (%%f) do echo        %%~nxf  -  %%~zs bytes
    )
) else (
    echo        No output files found.
)
echo.

echo  [5.2] Re-running smoke tests...
python odoo_pipeline/tests/run_smoke_test.py
echo.

:: ================================================================
:: DONE
:: ================================================================
color 0A
echo.
echo  ################################################################
echo  #                                                              #
echo  #   ALL DONE! Pipeline setup and execution complete.           #
echo  #                                                              #
echo  ################################################################
echo.
echo  Output files:     output\
echo  Settings saved:   pipeline_settings.txt
echo  Config file:      odoo_pipeline\config\default.yaml
echo  Pipeline log:     odoo_pipeline.log
echo.
echo  To re-run later:
echo    - Full run:    START_PIPELINE.bat
echo    - Mining only: Step_4_Run_Pipeline.bat
echo    - Tests only:  Step_5_Run_Tests.bat
echo.
pause
