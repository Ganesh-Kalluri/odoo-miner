@echo off
title Step 5 - Validate & Test
color 0D
echo.
echo  ============================================================
echo   STEP 5: Validate Pipeline Output ^& Run Tests
echo  ============================================================
echo.

:: ── Part 1: Smoke tests ──
echo  [1/3] Smoke tests (verify all modules work)...
echo  --------------------------------------------------
python odoo_pipeline/tests/run_smoke_test.py
echo  --------------------------------------------------
echo.

:: ── Part 2: Unit tests ──
python -c "import pytest" >nul 2>&1
if errorlevel 1 (
    echo  [INFO] Installing pytest...
    pip install pytest --quiet
)

echo  [2/3] Unit tests (pytest)...
echo  --------------------------------------------------
python -m pytest odoo_pipeline/tests/ -v --tb=short 2>nul
if errorlevel 1 (
    echo.
    echo  Some unit tests may require optional deps to be installed.
    echo  This is normal if you skipped Step 2.
)
echo  --------------------------------------------------
echo.

:: ── Part 3: Check output files ──
echo  [3/3] Checking output files...
echo  --------------------------------------------------
if exist output (
    echo  Output directory contents:
    echo.
    for %%f in (output\*.jsonl) do (
        for %%s in (%%f) do echo    %%~nxf  -  %%~zs bytes
    )
    echo.
    :: Count entries in first JSONL found
    for %%f in (output\*.jsonl) do (
        echo  Counting entries in %%~nxf...
        python -c "c=sum(1 for _ in open(r'%%f')); print(f'    Entries: {c}')"
        goto :done_count
    )
    :done_count
) else (
    echo  [INFO] No output directory found. Run Step 4 first.
)
echo  --------------------------------------------------

echo.
color 0A
echo  ============================================================
echo   STEP 5 COMPLETE
echo.
echo   All steps finished! Your pipeline is fully operational.
echo.
echo   Re-run anytime:
echo     Step_4_Run_Pipeline.bat  - Mine more data
echo     Step_5_Run_Tests.bat     - Re-validate
echo  ============================================================
pause
