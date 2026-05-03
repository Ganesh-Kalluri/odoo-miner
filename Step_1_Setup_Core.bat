@echo off
title Step 1 - Setup & Install Core Dependencies
color 0A
echo.
echo  ============================================================
echo   STEP 1: Setup ^& Install Core Dependencies
echo  ============================================================
echo.
echo  This step will:
echo    - Verify Python is installed
echo    - Install core dependencies (pydantic, numpy, etc.)
echo    - Install the odoo_pipeline package
echo    - Run smoke tests to verify everything works
echo.

:: ── Check Python ──
python --version >nul 2>&1
if errorlevel 1 (
    color 0C
    echo  [ERROR] Python is not installed or not in PATH.
    echo  Please install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

echo  [1/4] Checking Python...
python --version
echo.

echo  [2/4] Installing core dependencies...
pip install pydantic pyyaml numpy tqdm --quiet 2>nul
echo        Done.

echo.
echo  [3/4] Installing pipeline package in editable mode...
pip install -e . --no-deps --quiet 2>nul
echo        Done.

echo.
echo  [4/4] Running smoke tests to verify...
echo  --------------------------------------------------
python odoo_pipeline/tests/run_smoke_test.py
echo  --------------------------------------------------

if errorlevel 1 (
    color 0C
    echo.
    echo  [WARNING] Some tests failed. Check output above.
) else (
    color 0A
    echo.
    echo  All tests passed! Core setup complete.
)

echo.
echo  ============================================================
echo   STEP 1 COMPLETE
echo.
echo   Next: Run "Step_2_Install_Full_Dependencies.bat"
echo         (optional but recommended for production)
echo.
echo   Or skip to: "Step_3_Configure_Pipeline.bat"
echo  ============================================================
pause
