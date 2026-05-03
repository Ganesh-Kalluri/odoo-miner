@echo off
title Step 2 - Install Full Production Dependencies
color 0E
echo.
echo  ============================================================
echo   STEP 2: Install Full Production Dependencies (Optional)
echo  ============================================================
echo.
echo  This will install the full production stack:
echo.
echo    - Dagster         (pipeline orchestration + web UI)
echo    - pygit2          (native git parser, up to 86x faster)
echo    - MLflow          (experiment tracking dashboard)
echo    - Presidio        (AI-powered PII detection)
echo    - sentence-transformers  (code embeddings for SemDeDup)
echo    - datasketch      (production MinHash LSH)
echo    - scikit-learn    (K-means clustering for dedup)
echo    - Great Expectations  (data quality validation)
echo    - spaCy           (NLP backbone)
echo.
echo  Estimated time: 5-10 minutes
echo  Estimated disk: ~2 GB
echo.
set /p CONFIRM="  Proceed? (y/n): "
if /i not "%CONFIRM%"=="y" (
    echo.
    echo  Skipped. You can run this step later.
    echo  The pipeline works without these (uses fallbacks).
    pause
    exit /b 0
)

echo.
echo  [1/8] Core dependencies...
pip install pydantic pyyaml numpy tqdm
echo.

echo  [2/8] Dagster (orchestration + web UI)...
pip install dagster dagster-webserver
echo.

echo  [3/8] pygit2 (native git bindings)...
pip install pygit2
echo.

echo  [4/8] MLflow (experiment tracking)...
pip install mlflow
echo.

echo  [5/8] Presidio (PII detection + anonymization)...
pip install presidio-analyzer presidio-anonymizer
echo.

echo  [6/8] Embeddings + ML (SemDeDup)...
pip install sentence-transformers datasketch scikit-learn
echo.

echo  [7/8] Great Expectations (data quality)...
pip install great_expectations
echo.

echo  [8/8] spaCy NLP model...
python -m spacy download en_core_web_sm 2>nul
echo.

echo  Re-installing package with all deps...
pip install -e . --no-deps --quiet
echo.

echo  ============================================================
echo   Verifying full installation...
echo  ============================================================
python odoo_pipeline/tests/run_smoke_test.py

echo.
color 0A
echo  ============================================================
echo   STEP 2 COMPLETE
echo.
echo   Next: Run "Step_3_Configure_Pipeline.bat"
echo  ============================================================
pause
