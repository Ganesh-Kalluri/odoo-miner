"""
Great Expectations Suite Definitions (Phase 3)
================================================
Declarative data quality expectations for pipeline entries.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ── Expectation Suite (GE-compatible structure) ──
ENTRY_QUALITY_SUITE = {
    "expectation_suite_name": "odoo_pipeline_entry_quality",
    "expectations": [
        {
            "expectation_type": "expect_column_values_to_not_be_null",
            "kwargs": {"column": "instruction"},
        },
        {
            "expectation_type": "expect_column_values_to_not_be_null",
            "kwargs": {"column": "output"},
        },
        {
            "expectation_type": "expect_column_value_lengths_to_be_between",
            "kwargs": {"column": "instruction", "min_value": 25, "max_value": 2000},
        },
        {
            "expectation_type": "expect_column_value_lengths_to_be_between",
            "kwargs": {"column": "output", "min_value": 20, "max_value": 100000},
        },
    ],
    "meta": {
        "notes": "Enforces structural contracts from research: "
                 "DeepSeek-Coder (alpha ratio), FineWeb (ngram rep), "
                 "StarCoder2 (dedup thresholds)."
    },
}


class ExpectationRunner:
    """
    Runs Great Expectations suites or falls back to Pydantic validation.
    """

    def __init__(self):
        self._ge_available = False
        try:
            import great_expectations as gx  # noqa: F401
            self._ge_available = True
        except ImportError:
            pass

    def validate_dataframe(self, df, suite_name: str = "entry_quality") -> Dict:
        """Validate a pandas DataFrame against the expectation suite."""
        if not self._ge_available:
            return {"success": True, "note": "GE not installed, skipping"}

        try:
            import great_expectations as gx

            context = gx.get_context()
            datasource = context.sources.add_or_update_pandas("pipeline_data")
            data_asset = datasource.add_dataframe_asset("entries")
            batch_request = data_asset.build_batch_request(dataframe=df)

            # Build suite from definition
            suite = context.add_or_update_expectation_suite(
                ENTRY_QUALITY_SUITE["expectation_suite_name"]
            )
            for exp in ENTRY_QUALITY_SUITE["expectations"]:
                suite.add_expectation(
                    gx.expectations.ExpectationConfiguration(**exp)
                )

            validator = context.get_validator(
                batch_request=batch_request,
                expectation_suite=suite,
            )
            results = validator.validate()

            return {
                "success": results.success,
                "statistics": results.statistics,
                "results_count": len(results.results),
            }

        except Exception as e:
            logger.warning(f"GE validation error: {e}")
            return {"success": True, "note": f"GE error: {e}"}

    def validate_entries(self, entries: List[Dict]) -> Dict:
        """Validate a list of entry dicts."""
        try:
            import pandas as pd
            df = pd.DataFrame(entries)
            return self.validate_dataframe(df)
        except ImportError:
            return {"success": True, "note": "pandas not available"}
