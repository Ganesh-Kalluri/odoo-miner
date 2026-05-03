"""
Test Suite — Curation Stage (Phase 7)
"""

import pytest
from odoo_pipeline.assets.curation import TaskCategoryClassifier, CurationPipeline


class TestTaskClassifier:
    def test_python_default_business_logic(self):
        entry = {"metadata": {"file": "addons/sale/models/sale.py", "file_type": "python",
                               "semantic_changes": []}}
        assert TaskCategoryClassifier.classify(entry) == "business_logic"

    def test_xml_view_is_declarative(self):
        entry = {"metadata": {"file": "addons/sale/views/sale_view.xml", "file_type": "xml",
                               "semantic_changes": []}}
        assert TaskCategoryClassifier.classify(entry) == "declarative_config"

    def test_security_csv(self):
        entry = {"metadata": {"file": "addons/sale/security/ir.model.access.csv",
                               "file_type": "data", "semantic_changes": []}}
        assert TaskCategoryClassifier.classify(entry) == "security_access"

    def test_js_is_frontend(self):
        entry = {"metadata": {"file": "addons/web/static/src/views/list.js",
                               "file_type": "javascript", "semantic_changes": []}}
        assert TaskCategoryClassifier.classify(entry) == "frontend_owl"

    def test_pattern_overrides_file_type(self):
        entry = {"metadata": {"file": "addons/sale/models/sale.py", "file_type": "python",
                               "semantic_changes": ["constrains", "constraint_added"]}}
        cat = TaskCategoryClassifier.classify(entry)
        assert cat == "business_logic"  # constraint_added maps to business_logic


class TestCurationPipeline:
    def setup_method(self):
        self.pipeline = CurationPipeline({
            "curation": {
                "categories": {
                    "business_logic": {"max_share": 0.30, "boost": 1.3},
                    "declarative_config": {"max_share": 0.25, "boost": 1.0},
                },
                "reservoir": {"enabled": False},
            }
        })

    def test_classify_and_weight(self):
        entry = {
            "instruction": "Fix sale order total",
            "output": "def compute_total(self): pass",
            "metadata": {"file": "sale.py", "file_type": "python",
                         "semantic_changes": [], "quality_score": 10.0,
                         "complexity_score": 5, "lines_added": 10, "lines_deleted": 5},
            "training": {"difficulty": "intermediate"},
        }
        result = self.pipeline.classify_and_weight(entry)
        assert "task_category" in result["metadata"]
        assert result["weight"] > 0

    def test_curate_batch_ordering(self):
        entries = [
            {"instruction": "Complex refactor of Python model",
             "output": "def complex(): pass" * 10,
             "metadata": {"file": "addons/sale/models/sale.py", "file_type": "python",
                          "semantic_changes": [],
                          "quality_score": 15.0, "complexity_score": 15,
                          "lines_added": 200, "lines_deleted": 100},
             "training": {"difficulty": "advanced"}},
            {"instruction": "Simple XML view fix for sale order",
             "output": "<field name='total' readonly='1'/>" * 3,
             "metadata": {"file": "addons/sale/views/sale_view.xml", "file_type": "xml",
                          "semantic_changes": [],
                          "quality_score": 5.0, "complexity_score": 1,
                          "lines_added": 2, "lines_deleted": 1},
             "training": {"difficulty": "novice"}},
        ]
        curated = self.pipeline.curate_batch(entries)
        assert len(curated) == 2
        # Novice should come first (curriculum ordering)
        assert curated[0]["training"]["difficulty"] == "novice"

