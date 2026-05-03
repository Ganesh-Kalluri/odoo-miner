"""
Test Suite — Privacy Masking Stage
"""

import pytest
from odoo_pipeline.resources.presidio_engine import PresidioEngine, OdooCodeRecognizer


class TestCodeRecognizer:
    def test_field_definition_is_code_context(self):
        text = "phone = fields.Char(string='Phone')"
        assert OdooCodeRecognizer.is_code_context(text, 0, 5) is True

    def test_api_decorator_is_code_context(self):
        text = "    @api.depends('partner_id.email')"
        assert OdooCodeRecognizer.is_code_context(text, 25, 30) is True

    def test_plain_email_is_not_code_context(self):
        text = "Contact me at john.doe@example.com for questions"
        assert OdooCodeRecognizer.is_code_context(text, 14, 34) is False


class TestPresidioEngine:
    def setup_method(self):
        self.engine = PresidioEngine(code_aware=True)

    def test_scrub_entry_preserves_structure(self):
        entry = {
            "instruction": "Fix the sale order model",
            "input": "class SaleOrder: pass",
            "output": "class SaleOrder: pass",
            "metadata": {"author": "Alice", "commit": "abc123"},
        }
        result = self.engine.scrub_entry(entry)
        assert "instruction" in result
        assert "output" in result
        # Author should be generalized
        assert result["metadata"]["author"] == "A."

    def test_detects_real_email(self):
        detections = self.engine.analyze("Send to john.doe@example.com please")
        emails = [d for d in detections if d["entity_type"] == "EMAIL_ADDRESS"]
        assert len(emails) >= 1

    def test_report(self):
        self.engine.scrub_entry({"instruction": "test", "input": "", "output": "",
                                  "metadata": {"author": "Bob"}})
        report = self.engine.get_report()
        assert report["entries_cleaned"] >= 1
