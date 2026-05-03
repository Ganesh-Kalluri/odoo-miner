"""
Test Suite — Deduplication Stage
"""

import pytest
from odoo_pipeline.assets.deduplication import MinHashDeduplicator, CrossVersionDeduplicator


class TestMinHash:
    def test_same_text_is_duplicate(self):
        dedup = MinHashDeduplicator(num_perms=128, threshold=0.7)
        text = "def compute_total(self): return sum(line.price for line in self.lines)"
        assert dedup.is_near_duplicate(text) is False  # First insertion
        assert dedup.is_near_duplicate(text) is True   # Duplicate

    def test_different_text_not_duplicate(self):
        dedup = MinHashDeduplicator(num_perms=128, threshold=0.7)
        dedup.is_near_duplicate("def compute_total(self): return sum(prices)")
        assert dedup.is_near_duplicate("class SaleOrder(models.Model): _name = 'sale.order'") is False

    def test_short_text_not_flagged(self):
        dedup = MinHashDeduplicator()
        assert dedup.is_near_duplicate("short") is False

    def test_stats_tracking(self):
        dedup = MinHashDeduplicator(num_perms=128, threshold=0.7)
        dedup.is_near_duplicate("some meaningful text that should be long enough for shingles")
        stats = dedup.get_stats()
        assert stats["stored"] >= 1


class TestCrossVersion:
    def test_same_diff_different_version(self):
        dedup = CrossVersionDeduplicator()
        diff = "- old_field = fields.Char()\n+ new_field = fields.Char()"
        assert dedup.is_cross_version_duplicate(diff) is False
        assert dedup.is_cross_version_duplicate(diff) is True

    def test_empty_diff(self):
        dedup = CrossVersionDeduplicator()
        assert dedup.is_cross_version_duplicate("") is False
