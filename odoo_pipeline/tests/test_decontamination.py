"""
Test Suite — Decontamination Stage
"""

import json
import os
import pytest
import tempfile
from odoo_pipeline.resources.benchmark_store import BenchmarkStore


class TestBenchmarkStore:
    def test_ngram_extraction(self):
        store = BenchmarkStore(ngram_order=3)
        ngrams = store._extract_ngrams("the quick brown fox jumps over the lazy dog")
        assert len(ngrams) > 0

    def test_short_text_no_ngrams(self):
        store = BenchmarkStore(ngram_order=13)
        ngrams = store._extract_ngrams("too short")
        assert len(ngrams) == 0

    def test_no_contamination_without_benchmarks(self):
        store = BenchmarkStore()
        result = store.check_contamination("def hello(): return 'world'")
        assert result["is_clean"] is True

    def test_contamination_detection(self):
        store = BenchmarkStore(ngram_order=3, overlap_threshold=0.3)

        # Create temp benchmark file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            benchmark_text = "def solution_function compute the total sum of elements in list"
            f.write(json.dumps({"code": benchmark_text}) + "\n")
            f.flush()
            temp_path = f.name

        try:
            store.load_benchmark("test", temp_path, ["code"])
            # Same text should be contaminated
            result = store.check_contamination(benchmark_text)
            assert result["is_clean"] is False
            assert result["matched_benchmark"] == "test"
        finally:
            os.unlink(temp_path)

    def test_clean_text_not_contaminated(self):
        store = BenchmarkStore(ngram_order=3, overlap_threshold=0.3)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write(json.dumps({"code": "def fibonacci(n): return fib(n-1) + fib(n-2)"}) + "\n")
            f.flush()
            temp_path = f.name

        try:
            store.load_benchmark("test", temp_path, ["code"])
            result = store.check_contamination(
                "class OdooSaleOrder(models.Model): _name = 'sale.order'"
            )
            assert result["is_clean"] is True
        finally:
            os.unlink(temp_path)
