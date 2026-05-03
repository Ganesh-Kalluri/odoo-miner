"""
Benchmark Store Resource (Phase 6)
====================================
Loads and indexes benchmark datasets for decontamination scanning.
Builds high-order n-gram indices for HumanEval, MBPP, and RepoExec.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class BenchmarkStore:
    """
    Stores and indexes code benchmarks for decontamination.

    Builds n-gram indices for each benchmark's canonical solutions,
    enabling O(1) overlap checking per n-gram.
    """

    def __init__(self, ngram_order: int = 13, overlap_threshold: float = 0.10):
        self.ngram_order = ngram_order
        self.overlap_threshold = overlap_threshold
        self._benchmarks: Dict[str, Set[str]] = {}  # name → set of n-grams
        self._loaded = False
        self._stats = {"benchmarks_loaded": 0, "total_ngrams": 0}

    def load_benchmark(self, name: str, path: str, fields: List[str]):
        """Load a benchmark dataset and build its n-gram index."""
        if not os.path.exists(path):
            logger.warning(f"Benchmark file not found: {path}")
            return

        ngrams: Set[str] = set()
        entries_loaded = 0

        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        for field in fields:
                            text = entry.get(field, "")
                            if isinstance(text, list):
                                text = "\n".join(str(t) for t in text)
                            if isinstance(text, str) and len(text) > 20:
                                entry_ngrams = self._extract_ngrams(text)
                                ngrams.update(entry_ngrams)
                        entries_loaded += 1
                    except json.JSONDecodeError:
                        continue

            self._benchmarks[name] = ngrams
            self._stats["benchmarks_loaded"] += 1
            self._stats["total_ngrams"] += len(ngrams)
            logger.info(f"Loaded benchmark '{name}': {entries_loaded} entries, {len(ngrams)} n-grams")

        except Exception as e:
            logger.error(f"Failed to load benchmark '{name}': {e}")

    def load_all(self, benchmark_configs: List[Dict]):
        """Load all configured benchmarks."""
        for config in benchmark_configs:
            self.load_benchmark(
                name=config["name"],
                path=config["path"],
                fields=config["fields"],
            )
        self._loaded = True

    def _extract_ngrams(self, text: str) -> Set[str]:
        """Extract n-grams from text after normalization."""
        # Normalize: lowercase, collapse whitespace, remove comments
        normalized = text.lower()
        normalized = re.sub(r'#[^\n]*', '', normalized)  # Remove Python comments
        normalized = re.sub(r'//[^\n]*', '', normalized)  # Remove JS comments
        normalized = re.sub(r'/\*.*?\*/', '', normalized, flags=re.DOTALL)  # Block comments
        normalized = re.sub(r'\s+', ' ', normalized).strip()

        tokens = normalized.split()
        if len(tokens) < self.ngram_order:
            return set()

        ngrams = set()
        for i in range(len(tokens) - self.ngram_order + 1):
            ngram = " ".join(tokens[i:i + self.ngram_order])
            ngrams.add(ngram)
        return ngrams

    def check_contamination(self, text: str) -> Dict:
        """
        Check if a text is contaminated by any benchmark.

        Returns:
            Dict with keys: is_clean, matched_benchmark, overlap_ratio,
            matched_ngrams, total_ngrams
        """
        result = {
            "is_clean": True,
            "matched_benchmark": None,
            "overlap_ratio": 0.0,
            "matched_ngrams": 0,
            "total_ngrams": 0,
        }

        if not self._benchmarks or not text:
            return result

        entry_ngrams = self._extract_ngrams(text)
        if not entry_ngrams:
            return result

        result["total_ngrams"] = len(entry_ngrams)

        # Check against each benchmark
        for bench_name, bench_ngrams in self._benchmarks.items():
            overlap = entry_ngrams & bench_ngrams
            overlap_ratio = len(overlap) / len(entry_ngrams) if entry_ngrams else 0.0

            if overlap_ratio > result["overlap_ratio"]:
                result["overlap_ratio"] = overlap_ratio
                result["matched_ngrams"] = len(overlap)
                result["matched_benchmark"] = bench_name

        # Determine if contaminated
        if result["overlap_ratio"] > self.overlap_threshold:
            result["is_clean"] = False

        return result

    def check_batch(self, texts: List[str]) -> List[Dict]:
        """Check contamination for a batch of texts."""
        return [self.check_contamination(text) for text in texts]

    def get_stats(self) -> Dict:
        return {
            **self._stats,
            "benchmarks": {name: len(ngrams) for name, ngrams in self._benchmarks.items()},
        }
