"""
Decontamination Asset (Phase 6)
================================
N-gram overlap scanning against HumanEval, MBPP, RepoExec benchmarks.
Excises contaminated entries to prevent test-set leakage.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

from odoo_pipeline.resources.benchmark_store import BenchmarkStore

logger = logging.getLogger(__name__)


class DecontaminationPipeline:
    """
    Scans pipeline entries against benchmark datasets and removes
    those with excessive n-gram overlap (test-set leakage).
    """

    def __init__(self, config: Dict[str, Any]):
        d_cfg = config.get("decontamination", {})
        self.enabled = d_cfg.get("enabled", True)
        self.ngram_order = d_cfg.get("ngram_order", 13)
        self.overlap_threshold = d_cfg.get("overlap_threshold", 0.10)
        self.benchmark_configs = d_cfg.get("benchmarks", [])

        self.store = BenchmarkStore(
            ngram_order=self.ngram_order,
            overlap_threshold=self.overlap_threshold,
        )

        self._stats = {"checked": 0, "contaminated": 0, "clean": 0, "per_benchmark": {}}

        # Load benchmarks if available
        if self.enabled and self.benchmark_configs:
            self._load_benchmarks()

    def _load_benchmarks(self):
        """Load benchmark datasets."""
        for cfg in self.benchmark_configs:
            path = cfg.get("path", "")
            # Try relative to working directory
            if not os.path.isabs(path):
                path = os.path.join(os.getcwd(), path)
            if os.path.exists(path):
                self.store.load_benchmark(
                    name=cfg["name"], path=path, fields=cfg["fields"]
                )
            else:
                logger.warning(f"Benchmark not found: {path} — skipping {cfg['name']}")

    def check_entry(self, entry: Dict) -> Dict:
        """
        Check a single entry for benchmark contamination.
        Returns the decontamination result dict.
        """
        if not self.enabled:
            return {"is_clean": True}

        output = entry.get("output", "")
        result = self.store.check_contamination(output)

        self._stats["checked"] += 1
        if result["is_clean"]:
            self._stats["clean"] += 1
        else:
            self._stats["contaminated"] += 1
            bench = result.get("matched_benchmark", "unknown")
            self._stats["per_benchmark"][bench] = self._stats["per_benchmark"].get(bench, 0) + 1

        return result

    def decontaminate_batch(self, entries: List[Dict]) -> List[Dict]:
        """Remove contaminated entries from a batch."""
        if not self.enabled:
            return entries

        clean = []
        for entry in entries:
            result = self.check_entry(entry)
            if result["is_clean"]:
                entry["decontamination"] = result
                clean.append(entry)
            else:
                logger.debug(
                    f"Contaminated entry removed: "
                    f"benchmark={result['matched_benchmark']}, "
                    f"overlap={result['overlap_ratio']:.3f}"
                )
        return clean

    def get_report(self) -> Dict:
        return {
            **self._stats,
            "benchmarks_loaded": self.store.get_stats().get("benchmarks_loaded", 0),
        }
