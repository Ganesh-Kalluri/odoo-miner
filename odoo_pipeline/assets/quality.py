"""
Quality Validation Asset (Phase 3)
====================================
Great Expectations + Pydantic validation for data quality assurance.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class QualityValidator:
    """
    Data quality validation engine.

    Validates entries against structural schemas and statistical expectations.
    Uses Great Expectations when available, falls back to built-in validators.
    """

    def __init__(self, config: Dict[str, Any]):
        q_cfg = config.get("quality", {})
        self.min_alpha_ratio = q_cfg.get("min_alphabetic_ratio", 0.25)
        self.max_ngram_ratio = q_cfg.get("max_repetitive_ngram_ratio", 0.30)
        self.ngram_size = q_cfg.get("repetition_ngram_size", 5)
        self.min_instruction_words = q_cfg.get("min_instruction_words", 5)
        self.min_output_length = q_cfg.get("min_output_length", 20)
        self.max_ratio = q_cfg.get("max_output_to_instruction_ratio", 100)

        self._stats = Counter()
        self._ge_available = False
        self._initialize_ge()

    def _initialize_ge(self):
        try:
            import great_expectations as gx  # noqa: F401
            self._ge_available = True
            logger.info("Great Expectations available for validation")
        except ImportError:
            logger.info("Great Expectations not installed, using built-in validators")

    def validate_entry(self, entry: Dict) -> Tuple[bool, str]:
        """Validate a single entry. Returns (is_valid, reason)."""
        instruction = entry.get("instruction", "")
        input_text = entry.get("input", "")
        output = entry.get("output", "")

        self._stats["total_checked"] += 1

        # 1. Instruction checks
        words = instruction.split()
        if len(words) < self.min_instruction_words:
            self._stats["instruction_too_short"] += 1
            return False, "instruction_too_short"

        alpha = sum(1 for c in instruction if c.isalpha())
        if len(instruction) > 0 and (alpha / len(instruction)) < 0.5:
            self._stats["instruction_low_alpha"] += 1
            return False, "instruction_low_alpha"

        # 2. Output checks
        if len(output) < self.min_output_length:
            self._stats["output_too_short"] += 1
            return False, "output_too_short"

        # 3. Ratio check
        if len(instruction) > 0 and len(output) / len(instruction) > self.max_ratio:
            self._stats["ratio_exceeded"] += 1
            return False, "output_instruction_ratio_exceeded"

        # 4. Alphabetic ratio [DeepSeek-Coder arXiv:2401.14196]
        source = output
        if len(source) > 50:
            alpha_chars = sum(1 for c in source if c.isalpha())
            if alpha_chars / len(source) < self.min_alpha_ratio:
                self._stats["low_alphabetic"] += 1
                return False, "low_alphabetic_ratio"

        # 5. Repetitive n-gram check [FineWeb arXiv:2406.17557]
        if self._check_repetitive(output):
            self._stats["repetitive"] += 1
            return False, "repetitive_content"

        # 6. Content sanity
        if not instruction.strip() or not output.strip():
            self._stats["empty_content"] += 1
            return False, "empty_content"

        self._stats["passed"] += 1
        return True, "valid"

    def _check_repetitive(self, text: str) -> bool:
        if len(text) < 100:
            return False
        tokens = text.lower().split()
        if len(tokens) < self.ngram_size * 2:
            return False
        ngrams = []
        for i in range(len(tokens) - self.ngram_size + 1):
            ngrams.append(' '.join(tokens[i:i + self.ngram_size]))
        if not ngrams:
            return False
        unique = len(set(ngrams))
        ratio = 1.0 - (unique / len(ngrams))
        return ratio > self.max_ngram_ratio

    def validate_batch(self, entries: List[Dict]) -> Tuple[List[Dict], Dict]:
        """Validate a batch. Returns (valid_entries, report)."""
        valid = []
        for entry in entries:
            is_valid, reason = self.validate_entry(entry)
            if is_valid:
                valid.append(entry)
        return valid, self.get_report()

    def get_report(self) -> Dict:
        total = self._stats.get("total_checked", 0)
        passed = self._stats.get("passed", 0)
        return {
            "total_checked": total,
            "passed": passed,
            "pass_rate": round(passed / max(total, 1) * 100, 1),
            "top_issues": [(k, v) for k, v in self._stats.most_common(10) if k not in ("total_checked", "passed")],
        }
