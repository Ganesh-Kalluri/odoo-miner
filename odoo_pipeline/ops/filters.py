"""
Quality Filters (Migrated Ops)
================================
Migrated from elite_odoo_miner_enterprise.py filtering functions.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


def check_alphabetic_ratio(text: str, min_ratio: float = 0.25) -> bool:
    """[DeepSeek-Coder arXiv:2401.14196] Alphabetic ratio filter."""
    if not text or len(text) < 50:
        return True
    alpha = sum(1 for c in text if c.isalpha())
    return (alpha / len(text)) >= min_ratio


def check_json_yaml_size(filepath: str, content: str,
                         min_chars: int = 50, max_chars: int = 5000) -> bool:
    """[DeepSeek-Coder arXiv:2401.14196] JSON/YAML size filter."""
    ext = filepath.rsplit('.', 1)[-1].lower() if '.' in filepath else ''
    if ext in ('json', 'yaml', 'yml'):
        return min_chars <= len(content) <= max_chars
    return True


def check_repetitive_ngrams(text: str, ngram_size: int = 5,
                             max_ratio: float = 0.30) -> bool:
    """[FineWeb arXiv:2406.17557] Repetitive n-gram filter."""
    if len(text) < 100:
        return True
    tokens = text.lower().split()
    if len(tokens) < ngram_size * 2:
        return True
    ngrams = [' '.join(tokens[i:i+ngram_size]) for i in range(len(tokens) - ngram_size + 1)]
    if not ngrams:
        return True
    unique_ratio = len(set(ngrams)) / len(ngrams)
    return (1.0 - unique_ratio) <= max_ratio


def check_import_ratio(diff: str, max_import_ratio: float = 0.7) -> bool:
    """Filter import-heavy changes."""
    added = len(re.findall(r'^\+', diff, re.MULTILINE))
    removed = len(re.findall(r'^-', diff, re.MULTILINE))
    total = added + removed
    if total == 0:
        return True
    imports = len(re.findall(r'^[+-]\s*(?:import|from .+ import)', diff, re.MULTILINE))
    return (imports / total) <= max_import_ratio


def apply_filters(entry: Dict, config: Dict = None) -> Tuple[bool, str]:
    """Apply all quality filters to an entry. Returns (passed, reason)."""
    output = entry.get("output", "")
    instruction = entry.get("instruction", "")
    filepath = entry.get("metadata", {}).get("file", "")

    if not check_alphabetic_ratio(output):
        return False, "low_alphabetic_ratio"

    if not check_json_yaml_size(filepath, entry.get("input", "")):
        return False, "json_yaml_size"

    if not check_repetitive_ngrams(output):
        return False, "repetitive_ngrams"

    if not check_import_ratio(output):
        return False, "mostly_imports"

    return True, "passed"
