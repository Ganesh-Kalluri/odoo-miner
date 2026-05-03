"""
Quality Scorers (Migrated Ops)
================================
Migrated from elite_odoo_miner_enterprise.py quality scoring functions.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional


def calculate_quality_score(entry: Dict) -> float:
    """Calculate composite quality score for an entry (0-20 scale)."""
    score = 0.0
    meta = entry.get("metadata", {})

    # Instruction quality (0-5)
    instruction = entry.get("instruction", "")
    score += min(len(instruction.split()) / 8, 5.0)

    # Change size (0-6)
    added = meta.get("lines_added", 0)
    deleted = meta.get("lines_deleted", 0)
    total = added + deleted
    score += min(total / 15, 6.0)
    if total > 200:
        score -= 2.0

    # Complexity (0-3)
    score += min(meta.get("complexity_score", 0) / 7, 3.0)

    # Focused change bonus (0-2)
    if total < 150:
        score += 2.0

    # Commit type bonus (0-2)
    ct = meta.get("type", "OTHER")
    if ct in ("FIX", "IMP"):
        score += 2.0
    elif ct == "ADD":
        score += 1.0

    # Issue ref bonus (0-1)
    if meta.get("issue_refs"):
        score += 1.0

    # Semantic changes (0-2)
    sc = meta.get("semantic_changes", [])
    if sc:
        score += min(len(sc), 2.0)

    # Security relevance (0-1)
    if meta.get("security_impact"):
        score += 1.0

    return round(max(score, 0), 2)


def classify_difficulty(complexity: int, lines_changed: int) -> str:
    """Classify difficulty level for training."""
    if complexity <= 3 and lines_changed <= 15:
        return "novice"
    elif complexity <= 7 and lines_changed <= 50:
        return "intermediate"
    elif complexity <= 14 and lines_changed <= 150:
        return "advanced"
    return "expert"


def calculate_code_ratio(diff: str, file_ext: str) -> float:
    """Calculate ratio of actual code to comments/whitespace."""
    added = [l for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')]
    if not added:
        return 0.0
    code_lines = 0
    comment_markers = {
        '.py': ('#', '"""', "'''"),
        '.xml': ('<!--', '-->'),
        '.js': ('//', '/*', '*'),
        '.css': ('//', '/*', '*'),
        '.sql': ('--',),
    }
    markers = comment_markers.get(file_ext, ())
    for line in added:
        content = line[1:].strip()
        if not content:
            continue
        if not any(content.startswith(m) for m in markers):
            code_lines += 1
    return code_lines / len(added) if added else 0.0
