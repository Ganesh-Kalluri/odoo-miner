"""
Curation Asset (Phase 7)
==========================
BIDS-inspired active curation with task-category balancing and
curriculum ordering.
"""

from __future__ import annotations

import logging
import math
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class TaskCategoryClassifier:
    """Classifies entries into task categories for BIDS balancing."""

    CATEGORY_PATTERNS = {
        "declarative_config": {"field_added", "view_extended", "field_removed"},
        "business_logic": {"compute_added", "method_added", "constraint_added", "onchange_added"},
        "security_access": {"access_rule", "record_rule", "groups", "sudo"},
        "frontend_owl": {"owl_component", "registry_add"},
        "database_migration": {"sql_constraint", "table_alter"},
        "algorithmic_logic": {"wizard", "cron_job", "complex_compute"},
    }

    @classmethod
    def classify(cls, entry: Dict) -> str:
        """Classify entry into a task category based on patterns."""
        patterns = set(entry.get("metadata", {}).get("semantic_changes", []))
        patterns.update(entry.get("metadata", {}).get("patterns_detected", []))

        file_type = entry.get("metadata", {}).get("file_type", "")
        file_path = entry.get("metadata", {}).get("file", "")

        # File-type based classification
        if file_type in ("xml",) or file_path.endswith('.xml'):
            if 'views' in file_path:
                return "declarative_config"
        if file_type in ("javascript",) or file_path.endswith('.js'):
            return "frontend_owl"
        if file_path.endswith('.sql'):
            return "database_migration"
        if 'security' in file_path or file_path.endswith('.csv'):
            return "security_access"

        # Pattern-based classification
        for category, cat_patterns in cls.CATEGORY_PATTERNS.items():
            if patterns & cat_patterns:
                return category

        # Default: business logic for Python, config for others
        if file_path.endswith('.py'):
            return "business_logic"
        return "declarative_config"


class CurationPipeline:
    """
    BIDS-inspired curation with:
    1. Task category classification and reweighting
    2. Quality-weighted reservoir sampling per category
    3. Curriculum ordering (novice → expert)
    """

    def __init__(self, config: Dict[str, Any]):
        c_cfg = config.get("curation", {})

        self.category_configs = c_cfg.get("categories", {})
        self.curriculum_dist = c_cfg.get("curriculum_distribution", {
            "novice": 0.20, "intermediate": 0.30, "advanced": 0.30, "expert": 0.20
        })
        r_cfg = c_cfg.get("reservoir", {})
        self.reservoir_enabled = r_cfg.get("enabled", True)
        self.reservoir_capacity = r_cfg.get("capacity_per_version", 25000)
        self.quality_exponent = r_cfg.get("quality_weight_exponent", 2.0)

        self._category_counts = Counter()
        self._reservoirs: Dict[str, List[Tuple[float, Dict]]] = defaultdict(list)
        self._stats = Counter()

    def classify_and_weight(self, entry: Dict) -> Dict:
        """Classify entry, compute category boost, apply to weight."""
        category = TaskCategoryClassifier.classify(entry)
        entry.setdefault("metadata", {})["task_category"] = category
        self._category_counts[category] += 1

        # Get category boost
        cat_cfg = self.category_configs.get(category, {})
        boost = cat_cfg.get("boost", 1.0)

        # Quality score
        quality = entry.get("metadata", {}).get("quality_score", 5.0)

        # Difficulty bonus
        diff = entry.get("training", {}).get("difficulty", "intermediate")
        diff_bonus = {"novice": 0.8, "intermediate": 1.0, "advanced": 1.3, "expert": 1.5}.get(diff, 1.0)

        # Final weight
        weight = quality * boost * diff_bonus
        entry["weight"] = round(weight, 3)

        self._stats["classified"] += 1
        return entry

    def should_include(self, entry: Dict) -> bool:
        """Check if entry's category hasn't exceeded its max share."""
        category = entry.get("metadata", {}).get("task_category", "unknown")
        cat_cfg = self.category_configs.get(category, {})
        max_share = cat_cfg.get("max_share", 0.30)

        total = sum(self._category_counts.values())
        # Don't enforce caps on small batches — proportions are meaningless
        if total < 20:
            return True

        current_share = self._category_counts.get(category, 0) / total
        if current_share > max_share * 1.5:  # Allow 50% overflow before hard cutoff
            self._stats["category_capped"] += 1
            return False
        return True

    def add_to_reservoir(self, entry: Dict) -> bool:
        """Add entry to quality-weighted reservoir sampling."""
        if not self.reservoir_enabled:
            return True

        category = entry.get("metadata", {}).get("task_category", "unknown")
        quality = entry.get("weight", 1.0)
        reservoir = self._reservoirs[category]

        if len(reservoir) < self.reservoir_capacity:
            reservoir.append((quality, entry))
            return True

        # Quality-weighted replacement
        threshold = math.pow(random.random(), 1.0 / max(quality, 0.01))
        min_idx = min(range(len(reservoir)), key=lambda i: reservoir[i][0])
        if threshold > reservoir[min_idx][0]:
            reservoir[min_idx] = (quality, entry)
            self._stats["reservoir_replacements"] += 1
            return True

        self._stats["reservoir_rejected"] += 1
        return False

    def curate_batch(self, entries: List[Dict]) -> List[Dict]:
        """
        Full curation pipeline:
        1. Classify each entry
        2. Filter by category share
        3. Apply quality-weighted selection
        4. Sort by curriculum difficulty
        """
        # Classify
        classified = [self.classify_and_weight(e) for e in entries]

        # Filter by category balance
        balanced = [e for e in classified if self.should_include(e)]

        # Sort by quality-weighted score (highest first)
        balanced.sort(key=lambda e: e.get("weight", 0), reverse=True)

        # Apply curriculum ordering
        ordered = self._curriculum_order(balanced)

        return ordered

    def _curriculum_order(self, entries: List[Dict]) -> List[Dict]:
        """Order entries from novice → expert for curriculum learning."""
        difficulty_map = {"novice": 0, "intermediate": 1, "advanced": 2, "expert": 3}

        # Assign difficulty based on complexity
        for entry in entries:
            complexity = entry.get("metadata", {}).get("complexity_score", 5)
            lines = entry.get("metadata", {}).get("lines_added", 0) + entry.get("metadata", {}).get("lines_deleted", 0)

            if complexity <= 3 and lines <= 15:
                diff = "novice"
            elif complexity <= 7 and lines <= 50:
                diff = "intermediate"
            elif complexity <= 14 and lines <= 150:
                diff = "advanced"
            else:
                diff = "expert"

            entry.setdefault("training", {})["difficulty"] = diff
            entry.setdefault("metadata", {})["curriculum_level"] = diff

        entries.sort(key=lambda e: difficulty_map.get(
            e.get("training", {}).get("difficulty", "intermediate"), 1
        ))

        return entries

    def get_category_distribution(self) -> Dict:
        total = sum(self._category_counts.values())
        if total == 0:
            return {}
        return {k: round(v / total, 3) for k, v in self._category_counts.items()}

    def get_report(self) -> Dict:
        return {
            "category_distribution": self.get_category_distribution(),
            "category_counts": dict(self._category_counts),
            **dict(self._stats),
            "reservoir_sizes": {k: len(v) for k, v in self._reservoirs.items()},
        }
