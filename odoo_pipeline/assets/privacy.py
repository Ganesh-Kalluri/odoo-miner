"""
Privacy Masking Asset (Phase 5)
================================
Applies Presidio-based PII detection/anonymization to pipeline entries.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from odoo_pipeline.resources.presidio_engine import PresidioEngine

logger = logging.getLogger(__name__)


class PrivacyPipeline:
    """
    Scrubs PII from pipeline entries using Presidio or regex fallback.
    Wraps PresidioEngine for batch processing.
    """

    def __init__(self, config: Dict[str, Any]):
        p_cfg = config.get("privacy", {})
        presidio_cfg = p_cfg.get("presidio", {})
        ner_cfg = p_cfg.get("transformer_ner", {})
        code_cfg = p_cfg.get("code_aware", {})
        replacements = p_cfg.get("replacements", {})

        self.enabled = presidio_cfg.get("enabled", True)

        self.engine = PresidioEngine(
            entities=presidio_cfg.get("entities"),
            replacements=replacements if replacements else None,
            score_threshold=presidio_cfg.get("score_threshold", 0.7),
            language=presidio_cfg.get("language", "en"),
            use_transformer_ner=ner_cfg.get("enabled", True),
            transformer_model=ner_cfg.get("model", "microsoft/deberta-v3-base"),
            code_aware=code_cfg.get("enabled", True),
        )

    def scrub_entry(self, entry: Dict) -> Dict:
        """Scrub PII from a single entry."""
        if not self.enabled:
            return entry
        return self.engine.scrub_entry(entry)

    def scrub_batch(self, entries: List[Dict]) -> List[Dict]:
        """Scrub PII from a batch of entries."""
        if not self.enabled:
            return entries
        return [self.engine.scrub_entry(e) for e in entries]

    def get_report(self) -> Dict:
        return self.engine.get_report()
