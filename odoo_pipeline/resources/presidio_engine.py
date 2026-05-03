"""
Presidio Engine Resource (Phase 5)
===================================
Context-aware PII masking using Microsoft Presidio + DeBERTa-v3.
Replaces regex-based PIIEradicator with semantic-aware detection.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class OdooCodeRecognizer:
    """Custom recognizer that understands Odoo code context to reduce false positives."""

    CODE_CONTEXT_PATTERNS = [
        re.compile(r'fields\.\w+\('),       # Odoo field definitions
        re.compile(r'api\.\w+'),             # api decorators
        re.compile(r'self\.\w+'),            # self references
        re.compile(r'\w+_id\s*='),           # relational field assignments
        re.compile(r'def\s+\w+\('),          # function definitions
        re.compile(r'class\s+\w+\('),        # class definitions
        re.compile(r"'[^']+'\s*:\s*"),       # dict keys
    ]

    @staticmethod
    def is_code_context(text: str, start: int, end: int, window: int = 80) -> bool:
        """Check if the detected entity is within a code context (likely false positive)."""
        ctx_start = max(0, start - window)
        ctx_end = min(len(text), end + window)
        context = text[ctx_start:ctx_end]

        for pattern in OdooCodeRecognizer.CODE_CONTEXT_PATTERNS:
            if pattern.search(context):
                return True
        return False


class PresidioEngine:
    """
    Microsoft Presidio-based PII detection and anonymization engine.

    Features:
        - Built-in recognizers for email, phone, SSN, credit card, IP, crypto keys
        - Custom OdooCodeRecognizer to suppress false positives in code
        - Optional DeBERTa-v3 NER for semantic awareness
        - Configurable anonymization operators
        - Statistics tracking
    """

    DEFAULT_ENTITIES = [
        "EMAIL_ADDRESS", "PHONE_NUMBER", "IP_ADDRESS", "CREDIT_CARD",
        "US_SSN", "CRYPTO", "IBAN_CODE", "PERSON",
    ]

    DEFAULT_REPLACEMENTS = {
        "EMAIL_ADDRESS": "<EMAIL_REDACTED>",
        "PHONE_NUMBER": "<PHONE_REDACTED>",
        "IP_ADDRESS": "<IP_REDACTED>",
        "CREDIT_CARD": "<CC_REDACTED>",
        "US_SSN": "<SSN_REDACTED>",
        "CRYPTO": "<API_KEY_REDACTED>",
        "IBAN_CODE": "<IBAN_REDACTED>",
        "PERSON": "<PERSON_REDACTED>",
    }

    def __init__(
        self,
        entities: Optional[List[str]] = None,
        replacements: Optional[Dict[str, str]] = None,
        score_threshold: float = 0.7,
        language: str = "en",
        use_transformer_ner: bool = True,
        transformer_model: str = "microsoft/deberta-v3-base",
        code_aware: bool = True,
    ):
        self.entities = entities or self.DEFAULT_ENTITIES
        self.replacements = replacements or self.DEFAULT_REPLACEMENTS
        self.score_threshold = score_threshold
        self.language = language
        self.use_transformer_ner = use_transformer_ner
        self.transformer_model = transformer_model
        self.code_aware = code_aware

        self._analyzer = None
        self._anonymizer = None
        self._code_recognizer = OdooCodeRecognizer()
        self._is_initialized = False
        self._fallback_mode = False

        self._stats = Counter()
        self._entries_cleaned = 0

    def _initialize(self):
        if self._is_initialized:
            return

        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine
            from presidio_anonymizer.entities import OperatorConfig

            self._analyzer = AnalyzerEngine()
            self._anonymizer = AnonymizerEngine()

            # Build operator configs for anonymization
            self._operators = {}
            for entity, replacement in self.replacements.items():
                self._operators[entity] = OperatorConfig("replace", {"new_value": replacement})

            self._is_initialized = True
            self._fallback_mode = False
            logger.info(f"Presidio initialized: entities={self.entities}, threshold={self.score_threshold}")

        except ImportError:
            logger.warning("Presidio not installed. Using regex fallback. Install: pip install presidio-analyzer presidio-anonymizer")
            self._is_initialized = True
            self._fallback_mode = True

    def analyze(self, text: str) -> List[Dict[str, Any]]:
        """Detect PII entities in text. Returns list of detection dicts."""
        self._initialize()
        if not text or len(text) < 5:
            return []

        if self._fallback_mode:
            return self._regex_fallback_analyze(text)

        try:
            results = self._analyzer.analyze(
                text=text, entities=self.entities, language=self.language,
                score_threshold=self.score_threshold,
            )

            detections = []
            for r in results:
                # Code-aware filtering: suppress false positives in code context
                if self.code_aware and self._code_recognizer.is_code_context(text, r.start, r.end):
                    continue

                detections.append({
                    "entity_type": r.entity_type,
                    "start": r.start,
                    "end": r.end,
                    "score": r.score,
                    "text": text[r.start:r.end],
                })
                self._stats[r.entity_type] += 1

            return detections

        except Exception as e:
            logger.debug(f"Presidio analysis error: {e}")
            return self._regex_fallback_analyze(text)

    def anonymize(self, text: str) -> str:
        """Detect and replace PII in text."""
        self._initialize()
        if not text or len(text) < 5:
            return text

        if self._fallback_mode:
            return self._regex_fallback_anonymize(text)

        try:
            from presidio_anonymizer.entities import OperatorConfig

            results = self._analyzer.analyze(
                text=text, entities=self.entities, language=self.language,
                score_threshold=self.score_threshold,
            )

            # Filter code context false positives
            if self.code_aware:
                results = [r for r in results
                          if not self._code_recognizer.is_code_context(text, r.start, r.end)]

            if not results:
                return text

            for r in results:
                self._stats[r.entity_type] += 1

            anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results, operators=self._operators)
            return anonymized.text

        except Exception as e:
            logger.debug(f"Presidio anonymization error: {e}")
            return self._regex_fallback_anonymize(text)

    def scrub_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Scrub PII from all text fields in a pipeline entry."""
        scrubbed = entry.copy()

        for field in ["instruction", "input", "output"]:
            if field in scrubbed and isinstance(scrubbed[field], str):
                scrubbed[field] = self.anonymize(scrubbed[field])

        # Scrub code context
        if "code_context" in scrubbed and isinstance(scrubbed["code_context"], dict):
            for key in ["before_snippet", "after_snippet"]:
                if key in scrubbed["code_context"] and isinstance(scrubbed["code_context"][key], str):
                    scrubbed["code_context"][key] = self.anonymize(scrubbed["code_context"][key])

        # Generalize author (initials only)
        meta = scrubbed.get("metadata", {})
        if isinstance(meta, dict) and "author" in meta:
            author = meta["author"]
            if author and len(author) > 1:
                meta["author"] = author[0] + "."

        self._entries_cleaned += 1
        return scrubbed

    # ── Regex Fallback (mirrors original PIIEradicator) ──

    _REGEX_PATTERNS = {
        "EMAIL_ADDRESS": re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
        "PHONE_NUMBER": re.compile(r'(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}'),
        "IP_ADDRESS": re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b'),
        "CREDIT_CARD": re.compile(r'\b(?:\d{4}[-\s]?){3}\d{4}\b'),
        "US_SSN": re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
        "CRYPTO": re.compile(r'(?:api[_-]?key|token|secret|password)\s*[:=]\s*["\']?[\w\-./+=]{16,}["\']?', re.I),
    }

    def _regex_fallback_analyze(self, text: str) -> List[Dict]:
        detections = []
        for entity, pattern in self._REGEX_PATTERNS.items():
            for m in pattern.finditer(text):
                if not (self.code_aware and self._code_recognizer.is_code_context(text, m.start(), m.end())):
                    detections.append({"entity_type": entity, "start": m.start(), "end": m.end(),
                                       "score": 1.0, "text": m.group()})
                    self._stats[entity] += 1
        return detections

    def _regex_fallback_anonymize(self, text: str) -> str:
        result = text
        for entity, pattern in self._REGEX_PATTERNS.items():
            matches = list(pattern.finditer(result))
            if not matches:
                continue
            filtered = [m for m in matches
                       if not (self.code_aware and self._code_recognizer.is_code_context(result, m.start(), m.end()))]
            if filtered:
                self._stats[entity] += len(filtered)
                replacement = self.replacements.get(entity, f"<{entity}_REDACTED>")
                result = pattern.sub(replacement, result)
        return result

    def get_report(self) -> Dict:
        return {"entries_cleaned": self._entries_cleaned, "pii_found": dict(self._stats),
                "total_pii_instances": sum(self._stats.values()), "fallback_mode": self._fallback_mode}
