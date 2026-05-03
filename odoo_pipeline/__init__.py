"""
Odoo Data-Centric AI Pipeline
==============================
Production-ready pipeline for extracting, validating, deduplicating,
masking, decontaminating, and curating high-quality training datasets
from Odoo repositories.

Architecture:
    - Dagster software-defined assets for orchestration
    - pygit2 for high-performance git parsing
    - Great Expectations for schema validation
    - MinHash LSH + SemDeDup for multi-stage deduplication
    - Microsoft Presidio + DeBERTa for context-aware PII masking
    - N-gram overlap scanning for benchmark decontamination
    - BIDS-inspired influence selection for class balancing

Version: 2.0.0
"""

__version__ = "2.0.0"
