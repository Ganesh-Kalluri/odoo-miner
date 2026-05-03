"""
Dagster Definitions
====================
Software-defined assets entry point for the Odoo pipeline.

Defines the DAG:
    raw_commits → validated_entries → deduplicated_entries
    → masked_entries → decontaminated_entries → curated_dataset

Launch: dagster dev -f odoo_pipeline/definitions.py
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load pipeline configuration from YAML."""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "config", "default.yaml")
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    logger.warning(f"Config not found at {config_path}, using defaults")
    return {}


def run_pipeline(config_path: str = None, branches: List[str] = None,
                 output_dir: str = None, max_entries: int = None):
    """
    Execute the full pipeline programmatically (non-Dagster mode).
    
    This is the main entry point for running the pipeline without Dagster.
    Dagster users should use `dagster dev` with the asset definitions instead.
    """
    from odoo_pipeline.assets.extraction import ExtractionPipeline
    from odoo_pipeline.assets.quality import QualityValidator
    from odoo_pipeline.assets.deduplication import DeduplicationPipeline
    from odoo_pipeline.assets.privacy import PrivacyPipeline
    from odoo_pipeline.assets.decontamination import DecontaminationPipeline
    from odoo_pipeline.assets.curation import CurationPipeline
    from odoo_pipeline.assets.dependency_graph import DependencyGraph
    from odoo_pipeline.ops.scorers import calculate_quality_score
    from odoo_pipeline.ops.formatters import export_entries
    from odoo_pipeline.ops.filters import apply_filters
    from odoo_pipeline.resources.mlflow_tracker import MLflowTracker

    # Load config
    config = load_config(config_path)
    
    # Apply overrides
    if branches:
        config.setdefault("repository", {})["branches"] = branches
    if output_dir:
        config.setdefault("output", {})["directory"] = output_dir
    
    out_dir = config.get("output", {}).get("directory", "./output")
    base_name = config.get("output", {}).get("base_name", "odoo_dataset_v2")
    export_formats = config.get("output", {}).get("formats", ["openai_chat", "alpaca"])
    os.makedirs(out_dir, exist_ok=True)

    # Initialize pipeline stages
    logger.info("Initializing pipeline stages...")
    extractor = ExtractionPipeline(config)
    validator = QualityValidator(config)
    dedup = DeduplicationPipeline(config)
    privacy = PrivacyPipeline(config)
    decontam = DecontaminationPipeline(config)
    curator = CurationPipeline(config)
    tracker = MLflowTracker(
        tracking_uri=config.get("mlflow", {}).get("tracking_uri", "mlruns"),
        experiment_name=config.get("mlflow", {}).get("experiment_name", "odoo-pipeline"),
    )

    # Optional: dependency graph
    repo_path = config.get("repository", {}).get("path", "")
    dep_graph = None
    if os.path.exists(repo_path):
        dep_graph = DependencyGraph(repo_path)

    global_stats = {"versions": {}}

    with tracker.start_run(run_name="full_pipeline"):
        tracker.log_params({
            "branches": str(config.get("repository", {}).get("branches", [])),
            "output_dir": out_dir,
            "export_formats": str(export_formats),
        })

        all_entries = []

        for branch, entry in extractor.extract_all():
            # Stage 1: Quality filters
            passed, reason = apply_filters(entry)
            if not passed:
                continue

            # Stage 2: Schema validation
            valid, reason = validator.validate_entry(entry)
            if not valid:
                continue

            # Stage 3: Quality scoring
            entry["metadata"]["quality_score"] = calculate_quality_score(entry)

            # Stage 4: Deduplication
            if dedup.is_duplicate(entry):
                continue

            # Stage 5: Privacy masking
            entry = privacy.scrub_entry(entry)

            # Stage 6: Decontamination
            result = decontam.check_entry(entry)
            if not result.get("is_clean", True):
                continue

            # Stage 7: Dependency enrichment
            if dep_graph:
                modified = [entry.get("metadata", {}).get("file", "")]
                entry = dep_graph.enrich_entry(entry, modified)

            # Stage 8: Curation classification
            entry = curator.classify_and_weight(entry)
            if not curator.should_include(entry):
                continue

            all_entries.append(entry)

            if max_entries and len(all_entries) >= max_entries:
                logger.info(f"Reached max entries limit: {max_entries}")
                break

        # Curate final batch
        logger.info(f"Curating {len(all_entries)} entries...")
        curated = curator.curate_batch(all_entries)

        # Export
        logger.info(f"Exporting {len(curated)} curated entries...")
        export_results = export_entries(curated, out_dir, base_name, export_formats)

        # Also write raw JSONL
        raw_path = os.path.join(out_dir, f"{base_name}_raw.jsonl")
        with open(raw_path, 'w', encoding='utf-8') as f:
            for entry in curated:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

        # Log final stats
        tracker.log_metric("total_curated_entries", len(curated))
        tracker.log_stage_report("quality", validator.get_report())
        tracker.log_stage_report("deduplication", dedup.get_report())
        tracker.log_stage_report("privacy", privacy.get_report())
        tracker.log_stage_report("decontamination", decontam.get_report())
        tracker.log_stage_report("curation", curator.get_report())

        logger.info(f"\n{'='*60}")
        logger.info(f"PIPELINE COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"  Total curated entries: {len(curated)}")
        logger.info(f"  Output directory: {out_dir}")
        for fmt, path in export_results.items():
            logger.info(f"  - {fmt}: {path}")
        logger.info(f"  Raw JSONL: {raw_path}")
        logger.info(f"  Quality: {validator.get_report()}")
        logger.info(f"  Dedup: {dedup.get_report()}")
        logger.info(f"  Privacy: {privacy.get_report()}")
        logger.info(f"  Decontamination: {decontam.get_report()}")
        logger.info(f"  Curation: {curator.get_report()}")

    return {
        "entries": len(curated),
        "exports": export_results,
        "raw_path": raw_path,
    }


# ── Dagster asset definitions (only loaded when Dagster is available) ──

def get_dagster_definitions():
    """Create Dagster Definitions object for `dagster dev`."""
    try:
        from dagster import (
            Definitions, asset, AssetExecutionContext,
            StaticPartitionsDefinition,
        )
    except ImportError:
        logger.warning("Dagster not installed. Use run_pipeline() for direct execution.")
        return None

    config = load_config()
    branches = config.get("repository", {}).get("branches", ["18.0"])
    version_partitions = StaticPartitionsDefinition(branches)

    @asset(partitions_def=version_partitions, group_name="extraction")
    def extracted_entries(context: AssetExecutionContext):
        """Stage 1: Extract raw entries from git commits."""
        from odoo_pipeline.assets.extraction import ExtractionPipeline
        branch = context.partition_key
        extractor = ExtractionPipeline(config)
        entries = list(extractor.extract_version(branch))
        context.log.info(f"Extracted {len(entries)} entries from {branch}")
        return entries

    @asset(partitions_def=version_partitions, group_name="validation")
    def validated_entries(context: AssetExecutionContext, extracted_entries):
        """Stage 2: Validate entries against quality schemas."""
        from odoo_pipeline.assets.quality import QualityValidator
        from odoo_pipeline.ops.filters import apply_filters
        validator = QualityValidator(config)
        valid = []
        for entry in extracted_entries:
            passed, _ = apply_filters(entry)
            if not passed:
                continue
            is_valid, _ = validator.validate_entry(entry)
            if is_valid:
                valid.append(entry)
        context.log.info(f"Validated: {len(valid)}/{len(extracted_entries)} passed")
        return valid

    @asset(partitions_def=version_partitions, group_name="deduplication")
    def deduplicated_entries(context: AssetExecutionContext, validated_entries):
        """Stage 3: Multi-stage deduplication (MinHash + SemDeDup)."""
        from odoo_pipeline.assets.deduplication import DeduplicationPipeline
        dedup = DeduplicationPipeline(config)
        clean = [e for e in validated_entries if not dedup.is_duplicate(e)]
        context.log.info(f"Dedup: {len(clean)}/{len(validated_entries)} survived")
        return clean

    @asset(partitions_def=version_partitions, group_name="privacy")
    def masked_entries(context: AssetExecutionContext, deduplicated_entries):
        """Stage 4: PII masking via Presidio."""
        from odoo_pipeline.assets.privacy import PrivacyPipeline
        privacy = PrivacyPipeline(config)
        masked = privacy.scrub_batch(deduplicated_entries)
        context.log.info(f"Privacy scrubbed {len(masked)} entries")
        return masked

    @asset(partitions_def=version_partitions, group_name="decontamination")
    def decontaminated_entries(context: AssetExecutionContext, masked_entries):
        """Stage 5: Benchmark decontamination."""
        from odoo_pipeline.assets.decontamination import DecontaminationPipeline
        decontam = DecontaminationPipeline(config)
        clean = decontam.decontaminate_batch(masked_entries)
        context.log.info(f"Decontamination: {len(clean)}/{len(masked_entries)} clean")
        return clean

    @asset(partitions_def=version_partitions, group_name="curation")
    def curated_dataset(context: AssetExecutionContext, decontaminated_entries):
        """Stage 6: BIDS-inspired curation and curriculum ordering."""
        from odoo_pipeline.assets.curation import CurationPipeline
        curator = CurationPipeline(config)
        curated = curator.curate_batch(decontaminated_entries)
        context.log.info(f"Curated: {len(curated)} entries (from {len(decontaminated_entries)})")
        return curated

    return Definitions(
        assets=[extracted_entries, validated_entries, deduplicated_entries,
                masked_entries, decontaminated_entries, curated_dataset],
    )


# Auto-create definitions for `dagster dev`
try:
    defs = get_dagster_definitions()
except Exception:
    defs = None
