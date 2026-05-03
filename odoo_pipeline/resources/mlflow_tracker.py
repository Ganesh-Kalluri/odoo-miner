"""
MLflow Tracker Resource
=======================
Wraps MLflow for experiment tracking, metric logging, and artifact management.

Replaces:
    - Manual JSON report writing in mine_enterprise_dataset() (original lines 5882-5884)
    - Scattered logger.info() calls for metrics throughout the script

Provides:
    - Automatic experiment creation and run management
    - Per-stage metric logging (acceptance rate, dedup ratio, quality distribution)
    - Dataset artifact logging with DVC integration
    - Pipeline parameter tracking for reproducibility
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MLflowTracker:
    """
    MLflow experiment tracker for the Odoo pipeline.

    Manages experiment lifecycle, logs metrics/params/artifacts,
    and integrates with DVC for data versioning.
    """

    def __init__(
        self,
        tracking_uri: str = "mlruns",
        experiment_name: str = "odoo-pipeline",
        auto_log_metrics: bool = True,
        auto_log_artifacts: bool = True,
    ):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.auto_log_metrics = auto_log_metrics
        self.auto_log_artifacts = auto_log_artifacts
        self._client = None
        self._run = None
        self._run_id = None
        self._enabled = False

        self._initialize()

    def _initialize(self):
        """Initialize MLflow client."""
        try:
            import mlflow
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            self._client = mlflow
            self._enabled = True
            logger.info(
                f"MLflow initialized: uri={self.tracking_uri}, "
                f"experiment={self.experiment_name}"
            )
        except ImportError:
            logger.warning(
                "MLflow not installed. Metrics will be logged to console only. "
                "Install: pip install mlflow"
            )
            self._enabled = False
        except Exception as e:
            logger.warning(f"MLflow initialization failed: {e}. Using console logging.")
            self._enabled = False

    @contextmanager
    def start_run(
        self,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ):
        """
        Context manager for an MLflow run.

        Usage:
            with tracker.start_run(run_name="v18_extraction") as run:
                tracker.log_params({"branch": "18.0"})
                tracker.log_metric("entries_saved", 1000)
        """
        if not self._enabled:
            yield None
            return

        try:
            run_name = run_name or f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self._run = self._client.start_run(run_name=run_name, tags=tags or {})
            self._run_id = self._run.info.run_id
            logger.info(f"MLflow run started: {run_name} (id={self._run_id[:8]})")
            yield self._run
        except Exception as e:
            logger.warning(f"MLflow run error: {e}")
            yield None
        finally:
            if self._run:
                try:
                    self._client.end_run()
                except Exception:
                    pass
            self._run = None
            self._run_id = None

    def log_params(self, params: Dict[str, Any]):
        """Log pipeline parameters."""
        if not self._enabled:
            logger.info(f"[Params] {params}")
            return

        try:
            # MLflow params must be strings and ≤500 chars
            clean_params = {}
            for k, v in params.items():
                str_v = str(v)[:500]
                clean_params[k] = str_v
            self._client.log_params(clean_params)
        except Exception as e:
            logger.debug(f"MLflow log_params error: {e}")

    def log_metric(self, key: str, value: float, step: Optional[int] = None):
        """Log a single metric."""
        if not self._enabled:
            logger.info(f"[Metric] {key}={value}" + (f" step={step}" if step else ""))
            return

        try:
            self._client.log_metric(key, value, step=step)
        except Exception as e:
            logger.debug(f"MLflow log_metric error: {e}")

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log multiple metrics at once."""
        if not self._enabled:
            logger.info(f"[Metrics] {metrics}" + (f" step={step}" if step else ""))
            return

        try:
            self._client.log_metrics(metrics, step=step)
        except Exception as e:
            logger.debug(f"MLflow log_metrics error: {e}")

    def log_stage_report(self, stage_name: str, report: Dict[str, Any]):
        """Log a pipeline stage report as metrics with stage prefix."""
        metrics = {}
        for k, v in report.items():
            if isinstance(v, (int, float)):
                metrics[f"{stage_name}.{k}"] = float(v)
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    if isinstance(sv, (int, float)):
                        metrics[f"{stage_name}.{sk}"] = float(sv)

        if metrics:
            self.log_metrics(metrics)

        # Also log full report as JSON artifact
        if self._enabled and self.auto_log_artifacts:
            try:
                import tempfile
                report_path = os.path.join(tempfile.gettempdir(), f"{stage_name}_report.json")
                with open(report_path, "w") as f:
                    json.dump(report, f, indent=2, default=str)
                self._client.log_artifact(report_path)
            except Exception as e:
                logger.debug(f"Failed to log stage report artifact: {e}")

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        """Log a file as an artifact."""
        if not self._enabled or not self.auto_log_artifacts:
            logger.info(f"[Artifact] {local_path}")
            return

        try:
            self._client.log_artifact(local_path, artifact_path)
        except Exception as e:
            logger.debug(f"MLflow log_artifact error: {e}")

    def log_dataset_stats(
        self,
        version: str,
        stats: Dict[str, Any],
    ):
        """Log comprehensive dataset statistics for a version."""
        prefix = f"v{version.replace('.', '_')}"

        # Core metrics
        core_metrics = {
            f"{prefix}.saved": stats.get("saved", 0),
            f"{prefix}.processed": stats.get("processed", 0),
            f"{prefix}.errors": stats.get("errors", 0),
        }

        # Calculate derived metrics
        processed = stats.get("processed", 1)
        saved = stats.get("saved", 0)
        if processed > 0:
            core_metrics[f"{prefix}.acceptance_rate"] = saved / processed * 100

        # Quality metrics
        if "avg_quality_score" in stats:
            core_metrics[f"{prefix}.avg_quality"] = stats["avg_quality_score"]
            core_metrics[f"{prefix}.min_quality"] = stats.get("min_quality_score", 0)
            core_metrics[f"{prefix}.max_quality"] = stats.get("max_quality_score", 0)

        # Skip metrics
        for key in ["skipped_duplicate", "skipped_minhash_duplicate",
                     "skipped_cross_version_dup", "skipped_low_quality",
                     "skipped_semantic_dup"]:
            if key in stats:
                core_metrics[f"{prefix}.{key}"] = stats[key]

        self.log_metrics(core_metrics)

    def log_final_summary(self, global_stats: Dict[str, Any]):
        """Log final pipeline summary."""
        self.log_metric("total_duration_seconds", global_stats.get("duration", 0))

        # Per-version totals
        total_entries = 0
        for version, stats in global_stats.get("versions", {}).items():
            total_entries += stats.get("saved", 0)
            self.log_dataset_stats(version, stats)

        self.log_metric("total_entries", total_entries)

        # Phase reports
        for phase_key in ["quality_validation", "pii_eradication",
                          "difficulty_distribution", "model_quality_filter",
                          "semantic_dedup", "diversity", "execution_validation",
                          "synthetic_balance", "consistency"]:
            if phase_key in global_stats:
                self.log_stage_report(phase_key, global_stats[phase_key])
