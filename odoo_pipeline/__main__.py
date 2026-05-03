"""
Legacy CLI Entry Point
=======================
Provides backward-compatible CLI for running the pipeline.

Usage:
    python -m odoo_pipeline --repo /path/to/odoo --branches 18.0 19.0
    python -m odoo_pipeline --config config/production.yaml
    python -m odoo_pipeline --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("odoo_pipeline.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger("odoo_pipeline")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Odoo Data-Centric AI Pipeline v2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m odoo_pipeline --repo ./odoo --branches 18.0 19.0
  python -m odoo_pipeline --config config/production.yaml --output ./datasets
  python -m odoo_pipeline --dry-run
  dagster dev -f odoo_pipeline/definitions.py  (Dagster mode)
        """
    )

    parser.add_argument("--repo", type=str, help="Path to Odoo git repository")
    parser.add_argument("--branches", nargs="+", default=None,
                        help="Odoo version branches to mine (e.g., 18.0 19.0)")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML configuration file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for datasets")
    parser.add_argument("--max-entries", type=int, default=None,
                        help="Maximum entries to extract (for testing)")
    parser.add_argument("--formats", nargs="+", default=None,
                        help="Export formats: openai_chat, alpaca, llama_instruct, mistral_instruct")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print config and exit without processing")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable debug logging")
    parser.add_argument("--dagster", action="store_true",
                        help="Launch Dagster dev server")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.dagster:
        import subprocess
        logger.info("Launching Dagster dev server...")
        subprocess.run([
            sys.executable, "-m", "dagster", "dev",
            "-f", "odoo_pipeline/definitions.py"
        ])
        return

    from odoo_pipeline.definitions import load_config, run_pipeline

    config = load_config(args.config)

    if args.dry_run:
        import yaml
        logger.info("[DRY RUN] Configuration:")
        logger.info(yaml.dump(config, default_flow_style=False))
        logger.info(f"Repo: {args.repo or config.get('repository', {}).get('path', 'N/A')}")
        logger.info(f"Branches: {args.branches or config.get('repository', {}).get('branches', [])}")
        logger.info(f"Output: {args.output or config.get('output', {}).get('directory', './output')}")
        return

    # Override config from CLI
    if args.repo:
        config.setdefault("repository", {})["path"] = args.repo

    result = run_pipeline(
        config_path=args.config,
        branches=args.branches,
        output_dir=args.output,
        max_entries=args.max_entries,
    )

    logger.info(f"Pipeline complete: {result['entries']} entries exported")


if __name__ == "__main__":
    main()
