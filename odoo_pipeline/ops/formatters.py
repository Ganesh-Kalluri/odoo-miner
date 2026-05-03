"""
Export Formatters (Migrated Ops)
================================
Multi-format export for OpenAI, LLaMA, Mistral, and Alpaca.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "You are an expert Odoo developer. Apply the requested code changes."


def format_openai_chat(entry: Dict) -> Dict:
    """Format entry for OpenAI fine-tuning (chat format)."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{entry['instruction']}\n\n{entry.get('input', '')}"},
            {"role": "assistant", "content": entry["output"]},
        ]
    }


def format_alpaca(entry: Dict) -> Dict:
    """Format entry for Alpaca-style fine-tuning."""
    return {
        "instruction": entry["instruction"],
        "input": entry.get("input", ""),
        "output": entry["output"],
    }


def format_llama_instruct(entry: Dict) -> Dict:
    """Format for LLaMA instruct tuning."""
    text = (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"{entry['instruction']}\n\n{entry.get('input', '')} [/INST] "
        f"{entry['output']} </s>"
    )
    return {"text": text}


def format_mistral_instruct(entry: Dict) -> Dict:
    """Format for Mistral instruct tuning."""
    text = (
        f"<s>[INST] {entry['instruction']}\n\n{entry.get('input', '')} [/INST]"
        f"{entry['output']}</s>"
    )
    return {"text": text}


def format_sharegpt(entry: Dict) -> Dict:
    """Format for ShareGPT-style datasets."""
    return {
        "conversations": [
            {"from": "human", "value": f"{entry['instruction']}\n\n{entry.get('input', '')}"},
            {"from": "gpt", "value": entry["output"]},
        ]
    }


FORMAT_REGISTRY = {
    "openai_chat": format_openai_chat,
    "alpaca": format_alpaca,
    "llama_instruct": format_llama_instruct,
    "mistral_instruct": format_mistral_instruct,
    "sharegpt": format_sharegpt,
}


def export_entries(entries: List[Dict], output_dir: str, base_name: str,
                   formats: List[str] = None) -> Dict[str, str]:
    """
    Export entries to multiple formats.

    Returns dict of format_name → output_file_path.
    """
    formats = formats or ["openai_chat", "alpaca"]
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for fmt_name in formats:
        formatter = FORMAT_REGISTRY.get(fmt_name)
        if not formatter:
            logger.warning(f"Unknown format: {fmt_name}")
            continue

        output_path = os.path.join(output_dir, f"{base_name}_{fmt_name}.jsonl")
        count = 0

        with open(output_path, 'w', encoding='utf-8') as f:
            for entry in entries:
                try:
                    formatted = formatter(entry)
                    f.write(json.dumps(formatted, ensure_ascii=False) + "\n")
                    count += 1
                except Exception as e:
                    logger.debug(f"Format error ({fmt_name}): {e}")

        results[fmt_name] = output_path
        logger.info(f"Exported {count} entries to {output_path} ({fmt_name})")

    return results
