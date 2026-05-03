"""
Extraction Asset (Phase 1)
===========================
Git extraction stage: parses commits, builds entries, applies initial filters.
Replaces the inner loop of mine_enterprise_dataset().
"""

from __future__ import annotations

import ast
import hashlib
import logging
import os
import re
from collections import Counter
from typing import Any, Dict, Generator, List, Optional, Set, Tuple

from odoo_pipeline.resources.git_parser import ParsedCommit, FileMod, create_git_parser
from odoo_pipeline.schemas.entry_schema import CommitType, FileCategory

logger = logging.getLogger(__name__)

# ── Compile-once patterns ──
PATTERN_DIFF_LINE = re.compile(r'@@ -(\d+),?(\d+)?\s+\+(\d+),?(\d+)? @@')
TASK_ID_PATTERN = re.compile(r'(?:opw|task|OPW|TASK)[-#]?\s*(\d{5,})', re.IGNORECASE)
PATTERN_ISSUE = re.compile(r'#(\d{3,})|issue[\s#]*(\d{3,})|bug[\s#]*(\d{3,})', re.IGNORECASE)

BLACKLIST_KEYWORDS = [
    'typo', 'indentation', 'whitespace', 'lint', 'formatting', 'copyright',
    'license', 'version bump', 'update readme', 'translation', 'revert',
    'merge branch', 'merge pull', 'fix typo', 'fix whitespace', 'remove trailing',
]

SKIP_EXTENSIONS = {'.po', '.pot', '.mo'}
BINARY_EXTENSIONS = {
    '.png', '.jpg', '.jpeg', '.gif', '.webp', '.ico', '.bmp',
    '.eot', '.woff', '.woff2', '.ttf', '.otf', '.pdf', '.exe',
    '.pyc', '.pyo', '.so', '.dll', '.zip', '.tar', '.gz',
}

IGNORE_PATHS = [
    '/lib/', '/vendor/', '/tests/', '/test/', '/i18n/', '/migration/',
    '/migrations/', '/static/lib/', '/static/src/lib/',
    '__manifest__.py', '__init__.py', '__openerp__.py',
]

# ── Semantic change patterns ──
SEMANTIC_PATTERNS = {
    'field_added': re.compile(r'\+\s*\w+\s*=\s*fields\.'),
    'field_removed': re.compile(r'-\s*\w+\s*=\s*fields\.'),
    'method_added': re.compile(r'\+\s*def\s+\w+'),
    'method_removed': re.compile(r'-\s*def\s+\w+'),
    'compute_added': re.compile(r'\+\s*def\s+_compute_'),
    'constraint_added': re.compile(r'\+\s*@api\.constrains'),
    'onchange_added': re.compile(r'\+\s*@api\.onchange'),
    'view_extended': re.compile(r'\+.*inherit_id'),
}

SECURITY_PATTERNS = {
    'access_rule': re.compile(r'ir\.model\.access'),
    'record_rule': re.compile(r'ir\.rule'),
    'groups': re.compile(r'groups='),
    'sudo': re.compile(r'\.sudo\(\)'),
}


def get_commit_type(msg: str) -> CommitType:
    upper = msg.upper()
    if '[FIX]' in upper or 'FIX:' in upper:
        return CommitType.FIX
    elif '[IMP]' in upper or 'IMP:' in upper:
        return CommitType.IMP
    elif '[ADD]' in upper or 'ADD:' in upper:
        return CommitType.ADD
    elif '[REF]' in upper or 'REF:' in upper:
        return CommitType.REF
    return CommitType.OTHER


def clean_commit_message(msg: str) -> str:
    first_line = msg.split('\n')[0].strip()
    for tag in ['[FIX]', '[IMP]', '[ADD]', '[REF]', '[REM]', '[MERGE]', 'FIX:', 'IMP:', 'ADD:', 'REF:']:
        first_line = first_line.replace(tag, '').strip()
    return ' '.join(first_line.split())


def extract_module_name(path: str) -> str:
    parts = path.replace('\\', '/').split('/')
    if 'addons' in parts:
        idx = parts.index('addons')
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return parts[0] if parts else "unknown"


def detect_semantic_changes(diff: str) -> List[str]:
    return [name for name, pat in SEMANTIC_PATTERNS.items() if pat.search(diff)]


def detect_security_changes(diff: str) -> bool:
    return any(pat.search(diff) for pat in SECURITY_PATTERNS.values())


def calculate_complexity(diff: str) -> int:
    score = len(re.findall(r'\b(if|for|while|try|except|with)\b', diff))
    score += len(re.findall(r'\bdef\s+\w+', diff)) * 2
    score += len(re.findall(r'\bclass\s+\w+', diff)) * 3
    return min(score, 20)


def extract_issue_numbers(msg: str) -> List[str]:
    issues = []
    for match in PATTERN_ISSUE.findall(msg):
        for g in match:
            if g:
                issues.append(g)
    return issues[:3]


def should_skip(path: str) -> bool:
    ext = os.path.splitext(path)[1].lower()
    return ext in SKIP_EXTENSIONS or ext in BINARY_EXTENSIONS


def build_instruction(commit_type: CommitType, module: str, msg: str, version: str, file_ext: str) -> str:
    actions = {CommitType.FIX: 'Fix', CommitType.IMP: 'Improve', CommitType.ADD: 'Add',
               CommitType.REF: 'Refactor', CommitType.OTHER: 'Update'}
    action = actions.get(commit_type, 'Update')
    file_types = {'.py': 'Python model', '.xml': 'XML view', '.js': 'JavaScript component',
                  '.css': 'stylesheet', '.sql': 'SQL migration', '.csv': 'access rights'}
    ft = file_types.get(file_ext, 'code')
    return f"{action} the {ft} in {module} for Odoo {version.replace('.0', '')}: {msg}"[:500]


class ExtractionPipeline:
    """
    Extracts raw training entries from git commits.
    
    This is the first stage of the pipeline. It produces raw PipelineEntry
    dicts that flow through subsequent quality, dedup, privacy, and curation stages.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        repo_cfg = config.get("repository", {})
        extract_cfg = config.get("extraction", {})

        self.repo_path = repo_cfg.get("path", "local_odoo_repo")
        self.branches = repo_cfg.get("branches", ["18.0"])
        self.workers = repo_cfg.get("workers", 8)

        self.min_msg_len = extract_cfg.get("min_commit_message_length", 20)
        self.max_commit_lines = extract_cfg.get("max_commit_lines", 500)
        self.max_file_size = extract_cfg.get("max_file_size", 100000)
        self.text_extensions = set(extract_cfg.get("text_extensions", [".py", ".xml", ".js"]))
        self.version_quotas = extract_cfg.get("version_quotas", {})

        self._parser = create_git_parser(self.repo_path, self.max_file_size, self.workers)

    def extract_version(self, branch: str) -> Generator[Dict[str, Any], None, None]:
        """Extract entries for a single Odoo version. Yields raw entry dicts."""
        logger.info(f"Extracting from branch {branch}...")
        stats = Counter()
        seen_hashes: Set[str] = set()
        quota = self.version_quotas.get(branch, 50000)

        for commit in self._parser.iter_commits(branch=branch, file_extensions=self.text_extensions):
            stats["commits_processed"] += 1

            # ── Commit-level filters ──
            if commit.is_merge:
                stats["skip_merge"] += 1
                continue
            if any(kw in commit.message.lower() for kw in BLACKLIST_KEYWORDS):
                stats["skip_blacklist"] += 1
                continue
            if commit.total_lines > self.max_commit_lines:
                stats["skip_large"] += 1
                continue

            clean_msg = clean_commit_message(commit.message)
            if len(clean_msg) < self.min_msg_len:
                stats["skip_short_msg"] += 1
                continue

            commit_type = get_commit_type(commit.message)
            commit_date = commit.committer_date.strftime('%Y-%m') if commit.committer_date else ""
            author = commit.author_name.split()[0] if commit.author_name else "Unknown"
            issue_refs = extract_issue_numbers(commit.message)

            # ── File-level processing ──
            for mod in commit.modifications:
                if not mod.new_path or not mod.diff:
                    continue
                if should_skip(mod.new_path):
                    stats["skip_binary"] += 1
                    continue
                if any(bad in mod.new_path for bad in IGNORE_PATHS):
                    stats["skip_ignored_path"] += 1
                    continue

                file_ext = os.path.splitext(mod.new_path)[1].lower()
                if file_ext not in self.text_extensions:
                    continue

                module_name = extract_module_name(mod.new_path)
                semantic_changes = detect_semantic_changes(mod.diff)
                security_impact = detect_security_changes(mod.diff)
                complexity = calculate_complexity(mod.diff)

                instruction = build_instruction(commit_type, module_name, clean_msg, branch, file_ext)

                # Input: before code or context snippet
                input_code = mod.source_before or ""
                if len(input_code) > self.max_file_size:
                    input_code = input_code[:self.max_file_size] + "\n... (truncated)"

                # Output: after code
                output_code = mod.source_after or mod.diff or ""

                # Exact dedup
                entry_hash = hashlib.md5(f"{instruction}|||{output_code[:500]}".encode()).hexdigest()
                if entry_hash in seen_hashes:
                    stats["skip_exact_dup"] += 1
                    continue
                seen_hashes.add(entry_hash)

                entry = {
                    "instruction": instruction,
                    "input": input_code,
                    "output": output_code,
                    "metadata": {
                        "commit": commit.hash, "author": author, "version": branch,
                        "date": commit_date, "type": commit_type.value, "file": mod.new_path,
                        "file_type": file_ext.lstrip('.'), "module": module_name,
                        "lines_added": mod.added_lines, "lines_deleted": mod.deleted_lines,
                        "complexity_score": complexity, "semantic_changes": semantic_changes,
                        "security_impact": security_impact, "issue_refs": issue_refs,
                    },
                    "training": {"difficulty": "intermediate", "tags": [commit_type.value.lower(), file_ext.lstrip('.')]},
                    "code_context": {"before_snippet": (mod.source_before or "")[:2000],
                                     "after_snippet": (mod.source_after or "")[:2000]},
                }

                stats["yielded"] += 1
                yield entry

                if stats["yielded"] >= quota:
                    logger.info(f"Reached quota {quota} for {branch}")
                    break

            if stats["yielded"] >= quota:
                break

        logger.info(f"Extraction {branch}: {dict(stats)}")

    def extract_all(self) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        """Extract entries for all configured branches. Yields (branch, entry) tuples."""
        for branch in self.branches:
            for entry in self.extract_version(branch):
                yield branch, entry
