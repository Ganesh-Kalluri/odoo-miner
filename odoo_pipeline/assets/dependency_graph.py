"""
Dependency Graph Asset (Phase 2)
==================================
Builds per-module file dependency DAG for cross-file context enrichment.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class DependencyGraph:
    """
    Builds and queries a file-level dependency DAG for an Odoo repository.

    Edge types:
        - import: Python import statements
        - inherit: _inherit / _name model relationships
        - view: XML inherit_id view inheritance
        - manifest: __manifest__.py depends
    """

    def __init__(self, repo_path: str):
        self.repo_path = repo_path
        self._adj: Dict[str, Set[str]] = defaultdict(set)  # file → set of files it depends on
        self._reverse: Dict[str, Set[str]] = defaultdict(set)  # file → set of files depending on it
        self._module_files: Dict[str, List[str]] = defaultdict(list)  # module → files
        self._model_files: Dict[str, str] = {}  # model name → file path
        self._built = False

    def build(self):
        """Walk the repository and build the dependency graph."""
        if self._built:
            return

        logger.info(f"Building dependency graph for {self.repo_path}...")
        file_count = 0

        for root, dirs, files in os.walk(self.repo_path):
            # Skip hidden dirs and common vendor dirs
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('node_modules', '__pycache__', '.git')]

            for fname in files:
                fpath = os.path.join(root, fname)
                rel_path = os.path.relpath(fpath, self.repo_path).replace('\\', '/')

                # Index by module
                parts = rel_path.split('/')
                if 'addons' in parts:
                    idx = parts.index('addons')
                    if idx + 1 < len(parts):
                        module = parts[idx + 1]
                        self._module_files[module].append(rel_path)

                # Parse Python files for imports and model definitions
                if fname.endswith('.py'):
                    self._parse_python(fpath, rel_path)
                    file_count += 1
                elif fname.endswith('.xml'):
                    self._parse_xml(fpath, rel_path)
                    file_count += 1

        self._built = True
        logger.info(f"Dependency graph built: {file_count} files, "
                     f"{sum(len(v) for v in self._adj.values())} edges, "
                     f"{len(self._module_files)} modules")

    def _parse_python(self, fpath: str, rel_path: str):
        """Parse Python file for import and model relationships."""
        try:
            with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                source = f.read()
            if len(source) > 200_000:
                return

            tree = ast.parse(source)
            for node in ast.walk(tree):
                # Import edges
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith('odoo') or '.' in node.module:
                        self._add_edge(rel_path, node.module)

                # Model definitions
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in ('_name', '_inherit'):
                            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                                model = node.value.value
                                self._model_files[model] = rel_path
                                if target.id == '_inherit':
                                    # Create edge: this file depends on the inherited model's file
                                    if model in self._model_files:
                                        dep_file = self._model_files[model]
                                        self._adj[rel_path].add(dep_file)
                                        self._reverse[dep_file].add(rel_path)

        except (SyntaxError, UnicodeDecodeError):
            pass
        except Exception as e:
            logger.debug(f"Parse error {rel_path}: {e}")

    def _parse_xml(self, fpath: str, rel_path: str):
        """Parse XML file for view inheritance relationships."""
        try:
            with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()
            if len(content) > 200_000:
                return

            # Find inherit_id references
            for match in re.finditer(r'inherit_id\s*ref=["\']([^"\']+)["\']', content):
                parent_view = match.group(1)
                # Resolve to module
                if '.' in parent_view:
                    dep_module = parent_view.split('.')[0]
                    self._add_edge(rel_path, dep_module)

        except Exception as e:
            logger.debug(f"XML parse error {rel_path}: {e}")

    def _add_edge(self, from_file: str, to_ref: str):
        """Add a dependency edge."""
        self._adj[from_file].add(to_ref)

    def get_dependencies(self, file_path: str) -> Set[str]:
        """Get all files that this file depends on (direct)."""
        return self._adj.get(file_path, set())

    def get_dependents(self, file_path: str) -> Set[str]:
        """Get all files that depend on this file (direct)."""
        return self._reverse.get(file_path, set())

    def get_connected_files(self, file_paths: List[str], max_depth: int = 2) -> Set[str]:
        """
        Get all transitively connected files from a set of starting files.
        Used to bundle related modifications.
        """
        visited = set()
        frontier = set(file_paths)

        for _ in range(max_depth):
            next_frontier = set()
            for f in frontier:
                if f in visited:
                    continue
                visited.add(f)
                next_frontier.update(self._adj.get(f, set()))
                next_frontier.update(self._reverse.get(f, set()))
            frontier = next_frontier - visited

        return visited

    def enrich_entry(self, entry: Dict, modified_files: List[str]) -> Dict:
        """Enrich a pipeline entry with cross-module dependency context."""
        self.build()

        deps = set()
        dependents = set()
        for f in modified_files:
            rel = f.replace('\\', '/')
            deps.update(self.get_dependencies(rel))
            dependents.update(self.get_dependents(rel))

        if deps or dependents:
            entry.setdefault("metadata", {})
            entry["metadata"]["module_deps"] = list(deps)[:10]
            entry["metadata"]["affected_by"] = list(dependents)[:10]

        return entry

    def get_stats(self) -> Dict:
        return {
            "files_indexed": len(self._adj),
            "edges": sum(len(v) for v in self._adj.values()),
            "modules": len(self._module_files),
            "models_mapped": len(self._model_files),
        }
