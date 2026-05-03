"""
Pipeline Entry Schemas
======================
Pydantic v2 models enforcing structural contracts for all pipeline data.

Replaces:
    - validate_entry() from the original script
    - DatasetQualityValidator.validate_entry()
    - Manual field presence checks scattered throughout mine_enterprise_dataset()
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ============================================================================
# Enumerations
# ============================================================================

class CommitType(str, Enum):
    FIX = "FIX"
    IMP = "IMP"
    ADD = "ADD"
    REF = "REF"
    OTHER = "OTHER"


class DifficultyLevel(str, Enum):
    NOVICE = "novice"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class FileCategory(str, Enum):
    PYTHON = "python"
    XML = "xml"
    JAVASCRIPT = "javascript"
    STYLE = "style"
    DATABASE = "database"
    DATA = "data"
    CONFIG = "config"
    DOCS = "docs"
    SCRIPT = "script"
    ASSET = "asset"
    BUILD = "build"
    OTHER = "other"


class TaskCategory(str, Enum):
    """Categories for BIDS-inspired class balancing (Phase 7)."""
    DECLARATIVE_CONFIG = "declarative_config"
    BUSINESS_LOGIC = "business_logic"
    SECURITY_ACCESS = "security_access"
    FRONTEND_OWL = "frontend_owl"
    DATABASE_MIGRATION = "database_migration"
    ALGORITHMIC_LOGIC = "algorithmic_logic"
    UNKNOWN = "unknown"


# ============================================================================
# Sub-Models
# ============================================================================

class CodeContext(BaseModel):
    """Before/after code snippets around the change."""
    before_snippet: Optional[str] = None
    after_snippet: Optional[str] = None


class CrossModuleInfo(BaseModel):
    """Cross-module relationship data from dependency graph (Phase 2)."""
    modified_modules: List[str] = Field(default_factory=list)
    shared_deps: List[str] = Field(default_factory=list)
    upstream_relations: List[tuple] = Field(default_factory=list)
    downstream_relations: List[tuple] = Field(default_factory=list)


class EntryMetadata(BaseModel):
    """Rich metadata attached to every pipeline entry."""
    # Core identifiers
    commit: str = Field(..., min_length=7, description="Git commit hash")
    author: str = Field(default="Unknown")
    version: str = Field(..., pattern=r"^\d+\.\d+$", description="Odoo version e.g. '18.0'")
    date: str = Field(..., description="YYYY-MM format")
    type: CommitType = Field(default=CommitType.OTHER)

    # File info
    file: str = Field(..., min_length=1)
    file_type: FileCategory = Field(default=FileCategory.OTHER)
    module: str = Field(default="unknown")

    # Change metrics
    lines_added: int = Field(default=0, ge=0)
    lines_deleted: int = Field(default=0, ge=0)
    complexity_score: int = Field(default=0, ge=0)
    cognitive_complexity: int = Field(default=0, ge=0)

    # Semantic analysis
    semantic_changes: List[str] = Field(default_factory=list)
    security_impact: bool = Field(default=False)
    patterns_detected: List[str] = Field(default_factory=list)
    models: List[str] = Field(default_factory=list)
    methods_count: int = Field(default=0, ge=0)
    fields_count: int = Field(default=0, ge=0)

    # Quality scores
    quality_score: float = Field(default=0.0, ge=0.0)
    elite_quality_score: float = Field(default=0.0, ge=0.0)
    model_quality_score: float = Field(default=0.0, ge=0.0)
    heuristic_difficulty: float = Field(default=0.5, ge=0.0, le=1.0)

    # Classification
    curriculum_level: DifficultyLevel = Field(default=DifficultyLevel.INTERMEDIATE)
    task_category: TaskCategory = Field(default=TaskCategory.UNKNOWN)

    # Cross-module (Phase 2)
    cross_module: Optional[CrossModuleInfo] = None
    module_deps: List[str] = Field(default_factory=list)
    affected_by: List[str] = Field(default_factory=list)

    # References
    issue_refs: List[str] = Field(default_factory=list)
    commit_body: str = Field(default="")
    related_files: List[str] = Field(default_factory=list)

    # Flags
    function_extracted: bool = Field(default=False)
    is_negative_sample: bool = Field(default=False)
    bug_type: Optional[str] = None

    # Version boost
    version_boost: float = Field(default=1.0, ge=0.0)

    # Decontamination (Phase 6)
    is_contaminated: bool = Field(default=False)
    contamination_source: Optional[str] = None
    contamination_overlap: float = Field(default=0.0, ge=0.0, le=1.0)

    # Structural signature for semantic dedup
    structural_signature: Optional[str] = None

    # Flexible extra fields
    model_config = {"extra": "allow"}


class TrainingInfo(BaseModel):
    """Training-specific metadata for downstream consumption."""
    difficulty: DifficultyLevel = Field(default=DifficultyLevel.INTERMEDIATE)
    tags: List[str] = Field(default_factory=list)
    conversation: List[Dict[str, str]] = Field(default_factory=list)
    purpose: Optional[str] = None


class FunctionRewritePair(BaseModel):
    """A before→after function pair for Copilot-style training."""
    function_name: str
    before: str
    after: str


class FinetuningFormat(BaseModel):
    """Structured format for function-level fine-tuning."""
    type: str = "function_rewrite"
    pairs: List[FunctionRewritePair] = Field(default_factory=list)
    changed_functions: List[str] = Field(default_factory=list)


class DecontaminationResult(BaseModel):
    """Result of benchmark decontamination scan (Phase 6)."""
    is_clean: bool = True
    matched_benchmark: Optional[str] = None
    overlap_ratio: float = 0.0
    matched_ngrams: int = 0
    total_ngrams: int = 0


# ============================================================================
# Primary Pipeline Entry
# ============================================================================

class PipelineEntry(BaseModel):
    """
    The canonical data structure flowing through all pipeline stages.

    Every entry must have instruction, input, and output. Metadata and
    training info are built up progressively through pipeline stages.
    """
    # Core fields
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    instruction: str = Field(..., min_length=10, max_length=2000)
    input: str = Field(default="")
    output: str = Field(..., min_length=10, max_length=100000)

    # Structured metadata
    metadata: EntryMetadata
    training: TrainingInfo = Field(default_factory=TrainingInfo)

    # Optional enrichments
    code_context: Optional[CodeContext] = None
    finetuning_format: Optional[FinetuningFormat] = None
    elite_conversation: Optional[Dict[str, Any]] = None
    debug_conversation: Optional[List[Dict[str, str]]] = None
    error_context: Optional[Dict[str, Any]] = None
    test_hints: Optional[Dict[str, Any]] = None
    execution_context: Optional[Dict[str, Any]] = None

    # Decontamination result (Phase 6)
    decontamination: Optional[DecontaminationResult] = None

    # Export weight
    weight: float = Field(default=1.0, ge=0.0)
    diff_bucket: str = Field(default="medium")

    # Flexible extra fields
    model_config = {"extra": "allow"}

    @field_validator("instruction")
    @classmethod
    def instruction_must_be_natural_language(cls, v: str) -> str:
        """Instruction must contain meaningful natural language."""
        words = v.split()
        if len(words) < 3:
            raise ValueError(
                f"Instruction too short: {len(words)} words (minimum 3)"
            )
        alpha_count = sum(1 for c in v if c.isalpha())
        if len(v) > 0 and (alpha_count / len(v)) < 0.3:
            raise ValueError(
                f"Instruction alpha ratio too low: {alpha_count/len(v):.2f} (minimum 0.3)"
            )
        return v

    @model_validator(mode="after")
    def output_not_trivially_shorter_than_instruction(self) -> "PipelineEntry":
        """Output should generally be comparable to or longer than instruction."""
        if self.output and self.instruction:
            ratio = len(self.output) / max(len(self.instruction), 1)
            if ratio > 500:
                # Allow but flag extreme ratios
                pass
        return self


# ============================================================================
# Export Format Models
# ============================================================================

class OpenAIChatMessage(BaseModel):
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None


class OpenAIChatEntry(BaseModel):
    """OpenAI fine-tuning chat format."""
    messages: List[OpenAIChatMessage]
    metadata: Optional[Dict[str, Any]] = None


class AlpacaEntry(BaseModel):
    """Stanford Alpaca format."""
    instruction: str
    input: str
    output: str


class LlamaInstructEntry(BaseModel):
    """LLaMA instruct format."""
    text: str


class ExportBatch(BaseModel):
    """A batch of entries in a specific export format."""
    format_name: str
    entries: List[Dict[str, Any]]
    total_count: int
    quality_stats: Dict[str, float] = Field(default_factory=dict)


# ============================================================================
# Commit Data (from git parser)
# ============================================================================

class FileModification(BaseModel):
    """A single file modification within a commit."""
    old_path: Optional[str] = None
    new_path: Optional[str] = None
    diff: str = ""
    source_code_before: Optional[str] = None
    source_code_after: Optional[str] = None
    added_lines: int = 0
    deleted_lines: int = 0
    is_rename: bool = False
    is_binary: bool = False


class CommitData(BaseModel):
    """Structured representation of a git commit (from pygit2 parser)."""
    hash: str
    message: str
    author_name: str = "Unknown"
    author_email: str = ""
    committer_date: datetime
    is_merge: bool = False
    total_lines: int = 0
    modified_files: List[FileModification] = Field(default_factory=list)
    branch: str = ""
