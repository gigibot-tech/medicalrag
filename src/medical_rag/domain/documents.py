from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class QueryStepName(str, Enum):
    """Named stages of the ask / QueryPipeline path."""

    ENSURE = "ensure"
    REWRITE = "rewrite"
    RETRIEVE = "retrieve"
    ANSWERABILITY = "answerability"
    GENERATE = "generate"
    CITE = "cite"


@dataclass(frozen=True)
class QueryStepTrace:
    """One timed step in QueryPipeline.run (for debugging retrieve/gate misses)."""

    name: QueryStepName
    detail: str = ""
    duration_ms: float = 0.0
    ok: bool = True


@dataclass(frozen=True)
class IngestRequested:
    source_ids: list[str]
    limit: int | None = None
    rebuild: bool = False
    reason: str = "manual"
    file_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class IngestCompleted:
    source_ids: list[str]
    documents_indexed: int = 0
    chunks_indexed: int = 0
    skipped: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestFailed:
    source_ids: list[str]
    error: str
    reason: str = ""


@dataclass(frozen=True)
class RawRecord:
    """Unnormalized row from a source adapter."""

    source_id: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class MedicalDocument:
    """Normalized document ready for chunking."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """Text chunk with embedding-ready metadata."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedNode:
    """Search result returned to the query path."""

    id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Citation:
    """Structured citation from retrieved metadata (incl. PDF provenance)."""

    source: str
    question_type: str = ""
    focus: str = ""
    doc_id: str = ""
    path: str = ""
    title: str = ""
    page: int | None = None
    section: str = ""
    excerpt: str = ""
    bbox_json: str = ""
    char_start: int | None = None
    char_end: int | None = None
    mime: str = ""


@dataclass
class AskResult:
    """Final answer with provenance + QueryPipeline step trace."""

    question: str
    answer: str
    answerable: bool
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[RetrievedNode] = field(default_factory=list)
    rewritten_query: str = ""
    trace: list[QueryStepTrace] = field(default_factory=list)
