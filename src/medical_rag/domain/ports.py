from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from medical_rag.domain.documents import (
    Chunk,
    IngestRequested,
    MedicalDocument,
    RawRecord,
    RetrievedNode,
)


class PipelineBackend(str, Enum):
    LLAMAINDEX = "llamaindex"
    OPENRAG_BLOCKS = "openrag_blocks"
    HYBRID = "hybrid"


class Source(Protocol):
    source_id: str

    def fingerprint(self, limit: int | None = None) -> str: ...

    def fetch(
        self,
        limit: int | None = None,
        file_paths: tuple[str, ...] = (),
    ) -> list[RawRecord]: ...


class Parser(Protocol):
    def parse(self, records: list[RawRecord]) -> list[MedicalDocument]: ...


class Chunker(Protocol):
    def chunk(self, documents: list[MedicalDocument]) -> list[Chunk]: ...


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int) -> list[RetrievedNode]: ...


class VectorStore(Protocol):
    def count(self) -> int: ...

    def upsert(self, chunks: list[Chunk]) -> int: ...

    def delete_by_source(self, source_id: str) -> None: ...

    def query(self, text: str, top_k: int) -> list[RetrievedNode]: ...


class LLM(Protocol):
    def complete(self, system: str, user: str, *, max_tokens: int | None = None) -> str: ...


class Trigger(Protocol):
    def check(self) -> IngestRequested | None: ...


class ManifestStore(Protocol):
    def load(self) -> dict[str, Any]: ...

    def save(self, data: dict[str, Any]) -> None: ...

    def fingerprint_matches(
        self,
        source_id: str,
        fingerprint: str,
        rebuild: bool,
    ) -> bool: ...


@dataclass(frozen=True)
class PipelinePorts:
    """Swappable parse / chunk / retrieve blocks for one backend."""

    backend: PipelineBackend
    parser: Parser
    chunker: Chunker
    retriever: Retriever
