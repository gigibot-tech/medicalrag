"""Königsdisziplin: Docling parse + LlamaIndex chunk/retrieve (+ optional lexical)."""

from __future__ import annotations

from medical_rag.domain.documents import RetrievedNode
from medical_rag.domain.ports import VectorStore
from medical_rag.infrastructure.backends.llamaindex import (
    LlamaIndexChunker,
    LlamaIndexRetriever,
)
from medical_rag.infrastructure.backends.openrag_blocks import DoclingParser, HybridRetriever


class HybridBoostRetriever:
    """Dense LlamaIndex path with optional BM25 lexical merge (Königsdisziplin)."""

    def __init__(self, store: VectorStore, *, lexical_boost: bool = True) -> None:
        self._dense = LlamaIndexRetriever(store)
        self._lexical_boost = lexical_boost
        self._hybrid = HybridRetriever(store) if lexical_boost else None

    def retrieve(self, query: str, top_k: int) -> list[RetrievedNode]:
        if self._hybrid is not None:
            try:
                return self._hybrid.retrieve(query, top_k)
            except ImportError:
                pass
        return self._dense.retrieve(query, top_k)


__all__ = ["DoclingParser", "HybridBoostRetriever", "LlamaIndexChunker"]
