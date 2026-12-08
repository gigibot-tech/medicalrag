from __future__ import annotations

from medical_rag.domain.ports import PipelineBackend, PipelinePorts, VectorStore
from medical_rag.infrastructure.backends.hybrid import HybridBoostRetriever
from medical_rag.infrastructure.backends.llamaindex import (
    LlamaIndexChunker,
    LlamaIndexParser,
    LlamaIndexRetriever,
)
from medical_rag.infrastructure.backends.openrag_blocks import (
    CharacterChunker,
    DoclingParser,
    HybridRetriever,
)


def build_pipeline_ports(
    backend: PipelineBackend | str,
    store: VectorStore,
    *,
    chunk_size: int = 1024,
    chunk_overlap: int = 128,
) -> PipelinePorts:
    name = PipelineBackend(backend)
    if name is PipelineBackend.LLAMAINDEX:
        return PipelinePorts(
            backend=name,
            parser=LlamaIndexParser(),
            chunker=LlamaIndexChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            retriever=LlamaIndexRetriever(store),
        )
    if name is PipelineBackend.OPENRAG_BLOCKS:
        return PipelinePorts(
            backend=name,
            parser=DoclingParser(),
            chunker=CharacterChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            retriever=HybridRetriever(store),
        )
    if name is PipelineBackend.HYBRID:
        return PipelinePorts(
            backend=name,
            parser=DoclingParser(),
            chunker=LlamaIndexChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            retriever=HybridBoostRetriever(store, lexical_boost=True),
        )
    raise ValueError(f"Unknown pipeline backend: {backend}")
