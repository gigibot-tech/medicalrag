from medical_rag.domain.documents import MedicalDocument, RawRecord, RetrievedNode
from medical_rag.domain.pipeline import PipelineBackend
from medical_rag.infrastructure.backends.llamaindex import LlamaIndexChunker, LlamaIndexParser
from medical_rag.infrastructure.backends.openrag_blocks import (
    CharacterChunker,
    DoclingParser,
    HybridRetriever,
)
from medical_rag.infrastructure.backends.registry import build_pipeline_ports


class FakeStore:
    def __init__(self, chunks=None) -> None:
        from medical_rag.domain.documents import Chunk

        self.chunks = chunks or [
            Chunk(
                id="medquad:1",
                text="Question: What is diabetes?\n\nAnswer: A metabolic disorder.",
                metadata={"source_id": "medquad"},
            ),
            Chunk(
                id="medquad:2",
                text="Question: What is asthma?\n\nAnswer: A lung condition.",
                metadata={"source_id": "medquad"},
            ),
        ]

    def count(self) -> int:
        return len(self.chunks)

    def upsert(self, chunks):
        self.chunks.extend(chunks)
        return len(chunks)

    def delete_by_source(self, source_id: str) -> None:
        self.chunks = [c for c in self.chunks if c.metadata.get("source_id") != source_id]

    def query(self, text: str, top_k: int) -> list[RetrievedNode]:
        return [
            RetrievedNode(id=c.id, text=c.text, score=1.0 - i * 0.1, metadata=c.metadata)
            for i, c in enumerate(self.chunks[:top_k])
        ]

    def list_chunks(self):
        return list(self.chunks)


def test_registry_builds_all_backends():
    store = FakeStore()
    for backend in PipelineBackend:
        ports = build_pipeline_ports(backend, store, chunk_size=256, chunk_overlap=32)
        assert ports.backend is backend
        assert ports.parser is not None
        assert ports.chunker is not None
        assert ports.retriever is not None


def test_llamaindex_parser_and_chunker():
    records = [
        RawRecord(
            source_id="medquad",
            payload={"id": "0", "question": "What is X?", "answer": "Y " * 200, "source": "NIH"},
        )
    ]
    docs = LlamaIndexParser().parse(records)
    assert len(docs) == 1
    assert "What is X?" in docs[0].text
    chunks = LlamaIndexChunker(chunk_size=64, chunk_overlap=8).chunk(docs)
    assert len(chunks) >= 1


def test_docling_parser_medquad_passthrough():
    records = [
        RawRecord(
            source_id="medquad",
            payload={"id": "1", "question": "Q?", "answer": "A.", "source": "NIH"},
        )
    ]
    docs = DoclingParser().parse(records)
    assert len(docs) == 1
    assert docs[0].id == "medquad:1"


def test_character_chunker():
    docs = [MedicalDocument(id="d1", text="word " * 300, metadata={})]
    chunks = CharacterChunker(chunk_size=40, chunk_overlap=5).chunk(docs)
    assert len(chunks) > 1


def test_hybrid_retriever_rrf():
    store = FakeStore()
    retriever = HybridRetriever(store, dense_pool=5)
    nodes = retriever.retrieve("diabetes metabolic", top_k=2)
    assert len(nodes) >= 1
    assert nodes[0].id.startswith("medquad:")
