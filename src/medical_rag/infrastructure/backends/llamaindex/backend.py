from __future__ import annotations

from pathlib import Path

from medical_rag.application.ingest.stages import normalize_records
from medical_rag.domain.documents import Chunk, MedicalDocument, RawRecord, RetrievedNode
from medical_rag.domain.ports import VectorStore


class LlamaIndexParser:
    """MedQuAD row normalize + LlamaIndex Document shaping for file payloads."""

    def parse(self, records: list[RawRecord]) -> list[MedicalDocument]:
        # Prefer LlamaIndex Document for file-backed rows when available.
        try:
            from llama_index.core import Document
        except ImportError:  # pragma: no cover
            return normalize_records(records)

        docs: list[MedicalDocument] = []
        medquad_batch: list[RawRecord] = []
        for record in records:
            if record.source_id == "medquad":
                medquad_batch.append(record)
                continue
            if record.source_id == "incoming":
                payload = record.payload
                path = str(payload.get("path", ""))
                content = str(payload.get("content", "")).strip()
                title = str(payload.get("title", Path(path).stem if path else "incoming"))
                # Shape through LlamaIndex Document for consistent metadata ordering.
                li_doc = Document(
                    text=content,
                    metadata={
                        "source_id": "incoming",
                        "source": "incoming",
                        "path": path,
                        "title": title,
                    },
                    id_=str(payload.get("doc_id", f"incoming:{path}")),
                )
                docs.append(
                    MedicalDocument(
                        id=str(li_doc.doc_id or li_doc.id_),
                        text=f"Title: {title}\n\n{li_doc.text}",
                        metadata=dict(li_doc.metadata),
                    )
                )
        docs.extend(normalize_records(medquad_batch))
        return docs


class LlamaIndexChunker:
    """Sentence-aware chunking via LlamaIndex SentenceSplitter."""

    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 128) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def chunk(self, documents: list[MedicalDocument]) -> list[Chunk]:
        from llama_index.core import Document
        from llama_index.core.node_parser import SentenceSplitter

        splitter = SentenceSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )
        out: list[Chunk] = []
        for doc in documents:
            # Docling HybridChunker docs already carry page/bbox — do not re-split.
            if doc.metadata.get("provenance_ready"):
                out.append(Chunk(id=doc.id, text=doc.text, metadata=dict(doc.metadata)))
                continue
            li_doc = Document(text=doc.text, metadata=dict(doc.metadata), id_=doc.id)
            nodes = splitter.get_nodes_from_documents([li_doc])
            if not nodes:
                out.append(Chunk(id=doc.id, text=doc.text, metadata=dict(doc.metadata)))
                continue
            for i, node in enumerate(nodes):
                chunk_id = doc.id if len(nodes) == 1 else f"{doc.id}#{i}"
                meta = dict(doc.metadata)
                if len(nodes) > 1:
                    meta["chunk_part"] = i
                start = getattr(node, "start_char_idx", None)
                end = getattr(node, "end_char_idx", None)
                if start is not None:
                    meta["char_start"] = int(start)
                if end is not None:
                    meta["char_end"] = int(end)
                out.append(Chunk(id=chunk_id, text=node.get_content(), metadata=meta))
        return out


class LlamaIndexRetriever:
    """Dense retrieve via the shared Chroma/Ollama vector store (LI-ordered path)."""

    def __init__(self, store: VectorStore) -> None:
        self._store = store

    def retrieve(self, query: str, top_k: int) -> list[RetrievedNode]:
        return self._store.query(query, top_k=top_k)
