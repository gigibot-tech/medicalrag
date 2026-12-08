from __future__ import annotations

from medical_rag.domain.documents import Chunk, MedicalDocument, RawRecord
from medical_rag.domain.ports import Source


def filter_answerable(records: list[RawRecord]) -> list[RawRecord]:
    """Drop MedQuAD rows with empty answers (MedlinePlus copyright holes)."""
    kept: list[RawRecord] = []
    for record in records:
        answer = str(record.payload.get("answer", "")).strip()
        if answer:
            kept.append(record)
    return kept


def normalize_records(records: list[RawRecord]) -> list[MedicalDocument]:
    docs: list[MedicalDocument] = []
    for record in records:
        payload = record.payload
        if record.source_id == "medquad":
            question = str(payload.get("question", "")).strip()
            answer = str(payload.get("answer", "")).strip()
            row_id = str(payload.get("id", len(docs)))
            text = f"Question: {question}\n\nAnswer: {answer}"
            metadata = {
                "source_id": "medquad",
                "source": str(payload.get("source", "NIH")),
                "question_type": str(payload.get("question_type", "")),
                "focus": str(payload.get("focus", "")),
                "question": question,
            }
            docs.append(MedicalDocument(id=f"medquad:{row_id}", text=text, metadata=metadata))
            continue

        if record.source_id == "incoming":
            path = str(payload.get("path", "unknown"))
            content = str(payload.get("content", "")).strip()
            title = str(payload.get("title", path))
            text = f"Title: {title}\n\n{content}"
            metadata = {
                "source_id": "incoming",
                "source": "incoming",
                "path": path,
                "title": title,
            }
            docs.append(
                MedicalDocument(
                    id=str(payload.get("doc_id", f"incoming:{path}")),
                    text=text,
                    metadata=metadata,
                )
            )
    return docs


def chunk_documents(
    documents: list[MedicalDocument],
    chunk_size: int = 1024,
    chunk_overlap: int = 128,
    *,
    with_offsets: bool = False,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        text = doc.text
        stripped = text.strip()
        if not stripped:
            continue
        # Offsets refer to the stored document text (pre-strip) when with_offsets.
        body = text if with_offsets else stripped
        if len(body) <= chunk_size:
            meta = dict(doc.metadata)
            if with_offsets:
                meta.setdefault("char_start", 0)
                meta.setdefault("char_end", len(body))
                meta.setdefault("chunk_part", 0)
            chunks.append(Chunk(id=doc.id, text=body if with_offsets else stripped, metadata=meta))
            continue

        start = 0
        part = 0
        while start < len(body):
            end = min(start + chunk_size, len(body))
            piece = body[start:end]
            if with_offsets:
                stored = piece
            else:
                stored = piece.strip()
            if stored.strip():
                chunk_id = f"{doc.id}#{part}"
                meta = dict(doc.metadata)
                meta["chunk_part"] = part
                if with_offsets:
                    meta["char_start"] = start
                    meta["char_end"] = end
                chunks.append(Chunk(id=chunk_id, text=stored, metadata=meta))
                part += 1
            if end >= len(body):
                break
            start = max(end - chunk_overlap, start + 1)
    return chunks
