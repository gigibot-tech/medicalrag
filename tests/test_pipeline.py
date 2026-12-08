from medical_rag.application.ingest.stages import (
    chunk_documents,
    filter_answerable,
    normalize_records,
)
from medical_rag.domain.documents import MedicalDocument, RawRecord


def test_filter_drops_empty_answers():
    records = [
        RawRecord(source_id="medquad", payload={"question": "Q?", "answer": ""}),
        RawRecord(source_id="medquad", payload={"question": "Q2?", "answer": "Yes"}),
    ]
    kept = filter_answerable(records)
    assert len(kept) == 1
    assert kept[0].payload["answer"] == "Yes"


def test_normalize_medquad():
    records = [
        RawRecord(
            source_id="medquad",
            payload={
                "id": "1",
                "question": "What is diabetes?",
                "answer": "A metabolic disorder.",
                "source": "NIH",
                "question_type": "information",
                "focus": "Diabetes",
            },
        )
    ]
    docs = normalize_records(records)
    assert len(docs) == 1
    assert "diabetes" in docs[0].text.lower()
    assert docs[0].metadata["source"] == "NIH"


def test_chunk_short_doc_single_chunk():
    docs = [MedicalDocument(id="d1", text="short text", metadata={"source_id": "medquad"})]
    chunks = chunk_documents(docs, chunk_size=1024)
    assert len(chunks) == 1
    assert chunks[0].id == "d1"


def test_chunk_long_doc_splits():
    text = "word " * 500
    docs = [MedicalDocument(id="d1", text=text, metadata={"source_id": "medquad"})]
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
