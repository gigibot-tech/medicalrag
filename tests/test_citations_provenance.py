import json
from pathlib import Path

import pytest

from medical_rag.application.ingest.stages import chunk_documents
from medical_rag.application.query.stages import citations_from_nodes
from medical_rag.domain.documents import MedicalDocument, RawRecord, RetrievedNode
from medical_rag.infrastructure.backends.openrag_blocks import CharacterChunker, DoclingParser
from medical_rag.presentation.paths import SourcePathError, safe_incoming_path


def test_chunk_documents_with_offsets():
    docs = [MedicalDocument(id="d1", text="abcdefghij" * 10, metadata={"path": "x.md"})]
    chunks = chunk_documents(docs, chunk_size=20, chunk_overlap=4, with_offsets=True)
    assert len(chunks) > 1
    assert chunks[0].metadata["char_start"] == 0
    assert chunks[0].metadata["char_end"] == 20
    # Re-slice original
    original = docs[0].text
    assert original[chunks[0].metadata["char_start"] : chunks[0].metadata["char_end"]] == chunks[0].text


def test_citations_include_pdf_fields():
    nodes = [
        RetrievedNode(
            id="incoming:demo#0",
            text="Coloboma is a gap in eye structures.",
            score=0.9,
            metadata={
                "source": "incoming",
                "path": "/tmp/data/incoming/cite_demo.pdf",
                "title": "cite_demo",
                "page": 1,
                "section": "Treatments",
                "bbox_json": "[[72,728,266,717]]",
                "mime": "pdf",
                "char_start": 0,
                "char_end": 36,
            },
        )
    ]
    cites = citations_from_nodes(nodes)
    assert len(cites) == 1
    c = cites[0]
    assert c.page == 1
    assert c.mime == "pdf"
    assert c.path.endswith("cite_demo.pdf")
    assert "Coloboma" in c.excerpt
    assert c.bbox_json.startswith("[[")


def test_character_chunker_passthrough_provenance():
    docs = [
        MedicalDocument(
            id="incoming:a#0",
            text="already chunked",
            metadata={"provenance_ready": True, "page": 2, "path": "a.pdf"},
        ),
        MedicalDocument(id="plain", text="word " * 80, metadata={"path": "b.md"}),
    ]
    chunks = CharacterChunker(chunk_size=40, chunk_overlap=5).chunk(docs)
    ready = [c for c in chunks if c.metadata.get("provenance_ready")]
    assert len(ready) == 1
    assert ready[0].metadata["page"] == 2
    assert any(c.id.startswith("plain") for c in chunks)


def test_safe_incoming_path(tmp_path, monkeypatch):
    incoming = tmp_path / "data" / "incoming"
    incoming.mkdir(parents=True)
    f = incoming / "note.pdf"
    f.write_bytes(b"%PDF")
    monkeypatch.chdir(tmp_path)
    assert safe_incoming_path(incoming, "note.pdf") == f.resolve()
    assert safe_incoming_path(incoming, "data/incoming/note.pdf") == f.resolve()
    assert safe_incoming_path(incoming, str(f)) == f.resolve()
    with pytest.raises(SourcePathError):
        safe_incoming_path(incoming, str(tmp_path / "escape.pdf"))


def test_docling_pdf_provenance_if_available():
    pdf = Path(__file__).resolve().parents[1] / "data" / "incoming" / "cite_demo.pdf"
    if not pdf.exists():
        pytest.skip("cite_demo.pdf not present")
    try:
        import docling  # noqa: F401
    except ImportError:
        pytest.skip("docling not installed")

    records = [
        RawRecord(
            source_id="incoming",
            payload={"path": str(pdf), "title": "cite_demo", "doc_id": "incoming:cite_demo", "content": ""},
        )
    ]
    docs = DoclingParser().parse(records)
    assert docs
    assert docs[0].metadata.get("provenance_ready") is True
    assert docs[0].metadata.get("page")
    bbox = json.loads(docs[0].metadata.get("bbox_json") or "[]")
    assert isinstance(bbox, list)
