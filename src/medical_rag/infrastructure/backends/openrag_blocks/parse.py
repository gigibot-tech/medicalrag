from __future__ import annotations

import json
from pathlib import Path

from medical_rag.application.ingest.stages import chunk_documents, normalize_records
from medical_rag.text_sanitize import sanitize_passage_text
from medical_rag.domain.documents import Chunk, MedicalDocument, RawRecord

_DOCLING_SUFFIXES = {".pdf", ".docx", ".pptx", ".html", ".htm", ".md", ".txt"}
_PROVENANCE_SUFFIXES = {".pdf", ".docx", ".pptx"}


class DoclingParser:
    """OpenRAG-style parse: Docling for files, MedQuAD row normalize for Q+A.

    PDFs/DOCX are split with Docling HybridChunker so each MedicalDocument already
    carries page / bbox / charspan provenance (chunkers passthrough these).
    """

    def parse(self, records: list[RawRecord]) -> list[MedicalDocument]:
        medquad: list[RawRecord] = []
        file_records: list[RawRecord] = []
        for record in records:
            if record.source_id == "medquad":
                medquad.append(record)
            else:
                file_records.append(record)

        docs = normalize_records(medquad)
        for record in file_records:
            docs.extend(self._parse_file_record(record))
        return docs

    def _parse_file_record(self, record: RawRecord) -> list[MedicalDocument]:
        payload = record.payload
        path_str = str(payload.get("path", ""))
        path = Path(path_str) if path_str else None
        title = str(payload.get("title", path.stem if path else "incoming"))
        doc_id = str(payload.get("doc_id", f"incoming:{path_str}"))
        content = str(payload.get("content", "")).strip()
        suffix = path.suffix.lower() if path else ""

        if path and path.exists() and suffix in _PROVENANCE_SUFFIXES:
            try:
                return self._docling_provenance_docs(path, title=title, doc_id=doc_id)
            except Exception:
                pass

        if path and path.exists() and suffix in _DOCLING_SUFFIXES:
            try:
                content = self._docling_text(path) or content
            except Exception:
                if not content and suffix in {".md", ".txt"}:
                    content = path.read_text(encoding="utf-8", errors="replace")

        if not content and path and path.exists() and suffix in {".md", ".txt"}:
            content = path.read_text(encoding="utf-8", errors="replace")

        return [
            MedicalDocument(
                id=doc_id,
                text=f"Title: {title}\n\n{content}",
                metadata={
                    "source_id": "incoming",
                    "source": "incoming",
                    "path": path_str,
                    "title": title,
                    "parser": "docling",
                    "mime": suffix.lstrip(".") or "text",
                },
            )
        ]

    @staticmethod
    def _docling_text(path: Path) -> str:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(path))
        md = result.document.export_to_markdown()
        return (md or "").strip()

    @staticmethod
    def _docling_provenance_docs(
        path: Path,
        *,
        title: str,
        doc_id: str,
    ) -> list[MedicalDocument]:
        from docling.chunking import HybridChunker
        from docling.document_converter import DocumentConverter

        result = DocumentConverter().convert(str(path))
        dl_doc = result.document
        chunks = list(HybridChunker().chunk(dl_doc))
        if not chunks:
            md = (dl_doc.export_to_markdown() or "").strip()
            return [
                MedicalDocument(
                    id=doc_id,
                    text=f"Title: {title}\n\n{md}",
                    metadata={
                        "source_id": "incoming",
                        "source": "incoming",
                        "path": str(path),
                        "title": title,
                        "parser": "docling",
                        "mime": path.suffix.lower().lstrip("."),
                        "provenance_ready": True,
                        "page": 1,
                    },
                )
            ]

        docs: list[MedicalDocument] = []
        for i, chunk in enumerate(chunks):
            text = sanitize_passage_text(chunk.text or "")
            if not text:
                continue
            pages: list[int] = []
            bboxes: list[list[float]] = []
            char_start: int | None = None
            char_end: int | None = None
            headings: list[str] = []
            meta_obj = getattr(chunk, "meta", None)
            if meta_obj is not None:
                headings = list(getattr(meta_obj, "headings", None) or [])
                for item in getattr(meta_obj, "doc_items", None) or []:
                    for prov in getattr(item, "prov", None) or []:
                        page_no = getattr(prov, "page_no", None)
                        if page_no is not None:
                            pages.append(int(page_no))
                        bbox = getattr(prov, "bbox", None)
                        if bbox is not None:
                            bboxes.append(
                                [
                                    float(bbox.l),
                                    float(bbox.t),
                                    float(bbox.r),
                                    float(bbox.b),
                                ]
                            )
                        span = getattr(prov, "charspan", None)
                        if span and len(span) >= 2:
                            if char_start is None:
                                char_start = int(span[0])
                            char_end = int(span[1])

            page = pages[0] if pages else 1
            chunk_id = doc_id if len(chunks) == 1 else f"{doc_id}#{i}"
            docs.append(
                MedicalDocument(
                    id=chunk_id,
                    text=text,
                    metadata={
                        "source_id": "incoming",
                        "source": "incoming",
                        "path": str(path),
                        "title": title,
                        "parser": "docling",
                        "mime": path.suffix.lower().lstrip("."),
                        "provenance_ready": True,
                        "chunk_part": i,
                        "page": page,
                        "bbox_json": json.dumps(bboxes),
                        "char_start": char_start if char_start is not None else -1,
                        "char_end": char_end if char_end is not None else -1,
                        "section": " > ".join(headings) if headings else "",
                    },
                )
            )
        return docs


class CharacterChunker:
    """Character windows with char offsets; passthrough Docling provenance docs."""

    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 128) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def chunk(self, documents: list[MedicalDocument]) -> list[Chunk]:
        ready = [d for d in documents if d.metadata.get("provenance_ready")]
        rest = [d for d in documents if not d.metadata.get("provenance_ready")]
        out = [
            Chunk(id=d.id, text=d.text, metadata=dict(d.metadata)) for d in ready
        ]
        out.extend(
            chunk_documents(
                rest,
                chunk_size=self._chunk_size,
                chunk_overlap=self._chunk_overlap,
                with_offsets=True,
            )
        )
        return out
