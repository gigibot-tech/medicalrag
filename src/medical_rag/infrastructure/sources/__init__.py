from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from medical_rag.domain.documents import RawRecord

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf", ".docx", ".html", ".htm"}


class MedQuADSource:
    source_id = "medquad"

    def __init__(self, dataset_name: str = "lavita/MedQuAD") -> None:
        self._dataset_name = dataset_name
        self._limit_override: int | None = None

    def fingerprint(self, limit: int | None = None) -> str:
        effective_limit = limit if limit is not None else self._limit_override
        raw = f"{self._dataset_name}|limit={effective_limit}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def fetch(
        self,
        limit: int | None = None,
        file_paths: tuple[str, ...] = (),
    ) -> list[RawRecord]:
        from datasets import load_dataset

        effective_limit = limit if limit is not None else self._limit_override
        ds = load_dataset(self._dataset_name, split="train")
        records: list[RawRecord] = []
        for i, row in enumerate(ds):
            if effective_limit is not None and i >= effective_limit:
                break
            payload: dict[str, Any] = dict(row)
            payload["id"] = str(i)
            records.append(RawRecord(source_id=self.source_id, payload=payload))
        return records


class IncomingDirSource:
    source_id = "incoming"

    def __init__(self, incoming_dir: Path) -> None:
        self._incoming_dir = incoming_dir
        self._incoming_dir.mkdir(parents=True, exist_ok=True)

    def fingerprint(self, limit: int | None = None) -> str:
        parts: list[str] = []
        for path in sorted(self._incoming_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                stat = path.stat()
                parts.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
        raw = "|".join(parts) if parts else "empty"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def fetch(
        self,
        limit: int | None = None,
        file_paths: tuple[str, ...] = (),
    ) -> list[RawRecord]:
        paths: list[Path]
        if file_paths:
            paths = [Path(p) for p in file_paths]
        else:
            paths = [
                p
                for p in sorted(self._incoming_dir.iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            ]

        records: list[RawRecord] = []
        for path in paths:
            if not path.exists() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            stat = path.stat()
            doc_id = hashlib.sha256(
                f"{path.resolve()}:{stat.st_mtime_ns}".encode()
            ).hexdigest()[:16]
            if path.suffix.lower() in {".md", ".txt", ".html", ".htm"}:
                content = path.read_text(encoding="utf-8", errors="replace")
            else:
                # Binary / Docling-handled formats: leave content empty for DoclingParser.
                content = ""
            records.append(
                RawRecord(
                    source_id=self.source_id,
                    payload={
                        "path": str(path),
                        "title": path.stem,
                        "content": content,
                        "doc_id": f"incoming:{doc_id}",
                    },
                )
            )
        return records


__all__ = ["IncomingDirSource", "MedQuADSource", "SUPPORTED_SUFFIXES"]
