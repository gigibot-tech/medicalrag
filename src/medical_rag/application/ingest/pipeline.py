from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from medical_rag.application.bus import EventBus
from medical_rag.application.ingest.stages import filter_answerable
from medical_rag.domain.documents import IngestCompleted, IngestFailed, IngestRequested
from medical_rag.domain.ports import (
    ManifestStore,
    PipelinePorts,
    Source,
    Trigger,
    VectorStore,
)
from medical_rag.infrastructure.triggers import backend_fingerprint


class IngestPipeline:
    """Orchestrates fetch → filter → parse → chunk → upsert via backend ports."""

    def __init__(
        self,
        sources: dict[str, Source],
        store: VectorStore,
        manifest: ManifestStore,
        ports: PipelinePorts,
    ) -> None:
        self._sources = sources
        self._store = store
        self._manifest = manifest
        self._ports = ports
        self.last_result: IngestCompleted | IngestFailed | None = None

    def handle(self, event: IngestRequested) -> IngestCompleted | IngestFailed:
        try:
            result = self._run(event)
            self.last_result = result
            return result
        except Exception as exc:  # noqa: BLE001 — surface ingest failures to bus
            failed = IngestFailed(source_ids=list(event.source_ids), error=str(exc))
            self.last_result = failed
            return failed

    def _run(self, event: IngestRequested) -> IngestCompleted:
        if event.rebuild:
            for source_id in event.source_ids:
                if source_id in self._sources:
                    self._store.delete_by_source(source_id)

        total_docs = 0
        total_chunks = 0
        skipped_sources: list[str] = []
        manifest_data = self._manifest.load()

        for source_id in event.source_ids:
            source = self._sources.get(source_id)
            if source is None:
                continue

            limit = event.limit if source_id == "medquad" else None
            fingerprint = backend_fingerprint(
                source.fingerprint(limit=limit),
                self._ports.backend.value,
            )
            if (
                not event.rebuild
                and not event.file_paths
                and self._manifest.fingerprint_matches(source_id, fingerprint, rebuild=False)
            ):
                skipped_sources.append(source_id)
                continue

            raw = source.fetch(limit=limit, file_paths=event.file_paths)
            if source_id == "medquad":
                raw = filter_answerable(raw)

            documents = self._ports.parser.parse(raw)
            chunks = self._ports.chunker.chunk(documents)
            indexed = self._store.upsert(chunks)
            total_docs += len(documents)
            total_chunks += indexed

            manifest_data.setdefault("sources", {})[source_id] = {
                "fingerprint": fingerprint,
                "row_count": len(documents),
                "embedded_at": datetime.now(UTC).isoformat(),
                "limit": limit if source_id == "medquad" else None,
                "backend": self._ports.backend.value,
            }

        self._manifest.save(manifest_data)
        return IngestCompleted(
            source_ids=list(event.source_ids),
            documents_indexed=total_docs,
            chunks_indexed=total_chunks,
            skipped=bool(skipped_sources) and total_chunks == 0,
            details={
                "skipped_sources": skipped_sources,
                "backend": self._ports.backend.value,
            },
        )


class JsonManifestStore:
    """Persists ingest fingerprints to disk."""

    def __init__(self, path: Any) -> None:
        from pathlib import Path

        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {"sources": {}}
        return json.loads(self._path.read_text(encoding="utf-8"))

    def save(self, data: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def fingerprint_matches(
        self,
        source_id: str,
        fingerprint: str,
        rebuild: bool,
    ) -> bool:
        if rebuild:
            return False
        stored = self.load().get("sources", {}).get(source_id, {})
        return stored.get("fingerprint") == fingerprint


class EnsureIndexReady:
    """Query-path gate: empty or stale index triggers ingest and waits."""

    def __init__(
        self,
        bus: EventBus,
        pipeline: IngestPipeline,
        store: VectorStore,
        manifest: ManifestStore,
        sources: dict[str, Source],
        triggers: list[Trigger],
        *,
        backend: str = "llamaindex",
    ) -> None:
        self._bus = bus
        self._pipeline = pipeline
        self._store = store
        self._manifest = manifest
        self._sources = sources
        self._triggers = triggers
        self._backend = backend

    def run(
        self,
        *,
        limit: int | None = None,
        rebuild: bool = False,
        check_fingerprint: bool = False,
    ) -> None:
        event = self._detect(
            limit=limit,
            rebuild=rebuild,
            check_fingerprint=check_fingerprint,
        )
        if event is None:
            return
        self._bus.publish(event)
        result = self._pipeline.last_result
        if isinstance(result, IngestFailed):
            raise RuntimeError(f"Ingest failed: {result.error}")
        if isinstance(result, IngestCompleted) and result.skipped:
            return

    def _detect(
        self,
        *,
        limit: int | None,
        rebuild: bool,
        check_fingerprint: bool,
    ) -> IngestRequested | None:
        if rebuild:
            return IngestRequested(
                source_ids=list(self._sources.keys()),
                limit=limit,
                rebuild=True,
                reason="rebuild",
            )

        if self._store.count() == 0:
            return IngestRequested(
                source_ids=["medquad"],
                limit=limit,
                rebuild=False,
                reason="empty_index",
            )

        if not check_fingerprint:
            return None

        stale_sources: list[str] = []
        manifest_data = self._manifest.load().get("sources", {})
        for source_id, source in self._sources.items():
            effective_limit = limit
            if source_id == "medquad" and effective_limit is None:
                effective_limit = manifest_data.get(source_id, {}).get("limit")
            fp = backend_fingerprint(
                source.fingerprint(
                    limit=effective_limit if source_id == "medquad" else None
                ),
                self._backend,
            )
            if not self._manifest.fingerprint_matches(source_id, fp, rebuild=False):
                stale_sources.append(source_id)

        if stale_sources:
            return IngestRequested(
                source_ids=stale_sources,
                limit=limit,
                rebuild=False,
                reason="fingerprint",
            )

        for trigger in self._triggers:
            event = trigger.check()
            if event is not None:
                return event

        return None
