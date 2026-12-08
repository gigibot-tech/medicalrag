from __future__ import annotations

from pathlib import Path

from medical_rag.domain.documents import IngestRequested
from medical_rag.domain.ports import ManifestStore, Source, VectorStore
from medical_rag.infrastructure.sources import SUPPORTED_SUFFIXES


class EmptyIndexTrigger:
    def __init__(self, store: VectorStore) -> None:
        self._store = store

    def check(self) -> IngestRequested | None:
        if self._store.count() == 0:
            return IngestRequested(
                source_ids=["medquad"],
                reason="empty_index",
            )
        return None


def manual_trigger(
    *,
    source_ids: list[str] | None = None,
    limit: int | None = None,
    rebuild: bool = False,
) -> IngestRequested:
    return IngestRequested(
        source_ids=source_ids or ["medquad", "incoming"],
        limit=limit,
        rebuild=rebuild,
        reason="manual",
    )


def backend_fingerprint(source_fp: str, backend: str) -> str:
    return f"{source_fp}|backend={backend}"


class FingerprintTrigger:
    def __init__(
        self,
        sources: dict[str, Source],
        manifest: ManifestStore,
        *,
        limit: int | None = None,
        backend: str = "llamaindex",
    ) -> None:
        self._sources = sources
        self._manifest = manifest
        self._limit = limit
        self._backend = backend

    def check(self) -> IngestRequested | None:
        stale: list[str] = []
        manifest_data = self._manifest.load().get("sources", {})
        for source_id, source in self._sources.items():
            effective_limit = self._limit
            if source_id == "medquad" and effective_limit is None:
                effective_limit = manifest_data.get(source_id, {}).get("limit")
            fp = backend_fingerprint(
                source.fingerprint(
                    limit=effective_limit if source_id == "medquad" else None
                ),
                self._backend,
            )
            if not self._manifest.fingerprint_matches(source_id, fp, rebuild=False):
                stale.append(source_id)
        if stale:
            return IngestRequested(
                source_ids=stale,
                limit=self._limit,
                reason="fingerprint",
            )
        return None


class IncomingWatchTrigger:
    """Detects new/changed files under data/incoming/."""

    def __init__(self, incoming_dir: Path) -> None:
        self._incoming_dir = incoming_dir
        self._incoming_dir.mkdir(parents=True, exist_ok=True)
        self._seen: dict[str, int] = {}
        self._bootstrap_seen()

    def _bootstrap_seen(self) -> None:
        for path in self._incoming_dir.iterdir():
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                self._seen[str(path.resolve())] = path.stat().st_mtime_ns

    def check(self) -> IngestRequested | None:
        changed: list[str] = []
        for path in sorted(self._incoming_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            key = str(path.resolve())
            mtime = path.stat().st_mtime_ns
            if self._seen.get(key) != mtime:
                self._seen[key] = mtime
                changed.append(key)

        if changed:
            return IngestRequested(
                source_ids=["incoming"],
                file_paths=tuple(changed),
                reason="incoming_watch",
            )
        return None

    def mark_all_seen(self) -> None:
        self._bootstrap_seen()


__all__ = [
    "EmptyIndexTrigger",
    "FingerprintTrigger",
    "IncomingWatchTrigger",
    "backend_fingerprint",
    "manual_trigger",
]
