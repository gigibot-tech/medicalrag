from medical_rag.application.bus import EventBus
from medical_rag.application.ingest.ensure_ready import EnsureIndexReady
from medical_rag.application.ingest.pipeline import IngestPipeline, JsonManifestStore
from medical_rag.domain.documents import Chunk, RawRecord, RetrievedNode
from medical_rag.domain.documents import IngestRequested
from medical_rag.domain.pipeline import PipelineBackend, PipelinePorts
from medical_rag.infrastructure.backends.llamaindex import (
    LlamaIndexChunker,
    LlamaIndexParser,
    LlamaIndexRetriever,
)
from medical_rag.infrastructure.triggers import (
    EmptyIndexTrigger,
    FingerprintTrigger,
    manual_trigger,
)


class FakeSource:
    def __init__(self, source_id: str, records: list[RawRecord], fp: str = "fp1") -> None:
        self.source_id = source_id
        self._records = records
        self._fp = fp

    def fingerprint(self, limit: int | None = None) -> str:
        return f"{self._fp}:{limit}"

    def fetch(
        self,
        limit: int | None = None,
        file_paths: tuple[str, ...] = (),
    ) -> list[RawRecord]:
        if limit is not None:
            return self._records[:limit]
        return list(self._records)


class FakeStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []

    def count(self) -> int:
        return len(self.chunks)

    def upsert(self, chunks: list[Chunk]) -> int:
        self.chunks.extend(chunks)
        return len(chunks)

    def delete_by_source(self, source_id: str) -> None:
        self.chunks = [c for c in self.chunks if c.metadata.get("source_id") != source_id]

    def query(self, text: str, top_k: int) -> list[RetrievedNode]:
        return [
            RetrievedNode(id=c.id, text=c.text, score=1.0, metadata=c.metadata)
            for c in self.chunks[:top_k]
        ]


def _ports(store: FakeStore) -> PipelinePorts:
    return PipelinePorts(
        backend=PipelineBackend.LLAMAINDEX,
        parser=LlamaIndexParser(),
        chunker=LlamaIndexChunker(chunk_size=256, chunk_overlap=32),
        retriever=LlamaIndexRetriever(store),
    )


def test_empty_index_trigger():
    store = FakeStore()
    trigger = EmptyIndexTrigger(store)
    assert trigger.check() is not None
    store.chunks.append(Chunk(id="1", text="x", metadata={}))
    assert trigger.check() is None


def test_manual_trigger_defaults():
    event = manual_trigger()
    assert "medquad" in event.source_ids
    assert event.reason == "manual"


def test_ensure_ready_fires_once(tmp_path):
    records = [
        RawRecord(
            source_id="medquad",
            payload={"id": "0", "question": "Q?", "answer": "A.", "source": "NIH"},
        )
    ]
    sources = {"medquad": FakeSource("medquad", records)}
    store = FakeStore()
    manifest = JsonManifestStore(tmp_path / "manifest.json")
    pipeline = IngestPipeline(
        sources=sources, store=store, manifest=manifest, ports=_ports(store)
    )
    bus = EventBus()
    bus.subscribe(IngestRequested, pipeline.handle)

    ensure = EnsureIndexReady(
        bus=bus,
        pipeline=pipeline,
        store=store,
        manifest=manifest,
        sources=sources,
        triggers=[],
        backend="llamaindex",
    )
    ensure.run()
    assert store.count() >= 1
    first = store.count()
    ensure.run()
    assert store.count() == first


def test_fingerprint_change_reingests(tmp_path):
    records = [
        RawRecord(
            source_id="medquad",
            payload={"id": "0", "question": "Q?", "answer": "A.", "source": "NIH"},
        )
    ]
    source = FakeSource("medquad", records, fp="v1")
    sources = {"medquad": source}
    store = FakeStore()
    manifest = JsonManifestStore(tmp_path / "manifest.json")
    pipeline = IngestPipeline(
        sources=sources, store=store, manifest=manifest, ports=_ports(store)
    )

    event = IngestRequested(source_ids=["medquad"], reason="manual")
    pipeline.handle(event)
    assert store.count() >= 1

    source._fp = "v2"
    trigger = FingerprintTrigger(sources, manifest, backend="llamaindex")
    stale = trigger.check()
    assert stale is not None
    assert "medquad" in stale.source_ids
