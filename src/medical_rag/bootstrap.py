"""Composition root — PrefSum analogue of ``streamlit_app_prefsum.build_contracts``.

Wires infrastructure → AppContext → port adapters → MedicalRagContracts → JobHandler.
"""

from __future__ import annotations

from pathlib import Path

from medical_rag.application.bus import EventBus
from medical_rag.application.ingest.pipeline import EnsureIndexReady, IngestPipeline, JsonManifestStore
from medical_rag.application.query.pipeline import QueryPipeline
from medical_rag.context import AppContext, Settings, get_settings
from medical_rag.contracts import MedicalRagContracts
from medical_rag.domain.documents import IngestRequested
from medical_rag.domain.ports import PipelineBackend
from medical_rag.infrastructure.backends.registry import build_pipeline_ports
from medical_rag.infrastructure.chroma_store import ChromaStore
from medical_rag.infrastructure.ollama_llm import OllamaLLM
from medical_rag.infrastructure.sources import IncomingDirSource, MedQuADSource
from medical_rag.infrastructure.triggers import FingerprintTrigger, IncomingWatchTrigger
from medical_rag.jobs.adapters import EvalAdapter, IngestAdapter, QueryAdapter
from medical_rag.jobs.handler import JobHandler

# Re-export for existing imports
__all__ = [
    "AppContext",
    "build_app",
    "build_contracts",
    "build_handler",
    "project_root",
]


def project_root() -> Path:
    """``ai/research/medical-rag`` (package lives under ``src/medical_rag``)."""
    return Path(__file__).resolve().parents[2]


def _wire_context(
    settings: Settings | None = None,
    *,
    backend: PipelineBackend | str | None = None,
) -> AppContext:
    cfg = settings or get_settings()
    if backend is not None:
        cfg.pipeline_backend = PipelineBackend(backend).value  # type: ignore[assignment]

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.incoming_dir.mkdir(parents=True, exist_ok=True)
    cfg.chroma_path.mkdir(parents=True, exist_ok=True)

    medquad = MedQuADSource(dataset_name=cfg.medquad_dataset)
    incoming = IncomingDirSource(cfg.incoming_dir)
    sources = {"medquad": medquad, "incoming": incoming}

    store = ChromaStore(
        chroma_path=str(cfg.chroma_path),
        collection_name=cfg.collection_for_backend,
        ollama_host=cfg.ollama_host,
        embed_model=cfg.embed_model,
    )
    ports = build_pipeline_ports(
        cfg.backend,
        store,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    manifest = JsonManifestStore(cfg.manifest_path)
    llm = OllamaLLM(model=cfg.llm_model, base_url=cfg.ollama_host)

    pipeline = IngestPipeline(
        sources=sources,
        store=store,
        manifest=manifest,
        ports=ports,
    )

    bus = EventBus()

    def on_ingest_requested(event: IngestRequested) -> None:
        pipeline.handle(event)

    bus.subscribe(IngestRequested, on_ingest_requested)

    incoming_watch = IncomingWatchTrigger(cfg.incoming_dir)
    triggers = [
        FingerprintTrigger(sources, manifest, backend=cfg.pipeline_backend),
        incoming_watch,
    ]

    ensure = EnsureIndexReady(
        bus=bus,
        pipeline=pipeline,
        store=store,
        manifest=manifest,
        sources=sources,
        triggers=triggers,
        backend=cfg.pipeline_backend,
    )

    ask = QueryPipeline(
        retriever=ports.retriever,
        llm=llm,
        ensure=ensure,
        top_k=cfg.top_k,
        retriever_label=type(ports.retriever).__name__,
        generate_max_tokens=cfg.generate_max_tokens,
        generate_continue_max=cfg.generate_continue_max,
        data_dir=cfg.data_dir,
        backend=cfg.pipeline_backend,
        log_conversations=cfg.log_conversations,
    )

    return AppContext(
        settings=cfg,
        bus=bus,
        pipeline=pipeline,
        ensure=ensure,
        ask=ask,
        incoming_watch=incoming_watch,
        store=store,
        llm=llm,
        ports=ports,
    )


def build_contracts(
    settings: Settings | None = None,
    *,
    backend: PipelineBackend | str | None = None,
) -> MedicalRagContracts:
    """Wire root + ingest / query / evaluation ports (composition root)."""
    ctx = _wire_context(settings, backend=backend)
    root = project_root()
    return MedicalRagContracts.create(
        root=root,
        ingest=IngestAdapter(ctx),
        query=QueryAdapter(ctx),
        evaluation=EvalAdapter(ctx, project_root=root),
        context=ctx,
    )


def build_handler(
    settings: Settings | None = None,
    *,
    backend: PipelineBackend | str | None = None,
) -> JobHandler:
    """Build JobHandler from contracts — preferred CLI/UI entry."""
    return JobHandler(build_contracts(settings, backend=backend))


def build_app(
    settings: Settings | None = None,
    *,
    backend: PipelineBackend | str | None = None,
) -> AppContext:
    """Back-compat: return infra context (same as ``build_contracts(...).context``)."""
    return build_contracts(settings, backend=backend).context
