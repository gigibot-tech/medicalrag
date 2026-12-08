"""Runtime DI handle: settings + shared app context for contracts / jobs / UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from medical_rag.application.bus import EventBus
from medical_rag.application.ingest.pipeline import EnsureIndexReady, IngestPipeline
from medical_rag.application.query.pipeline import QueryPipeline
from medical_rag.domain.ports import LLM, PipelineBackend, PipelinePorts
from medical_rag.infrastructure.chroma_store import ChromaStore
from medical_rag.infrastructure.triggers import IncomingWatchTrigger

__all__ = ["AppContext", "Settings", "get_settings"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_host: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen-hf"
    embed_model: str = "nomic-embed-text"
    top_k: int = 5
    generate_max_tokens: int = 1024
    generate_continue_max: int = 2
    log_conversations: bool = True
    data_dir: Path = Path("./data")
    collection_name: str = "medical"
    chunk_size: int = 1024
    chunk_overlap: int = 128
    medquad_dataset: str = "lavita/MedQuAD"
    pipeline_backend: Literal["llamaindex", "openrag_blocks", "hybrid"] = "llamaindex"

    @property
    def conversations_dir(self) -> Path:
        return self.data_dir / "conversations"

    @property
    def backend(self) -> PipelineBackend:
        return PipelineBackend(self.pipeline_backend)

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / "chroma" / self.pipeline_backend

    @property
    def incoming_dir(self) -> Path:
        return self.data_dir / "incoming"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / f"ingest_manifest_{self.pipeline_backend}.json"

    @property
    def collection_for_backend(self) -> str:
        return f"{self.collection_name}_{self.pipeline_backend}"


def get_settings() -> Settings:
    return Settings()


@dataclass
class AppContext:
    """Runtime app handle shared by contracts, jobs, and the UI factory."""

    settings: Settings
    bus: EventBus
    pipeline: IngestPipeline
    ensure: EnsureIndexReady
    ask: QueryPipeline
    incoming_watch: IncomingWatchTrigger
    store: ChromaStore
    llm: LLM
    ports: PipelinePorts
