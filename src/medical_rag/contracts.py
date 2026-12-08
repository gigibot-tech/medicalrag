"""Medical RAG contracts — typed UI/CLI ↔ domain ports (PrefSum-style DI).

Composition root: ``medical_rag.bootstrap.build_contracts``.
Ports mirror PrefSum's data / training / evaluation split:

  ingest      ~ training  (build / refresh the index)
  query       ~ data ask surface
  evaluation  ~ holdout scoring

Comment legend:
  UI:     FastAPI / CLI
  Action: application adapters in ``jobs.adapters``
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, SkipValidation

from medical_rag.application.eval.run import BaselineScores
from medical_rag.domain.documents import AskResult, IngestCompleted, IngestFailed

_PortAdapter = Annotated[Any, SkipValidation]


# =============================================================================
# ### Ingest port — index build / ensure-ready
# =============================================================================


@runtime_checkable
class IngestContract(Protocol):
    """Trigger ingest and keep the Chroma index warm."""

    @property
    def backend(self) -> str: ...

    @property
    def store_count(self) -> int: ...

    # UI/CLI: ingest job · Action: IngestPipeline via EventBus
    def run(
        self,
        *,
        source_ids: list[str] | None = ...,
        limit: int | None = ...,
        rebuild: bool = ...,
    ) -> IngestCompleted | IngestFailed: ...

    def ensure_ready(
        self,
        *,
        limit: int | None = ...,
        check_fingerprint: bool = ...,
    ) -> None: ...

    def watch_once(self) -> IngestCompleted | IngestFailed | None: ...


# =============================================================================
# ### Query port — ask / chat
# =============================================================================


@runtime_checkable
class QueryContract(Protocol):
    """Answer grounded questions from the indexed corpus."""

    def ask(self, question: str, *, limit: int | None = ...) -> AskResult: ...


# =============================================================================
# ### Evaluation port — MedQuAD holdout
# =============================================================================


@runtime_checkable
class EvalContract(Protocol):
    """Run MedQuAD holdout baseline and optional feature-doc upsert."""

    def run_holdout(
        self,
        *,
        ingest_limit: int = ...,
        fetch_limit: int = ...,
        n_in: int = ...,
        n_out: int = ...,
        support_n: int = ...,
        seed: int = ...,
        rebuild: bool = ...,
        on_progress: Any = ...,
    ) -> tuple[BaselineScores, Path]: ...


# =============================================================================
# ### Contracts container
# =============================================================================


_INGEST_ATTRS = ("run", "ensure_ready", "backend", "store_count", "watch_once")
_QUERY_ATTRS = ("ask",)
_EVAL_ATTRS = ("run_holdout",)


def _require_attrs(value: object, attrs: tuple[str, ...], label: str) -> object:
    missing = [name for name in attrs if not hasattr(value, name)]
    if missing:
        raise TypeError(f"{label} port missing attrs: {', '.join(missing)}")
    return value


class MedicalRagContracts(BaseModel):
    """Composition-root injection: root + ingest / query / evaluation ports.

    Prefer ``MedicalRagContracts.create(...)`` so adapters skip Protocol
    ``is_instance_of`` checks (same rationale as PrefSumContracts).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    root: Path
    ingest: _PortAdapter
    query: _PortAdapter
    evaluation: _PortAdapter
    # Infra handle for UI (store paths, settings, LLM) — not a PrefSum port.
    context: _PortAdapter

    @property
    def settings(self) -> Any:
        return self.context.settings

    @classmethod
    def create(
        cls,
        root: Path,
        ingest: object,
        query: object,
        evaluation: object,
        context: object,
    ) -> MedicalRagContracts:
        return cls.model_construct(
            root=Path(root),
            ingest=_require_attrs(ingest, _INGEST_ATTRS, "ingest"),
            query=_require_attrs(query, _QUERY_ATTRS, "query"),
            evaluation=_require_attrs(evaluation, _EVAL_ATTRS, "evaluation"),
            context=context,
        )
