"""Port adapters — wire AppContext use-cases onto MedicalRagContracts ports."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from medical_rag.application.eval.run import BaselineScores, build_holdout, run_eval, write_results
from medical_rag.context import AppContext
from medical_rag.domain.documents import IngestCompleted, IngestFailed
from medical_rag.infrastructure.triggers import manual_trigger


class IngestAdapter:
    """``MedicalRagContracts.ingest`` — EventBus + IngestPipeline surface."""

    def __init__(self, ctx: AppContext) -> None:
        self._ctx = ctx

    @property
    def backend(self) -> str:
        return self._ctx.ports.backend.value

    @property
    def store_count(self) -> int:
        return self._ctx.store.count()

    def run(
        self,
        *,
        source_ids: list[str] | None = None,
        limit: int | None = None,
        rebuild: bool = False,
    ) -> IngestCompleted | IngestFailed:
        event = manual_trigger(
            source_ids=source_ids or ["medquad", "incoming"],
            limit=limit,
            rebuild=rebuild,
        )
        self._ctx.bus.publish(event)
        result = self._ctx.pipeline.last_result
        assert result is not None
        return result

    def ensure_ready(
        self,
        *,
        limit: int | None = None,
        check_fingerprint: bool = False,
    ) -> None:
        self._ctx.ensure.run(limit=limit, check_fingerprint=check_fingerprint)

    def watch_once(self) -> IngestCompleted | IngestFailed | None:
        event = self._ctx.incoming_watch.check()
        if event is None:
            return None
        self._ctx.bus.publish(event)
        return self._ctx.pipeline.last_result


class QueryAdapter:
    """Query port → ``ctx.ask.run`` (``QueryPipeline`` builds ``AskResult``)."""

    def __init__(self, ctx: AppContext) -> None:
        self._ctx = ctx

    def ask(self, question: str, *, limit: int | None = None):
        return self._ctx.ask.run(question, limit=limit)


class EvalAdapter:
    """``MedicalRagContracts.evaluation`` — MedQuAD holdout baseline."""

    def __init__(self, ctx: AppContext, *, project_root: Path) -> None:
        self._ctx = ctx
        self._root = project_root

    def run_holdout(
        self,
        *,
        ingest_limit: int = 80,
        fetch_limit: int = 400,
        n_in: int = 20,
        n_out: int = 5,
        support_n: int = 10,
        seed: int = 42,
        rebuild: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[BaselineScores, Path]:
        fetch = max(fetch_limit, ingest_limit + 50)
        holdout = build_holdout(
            self._ctx.settings.medquad_dataset,
            ingest_limit=ingest_limit,
            fetch_limit=fetch,
            n_in=n_in,
            n_out=n_out,
            seed=seed,
        )
        ingest = IngestAdapter(self._ctx).run(
            source_ids=["medquad"],
            limit=ingest_limit,
            rebuild=rebuild,
        )
        if isinstance(ingest, IngestFailed):
            raise RuntimeError(f"Ingest failed: {ingest.error}")

        backend = self._ctx.ports.backend.value
        scores, details = run_eval(
            holdout,
            self._ctx.ports.retriever,
            self._ctx.llm,
            store=self._ctx.store,
            top_k=self._ctx.settings.top_k,
            support_n=support_n,
            backend=backend,
            on_progress=on_progress,
        )
        out_json = self._root / "data" / "eval" / f"baseline_{backend}.json"
        write_results(out_json, scores, details, holdout)
        return scores, out_json
