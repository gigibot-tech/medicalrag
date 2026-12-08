"""Minimal FastAPI UI — ask + PDF source viewer with page provenance.

Prefer ``presentation.ui.create_ui(contracts)`` from the composition root.
``create_app`` accepts MedicalRagContracts or legacy AppContext.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from medical_rag.bootstrap import build_contracts
from medical_rag.context import AppContext
from medical_rag.contracts import MedicalRagContracts
from medical_rag.presentation.paths import SourcePathError, path_for_viewer, safe_incoming_path

_STATIC = Path(__file__).resolve().parent / "static"


class AskBody(BaseModel):
    question: str = Field(min_length=1)


def _citation_dict(c, *, incoming_dir: Path) -> dict:
    viewer = None
    source_path = c.path
    if c.path and (c.mime == "pdf" or str(c.path).lower().endswith(".pdf")):
        try:
            source_path = path_for_viewer(incoming_dir, c.path)
        except Exception:
            source_path = Path(c.path).name
        q = f"path={quote(source_path, safe='')}"
        if c.page:
            q += f"&page={c.page}"
        if c.bbox_json:
            q += f"&bbox={quote(c.bbox_json, safe='')}"
        viewer = f"/viewer?{q}"
    return {
        "source": c.source,
        "question_type": c.question_type,
        "focus": c.focus,
        "doc_id": c.doc_id,
        "path": source_path,
        "title": c.title,
        "page": c.page,
        "section": c.section,
        "excerpt": c.excerpt,
        "bbox_json": c.bbox_json,
        "char_start": c.char_start,
        "char_end": c.char_end,
        "mime": c.mime,
        "viewer_url": viewer,
    }


def _resolve_contracts(
    handle: MedicalRagContracts | AppContext | None,
) -> MedicalRagContracts:
    if handle is None:
        return build_contracts()
    if isinstance(handle, MedicalRagContracts):
        return handle
    # Legacy AppContext — wrap without re-wiring infra
    from medical_rag.bootstrap import project_root
    from medical_rag.jobs.adapters import EvalAdapter, IngestAdapter, QueryAdapter

    root = project_root()
    return MedicalRagContracts.create(
        root=root,
        ingest=IngestAdapter(handle),
        query=QueryAdapter(handle),
        evaluation=EvalAdapter(handle, project_root=root),
        context=handle,
    )


def create_app(handle: MedicalRagContracts | AppContext | None = None) -> FastAPI:
    contracts = _resolve_contracts(handle)
    app_ctx = contracts.context
    app = FastAPI(title="Medical RAG", version="0.1.0")
    app.state.contracts = contracts
    app.state.ctx = app_ctx
    incoming = app_ctx.settings.incoming_dir

    @app.get("/health")
    def health() -> dict:
        return {
            "ok": True,
            "chunks": contracts.ingest.store_count,
            "backend": contracts.ingest.backend,
        }

    @app.post("/api/ask")
    def api_ask(body: AskBody) -> dict:
        # Same as CLI: query port → QueryPipeline.run → AskResult
        try:
            ask_result = contracts.query.ask(body.question.strip())
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "question": ask_result.question,
            "answer": ask_result.answer,
            "answerable": ask_result.answerable,
            "rewritten_query": ask_result.rewritten_query,
            "citations": [
                _citation_dict(c, incoming_dir=incoming) for c in ask_result.citations
            ],
            "trace": [
                {
                    "name": step.name.value,
                    "detail": step.detail,
                    "duration_ms": step.duration_ms,
                    "ok": step.ok,
                }
                for step in ask_result.trace
            ],
        }

    @app.get("/api/source")
    def api_source(path: str = Query(..., min_length=1)) -> FileResponse:
        try:
            file_path = safe_incoming_path(app_ctx.settings.incoming_dir, path)
        except SourcePathError as exc:
            code = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc
        media = "application/pdf" if file_path.suffix.lower() == ".pdf" else "application/octet-stream"
        return FileResponse(
            file_path,
            media_type=media,
            filename=file_path.name,
            content_disposition_type="inline",
        )

    @app.get("/viewer")
    def viewer() -> FileResponse:
        return FileResponse(_STATIC / "viewer.html")

    app.mount("/ui/static", StaticFiles(directory=_STATIC), name="static")

    @app.get("/ui")
    def ui() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    @app.get("/")
    def root() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    return app


def main() -> None:
    import os

    import uvicorn

    host = os.environ.get("UI_HOST", "127.0.0.1")
    port = int(os.environ.get("UI_PORT", "8130"))
    print(f"Medical RAG UI: http://{host}:{port}/ui")
    print(f"Health:         http://{host}:{port}/health")
    uvicorn.run(
        "medical_rag.presentation.ui:create_ui",
        factory=True,
        host=host,
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    main()
