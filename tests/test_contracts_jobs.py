"""Unit tests for PrefSum-style contracts + JobHandler wiring."""

from pathlib import Path
from unittest.mock import MagicMock

from medical_rag.contracts import MedicalRagContracts
from medical_rag.domain.documents import AskResult, IngestCompleted, IngestFailed
from medical_rag.jobs.handler import JOB_NAMES, JobHandler, ensure_demo_pdf


def _fake_contracts(*, backend: str = "hybrid") -> MedicalRagContracts:
    ingest = MagicMock()
    ingest.backend = backend
    ingest.store_count = 3
    ingest.run.return_value = IngestCompleted(
        source_ids=["incoming"], documents_indexed=1, chunks_indexed=2
    )
    ingest.ensure_ready.return_value = None
    ingest.watch_once.return_value = None

    query = MagicMock()
    query.ask.return_value = AskResult(
        question="What is coloboma?",
        answer="A gap in eye structures.",
        answerable=True,
        citations=[],
    )

    evaluation = MagicMock()
    context = MagicMock()
    context.settings.incoming_dir = Path("/tmp/medical-rag-incoming")

    return MedicalRagContracts.create(
        root=Path("/tmp/medical-rag"),
        ingest=ingest,
        query=query,
        evaluation=evaluation,
        context=context,
    )


def test_contracts_create_requires_port_attrs():
    contracts = _fake_contracts()
    assert contracts.ingest.backend == "hybrid"
    assert contracts.query.ask("q").answerable is True


def test_contracts_rejects_incomplete_ingest_port():
    import pytest

    with pytest.raises(TypeError, match="ingest port missing"):
        MedicalRagContracts.create(
            root=Path("."),
            ingest=object(),
            query=MagicMock(ask=lambda *a, **k: None),
            evaluation=MagicMock(run_holdout=lambda *a, **k: None),
            context=MagicMock(),
        )


def test_job_handler_ingest_ok():
    handler = JobHandler(_fake_contracts())
    result = handler.ingest(source_ids=["incoming"], rebuild=True)
    assert result.code == 0
    handler.contracts.ingest.run.assert_called_once()


def test_job_handler_ingest_failed():
    contracts = _fake_contracts()
    contracts.ingest.run.return_value = IngestFailed(
        source_ids=["incoming"], error="boom"
    )
    result = JobHandler(contracts).ingest()
    assert result.code == 1
    assert "boom" in result.message


def test_job_handler_ask():
    handler = JobHandler(_fake_contracts())
    result = handler.ask("What is coloboma?")
    assert result.code == 0
    assert result.ask is not None
    assert "gap" in result.ask.answer


def test_job_handler_demo_without_serve(tmp_path):
    contracts = _fake_contracts()
    contracts.context.settings.incoming_dir = tmp_path
    result = JobHandler(contracts).demo(serve=False)
    assert result.code == 0
    assert (tmp_path / "cite_demo.pdf").is_file()
    contracts.ingest.run.assert_called_once()
    contracts.query.ask.assert_called_once()


def test_ensure_demo_pdf_idempotent(tmp_path):
    pdf = ensure_demo_pdf(tmp_path)
    assert pdf.is_file()
    again = ensure_demo_pdf(tmp_path)
    assert again == pdf


def test_job_names_cover_cli():
    assert set(JOB_NAMES) >= {"ingest", "ask", "demo", "eval", "ui"}
