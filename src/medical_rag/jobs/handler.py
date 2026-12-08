"""JobHandler — PrefSum-style jobs facade over MedicalRagContracts.

CLI and UI call these jobs; ports do the work. Job names match CLI subcommands.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from medical_rag.contracts import MedicalRagContracts
from medical_rag.domain.documents import AskResult, IngestFailed

JOB_NAMES = ("ingest", "ask", "chat", "watch", "ui", "demo", "eval")

# tev1 / some local tags lack chat; demos default to a chat-capable Granite.
_DEMO_LLM_DEFAULT = "granite4.2:8b"


@dataclass
class JobResult:
    """CLI exit wrapper. For ask, ``.ask`` is the ``AskResult`` from ``QueryPipeline``."""

    code: int = 0
    message: str = ""
    ask: AskResult | None = None


def _print_ask(ask_result: AskResult) -> None:
    print(f"\nQ: {ask_result.question}\n")
    if ask_result.rewritten_query and ask_result.rewritten_query != ask_result.question:
        print(f"(rewritten) {ask_result.rewritten_query}\n")
    print(ask_result.answer)
    if ask_result.citations:
        print("\nSources:")
        for cite in ask_result.citations:
            parts = [cite.title or cite.source]
            if cite.page is not None:
                parts.append(f"p.{cite.page}")
            if cite.section:
                parts.append(cite.section)
            if cite.focus:
                parts.append(f"focus={cite.focus}")
            if cite.path:
                parts.append(cite.path)
            print(f"  - {' | '.join(parts)}")
            if cite.excerpt:
                print(f"    “{cite.excerpt}”")
    if ask_result.trace:
        print("\nQueryPipeline trace:")
        for step in ask_result.trace:
            flag = "ok" if step.ok else "fail"
            print(f"  [{flag}] {step.name.value} ({step.duration_ms}ms) — {step.detail}")


def ensure_demo_pdf(incoming: Path) -> Path:
    """Minimal one-page PDF with readable text (Helvetica)."""
    incoming.mkdir(parents=True, exist_ok=True)
    pdf = incoming / "cite_demo.pdf"
    if pdf.exists() and pdf.stat().st_size > 100:
        return pdf
    pdf.write_bytes(
        b"""%PDF-1.4
1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj
2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj
3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources<< /Font<< /F1 5 0 R >> >> >>endobj
4 0 obj<< /Length 68 >>stream
BT /F1 12 Tf 72 720 Td (Coloboma is a gap in eye structures.) Tj ET
endstream
endobj
5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000266 00000 n 
0000000386 00000 n 
trailer<< /Size 6 /Root 1 0 R >>
startxref
465
%%EOF
"""
    )
    return pdf


class JobHandler:
    """DI-wired jobs: ingest / ask / demo / eval (+ chat / watch / ui)."""

    def __init__(self, contracts: MedicalRagContracts) -> None:
        self.contracts = contracts

    # ------------------------------------------------------------------ ingest
    def ingest(
        self,
        *,
        source_ids: list[str] | None = None,
        limit: int | None = None,
        rebuild: bool = False,
    ) -> JobResult:
        print(f"Backend: {self.contracts.ingest.backend}")
        result = self.contracts.ingest.run(
            source_ids=source_ids,
            limit=limit,
            rebuild=rebuild,
        )
        if isinstance(result, IngestFailed):
            msg = f"Ingest failed: {result.error}"
            print(msg, file=sys.stderr)
            return JobResult(code=1, message=msg)
        msg = (
            f"Ingest complete: {result.documents_indexed} docs, "
            f"{result.chunks_indexed} chunks (skipped={result.skipped})"
        )
        print(msg)
        return JobResult(message=msg)

    # --------------------------------------------------------------------- ask
    def ask(self, question: str, *, limit: int | None = None) -> JobResult:
        """Print + wrap ``QueryPipeline.run`` (does not generate the answer)."""
        ask_result = self.contracts.query.ask(question, limit=limit)
        _print_ask(ask_result)
        return JobResult(ask=ask_result)

    # -------------------------------------------------------------------- chat
    def chat(self, *, limit: int | None = None) -> JobResult:
        backend = self.contracts.ingest.backend
        print(f"Medical RAG chat [{backend}] (Ctrl+C to exit). Not clinical advice.\n")
        while True:
            try:
                question = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                break
            result = self.contracts.query.ask(question, limit=limit)
            _print_ask(result)
            print()
        return JobResult()

    # ------------------------------------------------------------------- watch
    def watch(self, *, limit: int | None = None, interval: float = 2.0) -> JobResult:
        self.contracts.ingest.ensure_ready(limit=limit, check_fingerprint=True)
        incoming = self.contracts.settings.incoming_dir
        backend = self.contracts.ingest.backend
        print(f"Watching {incoming} [{backend}] (Ctrl+C to stop)...")
        try:
            while True:
                result = self.contracts.ingest.watch_once()
                if result is not None:
                    if isinstance(result, IngestFailed):
                        print(f"Ingest failed: {result.error}", file=sys.stderr)
                    else:
                        print(
                            f"Ingested incoming: {result.documents_indexed} docs, "
                            f"{result.chunks_indexed} chunks"
                        )
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nStopped.")
        return JobResult()

    # ---------------------------------------------------------------------- ui
    def ui(self, *, host: str = "127.0.0.1", port: int = 8130) -> JobResult:
        os.environ.setdefault("UI_HOST", host)
        os.environ.setdefault("UI_PORT", str(port))
        from medical_rag.presentation.ui import serve_ui

        serve_ui(self.contracts, host=host, port=port)
        return JobResult()

    # -------------------------------------------------------------------- demo
    def demo(
        self,
        *,
        question: str = "What is coloboma?",
        host: str = "127.0.0.1",
        port: int = 8130,
        serve: bool = True,
    ) -> JobResult:
        """One-shot: sample PDF → ingest → ask → optional UI."""
        backend = self.contracts.ingest.backend
        pdf = ensure_demo_pdf(self.contracts.settings.incoming_dir)
        print(f"Backend: {backend}")
        print(f"Sample PDF: {pdf}")
        if not os.environ.get("LLM_MODEL"):
            # Prefer chat-capable model when caller did not set one.
            print(f"(demo LLM hint: set LLM_MODEL={_DEMO_LLM_DEFAULT} if chat fails)")

        ingest = self.contracts.ingest.run(source_ids=["incoming"], rebuild=True)
        if isinstance(ingest, IngestFailed):
            msg = f"Ingest failed: {ingest.error}"
            print(msg, file=sys.stderr)
            return JobResult(code=1, message=msg)
        print(
            f"Ingested: {ingest.documents_indexed} docs, {ingest.chunks_indexed} chunks "
            f"(store={self.contracts.ingest.store_count})"
        )

        ask_result: AskResult | None = None
        try:
            ask_result = self.contracts.query.ask(question)
            _print_ask(ask_result)
            if ask_result.citations:
                print("\nOpen citation viewer after UI starts, e.g.:")
                from medical_rag.presentation.paths import path_for_viewer

                incoming = self.contracts.settings.incoming_dir
                for cite in ask_result.citations:
                    if cite.path and (cite.mime == "pdf" or cite.path.lower().endswith(".pdf")):
                        page = cite.page or 1
                        rel = path_for_viewer(incoming, cite.path)
                        print(f"  http://{host}:{port}/viewer?path={rel}&page={page}")
        except Exception as exc:  # noqa: BLE001 — still serve UI if LLM is down
            print(f"Ask failed (UI will still start): {exc}", file=sys.stderr)

        if not serve:
            return JobResult(ask=ask_result)

        os.environ.setdefault("UI_HOST", host)
        os.environ.setdefault("UI_PORT", str(port))
        print(f"\nStarting UI → http://{host}:{port}/ui")
        from medical_rag.presentation.ui import serve_ui

        serve_ui(self.contracts, host=host, port=port)
        return JobResult(ask=ask_result)

    # -------------------------------------------------------------------- eval
    def eval(
        self,
        *,
        backends: list[str] | None = None,
        ingest_limit: int = 80,
        fetch_limit: int = 400,
        n_in: int = 20,
        n_out: int = 5,
        support_n: int = 10,
        seed: int = 42,
        rebuild: bool = False,
        write_feature: bool = True,
        build_contracts_fn=None,
    ) -> JobResult:
        """Eval one or more backends; ``build_contracts_fn`` rebuilds per backend."""
        from medical_rag.application.eval.report import (
            upsert_backend_compare,
            upsert_feature_baseline,
            write_compare_json,
        )

        names = backends or [self.contracts.ingest.backend]
        feature = self.contracts.root / "features" / "local-medical-rag.md"
        all_scores = []

        for backend in names:
            if build_contracts_fn is not None and backend != self.contracts.ingest.backend:
                contracts = build_contracts_fn(backend=backend)
            else:
                contracts = self.contracts

            print(
                f"\n=== backend={backend} ===\n"
                f"Building holdout (ingest_limit={ingest_limit}, "
                f"in={n_in}, out={n_out})..."
            )
            print(f"Ensuring index for first {ingest_limit} MedQuAD rows...")
            try:
                scores, out_json = contracts.evaluation.run_holdout(
                    ingest_limit=ingest_limit,
                    fetch_limit=fetch_limit,
                    n_in=n_in,
                    n_out=n_out,
                    support_n=support_n,
                    seed=seed,
                    rebuild=rebuild,
                    on_progress=lambda msg: print(msg, flush=True),
                )
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
                return JobResult(code=1, message=str(exc))

            all_scores.append(scores)
            if write_feature and len(names) == 1:
                upsert_feature_baseline(feature, scores)

            print("\nBaseline")
            print(f"  backend:                {backend}")
            print(f"  hit@5:                  {scores.hit_at_5:.2%}")
            print(f"  answerability accuracy: {scores.answerability_accuracy:.2%}")
            print(f"  support rate:           {scores.support_rate:.2%} (n={scores.support_n})")
            print(f"Wrote {out_json}")

        if len(all_scores) > 1 and write_feature:
            upsert_backend_compare(feature, all_scores)
            write_compare_json(
                self.contracts.root / "data" / "eval" / "backend_compare.json",
                all_scores,
            )
            print(f"Updated comparison in {feature}")
        elif write_feature and len(names) == 1:
            print(f"Updated {feature}")
        return JobResult()
