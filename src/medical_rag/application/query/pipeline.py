"""QueryPipeline — builds ``AskResult`` from a question string.

  question → ensure → rewrite → retrieve → gate
           → (refuse | generate) → cite → AskResult
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from medical_rag.application.ingest.pipeline import EnsureIndexReady
from medical_rag.application.query.stages import (
    check_answerability,
    citations_from_nodes,
    generate_answer,
    looks_truncated,
    query_token_overlap,
    rewrite_query,
)
from medical_rag.domain.documents import (
    AskResult,
    QueryStepName,
    QueryStepTrace,
    RetrievedNode,
)
from medical_rag.domain.ports import LLM, Retriever

_REFUSAL = (
    "I cannot answer confidently from the indexed medical corpus. "
    "Reason: {reason}\n\n"
    "Closest sources are listed below. Consult a healthcare professional "
    "for personal medical advice."
)


def conversations_dir(data_dir: Path) -> Path:
    path = data_dir / "conversations"
    path.mkdir(parents=True, exist_ok=True)
    return path


def log_ask(
    data_dir: Path,
    result: AskResult,
    *,
    backend: str = "",
    extra: dict[str, Any] | None = None,
) -> Path:
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    path = conversations_dir(data_dir) / f"{day}.jsonl"
    row: dict[str, Any] = {
        "ts": datetime.now(UTC).isoformat(),
        "backend": backend,
        "question": result.question,
        "rewritten_query": result.rewritten_query,
        "answerable": result.answerable,
        "answer": result.answer,
        "citations": [
            {
                "title": c.title,
                "source": c.source,
                "path": c.path,
                "page": c.page,
                "section": c.section,
                "excerpt": c.excerpt,
                "doc_id": c.doc_id,
            }
            for c in result.citations
        ],
        "retrieved_ids": [n.id for n in result.retrieved],
        "trace": [
            {
                "name": s.name.value,
                "detail": s.detail,
                "duration_ms": s.duration_ms,
                "ok": s.ok,
            }
            for s in result.trace
        ],
    }
    if extra:
        row.update(extra)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]{4,}", text.lower())


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 1)


def _hit_summary(nodes: list[RetrievedNode], *, n: int = 3) -> str:
    if not nodes:
        return "hits=[]"
    return "hits=[" + ", ".join(f"{x.id}:{x.score:.3f}" for x in nodes[:n]) + "]"


class QueryPipeline:
    """One ``run(question)`` → ``AskResult``. Handler/UI only call this (via the query port)."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        ensure: EnsureIndexReady,
        *,
        top_k: int = 5,
        retriever_label: str = "",
        generate_max_tokens: int = 1024,
        generate_continue_max: int = 2,
        data_dir: Path | None = None,
        backend: str = "",
        log_conversations: bool = True,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._ensure = ensure
        self._top_k = top_k
        self._retriever_label = retriever_label or type(retriever).__name__
        self._generate_max_tokens = generate_max_tokens
        self._generate_continue_max = generate_continue_max
        self._data_dir = data_dir
        self._backend = backend
        self._log_conversations = log_conversations

    def run(self, question: str, *, limit: int | None = None) -> AskResult:
        trace: list[QueryStepTrace] = []

        # 1) warm index
        t0 = time.perf_counter()
        self._ensure.run(limit=limit, check_fingerprint=False)
        trace.append(QueryStepTrace(QueryStepName.ENSURE, f"index warm (limit={limit!r})", _ms(t0)))

        # 2) rewrite for search (short ? questions stay as-is)
        t0 = time.perf_counter()
        search = rewrite_query(question, self._llm)
        trace.append(QueryStepTrace(QueryStepName.REWRITE, f"rewritten={search!r}", _ms(t0)))

        # 3) retrieve chunks
        t0 = time.perf_counter()
        nodes = self._retriever.retrieve(search, self._top_k)
        overlap = query_token_overlap(question, nodes)
        trace.append(
            QueryStepTrace(
                QueryStepName.RETRIEVE,
                (
                    f"retriever={self._retriever_label} top_k={self._top_k} "
                    f"hits={len(nodes)} token_overlap={overlap:.0%} "
                    f"query_tokens_in_hits={overlap > 0.0} "
                    f"tokens={_tokens(question)[:8]} {_hit_summary(nodes)}"
                ),
                _ms(t0),
                ok=bool(nodes),
            )
        )

        # 4) gate
        t0 = time.perf_counter()
        ok, reason = check_answerability(question, nodes, self._llm)
        trace.append(
            QueryStepTrace(
                QueryStepName.ANSWERABILITY,
                f"answerable={ok} reason={reason}",
                _ms(t0),
                ok=ok,
            )
        )

        # 5–6) refuse or generate, then cite
        if not ok:
            t0 = time.perf_counter()
            cites = citations_from_nodes(nodes)
            trace.append(
                QueryStepTrace(QueryStepName.CITE, f"citations={len(cites)} (refused)", _ms(t0))
            )
            result = AskResult(
                question=question,
                answer=_REFUSAL.format(reason=reason),
                answerable=False,
                citations=cites,
                retrieved=nodes,
                rewritten_query=search,
                trace=trace,
            )
        else:
            t0 = time.perf_counter()
            answer = generate_answer(
                question,
                nodes,
                self._llm,
                max_tokens=self._generate_max_tokens,
                continue_max=self._generate_continue_max,
            )
            truncated = looks_truncated(answer)
            trace.append(
                QueryStepTrace(
                    QueryStepName.GENERATE,
                    (
                        f"answer_chars={len(answer)} max_tokens={self._generate_max_tokens} "
                        f"still_truncated={truncated}"
                    ),
                    _ms(t0),
                    ok=not truncated,
                )
            )
            t0 = time.perf_counter()
            cites = citations_from_nodes(nodes)
            trace.append(QueryStepTrace(QueryStepName.CITE, f"citations={len(cites)}", _ms(t0)))
            result = AskResult(
                question=question,
                answer=answer,
                answerable=True,
                citations=cites,
                retrieved=nodes,
                rewritten_query=search,
                trace=trace,
            )

        if self._log_conversations and self._data_dir is not None:
            try:
                log_ask(self._data_dir, result, backend=self._backend)
            except OSError:
                pass
        return result
