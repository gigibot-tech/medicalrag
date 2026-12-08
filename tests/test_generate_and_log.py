from pathlib import Path

from medical_rag.application.query.conversation_log import log_ask
from medical_rag.application.query.stages import (
    format_context,
    generate_answer,
    looks_truncated,
)
from medical_rag.domain.documents import AskResult, RetrievedNode


def test_format_context_skips_empty_type_focus():
    nodes = [
        RetrievedNode(
            id="x#1",
            text="Parkinson pathology text.",
            score=0.9,
            metadata={
                "source": "incoming",
                "title": "ninds_parkinsons",
                "page": 5,
                "question_type": "",
                "focus": "",
            },
        )
    ]
    ctx = format_context(nodes)
    assert "type=" not in ctx
    assert "focus=" not in ctx
    assert "[1] ninds_parkinsons · p.5" in ctx
    assert "Parkinson pathology" in ctx


def test_looks_truncated_mid_sentence():
    assert looks_truncated(
        'The only explicit study result mentioned is in [5]: "Studies have shown that most people with'
    )
    assert not looks_truncated("Parkinson disease affects movement. Consult a clinician.")


class ContLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, *, max_tokens: int | None = None) -> str:
        self.calls += 1
        if self.calls == 1:
            return 'Studies have shown that most people with'
        return " Parkinson's have lost dopamine cells in the substantia nigra."


def test_generate_continues_when_truncated():
    nodes = [
        RetrievedNode(
            id="1",
            text="Studies have shown that most people with Parkinson's have lost 60 to 80 percent.",
            score=1.0,
            metadata={"title": "ninds", "page": 5, "source": "incoming"},
        )
    ]
    llm = ContLLM()
    answer = generate_answer("What about studies?", nodes, llm, max_tokens=128, continue_max=2)
    assert llm.calls >= 2
    assert "dopamine" in answer.lower() or "Parkinson" in answer


def test_log_ask_jsonl(tmp_path: Path):
    result = AskResult(
        question="What is Parkinson?",
        answer="A movement disorder.",
        answerable=True,
        rewritten_query="What is Parkinson?",
    )
    path = log_ask(tmp_path, result, backend="hybrid")
    assert path.exists()
    line = path.read_text(encoding="utf-8").strip()
    assert "What is Parkinson?" in line
    assert "hybrid" in line
