from medical_rag.application.query.stages import check_answerability
from medical_rag.domain.documents import RetrievedNode


class StubLLM:
    def __init__(self, response: str) -> None:
        self._response = response

    def complete(self, system: str, user: str, **_kwargs) -> str:
        return self._response


def test_answerability_refuse():
    nodes = [
        RetrievedNode(
            id="1",
            text="Unrelated gardening tips.",
            score=0.1,
            metadata={"source": "NIH"},
        )
    ]
    llm = StubLLM("NO\nPassages do not mention the condition.")
    answerable, reason = check_answerability("What is diabetes?", nodes, llm)
    assert answerable is False
    # Lexical gate fires before LLM when query tokens are absent from hits.
    assert "token_overlap" in reason or "Passages" in reason
    assert "diabetes" in reason.lower()


def test_answerability_fallback_when_question_in_passage():
    nodes = [
        RetrievedNode(
            id="medquad:1",
            text="Question: What is diabetes?\n\nAnswer: A metabolic disorder.",
            score=0.9,
            metadata={"source": "NIH"},
        )
    ]
    llm = StubLLM("")
    answerable, reason = check_answerability("What is diabetes?", nodes, llm)
    assert answerable is True
    assert "Exact question" in reason


def test_answerability_yes():
    nodes = [
        RetrievedNode(
            id="1",
            text="Diabetes is a metabolic disorder affecting blood sugar.",
            score=0.9,
            metadata={"source": "NIH"},
        )
    ]
    llm = StubLLM("YES\nPassages define diabetes.")
    answerable, _ = check_answerability("What is diabetes?", nodes, llm)
    assert answerable is True


def test_answerability_allows_partial_statin_guidance():
    """Conditional corpus text should still be answerable (not over-refused)."""
    nodes = [
        RetrievedNode(
            id="niddk#9",
            text=(
                "If you are over 40 years of age, you may need to take a statin "
                "drug for heart health. Ask your health care team."
            ),
            score=0.85,
            metadata={"source": "incoming", "title": "niddk_diabetes_4_steps", "page": 9},
        )
    ]
    # Pedantic gate says NO — overlap override should still allow answering.
    llm = StubLLM(
        "NO\nThe passage is conditional and vague and does not provide a definitive guideline."
    )
    answerable, reason = check_answerability(
        "When should I start taking a statin?", nodes, llm
    )
    assert answerable is True
    assert "overlap" in reason.lower() or "caveat" in reason.lower()
