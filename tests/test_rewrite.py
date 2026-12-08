from medical_rag.application.query.stages import rewrite_query


class StubLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, **_kwargs) -> str:
        self.calls += 1
        return "rewritten query"


def test_rewrite_skips_short_questions():
    llm = StubLLM()
    result = rewrite_query("What is diabetes?", llm)
    assert result == "What is diabetes?"
    assert llm.calls == 0


def test_rewrite_long_question():
    llm = StubLLM()
    long_q = " ".join(["word"] * 20) + "?"
    result = rewrite_query(long_q, llm)
    assert result == "rewritten query"
    assert llm.calls == 1
