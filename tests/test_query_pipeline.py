from medical_rag.application.query.pipeline import QueryPipeline
from medical_rag.application.query.stages import check_answerability, query_token_overlap
from medical_rag.domain.documents import QueryStepName, RetrievedNode


class FakeLLM:
    def complete(self, system: str, user: str, *, max_tokens: int | None = None) -> str:
        # Eager YES — gate must still refuse on zero token overlap.
        return "YES\nPassages look medical."


class FakeEnsure:
    def run(self, limit=None, check_fingerprint=False) -> None:
        return None


class FakeRetriever:
    def __init__(self, nodes: list[RetrievedNode]) -> None:
        self._nodes = nodes

    def retrieve(self, query: str, top_k: int) -> list[RetrievedNode]:
        return self._nodes[:top_k]


def _parkinson_nodes() -> list[RetrievedNode]:
    return [
        RetrievedNode(
            id="ninds#24",
            text="Medications to Treat the Motor Symptoms of Parkinson's Disease. Deep brain stimulation.",
            score=0.9,
            metadata={"source": "incoming", "title": "ninds_parkinsons", "page": 24},
        ),
        RetrievedNode(
            id="ninds#33",
            text="NINDS conducts clinical studies on Parkinson's disease at the NIH research campus.",
            score=0.8,
            metadata={"source": "incoming", "title": "ninds_parkinsons", "page": 33},
        ),
    ]


def test_token_overlap_fibromyalgia_vs_parkinson():
    nodes = _parkinson_nodes()
    assert query_token_overlap("fibromyalgia", nodes) == 0.0
    assert query_token_overlap("Parkinson disease symptoms", nodes) >= 0.25


def test_gate_refuses_when_query_tokens_missing():
    nodes = _parkinson_nodes()
    ok, reason = check_answerability("What is fibromyalgia?", nodes, FakeLLM())
    assert ok is False
    assert "token_overlap" in reason or "missing" in reason.lower()


def test_query_pipeline_trace_ordered_and_refuses():
    pipeline = QueryPipeline(
        FakeRetriever(_parkinson_nodes()),
        FakeLLM(),
        FakeEnsure(),
        top_k=5,
        retriever_label="FakeRetriever",
    )
    result = pipeline.run("What is fibromyalgia?")
    assert result.answerable is False
    assert result.rewritten_query  # at least original / rewritten set
    names = [s.name for s in result.trace]
    assert names[0] is QueryStepName.ENSURE
    assert QueryStepName.REWRITE in names
    assert QueryStepName.RETRIEVE in names
    assert QueryStepName.ANSWERABILITY in names
    assert QueryStepName.CITE in names
    retrieve = next(s for s in result.trace if s.name is QueryStepName.RETRIEVE)
    assert "token_overlap=0%" in retrieve.detail or "query_tokens_in_hits=False" in retrieve.detail
    gate = next(s for s in result.trace if s.name is QueryStepName.ANSWERABILITY)
    assert gate.ok is False

