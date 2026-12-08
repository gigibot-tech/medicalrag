from medical_rag.application.eval.dataset import sample_holdout
from medical_rag.application.eval.report import upsert_feature_baseline
from medical_rag.application.eval.run import BaselineScores
from medical_rag.application.eval.scoring import accuracy, gold_in_nodes, hit_at_k
from medical_rag.application.query.stages import parse_yes_no
from medical_rag.domain.documents import RawRecord, RetrievedNode


def _rec(i: int, question: str, answer: str) -> RawRecord:
    return RawRecord(
        source_id="medquad",
        payload={"id": str(i), "question": question, "answer": answer},
    )


def test_sample_holdout_splits_on_ingest_limit():
    records = [_rec(i, f"Q{i}?", f"A{i}") for i in range(40)]
    holdout = sample_holdout(records, ingest_limit=20, n_in=5, n_out=3, seed=42)
    assert len(holdout.in_corpus) == 5
    assert len(holdout.out_corpus) == 3
    assert all(int(e.gold_doc_id.split(":")[1]) < 20 for e in holdout.in_corpus)
    assert all(int(e.gold_doc_id.split(":")[1]) >= 20 for e in holdout.out_corpus)


def test_sample_holdout_is_deterministic():
    records = [_rec(i, f"Q{i}?", f"A{i}") for i in range(40)]
    a = sample_holdout(records, ingest_limit=20, n_in=5, n_out=2, seed=7)
    b = sample_holdout(records, ingest_limit=20, n_in=5, n_out=2, seed=7)
    assert [e.gold_doc_id for e in a.in_corpus] == [e.gold_doc_id for e in b.in_corpus]


def test_gold_in_nodes_matches_chunks():
    nodes = [
        RetrievedNode(id="medquad:3#0", text="x", score=1.0, metadata={}),
        RetrievedNode(id="medquad:9", text="y", score=0.5, metadata={}),
    ]
    assert gold_in_nodes("medquad:3", nodes) is True
    assert gold_in_nodes("medquad:9", nodes) is True
    assert gold_in_nodes("medquad:1", nodes) is False


def test_hit_at_k_and_accuracy():
    assert hit_at_k([True, True, False, True]) == 0.75
    assert accuracy([True, False]) == 0.5


def test_lexical_support_rate():
    from medical_rag.application.eval.scoring import lexical_support_rate

    nodes = [RetrievedNode(id="1", text="Diabetes is a metabolic disorder.", score=1.0, metadata={})]
    assert lexical_support_rate("Diabetes is a metabolic disorder affecting sugar.", nodes) >= 0.4
    assert lexical_support_rate("The moon is made of cheese.", nodes) < 0.4


def test_parse_yes_no():
    assert parse_yes_no("YES\nPassages define it.")[0] is True
    assert parse_yes_no("NO\nUnrelated.")[0] is False
    assert parse_yes_no("")[0] is None
    assert parse_yes_no("Thinking...\nYES")[0] is True


def test_upsert_feature_baseline(tmp_path):
    path = tmp_path / "feat.md"
    path.write_text("# Local medical RAG\n\nHello.\n", encoding="utf-8")
    scores = BaselineScores(
        ingest_limit=80,
        n_in_corpus=20,
        n_out_corpus=5,
        seed=42,
        hit_at_5=0.85,
        answerability_accuracy=0.8,
        in_corpus_yes_rate=0.9,
        out_corpus_no_rate=0.4,
        support_rate=0.7,
        support_n=10,
        indexed_chunks=90,
        evaluated_at="2026-08-29T00:00:00+00:00",
    )
    upsert_feature_baseline(path, scores)
    text = path.read_text(encoding="utf-8")
    assert "85.00%" in text
    upsert_feature_baseline(path, scores)
    assert text.count("## Baseline eval") == 1
