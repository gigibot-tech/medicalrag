from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from medical_rag.application.eval.scoring import (
    HoldoutSet,
    accuracy,
    check_supported,
    gold_in_nodes,
    hit_at_k,
    sample_holdout,
)
from medical_rag.application.query.stages import check_answerability, generate_answer
from medical_rag.domain.ports import LLM, Retriever, VectorStore
from medical_rag.infrastructure.sources import MedQuADSource


@dataclass
class BaselineScores:
    ingest_limit: int
    n_in_corpus: int
    n_out_corpus: int
    seed: int
    hit_at_5: float
    answerability_accuracy: float
    in_corpus_yes_rate: float
    out_corpus_no_rate: float
    support_rate: float
    support_n: int
    indexed_chunks: int
    evaluated_at: str
    backend: str = "llamaindex"


def build_holdout(
    dataset_name: str,
    *,
    ingest_limit: int,
    fetch_limit: int,
    n_in: int,
    n_out: int,
    seed: int,
) -> HoldoutSet:
    source = MedQuADSource(dataset_name)
    records = source.fetch(limit=fetch_limit)
    return sample_holdout(
        records,
        ingest_limit=ingest_limit,
        n_in=n_in,
        n_out=n_out,
        seed=seed,
    )


def run_eval(
    holdout: HoldoutSet,
    retriever: Retriever,
    llm: LLM,
    *,
    store: VectorStore | None = None,
    top_k: int = 5,
    support_n: int = 10,
    backend: str = "llamaindex",
    on_progress: Callable[[str], None] | None = None,
) -> tuple[BaselineScores, list[dict]]:
    details: list[dict] = []
    in_hits: list[bool] = []
    ans_correct: list[bool] = []
    in_yes: list[bool] = []
    out_no: list[bool] = []
    support_flags: list[bool] = []

    examples = holdout.all_examples
    for i, example in enumerate(examples, start=1):
        if on_progress:
            on_progress(f"retrieve+gate {i}/{len(examples)}: {example.question[:60]}")
        nodes = retriever.retrieve(example.question, top_k)
        hit = gold_in_nodes(example.gold_doc_id, nodes) if example.in_corpus else False
        if example.in_corpus:
            in_hits.append(hit)

        predicted_yes, reason = check_answerability(example.question, nodes, llm)
        expected_yes = example.in_corpus
        correct = predicted_yes is expected_yes
        ans_correct.append(correct)
        if example.in_corpus:
            in_yes.append(predicted_yes)
        else:
            out_no.append(not predicted_yes)

        row: dict = {
            "question": example.question,
            "gold_doc_id": example.gold_doc_id,
            "in_corpus": example.in_corpus,
            "hit_at_5": hit if example.in_corpus else None,
            "answerable_predicted": predicted_yes,
            "answerability_correct": correct,
            "answerability_reason": reason,
            "retrieved_ids": [n.id for n in nodes],
            "backend": backend,
        }

        do_support = example.in_corpus and len(support_flags) < support_n
        if do_support:
            if on_progress:
                on_progress(f"generate+support {len(support_flags) + 1}/{support_n}")
            answer = generate_answer(example.question, nodes, llm)
            supported, support_reason = check_supported(
                example.question, answer, nodes, llm
            )
            support_flags.append(supported)
            row["generated"] = answer
            row["supported"] = supported
            row["support_reason"] = support_reason

        details.append(row)

    indexed = store.count() if store is not None else 0
    scores = BaselineScores(
        ingest_limit=holdout.ingest_limit,
        n_in_corpus=len(holdout.in_corpus),
        n_out_corpus=len(holdout.out_corpus),
        seed=holdout.seed,
        hit_at_5=round(hit_at_k(in_hits), 4),
        answerability_accuracy=round(accuracy(ans_correct), 4),
        in_corpus_yes_rate=round(accuracy(in_yes), 4),
        out_corpus_no_rate=round(accuracy(out_no), 4),
        support_rate=round(accuracy(support_flags), 4) if support_flags else 0.0,
        support_n=len(support_flags),
        indexed_chunks=indexed,
        evaluated_at=datetime.now(UTC).isoformat(),
        backend=backend,
    )
    return scores, details


def write_results(
    path: Path,
    scores: BaselineScores,
    details: list[dict],
    holdout: HoldoutSet,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scores": asdict(scores),
        "holdout": {
            "in_corpus": [asdict(e) for e in holdout.in_corpus],
            "out_corpus": [asdict(e) for e in holdout.out_corpus],
        },
        "details": details,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
