"""Eval holdout sampling + scoring helpers."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from medical_rag.application.ingest.stages import filter_answerable
from medical_rag.application.query.stages import format_context, parse_yes_no
from medical_rag.domain.documents import RawRecord, RetrievedNode
from medical_rag.domain.ports import LLM

SUPPORT_SYSTEM = (
    "You judge whether an answer is supported by the retrieved passages. "
    "Reply with exactly YES or NO on the first line, then one short reason. "
    "YES only if the answer's factual claims appear in the passages."
)


@dataclass(frozen=True)
class EvalExample:
    question: str
    gold_doc_id: str
    in_corpus: bool
    answer: str = ""
    focus: str = ""


@dataclass(frozen=True)
class HoldoutSet:
    ingest_limit: int
    in_corpus: list[EvalExample]
    out_corpus: list[EvalExample]
    seed: int

    @property
    def all_examples(self) -> list[EvalExample]:
        return [*self.in_corpus, *self.out_corpus]


def _row_index(record: RawRecord) -> int:
    return int(record.payload.get("id", 0))


def sample_holdout(
    records: list[RawRecord],
    *,
    ingest_limit: int,
    n_in: int = 20,
    n_out: int = 5,
    seed: int = 42,
) -> HoldoutSet:
    """20 questions from indexed MedQuAD rows + 5 from rows past ingest_limit."""
    kept = filter_answerable(records)
    in_pool = [r for r in kept if _row_index(r) < ingest_limit]
    out_pool = [r for r in kept if _row_index(r) >= ingest_limit]
    if len(in_pool) < n_in:
        raise ValueError(f"Need {n_in} in-corpus rows, got {len(in_pool)}")
    if len(out_pool) < n_out:
        raise ValueError(f"Need {n_out} out-of-corpus rows, got {len(out_pool)}")

    rng = random.Random(seed)
    in_picked = rng.sample(in_pool, n_in)
    out_picked = rng.sample(out_pool, n_out)
    return HoldoutSet(
        ingest_limit=ingest_limit,
        in_corpus=[_to_example(r, in_corpus=True) for r in in_picked],
        out_corpus=[_to_example(r, in_corpus=False) for r in out_picked],
        seed=seed,
    )


def _to_example(record: RawRecord, *, in_corpus: bool) -> EvalExample:
    payload = record.payload
    row_id = str(payload.get("id", ""))
    return EvalExample(
        question=str(payload.get("question", "")).strip(),
        gold_doc_id=f"medquad:{row_id}",
        in_corpus=in_corpus,
        answer=str(payload.get("answer", "")).strip(),
        focus=str(payload.get("focus", "")),
    )


def gold_in_nodes(gold_doc_id: str, nodes: list[RetrievedNode]) -> bool:
    prefix = gold_doc_id + "#"
    for node in nodes:
        if node.id == gold_doc_id or node.id.startswith(prefix):
            return True
    return False


def hit_at_k(hits: list[bool]) -> float:
    if not hits:
        return 0.0
    return sum(1 for h in hits if h) / len(hits)


def accuracy(correct: list[bool]) -> float:
    if not correct:
        return 0.0
    return sum(1 for c in correct if c) / len(correct)


def lexical_support_rate(answer: str, nodes: list[RetrievedNode]) -> float:
    words = set(re.findall(r"[a-z]{4,}", answer.lower()))
    if not words:
        return 0.0
    passage = " ".join((n.text or "").lower() for n in nodes)
    hits = sum(1 for w in words if w in passage)
    return hits / len(words)


def check_supported(
    question: str, answer: str, nodes: list[RetrievedNode], llm: LLM
) -> tuple[bool, str]:
    if not nodes or not answer.strip():
        return False, "Empty answer or passages."
    user = (
        f"Question:\n{question}\n\nAnswer:\n{answer}\n\n"
        f"Passages:\n{format_context(nodes)}"
    )
    raw = llm.complete(SUPPORT_SYSTEM, user).strip()
    parsed, reason = parse_yes_no(raw)
    if parsed is not None:
        return parsed, reason or raw
    overlap = lexical_support_rate(answer, nodes)
    if overlap >= 0.4:
        return True, f"Fallback: lexical overlap {overlap:.0%} with passages."
    return False, reason or raw or f"Unparseable support; lexical overlap {overlap:.0%}."
