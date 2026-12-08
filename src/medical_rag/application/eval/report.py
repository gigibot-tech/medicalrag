from __future__ import annotations

import json
from pathlib import Path

from medical_rag.application.eval.run import BaselineScores

_MARKER_START = "<!-- baseline-eval:start -->"
_MARKER_END = "<!-- baseline-eval:end -->"
_COMPARE_START = "<!-- backend-compare:start -->"
_COMPARE_END = "<!-- backend-compare:end -->"


def render_baseline_section(scores: BaselineScores) -> str:
    return f"""{_MARKER_START}
## Baseline eval (MedQuAD holdout)

Protocol:

- Backend: `{scores.backend}`
- Index first `{scores.ingest_limit}` MedQuAD rows (answer-bearing kept).
- **In-corpus:** {scores.n_in_corpus} questions sampled from indexed rows (seed `{scores.seed}`).
- **Out-of-corpus:** {scores.n_out_corpus} questions from rows past the ingest limit (answers not in the index).
- Retrieval: query = original MedQuAD question, `top_k=5`. Hit if gold `medquad:{{row}}` (or a chunk `medquad:{{row}}#n`) is in the top 5.
- Answerability: gate should be YES on in-corpus, NO on out-of-corpus.
- Support: LLM judge on up to 10 generated in-corpus answers (claims appear in retrieved passages).

| Metric | Score | N |
|--------|-------|---|
| **hit@5** (in-corpus) | **{scores.hit_at_5:.2%}** | {scores.n_in_corpus} |
| **answerability accuracy** | **{scores.answerability_accuracy:.2%}** | {scores.n_in_corpus + scores.n_out_corpus} |
| in-corpus YES rate | {scores.in_corpus_yes_rate:.2%} | {scores.n_in_corpus} |
| out-of-corpus NO rate | {scores.out_corpus_no_rate:.2%} | {scores.n_out_corpus} |
| **support rate** (generated answers grounded) | **{scores.support_rate:.2%}** | {scores.support_n} |

Indexed chunks: {scores.indexed_chunks}. Evaluated at `{scores.evaluated_at}`.

Raw JSON: `data/eval/baseline_{scores.backend}.json`.

Re-run:

```bash
DATA_DIR=./data/eval uv run medical-rag eval --backend {scores.backend} --ingest-limit {scores.ingest_limit}
```
{_MARKER_END}
"""


def upsert_feature_baseline(feature_path: Path, scores: BaselineScores) -> None:
    section = render_baseline_section(scores).rstrip() + "\n"
    text = feature_path.read_text(encoding="utf-8")
    if _MARKER_START in text and _MARKER_END in text:
        before, rest = text.split(_MARKER_START, 1)
        _, after = rest.split(_MARKER_END, 1)
        feature_path.write_text(before + section + after.lstrip("\n"), encoding="utf-8")
        return
    feature_path.write_text(text.rstrip() + "\n\n" + section, encoding="utf-8")


def render_backend_compare(rows: list[BaselineScores]) -> str:
    lines = [
        _COMPARE_START,
        "## Backend comparison (same MedQuAD holdout)",
        "",
        "| Backend | hit@5 | answerability | support | chunks |",
        "|---------|-------|---------------|---------|--------|",
    ]
    for s in rows:
        lines.append(
            f"| `{s.backend}` | {s.hit_at_5:.2%} | {s.answerability_accuracy:.2%} | "
            f"{s.support_rate:.2%} (n={s.support_n}) | {s.indexed_chunks} |"
        )
    lines.extend(
        [
            "",
            "Backends: `llamaindex` (SentenceSplitter + dense), "
            "`openrag_blocks` (Docling parse + dense/BM25 hybrid), "
            "`hybrid` (Docling + LlamaIndex chunk/retrieve).",
            "",
            _COMPARE_END,
            "",
        ]
    )
    return "\n".join(lines)


def upsert_backend_compare(feature_path: Path, rows: list[BaselineScores]) -> None:
    section = render_backend_compare(rows)
    text = feature_path.read_text(encoding="utf-8")
    if _COMPARE_START in text and _COMPARE_END in text:
        before, rest = text.split(_COMPARE_START, 1)
        _, after = rest.split(_COMPARE_END, 1)
        feature_path.write_text(before + section + after.lstrip("\n"), encoding="utf-8")
        return
    feature_path.write_text(text.rstrip() + "\n\n" + section, encoding="utf-8")


def write_compare_json(path: Path, rows: list[BaselineScores]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([s.__dict__ for s in rows], indent=2),
        encoding="utf-8",
    )
