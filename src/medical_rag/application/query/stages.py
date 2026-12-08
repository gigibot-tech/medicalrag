from __future__ import annotations

import re
from pathlib import Path

from medical_rag.text_sanitize import excerpt_for_display, sanitize_passage_text
from medical_rag.domain.documents import Citation, RetrievedNode
from medical_rag.domain.ports import LLM

DISCLAIMER = (
    "You are a medical information assistant. "
    "Provide educational information only — not clinical advice, diagnosis, or treatment. "
    "Always say to consult a healthcare professional for personal medical decisions."
)

REWRITE_SYSTEM = (
    "Rewrite the user question into a standalone search query for a medical Q&A database. "
    "Return only the rewritten query, no explanation."
)

ANSWERABILITY_SYSTEM = (
    "You decide if retrieved passages help answer the user question at all. "
    "YES if at least one passage is on-topic and supports even a partial or conditional "
    "educational answer (e.g. an age mention without a full clinical guideline). "
    "NO only if passages are off-topic or unrelated to the question. "
    "Do NOT require definitive medical guidelines or complete certainty. "
    "Reply with exactly YES or NO on the first line, then one short reason."
)

GENERATE_SYSTEM = f"""{DISCLAIMER}

Answer using ONLY the provided context passages.
If the corpus only has a partial or conditional answer, state exactly what it says,
note the limits, and still answer — do not refuse when relevant text is present.
Cite passages as [n] using the passage numbers in the context (e.g. [1], [2]).
Write complete sentences; do not stop mid-phrase.
Be clear and factual; prefer short paragraphs over bullet dumps of empty metadata."""

CONTINUE_SYSTEM = (
    "Continue the previous medical answer from where it was cut off. "
    "Do not repeat text already written. Finish the incomplete sentence first, "
    "then complete the answer. Keep citing passages as [n] when relevant."
)

_YES_NO = re.compile(r"\b(YES|NO)\b", re.IGNORECASE)


def parse_yes_no(raw: str) -> tuple[bool | None, str]:
    """Return (True/False/None, reason). None if the model did not answer."""
    text = (raw or "").strip()
    if not text:
        return None, ""
    first = text.splitlines()[0].strip()
    if first.upper().startswith("YES"):
        reason = text.splitlines()[1].strip() if len(text.splitlines()) > 1 else text
        return True, reason
    if first.upper().startswith("NO"):
        reason = text.splitlines()[1].strip() if len(text.splitlines()) > 1 else text
        return False, reason
    matches = _YES_NO.findall(text)
    if matches:
        last = matches[-1].upper()
        return last == "YES", text[:240]
    return None, text[:240]


def rewrite_query(question: str, llm: LLM) -> str:
    stripped = question.strip()
    # Short standalone questions rarely need rewriting; saves a slow LLM call locally.
    if len(stripped.split()) <= 16 and "?" in stripped:
        return stripped
    rewritten = llm.complete(REWRITE_SYSTEM, stripped, max_tokens=64).strip()
    return rewritten or stripped


def _format_passages(nodes: list[RetrievedNode]) -> str:
    return format_context(nodes)


_STOP = frozenset(
    {
        "what",
        "which",
        "where",
        "when",
        "with",
        "from",
        "that",
        "this",
        "have",
        "does",
        "about",
        "into",
        "than",
        "then",
        "them",
        "they",
        "were",
        "been",
        "being",
        "your",
        "their",
        "there",
        "these",
        "those",
        "according",
        "please",
        "tell",
        "give",
        "some",
        "more",
        "most",
        "such",
        "only",
        "also",
        "just",
        "like",
        "make",
        "many",
        "much",
        "very",
        "will",
        "would",
        "could",
        "should",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z]{4,}", text.lower())
        if t not in _STOP
    }


def query_token_overlap(question: str, nodes: list[RetrievedNode]) -> float:
    """Fraction of content query tokens that appear in any retrieved passage."""
    q = _content_tokens(question)
    if not q:
        return 1.0  # nothing to check
    passage = " ".join((n.text or "").lower() for n in nodes)
    hits = sum(1 for t in q if t in passage)
    return hits / len(q)


def _question_in_passages(question: str, nodes: list[RetrievedNode]) -> bool:
    needle = question.strip().lower()
    if len(needle) < 8:
        return False
    return any(needle in (node.text or "").lower() for node in nodes)


def check_answerability(question: str, nodes: list[RetrievedNode], llm: LLM) -> tuple[bool, str]:
    """Gate: refuse only off-topic hits; allow partial/conditional on-topic passages."""
    if not nodes:
        return False, "No passages retrieved."

    if _question_in_passages(question, nodes):
        return True, "Exact question text appears in retrieved passages."

    overlap = query_token_overlap(question, nodes)
    # Hard refuse when no meaningful query tokens appear (e.g. fibromyalgia → Parkinson).
    if overlap < 0.25:
        missing = sorted(_content_tokens(question))
        return (
            False,
            f"Query terms missing from retrieved passages "
            f"(token_overlap={overlap:.0%}, tokens={missing}).",
        )

    user = f"Question:\n{question}\n\nPassages:\n{_format_passages(nodes)}"
    raw = llm.complete(ANSWERABILITY_SYSTEM, user).strip()
    parsed, reason = parse_yes_no(raw)
    if parsed is True:
        return True, reason or raw

    passage_toks = _content_tokens(" ".join(n.text or "" for n in nodes))
    shared = _content_tokens(question) & passage_toks
    # LLM often over-refuses partial/conditional guidelines (e.g. "may need a statin if over 40").
    strong_shared = {t for t in shared if len(t) >= 5}
    if overlap >= 0.33 or strong_shared:
        return (
            True,
            f"On-topic passages (token_overlap={overlap:.0%}, shared={sorted(shared)}); "
            f"answering with corpus caveats. Gate said: {reason or raw or 'NO'}",
        )
    if parsed is False:
        return False, reason or raw
    return False, reason or raw or "Unparseable gate response."


def _passage_label(meta: dict, fallback_id: str) -> str:
    """Human label for a passage — skip empty type=/focus= noise."""
    parts: list[str] = []
    title = str(meta.get("title") or "").strip()
    path = str(meta.get("path") or "").strip()
    source = str(meta.get("source") or "").strip()
    page = meta.get("page")
    section = str(meta.get("section") or "").strip()
    qtype = str(meta.get("question_type") or "").strip()
    focus = str(meta.get("focus") or "").strip()

    if title:
        parts.append(title)
    elif path:
        parts.append(Path(path).name if "/" in path or "\\" in path else path)
    elif source and source not in {"unknown", "incoming"}:
        parts.append(source)
    elif source:
        parts.append(source)
    else:
        parts.append(fallback_id)

    if page not in (None, "", -1, "-1"):
        parts.append(f"p.{page}")
    if section:
        parts.append(section)
    if qtype:
        parts.append(f"type={qtype}")
    if focus:
        parts.append(f"focus={focus}")
    return " · ".join(parts)


def format_context(nodes: list[RetrievedNode]) -> str:
    blocks: list[str] = []
    for i, node in enumerate(nodes, start=1):
        label = _passage_label(node.metadata, node.id)
        body = sanitize_passage_text(node.text or "")
        if not body:
            continue
        blocks.append(f"[{i}] {label}\n{body}")
    return "\n\n".join(blocks)


def looks_truncated(text: str) -> bool:
    """Heuristic: answer likely hit the token cap mid-sentence."""
    s = (text or "").rstrip()
    if len(s) < 40:
        return False
    if s.endswith(("...", "…")):
        return True
    if s[-1] in ".!?\"'”’)":
        return False
    # Ends on a letter/digit/comma/colon → probably cut off
    if s[-1].isalnum() or s[-1] in ",:;#-":
        return True
    tail = s.split()[-1].lower().strip(".,;:")
    return tail in {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "with",
        "for",
        "by",
        "from",
        "that",
        "than",
        "as",
        "at",
        "on",
        "is",
        "are",
        "was",
        "were",
        "have",
        "has",
        "most",
        "people",
        "patients",
    }


def _meta_int(meta: dict, key: str) -> int | None:
    raw = meta.get(key)
    if raw is None or raw == "" or raw == -1 or raw == "-1":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def citations_from_nodes(nodes: list[RetrievedNode]) -> list[Citation]:
    seen: set[str] = set()
    citations: list[Citation] = []
    for node in nodes:
        meta = node.metadata
        key = f"{meta.get('source', '')}:{meta.get('path', '')}:{meta.get('page', '')}:{node.id}"
        if key in seen:
            continue
        seen.add(key)
        section = str(meta.get("section", ""))
        excerpt = excerpt_for_display(node.text or "", limit=220, section=section)
        if not excerpt:
            continue
        citations.append(
            Citation(
                source=str(meta.get("source", "unknown")),
                question_type=str(meta.get("question_type", "")),
                focus=str(meta.get("focus", "")),
                doc_id=node.id,
                path=str(meta.get("path", "")),
                title=str(meta.get("title", "")),
                page=_meta_int(meta, "page"),
                section=section,
                excerpt=excerpt,
                bbox_json=str(meta.get("bbox_json", "") or ""),
                char_start=_meta_int(meta, "char_start"),
                char_end=_meta_int(meta, "char_end"),
                mime=str(meta.get("mime", "")),
            )
        )
    return citations


def generate_answer(
    question: str,
    nodes: list[RetrievedNode],
    llm: LLM,
    *,
    max_tokens: int = 1024,
    continue_max: int = 2,
) -> str:
    """Generate with a generous token budget; continue if truncated mid-sentence."""
    context = format_context(nodes)
    user = f"Question:\n{question}\n\nContext:\n{context}"
    answer = llm.complete(GENERATE_SYSTEM, user, max_tokens=max_tokens).strip()
    for _ in range(max(0, continue_max)):
        if not looks_truncated(answer):
            break
        cont_user = (
            f"Question:\n{question}\n\nContext:\n{context}\n\n"
            f"Answer so far (cut off):\n{answer}\n\nContinue:"
        )
        # Larger budget on continuation so we can finish.
        cont = llm.complete(
            CONTINUE_SYSTEM,
            cont_user,
            max_tokens=max(max_tokens, 512),
        ).strip()
        if not cont:
            break
        # Avoid duplicating overlapping prefix
        if cont.startswith(answer[-40:]):
            answer = answer + cont[len(answer[-40:]) :]
        else:
            joiner = "" if answer.endswith((" ", "\n")) or cont.startswith((" ", "\n")) else " "
            answer = answer + joiner + cont
        answer = answer.strip()
    return answer
