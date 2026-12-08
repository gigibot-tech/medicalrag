"""Clean Docling/PDF OCR noise (TOC leaders, table pipes, spaced junk)."""

from __future__ import annotations

import re

_TOC_SECTION = re.compile(r"table\s+of\s+contents", re.I)
_DOT_LEADERS = re.compile(r"(?:\s*\.\s*){3,}|\.{2,}")
_PIPE_ROW = re.compile(r"\|[\s\-:|]*\|")
_PAGE_EQ = re.compile(r"\b\d+\s*=\s*\d+\b")
_MULTI_SPACE = re.compile(r"[ \t\u00a0]+")
_MULTI_NL = re.compile(r"\n{3,}")


def is_toc_section(section: str) -> bool:
    return bool(_TOC_SECTION.search(section or ""))


def sanitize_passage_text(text: str) -> str:
    """Make PDF/Docling chunks readable for LLM context and UI excerpts."""
    if not text:
        return ""
    t = text.replace("\u00a0", " ")
    t = _PIPE_ROW.sub(" ", t)
    t = t.replace("|", " ")
    t = _DOT_LEADERS.sub(" ", t)
    t = _PAGE_EQ.sub(" ", t)
    # "7. ........... What genes" → keep the question part
    t = re.sub(r"(?<=\d)\s*\.+\s+", ". ", t)
    t = _MULTI_SPACE.sub(" ", t)
    t = _MULTI_NL.sub("\n\n", t)

    kept: list[str] = []
    for raw_line in t.splitlines():
        line = raw_line.strip(" -•\t")
        if not line:
            continue
        letters = sum(ch.isalpha() for ch in line)
        if len(line) >= 12 and letters / max(len(line), 1) < 0.4:
            # Mostly punctuation / digits (TOC residue)
            continue
        if _TOC_SECTION.search(line) and letters < 40:
            continue
        kept.append(line)

    out = "\n".join(kept).strip()
    out = _MULTI_SPACE.sub(" ", out)
    return out.strip(" ·,-")


def excerpt_for_display(text: str, *, limit: int = 220, section: str = "") -> str:
    cleaned = sanitize_passage_text(text)
    if is_toc_section(section) and len(cleaned) < 80:
        return "(Table of contents — open the PDF page for the full outline.)"
    if not cleaned:
        return ""
    flat = _MULTI_SPACE.sub(" ", cleaned.replace("\n", " ")).strip()
    if len(flat) > limit:
        return flat[: limit - 1].rstrip(" ,;:-") + "…"
    return flat
