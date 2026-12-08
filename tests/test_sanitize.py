from medical_rag.text_sanitize import excerpt_for_display, sanitize_passage_text
from medical_rag.application.query.stages import citations_from_nodes, format_context
from medical_rag.domain.documents import RetrievedNode


DIRTY = (
    "| - | .......................................... 7. ........... "
    "What genes are linked to Parkinson's disease?, 1 = 9. "
    "................................................ "
    "What diseases and conditions resemble Parkinson's …"
)


def test_sanitize_toc_leaders():
    clean = sanitize_passage_text(DIRTY)
    assert "...." not in clean
    assert "|" not in clean
    assert "1 = 9" not in clean
    assert "What genes are linked" in clean
    assert "resemble Parkinson's" in clean


def test_excerpt_toc_section():
    ex = excerpt_for_display(DIRTY, section="Table of Contents")
    assert "...." not in ex
    assert "|" not in ex


def test_citations_and_context_use_sanitized_text():
    nodes = [
        RetrievedNode(
            id="ninds#3",
            text=DIRTY,
            score=0.5,
            metadata={
                "title": "ninds_parkinsons_hope_through_research",
                "page": 3,
                "section": "Table of Contents",
                "source": "incoming",
            },
        )
    ]
    ctx = format_context(nodes)
    assert "...." not in ctx
    cites = citations_from_nodes(nodes)
    assert cites
    assert "...." not in cites[0].excerpt
