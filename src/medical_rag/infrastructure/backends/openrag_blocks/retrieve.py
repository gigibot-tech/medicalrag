from __future__ import annotations

import re
from collections import defaultdict

from medical_rag.domain.documents import RetrievedNode
from medical_rag.domain.ports import VectorStore


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", text.lower())


class HybridRetriever:
    """Dense Chroma + in-process BM25, fused with reciprocal rank fusion."""

    def __init__(self, store: VectorStore, *, dense_pool: int = 20) -> None:
        self._store = store
        self._dense_pool = dense_pool
        self._bm25 = None
        self._corpus_ids: list[str] = []
        self._corpus_texts: list[str] = []
        self._corpus_meta: list[dict] = []
        self._built_for_count: int = -1

    def retrieve(self, query: str, top_k: int) -> list[RetrievedNode]:
        dense = self._store.query(query, top_k=max(top_k, min(self._dense_pool, max(self._store.count(), 1))))
        lexical = self._bm25_retrieve(query, top_k=max(top_k, self._dense_pool))
        return self._rrf(dense, lexical, top_k=top_k)

    def _ensure_bm25(self) -> None:
        count = self._store.count()
        if count == self._built_for_count and self._bm25 is not None:
            return
        ids, texts, metas = self._load_corpus()
        self._corpus_ids = ids
        self._corpus_texts = texts
        self._corpus_meta = metas
        self._built_for_count = count
        if not texts:
            self._bm25 = None
            return
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "openrag_blocks backend requires rank-bm25. "
                "Install with: uv sync --extra openrag-blocks"
            ) from exc
        tokenized = [_tokenize(t) for t in texts]
        self._bm25 = BM25Okapi(tokenized)

    def _load_corpus(self) -> tuple[list[str], list[str], list[dict]]:
        getter = getattr(self._store, "list_chunks", None)
        if getter is None:
            return [], [], []
        chunks = getter()
        ids = [c.id for c in chunks]
        texts = [c.text for c in chunks]
        metas = [dict(c.metadata) for c in chunks]
        return ids, texts, metas

    def _bm25_retrieve(self, query: str, top_k: int) -> list[RetrievedNode]:
        self._ensure_bm25()
        if self._bm25 is None or not self._corpus_ids:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        nodes: list[RetrievedNode] = []
        for i in ranked:
            if scores[i] <= 0:
                continue
            nodes.append(
                RetrievedNode(
                    id=self._corpus_ids[i],
                    text=self._corpus_texts[i],
                    score=float(scores[i]),
                    metadata=self._corpus_meta[i],
                )
            )
        return nodes

    @staticmethod
    def _rrf(
        dense: list[RetrievedNode],
        lexical: list[RetrievedNode],
        *,
        top_k: int,
        k: int = 60,
    ) -> list[RetrievedNode]:
        scores: dict[str, float] = defaultdict(float)
        by_id: dict[str, RetrievedNode] = {}
        for rank, node in enumerate(dense):
            scores[node.id] += 1.0 / (k + rank + 1)
            by_id[node.id] = node
        for rank, node in enumerate(lexical):
            scores[node.id] += 1.0 / (k + rank + 1)
            by_id.setdefault(node.id, node)
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        out: list[RetrievedNode] = []
        for doc_id, score in ordered:
            node = by_id[doc_id]
            out.append(
                RetrievedNode(
                    id=node.id,
                    text=node.text,
                    score=score,
                    metadata=node.metadata,
                )
            )
        return out
