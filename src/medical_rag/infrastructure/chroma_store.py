from __future__ import annotations

import chromadb
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from medical_rag.domain.documents import Chunk, RetrievedNode


class ChromaStore:
    """Vector store backed by persistent Chroma + Ollama embeddings."""

    def __init__(
        self,
        chroma_path: str,
        collection_name: str,
        *,
        ollama_host: str,
        embed_model: str,
    ) -> None:
        self._client = chromadb.PersistentClient(path=chroma_path)
        self._collection = self._client.get_or_create_collection(collection_name)
        self._embed = OllamaEmbedding(model_name=embed_model, base_url=ollama_host)
        self._vector_store = ChromaVectorStore(chroma_collection=self._collection)

    def count(self) -> int:
        return self._collection.count()

    def upsert(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        nodes: list[TextNode] = []
        for chunk in chunks:
            nodes.append(
                TextNode(
                    id_=chunk.id,
                    text=chunk.text,
                    metadata={**chunk.metadata, "doc_id": chunk.id},
                )
            )

        texts = [n.text for n in nodes]
        embeddings = self._embed.get_text_embedding_batch(texts)

        ids = [n.id_ for n in nodes]
        metadatas = [self._sanitize_metadata(n.metadata) for n in nodes]
        documents = texts

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )
        return len(chunks)

    def delete_by_source(self, source_id: str) -> None:
        try:
            self._collection.delete(where={"source_id": source_id})
        except Exception:
            pass

    def list_chunks(self) -> list[Chunk]:
        """All stored chunks (for BM25 / hybrid lexical index)."""
        if self.count() == 0:
            return []
        result = self._collection.get(include=["documents", "metadatas"])
        ids = result.get("ids") or []
        docs = result.get("documents") or []
        metas = result.get("metadatas") or []
        chunks: list[Chunk] = []
        for doc_id, text, meta in zip(ids, docs, metas, strict=False):
            chunks.append(
                Chunk(
                    id=str(doc_id),
                    text=str(text or ""),
                    metadata=dict(meta or {}),
                )
            )
        return chunks

    def query(self, text: str, top_k: int) -> list[RetrievedNode]:
        if self.count() == 0:
            return []

        embedding = self._embed.get_text_embedding(text)
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, max(self.count(), 1)),
            include=["documents", "metadatas", "distances"],
        )

        nodes: list[RetrievedNode] = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc_id, doc_text, meta, dist in zip(ids, docs, metas, distances, strict=False):
            score = 1.0 / (1.0 + float(dist)) if dist is not None else 0.0
            nodes.append(
                RetrievedNode(
                    id=str(doc_id),
                    text=str(doc_text or ""),
                    score=score,
                    metadata=dict(meta or {}),
                )
            )
        return nodes

    @staticmethod
    def _sanitize_metadata(metadata: dict) -> dict:
        clean: dict = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            else:
                clean[key] = str(value)
        return clean
