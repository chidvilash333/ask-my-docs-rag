"""
src/retrieval/vector_store.py
-----------------------------
ChromaDB wrapper with upsert, similarity search, and
a factory that respects config.yaml settings.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Thin wrapper around LangChain's Chroma integration.
    Exposes upsert and search methods used by both the
    vector-only pipeline (Phase 1) and the hybrid retriever (Phase 2).
    """

    def __init__(
        self,
        embedding_function,
        persist_directory: str = "./chroma_db",
        collection_name: str = "rag_docs",
    ) -> None:
        self.embedding_function = embedding_function
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        self._store = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_function,
            persist_directory=persist_directory,
        )
        logger.info(
            "ChromaDB initialised — collection: '%s', path: '%s'",
            collection_name,
            persist_directory,
        )

    # ──────────────────────────────────────────
    # Ingestion
    # ──────────────────────────────────────────

    def upsert(self, chunks: List[Document]) -> None:
        """
        Add or update chunks.  Uses chunk_id as the Chroma document ID
        so re-ingesting the same file is idempotent.
        """
        if not chunks:
            logger.warning("upsert called with empty chunk list")
            return

        ids = [c.metadata["chunk_id"] for c in chunks]

        # Chroma upsert: add if new, overwrite if id exists
        self._store.add_documents(documents=chunks, ids=ids)
        logger.info("Upserted %d chunks into ChromaDB", len(chunks))

    # ──────────────────────────────────────────
    # Retrieval
    # ──────────────────────────────────────────

    def similarity_search(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Return top-k documents by cosine similarity."""
        results = self._store.similarity_search(query=query, k=k, filter=filter)
        logger.debug("Vector search returned %d results for query: %.80s", len(results), query)
        return results

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Return (document, similarity_score) pairs."""
        return self._store.similarity_search_with_relevance_scores(
            query=query, k=k, filter=filter
        )

    def as_retriever(self, search_kwargs: Optional[Dict] = None):
        """Return a LangChain-compatible retriever object."""
        return self._store.as_retriever(
            search_kwargs=search_kwargs or {"k": 10}
        )

    # ──────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────

    def count(self) -> int:
        """Return total number of chunks stored."""
        return self._store._collection.count()

    def delete_collection(self) -> None:
        """Wipe the collection (useful in tests / re-ingestion)."""
        self._store.delete_collection()
        logger.warning("Deleted ChromaDB collection: %s", self.collection_name)


# ──────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────

def build_vector_store(cfg: Dict[str, Any]) -> VectorStore:
    """
    Instantiate the correct embedding function and VectorStore
    from config.yaml settings.

    Supported embedding providers: openai | huggingface
    """
    emb_cfg = cfg["embedding"]
    vs_cfg = cfg["vector_store"]

    if emb_cfg["provider"] == "openai":
        from langchain_openai import OpenAIEmbeddings
        embedding_fn = OpenAIEmbeddings(model=emb_cfg["model"])

    elif emb_cfg["provider"] == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        embedding_fn = HuggingFaceEmbeddings(model_name=emb_cfg["model"])

    else:
        raise ValueError(f"Unsupported embedding provider: {emb_cfg['provider']}")

    return VectorStore(
        embedding_function=embedding_fn,
        persist_directory=vs_cfg["persist_directory"],
        collection_name=vs_cfg["collection_name"],
    )
