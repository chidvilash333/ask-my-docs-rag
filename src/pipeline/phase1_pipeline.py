"""
src/pipeline/phase1_pipeline.py
--------------------------------
Phase 1 — Working fundamentals:
  1. Ingest documents (PDF / Markdown / web).
  2. Chunk into 500-800 token pieces with 100-token overlap.
  3. Embed and store in ChromaDB.
  4. Retrieve top-k by cosine similarity.
  5. Generate cited answer.

Usage:
    from src.pipeline.phase1_pipeline import Phase1Pipeline
    from src.utils.config import load_config

    cfg = load_config("config/config.yaml")
    pipeline = Phase1Pipeline(cfg)
    pipeline.ingest(["docs/manual.pdf", "https://example.com/docs"])
    response = pipeline.ask("What is the return policy?")
    print(response.format_answer_with_citations())
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from langchain_core.documents import Document

from src.ingestion.chunker import chunk_documents
from src.ingestion.loaders import load_documents
from src.generation.generator import RAGResponse, build_generator
from src.retrieval.vector_store import VectorStore, build_vector_store

logger = logging.getLogger(__name__)


class Phase1Pipeline:
    """
    Minimal viable RAG pipeline for Phase 1.
    Intentionally simple — no BM25, no reranking.
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.retrieval_cfg = cfg["retrieval"]
        self.chunking_cfg = cfg["chunking"]

        # Build components
        self.vector_store: VectorStore = build_vector_store(cfg)
        self.generator = build_generator(cfg)

        logger.info("Phase1Pipeline initialised.")

    # ──────────────────────────────────────────
    # Ingestion
    # ──────────────────────────────────────────

    def ingest(self, sources: List[str], clear_existing: bool = False) -> int:
        """
        Load, chunk, and index documents into ChromaDB.

        Args:
            sources:        List of file paths or URLs.
            clear_existing: Wipe the collection before ingesting.

        Returns:
            Number of chunks indexed.
        """
        if clear_existing:
            self.vector_store.delete_collection()

        docs = load_documents(sources)
        if not docs:
            logger.warning("No documents loaded from: %s", sources)
            return 0

        chunks = chunk_documents(
            docs,
            chunk_size=self.chunking_cfg["chunk_size"],
            chunk_overlap=self.chunking_cfg["chunk_overlap"],
            separators=self.chunking_cfg.get("separators"),
        )

        self.vector_store.upsert(chunks)
        total = self.vector_store.count()
        logger.info(
            "Ingestion complete. %d new chunks added. %d total in store.",
            len(chunks),
            total,
        )
        return len(chunks)

    # ──────────────────────────────────────────
    # Query
    # ──────────────────────────────────────────

    def ask(self, query: str) -> RAGResponse:
        """
        Retrieve relevant chunks and generate a cited answer.

        Args:
            query: The user question.

        Returns:
            RAGResponse with answer and citations.
        """
        top_k = self.retrieval_cfg["top_k"]
        final_k = self.retrieval_cfg["final_top_k"]

        logger.info("Phase1 query: %.120s", query)

        # Retrieve
        chunks = self.vector_store.similarity_search(query=query, k=top_k)

        if not chunks:
            logger.warning("No chunks retrieved for query: %.80s", query)

        # Trim to final_k (no reranker in Phase 1)
        chunks = chunks[:final_k]

        # Generate
        response = self.generator.generate(query=query, chunks=chunks)
        return response

    # ──────────────────────────────────────────
    # Diagnostics
    # ──────────────────────────────────────────

    def inspect_chunks(self, query: str, k: int = 5) -> List[Document]:
        """Return raw retrieved chunks for a query (debugging)."""
        return self.vector_store.similarity_search(query=query, k=k)

    def collection_size(self) -> int:
        return self.vector_store.count()
