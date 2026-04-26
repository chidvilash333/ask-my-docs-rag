"""
src/pipeline/phase2_pipeline.py
--------------------------------
Phase 2 — Production-quality RAG:
  1. Ingest (same as Phase 1).
  2. Hybrid retrieval: BM25 + vector → RRF fusion.
  3. Cross-encoder reranking.
  4. Citation enforcement (hard decline if no evidence).
  5. All tunables stored in config.yaml (versioned).

Usage:
    from src.pipeline.phase2_pipeline import Phase2Pipeline
    from src.utils.config import load_config

    cfg = load_config("config/config.yaml")
    pipeline = Phase2Pipeline(cfg)
    pipeline.ingest(["docs/"])
    response = pipeline.ask("Explain the refund process")
    print(response.format_answer_with_citations())
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from langchain_core.documents import Document

from src.ingestion.chunker import chunk_documents
from src.ingestion.loaders import load_documents
from src.generation.generator import RAGResponse, build_generator
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import build_reranker
from src.retrieval.vector_store import VectorStore, build_vector_store

logger = logging.getLogger(__name__)


class Phase2Pipeline:
    """
    Production-quality RAG pipeline with hybrid retrieval,
    cross-encoder reranking, and hard citation enforcement.
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.retrieval_cfg = cfg["retrieval"]
        self.hybrid_cfg = cfg["retrieval"]["hybrid"]
        self.chunking_cfg = cfg["chunking"]

        # Vector store (always needed)
        self.vector_store: VectorStore = build_vector_store(cfg)

        # BM25 and hybrid retriever are built lazily after ingestion
        # (BM25 needs the corpus in memory)
        self._bm25: BM25Retriever | None = None
        self._hybrid: HybridRetriever | None = None
        self._all_chunks: List[Document] = []

        # Reranker
        self.reranker = build_reranker(cfg) if cfg["reranker"]["enabled"] else None

        # Generator
        self.generator = build_generator(cfg)

        logger.info("Phase2Pipeline initialised.")

    # ──────────────────────────────────────────
    # Ingestion
    # ──────────────────────────────────────────

    def ingest(self, sources: List[str], clear_existing: bool = False) -> int:
        """
        Load, chunk, index into ChromaDB, and rebuild BM25 index.

        Args:
            sources:        File paths, directories, or URLs.
            clear_existing: Wipe ChromaDB collection before re-indexing.

        Returns:
            Number of chunks indexed.
        """
        if clear_existing:
            self.vector_store.delete_collection()
            self._all_chunks = []

        # Expand directories
        expanded = _expand_sources(sources)

        docs = load_documents(expanded)
        if not docs:
            logger.warning("No documents loaded from: %s", sources)
            return 0

        chunks = chunk_documents(
            docs,
            chunk_size=self.chunking_cfg["chunk_size"],
            chunk_overlap=self.chunking_cfg["chunk_overlap"],
            separators=self.chunking_cfg.get("separators"),
        )

        # ── Vector store ────────────────────────────────────────
        self.vector_store.upsert(chunks)

        # ── BM25 index ──────────────────────────────────────────
        self._all_chunks.extend(chunks)
        self._bm25 = BM25Retriever(self._all_chunks)

        # ── Hybrid retriever ────────────────────────────────────
        self._hybrid = HybridRetriever(
            vector_store=self.vector_store,
            bm25_retriever=self._bm25,
            vector_weight=self.hybrid_cfg["vector_weight"],
            bm25_weight=self.hybrid_cfg["bm25_weight"],
            rrf_k=self.hybrid_cfg["rrf_k"],
        )

        logger.info(
            "Ingestion complete. %d chunks indexed (total in store: %d).",
            len(chunks),
            self.vector_store.count(),
        )
        return len(chunks)

    # ──────────────────────────────────────────
    # Query
    # ──────────────────────────────────────────

    def ask(self, query: str) -> RAGResponse:
        """
        Full Phase 2 query pipeline:
        Hybrid retrieve → Rerank → Citation-enforced generation.
        """
        if self._hybrid is None:
            raise RuntimeError(
                "Pipeline not initialised — call ingest() before ask()."
            )

        top_k = self.retrieval_cfg["top_k"]
        final_k = self.retrieval_cfg["final_top_k"]

        logger.info("Phase2 query: %.120s", query)

        # ── Step 1: Hybrid retrieval ─────────────────────────────
        if self.hybrid_cfg["enabled"]:
            candidates = self._hybrid.retrieve(query=query, top_k=top_k)
        else:
            # Fallback: pure vector search
            raw = self.vector_store.similarity_search(query=query, k=top_k)
            candidates = [(doc, 1.0) for doc in raw]

        if not candidates:
            logger.warning("No candidates retrieved for: %.80s", query)
            return self.generator.generate(query=query, chunks=[])

        # ── Step 2: Cross-encoder reranking ──────────────────────
        if self.reranker and cfg_reranker_enabled(self.cfg):
            reranked = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=final_k,
            )
        else:
            reranked = candidates[:final_k]

        # Strip scores — generator only needs Document objects
        final_chunks = [doc for doc, _ in reranked]

        # ── Step 3: Citation-enforced generation ─────────────────
        response = self.generator.generate(query=query, chunks=final_chunks)
        return response

    # ──────────────────────────────────────────
    # Diagnostics
    # ──────────────────────────────────────────

    def retrieval_debug(self, query: str) -> Dict[str, Any]:
        """
        Return intermediate retrieval stages for a query.
        Useful for debugging and building evaluation datasets.
        """
        if self._hybrid is None:
            return {"error": "Pipeline not initialised"}

        top_k = self.retrieval_cfg["top_k"]
        final_k = self.retrieval_cfg["final_top_k"]

        hybrid_results = self._hybrid.retrieve(query=query, top_k=top_k)

        if self.reranker:
            reranked = self.reranker.rerank(
                query=query,
                candidates=hybrid_results,
                top_k=final_k,
            )
        else:
            reranked = hybrid_results[:final_k]

        return {
            "query": query,
            "hybrid_candidates": [
                {
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "source": doc.metadata.get("source"),
                    "rrf_score": round(score, 5),
                    "preview": doc.page_content[:120],
                }
                for doc, score in hybrid_results
            ],
            "reranked_final": [
                {
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "source": doc.metadata.get("source"),
                    "ce_score": round(score, 4),
                    "preview": doc.page_content[:120],
                }
                for doc, score in reranked
            ],
        }


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def cfg_reranker_enabled(cfg: Dict[str, Any]) -> bool:
    return cfg.get("reranker", {}).get("enabled", False)


def _expand_sources(sources: List[str]) -> List[str]:
    """Expand directories to individual file paths."""
    from pathlib import Path

    expanded = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            for ext in ("*.pdf", "*.md", "*.markdown"):
                expanded.extend(str(f) for f in p.rglob(ext))
        else:
            expanded.append(src)
    return expanded


from typing import Any, Dict  # already imported above — just for linter clarity
