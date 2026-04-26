"""
src/retrieval/hybrid_retriever.py
----------------------------------
Hybrid retriever: combines BM25 keyword search with vector
semantic search using Reciprocal Rank Fusion (RRF).

RRF formula for each document d:
    RRF(d) = Σ  weight_i / (k + rank_i(d))

where k=60 is the smoothing constant, rank_i is the rank in
list i (1-indexed), and weights sum to 1.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Tuple

from langchain_core.documents import Document

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def _reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[str, Document]]],
    weights: List[float],
    k: int = 60,
) -> List[Tuple[Document, float]]:
    """
    Fuse multiple ranked lists (each a list of (chunk_id, Document))
    using weighted Reciprocal Rank Fusion.

    Args:
        ranked_lists: One list per retriever, ordered best→worst.
        weights:      Per-retriever weights (must sum to 1.0).
        k:            RRF smoothing constant (default 60).

    Returns:
        Merged list of (Document, rrf_score) sorted best→worst.
    """
    assert len(ranked_lists) == len(weights), "weights must match number of lists"
    assert abs(sum(weights) - 1.0) < 1e-6, "weights must sum to 1.0"

    scores: Dict[str, float] = defaultdict(float)
    id_to_doc: Dict[str, Document] = {}

    for ranked, weight in zip(ranked_lists, weights):
        for rank, (chunk_id, doc) in enumerate(ranked, start=1):
            scores[chunk_id] += weight * (1.0 / (k + rank))
            id_to_doc[chunk_id] = doc

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(id_to_doc[cid], score) for cid, score in fused]


class HybridRetriever:
    """
    Two-stage hybrid retriever:
      1. Fetch top-k candidates from BM25 and vector search independently.
      2. Fuse results with weighted RRF.

    Phase 2 backbone — feeds into the CrossEncoderReranker next.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> None:
        assert abs(vector_weight + bm25_weight - 1.0) < 1e-6

        self.vector_store = vector_store
        self.bm25 = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

        logger.info(
            "HybridRetriever ready (vector=%.1f, BM25=%.1f, rrf_k=%d)",
            vector_weight,
            bm25_weight,
            rrf_k,
        )

    def retrieve(
        self, query: str, top_k: int = 10
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve and fuse candidates from both retrievers.

        Args:
            query:  The user query string.
            top_k:  Number of results to return after fusion.

        Returns:
            List of (Document, rrf_score) pairs, best first.
        """
        # ── Vector leg ──────────────────────────────────────────
        vector_results = self.vector_store.similarity_search(
            query=query, k=top_k
        )
        vector_ranked = [
            (doc.metadata.get("chunk_id", f"vec_{i}"), doc)
            for i, doc in enumerate(vector_results)
        ]

        # ── BM25 leg ────────────────────────────────────────────
        bm25_results = self.bm25.search(query=query, k=top_k)
        bm25_ranked = [
            (doc.metadata.get("chunk_id", f"bm25_{i}"), doc)
            for i, (doc, _score) in enumerate(bm25_results)
        ]

        logger.debug(
            "Pre-fusion: vector=%d, bm25=%d unique candidates",
            len(vector_ranked),
            len(bm25_ranked),
        )

        # ── RRF fusion ──────────────────────────────────────────
        fused = _reciprocal_rank_fusion(
            ranked_lists=[vector_ranked, bm25_ranked],
            weights=[self.vector_weight, self.bm25_weight],
            k=self.rrf_k,
        )

        # Deduplicate (RRF already handles this via chunk_id keys,
        # but protect against missing chunk_ids)
        seen_ids: set[str] = set()
        deduped: List[Tuple[Document, float]] = []
        for doc, score in fused:
            cid = doc.metadata.get("chunk_id", id(doc))
            if cid not in seen_ids:
                seen_ids.add(cid)
                deduped.append((doc, score))

        result = deduped[:top_k]
        logger.info(
            "Hybrid retrieval: %d fused results for query: %.80s",
            len(result),
            query,
        )
        return result
