"""
src/retrieval/reranker.py
-------------------------
Cross-encoder reranker.  Takes the ~10 candidates from the
hybrid retriever and produces a tighter, more precise top-k.

Default model: cross-encoder/ms-marco-MiniLM-L-6-v2
  • Fast, strong on passage relevance, no API key required.

Optional: Cohere Rerank v3 (uncomment CohereReranker class).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Sentence-Transformers cross-encoder reranker.
    Scores (query, passage) pairs jointly — much more accurate
    than dot-product similarity for relevance judgement.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        relevance_threshold: float = 0.3,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError(
                "Install sentence-transformers: pip install sentence-transformers"
            ) from e

        self.threshold = relevance_threshold
        self._model = CrossEncoder(
            model_name,
            device=device,
            max_length=512,
        )
        logger.info("CrossEncoder loaded: %s (threshold=%.2f)", model_name, relevance_threshold)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: int = 4,
    ) -> List[Tuple[Document, float]]:
        """
        Rerank candidate (Document, score) pairs using the cross-encoder.

        Args:
            query:      The user query.
            candidates: (doc, retrieval_score) pairs from hybrid retriever.
            top_k:      Number of top chunks to return after reranking.

        Returns:
            Filtered, reranked list of (Document, ce_score) pairs.
            Chunks below relevance_threshold are dropped.
        """
        if not candidates:
            return []

        docs = [doc for doc, _ in candidates]
        pairs = [[query, doc.page_content] for doc in docs]

        # Cross-encoder scores (logits, not probabilities — use sigmoid for [0,1])
        raw_scores = self._model.predict(pairs)

        # Sigmoid normalisation to [0, 1]
        import math
        def sigmoid(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-x))

        scored = [
            (doc, sigmoid(float(score)))
            for doc, score in zip(docs, raw_scores)
        ]

        # Sort descending
        scored.sort(key=lambda x: x[1], reverse=True)

        # Apply relevance threshold
        passed = [(doc, s) for doc, s in scored if s >= self.threshold]

        if not passed:
            logger.warning(
                "All %d candidates fell below relevance_threshold=%.2f for query: %.80s",
                len(scored),
                self.threshold,
                query,
            )
            return []  # Caller handles empty result (citation enforcement)

        dropped = len(scored) - len(passed)
        if dropped:
            logger.debug(
                "Reranker dropped %d/%d chunks below threshold %.2f",
                dropped, len(scored), self.threshold,
            )

        result = passed[:top_k]
        logger.info(
            "Reranking: %d → %d chunks (top score: %.3f)",
            len(candidates), len(result),
            result[0][1] if result else 0.0,
        )
        return result


# ──────────────────────────────────────────────────────────────
# Optional: Cohere Rerank
# ──────────────────────────────────────────────────────────────

class CohereReranker:
    """
    Cohere Rerank v3 alternative.
    Requires: pip install cohere  +  COHERE_API_KEY env var.
    """

    def __init__(
        self,
        model: str = "rerank-english-v3.0",
        relevance_threshold: float = 0.3,
    ) -> None:
        import cohere
        import os

        api_key = os.environ.get("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY environment variable not set")

        self._client = cohere.Client(api_key)
        self.model = model
        self.threshold = relevance_threshold
        logger.info("CohereReranker ready: %s", model)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: int = 4,
    ) -> List[Tuple[Document, float]]:
        if not candidates:
            return []

        docs = [doc for doc, _ in candidates]
        passages = [doc.page_content for doc in docs]

        response = self._client.rerank(
            model=self.model,
            query=query,
            documents=passages,
            top_n=min(top_k, len(passages)),
        )

        result: List[Tuple[Document, float]] = []
        for item in response.results:
            score = item.relevance_score
            if score >= self.threshold:
                result.append((docs[item.index], float(score)))

        logger.info(
            "Cohere reranking: %d → %d chunks (top score: %.3f)",
            len(candidates), len(result),
            result[0][1] if result else 0.0,
        )
        return result


# ──────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────

def build_reranker(cfg: Dict[str, Any]):
    """Return the appropriate reranker from config."""
    reranker_cfg = cfg.get("reranker", {})
    provider = reranker_cfg.get("provider", "sentence_transformers")

    if provider == "cohere":
        return CohereReranker(
            model=reranker_cfg.get("model", "rerank-english-v3.0"),
            relevance_threshold=reranker_cfg.get("relevance_threshold", 0.3),
        )
    else:
        return CrossEncoderReranker(
            model_name=reranker_cfg.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            relevance_threshold=reranker_cfg.get("relevance_threshold", 0.3),
        )
