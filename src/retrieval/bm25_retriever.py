"""
src/retrieval/bm25_retriever.py
-------------------------------
BM25 (Okapi BM25) keyword retriever backed by rank_bm25.
Maintains an in-memory index over the stored chunk corpus.
Used as the keyword leg of the hybrid retriever (Phase 2).
"""

from __future__ import annotations

import logging
import re
import string
from typing import List, Optional, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Optional: use nltk stopwords for better precision
_STOP_WORDS: set[str] = set()
try:
    from nltk.corpus import stopwords
    _STOP_WORDS = set(stopwords.words("english"))
except Exception:
    # Minimal hardcoded stop-word list as fallback
    _STOP_WORDS = {
        "a", "an", "the", "is", "it", "in", "of", "and", "or",
        "to", "for", "with", "on", "at", "by", "this", "that",
        "was", "are", "be", "as", "from", "has", "have", "had",
    }


def _tokenize(text: str) -> List[str]:
    """
    Lowercase, strip punctuation, split on whitespace,
    remove stop words and single characters.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [t for t in tokens if len(t) > 1 and t not in _STOP_WORDS]


class BM25Retriever:
    """
    Keyword retriever using the Okapi BM25 ranking function.

    Usage:
        retriever = BM25Retriever(chunks)
        results = retriever.search("query text", k=10)
    """

    def __init__(self, chunks: List[Document]) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as e:
            raise ImportError("Install rank_bm25: pip install rank-bm25") from e

        self._chunks = chunks
        tokenized_corpus = [_tokenize(doc.page_content) for doc in chunks]

        # Filter out empty documents to avoid BM25 errors
        valid_pairs = [
            (tok, doc)
            for tok, doc in zip(tokenized_corpus, chunks)
            if tok
        ]
        if len(valid_pairs) != len(chunks):
            removed = len(chunks) - len(valid_pairs)
            logger.warning("Removed %d empty chunks from BM25 index", removed)

        self._tokenized = [p[0] for p in valid_pairs]
        self._docs = [p[1] for p in valid_pairs]

        from rank_bm25 import BM25Okapi
        self._bm25 = BM25Okapi(self._tokenized)

        logger.info("BM25 index built over %d chunks", len(self._docs))

    def search(
        self,
        query: str,
        k: int = 10,
    ) -> List[Tuple[Document, float]]:
        """
        Return top-k (document, score) pairs for a given query.
        Scores are raw BM25 values (higher = more relevant).
        """
        query_tokens = _tokenize(query)
        if not query_tokens:
            logger.warning("BM25 query tokenized to empty list: '%s'", query)
            return []

        scores = self._bm25.get_scores(query_tokens)

        # Get top-k indices sorted by descending score
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]

        results = [
            (self._docs[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0  # Skip zero-score chunks
        ]

        logger.debug(
            "BM25 returned %d non-zero results (top score: %.3f) for: %.60s",
            len(results),
            results[0][1] if results else 0.0,
            query,
        )
        return results

    def update(self, new_chunks: List[Document]) -> None:
        """
        Rebuild the BM25 index with additional chunks.
        BM25 has no incremental update — full rebuild required.
        """
        all_chunks = self._docs + new_chunks
        self.__init__(all_chunks)
        logger.info("BM25 index rebuilt with %d total chunks", len(all_chunks))
