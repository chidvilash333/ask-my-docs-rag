"""
src/ingestion/chunker.py
------------------------
Token-aware recursive text splitter.
Targets 500-800 tokens per chunk with 100-token overlap,
and stamps every chunk with a deterministic chunk_id for
citation tracking.
"""

from __future__ import annotations

import hashlib
import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def _token_length_function(text: str) -> int:
    """
    Count tokens via tiktoken (cl100k_base — matches GPT-4 / text-embedding-3).
    Falls back to a word-count estimate if tiktoken is unavailable.
    """
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        # Rough approximation: 1 token ≈ 0.75 words
        return int(len(text.split()) / 0.75)


def _make_chunk_id(source: str, chunk_index: int, text: str) -> str:
    """
    Deterministic ID: sha1(source + index + first-64-chars-of-text).
    Stable across re-ingestion if content hasn't changed.
    """
    payload = f"{source}::{chunk_index}::{text[:64]}"
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def chunk_documents(
    docs: List[Document],
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    separators: List[str] | None = None,
) -> List[Document]:
    """
    Split a list of Documents into token-sized chunks.

    Args:
        docs:           Raw documents from the loaders.
        chunk_size:     Target token count per chunk (default 700).
        chunk_overlap:  Token overlap between consecutive chunks (default 100).
        separators:     Ordered list of split boundaries.

    Returns:
        List of chunked Documents with augmented metadata:
          - chunk_id      (stable hash)
          - chunk_index   (position within parent document)
          - chunk_tokens  (actual token count)
          - All original source metadata preserved.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=_token_length_function,
        separators=separators,
        is_separator_regex=False,
    )

    chunks: List[Document] = []

    for doc in docs:
        raw_chunks = splitter.split_documents([doc])

        for idx, chunk in enumerate(raw_chunks):
            source = chunk.metadata.get("source", "unknown")
            chunk_id = _make_chunk_id(source, idx, chunk.page_content)
            token_count = _token_length_function(chunk.page_content)

            # Enforce size guardrails (soft warn — don't drop)
            if token_count < 50:
                logger.debug("Very short chunk (%d tokens) from %s", token_count, source)
            if token_count > chunk_size * 1.5:
                logger.warning(
                    "Chunk exceeds target size (%d tokens) from %s — "
                    "consider smaller chunk_size",
                    token_count,
                    source,
                )

            chunk.metadata.update(
                {
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "chunk_tokens": token_count,
                    "total_chunks_in_doc": len(raw_chunks),
                }
            )
            chunks.append(chunk)

    logger.info(
        "Chunked %d documents → %d chunks (avg %.0f tokens)",
        len(docs),
        len(chunks),
        sum(c.metadata["chunk_tokens"] for c in chunks) / max(len(chunks), 1),
    )
    return chunks
