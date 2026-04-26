"""
src/generation/generator.py
----------------------------
LLM answer generator with:
  • Structured citation enforcement — every claim must cite a chunk_id.
  • Hard refusal if no chunks pass the reranker threshold.
  • Streaming support (optional).
"""

from __future__ import annotations
import json
import logging
import re
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────

@dataclass
class Citation:
    chunk_id: str
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    quote: str = ""          # short supporting excerpt


@dataclass
class RAGResponse:
    answer: str
    citations: List[Citation]
    refused: bool = False     # True if no supporting evidence found
    query: str = ""
    retrieved_chunks: List[Document] = field(default_factory=list)

    def format_answer_with_citations(self) -> str:
        """Human-readable answer + citation block."""
        if self.refused:
            return self.answer

        lines = [self.answer, "", "**Sources:**"]
        for i, c in enumerate(self.citations, 1):
            loc = f"p.{c.page}" if c.page else c.section or ""
            lines.append(f"  [{i}] {c.source}" + (f" ({loc})" if loc else ""))

        return "\n".join(lines)


# ─────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a precise, citation-driven question-answering assistant.
You ONLY answer using information from the provided context chunks.

RULES — follow exactly:
1. Answer the question using ONLY the provided chunks.
2. After every sentence (or claim), cite the chunk(s) that support it
   using the format [chunk_id].
3. If the answer requires information NOT present in any chunk,
   respond ONLY with: INSUFFICIENT_EVIDENCE
4. Never fabricate information. Never use prior knowledge.
5. Be concise. Avoid repetition.

Context chunks are provided as JSON with fields:
  - chunk_id, source, page/section, content
"""

USER_PROMPT_TEMPLATE = """\
CONTEXT CHUNKS:
{context_json}

QUESTION:
{question}

Provide a cited answer. Use [chunk_id] inline citations. \
If the chunks do not support an answer, respond only with INSUFFICIENT_EVIDENCE.
"""


# ─────────────────────────────────────────────
# Generator
# ─────────────────────────────────────────────

class CitationEnforcedGenerator:
    """
    Generates answers that are grounded in retrieved chunks.

    Phase 1: accepts a flat list of Documents (no reranking score needed).
    Phase 2: same interface — reranker already filtered the list.
    """

    def __init__(
        self,
        llm,
        decline_message: str = (
            "I cannot confidently answer this question because none of the "
            "retrieved document chunks contain sufficient supporting evidence. "
            "Please rephrase your query or provide additional documents."
        ),
    ) -> None:
        self._llm = llm
        self._decline_message = decline_message

    def generate(
        self,
        query: str,
        chunks: List[Document],
    ) -> RAGResponse:
        """
        Generate a cited answer for the query using the provided chunks.

        Args:
            query:  The user question.
            chunks: Chunks that passed retrieval (and optionally reranking).

        Returns:
            RAGResponse with answer text, citations, and refused flag.
        """
        if not chunks:
            logger.warning("Generator called with 0 chunks — declining.")
            return RAGResponse(
                answer=self._decline_message,
                citations=[],
                refused=True,
                query=query,
            )

        # Build context JSON
        context_items = []
        for doc in chunks:
            meta = doc.metadata
            item: Dict[str, Any] = {
                "chunk_id": meta.get("chunk_id", "unknown"),
                "source": meta.get("source", "unknown"),
                "content": doc.page_content,
            }
            if "page" in meta:
                item["page"] = meta["page"]
            if "section" in meta:
                item["section"] = meta["section"]
            context_items.append(item)

        context_json = json.dumps(context_items, indent=2)

        user_content = USER_PROMPT_TEMPLATE.format(
            context_json=context_json,
            question=query,
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]

        logger.debug("Invoking LLM with %d chunks for: %.80s", len(chunks), query)
        response = self._llm.invoke(messages)
        raw_answer = response.content.strip()

        # ── Citation enforcement ─────────────────────────────────
        if "INSUFFICIENT_EVIDENCE" in raw_answer:
            logger.info("LLM reported INSUFFICIENT_EVIDENCE for: %.80s", query)
            return RAGResponse(
                answer=self._decline_message,
                citations=[],
                refused=True,
                query=query,
                retrieved_chunks=chunks,
            )

        # Parse inline [chunk_id] references
        cited_ids = set(re.findall(r"\[([a-f0-9]{8,12})\]", raw_answer))

        # Build citation objects from cited chunk_ids
        id_to_doc = {
            doc.metadata.get("chunk_id", ""): doc for doc in chunks
        }

        citations: List[Citation] = []
        for cid in cited_ids:
            if cid in id_to_doc:
                doc = id_to_doc[cid]
                meta = doc.metadata
                # Extract a short supporting quote (first 120 chars)
                quote = doc.page_content[:120].replace("\n", " ").strip()
                citations.append(
                    Citation(
                        chunk_id=cid,
                        source=meta.get("source", "unknown"),
                        page=meta.get("page"),
                        section=meta.get("section"),
                        quote=quote,
                    )
                )
            else:
                logger.warning("LLM cited unknown chunk_id: %s", cid)

        # If the LLM produced no valid citations, treat as insufficient
        if not citations:
            logger.warning(
                "No valid citations found in LLM response — declining. "
                "Raw answer: %.120s",
                raw_answer,
            )
            return RAGResponse(
                answer=self._decline_message,
                citations=[],
                refused=True,
                query=query,
                retrieved_chunks=chunks,
            )

        return RAGResponse(
            answer=raw_answer,
            citations=citations,
            refused=False,
            query=query,
            retrieved_chunks=chunks,
        )


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def build_generator(cfg: Dict[str, Any]) -> CitationEnforcedGenerator:
    """Instantiate the LLM and generator from config."""
    llm_cfg = cfg["llm"]
    citation_cfg = cfg.get("citation", {})

    if llm_cfg["provider"] == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=llm_cfg["model"],
            temperature=llm_cfg["temperature"],
            max_tokens=llm_cfg["max_tokens"],
        )
    elif llm_cfg["provider"] == "groq":
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model=llm_cfg["model"],
            temperature=llm_cfg["temperature"],
            max_tokens=llm_cfg["max_tokens"],
            api_key=os.environ.get("GROQ_API_KEY"),
        )    
    elif llm_cfg["provider"] == "anthropic":
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(
            model=llm_cfg["model"],
            temperature=llm_cfg["temperature"],
            max_tokens=llm_cfg["max_tokens"],
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {llm_cfg['provider']}")

    return CitationEnforcedGenerator(
        llm=llm,
        decline_message=citation_cfg.get(
            "decline_message",
            "Insufficient evidence to answer this question.",
        ),
    )
