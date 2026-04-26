"""
evaluation/generate_golden_dataset.py
---------------------------------------
Semi-automatic golden dataset generator.

Workflow:
  1. Feed your documents to the script.
  2. GPT-4 generates (question, answer) pairs from each chunk.
  3. Script outputs a JSON file for HUMAN REVIEW.
  4. You manually verify, correct, and prune entries.
  5. Verified file becomes your golden_dataset.json.

This is a starting point — human review is mandatory before
using as a CI gate.

Usage:
    python evaluation/generate_golden_dataset.py \
        --sources docs/ \
        --output evaluation/golden_dataset_draft.json \
        --num_questions 100
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GENERATION_SYSTEM_PROMPT = """\
You are a precise question-answer pair generator for evaluation datasets.
Given a passage of text, generate realistic questions that:
1. Are answerable ONLY from the provided passage.
2. Cover different reasoning types: factual, definitional, procedural, comparative.
3. Have clear, verifiable answers grounded in the text.

Respond ONLY with valid JSON — no markdown, no preamble.
Format:
[
  {"question": "...", "answer": "...", "difficulty": "easy|medium|hard"},
  ...
]
"""

GENERATION_USER_PROMPT = """\
Passage (source: {source}):
---
{content}
---

Generate {n} diverse question-answer pairs from this passage.
Vary difficulty. Respond with JSON only.
"""


def generate_qa_pairs_for_chunk(
    chunk,
    llm: ChatOpenAI,
    n: int = 3,
) -> List[Dict[str, Any]]:
    """Generate Q&A pairs for a single chunk using GPT-4."""
    content = chunk.page_content[:1500]  # Truncate very long chunks
    source = chunk.metadata.get("source", "unknown")

    messages = [
        SystemMessage(content=GENERATION_SYSTEM_PROMPT),
        HumanMessage(
            content=GENERATION_USER_PROMPT.format(
                source=source, content=content, n=n
            )
        ),
    ]

    try:
        response = llm.invoke(messages)
        raw = response.content.strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        pairs = json.loads(raw.strip())

        # Enrich with source metadata
        for pair in pairs:
            pair["source"] = source
            pair["chunk_id"] = chunk.metadata.get("chunk_id", "")
            pair["ground_truth_contexts"] = [content]

        return pairs

    except Exception as e:
        logger.warning("Failed to generate Q&A for chunk from %s: %s", source, e)
        return []


def generate_golden_dataset(
    sources: List[str],
    output_path: str,
    num_questions: int = 100,
    questions_per_chunk: int = 3,
    seed: int = 42,
) -> None:
    """
    Main entry point for dataset generation.

    Args:
        sources:              File paths or directories.
        output_path:          Where to save the draft JSON.
        num_questions:        Target total Q&A pairs.
        questions_per_chunk:  Max questions generated per chunk.
        seed:                 Random seed for chunk sampling.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from src.ingestion.loaders import load_documents
    from src.ingestion.chunker import chunk_documents
    from src.utils.config import load_config

    cfg = load_config("config/config.yaml")
    docs = load_documents(sources)
    chunks = chunk_documents(
        docs,
        chunk_size=cfg["chunking"]["chunk_size"],
        chunk_overlap=cfg["chunking"]["chunk_overlap"],
    )

    logger.info("Loaded %d chunks from %d documents", len(chunks), len(docs))

    # Sample chunks to reach target question count
    random.seed(seed)
    chunks_needed = max(1, num_questions // questions_per_chunk)
    sampled_chunks = random.sample(chunks, min(chunks_needed, len(chunks)))

    logger.info(
        "Sampling %d chunks × %d questions = ~%d pairs",
        len(sampled_chunks), questions_per_chunk,
        len(sampled_chunks) * questions_per_chunk,
    )

    from langchain_groq import ChatGroq
    import os
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3, api_key=os.environ.get("GROQ_API_KEY"))

    all_pairs: List[Dict[str, Any]] = []
    for i, chunk in enumerate(sampled_chunks, 1):
        logger.info("[%d/%d] Generating Q&A from: %s",
                    i, len(sampled_chunks),
                    chunk.metadata.get("source", "?"))

        pairs = generate_qa_pairs_for_chunk(
            chunk=chunk, llm=llm, n=questions_per_chunk
        )
        all_pairs.extend(pairs)

        # Early stop if we hit target
        if len(all_pairs) >= num_questions:
            all_pairs = all_pairs[:num_questions]
            break

    # Add IDs
    for i, pair in enumerate(all_pairs, 1):
        pair["id"] = f"q{i:03d}"
        pair.setdefault("verified", False)  # Flag for manual review
        pair.setdefault("notes", "NEEDS HUMAN REVIEW")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_pairs, f, indent=2, ensure_ascii=False)

    logger.info(
        "Draft dataset saved to %s.\n"
        "⚠️  IMPORTANT: Manually review and verify ALL entries before "
        "using as a CI gate.",
        output_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate golden evaluation dataset")
    parser.add_argument("--sources", nargs="+", required=True,
                        help="Document paths or directories")
    parser.add_argument("--output", default="evaluation/golden_dataset_draft.json")
    parser.add_argument("--num_questions", type=int, default=100)
    parser.add_argument("--questions_per_chunk", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_golden_dataset(
        sources=args.sources,
        output_path=args.output,
        num_questions=args.num_questions,
        questions_per_chunk=args.questions_per_chunk,
        seed=args.seed,
    )
