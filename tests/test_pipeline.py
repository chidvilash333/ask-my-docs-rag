"""
tests/test_pipeline.py
-----------------------
Unit tests for all three phases.
Run: pytest tests/ -v

Tests marked @pytest.mark.integration require OPENAI_API_KEY
and a running ChromaDB instance — skip in fast CI with:
  pytest -m "not integration"
"""

from __future__ import annotations

import json
import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def sample_docs():
    return [
        Document(
            page_content=(
                "The RAG system uses ChromaDB as its vector store. "
                "Documents are chunked into 700-token pieces with 100-token overlap. "
                "BM25 keyword search is combined with semantic search via RRF fusion."
            ),
            metadata={"source": "test_doc.pdf", "page": 1, "source_type": "pdf"},
        ),
        Document(
            page_content=(
                "Cross-encoder reranking uses sentence-transformers to score "
                "(query, passage) pairs jointly. Chunks below the relevance "
                "threshold of 0.3 are dropped before generation."
            ),
            metadata={"source": "test_doc.pdf", "page": 2, "source_type": "pdf"},
        ),
    ]


@pytest.fixture
def sample_chunks(sample_docs):
    from src.ingestion.chunker import chunk_documents
    return chunk_documents(sample_docs, chunk_size=200, chunk_overlap=20)


# ──────────────────────────────────────────────────────────────
# Phase 1: Chunker tests
# ──────────────────────────────────────────────────────────────

class TestChunker:

    def test_chunks_have_chunk_id(self, sample_chunks):
        for chunk in sample_chunks:
            assert "chunk_id" in chunk.metadata
            assert len(chunk.metadata["chunk_id"]) == 12  # SHA1[:12]

    def test_chunks_preserve_source_metadata(self, sample_chunks):
        for chunk in sample_chunks:
            assert chunk.metadata.get("source") == "test_doc.pdf"
            assert "source_type" in chunk.metadata

    def test_chunk_ids_are_deterministic(self, sample_docs):
        from src.ingestion.chunker import chunk_documents
        chunks_a = chunk_documents(sample_docs, chunk_size=200, chunk_overlap=20)
        chunks_b = chunk_documents(sample_docs, chunk_size=200, chunk_overlap=20)
        ids_a = [c.metadata["chunk_id"] for c in chunks_a]
        ids_b = [c.metadata["chunk_id"] for c in chunks_b]
        assert ids_a == ids_b, "Chunk IDs must be deterministic"

    def test_chunk_tokens_recorded(self, sample_chunks):
        for chunk in sample_chunks:
            assert "chunk_tokens" in chunk.metadata
            assert chunk.metadata["chunk_tokens"] > 0

    def test_empty_doc_handled_gracefully(self):
        from src.ingestion.chunker import chunk_documents
        empty_doc = Document(page_content="", metadata={"source": "empty.pdf"})
        chunks = chunk_documents([empty_doc], chunk_size=200, chunk_overlap=20)
        # Empty doc should produce no chunks (RecursiveCharacterTextSplitter behaviour)
        assert isinstance(chunks, list)


# ──────────────────────────────────────────────────────────────
# Phase 1: Loaders
# ──────────────────────────────────────────────────────────────

class TestLoaders:

    def test_markdown_loader_splits_on_headings(self, tmp_path):
        from src.ingestion.loaders import load_markdown
        md_file = tmp_path / "test.md"
        md_file.write_text(
            "# Section One\nContent of section one.\n\n"
            "# Section Two\nContent of section two.\n"
        )
        docs = load_markdown(str(md_file))
        assert len(docs) >= 2
        assert any("Section One" in d.page_content for d in docs)

    def test_markdown_loader_fallback_no_headings(self, tmp_path):
        from src.ingestion.loaders import load_markdown
        md_file = tmp_path / "flat.md"
        md_file.write_text("Just some plain text without any headings.")
        docs = load_markdown(str(md_file))
        assert len(docs) == 1
        assert "plain text" in docs[0].page_content

    def test_unknown_source_skipped(self):
        from src.ingestion.loaders import load_documents
        docs = load_documents(["unknown_file.xyz"])
        assert docs == []


# ──────────────────────────────────────────────────────────────
# Phase 2: BM25 Retriever
# ──────────────────────────────────────────────────────────────

class TestBM25Retriever:

    def test_bm25_returns_results(self, sample_chunks):
        from src.retrieval.bm25_retriever import BM25Retriever
        retriever = BM25Retriever(sample_chunks)
        results = retriever.search("vector store ChromaDB", k=3)
        assert len(results) > 0
        assert all(isinstance(doc, Document) for doc, _ in results)

    def test_bm25_scores_positive(self, sample_chunks):
        from src.retrieval.bm25_retriever import BM25Retriever
        retriever = BM25Retriever(sample_chunks)
        results = retriever.search("cross-encoder reranking", k=5)
        for _, score in results:
            assert score >= 0

    def test_bm25_empty_query(self, sample_chunks):
        from src.retrieval.bm25_retriever import BM25Retriever
        retriever = BM25Retriever(sample_chunks)
        results = retriever.search("", k=5)
        assert results == []  # Empty query returns nothing

    def test_bm25_keyword_beats_unrelated(self, sample_chunks):
        from src.retrieval.bm25_retriever import BM25Retriever
        retriever = BM25Retriever(sample_chunks)
        results = retriever.search("cross-encoder reranking threshold", k=2)
        if results:
            top_doc, _ = results[0]
            assert "cross-encoder" in top_doc.page_content.lower() or \
                   "rerank" in top_doc.page_content.lower()


# ──────────────────────────────────────────────────────────────
# Phase 2: RRF Fusion
# ──────────────────────────────────────────────────────────────

class TestRRFFusion:

    def test_rrf_merges_both_lists(self):
        from src.retrieval.hybrid_retriever import _reciprocal_rank_fusion

        doc_a = Document(page_content="doc A", metadata={"chunk_id": "aaa"})
        doc_b = Document(page_content="doc B", metadata={"chunk_id": "bbb"})
        doc_c = Document(page_content="doc C", metadata={"chunk_id": "ccc"})

        list1 = [("aaa", doc_a), ("bbb", doc_b)]
        list2 = [("bbb", doc_b), ("ccc", doc_c)]

        results = _reciprocal_rank_fusion(
            [list1, list2], weights=[0.6, 0.4], k=60
        )
        chunk_ids = [doc.metadata["chunk_id"] for doc, _ in results]
        assert "aaa" in chunk_ids
        assert "bbb" in chunk_ids
        assert "ccc" in chunk_ids

    def test_rrf_weights_must_sum_to_one(self):
        from src.retrieval.hybrid_retriever import _reciprocal_rank_fusion
        with pytest.raises(AssertionError):
            _reciprocal_rank_fusion([[], []], weights=[0.6, 0.6], k=60)

    def test_rrf_shared_doc_scores_higher(self):
        from src.retrieval.hybrid_retriever import _reciprocal_rank_fusion
        doc_shared = Document(page_content="shared", metadata={"chunk_id": "shared"})
        doc_only1 = Document(page_content="only1", metadata={"chunk_id": "only1"})

        list1 = [("shared", doc_shared), ("only1", doc_only1)]
        list2 = [("shared", doc_shared)]

        results = _reciprocal_rank_fusion(
            [list1, list2], weights=[0.5, 0.5], k=60
        )
        top_id = results[0][0].metadata["chunk_id"]
        assert top_id == "shared", "Doc appearing in both lists should rank first"


# ──────────────────────────────────────────────────────────────
# Phase 2: Citation Enforcement
# ──────────────────────────────────────────────────────────────

class TestCitationEnforcement:

    def _make_generator_with_mock_llm(self, llm_response: str):
        from src.generation.generator import CitationEnforcedGenerator
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content=llm_response)
        return CitationEnforcedGenerator(llm=mock_llm)

    def test_refused_when_no_chunks(self):
        gen = self._make_generator_with_mock_llm("some answer")
        response = gen.generate("what is X?", chunks=[])
        assert response.refused is True
        assert response.citations == []

    def test_refused_when_llm_says_insufficient(self):
        gen = self._make_generator_with_mock_llm("INSUFFICIENT_EVIDENCE")
        chunk = Document(
            page_content="Some content",
            metadata={"chunk_id": "abc123456789", "source": "doc.pdf"},
        )
        response = gen.generate("what is X?", chunks=[chunk])
        assert response.refused is True

    def test_citations_parsed_correctly(self):
        chunk_id = "a1b2c3d4e5f6"
        chunk = Document(
            page_content="The sky is blue.",
            metadata={"chunk_id": chunk_id, "source": "science.pdf", "page": 3},
        )
        llm_answer = f"The sky appears blue [{chunk_id}] due to scattering."
        gen = self._make_generator_with_mock_llm(llm_answer)
        response = gen.generate("Why is the sky blue?", chunks=[chunk])

        assert response.refused is False
        assert len(response.citations) == 1
        assert response.citations[0].chunk_id == chunk_id
        assert response.citations[0].source == "science.pdf"
        assert response.citations[0].page == 3

    def test_refused_when_no_valid_citation_ids(self):
        chunk = Document(
            page_content="Some content",
            metadata={"chunk_id": "realid123456", "source": "doc.pdf"},
        )
        # LLM cites a non-existent chunk_id
        gen = self._make_generator_with_mock_llm(
            "The answer is X [fakeid123456]."
        )
        response = gen.generate("question", chunks=[chunk])
        assert response.refused is True


# ──────────────────────────────────────────────────────────────
# Phase 3: Golden dataset loading
# ──────────────────────────────────────────────────────────────

class TestGoldenDataset:

    def test_load_valid_dataset(self, tmp_path):
        from src.evaluation.evaluator import load_golden_dataset
        data = [
            {"id": "q1", "question": "What is X?", "ground_truth": "X is Y."},
            {"id": "q2", "question": "How does Z work?", "ground_truth": "Z works by..."},
        ]
        dataset_path = tmp_path / "golden.json"
        dataset_path.write_text(json.dumps(data))
        loaded = load_golden_dataset(str(dataset_path))
        assert len(loaded) == 2
        assert loaded[0]["question"] == "What is X?"

    def test_missing_required_key_raises(self, tmp_path):
        from src.evaluation.evaluator import load_golden_dataset
        data = [{"id": "q1", "question": "What is X?"}]  # Missing ground_truth
        dataset_path = tmp_path / "bad.json"
        dataset_path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="ground_truth"):
            load_golden_dataset(str(dataset_path))
