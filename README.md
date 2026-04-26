# DocuMind — Production RAG System

A domain-specific "Ask My Docs" system built with hybrid retrieval, cross-encoder reranking, citation enforcement, and a CI-gated evaluation pipeline.

## 🏗️ Architecture

**Phase 1 — Fundamentals**
- Ingests PDF, Markdown, and web pages
- Chunks documents into 500–800 tokens with 100-token overlap
- Stores embeddings in ChromaDB
- Retrieves top-k chunks and generates cited answers

**Phase 2 — Production Quality**
- Hybrid retrieval: BM25 keyword search + vector semantic search (RRF fusion)
- Cross-encoder reranking (sentence-transformers)
- Citation enforcement: declines to answer if chunks don't support the response
- Versioned config file for all tunables

**Phase 3 — Evaluation**
- Golden dataset (50–200 verified Q&A pairs)
- RAGAS metrics: faithfulness, answer relevancy, context precision, context recall
- CI pipeline gates every push to main — fails build if scores drop below threshold

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| Framework | LangChain |
| Vector Store | ChromaDB |
| LLM | Groq (Llama 3.1 8B) |
| Embeddings | HuggingFace sentence-transformers |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Evaluation | RAGAS |
| CI | GitHub Actions |

## 🚀 Getting Started

**1. Clone the repo**
```bash
git clone https://github.com/chidvilash333/ask-my-docs-rag.git
cd ask-my-docs-rag
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Set up environment variables**
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

**4. Run Phase 1 (basic pipeline)**
```bash
python main.py
```

**5. Run Phase 2 (full production pipeline)**
```bash
python chat.py
```

**6. Run evaluation**
```bash
python -m src.evaluation.evaluator --config config/config.yaml
```

**7. Run tests**
```bash
pytest tests/ -v
```

## 📁 Project Structure

rag_project/
├── src/
│   ├── ingestion/        # PDF, Markdown, web loaders + chunker
│   ├── retrieval/        # Vector store, BM25, hybrid retriever, reranker
│   ├── generation/       # Citation-enforced answer generator
│   ├── pipeline/         # Phase 1 and Phase 2 pipelines
│   ├── evaluation/       # RAGAS evaluator
│   └── utils/            # Config loader
├── evaluation/
│   ├── golden_dataset.json
│   └── generate_golden_dataset.py
├── config/
│   └── config.yaml       # All tunables versioned here
├── tests/                # Unit tests
├── .github/workflows/    # CI evaluation gate
├── main.py               # Phase 1 entry point
├── chat.py               # Phase 2 interactive chat
└── requirements.txt

## 🔑 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq API key for LLM |
| `COHERE_API_KEY` | Optional | Only if using Cohere reranker |
| `OPENAI_API_KEY` | Optional | Only if using OpenAI embeddings |