from src.utils.config import load_config
from src.pipeline.phase2_pipeline import Phase2Pipeline
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

cfg = load_config("config/config.yaml")
pipeline = Phase2Pipeline(cfg)

# ── ADD YOUR DOCUMENTS HERE ──────────────────────────
sources = [
    "docs/Letter.pdf",
    "docs/AI Project script.pdf",
    "docs/sample.md",
]
# ─────────────────────────────────────────────────────

print("Ingesting documents...")
pipeline.ingest(sources)
print(f"Ready! {len(sources)} documents indexed.")
print("Ask anything. Type 'quit' to exit.\n")

while True:
    question = input("You: ").strip()
    if question.lower() in ("quit", "exit", "q"):
        break
    if not question:
        continue

    response = pipeline.ask(question)

    if response.refused:
        print("Bot: No supporting evidence found in any document.\n")
    else:
        print(f"\nBot: {response.answer}\n")
        print("Citations:")
        for i, c in enumerate(response.citations, 1):
            page = f" (page {c.page})" if c.page else ""
            section = f" ({c.section})" if c.section else ""
            print(f"  [{i}] {c.source}{page}{section}")
        print()
