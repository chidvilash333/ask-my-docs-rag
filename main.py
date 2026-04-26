import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from src.utils.config import load_config
from src.pipeline.phase1_pipeline import Phase1Pipeline

cfg = load_config("config/config.yaml")
pipeline = Phase1Pipeline(cfg)

print("\n=== INGESTING DOCUMENTS ===")
count = pipeline.ingest(["docs/sample.md"])
print(f"Indexed {count} chunks. Total in store: {pipeline.collection_size()}")

print("\n=== ASKING A QUESTION ===")
response = pipeline.ask("What is the refund policy?")
print(response.format_answer_with_citations())
