"""
src/evaluation/evaluator.py — Phase 3 evaluation with RAGAS + Groq
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def load_golden_dataset(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        dataset = json.load(f)
    required_keys = {"question", "ground_truth"}
    for i, item in enumerate(dataset):
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(f"Golden dataset item {i} missing keys: {missing}")
    logger.info("Loaded %d golden Q&A pairs from %s", len(dataset), path)
    return dataset


def run_pipeline_on_dataset(pipeline, dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records = []
    total = len(dataset)
    for i, item in enumerate(dataset, 1):
        question = item["question"]
        ground_truth = item["ground_truth"]
        logger.info("[%d/%d] Evaluating: %.80s", i, total, question)
        try:
            response = pipeline.ask(question)
            contexts = [c.page_content for c in response.retrieved_chunks] if response.retrieved_chunks else []
            records.append({
                "question": question,
                "answer": response.answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
                "refused": response.refused,
            })
        except Exception as exc:
            logger.error("Pipeline failed on question %d: %s", i, exc, exc_info=True)
            records.append({
                "question": question,
                "answer": "ERROR",
                "contexts": [],
                "ground_truth": ground_truth,
                "refused": False,
                "error": str(exc),
            })
    logger.info("Pipeline evaluation complete. %d records generated.", len(records))
    return records


def evaluate_with_ragas(records: List[Dict[str, Any]], metrics: List[str]) -> Dict[str, float]:
    try:
        from ragas import evaluate
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_groq import ChatGroq
        from langchain_huggingface import HuggingFaceEmbeddings
        from datasets import Dataset
    except ImportError as e:
        raise ImportError(f"Missing dependency: {e}") from e

    # Initialise metric objects (required in RAGAS v0.2+)
    metric_map = {
        "faithfulness": Faithfulness(),
        "answer_relevancy": AnswerRelevancy(),
        "context_precision": ContextPrecision(),
        "context_recall": ContextRecall(),
    }
    selected_metrics = [metric_map[m] for m in metrics if m in metric_map]

    valid_records = [
        r for r in records
        if r.get("answer") != "ERROR" and not r.get("refused", False)
    ]
    refused_count = sum(1 for r in records if r.get("refused", False))

    logger.info(
        "Evaluating %d/%d records (%d refused, %d errors)",
        len(valid_records), len(records), refused_count,
        len(records) - len(valid_records) - refused_count,
    )

    if not valid_records:
        logger.error("No valid records to evaluate")
        return {m: 0.0 for m in metrics}

    hf_dataset = Dataset.from_list([
        {
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["contexts"],
            "ground_truth": r["ground_truth"],
        }
        for r in valid_records
    ])

    # LLM for RAGAS (Groq - free)
    llm = LangchainLLMWrapper(
        ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0,
            api_key=os.environ.get("GROQ_API_KEY"),
        )
    )

    # Embeddings for RAGAS (local - free)
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )

    result = evaluate(
        dataset=hf_dataset,
        metrics=selected_metrics,
        llm=llm,
        embeddings=embeddings,
    )

# Extract scores from RAGAS result (v0.2+ compatible)
    df = result.to_pandas()
    print("RAGAS columns:", list(df.columns))
    numeric_cols = df.select_dtypes(include="number").mean().to_dict()
    print("RAGAS scores:", numeric_cols)

    key_map = {}
    for m in metrics:
        for k in numeric_cols.keys():
            if m.lower().replace("_", "") in k.lower().replace("_", ""):
                key_map[m] = k
                break

    scores = {m: float(numeric_cols.get(key_map.get(m, m), 0.0)) for m in metrics}    
    scores["refusal_rate"] = refused_count / max(len(records), 1)
    return scores


def check_thresholds(scores: Dict[str, float], cfg: Dict[str, Any]) -> bool:
    eval_cfg = cfg["evaluation"]
    thresholds = {
        "faithfulness": eval_cfg.get("faithfulness_threshold", 0.75),
        "answer_relevancy": eval_cfg.get("answer_relevancy_threshold", 0.70),
    }

    print("\n" + "=" * 60)
    print("RAG EVALUATION RESULTS")
    print(f"Config version: {cfg.get('config_version', 'unknown')}")
    print(f"Timestamp: {datetime.utcnow().isoformat()}Z")
    print("=" * 60)

    all_passed = True
    for metric, score in scores.items():
        threshold = thresholds.get(metric)
        if threshold is not None:
            passed = score >= threshold
            status = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False
        else:
            status = "INFO"
        threshold_str = f" (threshold: {threshold:.2f})" if threshold else ""
        print(f"  {metric:<25} {score:.4f}{threshold_str}  {status}")

    print("=" * 60)
    print("ALL THRESHOLDS PASSED" if all_passed else "THRESHOLD FAILURES — CI gate blocked.")
    print()
    return all_passed


def run_evaluation(pipeline, cfg: Dict[str, Any], results_output_dir: Optional[str] = None) -> Dict[str, float]:
    eval_cfg = cfg["evaluation"]
    dataset = load_golden_dataset(eval_cfg["golden_dataset_path"])
    records = run_pipeline_on_dataset(pipeline, dataset)
    scores = evaluate_with_ragas(records=records, metrics=eval_cfg["metrics"])

    out_dir = Path(results_output_dir or eval_cfg.get("results_path", "./evaluation/results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    results_file = out_dir / f"eval_{timestamp}.json"

    output = {
        "config_version": cfg.get("config_version"),
        "timestamp": timestamp,
        "scores": scores,
        "records": records,
    }
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    logger.info("Results saved to %s", results_file)
    passed = check_thresholds(scores, cfg)

    in_ci = os.environ.get("CI", "").lower() in ("true", "1", "yes")
    if in_ci and not passed:
        sys.exit(1)

    return scores


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--pipeline", choices=["phase1", "phase2"], default="phase2")
    parser.add_argument("--sources", default="docs/sample.md")
    args = parser.parse_args()

    from src.utils.config import load_config

    cfg = load_config(args.config)

    if args.pipeline == "phase2":
        from src.pipeline.phase2_pipeline import Phase2Pipeline
        pipeline = Phase2Pipeline(cfg)
    else:
        from src.pipeline.phase1_pipeline import Phase1Pipeline
        pipeline = Phase1Pipeline(cfg)

    # Ingest documents BEFORE evaluating
    print(f"\nIngesting: {args.sources}")
    pipeline.ingest([args.sources])
    print("Ingestion done. Starting evaluation...\n")

    run_evaluation(pipeline, cfg)