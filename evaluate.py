"""
evaluate.py  –  RAGAS Evaluation Layer
=======================================
Loads test_questions.json, runs every question through the RAG pipeline,
then scores the results with RAGAS 0.1.9.

Metrics computed
────────────────
  faithfulness        – is the answer grounded in the retrieved contexts?
  answer_relevancy    – does the answer actually address the question?
  context_precision   – are the retrieved chunks ranked correctly?
  context_recall      – do the contexts cover the ground-truth answer?

Output
──────
  eval_results/results_<timestamp>.csv   – per-question scores
  eval_results/summary_<timestamp>.json  – mean scores + metadata

NOTE: one extra package is required for Gemini ↔ RAGAS integration:
      pip install langchain-google-genai==1.0.6
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from tqdm import tqdm

# ── RAGAS imports ─────────────────────────────────────────────────────────────
from ragas import evaluate as ragas_evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

# ── LangChain × Google wrapper (bridges Gemini to RAGAS) ─────────────────────
try:
    from langchain_google_genai import (
        ChatGoogleGenerativeAI,
        GoogleGenerativeAIEmbeddings,
    )
except ImportError:
    print(
        "[ERROR] langchain-google-genai is required for RAGAS × Gemini evaluation.\n"
        "        Run:  pip install langchain-google-genai==1.0.6"
    )
    sys.exit(1)

# ── local pipeline ────────────────────────────────────────────────────────────
from rag_pipeline import RAGPipeline

# ── setup ─────────────────────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("eval_results")
RESULTS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: configure RAGAS metrics to use Gemini instead of OpenAI
# ─────────────────────────────────────────────────────────────────────────────

def configure_ragas_for_gemini(api_key: str) -> None:
    """
    Point every RAGAS metric at Gemini 1.5 Flash (LLM) and
    embedding-001 (embeddings) so no OpenAI key is needed.
    """
    logger.info("Configuring RAGAS metrics to use Gemini 1.5 Flash…")

    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.0,          # deterministic evaluation
            convert_system_message_to_human=True,  # Gemini quirk
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
        )
    )

    # Inject LLM into every metric that needs one
    for metric in [faithfulness, answer_relevancy, context_precision, context_recall]:
        metric.llm = llm

    # answer_relevancy also needs an embedding model to compute semantic similarity
    answer_relevancy.embeddings = embeddings

    logger.info("RAGAS metrics configured.")


# ─────────────────────────────────────────────────────────────────────────────
#  Step 1 – run the pipeline over all test questions
# ─────────────────────────────────────────────────────────────────────────────

def collect_pipeline_outputs(
    pipeline: RAGPipeline,
    test_cases: List[Dict[str, str]],
) -> Dict[str, List[Any]]:
    """
    Run each question through the RAG pipeline and collect the outputs
    in the format RAGAS expects.

    Args:
        pipeline:   Initialised RAGPipeline instance.
        test_cases: List of dicts with 'question' and 'ground_truth' keys.

    Returns:
        Dict with lists: questions, answers, contexts, ground_truths.
    """
    questions: List[str] = []
    answers: List[str] = []
    contexts: List[List[str]] = []
    ground_truths: List[str] = []

    failed: List[int] = []

    logger.info(f"Running pipeline over {len(test_cases)} test questions…")

    for i, case in enumerate(tqdm(test_cases, desc="Pipeline queries", unit="q")):
        question = case.get("question", "").strip()
        ground_truth = case.get("ground_truth", "").strip()

        if not question:
            logger.warning(f"Test case {i} has an empty question – skipping.")
            continue

        try:
            result = pipeline.query(question)

            questions.append(question)
            answers.append(result["answer"])
            # RAGAS expects a list-of-strings per question
            contexts.append(result["contexts"])
            ground_truths.append(ground_truth)

        except Exception as exc:
            logger.error(f"Query failed for test case {i} ({question!r}): {exc}")
            failed.append(i)
            # Store empty placeholders so the index still aligns with ground truths
            questions.append(question)
            answers.append("")
            contexts.append([""])
            ground_truths.append(ground_truth)

    if failed:
        logger.warning(f"{len(failed)} queries failed: indices {failed}")

    logger.info(f"Collected outputs for {len(questions)} questions.")
    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Step 2 – run RAGAS evaluation
# ─────────────────────────────────────────────────────────────────────────────

def run_ragas_evaluation(data: Dict[str, List[Any]]) -> pd.DataFrame:
    """
    Pass the collected pipeline outputs to RAGAS and return a DataFrame
    with per-question scores for all four metrics.

    Args:
        data: Dict returned by collect_pipeline_outputs().

    Returns:
        DataFrame with columns: question, faithfulness, answer_relevancy,
        context_precision, context_recall, answer (for reference).
    """
    logger.info("Building RAGAS dataset…")
    dataset = Dataset.from_dict(data)

    logger.info("Running RAGAS evaluation (may take several minutes)…")
    result = ragas_evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    # Convert to pandas DataFrame for easy inspection / export
    df = result.to_pandas()
    logger.info(f"RAGAS evaluation complete. Shape: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  Step 3 – save and summarise results
# ─────────────────────────────────────────────────────────────────────────────

def save_results(df: pd.DataFrame, timestamp: str) -> Dict[str, Path]:
    """
    Write per-question CSV and summary JSON to eval_results/.

    Args:
        df:        DataFrame from run_ragas_evaluation().
        timestamp: ISO-style timestamp string for file naming.

    Returns:
        Dict mapping 'csv' and 'json' to their output paths.
    """
    csv_path = RESULTS_DIR / f"results_{timestamp}.csv"
    json_path = RESULTS_DIR / f"summary_{timestamp}.json"

    # Per-question scores
    df.to_csv(csv_path, index=False)
    logger.info(f"Per-question results saved → {csv_path}")

    # Metric columns (float columns only)
    metric_cols = [
        c for c in df.columns
        if c not in {"question", "answer", "contexts", "ground_truth"}
        and pd.api.types.is_float_dtype(df[c])
    ]

    summary: Dict[str, Any] = {
        "timestamp": timestamp,
        "num_questions": len(df),
        "metrics": {
            col: {
                "mean":   round(float(df[col].mean()), 4),
                "median": round(float(df[col].median()), 4),
                "min":    round(float(df[col].min()), 4),
                "max":    round(float(df[col].max()), 4),
                "std":    round(float(df[col].std()), 4),
            }
            for col in metric_cols
        },
    }

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info(f"Summary saved → {json_path}")

    return {"csv": csv_path, "json": json_path}


def print_summary(df: pd.DataFrame) -> None:
    """Print a formatted summary table to stdout."""
    metric_cols = [
        c for c in df.columns
        if c not in {"question", "answer", "contexts", "ground_truth"}
        and pd.api.types.is_float_dtype(df[c])
    ]

    print("\n" + "=" * 60)
    print("  RAGAS Evaluation Summary")
    print("=" * 60)
    print(f"  Questions evaluated : {len(df)}")
    print()
    print(f"  {'Metric':<25}  {'Mean':>6}  {'Min':>6}  {'Max':>6}")
    print(f"  {'─'*25}  {'─'*6}  {'─'*6}  {'─'*6}")
    for col in metric_cols:
        print(
            f"  {col:<25}  {df[col].mean():>6.4f}  "
            f"{df[col].min():>6.4f}  {df[col].max():>6.4f}"
        )
    print("=" * 60 + "\n")

    # Flag any questions with low faithfulness (< 0.5) as a debugging aid
    if "faithfulness" in df.columns:
        low = df[df["faithfulness"] < 0.5]
        if not low.empty:
            print(f"  ⚠  {len(low)} question(s) with faithfulness < 0.5:")
            for _, row in low.iterrows():
                print(f"     • {row['question'][:80]}  (score={row['faithfulness']:.4f})")
            print()


# ─────────────────────────────────────────────────────────────────────────────
#  Entry-point
# ─────────────────────────────────────────────────────────────────────────────

def main(
    test_questions_path: str = "test_questions.json",
    data_dir: str = "./data",
    chroma_dir: str = "./chroma_db",
    collection_name: str = "rag_papers",
    nodes_cache_path: str = "./nodes_cache.pkl",
) -> None:
    # ── validate env ──────────────────────────────────────────────────────────
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logger.error("GOOGLE_API_KEY not found in environment / .env file.")
        sys.exit(1)

    # ── load test questions ───────────────────────────────────────────────────
    tq_path = Path(test_questions_path)
    if not tq_path.exists():
        logger.error(f"Test questions file not found: {tq_path}")
        sys.exit(1)

    with open(tq_path, "r", encoding="utf-8") as fh:
        test_cases: List[Dict[str, str]] = json.load(fh)

    if not test_cases:
        logger.error("test_questions.json is empty.")
        sys.exit(1)

    logger.info(f"Loaded {len(test_cases)} test questions from '{tq_path}'.")

    # ── initialise RAG pipeline ───────────────────────────────────────────────
    logger.info("Initialising RAG pipeline…")
    pipeline = RAGPipeline(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        cache_path=nodes_cache_path,
    )
    pipeline.build_index()   # no-op if already indexed

    # ── collect pipeline outputs ──────────────────────────────────────────────
    raw_data = collect_pipeline_outputs(pipeline, test_cases)

    # ── configure RAGAS to use Gemini ─────────────────────────────────────────
    configure_ragas_for_gemini(api_key)

    # ── run RAGAS evaluation ──────────────────────────────────────────────────
    results_df = run_ragas_evaluation(raw_data)

    # ── save results ──────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = save_results(results_df, timestamp)

    # ── print summary ─────────────────────────────────────────────────────────
    print_summary(results_df)

    print(f"  Full results : {paths['csv']}")
    print(f"  Summary JSON : {paths['json']}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline with RAGAS metrics."
    )
    parser.add_argument(
        "--questions",
        default="test_questions.json",
        help="Path to test_questions.json (default: test_questions.json)",
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Directory containing PDF files (default: ./data)",
    )
    parser.add_argument(
        "--chroma-dir",
        default="./chroma_db",
        help="ChromaDB persistence directory (default: ./chroma_db)",
    )
    parser.add_argument(
        "--collection",
        default="rag_papers",
        help="ChromaDB collection name (default: rag_papers)",
    )
    args = parser.parse_args()

    main(
        test_questions_path=args.questions,
        data_dir=args.data_dir,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
    )
