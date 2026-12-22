"""RAGAS runner: build eval pairs from the BFF and score RAG quality.

Requires the heavy runner dependencies: uv sync --group runners

Usage:
    evals-ragas --bff-url http://bff:8000 --output eval-results/ragas.json
"""

import argparse
import json
import os
import sys
from math import isfinite
from statistics import fmean

from evals.composite import RAGAS_METRICS
from evals.fixtures import load_questions
from evals.pairs import BffClient, build_eval_pairs

DEFAULT_TOP_K = 5


def _mean_metric(scores: list[float]) -> float | None:
    finite_scores = [score for score in scores if isfinite(score)]
    return fmean(finite_scores) if finite_scores else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bff-url", required=True, help="Base URL of the chat BFF")
    parser.add_argument(
        "--questions", default=None, help="Path to noc_questions.jsonl (default: shipped fixtures)"
    )
    parser.add_argument("--output", default="eval-results/ragas.json")
    parser.add_argument(
        "--model-api-url",
        default=None,
        help="OpenAI-compatible LLM endpoint for the RAGAS judge "
        "(default: EVAL_JUDGE_URL, else EVAL_MODEL_API_URL)",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Judge model name (default: EVAL_JUDGE_MODEL, else EVAL_MODEL_NAME)",
    )
    args = parser.parse_args(argv)

    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
    except ImportError as error:
        print(
            f"ragas dependencies missing ({error}). Install with: uv sync --group runners",
            file=sys.stderr,
        )
        return 2

    questions = [
        question
        for question in load_questions(args.questions)
        if question.get("requires_retrieval", True)
    ]
    bff = BffClient(args.bff_url)
    records = build_eval_pairs(questions, bff)

    # Prefer the independent judge endpoint over the model under test so the
    # runner does not self-judge; CLI flags override both env sources.
    judge_url = args.model_api_url or os.getenv("EVAL_JUDGE_URL") or os.getenv("EVAL_MODEL_API_URL")
    judge_model = args.model_name or os.getenv("EVAL_JUDGE_MODEL") or os.getenv("EVAL_MODEL_NAME")
    if not judge_url or not judge_model:
        print(
            "judge endpoint requires --model-api-url or EVAL_JUDGE_URL/EVAL_MODEL_API_URL, "
            "and --model-name or EVAL_JUDGE_MODEL/EVAL_MODEL_NAME",
            file=sys.stderr,
        )
        return 1
    judge = LangchainLLMWrapper(
        ChatOpenAI(
            base_url=judge_url,
            model=judge_model,
            api_key=os.getenv("EVAL_JUDGE_API_KEY")
            or os.environ.get("EVAL_MODEL_API_KEY", "EMPTY"),
        )
    )

    from datasets import Dataset

    embedding_url = os.environ.get("EVAL_EMBEDDING_API_URL")
    embeddings = (
        OpenAIEmbeddings(
            base_url=embedding_url,
            model=os.environ["EVAL_EMBEDDING_MODEL"],
            api_key=os.environ.get("EVAL_EMBEDDING_API_KEY", "EMPTY"),
            check_embedding_ctx_length=False,
        )
        if embedding_url
        else None
    )
    result = evaluate(Dataset.from_list(records), llm=judge, embeddings=embeddings)
    scores = {name: _mean_metric(result[name]) for name in RAGAS_METRICS}

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
    print(json.dumps(scores, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
