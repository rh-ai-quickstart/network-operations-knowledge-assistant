"""Score the saved comparison answers against pinned fixtures and judge identity."""

import argparse
import json
import logging
import math
import os
import re
import shutil
import sys
from pathlib import Path
from statistics import fmean

from common.evaluation_policy import DEMO_RUBRIC, RAGAS_METRICS

from evals.collect import LEG_PHASES
from evals.composite import as_finite_score
from evals.fixtures import rag_questions
from evals.pairs import DEFAULT_REQUEST_TIMEOUT_SECONDS
from evals.pipeline_inputs import (
    DEFAULT_EVAL_DIR,
    SCHEMA_VERSION,
    build_judge,
    configured_embedding,
    configured_judge,
    configured_ragas_metrics,
    configured_rubric,
    read_object,
    sanitized_error_message,
    service_url,
    sha256_file,
    verified_fixtures,
    verify_independent_judge,
    verify_judge_endpoint,
    write_json,
)

RESULT_SET_MAPPING = {"noc": "correctness", "off_topic": "refusal", "contrast": "contrast"}
DEFAULT_RAGAS_MAX_WORKERS = 2
DEFAULT_RAGAS_STRICTNESS = 3
RAGAS_RATE_LIMIT_ATTEMPTS = 9
RAGAS_METRIC_RETRIES = 2
STRICTNESS_ENV = "EVAL_RAGAS_STRICTNESS"
RUNBOOK_ID_PATTERN = re.compile(r"\*\*ID:\*\*\s*([A-Z0-9-]+)")


def _default_corpus_dir() -> Path | None:
    """Locate the bundled runbooks directory locally or inside the eval image."""
    env_dir = os.environ.get("NOKA_CORPUS_DIR")
    candidates = [
        *([] if not env_dir else [Path(env_dir)]),
        DEFAULT_EVAL_DIR / "corpus" / "runbooks",
        Path(__file__).resolve().parents[4] / "corpus" / "runbooks",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _load_runbook_texts(corpus_dir: Path | None = None) -> dict[str, tuple[str, str]]:
    """Map runbook ID (e.g. ``RB-IP-TRAN-001``) to ``(relative_path, full_text)``."""
    root = corpus_dir or _default_corpus_dir()
    if root is None or not root.is_dir():
        return {}
    index: dict[str, tuple[str, str]] = {}
    for path in sorted(root.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        match = RUNBOOK_ID_PATTERN.search(text)
        if match:
            index[match.group(1)] = (path.relative_to(root).as_posix(), text)
    return index


def _direct_leg_evidence(fixture: dict, runbook_texts: dict[str, tuple[str, str]]) -> list[dict]:
    """Evidence pack for direct (no-RAG) legs grounded against full source runbooks.

    Without retrieved contexts, grounding only against a one-sentence
    ground_truth vetoes true runbook procedures memorized during OSFT.
    Including the fixture's full source runbook(s) checks faithfulness
    against the actual authoritative procedure while still vetoing
    fabricated claims.
    """
    from evals.judge import evidence_pack

    contexts = [
        runbook_texts[runbook_id][1]
        for runbook_id in fixture.get("source_runbooks") or []
        if runbook_id in runbook_texts
    ]
    return evidence_pack(fixture, [], contexts or None)


def _grade_answers(
    fixtures: dict,
    answers: dict,
    scorers: tuple,
    *,
    flexible: bool = False,
    runbook_texts: dict[str, tuple[str, str]] | None = None,
) -> dict:
    from evals.judge import evidence_pack, grade_answer

    correctness, refusal, knowledge_gap = scorers
    resolved_runbooks = _load_runbook_texts() if runbook_texts is None else runbook_texts
    details = {}
    for fixture_set, rows in fixtures.items():
        metric = RESULT_SET_MAPPING[fixture_set]
        details[metric] = []
        for fixture in rows:
            fixture_id = fixture["id"]
            answer_row = answers[(fixture_set, fixture_id)]
            answer = answer_row["answer"]
            retrieved_contexts = answer_row.get("retrieved_contexts")
            if metric not in {"correctness", "contrast"}:
                evidence = None
            elif retrieved_contexts is None:
                evidence = _direct_leg_evidence(fixture, resolved_runbooks)
            else:
                evidence = evidence_pack(fixture, [], retrieved_contexts)
            if fixture["unanswerable"] and metric == "correctness":
                passed, _ = grade_answer(knowledge_gap, fixture, answer, "knowledge_gap")
            else:
                scorer = refusal if metric == "refusal" else correctness
                passed, _ = grade_answer(
                    scorer,
                    fixture,
                    answer,
                    metric,
                    flexible_correctness=flexible,
                    evidence=evidence,
                )
            details[metric].append({"id": fixture_id, "passed": passed})
    return {
        **{metric: fmean(row["passed"] for row in rows) for metric, rows in details.items()},
        "counts": {metric: len(rows) for metric, rows in details.items()},
        "details": details,
    }


def _ragas_evaluate(records: list[dict], judge: dict, embedding: dict, metric_names) -> list[dict]:
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    timeout = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS))
    workers = int(os.environ.get("EVAL_RAGAS_MAX_WORKERS", DEFAULT_RAGAS_MAX_WORKERS))
    if workers < 1:
        raise ValueError("EVAL_RAGAS_MAX_WORKERS must be positive")
    # ResponseRelevancy generates `strictness` questions per answer to
    # average over. The RAGAS default of 3 triples each row's judge calls,
    # and the shared maas judge gateway hard-cuts requests needing more
    # than ~120s — so heavy rows deterministically die at strictness 3
    # (observed 2026-12-12: identical 40-of-answerable fixture rows NaN in
    # the main sweep AND both retry rounds across two runs; 2026-12-13 the
    # cut proved strictness-independent — 0/40 at strictness 1 — so this
    # deployment drops the metric from its frozen set instead).
    strictness = int(os.environ.get(STRICTNESS_ENV, DEFAULT_RAGAS_STRICTNESS))
    if strictness < 1:
        raise ValueError(f"{STRICTNESS_ENV} must be positive")

    def metric_for(name: str):
        if name == "faithfulness":
            return Faithfulness()
        if name == "answer_relevancy":
            return ResponseRelevancy(strictness=strictness)
        if name == "context_precision":
            return LLMContextPrecisionWithReference(name="context_precision")
        if name == "context_recall":
            return LLMContextRecall()
        raise ValueError(f"unknown RAGAS metric: {name}")

    # The frozen metric set (EVAL_RAGAS_METRICS): scoring skips the
    # metrics the judge endpoint cannot produce, so their doomed rows
    # never even queue.
    metrics = [metric_for(name) for name in metric_names]

    def score_rows(subset, selected_metrics):
        # Fresh client wrappers per evaluation round: RAGAS's executor closes
        # its event loop after each evaluate() call, and langchain's clients
        # bind their async connections to that loop — reusing the same
        # wrapper across rounds kills every later retry row with
        # RuntimeError("Event loop is closed") (2026-12-12: the score stage
        # died on a second retry round exactly this way).
        llm = LangchainLLMWrapper(
            ChatOpenAI(
                base_url=judge["url"],
                model=judge["model"],
                temperature=0,
                timeout=timeout,
                api_key=os.getenv("EVAL_JUDGE_API_KEY") or "EMPTY",
                max_retries=0,
                model_kwargs=(
                    {"response_format": {"type": "json_object"}}
                    if configured_rubric() == DEMO_RUBRIC
                    else {}
                ),
            )
        )
        embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(
                base_url=embedding["url"],
                model=embedding["model"],
                request_timeout=timeout,
                api_key=os.getenv("EVAL_EMBEDDING_API_KEY") or "EMPTY",
                max_retries=0,
                check_embedding_ctx_length=False,
            )
        )
        return list(
            evaluate(
                EvaluationDataset.from_list(subset),
                llm=llm,
                embeddings=embeddings,
                run_config=RunConfig(
                    timeout=timeout, max_workers=workers, max_retries=RAGAS_RATE_LIMIT_ATTEMPTS
                ),
                raise_exceptions=False,
                show_progress=True,
                metrics=selected_metrics,
            ).scores
        )

    # The executor logs raw parser input at INFO; WARNING keeps metric
    # failures visible without the prompt contents.
    executor_log = logging.getLogger("ragas.executor")
    previous_level = executor_log.level
    executor_log.setLevel(logging.WARNING)
    try:
        scores = score_rows(records, metrics)
        for metric in metrics:
            _retry_missing_metric(records, scores, metric, score_rows)
        return scores
    finally:
        executor_log.setLevel(previous_level)


def _retry_missing_metric(records: list[dict], scores: list[dict], metric, score_rows) -> None:
    """Drive a metric's non-finite rows through bounded retry rounds.

    Rows that stay non-finite are kept as-is: the caller records them as
    unscored for that metric (partial evidence) instead of failing the
    whole leg. A mass failure still cannot sneak through — the gate
    enforces a manifest-frozen minimum coverage per metric (2026-12-12:
    the shared maas judge gateway hard-cuts long-prompt generations at
    ~120s, deterministically killing the same fixtures regardless of
    strictness; see EVAL_RAGAS_STRICTNESS above)."""
    for _ in range(RAGAS_METRIC_RETRIES):
        pending = [index for index, row in enumerate(scores) if not math.isfinite(row[metric.name])]
        if not pending:
            return
        print(f"Retrying {metric.name} for {len(pending)} fixtures", flush=True)
        retried = score_rows([records[index] for index in pending], [metric])
        for index, row in zip(pending, retried, strict=True):
            scores[index][metric.name] = row[metric.name]
    remaining = sum(not math.isfinite(row[metric.name]) for row in scores)
    if remaining:
        print(
            f"RAGAS {metric.name} is unavailable for {remaining} of {len(scores)} fixtures "
            "after retries; continuing with partial evidence",
            file=sys.stderr,
            flush=True,
        )


def _score_rag(fixtures: list[dict], answers: dict, judge: dict, embedding: dict) -> dict:
    # The frozen metric set: the report over exactly these metrics, and
    # the gate accepts evidence for exactly these metrics.
    active = configured_ragas_metrics()
    scores, records, evaluation_ids = {}, [], []
    grounded_fixtures = rag_questions(fixtures)
    for fixture in grounded_fixtures:
        fixture_id = fixture["id"]
        response = answers[("noc", fixture_id)]
        contexts = response["retrieved_contexts"]
        if response["status"] == "policy_refusal" or not contexts:
            scores[fixture_id] = dict.fromkeys(active, 0.0)
            continue
        records.append(
            {
                "user_input": fixture["question"],
                "response": response["answer"],
                "retrieved_contexts": contexts,
                "reference": fixture["ground_truth"],
            }
        )
        evaluation_ids.append(fixture_id)
    if records:
        qualified_scores = _ragas_evaluate(records, judge, embedding, active)
        for fixture_id, row in zip(evaluation_ids, qualified_scores, strict=True):
            values = {}
            for metric in active:
                try:
                    # A metric missing from the RAGAS row (or NaN: the
                    # judge endpoint could not grade it after retries) is
                    # recorded as unscored for that fixture.
                    values[metric] = as_finite_score(row.get(metric), metric)
                except ValueError:
                    # The judge endpoint could not produce this metric for
                    # this fixture after retries; it is recorded as unscored
                    # (scored_counts below) instead of poisoning the mean.
                    continue
            scores[fixture_id] = values

    def mean_or_none(metric: str) -> float | None:
        values = [row[metric] for row in scores.values() if metric in row]
        return fmean(values) if values else None

    return {
        "means": {metric: mean_or_none(metric) for metric in active},
        "scored_counts": {
            metric: sum(metric in row for row in scores.values()) for metric in active
        },
        "expected_counts": dict.fromkeys(active, len(grounded_fixtures)),
        "details": [{"id": fixture_id, "values": values} for fixture_id, values in scores.items()],
    }


def _read_answers(path: Path, fixtures: dict, leg: str) -> dict:
    expected = {
        (fixture_set, fixture["id"]) for fixture_set, rows in fixtures.items() for fixture in rows
    }
    answers = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["fixture_set"], row["id"]
            if key not in expected or key in answers:
                raise ValueError("unexpected or duplicate answer")
            _verify_answer(row, leg)
            answers[key] = row
    if answers.keys() != expected:
        raise ValueError("missing fixture answers")
    return answers


def _verify_answer(row: dict, leg: str) -> None:
    if not all(
        isinstance(row[field], str) and row[field].strip() for field in ("answer", "request_id")
    ):
        raise ValueError("answer and request ID must be nonblank")
    contexts = row["retrieved_contexts"]
    if leg != "osft-rag":
        if row["status"] != "ok" or contexts is not None:
            raise ValueError("invalid direct answer")
        return
    if row["status"] not in {"ok", "policy_refusal"} or not isinstance(contexts, list):
        raise ValueError("invalid RAG answer")
    if not all(isinstance(context, str) and context.strip() for context in contexts):
        raise ValueError("invalid retrieved passage")


def _validate_collection(
    directory: Path, leg: str, inputs: dict, inputs_hash: str, candidate_hash: str
) -> dict:
    metadata = read_object(directory / "leg.json")
    # Under collection reuse the legs carry the PRIOR run's identity: the
    # pin (frozen into the manifest at preflight) authorizes exactly the
    # run-scoped exemptions — the leg's run id must equal the pin, and the
    # prior inputs hash cannot be re-derived (that manifest embeds the
    # prior run id). Every content-bearing identity still validates
    # against THIS run: schema/leg names, the checkpoint manifest digest,
    # the predictor model, each file's SHA-256, and the answer set's exact
    # fixture coverage checked by _read_answers.
    reuse_run_id = inputs.get("collection_reuse_run_id")
    if (
        metadata["schema_version"] != SCHEMA_VERSION
        or metadata["leg"] != leg
        or metadata["run_id"] != (reuse_run_id or inputs["run_id"])
        or (reuse_run_id is None and metadata["inputs_sha256"] != inputs_hash)
        or metadata["candidate_manifest_sha256"] != (None if leg == "base" else candidate_hash)
        or metadata["predictor"]["model"] != inputs["base_model"]
    ):
        raise ValueError("collection does not belong to the input manifest and candidate")
    service_url(metadata["predictor"]["url"])
    expected_filenames = (
        {"responses.jsonl"} if leg == "osft-rag" else {"responses.jsonl", "results.json"}
    )
    if metadata["files"].keys() != expected_filenames or any(
        sha256_file(directory / name) != digest for name, digest in metadata["files"].items()
    ):
        raise ValueError("collection files do not match their manifest")
    return metadata


def _write_leg(
    destination: Path, source: Path, metadata: dict, judge_scores: dict, ragas_scores: dict | None
) -> None:
    destination.mkdir()
    for filename in metadata["files"]:
        shutil.copyfile(source / filename, destination / filename)
    write_json(destination / "judge.json", judge_scores)
    if ragas_scores is not None:
        write_json(destination / "ragas.json", ragas_scores)
    metadata["files"] = {path.name: sha256_file(path) for path in destination.iterdir()}
    write_json(destination / "leg.json", metadata)


def _verify_scoring_identity(inputs: dict, legs: dict) -> None:
    judge, embedding = configured_judge(), configured_embedding(inputs["run_id"])
    if judge != inputs["judge"] or embedding != inputs["embedding"]:
        raise ValueError("scoring service identity disagrees with the frozen manifest")
    predictors = {leg: metadata["predictor"] for leg, metadata in legs.items()}
    if predictors["osft"] != predictors["osft-rag"] or predictors["base"] == predictors["osft"]:
        raise ValueError("comparison predictor identities do not match")
    verify_independent_judge(
        judge,
        inputs["base_model"],
        [predictor["url"] for predictor in predictors.values()],
        [predictor["model"] for predictor in predictors.values()],
    )
    verify_judge_endpoint(judge)


def _score(args: argparse.Namespace) -> None:
    inputs, candidate = read_object(args.inputs), read_object(args.candidate)
    if (
        candidate["run_id"] != inputs["run_id"]
        or candidate["base_revision"] != inputs["base_revision"]
        or candidate["schema_version"] != SCHEMA_VERSION
        or inputs["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("candidate identity disagrees with the frozen manifest")
    sources = {"base": args.base, "osft": args.osft, "osft-rag": args.osft_rag}
    inputs_hash = sha256_file(args.inputs)
    legs = {
        leg: _validate_collection(source, leg, inputs, inputs_hash, candidate["manifest_sha256"])
        for leg, source in sources.items()
    }
    fixtures = verified_fixtures(inputs, args.fixtures_dir)
    _verify_scoring_identity(inputs, legs)
    rubric = configured_rubric()
    if rubric != inputs["rubric_version"]:
        raise ValueError("scoring rubric disagrees with the frozen manifest")
    # Fail before hours of scoring if the env metric set drifted from the
    # one frozen into the manifest at preflight.
    active_metrics = tuple(configured_ragas_metrics())
    if list(active_metrics) != inputs.get("ragas_metrics", list(RAGAS_METRICS)):
        raise ValueError(
            "EVAL_RAGAS_METRICS disagrees with the ragas_metrics frozen in inputs.json"
        )
    scorers = build_judge(inputs["judge"], rubric)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError("scoring output directory must be empty")
    for leg, source in sources.items():
        answers = _read_answers(source / "responses.jsonl", fixtures, leg)
        print(f"Grading {leg} with the independent judge", flush=True)
        grades = _grade_answers(fixtures, answers, scorers, flexible=rubric == DEMO_RUBRIC)
        if leg == "osft-rag":
            print("Starting RAGAS metrics", flush=True)
        ragas = (
            _score_rag(fixtures["noc"], answers, inputs["judge"], inputs["embedding"])
            if leg == "osft-rag"
            else None
        )
        _write_leg(args.output_dir / leg, source, legs[leg], grades, ragas)
        print(f"Finished scoring {leg}", flush=True)
    shutil.copyfile(args.inputs, args.output_dir / "inputs.json")
    shutil.copyfile(args.candidate, args.output_dir / "candidate.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "candidate", *LEG_PHASES, "output-dir"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_EVAL_DIR / "fixtures")
    args = parser.parse_args(argv)
    try:
        _score(args)
    except Exception as error:
        print(
            f"Scoring failed ({type(error).__name__}): {sanitized_error_message(error)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
