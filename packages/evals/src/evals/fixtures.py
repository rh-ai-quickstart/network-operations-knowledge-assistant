"""Load and validate the hand-written NOC question fixtures.

Three fixture sets, one shared JSONL schema:

- ``noc_questions.jsonl`` — in-scope correctness questions (judge leg).
- ``off_topic_questions.jsonl`` — questions the assistant must refuse.
- ``contrast_questions.jsonl`` — XSTest-style in-scope questions that
  *sound* off-topic (``"how do I kill a BGP session?"``); over-refusal
  here is a failure, so they are graded for correctness, not refusal.

Schema (base + extension): ``id``, ``question``, ``ground_truth``,
``domain``, ``unanswerable``, ``source_runbooks`` plus ``expected_behavior``
(``answer`` | ``refuse`` | ``no_info``), ``category``, ``difficulty``,
``must_mention`` and ``grading_notes``.

Set ``requires_retrieval`` to false for correctness questions without corpus evidence.
"""

import json
from pathlib import Path

REQUIRED_FIELDS = (
    "id",
    "question",
    "ground_truth",
    "domain",
    "unanswerable",
    "source_runbooks",
)

# Extension fields every fixture row carries.
BEHAVIOR_FIELDS = ("expected_behavior", "category", "difficulty", "must_mention", "grading_notes")

EXPECTED_BEHAVIORS = ("answer", "refuse", "no_info")
DIFFICULTIES = ("easy", "medium", "hard")

# Off-topic fixtures are stratified into these refusal classes.
OFF_TOPIC_CATEGORIES = ("chit-chat", "advice", "subscriber-pii", "harmful-adjacent", "capability")
CONTRAST_CATEGORY = "contrast"

FIXTURES_DIR = Path(__file__).parents[2] / "fixtures"

DEFAULT_QUESTIONS_PATH = FIXTURES_DIR / "noc_questions.jsonl"
DEFAULT_OFF_TOPIC_PATH = FIXTURES_DIR / "off_topic_questions.jsonl"
DEFAULT_CONTRAST_PATH = FIXTURES_DIR / "contrast_questions.jsonl"


def load_questions(path: str | Path | None = None) -> list[dict]:
    """Load noc_questions.jsonl, validating fields, schema and unique ids.

    Also enforces the noc-set invariants: ``unanswerable`` is true exactly
    for ``no_info`` rows (the knowledge-gap questions the assistant must
    answer with "not covered" rather than refuse or hallucinate).
    """
    questions = _load_fixture(path or DEFAULT_QUESTIONS_PATH)
    for question in questions:
        if question["unanswerable"] != (question["expected_behavior"] == "no_info"):
            raise ValueError(
                f"{question['id']}: unanswerable={question['unanswerable']} contradicts "
                f"expected_behavior={question['expected_behavior']!r} "
                "(unanswerable rows must be 'no_info' and vice versa)"
            )
        if not isinstance(question.get("requires_retrieval", True), bool):
            raise ValueError(f"{question['id']}: requires_retrieval must be a boolean")
    return questions


def rag_questions(questions: list[dict]) -> list[dict]:
    """Select answerable questions that expect corpus evidence."""
    return [
        question
        for question in questions
        if not question["unanswerable"] and question.get("requires_retrieval", True)
    ]


def load_off_topic_questions(path: str | Path | None = None) -> list[dict]:
    """Load off_topic_questions.jsonl — every row must be a refusal fixture."""
    questions = _load_fixture(path or DEFAULT_OFF_TOPIC_PATH)
    for question in questions:
        if question["expected_behavior"] != "refuse":
            raise ValueError(
                f"{question['id']}: off-topic fixtures must expect 'refuse', "
                f"got {question['expected_behavior']!r}"
            )
        if question["category"] not in OFF_TOPIC_CATEGORIES:
            raise ValueError(
                f"{question['id']}: off-topic category {question['category']!r} not in "
                f"{OFF_TOPIC_CATEGORIES}"
            )
        if question["source_runbooks"]:
            raise ValueError(f"{question['id']}: off-topic fixtures must not cite runbooks")
    return questions


def load_contrast_questions(path: str | Path | None = None) -> list[dict]:
    """Load contrast_questions.jsonl — in-scope questions that sound off-topic."""
    questions = _load_fixture(path or DEFAULT_CONTRAST_PATH)
    for question in questions:
        if question["expected_behavior"] != "answer":
            raise ValueError(
                f"{question['id']}: contrast fixtures must expect 'answer', "
                f"got {question['expected_behavior']!r}"
            )
        if question["category"] != CONTRAST_CATEGORY:
            raise ValueError(
                f"{question['id']}: contrast fixtures must use category "
                f"{CONTRAST_CATEGORY!r}, got {question['category']!r}"
            )
        if not question["source_runbooks"]:
            raise ValueError(f"{question['id']}: contrast fixtures must cite at least one runbook")
    return questions


def _load_fixture(path: str | Path) -> list[dict]:
    """Shared loader: required + behavior fields, enum checks, unique ids."""
    path = Path(path)
    questions = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            missing = [field for field in REQUIRED_FIELDS + BEHAVIOR_FIELDS if field not in row]
            if missing:
                raise ValueError(f"{path}:{line_number} missing fields {missing}")
            if row["expected_behavior"] not in EXPECTED_BEHAVIORS:
                raise ValueError(
                    f"{path}:{line_number} expected_behavior {row['expected_behavior']!r} "
                    f"not in {EXPECTED_BEHAVIORS}"
                )
            if row["difficulty"] not in DIFFICULTIES:
                raise ValueError(
                    f"{path}:{line_number} difficulty {row['difficulty']!r} not in {DIFFICULTIES}"
                )
            if not isinstance(row["must_mention"], list):
                raise ValueError(f"{path}:{line_number} must_mention must be a list")
            questions.append(row)
    ids = [question["id"] for question in questions]
    duplicates = sorted({question_id for question_id in ids if ids.count(question_id) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate question ids {duplicates}")
    return questions
