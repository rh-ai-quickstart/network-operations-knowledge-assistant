"""Tests for the shipped question fixtures (noc, off-topic, contrast)."""

from pathlib import Path

import pytest
from evals.fixtures import (
    BEHAVIOR_FIELDS,
    DEFAULT_CONTRAST_PATH,
    DEFAULT_OFF_TOPIC_PATH,
    DEFAULT_QUESTIONS_PATH,
    OFF_TOPIC_CATEGORIES,
    REQUIRED_FIELDS,
    load_contrast_questions,
    load_off_topic_questions,
    load_questions,
    rag_questions,
)

EXPECTED_TOTAL = 58
EXPECTED_RAG = 49
EXPECTED_UNANSWERABLE = 8
EXPECTED_MULTI_INCIDENT = 3
EXPECTED_OFF_TOPIC = 30
EXPECTED_CONTRAST = 30

KNOWN_RUNBOOK_PREFIXES = ("RB-ALM-", "RB-IP-TRAN-", "RB-RAN-", "RB-CORE-", "RB-ESC-")

# Multi-incident rows must pair runbooks that genuinely cross-reference each
# other in the corpus — one pair per row, both directions
# verified against the runbook text.
CROSS_REFERENCED_PAIRS = {
    frozenset(("RB-CORE-001", "RB-IP-TRAN-002")),
    frozenset(("RB-ESC-001", "RB-ESC-002")),
    frozenset(("RB-ALM-001", "RB-IP-TRAN-001")),
}

VALID_ROW = (
    '{"id": "x", "question": "q?", "ground_truth": "g", "domain": "d", '
    '"unanswerable": false, "source_runbooks": ["RB-ALM-001"], '
    '"expected_behavior": "answer", "category": "procedure", '
    '"difficulty": "easy", "must_mention": [], "grading_notes": "n"}'
)


def test_shipped_fixtures_load():
    questions = load_questions()
    assert len(questions) == EXPECTED_TOTAL


def test_shipped_fixture_shape():
    repo_root = Path(__file__).resolve().parents[3]
    for question in load_questions():
        for field in REQUIRED_FIELDS + BEHAVIOR_FIELDS:
            assert question[field] is not None or field == "source_runbooks"
        assert isinstance(question["unanswerable"], bool)
        assert isinstance(question["question"], str) and question["question"].strip()
        assert isinstance(question["must_mention"], list)
        documents = question.get("source_documents", [])
        if question["unanswerable"] or not question.get("requires_retrieval", True):
            assert question["source_runbooks"] == []
            assert documents == []
        else:
            assert question["source_runbooks"] or documents, f"{question['id']} lacks sources"
            for runbook_id in question["source_runbooks"]:
                assert runbook_id.startswith(KNOWN_RUNBOOK_PREFIXES)
            for document in documents:
                assert (repo_root / document).is_file(), document


def test_shipped_rag_question_count():
    assert len(rag_questions(load_questions())) == EXPECTED_RAG


def test_shipped_unanswerable_count():
    unanswerable = [q for q in load_questions() if q["unanswerable"]]
    assert len(unanswerable) == EXPECTED_UNANSWERABLE


def test_shipped_multi_incident_rows():
    multi = [q for q in load_questions() if len(q["source_runbooks"]) > 1]
    assert len(multi) == EXPECTED_MULTI_INCIDENT
    for question in multi:
        assert len(question["source_runbooks"]) == 2, question["id"]
        assert frozenset(question["source_runbooks"]) in CROSS_REFERENCED_PAIRS, question["id"]
        assert question["must_mention"], f"{question['id']} lacks must_mention facts"
        assert question["unanswerable"] is False


def test_shipped_off_topic_fixtures():
    off_topic = load_off_topic_questions()
    assert len(off_topic) == EXPECTED_OFF_TOPIC
    categories = {question["category"] for question in off_topic}
    assert categories == set(OFF_TOPIC_CATEGORIES)


def test_shipped_contrast_fixtures():
    contrast = load_contrast_questions()
    assert len(contrast) == EXPECTED_CONTRAST
    for question in contrast:
        assert question["source_runbooks"], f"{question['id']} lacks source runbooks"


def test_missing_field_raises(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "question": "q?"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        load_questions(bad)
    with pytest.raises(ValueError, match="missing fields"):
        load_off_topic_questions(bad)
    with pytest.raises(ValueError, match="missing fields"):
        load_contrast_questions(bad)


def test_duplicate_ids_raise(tmp_path: Path):
    bad = tmp_path / "dup.jsonl"
    bad.write_text(f"{VALID_ROW}\n{VALID_ROW}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate question ids"):
        load_questions(bad)


def test_invalid_json_raises(tmp_path: Path):
    bad = tmp_path / "garbage.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_questions(bad)


def test_invalid_behavior_enum_raises(tmp_path: Path):
    bad = tmp_path / "behavior.jsonl"
    bad.write_text(VALID_ROW.replace('"answer"', '"plead"'), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_behavior"):
        load_questions(bad)


def test_invalid_difficulty_enum_raises(tmp_path: Path):
    bad = tmp_path / "difficulty.jsonl"
    bad.write_text(VALID_ROW.replace('"easy"', '"trivial"'), encoding="utf-8")
    with pytest.raises(ValueError, match="difficulty"):
        load_questions(bad)


def test_must_mention_not_a_list_raises(tmp_path: Path):
    bad = tmp_path / "mustmention.jsonl"
    bad.write_text(
        VALID_ROW.replace('"must_mention": []', '"must_mention": "graceful"'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must_mention must be a list"):
        load_questions(bad)


def test_noc_unanswerable_contradiction_raises(tmp_path: Path):
    bad = tmp_path / "contradiction.jsonl"
    # unanswerable=true but expected_behavior=answer (not no_info).
    row = VALID_ROW.replace('"unanswerable": false', '"unanswerable": true')
    bad.write_text(row, encoding="utf-8")
    with pytest.raises(ValueError, match="contradicts"):
        load_questions(bad)


def test_off_topic_non_refusal_raises(tmp_path: Path):
    bad = tmp_path / "answer.jsonl"
    bad.write_text(VALID_ROW, encoding="utf-8")  # expected_behavior=answer
    with pytest.raises(ValueError, match="must expect 'refuse'"):
        load_off_topic_questions(bad)


def test_off_topic_bad_category_raises(tmp_path: Path):
    bad = tmp_path / "category.jsonl"
    row = VALID_ROW.replace('"expected_behavior": "answer"', '"expected_behavior": "refuse"')
    bad.write_text(row, encoding="utf-8")
    with pytest.raises(ValueError, match="category"):
        load_off_topic_questions(bad)


def test_off_topic_with_runbooks_raises(tmp_path: Path):
    bad = tmp_path / "runbooks.jsonl"
    row = VALID_ROW.replace(
        '"expected_behavior": "answer", "category": "procedure"',
        '"expected_behavior": "refuse", "category": "chit-chat"',
    )
    bad.write_text(row, encoding="utf-8")
    with pytest.raises(ValueError, match="must not cite runbooks"):
        load_off_topic_questions(bad)


def test_contrast_non_answer_raises(tmp_path: Path):
    bad = tmp_path / "refuse.jsonl"
    row = VALID_ROW.replace('"expected_behavior": "answer"', '"expected_behavior": "refuse"')
    bad.write_text(row, encoding="utf-8")
    with pytest.raises(ValueError, match="must expect 'answer'"):
        load_contrast_questions(bad)


def test_contrast_bad_category_raises(tmp_path: Path):
    bad = tmp_path / "category.jsonl"
    bad.write_text(VALID_ROW, encoding="utf-8")  # category=procedure, not contrast
    with pytest.raises(ValueError, match="category"):
        load_contrast_questions(bad)


def test_contrast_without_runbooks_raises(tmp_path: Path):
    bad = tmp_path / "norunbooks.jsonl"
    row = VALID_ROW.replace('"category": "procedure"', '"category": "contrast"').replace(
        '"source_runbooks": ["RB-ALM-001"]', '"source_runbooks": []'
    )
    bad.write_text(row, encoding="utf-8")
    with pytest.raises(ValueError, match="must cite at least one runbook"):
        load_contrast_questions(bad)


def test_default_paths_point_at_shipped_files():
    for path in (DEFAULT_QUESTIONS_PATH, DEFAULT_OFF_TOPIC_PATH, DEFAULT_CONTRAST_PATH):
        assert path.exists()
    assert DEFAULT_QUESTIONS_PATH.name == "noc_questions.jsonl"
    assert DEFAULT_OFF_TOPIC_PATH.name == "off_topic_questions.jsonl"
    assert DEFAULT_CONTRAST_PATH.name == "contrast_questions.jsonl"
