import hashlib
import json
from unittest.mock import Mock

import pytest
from common.telecom_gate import SAMPLE_COUNT
from evals import telecom_adapter


@pytest.mark.parametrize(
    ("transport", "reply", "correct"),
    [
        ("direct", "B.", 1),
        ("direct", "B. Release 16", 0),
        ("rag", "B. Release 16", 1),
        ("rag", "The answer is B.", 1),
        ("rag", "B\n\nSources: Release 16", 1),
        ("rag", "Answer: B) Release 16", 1),
        ("rag", "Because Release 16 added it, choose B.", 0),
        ("rag", "A. Release 15\n\nSource B", 0),
    ],
)
def test_score_accepts_rag_answer_formats(monkeypatch, transport, reply, correct):
    direct = Mock(return_value={"answer": reply})
    rag = Mock(return_value={"answer": reply})
    monkeypatch.setattr(telecom_adapter, "_direct_chat", direct)
    monkeypatch.setattr(telecom_adapter, "_rag_chat", rag)
    questions = [{"question": "Which release?", "choices": ["15", "16"], "answer": 1}]

    assert (
        telecom_adapter.score_questions(Mock(), questions, "http://example", "model", transport)
        == correct
    )
    expected_calls = (1, 0) if transport == "direct" else (0, 1)
    assert (direct.call_count, rag.call_count) == expected_calls


def test_load_questions_checks_digest_and_samples_without_replacement(monkeypatch):
    available = [{"question": f"Question {index}"} for index in range(SAMPLE_COUNT * 2)]
    payload = json.dumps(available).encode()
    monkeypatch.setattr(telecom_adapter, "DATASET_SHA256", hashlib.sha256(payload).hexdigest())
    client = Mock()
    client.get.return_value.content = payload

    sample = telecom_adapter.load_questions(client)

    assert len({question["question"] for question in sample}) == SAMPLE_COUNT
    assert sample == telecom_adapter.load_questions(client)
    client.get.return_value.content = payload + b"\n"
    with pytest.raises(ValueError, match="dataset digest mismatch"):
        telecom_adapter.load_questions(client)
