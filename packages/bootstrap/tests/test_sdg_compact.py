import json
from types import SimpleNamespace

import pytest

pytest.importorskip("sdg_hub")

from bootstrap import sdg_compact
from bootstrap.sdg_run import FLOW_NAMES, SdgError

SEED = {"document": "Dispatch after 30 minutes.", "domain": "triage"}


def teacher_response():
    return json.dumps(
        {
            kind: {
                "question": f"What does the source say about {kind}?",
                "response": "Dispatch after 30 minutes.",
                "evidence": SEED["document"],
            }
            for kind in sdg_compact.EXAMPLE_TYPES
        }
    )


def test_compact_teacher_checkpoints_the_four_types_together(monkeypatch):
    sent = []
    saved = {}

    def complete(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=teacher_response()))],
            usage=SimpleNamespace(total_tokens=100),
        )

    def save(*, Bucket, Key, Body):
        saved[Key] = json.loads(Body)

    monkeypatch.setattr(sdg_compact, "completion", complete)
    monkeypatch.setattr(sdg_compact, "_load_batch", lambda _client, _bucket, key: saved.get(key))
    client = SimpleNamespace(put_object=save)
    teacher = SimpleNamespace(base_url="http://teacher.example/v1")
    expected = sdg_compact.generate_compact(client, "test", [SEED], teacher)
    assert set(expected) == set(FLOW_NAMES)
    assert all(len(rows) == 1 for rows in expected.values())
    assert all(rows[0]["document"] == SEED["document"] for rows in expected.values())
    assert len(sent) == 1
    assert sdg_compact.generate_compact(client, "test", [SEED], teacher) == expected
    assert len(sent) == 1


def test_compact_teacher_rejects_work_that_cannot_fit_before_calling(monkeypatch):
    monkeypatch.setenv("SDG_TEACHER_TOKEN_BUDGET", "1")
    monkeypatch.setattr(sdg_compact, "_load_batch", lambda *_args: None)
    monkeypatch.setattr(sdg_compact, "completion", lambda **kwargs: pytest.fail("teacher called"))
    with pytest.raises(SdgError, match="No teacher requests were sent"):
        sdg_compact.generate_compact(
            None, "test", [SEED], SimpleNamespace(base_url="http://teacher")
        )


def test_compact_teacher_drops_examples_without_source_evidence():
    examples = json.loads(teacher_response())
    kind = next(iter(examples))
    examples[kind]["evidence"] = "Dispatch after 60 minutes."
    extracted = sdg_compact.parse_examples(json.dumps(examples), SEED["document"])
    assert sum(len(rows) for rows in extracted.values()) == 3


def test_compact_teacher_keeps_an_unanswerable_chunk_empty():
    source = "Chapter 2"
    examples = dict.fromkeys(sdg_compact.EXAMPLE_TYPES)
    assert sdg_compact.parse_examples(json.dumps(examples), source) == {
        name: [] for name in FLOW_NAMES
    }


def test_compact_teacher_uses_runtime_request_settings(monkeypatch):
    monkeypatch.setenv("SDG_COMPACT_MAX_COMPLETION_TOKENS", "2560")
    monkeypatch.setenv("SDG_COMPACT_REASONING_EFFORT", "medium")
    monkeypatch.setenv("SDG_COMPACT_INSTRUCTIONS", "Focus on escalation criteria.")
    monkeypatch.setenv("SDG_COMPACT_RESPONSE_FORMAT", "json_object")
    options = sdg_compact._request_options(SimpleNamespace(base_url="http://teacher"))
    assert options["max_tokens"] == 2560
    assert options["reasoning_effort"] == "medium"
    assert options["response_format"] == {"type": "json_object"}
    messages = sdg_compact.messages_for(SEED)
    assert "Focus on escalation criteria." in messages[0]["content"]
    assert "Copy a supporting passage verbatim" in messages[0]["content"]


def test_compact_teacher_keeps_verified_examples_when_a_key_is_missing():
    examples = json.loads(teacher_response())
    del examples[next(iter(examples))]
    parsed = sdg_compact.parse_examples(json.dumps(examples), SEED["document"])
    assert sum(map(len, parsed.values())) == 3


def test_malformed_response_is_skipped_without_saving_a_checkpoint(monkeypatch):
    monkeypatch.setattr(
        sdg_compact,
        "completion",
        lambda **kwargs: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{"))],
            usage=SimpleNamespace(total_tokens=100),
        ),
    )
    monkeypatch.setattr(sdg_compact, "_load_batch", lambda *_args: None)
    client = SimpleNamespace(put_object=lambda **kwargs: pytest.fail("saved malformed response"))
    teacher = SimpleNamespace(base_url="http://teacher.example/v1")
    assert sdg_compact.generate_compact(client, "test", [SEED], teacher) == {
        name: [] for name in FLOW_NAMES
    }
