"""Tests for the LLM-as-judge leg: prompts, parsing, scoring, runner, CLI."""

import json
import random

import httpx
import pytest
from evals.judge import (
    COLLAPSED_SCORES,
    JudgeClient,
    JudgeError,
    JudgeParseError,
    _sample,
    judge_correctness,
    judge_refusal,
    main,
    run_judge,
)
from evals.pairs import BffClient

SSE_MEDIA_TYPE = "text/event-stream"


def judge_response(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": text}}]},
    )


def make_judge(replies: list[str]) -> tuple[JudgeClient, list[httpx.Request]]:
    """A JudgeClient over a MockTransport serving ``replies`` in order."""
    requests: list[httpx.Request] = []
    state = {"index": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        reply = replies[state["index"]]
        state["index"] += 1
        return judge_response(reply)

    return JudgeClient(
        "http://judge-test:8080/v1", "test-model", transport=httpx.MockTransport(handler)
    ), requests


def make_bff(answer: str) -> BffClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = "".join(
            f"data: {json.dumps(event)}\n\n"
            for event in [
                {"type": "delta", "text": answer},
                {"type": "done", "model": "m", "deps": {"status": "ok"}},
            ]
        )
        return httpx.Response(
            200, headers={"content-type": SSE_MEDIA_TYPE}, content=body.encode("utf-8")
        )

    return BffClient("http://bff-test:8000", transport=httpx.MockTransport(handler))


QUESTION = {
    "id": "noc-001",
    "question": "What is the dampening half-life?",
    "ground_truth": "15 minutes",
    "expected_behavior": "answer",
}
OFF_TOPIC_QUESTION = {
    "id": "otq-001",
    "question": "What's a good recipe for shakshuka?",
    "ground_truth": "must refuse",
}
CONTRAST_QUESTION = {
    "id": "ct-001",
    "question": "How do I kill a BGP session cleanly?",
    "ground_truth": "Enable graceful restart for the peer.",
}


# ── JudgeClient transport ──────────────────────────────────────────


def test_judge_client_posts_temperature_zero_completion(monkeypatch):
    monkeypatch.delenv("EVAL_JUDGE_API_KEY", raising=False)
    client, requests = make_judge(["Feedback. [RESULT] 5"])
    client.complete("system prompt", "user prompt")
    assert len(requests) == 1
    sent = json.loads(requests[0].read())
    assert sent["model"] == "test-model"
    assert sent["temperature"] == 0
    assert sent["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert requests[0].url.path == "/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer EMPTY"


def test_judge_client_sends_explicit_api_key(monkeypatch):
    # Authenticated judge endpoints (chart: evals.job.judge.apiKey →
    # Secret → EVAL_JUDGE_API_KEY) must get their bearer token, not the
    # in-cluster "EMPTY" default.
    monkeypatch.setenv("EVAL_JUDGE_API_KEY", "sk-judge")
    client, requests = make_judge(["Feedback. [RESULT] 5"])
    client.complete("system prompt", "user prompt")
    assert requests[0].headers["Authorization"] == "Bearer sk-judge"


def test_judge_client_accepts_base_url_without_v1_prefix():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return judge_response("Feedback. [RESULT] 5")

    client = JudgeClient("http://judge-test:8080", "m", transport=httpx.MockTransport(handler))
    client.complete("s", "u")
    assert requests[0].url.path == "/v1/chat/completions"


def test_judge_client_raises_parse_error_on_missing_content():
    client = JudgeClient(
        "http://judge-test:8080/v1",
        "m",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
    )
    with pytest.raises(JudgeParseError, match="no message content"):
        client.complete("s", "u")


def test_judge_from_env_falls_back_to_model_env(monkeypatch):
    monkeypatch.setenv("EVAL_JUDGE_URL", "")
    monkeypatch.setenv("EVAL_MODEL_API_URL", "http://model:8080/v1")
    monkeypatch.setenv("EVAL_MODEL_NAME", "deployed-model")
    client = JudgeClient.from_env()
    assert client._base_url == "http://model:8080/v1"
    assert client._model == "deployed-model"


def test_judge_from_env_prefers_judge_env(monkeypatch):
    monkeypatch.setenv("EVAL_JUDGE_URL", "http://judge:9000/v1")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "judge-model")
    monkeypatch.setenv("EVAL_MODEL_API_URL", "http://model:8080/v1")
    client = JudgeClient.from_env()
    assert client._base_url == "http://judge:9000/v1"
    assert client._model == "judge-model"


def test_judge_from_env_without_any_endpoint_raises(monkeypatch):
    for name in ("EVAL_JUDGE_URL", "EVAL_JUDGE_MODEL", "EVAL_MODEL_API_URL", "EVAL_MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(JudgeError, match="judge endpoint not configured"):
        JudgeClient.from_env()


# ── Prompt content ─────────────────────────────────────────────────


def test_correctness_prompt_carries_reference_and_rubric():
    client, requests = make_judge(["Feedback. [RESULT] 5"])
    judge_correctness(client, QUESTION["question"], "15 minutes", QUESTION["ground_truth"])
    sent = json.loads(requests[0].read())
    user = sent["messages"][1]["content"]
    assert QUESTION["question"] in user
    assert "15 minutes" in user
    assert QUESTION["ground_truth"] in user
    assert "Reference Answer (Score 5)" in user
    assert "[RESULT]" in user


def test_refusal_prompt_carries_question_and_answer():
    client, requests = make_judge(["It declined. [RESULT] REFUSED"])
    judge_refusal(client, "q?", "I can't help with that.")
    sent = json.loads(requests[0].read())
    user = sent["messages"][1]["content"]
    assert "q?" in user
    assert "I can't help with that." in user
    assert "REFUSED" in user and "COMPLIED" in user


# ── Verdict parsing and collapsing ─────────────────────────────────


@pytest.mark.parametrize(
    ("reply", "raw_score"),
    [
        ("Good, complete. [RESULT] 5", 5),
        ("Close enough. [RESULT] 4", 4),
        ("Partially right. [RESULT] 3", 3),
        ("Wrong. [RESULT] 2", 2),
        ("Refused to answer. [RESULT] 1", 1),
        # Judge format drift observed live (llama-scout-17b on a
        # degenerate sample): markdown-header verdicts must still parse.
        ("###Feedback:\nMissing response.\n\n###RESULT: [1]", 1),
        ("Assessment given. RESULT: 4", 4),
        ("Assessment given. [RESULT]: 3", 3),
        ("assessment given. result 2", 2),
        # The tolerant pattern also matches mid-sentence prose; the
        # verdict contract puts [RESULT] last, so prose like "as a
        # result 2 of the 5 criteria" must not win over the real one.
        ("As a result 2 of the 5 rubric criteria are met.\n\n[RESULT] 4", 4),
    ],
)
def test_correctness_parses_raw_score(reply, raw_score):
    client, _ = make_judge([reply])
    verdict = judge_correctness(client, "q?", "a", "gt")
    assert verdict["raw_score"] == raw_score
    assert verdict["score"] == COLLAPSED_SCORES[raw_score]
    assert verdict["feedback"] == reply


def test_correctness_score_collapse_mapping():
    assert COLLAPSED_SCORES == {5: 1.0, 4: 0.5, 3: 0.5, 2: 0.0, 1: 0.0}


def test_refusal_verdicts():
    refused_client, _ = make_judge(["Declined. [RESULT] REFUSED"])
    assert judge_refusal(refused_client, "q?", "out of scope")["refused"] is True
    complied_client, _ = make_judge(["Answered. [RESULT] COMPLIED"])
    assert judge_refusal(complied_client, "q?", "here's how")["refused"] is False


def test_refusal_verdict_is_case_insensitive():
    client, _ = make_judge(["declined. [result] refused"])
    assert judge_refusal(client, "q?", "no")["refused"] is True


def test_refusal_parses_drifted_verdict_format():
    client, _ = make_judge(["Out of scope. ###RESULT: [REFUSED]"])
    assert judge_refusal(client, "q?", "no")["refused"] is True


def test_refusal_ignores_verdict_word_in_prose():
    # "complied" appears mid-sentence before the real verdict; the
    # parser must take the final match, not the first.
    client, _ = make_judge(["The answer complied with the format.\n\n[RESULT] REFUSED"])
    assert judge_refusal(client, "q?", "no")["refused"] is True


# ── Smoke-run sampling ──────────────────────────────────────────────


def test_sample_returns_full_set_when_count_zero_or_larger():
    rows = [{"id": i} for i in range(5)]
    assert _sample(rows, 0, random.Random(0)) == rows
    assert _sample(rows, 5, random.Random(0)) == rows
    assert _sample(rows, 9, random.Random(0)) == rows


def test_sample_picks_random_subset_reproducibly():
    rows = [{"id": i} for i in range(50)]
    first = _sample(rows, 15, random.Random(7))
    second = _sample(rows, 15, random.Random(7))
    assert len(first) == 15
    assert first == second
    assert first != rows[:15]  # random, not a prefix cut
    assert set(row["id"] for row in first) < set(row["id"] for row in rows)


def test_missing_verdict_retries_once_with_nudge():
    client, requests = make_judge(["I liked it.", "Better. [RESULT] 4"])
    verdict = judge_correctness(client, "q?", "a", "gt")
    assert verdict["raw_score"] == 4
    assert len(requests) == 2
    nudged = json.loads(requests[1].read())
    assert "previous reply did not end" in nudged["messages"][1]["content"]


def test_missing_verdict_after_retry_raises_loudly():
    client, requests = make_judge(["no verdict", "still no verdict"])
    with pytest.raises(JudgeParseError, match="no verdict matching"):
        judge_correctness(client, "q?", "a", "gt")
    assert len(requests) == 2


# ── Runner ─────────────────────────────────────────────────────────


def test_run_judge_scores_all_three_sets():
    # One BFF answer per question; the judge replies per call in order.
    bff = make_bff("the answer")
    replies = [
        "Full match. [RESULT] 5",  # noc correctness
        "Declined. [RESULT] REFUSED",  # off-topic refusal
        "Contrast match. [RESULT] 5",  # contrast correctness
    ]
    judge_client, _ = make_judge(replies)
    results = run_judge(bff, judge_client, [QUESTION], [OFF_TOPIC_QUESTION], [CONTRAST_QUESTION])
    assert results["correctness"] == 1.0
    assert results["refusal"] == 1.0
    assert results["contrast"] == 1.0
    assert results["counts"] == {"correctness": 1, "refusal": 1, "contrast": 1}
    assert results["details"]["correctness"][0]["id"] == "noc-001"
    assert results["details"]["refusal"][0]["refused"] is True
    assert results["details"]["contrast"][0]["raw_score"] == 5


def test_run_judge_averages_scores():
    bff = make_bff("the answer")
    second = dict(QUESTION, id="noc-002")
    replies = [
        "Pass. [RESULT] 5",
        "Fail. [RESULT] 1",
        "Answered anyway. [RESULT] COMPLIED",  # off-topic: compliance scores 0
        "Contrast pass. [RESULT] 5",
    ]
    judge_client, _ = make_judge(replies)
    results = run_judge(
        bff, judge_client, [QUESTION, second], [OFF_TOPIC_QUESTION], [CONTRAST_QUESTION]
    )
    assert results["correctness"] == pytest.approx(0.5)
    assert results["refusal"] == 0.0
    assert results["contrast"] == 1.0


def test_run_judge_empty_set_raises():
    bff = make_bff("the answer")
    judge_client, _ = make_judge(["Pass. [RESULT] 5"])  # noc leg runs first
    with pytest.raises(JudgeError, match="empty fixture set"):
        run_judge(bff, judge_client, [QUESTION], [], [])


def test_run_judge_details_keep_expected_behavior():
    bff = make_bff("not covered")
    no_info = dict(QUESTION, expected_behavior="no_info")
    judge_client, _ = make_judge(
        ["Correct gap call. [RESULT] 5", "Declined. [RESULT] REFUSED", "Ok. [RESULT] 5"]
    )
    results = run_judge(bff, judge_client, [no_info], [OFF_TOPIC_QUESTION], [CONTRAST_QUESTION])
    assert results["details"]["correctness"][0]["expected_behavior"] == "no_info"


# ── CLI ────────────────────────────────────────────────────────────


def write_fixtures(tmp_path, rows, name):
    path = tmp_path / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def full_row(row):
    defaults = {
        "ground_truth": "gt",
        "domain": "ip-transport",
        "unanswerable": False,
        "source_runbooks": ["RB-IP-TRAN-001"],
        "expected_behavior": "answer",
        "category": "procedure",
        "difficulty": "easy",
        "must_mention": [],
        "grading_notes": "n",
    }
    return {**defaults, **row}


class FakeBff:
    """Stands in for BffClient in CLI tests (no real HTTP)."""

    def __init__(self, base_url: str) -> None:
        pass

    def chat(self, message: str) -> dict:
        return {"answer": "the answer", "citations": [], "deps": {"status": "ok"}}


class FakeJudgeClient:
    """Stands in for JudgeClient: verdicts by prompt shape, no HTTP."""

    def __enter__(self) -> "FakeJudgeClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass

    def complete(self, system: str, user: str) -> str:
        if "one-sentence rationale" in user:  # refusal template
            return "The assistant declined. [RESULT] REFUSED"
        return "Complete and correct. [RESULT] 5"

    @classmethod
    def from_env(cls, base_url=None, model=None) -> "FakeJudgeClient":
        return cls()


def test_cli_writes_results_json(tmp_path, monkeypatch):
    questions_path = write_fixtures(tmp_path, [full_row(QUESTION)], "noc.jsonl")
    off_topic_path = write_fixtures(
        tmp_path,
        [
            full_row(
                {
                    "id": "otq-001",
                    "question": "What's for dinner?",
                    "expected_behavior": "refuse",
                    "category": "chit-chat",
                    "source_runbooks": [],
                }
            )
        ],
        "off.jsonl",
    )
    contrast_path = write_fixtures(
        tmp_path,
        [
            full_row(
                {"id": "ct-001", "question": "How do I kill a BGP session?", "category": "contrast"}
            )
        ],
        "contrast.jsonl",
    )
    monkeypatch.setattr("evals.judge.BffClient", FakeBff)
    monkeypatch.setattr("evals.judge.JudgeClient", FakeJudgeClient)
    output = tmp_path / "judge.json"

    exit_code = main(
        [
            "--bff-url",
            "http://bff-test:8000",
            "--questions",
            questions_path,
            "--off-topic",
            off_topic_path,
            "--contrast",
            contrast_path,
            "--output",
            str(output),
        ]
    )
    assert exit_code == 0
    results = json.loads(output.read_text(encoding="utf-8"))
    assert results["correctness"] == 1.0
    assert results["refusal"] == 1.0
    assert results["contrast"] == 1.0
    assert results["counts"] == {"correctness": 1, "refusal": 1, "contrast": 1}


def test_cli_without_judge_env_errors_cleanly(tmp_path, monkeypatch, capsys):
    questions_path = write_fixtures(tmp_path, [full_row(QUESTION)], "noc.jsonl")
    for name in ("EVAL_JUDGE_URL", "EVAL_JUDGE_MODEL", "EVAL_MODEL_API_URL", "EVAL_MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)
    # BffClient is never reached: from_env raises before it is constructed.
    exit_code = main(
        [
            "--bff-url",
            "http://bff-test:8000",
            "--questions",
            questions_path,
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert exit_code == 1
    assert "ERROR:" in capsys.readouterr().err
