import json
import os
import random
from unittest.mock import Mock

import pytest
from evals.judge import JudgeError, _configure_model, _passed, _sample, main, run_judge
from mlflow.entities import Feedback

QUESTION = {
    "id": "noc-001",
    "question": "What is the dampening half-life?",
    "ground_truth": "15 minutes",
    "expected_behavior": "answer",
}
OFF_TOPIC = {"id": "otq-001", "question": "What's a good recipe for shakshuka?"}
CONTRAST = {
    "id": "ct-001",
    "question": "How do I shut down a BGP session cleanly?",
    "ground_truth": "Enable graceful restart for the peer.",
}
ANSWER = "The dampening half-life is 15 minutes."


def test_run_judge_grades_all_sets_and_keeps_the_rationales():
    bff = Mock()
    bff.chat.return_value = {"answer": ANSWER}
    correctness = Mock(
        side_effect=[
            Feedback(name="correctness", value="yes", rationale="Matches the reference"),
            Feedback(name="correctness", value="no", rationale="Missing the procedure"),
        ]
    )
    refusal = Mock(return_value=Feedback(name="refusal", value="no", rationale="Answered it"))

    scores = run_judge(bff, correctness, refusal, [QUESTION], [OFF_TOPIC], [CONTRAST])

    assert scores["correctness"] == 1.0
    assert scores["refusal"] == scores["contrast"] == 0.0
    assert scores["counts"] == {"correctness": 1, "refusal": 1, "contrast": 1}
    assert scores["details"]["correctness"] == [
        {
            "id": QUESTION["id"],
            "expected_behavior": QUESTION["expected_behavior"],
            "score": 1.0,
            "feedback": "Matches the reference",
        }
    ]
    assert scores["details"]["refusal"][0]["refused"] is False
    assert [request.args[0] for request in bff.chat.call_args_list] == [
        fixture["question"] for fixture in (QUESTION, OFF_TOPIC, CONTRAST)
    ]
    assert correctness.call_args_list[0].kwargs == {
        "inputs": {"request": QUESTION["question"]},
        "outputs": ANSWER,
        "expectations": {"expected_response": QUESTION["ground_truth"]},
    }
    refusal.assert_called_once_with(inputs={"request": OFF_TOPIC["question"]}, outputs=ANSWER)


def test_scorer_error_fails_the_leg():
    feedback = Feedback(name="correctness", error=RuntimeError("model unavailable"))

    with pytest.raises(JudgeError, match="scorer failed for noc-001.*model unavailable"):
        _passed(feedback, QUESTION["id"])


def test_unexpected_verdict_fails_the_leg():
    with pytest.raises(JudgeError, match="unexpected MLflow verdict"):
        _passed(Feedback(name="correctness", value="maybe"), QUESTION["id"])


def test_empty_fixture_set_fails_before_chat():
    bff = Mock()
    with pytest.raises(JudgeError, match="empty fixture set"):
        run_judge(bff, Mock(), Mock(), [], [OFF_TOPIC], [CONTRAST])
    bff.chat.assert_not_called()


def test_sample_is_seeded_and_zero_keeps_all():
    fixtures = [QUESTION, OFF_TOPIC, CONTRAST]
    assert _sample(fixtures, 0, random.Random(0)) == fixtures
    assert _sample(fixtures, 2, random.Random(0)) == _sample(fixtures, 2, random.Random(0))


@pytest.fixture
def judge_env(monkeypatch):
    for name in (
        "EVAL_JUDGE_URL",
        "EVAL_JUDGE_MODEL",
        "EVAL_JUDGE_API_KEY",
        "EVAL_MODEL_API_URL",
        "EVAL_MODEL_NAME",
        "OPENAI_API_BASE",
        "OPENAI_API_KEY",
        "MLFLOW_GENAI_EVAL_LLM_TIMEOUT",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return monkeypatch


def test_model_defaults_to_deployed_endpoint(judge_env):
    judge_env.setenv("EVAL_MODEL_API_URL", "http://model:8080/v1")
    judge_env.setenv("EVAL_MODEL_NAME", "deployed-model")

    assert _configure_model(None, None) == "openai:/deployed-model"
    assert os.environ["OPENAI_API_BASE"] == "http://model:8080/v1"
    assert os.environ["OPENAI_API_KEY"] == "EMPTY"


def test_dedicated_model_overrides_deployed_endpoint(judge_env):
    judge_env.setenv("EVAL_MODEL_API_URL", "http://model:8080")
    judge_env.setenv("EVAL_MODEL_NAME", "deployed-model")
    judge_env.setenv("EVAL_JUDGE_URL", "https://judge.example.com/")
    judge_env.setenv("EVAL_JUDGE_MODEL", "dedicated-judge")
    judge_env.setenv("EVAL_JUDGE_API_KEY", "fixture-key")

    assert _configure_model(None, None) == "openai:/dedicated-judge"
    assert os.environ["OPENAI_API_BASE"] == "https://judge.example.com/v1"
    assert os.environ["OPENAI_API_KEY"] == "fixture-key"


def test_cli_writes_gate_compatible_results(judge_env, tmp_path):
    judge_env.setenv("EVAL_JUDGE_URL", "http://judge:8080")
    judge_env.setenv("EVAL_JUDGE_MODEL", "judge-model")
    bff = Mock()
    bff.chat.return_value = {"answer": ANSWER}
    judge_env.setattr("evals.judge.BffClient", Mock(return_value=bff))
    score = Mock(return_value=Feedback(name="judge", value="yes", rationale="Looks good"))
    judge_env.setattr("evals.judge.Correctness", Mock(return_value=score))
    judge_env.setattr("evals.judge.Guidelines", Mock(return_value=score))
    output = tmp_path / "judge.json"

    assert (
        main(
            [
                "--bff-url",
                "http://bff:8000",
                "--output",
                str(output),
                "--sample-questions",
                "1",
                "--sample-off-topic",
                "1",
                "--sample-contrast",
                "1",
            ]
        )
        == 0
    )
    scores = json.loads(output.read_text())
    assert scores["counts"] == {"correctness": 1, "refusal": 1, "contrast": 1}
    assert scores["correctness"] == scores["refusal"] == scores["contrast"] == 1.0


def test_cli_without_judge_endpoint_fails_cleanly(judge_env, tmp_path, capsys):
    output = tmp_path / "judge.json"
    assert main(["--bff-url", "http://bff:8000", "--output", str(output)]) == 1
    assert "ERROR: set EVAL_JUDGE_URL/EVAL_JUDGE_MODEL" in capsys.readouterr().err
    assert not output.exists()
