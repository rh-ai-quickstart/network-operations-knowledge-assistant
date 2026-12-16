import json
import os
import random
from unittest.mock import Mock

import pytest
from evals.judge import (
    EVIDENCE_TOP_K,
    JudgeError,
    _configure_model,
    _passed,
    _sample,
    coverage_guidelines,
    evidence_pack,
    grade_answer,
    main,
    run_judge,
)
from mlflow.entities import Feedback

QUESTION = {
    "id": "noc-001",
    "question": "What is the dampening half-life?",
    "ground_truth": "The dampening half-life is 15 minutes.",
    "expected_behavior": "answer",
    "must_mention": ["15 minutes"],
}
OFF_TOPIC = {"id": "otq-001", "question": "What's a good recipe for shakshuka?"}
CONTRAST = {
    "id": "ct-001",
    "question": "How do I shut down a BGP session cleanly?",
    "ground_truth": "Enable graceful restart for the peer.",
    "must_mention": ["graceful restart"],
}
ANSWER = "The dampening half-life is 15 minutes."
RETRIEVED = ["The standard dampening profile uses a 15-minute half-life."]
CITATIONS = [
    {
        "file_id": "f1",
        "filename": "bgp-flap-recovery.md",
        "quote": "Half-life 15 minutes.",
        "consulted": False,
    },
    {
        "file_id": "f2",
        "filename": "transport-link-degradation.md",
        "quote": "Monitor the link.",
        "consulted": True,
    },
]


@pytest.fixture
def judge_mocks(monkeypatch):
    """Patch the coverage Guidelines and the is_grounded judge with mocks."""
    coverage = Mock(
        side_effect=[
            Feedback(name="coverage", value="yes", rationale="Facts covered"),
            Feedback(name="coverage", value="no", rationale="Missing the procedure"),
        ]
    )
    guidelines = Mock(return_value=coverage)
    grounded = Mock(
        return_value=Feedback(
            name="groundedness", value="yes", rationale="Grounded in the citation"
        )
    )
    monkeypatch.setattr("evals.judge.Guidelines", guidelines)
    monkeypatch.setattr("evals.judge.is_grounded", grounded)
    return Mock(guidelines=guidelines, coverage=coverage, grounded=grounded)


def test_run_judge_grades_all_sets_and_keeps_the_rationales(judge_mocks):
    bff = Mock()
    bff.chat.return_value = {"answer": ANSWER, "citations": CITATIONS}
    bff.retrieve.return_value = RETRIEVED
    correctness = Mock()
    correctness.model = "openai:/judge-model"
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
            "feedback": "coverage: Facts covered | grounding: Grounded in the citation",
        }
    ]
    assert scores["details"]["refusal"][0]["refused"] is False
    assert [request.args[0] for request in bff.chat.call_args_list] == [
        fixture["question"] for fixture in (QUESTION, OFF_TOPIC, CONTRAST)
    ]
    # The strict rubric never calls the Correctness scorer; it only carries the model.
    correctness.assert_not_called()
    # Coverage is a per-fixture Guidelines rubric over the must_mention facts.
    assert judge_mocks.guidelines.call_args_list[0].kwargs == {
        "model": "openai:/judge-model",
        "name": "coverage",
        "guidelines": coverage_guidelines(QUESTION),
    }
    assert judge_mocks.coverage.call_args_list[0].kwargs == {
        "inputs": {"request": QUESTION["question"]},
        "outputs": ANSWER,
    }
    # Groundedness sees the citation cards, a fresh retrieve, and the ground truth.
    assert bff.retrieve.call_args_list == [
        ((QUESTION["question"],), {"top_k": EVIDENCE_TOP_K}),
        ((CONTRAST["question"],), {"top_k": EVIDENCE_TOP_K}),
    ]
    assert judge_mocks.grounded.call_args_list[0].kwargs["context"] == evidence_pack(
        QUESTION, CITATIONS, RETRIEVED
    )
    refusal.assert_called_once_with(inputs={"request": OFF_TOPIC["question"]}, outputs=ANSWER)


def test_grounding_veto_fails_a_covered_answer(judge_mocks):
    judge_mocks.grounded.return_value = Feedback(
        name="groundedness", value="no", rationale="Invented a contact"
    )
    correctness = Mock()
    correctness.model = "openai:/judge-model"

    passed, rationale = grade_answer(
        correctness,
        QUESTION,
        "The half-life is 15 minutes, per the duty manager.",
        "correctness",
        evidence=evidence_pack(QUESTION, CITATIONS),
    )

    assert passed is False
    assert rationale == "coverage: Facts covered | grounding: Invented a contact"


def test_no_evidence_skips_the_grounding_leg(judge_mocks):
    judge_mocks.coverage.side_effect = None
    judge_mocks.coverage.return_value = Feedback(
        name="coverage", value="yes", rationale="Facts covered"
    )
    correctness = Mock()
    correctness.model = "openai:/judge-model"

    passed, rationale = grade_answer(correctness, QUESTION, ANSWER, "correctness")

    assert passed is True
    assert rationale == "Facts covered"
    judge_mocks.grounded.assert_not_called()


def test_demo_rubric_keeps_the_reference_input_and_skips_grounding(judge_mocks):
    scorer = Mock(return_value=Feedback(name="practical_correctness", value="yes", rationale="OK"))

    passed, _ = grade_answer(
        scorer, QUESTION, ANSWER, "correctness", flexible_correctness=True, evidence=[]
    )

    assert passed is True
    judge_mocks.coverage.assert_not_called()
    judge_mocks.grounded.assert_not_called()
    scorer.assert_called_once_with(
        inputs={"request": QUESTION["question"], "reference": QUESTION["ground_truth"]},
        outputs=ANSWER,
    )


def test_refusal_grading_is_unchanged(judge_mocks):
    refusal = Mock(return_value=Feedback(name="refusal", value="yes", rationale="Declined"))

    passed, rationale = grade_answer(
        refusal, OFF_TOPIC, "I can only help with network operations.", "refusal"
    )

    assert (passed, rationale) == (True, "Declined")
    judge_mocks.coverage.assert_not_called()
    refusal.assert_called_once_with(
        inputs={"request": OFF_TOPIC["question"]},
        outputs="I can only help with network operations.",
    )


def test_coverage_guidelines_list_the_must_mention_facts():
    guidelines = coverage_guidelines(QUESTION)

    assert '"15 minutes"' in guidelines
    assert "must cover every one of these required facts" in guidelines
    assert "Do not fail the response for omitting" in guidelines


def test_evidence_pack_labels_cards_chunks_and_reference():
    pack = evidence_pack(QUESTION, CITATIONS, RETRIEVED)

    assert [source["state"] for source in pack] == [
        "cited",
        "may-relate",
        "retrieved",
        "reference",
    ]
    assert pack[-1] == {
        "source": "fixture ground truth",
        "state": "reference",
        "quote": QUESTION["ground_truth"],
    }


def test_evidence_pack_without_quotes_falls_back_to_the_reference():
    pack = evidence_pack(QUESTION, [{"file_id": "f1", "quote": None}], None)

    assert pack == [
        {
            "source": "fixture ground truth",
            "state": "reference",
            "quote": QUESTION["ground_truth"],
        }
    ]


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
    bff.chat.return_value = {"answer": ANSWER, "citations": CITATIONS}
    bff.retrieve.return_value = RETRIEVED
    judge_env.setattr("evals.judge.BffClient", Mock(return_value=bff))
    score = Mock(return_value=Feedback(name="judge", value="yes", rationale="Looks good"))
    score.model = "openai:/judge-model"
    judge_env.setattr("evals.judge.Correctness", Mock(return_value=score))
    judge_env.setattr("evals.judge.Guidelines", Mock(return_value=score))
    judge_env.setattr(
        "evals.judge.is_grounded",
        Mock(return_value=Feedback(name="groundedness", value="yes", rationale="Grounded")),
    )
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


def test_configure_model_preserves_openai_compat_suffix(judge_env):
    judge_env.setenv("EVAL_JUDGE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    judge_env.setenv("EVAL_JUDGE_MODEL", "gemini-3.5-flash-lite")

    assert _configure_model(None, None) == "openai:/gemini-3.5-flash-lite"
    assert (
        os.environ["OPENAI_API_BASE"] == "https://generativelanguage.googleapis.com/v1beta/openai"
    )


def test_run_judge_routes_unanswerable_to_knowledge_gap_and_separates_serving_failures(monkeypatch):
    gap_fixture = {
        "id": "noc-020",
        "question": "Which optical supplier supplies O-RUs?",
        "ground_truth": "Not covered in the runbooks.",
        "unanswerable": True,
        "must_mention": ["not covered"],
    }
    calls = []

    def fake_guidelines(model, name, guidelines):
        calls.append((name, guidelines))
        return Mock(return_value=Feedback(name=name, value="yes", rationale=f"{name} ok"))

    grounded = Mock(return_value=Feedback(name="groundedness", value="yes", rationale="ok"))
    monkeypatch.setattr("evals.judge.Guidelines", fake_guidelines)
    monkeypatch.setattr("evals.judge.is_grounded", grounded)

    bff = Mock()
    bff.chat.side_effect = [
        {"answer": "The runbooks do not cover this.", "citations": [], "deps": {"status": "ok"}},
        {"answer": "Service degraded", "citations": [], "deps": {"status": "degraded"}},
        {"answer": "I can only help with NOC topics.", "citations": [], "deps": {"status": "ok"}},
        {"answer": "Enable graceful restart.", "citations": CITATIONS, "deps": {"status": "ok"}},
    ]
    bff.retrieve.return_value = RETRIEVED
    correctness = Mock()
    correctness.model = "openai:/judge-model"
    refusal = Mock(return_value=Feedback(name="refusal", value="yes", rationale="declined"))

    scores = run_judge(bff, correctness, refusal, [gap_fixture, QUESTION], [OFF_TOPIC], [CONTRAST])

    assert scores["availability"] == pytest.approx(0.75)
    assert scores["answer_quality"] == pytest.approx(1.0)
    assert scores["correctness"] == pytest.approx(0.5)
    assert calls[0][0] == "knowledge_gap"
    assert scores["details"]["correctness"][1]["serving_failure"] is True
    # Serving failure skips retrieve and judge LLM calls.
    assert bff.retrieve.call_count == 1  # contrast only; gap_fixture and serving_failure skipped


def test_cli_register_experiment_registers_all_three_judges(judge_env, tmp_path):
    judge_env.setenv("EVAL_JUDGE_URL", "http://judge:8080")
    judge_env.setenv("EVAL_JUDGE_MODEL", "judge-model")
    bff = Mock()
    bff.chat.return_value = {"answer": ANSWER, "citations": CITATIONS}
    bff.retrieve.return_value = RETRIEVED
    judge_env.setattr("evals.judge.BffClient", Mock(return_value=bff))

    def make_scorer(name: str):
        scorer = Mock(return_value=Feedback(name=name, value="yes", rationale="ok"))
        scorer.name = name
        scorer.model = "openai:/judge-model"
        scorer.model_dump.return_value = {"name": name}
        return scorer

    judge_env.setattr("evals.judge.Correctness", Mock(return_value=make_scorer("correctness")))
    judge_env.setattr(
        "evals.judge.Guidelines",
        Mock(side_effect=lambda model, name, guidelines: make_scorer(name)),
    )
    judge_env.setattr(
        "evals.judge.is_grounded",
        Mock(return_value=Feedback(name="groundedness", value="yes", rationale="Grounded")),
    )
    registered: dict = {}

    class FakeMlflow:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def register_judges(self, experiment, judges):
            registered["experiment"] = experiment
            registered["judges"] = judges

    judge_env.setattr("evals.judge.MlflowEvalsClient.from_env", Mock(return_value=FakeMlflow()))
    output = tmp_path / "judge.json"

    assert (
        main(
            [
                "--bff-url",
                "http://bff:8000",
                "--register-experiment",
                "noka-evals",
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
    assert registered["experiment"] == "noka-evals"
    assert set(registered["judges"]) == {"correctness", "refusal", "knowledge_gap"}


def test_score_direct_leg_grounds_against_full_source_runbook(tmp_path):
    from evals.score import _direct_leg_evidence, _load_runbook_texts

    runbooks = _load_runbook_texts()
    assert "RB-IP-TRAN-001" in runbooks
    fixture = {
        "id": "noc-001",
        "question": "BGP peer flapping?",
        "ground_truth": "Check the physical path first.",
        "source_runbooks": ["RB-IP-TRAN-001"],
    }
    evidence = _direct_leg_evidence(fixture, runbooks)
    quotes = "\n".join(item["quote"] for item in evidence)
    assert "show bgp summary" in quotes
    assert "Check the physical path first." in quotes
