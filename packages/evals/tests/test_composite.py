"""Tests for the composite promotion gate."""

import json
from pathlib import Path

import pytest
from evals.composite import (
    ACCURACY_WEIGHT,
    JUDGE_CORRECTNESS_THRESHOLD,
    JUDGE_REFUSAL_THRESHOLD,
    PASS_THRESHOLD,
    RAGAS_METRICS,
    as_finite_score,
    composite_score,
    judge_only_score,
    load_judge_scores,
    load_lm_eval_accuracy,
    load_ragas_scores,
)


def perfect_ragas() -> dict[str, float]:
    return {name: 1.0 for name in RAGAS_METRICS}


def perfect_judge() -> dict[str, float]:
    return {"correctness": 1.0, "refusal": 1.0, "contrast": 1.0}


def test_composite_passes_at_threshold():
    # 0.5 * 0.4 + 0.5 * 1.0 lands exactly on the 0.70 threshold.
    report = composite_score(lm_eval_accuracy=0.4, ragas_scores=perfect_ragas())
    assert report["composite"] == pytest.approx(PASS_THRESHOLD)
    assert report["passed"] is True
    assert report["threshold"] == PASS_THRESHOLD


def test_composite_fails_below_threshold():
    low = {name: 0.5 for name in RAGAS_METRICS}
    report = composite_score(lm_eval_accuracy=0.5, ragas_scores=low)
    assert report["composite"] == pytest.approx(0.5)
    assert report["passed"] is False


def test_composite_without_judge_keeps_legacy_shape():
    # Legacy callers (bootstrap promote, checkpoint-sync) read only
    # composite/passed.
    report = composite_score(lm_eval_accuracy=0.8, ragas_scores=perfect_ragas())
    assert "judge" not in report
    assert report["passed"] is True


def test_composite_with_judge_passes_when_all_legs_clear():
    report = composite_score(
        lm_eval_accuracy=0.8, ragas_scores=perfect_ragas(), judge_scores=perfect_judge()
    )
    assert report["passed"] is True
    assert report["judge"]["correctness"] == 1.0
    assert report["judge"]["refusal"] == 1.0
    assert report["judge"]["thresholds"] == {
        "correctness": JUDGE_CORRECTNESS_THRESHOLD,
        "refusal": JUDGE_REFUSAL_THRESHOLD,
    }


def test_composite_with_judge_fails_when_refusal_below_threshold():
    judge = dict(perfect_judge(), refusal=JUDGE_REFUSAL_THRESHOLD - 0.01)
    report = composite_score(lm_eval_accuracy=1.0, ragas_scores=perfect_ragas(), judge_scores=judge)
    # Composite alone passes; only the judge hard threshold fails it.
    assert report["composite"] == 1.0
    assert report["passed"] is False


def test_composite_with_judge_fails_when_correctness_below_threshold():
    judge = dict(perfect_judge(), correctness=JUDGE_CORRECTNESS_THRESHOLD - 0.01)
    report = composite_score(lm_eval_accuracy=1.0, ragas_scores=perfect_ragas(), judge_scores=judge)
    assert report["passed"] is False


def test_composite_judge_thresholds_are_injectable():
    judge = dict(perfect_judge(), refusal=0.85)
    report = composite_score(
        lm_eval_accuracy=1.0,
        ragas_scores=perfect_ragas(),
        judge_scores=judge,
        refusal_threshold=0.80,
    )
    assert report["passed"] is True
    assert report["judge"]["thresholds"]["refusal"] == 0.80


def test_composite_judge_contrast_does_not_gate():
    judge = dict(perfect_judge(), contrast=0.0)
    report = composite_score(lm_eval_accuracy=1.0, ragas_scores=perfect_ragas(), judge_scores=judge)
    assert report["passed"] is True
    assert report["judge"]["contrast"] == 0.0


def test_composite_judge_without_contrast_is_valid():
    judge = {"correctness": 1.0, "refusal": 1.0}
    report = composite_score(lm_eval_accuracy=1.0, ragas_scores=perfect_ragas(), judge_scores=judge)
    assert report["passed"] is True
    assert "contrast" not in report["judge"]


def test_composite_judge_missing_gating_metric_raises():
    with pytest.raises(ValueError, match="missing"):
        composite_score(
            lm_eval_accuracy=0.8, ragas_scores=perfect_ragas(), judge_scores={"refusal": 1.0}
        )


def test_judge_only_passes_when_thresholds_clear():
    # The report never carries a composite — promote-checkpoint must
    # refuse it (a smoke run must not promote).
    report = judge_only_score(perfect_judge())
    assert report["passed"] is True
    assert "composite" not in report
    assert report["gate_mode"] == "judge-only"
    assert report["judge"]["correctness"] == 1.0
    assert report["metrics"] == {
        "judge_correctness": 1.0,
        "judge_refusal": 1.0,
        "judge_contrast": 1.0,
    }


def test_judge_only_fails_when_correctness_below_threshold():
    judge = dict(perfect_judge(), correctness=JUDGE_CORRECTNESS_THRESHOLD - 0.01)
    assert judge_only_score(judge)["passed"] is False


def test_judge_only_fails_when_refusal_below_threshold():
    judge = dict(perfect_judge(), refusal=JUDGE_REFUSAL_THRESHOLD - 0.01)
    assert judge_only_score(judge)["passed"] is False


def test_judge_only_thresholds_are_injectable():
    judge = dict(perfect_judge(), refusal=0.85)
    report = judge_only_score(judge, refusal_threshold=0.80)
    assert report["passed"] is True
    assert report["judge"]["thresholds"]["refusal"] == 0.80


def test_judge_only_contrast_does_not_gate():
    judge = dict(perfect_judge(), contrast=0.0)
    report = judge_only_score(judge)
    assert report["passed"] is True
    assert report["judge"]["contrast"] == 0.0


def test_judge_only_missing_gating_metric_raises():
    with pytest.raises(ValueError, match="missing"):
        judge_only_score({"correctness": 1.0})


def test_load_judge_scores_reads_gating_and_contrast(tmp_path: Path):
    path = tmp_path / "judge.json"
    path.write_text(json.dumps({"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}), "utf-8")
    assert load_judge_scores(str(path)) == {"correctness": 0.9, "refusal": 0.95, "contrast": 0.8}


def test_load_judge_scores_without_contrast(tmp_path: Path):
    path = tmp_path / "judge.json"
    path.write_text(json.dumps({"correctness": 0.9, "refusal": 0.95}), "utf-8")
    assert load_judge_scores(str(path)) == {"correctness": 0.9, "refusal": 0.95}


def test_load_judge_scores_missing_gating_metric_raises(tmp_path: Path):
    path = tmp_path / "judge.json"
    path.write_text(json.dumps({"correctness": 0.9}), "utf-8")
    with pytest.raises(ValueError, match="refusal"):
        load_judge_scores(str(path))


def test_load_judge_scores_null_metric_raises(tmp_path: Path):
    path = tmp_path / "judge.json"
    path.write_text(json.dumps({"correctness": None, "refusal": 0.9}), "utf-8")
    with pytest.raises(ValueError, match="null"):
        load_judge_scores(str(path))


def test_composite_weights_accuracy_and_ragas_equally():
    zero_ragas = {name: 0.0 for name in RAGAS_METRICS}
    report = composite_score(lm_eval_accuracy=1.0, ragas_scores=zero_ragas)
    assert report["composite"] == pytest.approx(ACCURACY_WEIGHT)


def test_composite_ignores_unknown_ragas_metrics():
    scores = perfect_ragas()
    scores["stray_metric"] = 0.0
    report = composite_score(lm_eval_accuracy=0.6, ragas_scores=scores)
    assert "stray_metric" not in report["metrics"]
    assert report["metrics"]["ragas_mean"] == 1.0


def test_composite_requires_known_ragas_metric():
    with pytest.raises(ValueError, match="at least one"):
        composite_score(lm_eval_accuracy=0.9, ragas_scores={"stray": 1.0})


def test_composite_surfaces_missing_ragas_metrics():
    # Partial sets keep "at least one metric" semantics but name the
    # absent legs.
    report = composite_score(lm_eval_accuracy=0.8, ragas_scores={"faithfulness": 1.0})
    assert report["missing_ragas_metrics"] == [
        name for name in RAGAS_METRICS if name != "faithfulness"
    ]
    assert report["metrics"]["ragas_mean"] == 1.0  # mean over the present metric only


def test_composite_full_ragas_set_reports_no_missing_metrics():
    report = composite_score(lm_eval_accuracy=0.8, ragas_scores=perfect_ragas())
    assert "missing_ragas_metrics" not in report


def test_judge_availability_gates_when_present():
    degraded = {"correctness": 0.85, "refusal": 0.95, "availability": 0.90, "answer_quality": 0.94}
    report = composite_score(
        lm_eval_accuracy=0.8, ragas_scores=perfect_ragas(), judge_scores=degraded
    )
    assert report["passed"] is False
    assert report["judge"]["availability"] == 0.90
    assert report["judge"]["answer_quality"] == 0.94
    assert report["judge"]["thresholds"]["availability"] == 0.95

    healthy = {**degraded, "availability": 0.96}
    ok_report = composite_score(
        lm_eval_accuracy=0.8, ragas_scores=perfect_ragas(), judge_scores=healthy
    )
    assert ok_report["passed"] is True


def test_load_lm_eval_accuracy_averages_tasks(tmp_path: Path):
    results = {
        "results": {
            "telecom_qa": {"acc,none": 0.72, "acc_stderr,none": 0.06},
            "oranbench_qa": {"acc,none": 0.68},
        }
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results), encoding="utf-8")
    assert load_lm_eval_accuracy(str(path)) == pytest.approx(0.70)


def test_load_lm_eval_accuracy_accepts_bare_acc_key(tmp_path: Path):
    results = {"results": {"telecom_qa": {"acc": 0.8}}}
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results), encoding="utf-8")
    assert load_lm_eval_accuracy(str(path)) == pytest.approx(0.8)


def test_load_lm_eval_accuracy_rejects_task_without_metric(tmp_path: Path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"results": {"telecom_qa": {}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no accuracy metric"):
        load_lm_eval_accuracy(str(path))


def test_load_ragas_scores_filters_to_known_metrics(tmp_path: Path):
    path = tmp_path / "ragas.json"
    path.write_text(json.dumps({"faithfulness": 0.9, "extra": 1.0}), encoding="utf-8")
    assert load_ragas_scores(str(path)) == {"faithfulness": 0.9}


@pytest.mark.parametrize("payload", ["[]", '{"results": []}'])
def test_load_lm_eval_accuracy_rejects_non_object_json(tmp_path: Path, payload):
    path = tmp_path / "results.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        load_lm_eval_accuracy(str(path))


@pytest.mark.parametrize("task_value", [5, "acc", ["acc"], None])
def test_load_lm_eval_accuracy_rejects_non_object_task_value(tmp_path: Path, task_value):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"results": {"telecom_qa": task_value}}), encoding="utf-8")
    with pytest.raises(ValueError, match="must map to an object"):
        load_lm_eval_accuracy(str(path))


def test_load_lm_eval_accuracy_coerces_numeric_string(tmp_path: Path):
    # A quoted accuracy (some harness writers emit strings) still gates.
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"results": {"telecom_qa": {"acc,none": "0.8"}}}), encoding="utf-8")
    assert load_lm_eval_accuracy(str(path)) == pytest.approx(0.8)


def test_load_lm_eval_accuracy_rejects_non_numeric_metric(tmp_path: Path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"results": {"telecom_qa": {"acc,none": "n/a"}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a number"):
        load_lm_eval_accuracy(str(path))


def test_load_lm_eval_accuracy_rejects_non_finite_metric(tmp_path: Path):
    # A bare Infinity literal parses via json.load.
    path = tmp_path / "results.json"
    path.write_text('{"results": {"telecom_qa": {"acc,none": Infinity}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="not finite"):
        load_lm_eval_accuracy(str(path))


def test_load_ragas_scores_rejects_non_finite_metric(tmp_path: Path):
    # A bare NaN literal parses via json.load.
    path = tmp_path / "ragas.json"
    path.write_text('{"faithfulness": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="not finite"):
        load_ragas_scores(str(path))


def test_load_judge_scores_rejects_non_finite_metric(tmp_path: Path):
    path = tmp_path / "judge.json"
    path.write_text('{"correctness": Infinity, "refusal": 0.9}', encoding="utf-8")
    with pytest.raises(ValueError, match="not finite"):
        load_judge_scores(str(path))


@pytest.mark.parametrize("value", [[], {}, ["0.8"]])
def test_as_finite_score_rejects_non_numeric_containers(value):
    # float() raises TypeError (not ValueError) for list/dict values.
    with pytest.raises(ValueError, match="is not a number"):
        as_finite_score(value, "ragas metric faithfulness")


def test_as_finite_score_rejects_boolean_values():
    # float(True) == 1.0 — a JSON true must not gate as a perfect score.
    with pytest.raises(ValueError, match="is a boolean"):
        as_finite_score(True, "ragas metric faithfulness")


def test_load_judge_scores_rejects_boolean_metric(tmp_path: Path):
    # The gate's own example: {"correctness": true} must not pass at 1.0.
    path = tmp_path / "judge.json"
    path.write_text('{"correctness": true, "refusal": 0.9}', encoding="utf-8")
    with pytest.raises(ValueError, match="is a boolean"):
        load_judge_scores(str(path))
