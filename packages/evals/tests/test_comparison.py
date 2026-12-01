"""Tests for the base / tuned / tuned+RAG comparison report."""

import json
from pathlib import Path

import pytest
from evals.compare import main as compare_main
from evals.comparison import comparison_report
from evals.composite import RAGAS_METRICS


def perfect_ragas() -> dict[str, float]:
    return {name: 1.0 for name in RAGAS_METRICS}


def write_lm_eval_results(path: Path, accuracy: float) -> Path:
    path.write_text(
        json.dumps({"results": {"telecom_qa": {"acc,none": accuracy}}}), encoding="utf-8"
    )
    return path


def write_ragas(path: Path, scores: dict[str, float]) -> Path:
    path.write_text(json.dumps(scores), encoding="utf-8")
    return path


def test_report_has_three_configurations():
    report = comparison_report(base_accuracy=0.6, tuned_accuracy=0.7, ragas_scores=perfect_ragas())
    assert set(report["configurations"]) == {"base", "tuned", "tuned_rag"}


def test_osft_delta_is_tuned_minus_base():
    report = comparison_report(
        base_accuracy=0.62, tuned_accuracy=0.71, ragas_scores=perfect_ragas()
    )
    assert report["configurations"]["base"]["mcq_accuracy"] == pytest.approx(0.62)
    assert report["configurations"]["tuned"]["mcq_accuracy"] == pytest.approx(0.71)
    assert report["stage_impacts"]["osft"]["mcq_accuracy_delta"] == pytest.approx(0.09)


def test_osft_delta_can_be_negative_when_tuning_regresses():
    report = comparison_report(base_accuracy=0.8, tuned_accuracy=0.75, ragas_scores=perfect_ragas())
    assert report["stage_impacts"]["osft"]["mcq_accuracy_delta"] == pytest.approx(-0.05)


def test_tuned_rag_matches_composite_of_tuned_and_ragas():
    ragas = {name: 0.8 for name in RAGAS_METRICS}
    report = comparison_report(base_accuracy=0.6, tuned_accuracy=0.7, ragas_scores=ragas)
    tuned_rag = report["configurations"]["tuned_rag"]
    assert tuned_rag["metrics"]["mcq_accuracy"] == pytest.approx(0.7)
    assert tuned_rag["metrics"]["ragas_mean"] == pytest.approx(0.8)
    assert tuned_rag["composite"] == pytest.approx(0.75)
    assert report["stage_impacts"]["rag"]["ragas_mean"] == pytest.approx(0.8)
    assert report["stage_impacts"]["rag"]["composite"] == pytest.approx(0.75)


def test_compare_cli_writes_report(tmp_path: Path, capsys):
    base_path = write_lm_eval_results(tmp_path / "base.json", 0.6)
    tuned_path = write_lm_eval_results(tmp_path / "tuned.json", 0.7)
    ragas_path = write_ragas(tmp_path / "ragas.json", perfect_ragas())
    output_path = tmp_path / "comparison.json"

    exit_code = compare_main(
        [
            "--lm-eval-base",
            str(base_path),
            "--lm-eval-tuned",
            str(tuned_path),
            "--ragas",
            str(ragas_path),
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["configurations"]["base"]["mcq_accuracy"] == pytest.approx(0.6)
    assert report["configurations"]["tuned"]["mcq_accuracy"] == pytest.approx(0.7)
    # The report is also printed for CI logs.
    printed = json.loads(capsys.readouterr().out)
    assert printed == report


def test_compare_cli_rejects_missing_ragas_metrics(tmp_path: Path):
    base_path = write_lm_eval_results(tmp_path / "base.json", 0.6)
    tuned_path = write_lm_eval_results(tmp_path / "tuned.json", 0.7)
    ragas_path = write_ragas(tmp_path / "ragas.json", {"stray": 1.0})
    # Fires at load time now (naming the file's missing metrics), not
    # later at composite_score's "at least one of" check — same rejection.
    with pytest.raises(ValueError, match="contain no metrics"):
        compare_main(
            [
                "--lm-eval-base",
                str(base_path),
                "--lm-eval-tuned",
                str(tuned_path),
                "--ragas",
                str(ragas_path),
            ]
        )
