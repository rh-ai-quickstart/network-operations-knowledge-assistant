"""Preflight reports cluster readiness and comparison pins independently."""

import argparse
from pathlib import Path
from unittest.mock import Mock

import noka_cli.__main__ as cli
from noka_cli.cluster import UpError

ROOT = Path(__file__).resolve().parents[3]


def _config(run_finetune: bool = True) -> Mock:
    config = Mock()
    config.run_finetune = run_finetune
    config.mode = "gpu"
    config.namespace = "noka"
    config.context = ""
    config.release = "noka"
    config.values = {}
    return config


def _args(action: str) -> argparse.Namespace:
    return argparse.Namespace(
        action=action, env_file=Path(".env"), output=Path("artifacts/pipeline-manifest.yaml")
    )


def _installed(monkeypatch, config, *, check_error=None, pins_error=None, calls=None):
    orchestrator = Mock()

    def _check():
        calls.append("check")
        if check_error:
            raise check_error

    def _pins(values):
        calls.append("pins")
        if pins_error:
            raise pins_error

    orchestrator.check = _check
    monkeypatch.setattr(cli, "resolve", Mock(return_value=config))
    monkeypatch.setattr(cli, "Cluster", Mock())
    monkeypatch.setattr(cli, "Release", Mock())
    monkeypatch.setattr(cli, "Orchestrator", Mock(return_value=orchestrator))
    monkeypatch.setattr(cli, "resolve_comparison_pins", _pins)
    monkeypatch.setattr(cli, "validate_comparison_profile", Mock())


def test_preflight_checks_the_cluster_before_resolving_pins(monkeypatch, capsys):
    calls: list[str] = []
    _installed(monkeypatch, _config(), calls=calls)
    assert cli._run(_args("preflight"), ROOT) == 0
    assert calls == ["check", "pins"]
    assert "Preflight passed." in capsys.readouterr().out


def test_preflight_reports_pin_failure_after_a_passing_cluster_check(monkeypatch, capsys):
    calls: list[str] = []
    _installed(
        monkeypatch,
        _config(),
        pins_error=UpError("Cannot resolve EVAL_TRAINER_IMAGE: skopeo missing"),
        calls=calls,
    )
    assert cli._run(_args("preflight"), ROOT) == 1
    assert calls == ["check", "pins"]
    captured = capsys.readouterr()
    assert "Comparison pin resolution failed: Cannot resolve EVAL_TRAINER_IMAGE" in captured.err
    assert "Preflight passed." not in captured.out


def test_preflight_reports_pin_failure_after_a_failing_cluster_check(monkeypatch, capsys):
    calls: list[str] = []
    _installed(
        monkeypatch,
        _config(),
        check_error=UpError("No Ready, schedulable GPU node matches the selected GPU profile."),
        pins_error=UpError("Cannot resolve EVAL_TRAINER_IMAGE: skopeo missing"),
        calls=calls,
    )
    assert cli._run(_args("preflight"), ROOT) == 1
    assert calls == ["check", "pins"]
    captured = capsys.readouterr()
    assert "Cluster check failed: No Ready, schedulable GPU node" in captured.err
    assert "Comparison pin resolution failed: Cannot resolve EVAL_TRAINER_IMAGE" in captured.err


def test_preflight_reports_cluster_failure_with_pins_passing(monkeypatch, capsys):
    calls: list[str] = []
    _installed(
        monkeypatch,
        _config(),
        check_error=UpError("Cluster does not serve serving.kserve.io/v1beta1."),
        calls=calls,
    )
    assert cli._run(_args("preflight"), ROOT) == 1
    assert calls == ["check", "pins"]
    captured = capsys.readouterr()
    assert "Cluster check failed: Cluster does not serve" in captured.err


def test_preflight_skips_pins_when_not_fine_tuning(monkeypatch, capsys):
    calls: list[str] = []
    _installed(monkeypatch, _config(run_finetune=False), calls=calls)
    assert cli._run(_args("preflight"), ROOT) == 0
    assert calls == ["check"]
    assert "Preflight passed." in capsys.readouterr().out


def test_compile_still_resolves_pins_first(monkeypatch):
    calls: list[str] = ["start"]

    def _pins(values):
        calls.append("pins")

    monkeypatch.setattr(cli, "resolve", Mock(return_value=_config()))
    monkeypatch.setattr(cli, "Cluster", Mock())
    monkeypatch.setattr(cli, "resolve_comparison_pins", _pins)
    monkeypatch.setattr(cli, "validate_comparison_profile", Mock())

    def _compiled(values, output, *, require_promotion):
        calls.append("compile")
        return Mock(version_name="v1")

    monkeypatch.setattr(cli, "compile_deployment", _compiled)
    assert cli._run(_args("compile"), ROOT) == 0
    assert calls == ["start", "pins", "compile"]
