"""Tests for the in-cluster eval wait script (scripts/ci/run-evals-in-cluster.sh).

The script's cluster calls (oc, helm) are stubbed on PATH: the point is
the script's own control flow — the upgrade-failure path must name the
possibly-running eval Job before exiting nonzero (APPENG-7119) instead
of dying silently under set -e while the Job runs on unwaited, and the
credential-delivery path (APPENG-7180) must keep tokens out of every
helm command line while shipping them as Kubernetes Secrets.
"""

import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WAIT_SCRIPT = REPO_ROOT / "scripts" / "ci" / "run-evals-in-cluster.sh"

OC_STUB = """\
#!/usr/bin/env bash
# oc stub: the MLflow svc precheck passes; Job condition queries echo
# $OC_COMPLETE / $OC_FAILED (empty = not set yet). Args are recorded so
# tests can pin WHICH Job was polled. `oc apply -f -` captures its stdin
# manifest (the credential-delivery path under test).
printf '%s\\n' "$*" >> "$OC_ARGS_FILE"
case "$*" in
*apply*)
	cat >> "$OC_APPLY_FILE"
	exit 0
	;;
esac
if [ "$2" = "svc" ]; then
	exit 0
fi
case "$*" in
*Complete*) echo "${OC_COMPLETE:-}" ;;
*Failed*) echo "${OC_FAILED:-}" ;;
*) echo "" ;;
esac
"""

HELM_STUB = """\
#!/usr/bin/env bash
# helm stub: record the upgrade args, exit with $HELM_EXIT.
printf '%s\\n' "$@" > "$HELM_ARGS_FILE"
exit "${HELM_EXIT:-0}"
"""


def run_wait_script(
    tmp_path: Path,
    *,
    helm_exit: int,
    job_complete: str = "",
    job_failed: str = "",
    hf_token: str = "",
    judge_api_key: str = "",
):
    """Run the wait script with stub oc/helm on PATH; return the result."""
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    (stub_bin / "oc").write_text(OC_STUB)
    (stub_bin / "helm").write_text(HELM_STUB)
    for stub in stub_bin.iterdir():
        stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{stub_bin}{os.pathsep}{os.environ['PATH']}",
        "NAMESPACE": "noka-test",
        "HELM_RELEASE": "noka",
        "EVAL_JOB_WAIT": "5s",
        "HELM_EXIT": str(helm_exit),
        "HELM_ARGS_FILE": str(tmp_path / "helm-args.txt"),
        "OC_ARGS_FILE": str(tmp_path / "oc-args.txt"),
        "OC_APPLY_FILE": str(tmp_path / "oc-apply.txt"),
        "OC_COMPLETE": job_complete,
        "OC_FAILED": job_failed,
    }
    # Hermetic credential env: a developer's real .env token is exported
    # into every make recipe (the Makefile `export HF_TOKEN`), so without
    # this the no-credential tests would fail on any machine with an
    # .env carrying a token.
    env.pop("HF_TOKEN", None)
    env.pop("EVAL_JUDGE_API_KEY", None)
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if judge_api_key:
        env["EVAL_JUDGE_API_KEY"] = judge_api_key
    return subprocess.run(
        ["bash", str(WAIT_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=REPO_ROOT,
    )


def job_scoped_oc_args(tmp_path: Path) -> list[str]:
    """Recorded oc invocations that reference a Job (the svc precheck excluded)."""
    oc_args = (tmp_path / "oc-args.txt").read_text().splitlines()
    return [line for line in oc_args if "job/" in line]


def helm_run_id(tmp_path: Path) -> str:
    """The runId the script passed to helm — the Job's name suffix."""
    helm_args = (tmp_path / "helm-args.txt").read_text().splitlines()
    for arg in helm_args:
        if arg.startswith("evals.job.runId="):
            run_id = arg.split("=", 1)[1]
            assert re.fullmatch(r"\d{14}", run_id), run_id
            return run_id
    raise AssertionError("helm was not passed evals.job.runId")


def test_upgrade_failure_warns_about_possibly_running_job(tmp_path):
    # set -e would exit silently while the Job runs unwaited; the script
    # must name it and the oc commands to act on it before exiting nonzero.
    result = run_wait_script(tmp_path, helm_exit=1)
    # The upgrade-failure contract is exit 1 specifically (prechecks use 2).
    assert result.returncode == 1
    stderr = result.stderr
    assert "helm upgrade failed" in stderr
    assert "may still be running" in stderr
    # The named Job is the one helm was told to create (evals-<runId>).
    run_id = helm_run_id(tmp_path)
    assert f"oc get -n noka-test job/evals-{run_id}" in stderr
    assert f"oc logs -n noka-test job/evals-{run_id}" in stderr
    assert f"oc delete -n noka-test job/evals-{run_id}" in stderr
    assert "Waiting for in-cluster eval job" not in result.stdout
    assert job_scoped_oc_args(tmp_path) == []
    # The Job enablement was passed before helm failed.
    helm_args = (tmp_path / "helm-args.txt").read_text().splitlines()
    assert "evals.job.enabled=true" in helm_args


def test_upgrade_success_runs_the_job_and_gates_on_completion(tmp_path):
    result = run_wait_script(tmp_path, helm_exit=0, job_complete="True")
    assert result.returncode == 0
    assert "Gate PASSED" in result.stdout
    assert "may still be running" not in result.stderr
    helm_args = (tmp_path / "helm-args.txt").read_text().splitlines()
    assert "evals.job.enabled=true" in helm_args
    # The poll must target THIS run's Job (evals-<runId>), never a stale
    # or unsuffixed job/evals — the polled Job name is cross-checked
    # against the runId helm was passed.
    run_id = helm_run_id(tmp_path)
    oc_jobs = job_scoped_oc_args(tmp_path)
    assert oc_jobs, "the wait loop never queried the Job"
    for oc_args in oc_jobs:
        assert f"job/evals-{run_id}" in oc_args, oc_args


def test_job_failed_verdict_fails_the_gate(tmp_path):
    # A completed-but-failed eval Job is a gate FAIL: swapping the
    # complete/failed checks or flipping this branch's exit code would
    # otherwise promote a branch whose evals ran below threshold.
    result = run_wait_script(tmp_path, helm_exit=0, job_complete="", job_failed="True")
    assert result.returncode == 1
    assert "Gate FAILED" in result.stdout
    assert "Gate PASSED" not in result.stdout
    assert "may still be running" not in result.stderr
    # The failure message names the run's own Job (evals-<runId>).
    run_id = helm_run_id(tmp_path)
    assert f"oc logs -n noka-test job/evals-{run_id}" in result.stdout


def test_upgrade_failure_still_restores_credentials(tmp_path):
    # A failed upgrade may already have deleted a chart-managed Secret
    # copy (one-time migration off the --set flow — helm deletes on
    # stored-manifest diff): the failure branch must re-apply the
    # out-of-band copies before exiting, or the Secrets stay deleted
    # with no release left to restore them.
    result = run_wait_script(
        tmp_path,
        helm_exit=1,
        hf_token="hf-test-token",
        judge_api_key="judge-key-test",
    )
    assert result.returncode == 1
    assert "helm upgrade failed" in result.stderr
    applied = (tmp_path / "oc-apply.txt").read_text()
    # Pre-upgrade apply + failure-branch re-apply: two of each Secret.
    assert applied.count("name: hf-token") == 2
    assert applied.count("name: eval-judge-key") == 2
    assert 'HF_TOKEN: "hf-test-token"' in applied


def test_credentials_travel_as_secrets_never_helm_args(tmp_path):
    # APPENG-7180 secrets hygiene: HF_TOKEN / EVAL_JUDGE_API_KEY must
    # reach the cluster as Kubernetes Secrets applied over stdin — never
    # through a helm --set/--set-literal flag (leaks into ps aux, shell
    # logs and Helm release metadata) and never on an oc command line
    # (--from-literal leaks into ps aux the same way).
    result = run_wait_script(
        tmp_path,
        helm_exit=0,
        job_complete="True",
        hf_token="hf-test-token",
        judge_api_key="judge-key-test",
    )
    assert result.returncode == 0
    helm_args = (tmp_path / "helm-args.txt").read_text()
    # No --set/--set-literal line carries a credential VALUE (the empty
    # clearing flags below are expected — they carry no value).
    for arg in helm_args.splitlines():
        assert not re.fullmatch(r"serving\.hfToken=.+", arg), arg
        assert not re.fullmatch(r"evals\.job\.judge\.apiKey=.+", arg), arg
    assert "hf-test-token" not in helm_args
    assert "judge-key-test" not in helm_args
    # The credential values are cleared from the release (--reuse-values
    # would otherwise keep a stuck --set from a pre-hygiene run alive in
    # Helm release metadata).
    assert "serving.hfToken=" in helm_args
    assert "evals.job.judge.apiKey=" in helm_args
    # Both Secrets were applied via stdin manifests (before AND after the
    # upgrade — the after-apply restores a chart-owned copy the upgrade
    # may have deleted).
    applied = (tmp_path / "oc-apply.txt").read_text()
    assert applied.count("name: hf-token") == 2
    assert applied.count("name: eval-judge-key") == 2
    assert 'HF_TOKEN: "hf-test-token"' in applied
    assert 'EVAL_JUDGE_API_KEY: "judge-key-test"' in applied
    assert "namespace: noka-test" in applied
    # No oc invocation carried a credential in its arguments.
    oc_args = (tmp_path / "oc-args.txt").read_text()
    assert "hf-test-token" not in oc_args
    assert "judge-key-test" not in oc_args


def test_no_credentials_no_secret_applies(tmp_path):
    # Ungated models and in-cluster (auth-ignoring) judge endpoints run
    # with no credentials at all: no Secret is applied, and the workload
    # env's optional: true secretKeyRef means anonymous access.
    result = run_wait_script(tmp_path, helm_exit=0, job_complete="True")
    assert result.returncode == 0
    oc_args = (tmp_path / "oc-args.txt").read_text()
    assert "apply" not in oc_args
    assert not (tmp_path / "oc-apply.txt").exists()
