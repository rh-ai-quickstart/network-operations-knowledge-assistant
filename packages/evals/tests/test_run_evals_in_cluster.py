"""Tests for the in-cluster eval wait script (scripts/ci/run-evals-in-cluster.sh).

The script's cluster calls (oc, helm) are stubbed on PATH: the point is
the script's own control flow — the upgrade-failure path must name the
possibly-running eval Job before exiting nonzero (APPENG-7119) instead
of dying silently under set -e while the Job runs on unwaited.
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
# tests can pin WHICH Job was polled.
printf '%s\\n' "$*" >> "$OC_ARGS_FILE"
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
    tmp_path: Path, *, helm_exit: int, job_complete: str = "", job_failed: str = ""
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
        "OC_COMPLETE": job_complete,
        "OC_FAILED": job_failed,
    }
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
