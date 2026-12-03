#!/usr/bin/env bash
# In-cluster eval Job (APPENG-7099): deploy the Job by upgrading the
# release with evals.job.enabled=true, then wait on it and turn its
# completion status into the promotion-gate verdict.
#
# Run via `make evals-in-cluster` from the repo root (Makefile recipes
# run under /bin/sh — hence this script). Prerequisites:
#   - oc logged in to the cluster holding the release
#   - the noka-evals image built and pushed (make containers-build-evals
#     push-images) and the release deployed (make deploy)
#   - helm logged in to the same cluster (reads/updates the release)
# Env:
#   - NAMESPACE (required), HELM_RELEASE (default: noka)
#   - EVAL_JOB_WAIT (default: 125m; accepted suffixes s/m/h, bare = seconds)
#     — max wall-clock wait for the Job
#   - EVAL_MCQ_ENABLED / EVAL_RAGAS_ENABLED (default: true) — false skips
#     that composite leg; with either off the run gates judge-only (the
#     judge leg must stay enabled). Both off = judge-only smoke run.
#   - EVAL_JUDGE_ENABLED (default: true) — false skips the judge leg;
#     the run gates composite-only and takes roughly half the time
#   - EVAL_JUDGE_URL / EVAL_JUDGE_MODEL / EVAL_JUDGE_API_KEY
#     (default: empty) — judge endpoint overrides; empty = self-judging
#     (the deployed model server) with no bearer token
#   - EVAL_JUDGE_SAMPLE_QUESTIONS / EVAL_JUDGE_SAMPLE_OFF_TOPIC /
#     EVAL_JUDGE_SAMPLE_CONTRAST / EVAL_JUDGE_SAMPLE_SEED (default: 0) —
#     randomly sample N questions per judge fixture set (0 = all, the
#     gating default); seeded so reruns judge the same subset. Smoke-run
#     knob to cut the judge leg's wall-clock without disabling it.
#
# The wait is a poll loop, not `oc wait` + `wait -n`: oc wait exits
# immediately on a transient API/connection error instead of retrying
# through its --timeout, which used to turn a blip into a spurious
# gate FAIL minutes into a 2-hour budget. Here a failed `oc get` is a
# warning and the next poll retries; only the Job's own terminal
# conditions (or the wall clock) end the wait.
set -euo pipefail

NAMESPACE=${NAMESPACE:?NAMESPACE is required}
HELM_RELEASE=${HELM_RELEASE:-noka}
EVAL_JOB_WAIT=${EVAL_JOB_WAIT:-125m}
POLL_INTERVAL_SECS=15

# The eval Job logs its gating metrics to the RHOAI platform MLflow.
# Installing that MLflow (and configuring EvalHub) is platform-operator
# scope, not quickstart scope — the chart only wires to it. Check for
# it before deploying the Job so the failure mode is this message, not
# a Job that fails mid-run when it cannot log its metrics.
if ! oc get svc mlflow -n redhat-ods-applications >/dev/null 2>&1; then
	cat >&2 <<'EOF'
ERROR: RHOAI platform MLflow not found (no service mlflow in
redhat-ods-applications). The in-cluster eval Job requires it.
Install OpenShift AI with MLflow enabled (and configure EvalHub) on the
cluster — this quickstart assumes those platform services exist and
does not install them — or point mlflow.trackingUrl at your MLflow and
deploy with mlflow.enabled=true. See packages/evals/README.md.
EOF
	exit 2
fi

wait_seconds() { # "125m" | "90s" | "2h" | "7500" -> seconds
	case "$1" in
	*h) echo $((${1%h} * 3600)) ;;
	*m) echo $((${1%m} * 60)) ;;
	*s) echo $((${1%s})) ;;
	*) echo $(($1)) ;;
	esac
}

# Validate EVAL_JOB_WAIT BEFORE the upgrade deploys the Job: a malformed
# value (e.g. "125M", empty) would otherwise die in bash arithmetic
# later and leave a running eval Job behind with no verdict.
budget_secs=$(wait_seconds "$EVAL_JOB_WAIT") || {
	echo "EVAL_JOB_WAIT: invalid duration '$EVAL_JOB_WAIT' (suffix s/m/h, bare = seconds)" >&2
	exit 2
}
case "$budget_secs" in
'' | *[!0-9]*)
	echo "EVAL_JOB_WAIT: invalid duration '$EVAL_JOB_WAIT' (suffix s/m/h, bare = seconds)" >&2
	exit 2
	;;
esac
if [ "$budget_secs" -le 0 ]; then
	echo "EVAL_JOB_WAIT: must be positive, got '$EVAL_JOB_WAIT'" >&2
	exit 2
fi

# Condition status ("True"/"False"/"") of the Job. Transient oc failures
# are signalled via exit status — job_condition runs in a command
# substitution (a subshell), so writing a flag variable here would never
# reach the caller; the main loop owns the warn-once dedup instead.
job_condition() { # $1 = condition type (Complete | Failed); exits 1 on oc error
	local value
	if value=$(oc get "job/$job" -n "$NAMESPACE" \
		-o jsonpath="{.status.conditions[?(@.type==\"$1\")].status}" 2>/dev/null); then
		printf '%s' "$value"
	else
		return 1
	fi
}

run_id=$(date +%Y%m%d%H%M%S)
job="evals-$run_id"
# The eval Job pulls the GSMA/ot-lite dataset with the same scoped HF
# token the serving/ingestion workloads read (chart secret hf-token);
# pass it through when present so this upgrade (re)creates the secret.
hf_token_flags=()
if [ -n "${HF_TOKEN:-}" ]; then
	hf_token_flags=(--set "serving.hfToken=$HF_TOKEN")
fi
# Leg toggles: always pin them explicitly — the upgrade uses
# --reuse-values, so a disable from a previous run would otherwise
# stick. Anything but an explicit "false" runs the leg (the chart's own
# default). The chart refuses to render when a composite leg is off but
# the judge leg is too (nothing would gate).
leg_enabled() { # explicit "false" -> false, anything else (incl. unset) -> true
	if [ "$1" = "false" ]; then
		echo false
	else
		echo true
	fi
}
mcq_enabled=$(leg_enabled "${EVAL_MCQ_ENABLED:-true}")
ragas_enabled=$(leg_enabled "${EVAL_RAGAS_ENABLED:-true}")
judge_enabled=$(leg_enabled "${EVAL_JUDGE_ENABLED:-true}")
# Judge endpoint overrides: same always-pinned treatment (a URL set
# once must not stick to later runs). Use --set-literal for URLs,
# model IDs and API keys to preserve their characters verbatim.
judge_flags=(
	--set "evals.job.mcq.enabled=$mcq_enabled"
	--set "evals.job.ragas.enabled=$ragas_enabled"
	--set "evals.job.judge.enabled=$judge_enabled"
	--set "evals.job.judge.sample.questions=${EVAL_JUDGE_SAMPLE_QUESTIONS:-0}"
	--set "evals.job.judge.sample.offTopic=${EVAL_JUDGE_SAMPLE_OFF_TOPIC:-0}"
	--set "evals.job.judge.sample.contrast=${EVAL_JUDGE_SAMPLE_CONTRAST:-0}"
	--set "evals.job.judge.sample.seed=${EVAL_JUDGE_SAMPLE_SEED:-0}"
	--set-literal "evals.job.judge.url=${EVAL_JUDGE_URL:-}"
	--set-literal "evals.job.judge.model=${EVAL_JUDGE_MODEL:-}"
	--set-literal "evals.job.judge.apiKey=${EVAL_JUDGE_API_KEY:-}"
)
# --timeout 30m: the upgrade runs the same post-upgrade hooks `make
# deploy` budgets 30m for (seed's OGX wait, model-sync); helm's default
# 5m would cut them off mid-run.
if ! helm upgrade --install "$HELM_RELEASE" chart/ \
	--namespace "$NAMESPACE" --reuse-values \
	--set evals.job.enabled=true --set evals.job.runId="$run_id" \
	"${judge_flags[@]}" \
	"${hf_token_flags[@]}" \
	--timeout 30m
then
	# The upgrade can fail AFTER the eval Job was applied (e.g. a
	# post-upgrade hook blew the 30m budget). set -e would exit here
	# silently while the Job keeps running (up to its
	# activeDeadlineSeconds). The Job's own in-pod gate step consumes its
	# MLflow run; what goes unconsumed is the Job's exit status — the
	# verdict this script would have turned into pass/fail — because this
	# script already exited. The Job may later finish with nobody left to
	# observe that. Name it so the operator can find, judge, or clean it
	# up (oc get job below carries the verdict as the Job's status).
	cat >&2 <<EOF
ERROR: helm upgrade failed — the eval job may still be running (it is not being waited on).
Check:   oc get -n $NAMESPACE job/$job
Logs:    oc logs -n $NAMESPACE job/$job
Cleanup: oc delete -n $NAMESPACE job/$job
EOF
	exit 1
fi

deadline=$(( $(date +%s) + budget_secs ))
echo "Waiting for in-cluster eval job $job (gate verdict = job status, budget ${EVAL_JOB_WAIT})..."
oc_error=0
while :; do
	if [ "$(date +%s)" -ge "$deadline" ]; then
		echo "eval job neither completed nor failed within $EVAL_JOB_WAIT — see: oc logs -n $NAMESPACE job/$job"
		exit 1
	fi
	oc_failed=0
	complete=$(job_condition "Complete") || oc_failed=1
	failed=$(job_condition "Failed") || oc_failed=1
	if [ "$oc_failed" -eq 1 ]; then
		# Warn once per outage, not once per poll (~500 polls over the
		# default budget). The deadline check above still ends the wait
		# if oc stays broken.
		if [ "$oc_error" -eq 0 ]; then
			echo "WARN: oc get job/$job failed (transient API error?) — retrying every ${POLL_INTERVAL_SECS}s" >&2
		fi
		oc_error=1
	else
		oc_error=0
	fi
	if [ "$oc_failed" -eq 0 ] && [ "$complete" = "True" ]; then
		echo "Gate PASSED. Report:"
		# Cosmetic dump only: a failed log fetch must never flip the
		# verdict, so it degrades to a warning and the branch exits 0.
		oc logs -n "$NAMESPACE" "job/$job" 2>/dev/null | tail -n 25 \
			|| echo "WARN: could not fetch job logs (oc logs -n $NAMESPACE job/$job)"
		exit 0
	fi
	if [ "$oc_failed" -eq 0 ] && [ "$failed" = "True" ]; then
		echo "Gate FAILED (composite below threshold or a leg errored) — see: oc logs -n $NAMESPACE job/$job"
		exit 1
	fi
	sleep "$POLL_INTERVAL_SECS"
done
