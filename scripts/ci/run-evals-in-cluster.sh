#!/usr/bin/env bash
# Deploy the in-cluster eval Job by upgrading the release with
# evals.job.enabled=true, then wait on it and turn its completion status
# into the promotion-gate verdict. Run via `make evals-in-cluster`;
# NAMESPACE is required. Leg toggles, judge endpoint overrides and the
# wait budget come from the EVAL_* env vars (defaults in the code below).
#
# The wait is a poll loop, not `oc wait`: oc wait exits immediately on a
# transient API error instead of retrying through its --timeout, which
# would turn a blip into a spurious gate FAIL. Here a failed `oc get` is
# a warning and the next poll retries.
set -euo pipefail

NAMESPACE=${NAMESPACE:?NAMESPACE is required}
HELM_RELEASE=${HELM_RELEASE:-noka}
EVAL_JOB_WAIT=${EVAL_JOB_WAIT:-125m}
POLL_INTERVAL_SECS=15

# Check for the platform MLflow (platform-operator scope, not installed
# by the chart) before deploying, so the failure mode is this message
# rather than a Job failing mid-run when it cannot log its metrics.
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

# Validate before the upgrade deploys the Job — a malformed value would
# otherwise die in bash arithmetic later and leave a running Job with no
# verdict.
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

# Condition status ("True"/"False"/"") of the Job; transient oc failures
# are signalled via exit status (runs in a subshell, so a flag variable
# here would never reach the caller).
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

# Credentials reach the cluster as Kubernetes Secrets, never through
# helm --set/--set-literal (those leak through ps aux, shell logs and
# Helm release metadata). The Secrets are applied over stdin so the
# values never appear on a process command line either — printf is a
# shell builtin (keep it that way: an external printf would leak into
# ps aux). Workloads reference both Secrets with optional: true.
apply_secret() { # $1 = secret name, $2 = key, $3 = value
	# shellcheck disable=SC2059  # the format string carries no user data
	printf 'apiVersion: v1\nkind: Secret\nmetadata:\n  name: %s\n  namespace: %s\ntype: Opaque\nstringData:\n  %s: "%s"\n' \
		"$1" "$NAMESPACE" "$2" "$3" | oc apply -f - >/dev/null
}
apply_credentials() {
	if [ -n "${HF_TOKEN:-}" ]; then
		# The eval Job reads hf-token for its dataset pull.
		apply_secret hf-token HF_TOKEN "$HF_TOKEN"
	fi
	if [ -n "${EVAL_JUDGE_API_KEY:-}" ]; then
		apply_secret eval-judge-key EVAL_JUDGE_API_KEY "$EVAL_JUDGE_API_KEY"
	fi
}
# Applied BEFORE the upgrade (post-upgrade hooks and the eval Job need
# them) and again AFTER (and on upgrade failure): an old release may
# still own a chart-managed copy from the previous --set flow, which
# this upgrade deletes — helm's deletion is stored-manifest-diff based,
# so the pre-upgrade apply cannot prevent it; the post-upgrade apply
# restores it. One-time migration caveat: during that single upgrading
# run the deletion lands before the re-apply, so the post-upgrade hooks
# and the eval Job of THAT run may briefly see the Secret missing
# (workloads read it with optional: true -> anonymous access). Default
# models and datasets are ungated, so only gated-content users are
# affected, on that single run. Afterwards the out-of-band copy is the
# only one and every apply here is a no-op refresh.
apply_credentials

# Clear the credential values from the release: the upgrade uses
# --reuse-values, so a token/key --set by a previous (pre-secrets-
# hygiene) run would otherwise stick in Helm release metadata forever
# and keep rendering a chart-managed Secret alongside the out-of-band
# one.
credential_reset_flags=(
	--set "serving.hfToken="
	--set "evals.job.judge.apiKey="
)
# Leg toggles are always pinned explicitly — the upgrade uses
# --reuse-values, so a disable from a previous run would otherwise stick.
# The chart refuses to render when every leg is off (nothing would gate).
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
# --set-literal preserves URLs, model IDs and API keys verbatim.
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
)
# --timeout 30m: the upgrade runs the same post-upgrade hooks `make
# deploy` budgets 30m for; helm's default 5m would cut them off.
if ! helm upgrade --install "$HELM_RELEASE" chart/ \
	--namespace "$NAMESPACE" --reuse-values \
	--set evals.job.enabled=true --set evals.job.runId="$run_id" \
	"${judge_flags[@]}" \
	"${credential_reset_flags[@]}" \
	--timeout 30m
then
	# The upgrade can fail AFTER the eval Job was applied (e.g. a
	# post-upgrade hook blew the 30m budget) — set -e would then exit
	# silently while the Job keeps running with nobody observing its
	# verdict. Name it so the operator can find, judge, or clean it up.
	cat >&2 <<EOF
ERROR: helm upgrade failed — the eval job may still be running (it is not being waited on).
Check:   oc get -n $NAMESPACE job/$job
Logs:    oc logs -n $NAMESPACE job/$job
Cleanup: oc delete -n $NAMESPACE job/$job
EOF
	# A failed upgrade may already have deleted a chart-managed copy of
	# the Secrets (see apply_credentials above) — re-apply so the
	# out-of-band copies survive the failure instead of staying deleted.
	apply_credentials
	exit 1
fi

# Migration restore (see apply_credentials): re-apply after the upgrade
# in case it deleted a chart-managed copy it still owned.
apply_credentials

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
		# Warn once per outage, not once per poll; the deadline check
		# above still ends the wait if oc stays broken.
		if [ "$oc_error" -eq 0 ]; then
			echo "WARN: oc get job/$job failed (transient API error?) — retrying every ${POLL_INTERVAL_SECS}s" >&2
		fi
		oc_error=1
	else
		oc_error=0
	fi
	if [ "$oc_failed" -eq 0 ] && [ "$complete" = "True" ]; then
		echo "Gate PASSED. Report:"
		# Cosmetic dump only: a failed log fetch must never flip the verdict.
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
