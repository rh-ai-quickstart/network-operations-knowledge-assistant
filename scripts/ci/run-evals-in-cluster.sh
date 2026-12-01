#!/usr/bin/env bash
# In-cluster eval Job (APPENG-7099): deploy the Job by upgrading the
# release with evals.job.enabled=true, then wait on it and turn its
# completion status into the promotion-gate verdict.
#
# Run via `make evals-in-cluster` from the repo root (Makefile recipes
# run under /bin/sh — hence this script, same convention as evals-run →
# run-nightly-evals.sh). Prerequisites:
#   - oc logged in to the cluster holding the release
#   - the noka-evals image built and pushed (make containers-build-evals
#     push-images) and the release deployed (make deploy)
#   - helm logged in to the same cluster (reads/updates the release)
# Env:
#   - NAMESPACE (required), HELM_RELEASE (default: noka)
#   - EVAL_JOB_WAIT (default: 125m; accepted suffixes s/m/h, bare = seconds)
#     — max wall-clock wait for the Job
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

wait_seconds() { # "125m" | "90s" | "2h" | "7500" -> seconds
	case "$1" in
	*h) echo $((${1%h} * 3600)) ;;
	*m) echo $((${1%m} * 60)) ;;
	*s) echo $((${1%s})) ;;
	*) echo $(($1)) ;;
	esac
}

# Condition status ("True"/"False"/"") of the Job; empty + warn on a
# transient oc error so the poll loop retries instead of aborting.
job_condition() { # $1 = condition type (Complete | Failed)
	local value
	if value=$(oc get "job/$job" -n "$NAMESPACE" \
		-o jsonpath="{.status.conditions[?(@.type==\"$1\")].status}" 2>/dev/null); then
		oc_error=0
		printf '%s' "$value"
	else
		if [ "${oc_error:-0}" -eq 0 ]; then
			echo "WARN: oc get job/$job failed (transient API error?) — retrying every ${POLL_INTERVAL_SECS}s" >&2
		fi
		oc_error=1
		printf ''
	fi
}

run_id=$(date +%Y%m%d%H%M%S)
job="evals-$run_id"
# --timeout 30m: the upgrade runs the same post-upgrade hooks `make
# deploy` budgets 30m for (seed's OGX wait, model-sync); helm's default
# 5m would cut them off mid-run.
helm upgrade --install "$HELM_RELEASE" chart/ \
	--namespace "$NAMESPACE" --reuse-values \
	--set evals.job.enabled=true --set evals.job.runId="$run_id" \
	--timeout 30m

budget_secs=$(wait_seconds "$EVAL_JOB_WAIT")
deadline=$(( $(date +%s) + budget_secs ))
echo "Waiting for in-cluster eval job $job (gate verdict = job status, budget ${EVAL_JOB_WAIT})..."
oc_error=0
while :; do
	complete=$(job_condition "Complete")
	failed=$(job_condition "Failed")
	if [ "$complete" = "True" ]; then
		echo "Gate PASSED. Report:"
		# Cosmetic dump only: a failed log fetch must never flip the
		# verdict, so it degrades to a warning and the branch exits 0.
		oc logs -n "$NAMESPACE" "job/$job" 2>/dev/null | tail -n 25 \
			|| echo "WARN: could not fetch job logs (oc logs -n $NAMESPACE job/$job)"
		exit 0
	fi
	if [ "$failed" = "True" ]; then
		echo "Gate FAILED (composite below threshold or a leg errored) — see: oc logs -n $NAMESPACE job/$job"
		exit 1
	fi
	if [ "$(date +%s)" -ge "$deadline" ]; then
		echo "eval job neither completed nor failed within $EVAL_JOB_WAIT — see: oc logs -n $NAMESPACE job/$job"
		exit 1
	fi
	sleep "$POLL_INTERVAL_SECS"
done
