#!/usr/bin/env bash
# In-cluster eval Job (APPENG-7099): deploy the Job by upgrading the
# release with evals.job.enabled=true, then wait on it and turn its
# completion status into the promotion-gate verdict.
#
# Run via `make evals-in-cluster` from the repo root (Makefile recipes
# run under /bin/sh, which has no `wait -n` — hence this script, same
# convention as evals-run → run-nightly-evals.sh). Prerequisites:
#   - oc logged in to the cluster holding the release
#   - the noka-evals image built and pushed (make containers-build-evals
#     push-images) and the release deployed (make deploy)
#   - helm logged in to the same cluster (reads/updates the release)
# Env:
#   - NAMESPACE (required), HELM_RELEASE (default: noka)
#   - EVAL_JOB_WAIT (default: 125m) — max wait for the Job
set -euo pipefail

NAMESPACE=${NAMESPACE:?NAMESPACE is required}
HELM_RELEASE=${HELM_RELEASE:-noka}
EVAL_JOB_WAIT=${EVAL_JOB_WAIT:-125m}

run_id=$(date +%Y%m%d%H%M%S)
job="evals-$run_id"
helm upgrade --install "$HELM_RELEASE" chart/ \
	--namespace "$NAMESPACE" --reuse-values \
	--set evals.job.enabled=true --set evals.job.runId="$run_id"

echo "Waiting for in-cluster eval job $job (gate verdict = job status)..."
# Wait on Complete and Failed concurrently; the first to return wins.
# wait -n is a bashism — this script runs under bash for exactly that.
oc wait --for=condition=complete --timeout="$EVAL_JOB_WAIT" "job/$job" -n "$NAMESPACE" &
complete_wait=$!
oc wait --for=condition=failed --timeout="$EVAL_JOB_WAIT" "job/$job" -n "$NAMESPACE" &
failed_wait=$!
wait -n || true
kill "$complete_wait" "$failed_wait" 2>/dev/null || true

complete=$(oc get "job/$job" -n "$NAMESPACE" \
	-o jsonpath='{.status.conditions[?(@.type=="Complete")].status}')
failed=$(oc get "job/$job" -n "$NAMESPACE" \
	-o jsonpath='{.status.conditions[?(@.type=="Failed")].status}')

if [ "$complete" = "True" ]; then
	echo "Gate PASSED. Report:"
	oc logs -n "$NAMESPACE" "job/$job" | tail -n 25
elif [ "$failed" = "True" ]; then
	echo "Gate FAILED (composite below threshold or a leg errored) — see: oc logs -n $NAMESPACE job/$job"
	exit 1
else
	echo "eval job neither completed nor failed within $EVAL_JOB_WAIT — see: oc logs -n $NAMESPACE job/$job"
	exit 1
fi
