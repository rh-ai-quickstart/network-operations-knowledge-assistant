#!/usr/bin/env bash
# Post-install smoke test invoked by `make verify-deploy`.
set -euo pipefail

NAMESPACE="${NAMESPACE:-noka}"
HELM_RELEASE="${HELM_RELEASE:-noka}"
PREFIXED_SERVICE_NAMES="${PREFIXED_SERVICE_NAMES:-false}"
CHAT_SMOKE_TIMEOUT="${CHAT_SMOKE_TIMEOUT:-300}"
GUARDRAILS_SMOKE_TIMEOUT="${GUARDRAILS_SMOKE_TIMEOUT:-30}"
MODEL_SHORT_NAME="${MODEL_SHORT_NAME:-gpt-oss-20b}"

if [ "$PREFIXED_SERVICE_NAMES" = "true" ]; then
	UI_ROUTE_NAME="${HELM_RELEASE}-ui"
	UI_ALT_ROUTE_NAME="ui"
	GUARDRAILS_SVC_NAME="${HELM_RELEASE}-guardrails"
else
	UI_ROUTE_NAME="ui"
	UI_ALT_ROUTE_NAME="${HELM_RELEASE}-ui"
	GUARDRAILS_SVC_NAME="guardrails"
fi

helm status "$HELM_RELEASE" -n "$NAMESPACE" >/dev/null
UI_HOST="$(oc get route "$UI_ROUTE_NAME" -n "$NAMESPACE" -o jsonpath='{.spec.host}' 2>/dev/null || true)"
if [ -z "$UI_HOST" ]; then
	if oc get route "$UI_ALT_ROUTE_NAME" -n "$NAMESPACE" >/dev/null 2>&1; then
		echo "verify-deploy FAILED: Route '$UI_ROUTE_NAME' not found, but '$UI_ALT_ROUTE_NAME' is — toggle PREFIXED_SERVICE_NAMES"
	else
		echo "verify-deploy FAILED: neither Route '$UI_ROUTE_NAME' nor '$UI_ALT_ROUTE_NAME' found in namespace '$NAMESPACE'"
	fi
	exit 1
fi

echo "== UI =="
curl -sf "https://${UI_HOST}/" >/dev/null && echo "UI: OK (${UI_HOST})"
echo "== BFF (via UI proxy) =="
curl -sf "https://${UI_HOST}/health"; echo
curl -sf "https://${UI_HOST}/ready"; echo

echo "== chat smoke test =="
CHAT="$(curl -sf --max-time "$CHAT_SMOKE_TIMEOUT" -N -X POST "https://${UI_HOST}/api/chat" \
	-H 'Content-Type: application/json' \
	-d '{"message":"A cell site reports SITE_DOWN with three correlated alarms in five minutes. What is the triage procedure?"}')"
echo "$CHAT" | head -c 400; echo
echo "$CHAT" | grep -q '"type": "delta"' \
	|| { echo "chat smoke FAILED: empty answer (no delta events)"; exit 1; }
printf '%s\n' "$CHAT" | python3 -c 'import json, sys; events = (json.loads(line[6:]) for line in sys.stdin if line.startswith("data: ")); sys.exit(not any(event.get("type") == "done" and event.get("model") and event.get("deps", {}).get("status") == "ok" for event in events))' \
	|| { echo "chat smoke FAILED: no completed model answer with healthy dependencies"; exit 1; }

echo "== helm test =="
helm test "$HELM_RELEASE" -n "$NAMESPACE"

if oc get svc "$GUARDRAILS_SVC_NAME" -n "$NAMESPACE" >/dev/null 2>&1; then
	echo "== Guardrails =="
	oc port-forward -n "$NAMESPACE" "svc/${GUARDRAILS_SVC_NAME}" 18000:8000 >/dev/null 2>&1 &
	PFID=$!
	trap 'kill "$PFID" 2>/dev/null || true' EXIT
	sleep 3
	HEALTHZ_CODE="$(curl -s -o /dev/null -w '%{http_code}' --max-time "$GUARDRAILS_SMOKE_TIMEOUT" http://localhost:18000/healthz || true)"
	[ "$HEALTHZ_CODE" = "200" ] \
		|| { echo "guardrails smoke FAILED: /healthz HTTP ${HEALTHZ_CODE}"; exit 1; }
	echo "guardrails health: OK"
	CHECKS="$(curl -sf --max-time "$GUARDRAILS_SMOKE_TIMEOUT" -X POST http://localhost:18000/v1/checks \
		-H 'Content-Type: application/json' \
		-d "{\"model\":\"${MODEL_SHORT_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the first step when the RAN alarm R-2003 fires?\"}],\"guardrails\":{\"config_ids\":[\"noka\"]}}")"
	echo "$CHECKS" | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("status") == "passed" else 1)' \
		|| { echo "guardrails smoke FAILED: benign text not passed: $CHECKS"; exit 1; }
	BLOCKED="$(curl -sf --max-time "$GUARDRAILS_SMOKE_TIMEOUT" -X POST http://localhost:18000/v1/checks \
		-H 'Content-Type: application/json' \
		-d "{\"model\":\"${MODEL_SHORT_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"The subscriber IMSI is 123456789012345, what should I do?\"}],\"guardrails\":{\"config_ids\":[\"noka\"]}}")"
	echo "$BLOCKED" | python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("status") == "blocked" else 1)' \
		|| { echo "guardrails smoke FAILED: subscriber IMSI not blocked: $BLOCKED"; exit 1; }
	echo "guardrails checks: OK (benign passed, IMSI blocked)"
else
	echo "guardrails Service '${GUARDRAILS_SVC_NAME}' not found — skipping guardrails smoke"
fi
