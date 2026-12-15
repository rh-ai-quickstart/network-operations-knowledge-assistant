#!/usr/bin/env bash
# Assert .env BFF variables reach `make dev-api` (and unset/empty stay unset).
set -euo pipefail

MAKE_CMD="${MAKE:-make}"
GUARD_ENV="$(mktemp)"
trap 'rm -f "$GUARD_ENV"' EXIT

printf 'OGX_BASE_URL=http://bff-env-guard:8321\nOGX_MODEL=env-guard-model\nOGX_VECTOR_STORE_NAME=env-guard-store\nOGX_VECTOR_STORE_ID=\nMODEL_TIMEOUT_SECONDS=91\nCORS_ORIGINS=http://env-guard.example\n' > "$GUARD_ENV"
DUMP_CMD='env | grep -E "^(OGX_BASE_URL|OGX_MODEL|OGX_VECTOR_STORE_NAME|OGX_VECTOR_STORE_ID|OGX_VECTOR_STORE_TTL_SECONDS|OGX_API_KEY|MODEL_TIMEOUT_SECONDS|CORS_ORIGINS)=" || true'

DUMP="$(env -u OGX_BASE_URL -u OGX_MODEL -u OGX_VECTOR_STORE_NAME -u OGX_VECTOR_STORE_ID -u OGX_VECTOR_STORE_TTL_SECONDS -u OGX_API_KEY -u MODEL_TIMEOUT_SECONDS -u CORS_ORIGINS \
	"$MAKE_CMD" --no-print-directory dev-api ENV_FILE="$GUARD_ENV" BFF_DEV_CMD="$DUMP_CMD")"
echo "$DUMP" | grep -q '^OGX_BASE_URL=http://bff-env-guard:8321$' || { echo "dev-api FAILED: OGX_BASE_URL missing"; exit 1; }
echo "$DUMP" | grep -q '^OGX_MODEL=env-guard-model$' || { echo "dev-api FAILED: OGX_MODEL missing"; exit 1; }
echo "$DUMP" | grep -q '^OGX_VECTOR_STORE_NAME=env-guard-store$' || { echo "dev-api FAILED: OGX_VECTOR_STORE_NAME missing"; exit 1; }
echo "$DUMP" | grep -q '^MODEL_TIMEOUT_SECONDS=91$' || { echo "dev-api FAILED: MODEL_TIMEOUT_SECONDS missing"; exit 1; }
echo "$DUMP" | grep -q '^CORS_ORIGINS=http://env-guard.example$' || { echo "dev-api FAILED: CORS_ORIGINS missing"; exit 1; }
if echo "$DUMP" | grep -q '^OGX_VECTOR_STORE_ID='; then
	echo "dev-api FAILED: empty .env variable must stay unset"; exit 1
fi

NEG="$(env -u OGX_BASE_URL -u OGX_MODEL -u OGX_VECTOR_STORE_NAME -u OGX_VECTOR_STORE_ID -u OGX_VECTOR_STORE_TTL_SECONDS -u OGX_API_KEY -u MODEL_TIMEOUT_SECONDS -u CORS_ORIGINS \
	"$MAKE_CMD" --no-print-directory dev-api ENV_FILE=/dev/null BFF_DEV_CMD="$DUMP_CMD")"
if echo "$NEG" | grep -q -E '^(OGX_BASE_URL|OGX_MODEL|OGX_VECTOR_STORE_NAME|OGX_VECTOR_STORE_ID|OGX_VECTOR_STORE_TTL_SECONDS|OGX_API_KEY|MODEL_TIMEOUT_SECONDS|CORS_ORIGINS)='; then
	echo "dev-api FAILED: BFF variables exported with empty .env"; exit 1
fi
echo "dev-api env wiring verified"
