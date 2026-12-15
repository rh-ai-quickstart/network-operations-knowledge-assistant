#!/bin/sh
# sha256 of the ogx-ai run-config material (ogx-run-config ConfigMap +
# ogx-ai-env Secret, from one chart render with the deploy's value flags),
# injected by `make deploy` as the noka.io/ogx-run-config-checksum pod
# annotation: OGX pods roll only when the config content changes.
# Prints the sha256 on stdout, or nothing when ogx-ai is disabled; a
# failed render is fatal (must not be mistaken for "disabled").
# Usage: ogx-run-config-checksum.sh RELEASE CHART NAMESPACE [value flags...]
set -e

release=$1
chart=$2
namespace=$3
shift 3

if ! render=$(helm template "$release" "$chart" -n "$namespace" "$@"); then
	echo "ERROR: chart render failed while computing the ogx-run-config checksum" >&2
	echo "       (if HELM_EXTRA_ARGS is set, its flags must be valid for helm template too; otherwise this is a chart error)" >&2
	exit 1
fi

# Print the document whose "# Source:" marker contains the suffix $1, up to
# the next separator. First match wins — secret.yaml renders a second
# document (gcpServiceAccountFile) that is not hashed.
extract_doc() {
	printf '%s\n' "$render" | awk -v suffix="$1" '
		index($0, "# Source: ") == 1 && index($0, suffix) > 0 { in_doc = 1 }
		in_doc && /^---$/ { exit }
		in_doc { print }
	'
}

run_config=$(extract_doc '/templates/ogx-run-config.yaml')
env_secret=$(extract_doc '/charts/ogx-ai/templates/secret.yaml')

# ogx-ai disabled: neither document renders. One without the other is an
# error, not a skip — the hashed material must not silently shrink
# (secret-only changes would stop rolling OGX pods).
if [ -z "$run_config" ] && [ -z "$env_secret" ]; then
	exit 0
fi
if [ -z "$run_config" ] || [ -z "$env_secret" ]; then
	echo "ERROR: expected ogx-run-config and the ogx-ai-env Secret together, got only one" >&2
	exit 1
fi

# POSIX sh has no pipefail: a failed hasher would surface as an empty
# checksum, so treat empty as fatal rather than "ogx-ai disabled".
# sha256sum is GNU coreutils; macOS only ships shasum.
if command -v sha256sum >/dev/null 2>&1; then
	hash_input() { sha256sum; }
elif command -v shasum >/dev/null 2>&1; then
	hash_input() { shasum -a 256; }
else
	echo "ERROR: neither sha256sum nor shasum is available" >&2
	exit 1
fi
checksum=$(printf '%s\n%s' "$run_config" "$env_secret" | hash_input | cut -d' ' -f1)
if [ -z "$checksum" ]; then
	echo "ERROR: sha256 pipeline produced no checksum for the ogx-run-config material" >&2
	exit 1
fi
printf '%s\n' "$checksum"
