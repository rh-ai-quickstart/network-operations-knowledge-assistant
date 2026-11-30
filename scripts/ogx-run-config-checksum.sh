#!/bin/sh
# OGX pod rollout checksum (APPENG-7108).
#
# The ogx-ai subchart has no checksum/revision rollout hook, so `make
# deploy` injects a hash of the run-config material as the
# noka.io/ogx-run-config-checksum pod annotation: OGX pods roll only when
# the config content actually changes.
#
# Hashed material, extracted from ONE full chart render (the same value
# flags as the deploy):
#   - the parent-chart ogx-run-config ConfigMap — the run config OGX
#     resolves at startup, including its ${env.*} fallbacks
#   - the ogx-ai-env Secret — env entries with secret data are consumed
#     via envFrom and do not otherwise change the pod template (plain
#     value: env entries do, and roll via helm's own template diff)
#
# Prints the sha256 on stdout, or nothing when ogx-ai is disabled
# (neither document rendered). A failed render is fatal: it must never
# be mistaken for "ogx-ai disabled" — e.g. an upgrade-only HELM_SET flag
# that `helm template` rejects.
#
# Usage: ogx-run-config-checksum.sh RELEASE CHART NAMESPACE [value flags...]
set -e

release=$1
chart=$2
namespace=$3
shift 3

if ! render=$(helm template "$release" "$chart" -n "$namespace" "$@"); then
	echo "ERROR: chart render failed while computing the ogx-run-config checksum" >&2
	echo "       (check HELM_SET — value flags must be valid for helm template too)" >&2
	exit 1
fi

# Print the rendered document whose "# Source:" marker ends with the path
# suffix given as $1: from the marker line to the next document
# separator (or EOF).
extract_doc() {
	printf '%s\n' "$render" | awk -v suffix="$1" '
		index($0, "# Source: ") == 1 && index($0, suffix) > 0 { in_doc = 1 }
		in_doc && /^---$/ { exit }
		in_doc { print }
	'
}

run_config=$(extract_doc '/templates/ogx-run-config.yaml')
env_secret=$(extract_doc '/charts/ogx-ai/templates/secret.yaml')

# ogx-ai disabled: the run-config template is guarded by ogx-ai.enabled,
# so the env Secret must be absent from the render too.
if [ -z "$run_config" ]; then
	if [ -n "$env_secret" ]; then
		echo "ERROR: ogx-ai-env Secret rendered without ogx-run-config" >&2
		exit 1
	fi
	exit 0
fi

printf '%s\n%s' "$run_config" "$env_secret" | sha256sum | cut -d' ' -f1
