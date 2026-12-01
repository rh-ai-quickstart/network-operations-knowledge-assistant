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
# (neither document renders; one without the other is an error). A
# failed render is fatal: it must never be mistaken for "ogx-ai
# disabled" — e.g. an upgrade-only HELM_SET flag that `helm template`
# rejects.
#
# Usage: ogx-run-config-checksum.sh RELEASE CHART NAMESPACE [value flags...]
set -e

release=$1
chart=$2
namespace=$3
shift 3

if ! render=$(helm template "$release" "$chart" -n "$namespace" "$@"); then
	echo "ERROR: chart render failed while computing the ogx-run-config checksum" >&2
	echo "       (if HELM_SET is set, its flags must be valid for helm template too; otherwise this is a chart error)" >&2
	exit 1
fi

# Print the rendered document whose "# Source:" marker contains the path
# suffix given as $1: from the marker line to the next document
# separator (or EOF). First matching document wins — the ogx-ai
# secret.yaml renders a second document (gcpServiceAccountFile) that is
# not part of the hashed material.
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
# so neither document renders. One without the other is an error, not a
# skip: a subchart bump that renames secret.yaml (or gains a dependency
# alias) must not silently shrink the hashed material — secret-only
# changes would then stop rolling OGX pods.
if [ -z "$run_config" ] && [ -z "$env_secret" ]; then
	exit 0
fi
if [ -z "$run_config" ] || [ -z "$env_secret" ]; then
	echo "ERROR: expected ogx-run-config and the ogx-ai-env Secret together, got only one" >&2
	exit 1
fi

# POSIX sh has no pipefail and set -e does not trap non-last pipeline
# stages, so a failed sha256sum would surface as an empty checksum
# (with cut's exit status). A non-empty input can never legitimately
# hash to nothing — treat empty as fatal, not as "ogx-ai disabled".
checksum=$(printf '%s\n%s' "$run_config" "$env_secret" | sha256sum | cut -d' ' -f1)
if [ -z "$checksum" ]; then
	echo "ERROR: sha256 pipeline produced no checksum for the ogx-run-config material" >&2
	exit 1
fi
printf '%s\n' "$checksum"
