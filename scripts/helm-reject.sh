#!/bin/sh
# Negative render-guard assertion (make helm-template): the helm command
# must fail AND fail for the guard's own reason — its stderr must contain
# the expected message fragment. A bare exit-status check passes
# vacuously when an unrelated regression breaks rendering under the same
# --set combination, letting the guard rot while the target stays green.
#
# Usage: helm-reject.sh "<expected stderr fragment>" <helm args...>
set -eu

expected=$1
shift

if output=$(helm "$@" 2>&1); then
	echo "helm-template FAILED: render succeeded but a guard must reject it" >&2
	exit 1
fi

if ! printf '%s' "$output" | grep -q "$expected"; then
	echo "helm-template FAILED: render failed for an unexpected reason (wanted: $expected):" >&2
	printf '%s\n' "$output" >&2
	exit 1
fi
