#!/usr/bin/env bash
# Exit 0 when the app images (bff, ui, bootstrap, llama-server, guardrails,
# evals) need building and publishing; nonzero to skip them. The
# build-and-push workflow probes this on push events. Anything that is not a
# GitHub push event with a resolvable base commit builds: local runs, manual
# dispatches, and newly created branches.

set -euo pipefail

# Paths whose changes affect at least one app image, derived from each
# Containerfile's COPY set. Training-path code (packages/osft-trainer,
# packages/pipeline), chart templates, and docs do not affect the app images;
# the separate build-and-push-osft job owns the trainer.
IMAGE_PATH_PATTERN='^(packages/(api|ui|bootstrap|evals|common)/|serving/|corpus/|chart/files/(ui-nginx\.conf|guardrails/)|Makefile|pyproject\.toml|uv\.lock|package\.json|pnpm-workspace\.yaml|pnpm-lock\.yaml|\.dockerignore)'

if [ "${GITHUB_EVENT_NAME:-}" != "push" ]; then
  echo "Not a push event; building and publishing."
  exit 0
fi

BASE_SHA=$(jq -r '.before // empty' "${GITHUB_EVENT_PATH}")
# Git's all-zero SHA: the "before" value for a newly created branch.
NEW_BRANCH_SHA=0000000000000000000000000000000000000000

if [ -z "${BASE_SHA}" ] || [ "${BASE_SHA}" = "null" ] || [ "${BASE_SHA}" = "${NEW_BRANCH_SHA}" ]; then
  echo "No base commit in push event; building and publishing."
  exit 0
fi

if ! git cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null; then
  echo "Base commit ${BASE_SHA} not present; building and publishing."
  exit 0
fi

if git diff --name-only "${BASE_SHA}" HEAD | grep -Eq "${IMAGE_PATH_PATTERN}"; then
  echo "App-image path changed since ${BASE_SHA}; building and publishing."
  exit 0
fi

echo "No app-image path changed since ${BASE_SHA}; skipping build and push."
exit 1
