#!/usr/bin/env bash
# Provision the namespace + namespace-admin ServiceAccount used by the
# nightly CI workflows. Run by hand against the target cluster (requires
# cluster-admin); never from CI. The printed token goes into the GitHub
# repository secrets PROD_SERVER and PROD_TOKEN.
set -euo pipefail

NAMESPACE="${NAMESPACE:-network-operations-knowledge-assistant-ci-project-1}"
SA_NAME="${SA_NAME:-network-operations-knowledge-assistant-ci-1}"
TOKEN_DURATION="${TOKEN_DURATION:-8760h}"

# Everything below is `oc apply`, so the script is safely re-runnable:
# `oc create` would fail on the second run once the objects exist.
cat <<EOF | oc apply -f -
apiVersion: v1
kind: Namespace
metadata:
  name: ${NAMESPACE}
---
apiVersion: v1
kind: ServiceAccount
metadata:
  name: ${SA_NAME}
  namespace: ${NAMESPACE}
EOF

# add-role-to-user is itself idempotent (merges into the existing
# RoleBinding), and has no `oc apply` equivalent.
oc adm policy add-role-to-user admin \
    "system:serviceaccount:${NAMESPACE}:${SA_NAME}" \
    -n "$NAMESPACE"

# Platform-MLflow RBAC for the in-cluster eval Job (the chart renders
# with mlflow.rbac.create=false): the namespace-admin CI token cannot
# bind the platform ClusterRoles (RBAC escalation check), so they are
# provisioned here by hand.
cat <<EOF | oc apply -f -
apiVersion: v1
kind: ServiceAccount
metadata:
  name: mlflow-client
  namespace: ${NAMESPACE}
EOF

# -edit carries only create/update/delete verbs; experiment reads (GET)
# need -view or the eval Job's first MLflow call fails 403.
cat <<EOF | oc apply -f -
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: mlflow-client-edit
  namespace: ${NAMESPACE}
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: mlflow-operator-mlflow-edit
subjects:
  - kind: ServiceAccount
    name: mlflow-client
    namespace: ${NAMESPACE}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: mlflow-client-view
  namespace: ${NAMESPACE}
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: mlflow-operator-mlflow-view
subjects:
  - kind: ServiceAccount
    name: mlflow-client
    namespace: ${NAMESPACE}
EOF

# Without registry-read the platform MLflow permission-filters its
# search endpoints and silently returns empty lists.
cat <<EOF | oc apply -f -
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: mlflow-client-registry-read
  namespace: ${NAMESPACE}
rules:
  - apiGroups:
      - mlflow.kubeflow.org
    resources:
      - registeredmodels
    verbs:
      - get
      - list
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: mlflow-client-registry-read
  namespace: ${NAMESPACE}
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: mlflow-client-registry-read
subjects:
  - kind: ServiceAccount
    name: mlflow-client
    namespace: ${NAMESPACE}
EOF

echo
echo "PROD_SERVER: $(oc whoami --show-server)"
echo "PROD_TOKEN:"
oc create token "$SA_NAME" -n "$NAMESPACE" --duration="$TOKEN_DURATION"

echo
echo "Set the two values above as repository secrets PROD_SERVER and PROD_TOKEN"
echo "(Settings -> Secrets and variables -> Actions) before enabling the nightly workflows."
