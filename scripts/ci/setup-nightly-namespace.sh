#!/usr/bin/env bash
# Provision the namespace + namespace-admin ServiceAccount used by the
# nightly CI workflows. Run by hand against the target cluster (requires
# cluster-admin); never from CI. The printed token goes into the GitHub
# repository secrets PROD_SERVER and PROD_TOKEN.
set -euo pipefail

NAMESPACE="${NAMESPACE:-network-operations-knowledge-assistant-ci-project-1}"
SA_NAME="${SA_NAME:-network-operations-knowledge-assistant-ci-1}"
TOKEN_DURATION="${TOKEN_DURATION:-8760h}"

oc create namespace "$NAMESPACE"
oc create sa "$SA_NAME" -n "$NAMESPACE"
oc adm policy add-role-to-user admin \
    "system:serviceaccount:${NAMESPACE}:${SA_NAME}" \
    -n "$NAMESPACE"

# Platform-MLflow RBAC for the in-cluster eval Job (the chart renders
# with mlflow.rbac.create=false): the namespace-admin CI token cannot
# bind the platform ClusterRoles (RBAC escalation check), so they are
# provisioned here by hand.
oc create sa mlflow-client -n "$NAMESPACE"
oc create rolebinding mlflow-client-edit -n "$NAMESPACE" \
    --clusterrole=mlflow-operator-mlflow-edit \
    --serviceaccount="$NAMESPACE:mlflow-client"
# -edit carries only create/update/delete verbs; experiment reads (GET)
# need -view or the eval Job's first MLflow call fails 403.
oc create rolebinding mlflow-client-view -n "$NAMESPACE" \
    --clusterrole=mlflow-operator-mlflow-view \
    --serviceaccount="$NAMESPACE:mlflow-client"
# Without registry-read the platform MLflow permission-filters its
# search endpoints and silently returns empty lists.
oc create role mlflow-client-registry-read -n "$NAMESPACE" \
    --verb=get,list \
    --resource=registeredmodels.mlflow.kubeflow.org
oc create rolebinding mlflow-client-registry-read -n "$NAMESPACE" \
    --role=mlflow-client-registry-read \
    --serviceaccount="$NAMESPACE:mlflow-client"

echo
echo "PROD_SERVER: $(oc whoami --show-server)"
echo "PROD_TOKEN:"
oc create token "$SA_NAME" -n "$NAMESPACE" --duration="$TOKEN_DURATION"

echo
echo "Set the two values above as repository secrets PROD_SERVER and PROD_TOKEN"
echo "(Settings -> Secrets and variables -> Actions) before enabling the nightly workflows."
