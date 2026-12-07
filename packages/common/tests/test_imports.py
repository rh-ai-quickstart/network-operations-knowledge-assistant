"""Import smoke test: the shared clients' public surface.

The real client behavior is covered by the bootstrap/evals/osft-trainer
suites that exercise these modules (their S4/MLflow/K8s fakes live
there); this only pins the package layout — a broken move or packaging
regression fails here instead of in four different CI jobs.
"""

import common.k8s
import common.mlflow
import common.s4
from common.k8s import K8sClient, K8sError
from common.mlflow import MlflowEvalsClient, MlflowRegistryError, MlflowResultsError
from common.s4 import S4Settings, ensure_bucket, parse_s3_uri, remote_etag, s4_client


def test_modules_expose_the_shared_client_surface():
    assert common.s4.DEFAULT_BUCKET
    assert common.s4.DEFAULT_S4_ENDPOINT
    assert common.mlflow.MLFLOW_STATIC_PREFIX == "/mlflow"
    assert "TrainJob" in common.k8s.KIND_API
    assert callable(ensure_bucket)
    assert callable(parse_s3_uri)
    assert callable(remote_etag)
    assert callable(s4_client)
    assert callable(S4Settings.from_env)
    assert callable(MlflowEvalsClient.from_env)
    assert issubclass(K8sError, Exception)
    assert issubclass(MlflowRegistryError, Exception)
    assert issubclass(MlflowResultsError, Exception)
    assert K8sClient is not None
