from io import BytesIO
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError
from common.s4 import (
    PIPELINE_RECEIPT_PREFIX_ENV,
    S3_RETRY_MODE,
    S3_TOTAL_MAX_ATTEMPTS,
    S4Settings,
    mirror_pipeline_receipt,
    s4_client,
)

RUN_ID = "1a3f212c-5d44-48e6-afdd-b5ef1bd17158"
SETTINGS = S4Settings("http://s4.test", "key", "secret", "bucket", False)
PAYLOAD = b'{"passed": true}\n'


def test_s4_client_retries_transient_gateway_errors():
    client = s4_client(SETTINGS)
    assert client.meta.config.retries == {
        "mode": S3_RETRY_MODE,
        "total_max_attempts": S3_TOTAL_MAX_ATTEMPTS,
    }


def test_mirror_pipeline_receipt_is_opt_in(monkeypatch):
    monkeypatch.delenv(PIPELINE_RECEIPT_PREFIX_ENV, raising=False)
    client = Mock()
    mirror_pipeline_receipt(RUN_ID, "gate.json", PAYLOAD, client=client, settings=SETTINGS)
    client.put_object.assert_not_called()


def test_mirror_pipeline_receipt_accepts_only_identical_retries(monkeypatch):
    monkeypatch.setenv(PIPELINE_RECEIPT_PREFIX_ENV, "pipeline-receipts")
    client = Mock()
    client.exceptions.ClientError = ClientError
    key = f"pipeline-receipts/{RUN_ID}/gate.json"
    mirror_pipeline_receipt(RUN_ID, "gate.json", PAYLOAD, client=client, settings=SETTINGS)
    client.put_object.assert_called_once_with(
        Bucket=SETTINGS.bucket, Key=key, Body=PAYLOAD, IfNoneMatch="*"
    )

    client.put_object.side_effect = ClientError(
        {"Error": {"Code": "PreconditionFailed"}}, "PutObject"
    )
    client.get_object.return_value = {"Body": BytesIO(PAYLOAD)}
    mirror_pipeline_receipt(RUN_ID, "gate.json", PAYLOAD, client=client, settings=SETTINGS)

    client.get_object.return_value = {"Body": BytesIO(PAYLOAD)}
    with pytest.raises(ValueError, match="existing pipeline receipt differs"):
        mirror_pipeline_receipt(RUN_ID, "gate.json", b"{}", client=client, settings=SETTINGS)
