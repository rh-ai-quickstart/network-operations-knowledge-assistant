"""S4 client unit tests (FakeS3Client, no network)."""

import pytest
from bootstrap.s4 import remote_etag

from tests.fake_s3 import ClientError, FakeS3Client

BUCKET = "test-bucket"


class HeadErrorClient(FakeS3Client):
    """FakeS3Client whose head_object always fails with a scripted code."""

    def __init__(self, error_code: str) -> None:
        super().__init__()
        self.error_code = error_code

    def head_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        raise ClientError({"Error": {"Code": self.error_code}}, "HeadObject")


@pytest.mark.parametrize("missing_code", ["404", "NoSuchKey", "NotFound"])
def test_remote_etag_maps_not_found_codes_to_none(missing_code):
    """Only not-found codes mean the object is gone."""
    assert remote_etag(HeadErrorClient(missing_code), BUCKET, "models/x.gguf") is None


@pytest.mark.parametrize("failure_code", ["AccessDenied", "InternalError", "500"])
def test_remote_etag_surfaces_other_client_errors(failure_code):
    """A permission or service failure on head_object must propagate, not
    read as a missing object — otherwise it triggers redundant re-staging
    and duplicate registry versions while the release stays green."""
    with pytest.raises(ClientError):
        remote_etag(HeadErrorClient(failure_code), BUCKET, "models/x.gguf")


def test_remote_etag_returns_etag_when_object_exists():
    client = FakeS3Client()
    client._put(BUCKET, "models/x.gguf", b"gguf-bytes")

    assert remote_etag(client, BUCKET, "models/x.gguf") is not None
