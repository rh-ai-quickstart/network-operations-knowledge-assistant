"""Minimal in-memory S3 client double for unit tests."""

from io import BytesIO
from pathlib import Path


class ClientError(Exception):
    """Matches botocore's ClientError shape: the first argument lands on
    ``.response`` so code can branch on response["Error"]["Code"]."""

    def __init__(self, error_response: dict, operation_name: str) -> None:
        super().__init__(error_response, operation_name)
        self.response = error_response


class Exceptions:
    ClientError = ClientError


class FakeS3Client:
    """Duck-typed boto3 S3 client covering head/upload/download used here."""

    def __init__(self, page_size: int | None = None, truncate_without_token: bool = False) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.exceptions = Exceptions()
        self.upload_calls: list[tuple[str, str]] = []
        self.put_calls: list[tuple[str, str]] = []
        self.download_calls: list[tuple[str, str]] = []
        self.buckets: set[str] = set()
        self.create_bucket_calls: list[str] = []
        # When set, list_objects_v2 paginates via
        # IsTruncated/NextContinuationToken, mirroring real S3's 1000-key
        # pages.
        self.page_size = page_size
        # First page claims IsTruncated with no NextContinuationToken —
        # the malformed response _list_keys must refuse.
        self.truncate_without_token = truncate_without_token

    def head_bucket(self, Bucket: str) -> None:  # noqa: N803
        if Bucket not in self.buckets:
            raise ClientError({"Code": "404"}, "HeadBucket")

    def create_bucket(self, Bucket: str) -> None:  # noqa: N803
        self.create_bucket_calls.append(Bucket)
        self.buckets.add(Bucket)

    def list_objects_v2(  # noqa: N803
        self, Bucket: str, Prefix: str = "", ContinuationToken: str | None = None
    ) -> dict:
        keys = sorted(key for b, key in self.objects if b == Bucket and key.startswith(Prefix))
        start = 0 if ContinuationToken is None else int(ContinuationToken)
        page = keys if self.page_size is None else keys[start : start + self.page_size]
        contents = [{"Key": key} for key in page]
        if self.truncate_without_token and ContinuationToken is None:
            return {"Contents": contents, "IsTruncated": True}
        if self.page_size is None:
            return {"Contents": contents}
        response: dict = {"Contents": contents}
        if start + self.page_size < len(keys):
            response["IsTruncated"] = True
            response["NextContinuationToken"] = str(start + self.page_size)
        return response

    def get_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        content = self.objects.get((Bucket, Key))
        if content is None:
            # Real S3 answers a GetObject miss with NoSuchKey; callers
            # branch on that code.
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": BytesIO(content)}

    def _put(self, bucket: str, key: str, content: bytes) -> None:
        self.objects[(bucket, key)] = content

    def head_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        content = self.objects.get((Bucket, Key))
        if content is None:
            # Real S3 answers a HeadObject miss with 404; callers branch
            # on response["Error"]["Code"].
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": len(content), "ETag": f'"{_md5(content)}"'}

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:  # noqa: N803
        self.upload_calls.append((Bucket, Key))
        self._put(Bucket, Key, Path(Filename).read_bytes())

    def put_object(  # noqa: N803
        self, Bucket: str, Key: str, Body: bytes = b"", IfNoneMatch: str | None = None
    ) -> None:
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        self.put_calls.append((Bucket, Key))
        self._put(Bucket, Key, Body)

    def delete_object(self, Bucket: str, Key: str) -> None:  # noqa: N803
        # Real S3 deletes of missing keys succeed as no-ops.
        self.objects.pop((Bucket, Key), None)

    def upload_fileobj(self, Fileobj, Bucket: str, Key: str, Config=None) -> None:  # noqa: N803
        self.upload_calls.append((Bucket, Key))
        self._put(Bucket, Key, Fileobj.read())

    def download_file(self, Bucket: str, Key: str, Filename: str, Config=None) -> None:  # noqa: N803
        self.download_calls.append((Bucket, Key))
        content = self.objects.get((Bucket, Key))
        if content is None:
            raise ClientError({"Code": "404"}, "DownloadFile")
        destination = Path(Filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)


def _md5(content: bytes) -> str:
    import hashlib

    return hashlib.md5(content).hexdigest()  # noqa: S324
