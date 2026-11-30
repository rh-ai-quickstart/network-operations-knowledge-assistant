"""Minimal in-memory S3 client double for unit tests."""

from pathlib import Path


class ClientError(Exception):
    pass


class Exceptions:
    ClientError = ClientError


class FakeS3Client:
    """Duck-typed boto3 S3 client covering head/upload/download used here."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.exceptions = Exceptions()
        self.upload_calls: list[tuple[str, str]] = []
        self.put_calls: list[tuple[str, str]] = []
        self.download_calls: list[tuple[str, str]] = []
        self.buckets: set[str] = set()
        self.create_bucket_calls: list[str] = []

    def head_bucket(self, Bucket: str) -> None:  # noqa: N803
        if Bucket not in self.buckets:
            raise ClientError({"Code": "404"}, "HeadBucket")

    def create_bucket(self, Bucket: str) -> None:  # noqa: N803
        self.create_bucket_calls.append(Bucket)
        self.buckets.add(Bucket)

    def list_objects_v2(self, Bucket: str, Prefix: str = "") -> dict:  # noqa: N803
        keys = sorted(key for b, key in self.objects if b == Bucket and key.startswith(Prefix))
        return {"Contents": [{"Key": key} for key in keys]}

    def get_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        content = self.objects.get((Bucket, Key))
        if content is None:
            raise ClientError({"Code": "404"}, "GetObject")
        return {"Body": _BytesBody(content)}

    def _put(self, bucket: str, key: str, content: bytes) -> None:
        self.objects[(bucket, key)] = content

    def head_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        content = self.objects.get((Bucket, Key))
        if content is None:
            raise ClientError({"Code": "404"}, "HeadObject")
        return {"ContentLength": len(content), "ETag": f'"{_md5(content)}"'}

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:  # noqa: N803
        self.upload_calls.append((Bucket, Key))
        self._put(Bucket, Key, Path(Filename).read_bytes())

    def put_object(self, Bucket: str, Key: str, Body: bytes = b"") -> None:  # noqa: N803
        self.put_calls.append((Bucket, Key))
        self._put(Bucket, Key, Body)

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:  # noqa: N803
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


class _BytesBody:
    def __init__(self, content: bytes) -> None:
        self._content = content

    def read(self) -> bytes:
        return self._content
