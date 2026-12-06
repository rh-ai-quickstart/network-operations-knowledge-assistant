"""Minimal OGX HTTP client for corpus seeding (stdlib only).

Covers the vector-store file ingestion flow: create/list stores, upload
files (multipart, purpose=assistants), attach them to a store — OGX chunks
and embeds on attach — and poll the attach status. The BFF never uses this
module; it is the deploy-time seeding path.
"""

import json
import mimetypes
import urllib.error
import urllib.request
import uuid

VECTOR_STORES_PATH = "/v1/vector_stores"
FILES_PATH = "/v1/files"
LIST_PAGE_SIZE = 100


class OgxError(Exception):
    """OGX request failed (non-2xx or transport error)."""


class OgxClient:
    """Synchronous OGX client. Duck-typed for tests (see tests/fake_ogx.py)."""

    def __init__(self, base_url: str, timeout_seconds: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    def _request(
        self,
        method: str,
        path: str,
        json_body: dict | None = None,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict:
        request = urllib.request.Request(
            self._base_url + path, data=data, method=method, headers=headers or {}
        )
        if json_body is not None:
            request.add_header("Content-Type", "application/json")
            data = json.dumps(json_body).encode()
            request.data = data
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            raise OgxError(f"OGX responded HTTP {error.code} for {method} {path}") from error
        except urllib.error.URLError as error:
            raise OgxError(f"OGX unreachable for {method} {path}: {error.reason}") from error
        if not body:
            return {}
        return json.loads(body)

    def healthy(self) -> bool:
        try:
            self._request("GET", "/v1/health")
            return True
        except OgxError:
            return False

    def _paginate(self, path: str) -> list[dict]:
        items: list[dict] = []
        params = f"?limit={LIST_PAGE_SIZE}"
        while True:
            page = self._request("GET", path + params)
            items.extend(page.get("data", []))
            if not page.get("has_more") or not page.get("next_page"):
                return items
            params = f"?limit={LIST_PAGE_SIZE}&after={page['next_page']}"

    def list_vector_stores(self) -> list[dict]:
        return self._paginate(VECTOR_STORES_PATH)

    def create_vector_store(
        self,
        name: str,
        provider_id: str,
        embedding_model: str,
        embedding_dimension: int,
    ) -> dict:
        return self._request(
            "POST",
            VECTOR_STORES_PATH,
            json_body={
                "name": name,
                "provider_id": provider_id,
                "embedding_model": embedding_model,
                "embedding_dimension": embedding_dimension,
            },
        )

    def list_store_files(self, vector_store_id: str) -> list[dict]:
        return self._paginate(f"{VECTOR_STORES_PATH}/{vector_store_id}/files")

    def upload_file(self, filename: str, content: bytes) -> str:
        """Upload a file (purpose=assistants); returns the OGX file id."""
        boundary = f"----noka-{uuid.uuid4().hex}"
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        parts = [
            _form_field(boundary, "purpose", "assistants"),
            _form_file(boundary, "file", filename, content_type, content),
            f"--{boundary}--\r\n".encode(),
        ]
        file_id = self._request(
            "POST",
            FILES_PATH,
            data=b"".join(parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )["id"]
        return file_id

    def attach_file(
        self,
        vector_store_id: str,
        file_id: str,
        attributes: dict | None = None,
        chunking_strategy: dict | None = None,
    ) -> dict:
        """Attach an uploaded file to a store; OGX chunks and embeds.

        ``attributes`` are stored on the file entry (and merged into chunk
        metadata). The seeder stamps the source filename there — the file
        listing has no filename field of its own, so this is the only way
        to recognize an already-ingested file on a later run.

        ``chunking_strategy`` overrides the server default (``auto``:
        800-token windows with 400-token overlap) for this one attach.
        The seeder passes a single-chunk ``static`` strategy so its
        pre-chunked uploads are stored verbatim, not re-chunked.
        """
        json_body: dict = {"file_id": file_id}
        if attributes:
            json_body["attributes"] = attributes
        if chunking_strategy:
            json_body["chunking_strategy"] = chunking_strategy
        return self._request(
            "POST",
            f"{VECTOR_STORES_PATH}/{vector_store_id}/files",
            json_body=json_body,
        )

    def delete_store_file(self, vector_store_id: str, file_id: str) -> dict:
        """Delete a file (and its embeddings) from a store."""
        return self._request("DELETE", f"{VECTOR_STORES_PATH}/{vector_store_id}/files/{file_id}")

    def store_file_status(self, vector_store_id: str, file_id: str) -> str:
        """Attachment status: completed, in_progress, or failed."""
        file_object = self._request(
            "GET", f"{VECTOR_STORES_PATH}/{vector_store_id}/files/{file_id}"
        )
        return file_object.get("status", "in_progress")


def _form_field(boundary: str, name: str, value: str) -> bytes:
    return (
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
    ).encode()


def _form_file(boundary: str, name: str, filename: str, content_type: str, content: bytes) -> bytes:
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    return header + content + b"\r\n"
