"""Minimal in-memory OGX client double for seed tests (no network)."""

import itertools

# Server defaults the attach flow applies when the request carries no
# chunking_strategy (or "auto"): mirrors OGX's file-processor window.
AUTO_CHUNK_WINDOW_TOKENS = 800
AUTO_CHUNK_OVERLAP_TOKENS = 400


def _server_chunks(content: bytes, chunking_strategy: dict | None) -> list[str]:
    """Model OGX's server-side chunking of an attached file.

    Words stand in for the chunker's tokens (the exact tokenizer does
    not matter to the tests — only window vs. content size does). No
    strategy (or ``auto``): sliding window with overlap, so oversized
    content is split. ``static``: window from the request, so the
    seeder's 4096-token window keeps every seed chunk whole.
    """
    if chunking_strategy and chunking_strategy.get("type") == "static":
        window = chunking_strategy["static"]["max_chunk_size_tokens"]
        overlap = chunking_strategy["static"]["chunk_overlap_tokens"]
    else:
        window, overlap = AUTO_CHUNK_WINDOW_TOKENS, AUTO_CHUNK_OVERLAP_TOKENS
    words = content.decode("utf-8").split()
    if len(words) <= window:
        return [content.decode("utf-8")]
    step = window - overlap
    return [" ".join(words[start : start + window]) for start in range(0, len(words), step)]


class FakeOgxClient:
    """Duck-typed bootstrap.ogx.OgxClient covering the seed flow."""

    def __init__(self, stores: list[dict] | None = None) -> None:
        self._next_id = itertools.count(1)
        self.stores: dict[str, dict] = {s["id"]: dict(s) for s in (stores or [])}
        # store_id -> list of {id, status, attributes, chunks} — mirrors
        # the real API's vector_store.file objects (id under "id", like
        # OpenAI) plus the chunk texts the server would have stored.
        self.store_files: dict[str, list[dict]] = {}
        self.uploads: list[tuple[str, bytes]] = []
        self.files: dict[str, bytes] = {}  # file_id -> uploaded content
        self.attaches: list[dict] = []  # every attach request body
        self.deletes: list[tuple[str, str]] = []  # (store_id, file_id)
        self.healthy_value = True
        self.attach_status = "completed"

    def healthy(self) -> bool:
        return self.healthy_value

    def list_vector_stores(self) -> list[dict]:
        return list(self.stores.values())

    def create_vector_store(
        self, name: str, provider_id: str, embedding_model: str, embedding_dimension: int
    ) -> dict:
        store = {
            "id": f"vs-{next(self._next_id)}",
            "name": name,
            "provider_id": provider_id,
            "embedding_model": embedding_model,
            "embedding_dimension": embedding_dimension,
        }
        self.stores[store["id"]] = store
        self.store_files[store["id"]] = []
        return store

    def list_store_files(self, vector_store_id: str) -> list[dict]:
        return list(self.store_files.get(vector_store_id, []))

    def upload_file(self, filename: str, content: bytes) -> str:
        self.uploads.append((filename, content))
        file_id = f"file-{next(self._next_id)}"
        self.files[file_id] = content
        return file_id

    def attach_file(
        self,
        vector_store_id: str,
        file_id: str,
        attributes: dict | None = None,
        chunking_strategy: dict | None = None,
    ) -> dict:
        self.attaches.append(
            {
                "vector_store_id": vector_store_id,
                "file_id": file_id,
                "attributes": dict(attributes or {}),
                "chunking_strategy": chunking_strategy,
            }
        )
        attached = {
            "id": file_id,
            "status": self.attach_status,
            "attributes": dict(attributes or {}),
            "chunks": _server_chunks(self.files.get(file_id, b""), chunking_strategy),
        }
        self.store_files.setdefault(vector_store_id, []).append(attached)
        return attached

    def delete_store_file(self, vector_store_id: str, file_id: str) -> dict:
        self.deletes.append((vector_store_id, file_id))
        remaining = [
            file_object
            for file_object in self.store_files.get(vector_store_id, [])
            if file_object["id"] != file_id
        ]
        self.store_files[vector_store_id] = remaining
        return {}

    def store_file_status(self, vector_store_id: str, file_id: str) -> str:
        for file_object in self.store_files.get(vector_store_id, []):
            if file_object["id"] == file_id:
                return file_object["status"]
        return "failed"
