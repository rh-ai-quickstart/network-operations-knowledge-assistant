"""Minimal in-memory OGX client double for seed tests (no network)."""

import itertools


class FakeOgxClient:
    """Duck-typed bootstrap.ogx.OgxClient covering the seed flow."""

    def __init__(self, stores: list[dict] | None = None) -> None:
        self._next_id = itertools.count(1)
        self.stores: dict[str, dict] = {s["id"]: dict(s) for s in (stores or [])}
        # store_id -> list of {file_id, status, attributes} — mirrors the
        # real API's vector_store.file objects (no filename field).
        self.store_files: dict[str, list[dict]] = {}
        self.uploads: list[tuple[str, bytes]] = []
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
        return f"file-{next(self._next_id)}"

    def attach_file(
        self, vector_store_id: str, file_id: str, attributes: dict | None = None
    ) -> dict:
        attached = {
            "file_id": file_id,
            "status": self.attach_status,
            "attributes": dict(attributes or {}),
        }
        self.store_files.setdefault(vector_store_id, []).append(attached)
        return attached

    def delete_store_file(self, vector_store_id: str, file_id: str) -> dict:
        self.deletes.append((vector_store_id, file_id))
        remaining = [
            file_object
            for file_object in self.store_files.get(vector_store_id, [])
            if file_object["file_id"] != file_id
        ]
        self.store_files[vector_store_id] = remaining
        return {}

    def store_file_status(self, vector_store_id: str, file_id: str) -> str:
        for file_object in self.store_files.get(vector_store_id, []):
            if file_object["file_id"] == file_id:
                return file_object["status"]
        return "failed"
