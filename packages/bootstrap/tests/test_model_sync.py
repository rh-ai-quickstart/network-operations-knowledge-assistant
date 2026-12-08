"""Model-sync unit tests (FakeS3Client + fake downloader, no network)."""

import logging
from pathlib import Path

import pytest
from bootstrap import model_sync
from bootstrap.model_sync import (
    ModelSyncError,
    download_snapshot,
    sync_model,
    sync_single_file_model,
)
from common.mlflow import MlflowRegistryError
from common.s4 import S4Settings

from tests.fake_s3 import FakeS3Client

BUCKET = "test-bucket"
MODEL_ID = "openai/gpt-oss-20b"
GGUF_URL = "https://example.com/mirror/gemma-2-2b-it-q4_k_m.gguf"


def make_settings() -> S4Settings:
    return S4Settings(
        endpoint="http://s4-test",
        access_key="key",
        secret_key="secret",
        bucket=BUCKET,
        secure=False,
    )


def make_cache(tmp_path: Path, revision: str = "abc123") -> Path:
    """Build an HF-style cache: blob + snapshot symlink + refs/main."""
    repo = tmp_path / "models--openai--gpt-oss-20b"
    blob = repo / "blobs" / "blob-1"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"model-weights")
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").symlink_to("../../blobs/blob-1")
    (snapshot / "config.json").write_text('{"model_type": "gpt_oss"}')
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(revision)
    return snapshot


def make_downloader(tmp_path: Path, calls: list[str]):
    """Fake downloader: builds the HF cache and returns the snapshot dir."""

    def download(model_id: str, scratch_dir: Path) -> Path:
        calls.append(model_id)
        return make_cache(scratch_dir)

    return download


def make_url_downloader(calls: list[tuple[str, str]]):
    """Fake single-file downloader: writes the GGUF bytes to destination."""

    def download(url: str, destination: Path, token: str = "") -> None:
        calls.append((url, str(destination), token))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"gguf-bytes")

    return download


def set_mlflow_env(monkeypatch, name: str = "gemma-2-2b-gguf") -> None:
    """Env the chart sets on the model-sync Job: registry name + connection."""
    monkeypatch.setenv("MLFLOW_MODEL_NAME", name)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.test")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "test-ns")


def test_sync_downloads_uploads_and_registers(tmp_path, monkeypatch):
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    downloads: list[str] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    results = sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, downloads),
    )

    assert downloads == [MODEL_ID]
    uploaded_keys = {key for _bucket, key in client.upload_calls}
    assert uploaded_keys == {
        "models/openai/gpt-oss-20b/model.safetensors",
        "models/openai/gpt-oss-20b/config.json",
    }
    assert client.objects[(BUCKET, "models/openai/gpt-oss-20b/_complete")] == b""
    assert registrations == [("gpt-oss-20b", f"s3://{BUCKET}/models/openai/gpt-oss-20b")]
    expected_snapshot = str(tmp_path / "models--openai--gpt-oss-20b" / "snapshots" / "abc123")
    assert results == {f"s3://{BUCKET}/models/openai/gpt-oss-20b": expected_snapshot}


def test_sync_skips_download_when_s4_complete(tmp_path, monkeypatch):
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/openai/gpt-oss-20b/config.json", b"stale copy")
    client._put(BUCKET, "models/openai/gpt-oss-20b/_complete", b"")
    downloads: list[str] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    results = sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, downloads),
    )

    assert downloads == []
    assert client.upload_calls == []
    assert client.objects[(BUCKET, "models/openai/gpt-oss-20b/config.json")] == b"stale copy"
    assert registrations == []
    assert results == {f"s3://{BUCKET}/models/openai/gpt-oss-20b": "(already staged)"}


def test_sync_skip_survives_a_multi_page_staged_listing(tmp_path, monkeypatch):
    """A single list_objects_v2 call caps at 1000 keys — a snapshot that
    large would look unstaged and be re-uploaded on every deploy."""
    client = FakeS3Client(page_size=1)
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/openai/gpt-oss-20b/config.json", b"stale copy")
    client._put(BUCKET, "models/openai/gpt-oss-20b/_complete", b"")
    downloads: list[str] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    results = sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, downloads),
    )

    assert downloads == []
    assert client.upload_calls == []
    assert client.objects[(BUCKET, "models/openai/gpt-oss-20b/config.json")] == b"stale copy"
    assert results == {f"s3://{BUCKET}/models/openai/gpt-oss-20b": "(already staged)"}


def test_sync_registers_when_s4_marker_present_but_unregistered(tmp_path, monkeypatch):
    """The completion marker gates only the download/upload: a first run
    whose registration failed (or a fresh MLflow DB against a surviving
    S4 bucket) still registers — the Job retry must not exit 0 with the
    model never registered."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/openai/gpt-oss-20b/_complete", b"")
    set_mlflow_env(monkeypatch, name="gpt-oss-20b")
    downloads: list[str] = []
    registrations: list[tuple[str, str]] = []
    find_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    results = sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, downloads),
        version_finder=lambda name, source: find_calls.append((name, source)) or None,
    )

    assert downloads == []
    assert client.upload_calls == []
    assert find_calls == [("gpt-oss-20b", f"s3://{BUCKET}/models/openai/gpt-oss-20b")]
    assert registrations == [("gpt-oss-20b", f"s3://{BUCKET}/models/openai/gpt-oss-20b")]
    assert results == {f"s3://{BUCKET}/models/openai/gpt-oss-20b": "(already staged)"}


def test_sync_skips_registration_when_marker_present_and_registered(tmp_path, monkeypatch):
    """Marker present AND a registry version at this source: no duplicate
    version is created on redeploys."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/openai/gpt-oss-20b/_complete", b"")
    set_mlflow_env(monkeypatch, name="gpt-oss-20b")
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    results = sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, []),
        version_finder=lambda name, source: {"version": "2", "source": source},
    )

    assert registrations == []
    assert results == {f"s3://{BUCKET}/models/openai/gpt-oss-20b": "(already staged)"}


def test_sync_registers_when_registered_at_different_source(tmp_path, monkeypatch):
    """Marker present but the only registry version of this name sits at a
    DIFFERENT source (e.g. MODEL_ID swapped under a constant
    MLFLOW_MODEL_NAME): the consult matches name AND source, so the new
    S4 copy is registered instead of left unregistered."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/openai/gpt-oss-20b/_complete", b"")
    set_mlflow_env(monkeypatch, name="gpt-oss-20b")
    old_source = "s3://old-bucket/models/old-model"
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    def finder(name: str, source: str) -> dict | None:
        # The workspace holds version 1 of this name at the old source only.
        if source == old_source:
            return {"version": "1", "source": old_source}
        return None

    results = sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, []),
        version_finder=finder,
    )

    assert registrations == [("gpt-oss-20b", f"s3://{BUCKET}/models/openai/gpt-oss-20b")]
    assert results == {f"s3://{BUCKET}/models/openai/gpt-oss-20b": "(already staged)"}


def test_sync_marker_present_logs_mlflow_skip_when_unconfigured(tmp_path, monkeypatch, caplog):
    """Marker present + MLflow env unset: the skip is logged here too,
    mirroring the fresh path's "registration skipped" line instead of
    returning "(already staged)" in silence."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/openai/gpt-oss-20b/_complete", b"")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    with caplog.at_level(logging.INFO, logger="bootstrap.model_sync"):
        results = sync_model(
            settings=make_settings(),
            client=client,
            scratch_dir=tmp_path,
            downloader=make_downloader(tmp_path, []),
        )

    assert registrations == []
    assert results == {f"s3://{BUCKET}/models/openai/gpt-oss-20b": "(already staged)"}
    assert any("registration skipped" in record.message for record in caplog.records)


def test_sync_snapshot_registration_name_honors_mlflow_model_name(tmp_path, monkeypatch):
    """The snapshot path registers under MLFLOW_MODEL_NAME when set, not
    the model id's short name."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch, name="noka-llm")
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, []),
    )

    assert registrations == [("noka-llm", f"s3://{BUCKET}/models/openai/gpt-oss-20b")]


def test_registration_failure_stays_failed_across_job_retries(tmp_path, monkeypatch):
    """A failed registration is not swallowed by the S4 marker on either
    branch: every Job retry (backoffLimit: 3) fails again until MLflow
    recovers, instead of the release going green with the model never
    registered."""

    def failing_register(name: str, source: str) -> None:
        raise MlflowRegistryError("MLflow unreachable")

    monkeypatch.setattr(model_sync, "_register_mlflow", failing_register)

    snapshot_client = FakeS3Client()
    snapshot_client.buckets.add(BUCKET)
    snapshot_client._put(BUCKET, "models/openai/gpt-oss-20b/_complete", b"")
    set_mlflow_env(monkeypatch, name="gpt-oss-20b")
    for _ in range(2):  # first attempt + one Job retry
        with pytest.raises(MlflowRegistryError):
            sync_model(
                settings=make_settings(),
                client=snapshot_client,
                scratch_dir=tmp_path,
                downloader=make_downloader(tmp_path, []),
                version_finder=lambda name, source: None,
            )

    single_file_client = FakeS3Client()
    single_file_client.buckets.add(BUCKET)
    single_file_client._put(BUCKET, "models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf", b"staged")
    single_file_client._put(BUCKET, "models/gemma-2-2b-gguf/_complete", b"")
    for _ in range(2):
        with pytest.raises(MlflowRegistryError):
            sync_single_file_model(
                settings=make_settings(),
                client=single_file_client,
                model_url=GGUF_URL,
                scratch_dir=tmp_path,
                version_resolver=lambda name: None,
                url_downloader=make_url_downloader([]),
            )


def test_sync_reuploads_after_partial_upload(tmp_path, monkeypatch):
    """A partial copy (files but no completion marker) is re-uploaded."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/openai/gpt-oss-20b/config.json", b"partial")
    monkeypatch.setattr(model_sync, "_register_mlflow", lambda name, source: None)
    downloads: list[str] = []

    sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, downloads),
    )

    uploaded_keys = {key for _bucket, key in client.upload_calls}
    assert uploaded_keys == {
        "models/openai/gpt-oss-20b/model.safetensors",
        "models/openai/gpt-oss-20b/config.json",
    }
    assert client.objects[(BUCKET, "models/openai/gpt-oss-20b/config.json")] == (
        b'{"model_type": "gpt_oss"}'
    )


def test_download_snapshot_excludes_duplicate_weights(monkeypatch, tmp_path):
    """The original/ and metal/ weight duplicates are excluded."""
    recorded = {}

    def fake_snapshot_download(**kwargs):
        recorded.update(kwargs)
        return kwargs["cache_dir"]

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    download_snapshot(MODEL_ID, tmp_path)

    assert recorded["repo_id"] == MODEL_ID
    assert recorded["cache_dir"] == str(tmp_path)
    assert recorded["ignore_patterns"] == ("original/*", "metal/*")


def test_download_snapshot_returns_the_snapshot_dir(monkeypatch, tmp_path):
    """The HF snapshot_download return value (pinned snapshot path) is used."""

    def fake_snapshot_download(**kwargs):
        recorded.update(kwargs)
        return f"{kwargs['cache_dir']}/models--openai--gpt-oss-20b/snapshots/abc123"

    recorded = {}
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    snapshot_dir = download_snapshot(MODEL_ID, tmp_path)

    assert str(snapshot_dir) == f"{tmp_path}/models--openai--gpt-oss-20b/snapshots/abc123"
    assert recorded["repo_id"] == MODEL_ID
    assert recorded["cache_dir"] == str(tmp_path)


def test_sync_raises_when_downloader_returns_missing_snapshot(tmp_path, monkeypatch):
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    monkeypatch.setattr(model_sync, "_register_mlflow", lambda name, source: None)

    def missing_downloader(model_id: str, scratch_dir: Path) -> Path:
        return scratch_dir / "missing"

    try:
        sync_model(
            settings=make_settings(),
            client=client,
            scratch_dir=tmp_path,
            downloader=missing_downloader,
        )
    except ModelSyncError as error:
        assert "no snapshot directory" in str(error)
    else:
        raise AssertionError("expected ModelSyncError")


def test_single_file_stages_uploads_and_registers(tmp_path, monkeypatch):
    """Single-file mode: one GGUF under models/<name>/ + marker, registered
    with the object (not the prefix) as the version source."""
    # make test exports the repo .env (HF_TOKEN included); the anonymous
    # download contract must not depend on (or echo) the ambient token.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch)
    downloads: list[tuple[str, str, str]] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    results = sync_single_file_model(
        settings=make_settings(),
        client=client,
        model_url=GGUF_URL,
        scratch_dir=tmp_path,
        version_resolver=lambda name: None,
        url_downloader=make_url_downloader(downloads),
    )

    assert downloads == [
        (GGUF_URL, str(tmp_path / "gemma-2-2b-gguf" / "gemma-2-2b-it-q4_k_m.gguf"), "")
    ]
    uploaded_keys = {key for _bucket, key in client.upload_calls}
    assert uploaded_keys == {"models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"}
    assert client.objects[(BUCKET, "models/gemma-2-2b-gguf/_complete")] == b""
    source = f"s3://{BUCKET}/models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"
    assert registrations == [("gemma-2-2b-gguf", source)]
    assert results == {source: str(tmp_path / "gemma-2-2b-gguf" / "gemma-2-2b-it-q4_k_m.gguf")}


def test_single_file_skips_when_already_registered(tmp_path, monkeypatch):
    """A version staged by the bootstrap self-stage (lower hook weight)
    whose S4 source object still exists makes this hook a no-op — no
    download, no upload, no new version."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch)
    registered_version = {
        "version": "3",
        "source": f"s3://{BUCKET}/models/gemma-2-2b.gguf",
    }
    client._put(BUCKET, "models/gemma-2-2b.gguf", b"staged by fetch-artifacts")
    resolve_calls: list[str] = []
    downloads: list[tuple[str, str, str]] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    def resolver(name: str) -> dict:
        resolve_calls.append(name)
        return registered_version

    results = sync_single_file_model(
        settings=make_settings(),
        client=client,
        model_url=GGUF_URL,
        scratch_dir=tmp_path,
        version_resolver=resolver,
        url_downloader=make_url_downloader(downloads),
    )

    assert resolve_calls == ["gemma-2-2b-gguf"]
    assert downloads == []
    assert client.upload_calls == []
    assert registrations == []
    assert results == {registered_version["source"]: "(already registered)"}


def test_single_file_registers_without_redownload_after_partial_run(tmp_path, monkeypatch):
    """A run that died between upload and register finds the S4 completion
    marker and only registers — the fetch-artifacts job resolves the
    registry, so a staged-but-unregistered copy would strand the GGUF."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf", b"staged copy")
    client._put(BUCKET, "models/gemma-2-2b-gguf/_complete", b"")
    set_mlflow_env(monkeypatch)
    downloads: list[tuple[str, str, str]] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    sync_single_file_model(
        settings=make_settings(),
        client=client,
        model_url=GGUF_URL,
        scratch_dir=tmp_path,
        version_resolver=lambda name: None,
        url_downloader=make_url_downloader(downloads),
    )

    assert downloads == []
    assert client.upload_calls == []
    source = f"s3://{BUCKET}/models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"
    assert registrations == [("gemma-2-2b-gguf", source)]


def test_single_file_wraps_download_failure(tmp_path, monkeypatch):
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch)
    monkeypatch.setattr(model_sync, "_register_mlflow", lambda name, source: None)

    def failing_downloader(url: str, destination: Path, token: str = "") -> None:
        raise OSError("connection reset")

    try:
        sync_single_file_model(
            settings=make_settings(),
            client=client,
            model_url=GGUF_URL,
            scratch_dir=tmp_path,
            version_resolver=lambda name: None,
            url_downloader=failing_downloader,
        )
    except ModelSyncError as error:
        assert "connection reset" in str(error)
    else:
        raise AssertionError("expected ModelSyncError")


def test_sync_model_dispatches_to_single_file_on_model_url(tmp_path, monkeypatch):
    """MODEL_URL switches sync-model to single-file mode: no HF snapshot
    download runs even with MODEL_ID set."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch)
    monkeypatch.setenv("MODEL_URL", GGUF_URL)
    monkeypatch.setenv("MODEL_ID", MODEL_ID)
    snapshot_downloads: list[str] = []
    url_downloads: list[tuple[str, str, str]] = []
    monkeypatch.setattr(model_sync, "_register_mlflow", lambda name, source: None)

    results = sync_model(
        settings=make_settings(),
        client=client,
        scratch_dir=tmp_path,
        downloader=make_downloader(tmp_path, snapshot_downloads),
        version_resolver=lambda name: None,
        url_downloader=make_url_downloader(url_downloads),
    )

    assert snapshot_downloads == []
    assert len(url_downloads) == 1
    uploaded_keys = {key for _bucket, key in client.upload_calls}
    assert uploaded_keys == {"models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"}
    source = f"s3://{BUCKET}/models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"
    assert results == {source: str(tmp_path / "gemma-2-2b-gguf" / "gemma-2-2b-it-q4_k_m.gguf")}


def test_single_file_restages_when_registered_source_missing(tmp_path, monkeypatch):
    """A registered version whose S4 object was deleted (bucket
    reprovisioned) must not make the hook a false no-op: the durable S4
    copy is re-staged and a new version registered at the fresh source."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch)
    registered_version = {
        "version": "3",
        "source": f"s3://{BUCKET}/models/gemma-2-2b.gguf",  # not staged in S4
    }
    downloads: list[tuple[str, str, str]] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    results = sync_single_file_model(
        settings=make_settings(),
        client=client,
        model_url=GGUF_URL,
        scratch_dir=tmp_path,
        version_resolver=lambda name: registered_version,
        url_downloader=make_url_downloader(downloads),
    )

    assert len(downloads) == 1
    uploaded_keys = {key for _bucket, key in client.upload_calls}
    assert uploaded_keys == {"models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"}
    source = f"s3://{BUCKET}/models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"
    assert registrations == [("gemma-2-2b-gguf", source)]
    assert results == {source: str(tmp_path / "gemma-2-2b-gguf" / "gemma-2-2b-it-q4_k_m.gguf")}


def test_single_file_restages_when_marker_present_but_object_missing(tmp_path, monkeypatch):
    """Marker present + modelUrl filename changed under the same registry
    name + registry wiped: the stale marker must not make the upload a
    no-op — the new filename is downloaded, uploaded (marker rewritten),
    and registered against an object that exists."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    client._put(BUCKET, "models/gemma-2-2b-gguf/gemma-2-2b-old.gguf", b"old quant")
    client._put(BUCKET, "models/gemma-2-2b-gguf/_complete", b"")
    set_mlflow_env(monkeypatch)
    downloads: list[tuple[str, str, str]] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    sync_single_file_model(
        settings=make_settings(),
        client=client,
        model_url=GGUF_URL,
        scratch_dir=tmp_path,
        version_resolver=lambda name: None,
        url_downloader=make_url_downloader(downloads),
    )

    assert len(downloads) == 1
    uploaded_keys = {key for _bucket, key in client.upload_calls}
    assert uploaded_keys == {"models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"}
    source = f"s3://{BUCKET}/models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf"
    assert (BUCKET, "models/gemma-2-2b-gguf/gemma-2-2b-it-q4_k_m.gguf") in client.objects
    assert registrations == [("gemma-2-2b-gguf", source)]


def test_single_file_empty_download_fails_closed(tmp_path, monkeypatch):
    """A downloader that succeeds but writes nothing must fail the sync —
    otherwise the model would be stranded permanently behind a
    completion marker pointing at no file."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch)
    monkeypatch.setattr(model_sync, "_register_mlflow", lambda name, source: None)

    def silent_downloader(url: str, destination: Path, token: str = "") -> None:
        pass  # succeeds, writes nothing

    with pytest.raises(ModelSyncError, match="produced no file"):
        sync_single_file_model(
            settings=make_settings(),
            client=client,
            model_url=GGUF_URL,
            scratch_dir=tmp_path,
            version_resolver=lambda name: None,
            url_downloader=silent_downloader,
        )
    # upload_calls alone would pass without the guard; the marker put
    # (and the marker delete that precedes it) is the stronger companion.
    assert client.upload_calls == []
    assert client.put_calls == []


def test_single_file_treats_non_s3_source_as_present(tmp_path, monkeypatch):
    """A registered version whose source is not an s3:// URI cannot be
    verified with this client and counts as present: no re-download, no
    duplicate registry version."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch)
    registered_version = {
        "version": "3",
        "source": "hf://openai/gemma-2-2b-it",  # not verifiable via S3 head
    }
    downloads: list[tuple[str, str, str]] = []
    registrations: list[tuple[str, str]] = []
    monkeypatch.setattr(
        model_sync, "_register_mlflow", lambda name, source: registrations.append((name, source))
    )

    results = sync_single_file_model(
        settings=make_settings(),
        client=client,
        model_url=GGUF_URL,
        scratch_dir=tmp_path,
        version_resolver=lambda name: registered_version,
        url_downloader=make_url_downloader(downloads),
    )

    assert downloads == []
    assert client.upload_calls == []
    assert registrations == []
    assert results == {registered_version["source"]: "(already registered)"}


def test_single_file_passes_hf_token_to_url_downloader(tmp_path, monkeypatch):
    """HF_TOKEN reaches the url downloader (same contract as the
    llama-server entrypoint) instead of always downloading anonymously."""
    client = FakeS3Client()
    client.buckets.add(BUCKET)
    set_mlflow_env(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "hf-secret-token")
    monkeypatch.setattr(model_sync, "_register_mlflow", lambda name, source: None)
    downloads: list[tuple[str, str, str]] = []

    sync_single_file_model(
        settings=make_settings(),
        client=client,
        model_url=GGUF_URL,
        scratch_dir=tmp_path,
        version_resolver=lambda name: None,
        url_downloader=make_url_downloader(downloads),
    )

    assert downloads[0][2] == "hf-secret-token"
