"""Bootstrap package unit tests (FakeS3Client, no network)."""

from pathlib import Path

import common.mlflow as mlflow_registry
import pytest
from bootstrap.artifacts import (
    DEFAULT_ARTIFACTS,
    SERVED_MODEL_KEY,
    ArtifactError,
    fetch_artifacts,
)
from bootstrap.upload_corpus import corpus_files, upload_corpus
from common.mlflow import resolve_model_version
from common.s4 import S4Settings

from tests.fake_s3 import FakeS3Client

BUCKET = "test-bucket"


def make_settings(tmp_path: Path) -> S4Settings:
    return S4Settings(
        endpoint="http://s4-test",
        access_key="key",
        secret_key="secret",
        bucket=BUCKET,
        secure=False,
    )


def test_default_artifacts_only_fetches_what_in_cluster_consumes():
    """APPENG-7096: fetch-artifacts must not download dead copies. Every
    DEFAULT_ARTIFACTS entry needs an in-cluster consumer — sdg_output.jsonl
    (GPU-path TrainJob reads it straight from S4) and the eval questions
    (CI reads the fixtures shipped in packages/evals) once landed on the
    shared volume unread."""
    assert DEFAULT_ARTIFACTS == {SERVED_MODEL_KEY: "models/gpt-oss-20b.gguf"}


def test_fetch_artifacts_downloads_missing_files(tmp_path):
    client = FakeS3Client()
    client._put(BUCKET, "models/gpt-oss-20b.gguf", b"gguf-bytes")
    client._put(BUCKET, "sdg/sdg_output.jsonl", b"{}")

    results = fetch_artifacts(
        settings=make_settings(tmp_path),
        artifacts={"models/gpt-oss-20b.gguf": "models/model.gguf"},
        artifacts_dir=tmp_path,
        client=client,
    )

    downloaded = tmp_path / "models" / "model.gguf"
    assert downloaded.read_bytes() == b"gguf-bytes"
    assert results == {"models/gpt-oss-20b.gguf": str(downloaded)}


def test_fetch_artifacts_skips_up_to_date_files(tmp_path):
    client = FakeS3Client()
    client._put(BUCKET, "sdg/sdg_output.jsonl", b"same-content")
    destination = tmp_path / "data" / "sdg_output.jsonl"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"same-content")

    fetch_artifacts(
        settings=make_settings(tmp_path),
        artifacts={"sdg/sdg_output.jsonl": "data/sdg_output.jsonl"},
        artifacts_dir=tmp_path,
        client=client,
    )

    assert client.download_calls == []


def test_fetch_artifacts_redownloads_changed_files(tmp_path):
    client = FakeS3Client()
    client._put(BUCKET, "sdg/sdg_output.jsonl", b"new-content")
    destination = tmp_path / "data" / "sdg_output.jsonl"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"old-content")

    fetch_artifacts(
        settings=make_settings(tmp_path),
        artifacts={"sdg/sdg_output.jsonl": "data/sdg_output.jsonl"},
        artifacts_dir=tmp_path,
        client=client,
    )

    assert destination.read_bytes() == b"new-content"


# ─── MLflow registry resolution ────────────────────────────────────


def set_mlflow_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow-test")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "test-workspace")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "test-token")


def test_resolve_model_version_picks_highest(monkeypatch):
    set_mlflow_env(monkeypatch)

    def fake_request(
        method, base_url, token, workspace, path, body=None, tolerated_codes=(), params=None
    ):
        assert (method, path) == ("GET", "/api/2.0/mlflow/model-versions/search")
        # Platform quirk: every version in the workspace comes back; the
        # name filter is the client's job.
        return {
            "model_versions": [
                {"name": "other-model", "version": "9", "source": "s3://b/other"},
                {"name": "gguf-model", "version": "1", "source": "s3://b/v1"},
                {"name": "gguf-model", "version": "3", "source": "s3://b/v3"},
                {"name": "gguf-model", "version": "2", "source": "s3://b/v2"},
            ]
        }

    monkeypatch.setattr(mlflow_registry, "_request", fake_request)
    version = resolve_model_version("gguf-model")
    assert version == {"name": "gguf-model", "version": "3", "source": "s3://b/v3"}


def test_resolve_model_version_returns_none_when_unregistered(monkeypatch):
    set_mlflow_env(monkeypatch)
    monkeypatch.setattr(mlflow_registry, "_request", lambda *args, **kwargs: {"model_versions": []})
    assert resolve_model_version("gguf-model") is None


def test_fetch_artifacts_resolves_model_from_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "gguf-model")
    client = FakeS3Client()
    client._put(BUCKET, "models/gpt-oss-20b.gguf", b"gguf-bytes")
    client._put(BUCKET, "sdg/sdg_output.jsonl", b"{}")

    resolved = [
        {"name": "gguf-model", "version": "2", "source": f"s3://{BUCKET}/{SERVED_MODEL_KEY}"}
    ]

    results = fetch_artifacts(
        settings=make_settings(tmp_path),
        artifacts={"sdg/sdg_output.jsonl": "data/sdg_output.jsonl"},
        artifacts_dir=tmp_path,
        client=client,
        version_resolver=lambda name: resolved[0],
    )

    downloaded = tmp_path / "models" / "gpt-oss-20b.gguf"
    assert downloaded.read_bytes() == b"gguf-bytes"
    assert (tmp_path / "data" / "sdg_output.jsonl").read_bytes() == b"{}"
    # Keyed by the registry source, not the S3 key; fetched exactly once.
    assert results[f"s3://{BUCKET}/{SERVED_MODEL_KEY}"] == str(downloaded)
    assert client.download_calls == [
        (BUCKET, "models/gpt-oss-20b.gguf"),
        (BUCKET, "sdg/sdg_output.jsonl"),
    ]


def test_fetch_artifacts_self_stages_unregistered_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "gguf-model")
    monkeypatch.setenv("MODEL_URL", "https://example/gguf")
    client = FakeS3Client()  # empty S4: fresh cluster
    registrations = []

    def fake_downloader(url, destination, token=""):
        Path(destination).write_bytes(b"staged-gguf")

    results = fetch_artifacts(
        settings=make_settings(tmp_path),
        artifacts={},
        artifacts_dir=tmp_path,
        client=client,
        version_resolver=lambda name: None,
        url_downloader=fake_downloader,
        version_registerer=lambda name, source: registrations.append((name, source)),
    )

    assert client.upload_calls == [(BUCKET, SERVED_MODEL_KEY)]
    assert registrations == [("gguf-model", f"s3://{BUCKET}/{SERVED_MODEL_KEY}")]
    downloaded = tmp_path / "models" / "gpt-oss-20b.gguf"
    assert downloaded.read_bytes() == b"staged-gguf"
    assert results[f"s3://{BUCKET}/{SERVED_MODEL_KEY}"] == str(downloaded)


def test_fetch_artifacts_staging_requires_model_url(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "gguf-model")
    monkeypatch.delenv("MODEL_URL", raising=False)

    with pytest.raises(ArtifactError, match="MODEL_URL is not set"):
        fetch_artifacts(
            settings=make_settings(tmp_path),
            artifacts_dir=tmp_path,
            client=FakeS3Client(),
            version_resolver=lambda name: None,
        )


def test_fetch_artifacts_model_key_follows_served_model_path(tmp_path, monkeypatch):
    # A changed model: the S3 key and registry source follow
    # SERVED_MODEL_PATH instead of clobbering the default GGUF.
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "gemma")
    monkeypatch.setenv("MODEL_URL", "https://example/gemma")
    monkeypatch.setenv("SERVED_MODEL_PATH", "models/gemma.gguf")
    client = FakeS3Client()
    client._put(BUCKET, SERVED_MODEL_KEY, b"default-model-bytes")  # untouched
    registrations = []

    def fake_downloader(url, destination, token=""):
        Path(destination).write_bytes(b"gemma-bytes")

    results = fetch_artifacts(
        settings=make_settings(tmp_path),
        artifacts={},
        artifacts_dir=tmp_path,
        client=client,
        version_resolver=lambda name: None,
        url_downloader=fake_downloader,
        version_registerer=lambda name, source: registrations.append((name, source)),
    )

    downloaded = tmp_path / "models" / "gemma.gguf"
    assert downloaded.read_bytes() == b"gemma-bytes"
    assert client.upload_calls == [(BUCKET, "models/gemma.gguf")]
    assert registrations == [("gemma", f"s3://{BUCKET}/models/gemma.gguf")]
    assert results[f"s3://{BUCKET}/models/gemma.gguf"] == str(downloaded)
    assert (BUCKET, SERVED_MODEL_KEY) not in client.download_calls


def write_runbooks(tmp_path: Path) -> Path:
    corpus_dir = tmp_path / "runbooks"
    (corpus_dir / "ran").mkdir(parents=True)
    (corpus_dir / "ran" / "gnb.md").write_text("# gnb runbook")
    (corpus_dir / "core.md").write_text("# core runbook")
    return corpus_dir


def test_corpus_files_walks_domain_subdirectories(tmp_path):
    corpus_dir = write_runbooks(tmp_path)
    assert [p.name for p in corpus_files(corpus_dir)] == ["core.md", "gnb.md"]


def test_corpus_files_accept_all_ingested_formats(tmp_path):
    """PDF/DOCX/HTML/PPTX document trees upload alongside markdown."""
    from tests.test_docling_parse import make_docx, make_html, make_pdf, make_pptx

    corpus_dir = tmp_path / "vendor"
    corpus_dir.mkdir()
    (corpus_dir / "manual.pdf").write_bytes(make_pdf())
    (corpus_dir / "manual.docx").write_bytes(make_docx())
    (corpus_dir / "page.html").write_bytes(make_html())
    (corpus_dir / "slides.pptx").write_bytes(make_pptx())
    (corpus_dir / "notes.txt").write_text("unsupported")

    assert [p.name for p in corpus_files(corpus_dir)] == [
        "manual.docx",
        "manual.pdf",
        "page.html",
        "slides.pptx",
    ]


def test_corpus_files_raises_on_a_missing_directory(tmp_path):
    """rglob on a missing dir yields nothing — a typo'd path must not pass."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        corpus_files(tmp_path / "no-such-dir")


def test_upload_documents_raises_on_a_missing_directory(tmp_path, monkeypatch):
    """``upload-documents /typo/path`` fails loudly instead of exiting 0."""
    from bootstrap.__main__ import main

    client = FakeS3Client()
    client.create_bucket(BUCKET)
    import bootstrap.upload_corpus as upload_corpus_module

    monkeypatch.setattr(upload_corpus_module, "s4_client", lambda settings: client)

    with pytest.raises(FileNotFoundError, match="does not exist"):
        main(["upload-documents", str(tmp_path / "no-such-dir")])

    assert client.upload_calls == []


def test_upload_corpus_uploads_and_dedupes(tmp_path):
    corpus_dir = write_runbooks(tmp_path)
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    upload_corpus(settings=make_settings(tmp_path), corpus_dir=corpus_dir, client=client)
    assert len(client.upload_calls) == 2
    assert client.objects[(BUCKET, "corpus/ran/gnb.md")] == b"# gnb runbook"

    upload_corpus(settings=make_settings(tmp_path), corpus_dir=corpus_dir, client=client)
    assert len(client.upload_calls) == 2

    (corpus_dir / "core.md").write_text("# core runbook v2")
    upload_corpus(settings=make_settings(tmp_path), corpus_dir=corpus_dir, client=client)
    assert len(client.upload_calls) == 3


def test_upload_corpus_creates_missing_bucket(tmp_path):
    corpus_dir = write_runbooks(tmp_path)
    client = FakeS3Client()  # bucket does not exist yet

    upload_corpus(settings=make_settings(tmp_path), corpus_dir=corpus_dir, client=client)

    assert client.create_bucket_calls == [BUCKET]
    assert len(client.upload_calls) == 2


def test_upload_corpus_writes_documents_under_the_documents_prefix(tmp_path):
    corpus_dir = write_runbooks(tmp_path)
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    upload_corpus(
        settings=make_settings(tmp_path),
        corpus_dir=corpus_dir,
        client=client,
        prefix="documents",
    )

    assert client.objects[(BUCKET, "documents/ran/gnb.md")] == b"# gnb runbook"
    assert (BUCKET, "corpus/ran/gnb.md") not in client.objects


def test_cli_upload_documents_uses_the_documents_prefix(tmp_path, monkeypatch):
    """``python -m bootstrap upload-documents DIR`` wiring."""
    from bootstrap.__main__ import main

    corpus_dir = write_runbooks(tmp_path)
    client = FakeS3Client()
    client.create_bucket(BUCKET)
    import bootstrap.upload_corpus as upload_corpus_module

    monkeypatch.setenv("S4_BUCKET", BUCKET)
    monkeypatch.setattr(upload_corpus_module, "s4_client", lambda settings: client)

    exit_code = main(["upload-documents", str(corpus_dir)])

    assert exit_code == 0
    assert (BUCKET, "documents/core.md") in client.objects


def test_cli_fetch_gsma_dispatches_and_prints_results(monkeypatch, capsys):
    """``python -m bootstrap fetch-gsma`` wiring."""
    import bootstrap.__main__ as main_module
    from bootstrap.__main__ import main

    monkeypatch.setattr(main_module, "fetch_gsma", lambda: {"etsi/en_x": "corpus/etsi/en_x.md"})

    exit_code = main(["fetch-gsma"])

    assert exit_code == 0
    assert "etsi/en_x -> corpus/etsi/en_x.md" in capsys.readouterr().out


def test_cli_run_sdg_dispatches_and_prints_results(monkeypatch, capsys):
    """``python -m bootstrap run-sdg`` wiring."""
    from bootstrap import sdg_run
    from bootstrap.__main__ import main

    monkeypatch.setattr(sdg_run, "run_sdg", lambda **kwargs: {"flow-a.yaml": 3})

    exit_code = main(["run-sdg"])

    assert exit_code == 0
    assert "flow-a.yaml -> 3" in capsys.readouterr().out


def test_cli_rejects_unknown_and_malformed_commands():
    from bootstrap.__main__ import main

    assert main([]) == 2
    assert main(["nope"]) == 2
    assert main(["upload-documents"]) == 2  # requires a directory
    assert main(["upload-corpus", "extra"]) == 2


def test_upload_corpus_raises_when_the_tree_has_no_markdown(tmp_path):
    """A tree of only non-markdown files is a mis-aimed upload, not a
    successful no-op (nothing would ever reach RAG)."""
    corpus_dir = tmp_path / "docs"
    corpus_dir.mkdir()
    (corpus_dir / "manual.txt").write_text("plain text")
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    with pytest.raises(FileNotFoundError, match="no ingestable files"):
        upload_corpus(settings=make_settings(tmp_path), corpus_dir=corpus_dir, client=client)
    assert client.upload_calls == []
