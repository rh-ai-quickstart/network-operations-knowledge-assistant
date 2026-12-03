"""S4 wiring: source resolution, checkpoint upload/download, settings."""

import logging
from pathlib import Path

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from noka_osft.checkpoint_store import (
    COMPLETE_MARKER,
    CONDITIONAL_WRITE_UNSUPPORTED_CODES,
    CheckpointDownloadError,
    CheckpointUploadError,
    checkpoint_s3_prefix,
    download_checkpoint,
    upload_checkpoint,
    uploaded_checkpoint_uri,
)
from noka_osft.s4 import S4Settings, parse_s3_uri
from noka_osft.sources import read_train_data


def s3_error(code: str, status: int | None = None) -> ClientError:
    """A botocore ClientError with the given S3 error code.

    ``status`` adds the raw HTTP status code botocore reports under
    ``ResponseMetadata.HTTPStatusCode`` — with a non-XML error body
    botocore's parser also sets ``Code`` to the stringified status
    (``"412"``), the shape real S3-compatible stores produce.
    """
    response = {"Error": {"Code": code, "Message": f"injected {code}"}}
    if status is not None:
        response["ResponseMetadata"] = {"HTTPStatusCode": status}
    return ClientError(response, "PutObject")


class FakeS3Client:
    """Records puts/uploads/deletes; list_objects_v2 fakes pagination.

    ``page_size`` mimics S3's ≤1000-keys-per-page behavior (token = the
    index of the next key), so the pagination handling in
    ``_existing_keys`` is actually exercised. ``delete_failures`` mimics
    boto3's per-object delete errors (HTTP 200 with an Errors list).
    ``conditional_put_error`` makes every conditional (IfNoneMatch) put
    raise that S3 error — pass a code string (wrapped via ``s3_error``)
    or a ready ``ClientError`` (for bare-status shapes).
    ``probe_put_error`` fails only the SECOND conditional put — the
    post-write enforcement probe — with the given exception (any type,
    e.g. a botocore ``BotoCoreError``), leaving the marker write itself
    intact. ``conditional_put_attempts`` records every IfNoneMatch put
    before any raise, so tests can assert the probe actually ran even
    when the store refuses it.
    ``ignore_if_none_match`` mimics the store that silently ignores the
    header and answers 200 even for an existing key — the shape the
    post-write enforcement probe exists to catch.
    ``concurrent_marker_key`` lands that key mid-upload (first
    ``upload_file``), reproducing the same-name race: the marker was
    absent at the preflight and at the upload's own marker check, but
    exists by the time this run writes it.
    """

    def __init__(
        self,
        existing_keys=(),
        page_size=None,
        delete_failures=(),
        conditional_put_error=None,
        probe_put_error=None,
        concurrent_marker_key=None,
        ignore_if_none_match=False,
    ):
        self.existing_keys = set(existing_keys)
        self.page_size = page_size
        self.delete_failures = set(delete_failures)
        self.conditional_put_error = conditional_put_error
        self.probe_put_error = probe_put_error
        self.concurrent_marker_key = concurrent_marker_key
        self.ignore_if_none_match = ignore_if_none_match
        self.uploads = []
        self.downloads = []
        self.deletes = []
        self.delete_calls = []  # per-call key lists
        self.marker_puts = []  # (key, IfNoneMatch) — accepted marker writes
        self.conditional_put_attempts = []  # every IfNoneMatch put, refused or not
        self.operations = []  # ("upload"|"delete", key) in call order
        self.objects = {}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = [key for key in sorted(self.existing_keys) if key.startswith(Prefix)]
        if self.page_size is None:
            return {"Contents": [{"Key": key} for key in keys]}
        start = int(ContinuationToken or 0)
        page = {"Contents": [{"Key": key} for key in keys[start : start + self.page_size]]}
        if start + self.page_size < len(keys):
            page["IsTruncated"] = True
            page["NextContinuationToken"] = str(start + self.page_size)
        return page

    def upload_file(self, path, bucket, key, Config=None):  # noqa: N803
        if self.concurrent_marker_key and not self.uploads:
            # Concurrent run lands its marker while this one uploads.
            self.existing_keys.add(self.concurrent_marker_key)
        self.uploads.append((bucket, key))
        self.operations.append(("upload", key))
        self.existing_keys.add(key)

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
        if IfNoneMatch == "*":
            self.conditional_put_attempts.append((Key, IfNoneMatch))
            # The enforcement probe is the second conditional put (the
            # first is the marker write itself); fail just that one.
            if self.probe_put_error is not None and len(self.conditional_put_attempts) > 1:
                raise self.probe_put_error
            if self.conditional_put_error:
                if isinstance(self.conditional_put_error, ClientError):
                    raise self.conditional_put_error
                raise s3_error(self.conditional_put_error)
            if Key in self.existing_keys and not self.ignore_if_none_match:
                raise s3_error("PreconditionFailed")
            self.marker_puts.append((Key, IfNoneMatch))
        self.uploads.append((Bucket, Key))
        self.operations.append(("upload", Key))
        self.existing_keys.add(Key)

    def delete_objects(self, Bucket, Delete):
        self.delete_calls.append([entry["Key"] for entry in Delete["Objects"]])
        errors = []
        for entry in Delete["Objects"]:
            key = entry["Key"]
            if key in self.delete_failures:
                errors.append({"Key": key, "Code": "AccessDenied", "Message": "denied"})
                continue
            self.deletes.append((Bucket, key))
            self.operations.append(("delete", key))
            self.existing_keys.discard(key)
        return {"Errors": errors} if errors else {}

    def download_file(self, bucket, key, path):
        self.downloads.append((bucket, key))
        Path(path).write_text(self.objects[(bucket, key)], encoding="utf-8")

    def get_object(self, Bucket, Key):
        class Body:
            def read(self):
                return self.content.encode("utf-8")

        body = Body()
        body.content = self.objects[(Bucket, Key)]
        return {"Body": body}


def settings():
    return S4Settings(
        endpoint="http://s4:7480",
        access_key="k",
        secret_key="s",
        bucket="noka-artifacts",
        secure=False,
    )


# ─── sources ───────────────────────────────────────────────────────


def test_read_train_data_local_path(tmp_path):
    path = tmp_path / "sdg_output.jsonl"
    path.write_text('{"instruction": "u", "response": "a"}\n', encoding="utf-8")
    assert '"instruction"' in read_train_data(str(path))


def test_read_train_data_s3_uri():
    client = FakeS3Client()
    client.objects[("noka-artifacts", "sdg/sdg_output.jsonl")] = '{"question": "q"}'
    text = read_train_data(
        "s3://noka-artifacts/sdg/sdg_output.jsonl", settings=settings(), client=client
    )
    assert text == '{"question": "q"}'


def test_parse_s3_uri():
    assert parse_s3_uri("s3://bucket/a/b.jsonl") == ("bucket", "a/b.jsonl")
    with pytest.raises(ValueError, match="s3://bucket/key"):
        parse_s3_uri("s3://nokey")


# ─── checkpoint store ──────────────────────────────────────────────


def test_checkpoint_prefix_is_raw_not_gated():
    # Must not collide with checkpoint_sync's gated prefix
    # (models/<base>/osft/<name>) — the two flows would overwrite each
    # other's artifacts.
    prefix = checkpoint_s3_prefix("openai/gpt-oss-20b", "run-1")
    assert prefix == "checkpoints/openai_gpt-oss-20b/run-1"
    assert not prefix.startswith("models/")


def test_checkpoint_prefix_env_override(monkeypatch):
    monkeypatch.setenv("CHECKPOINT_S3_PREFIX", "raw-checkpoints")
    assert checkpoint_s3_prefix("m", "r") == "raw-checkpoints/m/r"


def test_checkpoint_prefix_refuses_empty_or_path_like_names():
    # The name is the prefix's last segment and the stale-key sweep
    # deletes everything under it: "" or "/" would shift the boundary
    # onto other checkpoints.
    for name in ("", ".", "..", "model-1/", "/absolute", "a/b", "a\\b"):
        with pytest.raises(CheckpointUploadError, match="invalid checkpoint name"):
            checkpoint_s3_prefix("openai/gpt-oss-20b", name)


def test_upload_checkpoint_writes_all_files_then_marker(tmp_path):
    checkpoint = tmp_path / "model"
    (checkpoint / "sub").mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"w")
    (checkpoint / "sub" / "tokenizer.json").write_bytes(b"t")

    client = FakeS3Client()
    result = upload_checkpoint(
        checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )

    assert result.uri == "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-1"
    assert result.uploaded is True
    keys = [key for _, key in client.uploads]
    assert keys[-1] == "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert "checkpoints/openai_gpt-oss-20b/run-1/model.safetensors" in keys
    assert "checkpoints/openai_gpt-oss-20b/run-1/sub/tokenizer.json" in keys


def test_upload_checkpoint_skips_when_marker_present(tmp_path):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    marker = "checkpoints/openai_gpt-oss-20b/model/" + COMPLETE_MARKER
    client = FakeS3Client(existing_keys=[marker])

    result = upload_checkpoint(checkpoint, "openai/gpt-oss-20b", settings=settings(), client=client)

    assert client.uploads == []
    assert result.uploaded is False
    assert result.uri.endswith("/checkpoints/openai_gpt-oss-20b/model")


def test_upload_checkpoint_resumes_partial_upload(tmp_path):
    # Crash mid-upload leaves files but no marker: retry re-uploads
    # everything and puts the marker last.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w-new")
    partial_key = "checkpoints/openai_gpt-oss-20b/run-1/model.safetensors"
    client = FakeS3Client(existing_keys=[partial_key])  # partial: no marker

    result = upload_checkpoint(
        checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )

    assert result.uri == "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-1"
    assert result.uploaded is True
    keys = [key for _, key in client.uploads]
    assert partial_key in keys
    assert keys[-1] == "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert client.deletes == []


def test_upload_checkpoint_deletes_stale_objects_before_re_upload(tmp_path):
    # Re-run with a different file set: stale objects must be deleted
    # before the re-upload or the prefix mixes two runs under _complete.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model-00001-of-00002.safetensors").write_bytes(b"w")
    (checkpoint / "model-00002-of-00002.safetensors").write_bytes(b"w")
    stale_keys = [
        "checkpoints/openai_gpt-oss-20b/run-1/model-old-sharding.safetensors",
        "checkpoints/openai_gpt-oss-20b/run-1/old-format/model.safetensors",
    ]
    client = FakeS3Client(existing_keys=stale_keys)  # partial: no marker

    upload_checkpoint(checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client)

    assert sorted(key for _, key in client.deletes) == sorted(stale_keys)
    # All deletes precede all uploads.
    kinds = [kind for kind, _ in client.operations]
    assert kinds == ["delete"] * len(client.deletes) + ["upload"] * len(client.uploads)
    keys = [key for _, key in client.uploads]
    assert keys[-1] == "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert not any(key in keys for key in stale_keys)


def test_upload_checkpoint_never_touches_sibling_checkpoints(tmp_path):
    # S3 prefixes are raw string matches: listing run-1 also returns
    # run-1-v2 and run-10 — sweep and marker skip must stay in run-1/.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    sibling_marker = "checkpoints/openai_gpt-oss-20b/run-1-v2/" + COMPLETE_MARKER
    sibling_keys = [
        sibling_marker,
        "checkpoints/openai_gpt-oss-20b/run-1-v2/model.safetensors",
        "checkpoints/openai_gpt-oss-20b/run-10/model.safetensors",
        "checkpoints/openai_gpt-oss-20b/run-1-v2-deep/extra.safetensors",
    ]
    client = FakeS3Client(existing_keys=sibling_keys)

    result = upload_checkpoint(
        checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )

    assert result.uploaded is True
    assert client.deletes == []
    for key in sibling_keys:
        assert key in client.existing_keys


def test_uploaded_checkpoint_uri_ignores_sibling_markers():
    # A completed run-1-v2 must not make run-1 look already-uploaded.
    sibling_marker = "checkpoints/openai_gpt-oss-20b/run-1-v2/" + COMPLETE_MARKER
    client = FakeS3Client(existing_keys=[sibling_marker])
    assert (
        uploaded_checkpoint_uri("openai/gpt-oss-20b", "run-1", settings=settings(), client=client)
        is None
    )


def test_upload_checkpoint_raises_when_stale_delete_is_refused(tmp_path):
    # delete_objects returns HTTP 200 with per-object Errors on refusal;
    # swallowing that would write _complete over mixed content.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    stale_key = "checkpoints/openai_gpt-oss-20b/run-1/model-old-sharding.safetensors"
    client = FakeS3Client(existing_keys=[stale_key], delete_failures={stale_key})

    with pytest.raises(CheckpointUploadError, match="refused to delete stale object"):
        upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    assert client.uploads == []


def test_upload_checkpoint_chunks_stale_key_deletes(tmp_path):
    # boto3 caps delete_objects at 1000 keys per call; a larger batch
    # is refused outright.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    stale = {f"checkpoints/m/run-1/stale-{index:05d}" for index in range(1501)}
    client = FakeS3Client(existing_keys=stale)

    upload_checkpoint(checkpoint, "m", "run-1", settings=settings(), client=client)

    assert len(client.delete_calls) == 2
    assert all(len(keys) <= 1000 for keys in client.delete_calls)
    assert sorted(key for keys in client.delete_calls for key in keys) == sorted(stale)


def test_upload_checkpoint_writes_marker_conditionally(tmp_path):
    # IfNoneMatch="*" is the only atomic concurrent-run detection point;
    # every earlier check is check-then-act.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client()

    upload_checkpoint(checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client)

    marker_key = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert client.marker_puts == [(marker_key, "*")]


def test_upload_checkpoint_fails_loud_when_a_concurrent_run_lands_the_marker(tmp_path):
    # Same-name TOCTOU: without the conditional write both runs would
    # put the marker and exit 0; the loser must fail loudly instead.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    marker_key = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    client = FakeS3Client(concurrent_marker_key=marker_key)

    with pytest.raises(CheckpointUploadError, match="concurrent run"):
        upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    assert client.marker_puts == []


@pytest.mark.parametrize("conditional_put_error", sorted(CONDITIONAL_WRITE_UNSUPPORTED_CODES))
def test_upload_checkpoint_degrades_when_conditional_writes_unsupported(
    tmp_path, caplog, conditional_put_error
):
    # Stores without conditional-write support answer NotImplemented
    # (in several spellings): degrade to unconditional, loudly.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client(conditional_put_error=conditional_put_error)

    with caplog.at_level(logging.WARNING, logger="noka_osft.checkpoint_store"):
        result = upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    assert result.uploaded is True
    marker_key = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert marker_key in client.existing_keys
    assert "conditional writes" in caplog.text


def test_upload_checkpoint_maps_conditional_request_conflict(tmp_path):
    # AWS answers 409 ConditionalRequestConflict when IfNoneMatch hits
    # an in-flight operation: must map to the same error as
    # PreconditionFailed, not a raw ClientError.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client(conditional_put_error="ConditionalRequestConflict")

    with pytest.raises(CheckpointUploadError, match="concurrent run"):
        upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )


def test_upload_checkpoint_maps_bare_412_status_to_the_race_error(tmp_path):
    # Non-XML error body: Code is the bare "412"; the HTTP status
    # carries the meaning.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client(conditional_put_error=s3_error("412", status=412))

    with pytest.raises(CheckpointUploadError, match="concurrent run"):
        upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )


def test_upload_checkpoint_maps_bare_409_status_to_the_race_error(tmp_path):
    # 409 is ConditionalRequestConflict's status (the in-flight-operation
    # collision); a non-XML store reporting it as a bare status must get
    # the actionable race error, not a raw ClientError.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client(conditional_put_error=s3_error("409", status=409))

    with pytest.raises(CheckpointUploadError, match="concurrent run"):
        upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )


def test_upload_checkpoint_degrades_on_bare_501_status(tmp_path, caplog):
    # Bare "501" must reach the degrade-to-unconditional branch too.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client(conditional_put_error=s3_error("501", status=501))

    with caplog.at_level(logging.WARNING, logger="noka_osft.checkpoint_store"):
        result = upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    assert result.uploaded is True
    marker_key = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert marker_key in client.existing_keys
    assert "conditional writes" in caplog.text


def test_upload_checkpoint_reraises_unrelated_put_errors(tmp_path):
    # Unrelated errors (AccessDenied, throttling, ...) must propagate
    # as the raw ClientError.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client(conditional_put_error="AccessDenied")

    with pytest.raises(ClientError, match="AccessDenied"):
        upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )


def test_upload_checkpoint_warns_when_store_ignores_if_none_match(tmp_path, caplog):
    # Some stores silently ignore IfNoneMatch and answer 200 even for
    # an existing key; the post-write enforcement probe (conditional
    # re-put of the just-written marker) must catch it and warn.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client(ignore_if_none_match=True)

    with caplog.at_level(logging.WARNING, logger="noka_osft.checkpoint_store"):
        result = upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    assert result.uploaded is True
    marker_key = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert marker_key in client.existing_keys
    # Write + enforcement probe, both accepted by the ignoring store.
    assert client.marker_puts == [(marker_key, "*"), (marker_key, "*")]
    assert "ignored IfNoneMatch" in caplog.text
    # The warning must not assert enforcement failure as fact: the
    # marker vanishing between write and probe looks identical.
    assert "or the marker was deleted" in caplog.text


def test_upload_checkpoint_warns_not_fails_when_probe_hits_transport_error(tmp_path, caplog):
    # botocore's connection-family errors (BotoCoreError, not ClientError)
    # must not escape the probe and fail an upload that already succeeded.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    transport_error = EndpointConnectionError(endpoint_url="http://s4:7480")
    client = FakeS3Client(probe_put_error=transport_error)

    with caplog.at_level(logging.WARNING, logger="noka_osft.checkpoint_store"):
        result = upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    # The upload succeeded; the probe flake is only a warning.
    assert result.uploaded is True
    marker_key = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert marker_key in client.existing_keys
    assert "could not confirm" in caplog.text
    # Transport-error class names are themselves the diagnosis.
    assert "EndpointConnectionError" in caplog.text


def test_upload_checkpoint_probe_warning_includes_http_status(tmp_path, caplog):
    # The "could not confirm" warning must carry the error code AND the
    # HTTP status — the meaningful signal on non-XML stores — never a
    # zero-information "ClientError" class-name fallback.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client(probe_put_error=s3_error("InternalError", status=500))

    with caplog.at_level(logging.WARNING, logger="noka_osft.checkpoint_store"):
        result = upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    assert result.uploaded is True
    assert "could not confirm" in caplog.text
    assert "InternalError" in caplog.text
    assert "500" in caplog.text


def test_upload_checkpoint_silent_when_enforcement_probe_confirms(tmp_path, caplog):
    # On a compliant store the probe's re-put is refused: enforcement
    # confirmed, no warning. The probe must actually run — a purely
    # negative assertion (no warnings) would pass with the probe
    # deleted entirely.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    client = FakeS3Client()

    with caplog.at_level(logging.WARNING, logger="noka_osft.checkpoint_store"):
        upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    marker_key = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    # Marker write (accepted) + probe re-put (refused): both attempted.
    assert client.conditional_put_attempts == [(marker_key, "*"), (marker_key, "*")]
    assert client.marker_puts == [(marker_key, "*")]  # only the write was accepted
    assert "conditional writes" not in caplog.text
    assert "IfNoneMatch" not in caplog.text


def test_uploaded_checkpoint_uri_follows_pagination():
    # S3 returns at most 1000 keys per list page; filler sorts before
    # the marker so it lands on page 2.
    prefix = "checkpoints/openai_gpt-oss-20b/run-1"
    filler = {f"{prefix}/0-filler-{index:04d}" for index in range(1500)}
    marker = f"{prefix}/{COMPLETE_MARKER}"
    client = FakeS3Client(existing_keys=filler | {marker}, page_size=1000)

    uri = uploaded_checkpoint_uri("openai/gpt-oss-20b", "run-1", settings=settings(), client=client)

    assert uri == f"s3://noka-artifacts/{prefix}"


def test_uploaded_checkpoint_uri_detects_completed_upload():
    marker = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    client = FakeS3Client(existing_keys=[marker])
    uri = uploaded_checkpoint_uri("openai/gpt-oss-20b", "run-1", settings=settings(), client=client)
    assert uri == "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-1"


def test_uploaded_checkpoint_uri_ignores_partial_upload():
    # Files without the marker are a partial upload, not a completed one.
    client = FakeS3Client(existing_keys=["checkpoints/openai_gpt-oss-20b/run-1/model.safetensors"])
    assert (
        uploaded_checkpoint_uri("openai/gpt-oss-20b", "run-1", settings=settings(), client=client)
        is None
    )


def test_uploaded_checkpoint_uri_none_when_prefix_absent():
    client = FakeS3Client()
    result = uploaded_checkpoint_uri(
        "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )
    assert result is None


def test_upload_checkpoint_empty_dir_is_an_error(tmp_path):
    with pytest.raises(CheckpointUploadError, match="missing or empty"):
        upload_checkpoint(tmp_path, "m", settings=settings(), client=FakeS3Client())


def test_upload_checkpoint_refuses_trailing_slash_name_before_any_delete(tmp_path):
    # A trailing slash shifts the sweep boundary so it would delete a
    # completed sibling checkpoint: refuse before any S3 traffic.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    completed = [
        "checkpoints/m/model-1/model.safetensors",
        "checkpoints/m/model-1/" + COMPLETE_MARKER,
    ]
    client = FakeS3Client(existing_keys=completed)

    with pytest.raises(CheckpointUploadError, match="invalid checkpoint name"):
        upload_checkpoint(checkpoint, "m", "model-1/", settings=settings(), client=client)

    assert client.deletes == []  # the completed checkpoint is untouched
    assert client.uploads == []
    assert all(key in client.existing_keys for key in completed)


def test_upload_checkpoint_refuses_empty_name_before_any_delete(tmp_path):
    # Empty name (the --output-dir . fallback) would sweep every
    # sibling checkpoint of the base model.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    siblings = [
        "checkpoints/m/run-1/" + COMPLETE_MARKER,
        "checkpoints/m/run-1/model.safetensors",
    ]
    client = FakeS3Client(existing_keys=siblings)

    with pytest.raises(CheckpointUploadError, match="invalid checkpoint name"):
        upload_checkpoint(checkpoint, "m", "", settings=settings(), client=client)

    assert client.deletes == []
    assert client.uploads == []
    assert all(key in client.existing_keys for key in siblings)


# ─── checkpoint download (incremental refresh) ──────────────────────


def seed_uploaded_checkpoint(client, prefix="checkpoints/m/run-1"):
    """A completed upload: files + marker, contents in ``objects``."""
    keys = [f"{prefix}/model.safetensors", f"{prefix}/nested/tokenizer.json"]
    for key in keys:
        client.existing_keys.add(key)
        client.objects[("noka-artifacts", key)] = key.rsplit("/", 1)[-1] + "-content"
    marker = f"{prefix}/{COMPLETE_MARKER}"
    client.existing_keys.add(marker)
    client.objects[("noka-artifacts", marker)] = ""
    return prefix


def test_download_checkpoint_materializes_files_not_marker(tmp_path):
    client = FakeS3Client()
    seed_uploaded_checkpoint(client)
    staged = download_checkpoint(
        "s3://noka-artifacts/checkpoints/m/run-1",
        tmp_path / "staged",
        settings=settings(),
        client=client,
    )
    assert staged == tmp_path / "staged"
    assert (tmp_path / "staged/model.safetensors").read_text(encoding="utf-8") == (
        "model.safetensors-content"
    )
    assert (tmp_path / "staged/nested/tokenizer.json").read_text(encoding="utf-8") == (
        "tokenizer.json-content"
    )
    # The marker is upload bookkeeping, not checkpoint content.
    assert not (tmp_path / "staged/_complete").exists()


def test_download_checkpoint_refuses_partial_upload(tmp_path):
    # Training on half a checkpoint would produce garbage weights with
    # a green exit code.
    client = FakeS3Client(existing_keys=["checkpoints/m/run-1/model.safetensors"])
    with pytest.raises(CheckpointDownloadError, match="_complete"):
        download_checkpoint(
            "s3://noka-artifacts/checkpoints/m/run-1",
            tmp_path,
            settings=settings(),
            client=client,
        )
    assert client.downloads == []


def test_download_checkpoint_refuses_absent_prefix(tmp_path):
    # A typo'd URI must fail loudly, not "succeed" with an empty dir.
    client = FakeS3Client()
    with pytest.raises(CheckpointDownloadError, match="wrong URI"):
        download_checkpoint(
            "s3://noka-artifacts/checkpoints/m/nope",
            tmp_path,
            settings=settings(),
            client=client,
        )


def test_download_checkpoint_refuses_marker_only_prefix(tmp_path):
    # Marker but no files: not a checkpoint anyone can train from.
    client = FakeS3Client(existing_keys=["checkpoints/m/run-1/_complete"])
    with pytest.raises(CheckpointDownloadError, match="no files"):
        download_checkpoint(
            "s3://noka-artifacts/checkpoints/m/run-1",
            tmp_path,
            settings=settings(),
            client=client,
        )


def test_download_checkpoint_ignores_sibling_checkpoints(tmp_path):
    # run-1-v2's files must not leak into run-1's staging dir.
    client = FakeS3Client()
    seed_uploaded_checkpoint(client, prefix="checkpoints/m/run-1")
    seed_uploaded_checkpoint(client, prefix="checkpoints/m/run-1-v2")
    download_checkpoint(
        "s3://noka-artifacts/checkpoints/m/run-1",
        tmp_path / "staged",
        settings=settings(),
        client=client,
    )
    assert (tmp_path / "staged/model.safetensors").exists()
    # Exact download list is the discriminator: nothing from run-1-v2.
    downloaded_keys = [key for _, key in client.downloads]
    assert downloaded_keys == [
        "checkpoints/m/run-1/model.safetensors",
        "checkpoints/m/run-1/nested/tokenizer.json",
    ]


def test_settings_from_env(monkeypatch):
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("S4_ENDPOINT", "http://s4:7480")
    monkeypatch.setenv("S4_ACCESS_KEY", "k")
    monkeypatch.setenv("S4_SECRET_KEY", "s")
    monkeypatch.setenv("S4_BUCKET", "b")
    assert S4Settings.from_env().configured()
    monkeypatch.setenv("S4_BUCKET", "")
    assert not S4Settings.from_env().configured()
